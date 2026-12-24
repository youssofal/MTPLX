import AppKit
import Combine
import Foundation
import ImageIO
import QuartzCore
import SwiftData
import UniformTypeIdentifiers

// MARK: - StreamingPhase

/// What the assistant is doing right now. Drives the inline activity caption
/// before visible answer tokens, tool traces, or reasoning tokens arrive.
/// above the streaming bubble.
public enum StreamingPhase: String, Sendable, Equatable {
    case idle
    case thinking
    case generating
    case searching
    case reading
    case answering
    case finalizing
}

// MARK: - ChatError

public enum ChatError: LocalizedError, Equatable {
    case streamLost
    case unauthorized
    case http(Int, String)
    case malformedRequest
    case daemonStopped
    /// The daemon failed the request mid-stream and said why (its
    /// `finish_reason: "error"` frame). The message is the server's
    /// own, shown verbatim.
    case server(String)
    case unknown(String)

    public var errorDescription: String? {
        switch self {
        case .streamLost: return tr("Connection dropped mid-reply. Try again.")
        case .unauthorized: return tr("The model rejected the request. Set an API key in Settings.")
        case .http(let code, let body):
            let truncated = body.prefix(160)
            return tr("HTTP %@: %@", String(code), String(truncated))
        case .malformedRequest: return tr("Couldn't send the message.")
        case .daemonStopped: return tr("MTPLX isn't running. Hit the play button to start a model.")
        case .server(let message): return tr("Reply failed: %@", message)
        case .unknown(let detail): return detail
        }
    }
}

// MARK: - Pending tool trace
//
// Lightweight in-flight trace that drives the live `AssistantTraceSurface`
// before the tool call completes and we persist a `ToolTraceRecord`.

public struct PendingToolTrace: Identifiable, Equatable, Sendable {
    public let id: String
    public var name: String
    public var subtitle: String
    public var detail: String
    public var activityLog: [String]
    public var status: ToolTraceStatus

    public init(
        id: String,
        name: String,
        subtitle: String = "",
        detail: String = "",
        activityLog: [String] = [],
        status: ToolTraceStatus = .pending
    ) {
        self.id = id
        self.name = name
        self.subtitle = subtitle
        self.detail = detail
        self.activityLog = activityLog
        self.status = status
    }
}

// MARK: - ChatLiveDecodeObservable

/// Dedicated observable for the visible conversation's live TPS reading so
/// numeric tok/s updates never trigger `ChatViewModel.objectWillChange` on
/// the transcript, sidebar, or streaming answer bubble.
@MainActor
public final class ChatLiveDecodeObservable: ObservableObject {
    @Published public internal(set) var reading: HeadlineDecodeReading = .absent
}

// MARK: - ChatViewModel
//
// One per app session. Owns the chat surface's published state plus the
// multi-round tool loop that drives a single user turn:
//   1. Persist the user message (with attachment-extracted text inlined
//      as a fenced block) + bump conversation.updatedAt.
//   2. Build a `ChatRequest` from `visibleMessages`. Include
//      `factory.toolDefinitions()` if `webSearchEnabled` is on.
//   3. Stream tokens via `MTPLXChatClient.stream(...)` and fold events
//      into published state.
//   4. On `finished` with `finishReason == "tool_calls"`, dispatch each
//      tool call through the factory and append `role: "tool"` messages,
//      then loop back to (2). The default product path allows one tool
//      round, then forces `tool_choice: "none"` so web chat answers from
//      the sources it already gathered instead of over-searching.
//   5. On any other finish_reason (`stop`, `length`), persist the
//      assistant turn + stats and clear streaming state.

@MainActor
public final class ChatViewModel: ObservableObject {
    // Published UI state
    @Published public private(set) var conversations: [ChatConversation] = []
    @Published public private(set) var current: ChatConversation?
    @Published public private(set) var visibleMessages: [ChatMessage] = []
    /// The chats whose answer is being written, the open one or not: the
    /// list of chats says so. Changes when an answer starts or ends, never
    /// with its words.
    @Published public private(set) var writingConversationIDs: Set<UUID> = []
    @Published public var pendingAttachments: [ChatAttachment] = []
    @Published public var lastError: ChatError?

    // MARK: Live-turn surface (issue #324)
    //
    // Every in-flight turn lives in its own `ChatTurnStream`, keyed by
    // conversation. The properties below MIRROR the turn of whichever
    // conversation is currently visible - they are what the chat
    // surface binds to, so selecting another conversation swaps the
    // mirror without touching the underlying streams. Mutations that
    // used to write `@Published` vars now write the stream and fire
    // `objectWillChange` via `publishTurnState(_:)` when (and only
    // when) the mutated stream belongs to the visible conversation, so
    // a background conversation's tokens never re-render the visible
    // transcript.
    public var isStreaming: Bool { currentTurnStream != nil }
    public var streamingPhase: StreamingPhase { currentTurnStream?.phase ?? .idle }
    public var streamingReasoningDocument: StreamingDocumentStore {
        currentTurnStream?.reasoningDocument ?? idleReasoningDocument
    }
    public var streamingContentDocument: StreamingDocumentStore {
        currentTurnStream?.contentDocument ?? idleContentDocument
    }
    /// Frontend streaming-performance instrumentation (inert unless
    /// MTPLX_UI_PERF / MTPLX_AIME_DIAGNOSTICS is set at launch).
    public let uiPerfProbe = UIStreamPerfProbe()
    /// Isolated live TPS observable for header chips without waking the
    /// full chat view hierarchy during numeric tok/s ticks.
    public let liveDecode = ChatLiveDecodeObservable()
    public var hasStreamingReasoning: Bool { currentTurnStream?.hasReasoning ?? false }
    public var hasStreamingContent: Bool { currentTurnStream?.hasContent ?? false }
    public var handoffAssistantMessageID: UUID? { currentTurnStream?.handoffAssistantMessageID }
    public var streamingReasoning: String { currentTurnStream?.reasoningText ?? "" }
    public var streamingContent: String { currentTurnStream?.contentText ?? "" }
    /// The unflushed coalescing buffer alone (small, CoW-shared). Live
    /// views that only need "what hasn't reached the document yet" read
    /// this - the full concatenating properties above cost O(answer)
    /// per access and are for turn-boundary persistence only.
    public var streamingContentPending: String { currentTurnStream?.contentBuffer ?? "" }
    public var shouldRenderStreamingAssistant: Bool {
        guard let stream = currentTurnStream else { return false }
        guard let handoffID = stream.handoffAssistantMessageID else { return true }
        return !visibleMessages.contains { $0.id == handoffID }
    }
    /// Every tool trace of the visible conversation's in-flight turn,
    /// oldest first - accumulates across tool rounds so the live
    /// activity strip lists the whole turn's searches, not just the
    /// round in flight.
    public var pendingToolTraces: [PendingToolTrace] { currentTurnStream?.pendingToolTraces ?? [] }
    /// Deduped sources gathered so far in the visible conversation's
    /// in-flight turn. Drives the live sources footer under the
    /// streaming answer bubble; frozen into `sourcesJSON` on the final
    /// persist.
    public var liveTurnSources: [SourceRecord] { currentTurnStream?.liveTurnSources ?? [] }
    /// Identity shared by every assistant/tool message the visible
    /// conversation's in-flight tool loop persists. Exposed so the
    /// transcript can EXCLUDE the in-flight turn's persisted rounds
    /// while the live surface is their one representation; the grouped
    /// transcript re-unites the rounds under this id once the turn
    /// settles.
    public var currentTurnGroupID: UUID? { currentTurnStream?.turnID }
    public var chatDecodeReading: HeadlineDecodeReading {
        // A live turn owns the chip outright (including its early
        // `.absent`, matching the old reset-at-turn-start behavior);
        // once idle, the conversation's last held summary survives the
        // switch away and back.
        if let stream = currentTurnStream { return stream.decodeReading }
        guard let current else { return .absent }
        return heldDecodeReadings[current.id] ?? .absent
    }

    // Public knobs
    public var webSearchEnabled: Bool {
        get { current?.webSearchEnabled ?? false }
        set {
            guard let current else { return }
            current.webSearchEnabled = newValue
            saveContext()
            objectWillChange.send()
        }
    }

    // Internals
    private let container: ModelContainer
    private let chatClientProvider: @MainActor () -> MTPLXChatClient
    private let toolFactory: MTPLXChatToolFactory
    private let modelName: () -> String?
    private let reasoningEnabledProvider: @MainActor () -> Bool?
    private let systemPromptProvider: @MainActor () -> String?
    private let onDaemonUnreachable: @MainActor () -> Void
    private let maxToolRounds: Int
    /// Turns a dropped file into attachment data, off the main actor.
    /// Injectable so tests can pin where it runs and how the card
    /// follows it.
    private let attachmentExtractor: AttachmentExtractor

    private var context: ModelContext { container.mainContext }
    /// The in-flight turn of each conversation, keyed by conversation
    /// id (issue #324). A turn is REGISTERED here for exactly as long
    /// as it owns its conversation's live surface; cancel/replace
    /// detaches the entry first, so a still-draining task's late
    /// events resolve to nothing and are dropped.
    private var turnStreams: [UUID: ChatTurnStream] = [:] {
        didSet {
            if turnStreams.keys != oldValue.keys { writingConversationIDs = Set(turnStreams.keys) }
        }
    }
    private var currentTurnStream: ChatTurnStream? {
        guard let current else { return nil }
        return turnStreams[current.id]
    }
    /// Stable, always-empty documents the mirror properties fall back
    /// to while the visible conversation has no in-flight turn, so
    /// views bound to the document objects always have something to
    /// observe. Never appended to.
    private let idleReasoningDocument = StreamingDocumentStore(mode: .plainLines)
    private let idleContentDocument = StreamingDocumentStore(mode: .plainLines)
    /// Last completed turn's held decode summary per conversation -
    /// what the header chip shows after a turn finishes, surviving a
    /// switch away and back.
    private var heldDecodeReadings: [UUID: HeadlineDecodeReading] = [:]
    public var performanceLock: Bool = false {
        didSet {
            guard performanceLock != oldValue else { return }
            ChatRenderPreferences.plainTextOnly = performanceLock
            updateStreamDisplayLinkFrameRate()
        }
    }
    private var performanceLockCancellable: AnyCancellable?
    private var streamFlushTask: Task<Void, Never>?
    private var streamDisplayLink: CADisplayLink?
    private let streamDisplayLinkTarget = StreamFlushLinkTarget()
    /// Uptime of the last non-empty stream activity; keeps the display link warm
    /// across brief inter-round gaps (`displayLinkIdleGraceSeconds`) before
    /// pausing to save CPU/GPU watts on longer idle stretches.
    private var streamDisplayLinkLastActiveUptime: Double = 0
    /// Grace period before pausing the streaming display link once buffers drain.
    /// Bridges 25-45 ms speculative verify gaps without 20-40x/s ProMotion VRR
    /// pause/resume thrash while pausing cleanly during prefill and tool calls.
    static let displayLinkIdleGraceSeconds: Double = 0.30
    // Fallback cadence for the headless path only (no attached display,
    // e.g. unit tests). The live reveal is display-link driven at native
    // screen refresh rate (up to 120 Hz on ProMotion); see ensureStreamFlushLoop.
    private static let streamFlushInterval: Duration = .milliseconds(16)
    private static let performanceLockStreamFlushInterval: Duration = .milliseconds(33)
    /// Hard bound on how far a coalescing buffer may run ahead of its
    /// document if the display link ever stalls (freeze backstop). Sized
    /// at 4 KB so high-TPS (300+ tok/s) copy-lane bursts stay strictly
    /// vsync-paced instead of firing off-phase mid-SSE flushes.
    static let streamBufferFlushBackstop = 4_096
    private static let liveDecodeUpdateInterval: TimeInterval = 0.20
    private static let requestContextCharacterBudget = 64_000
    private static let requestRecentVerbatimMessageCount = 8
    private static let requestHistoricalContentLimit = 1_600
    static let requestToolResultContentLimit = 20_000
    private static let requestToolResultMaxResults = 5
    static let requestToolResultExcerptLimit = 2_400

    public init(
        container: ModelContainer,
        chatClientProvider: @escaping @MainActor () -> MTPLXChatClient,
        toolFactory: MTPLXChatToolFactory = MTPLXChatToolFactory(),
        modelName: @escaping () -> String? = { nil },
        reasoningEnabledProvider: @escaping @MainActor () -> Bool? = { nil },
        onDaemonUnreachable: @escaping @MainActor () -> Void = {},
        maxToolRounds: Int = 1,
        attachmentExtractor: @escaping AttachmentExtractor = ChatViewModel.extractAttachment,
        performanceLock: Bool = false,
        performanceLockPublisher: AnyPublisher<Bool, Never>? = nil,
        systemPromptProvider: @escaping @MainActor () -> String? = { nil }
    ) {
        self.container = container
        self.chatClientProvider = chatClientProvider
        self.toolFactory = toolFactory
        self.modelName = modelName
        self.reasoningEnabledProvider = reasoningEnabledProvider
        self.systemPromptProvider = systemPromptProvider
        self.onDaemonUnreachable = onDaemonUnreachable
        self.maxToolRounds = maxToolRounds
        self.attachmentExtractor = attachmentExtractor
        self.performanceLock = performanceLock
        if performanceLockPublisher != nil {
            ChatRenderPreferences.plainTextOnly = performanceLock
        }
        if let performanceLockPublisher {
            self.performanceLockCancellable = performanceLockPublisher
                .removeDuplicates()
                .sink { [weak self] locked in
                    self?.performanceLock = locked
                }
        }
        refreshConversations()
        retitlePlaceholderConversations()
        if let first = conversations.first {
            select(first)
        }
    }

    // MARK: - Conversation lifecycle

    public func refreshConversations() {
        let descriptor = FetchDescriptor<ChatConversation>(
            sortBy: [SortDescriptor(\.updatedAt, order: .reverse)]
        )
        conversations = (try? context.fetch(descriptor)) ?? []
    }

    /// A new chat, or the one nobody has written in yet: pressing New Chat again
    /// used to leave one more empty row in the list each time.
    @discardableResult
    public func createNewConversation() -> ChatConversation {
        let blank = conversations.first { $0.titleIsPlaceholder && !$0.webSearchEnabled && $0.messages.isEmpty }
        let convo = blank ?? ChatConversation(title: ChatConversationTitle.placeholder)
        if blank == nil { context.insert(convo) } else { convo.updatedAt = Date() }
        saveContext()
        refreshConversations()
        select(convo)
        return convo
    }

    /// Gives a name to every conversation that already has a first
    /// message but still carries a placeholder title. Those rows exist
    /// because the auto-title guard compared against the English
    /// literal and never fired in other languages; one pass at launch
    /// makes an existing user's sidebar (and its title search) usable
    /// without waiting for the next message in each chat.
    private func retitlePlaceholderConversations() {
        var changed = false
        for conversation in conversations where conversation.titleIsPlaceholder {
            guard let firstUserMessage = conversation.messages
                .filter({ $0.role == .user })
                .min(by: { $0.createdAt < $1.createdAt })
            else { continue }
            let derived = ChatConversationTitle.derived(from: firstUserMessage.visibleContent)
            guard !ChatConversationTitle.isPlaceholder(derived) else { continue }
            conversation.title = derived
            changed = true
        }
        if changed {
            saveContext()
        }
    }

    public func select(_ conversation: ChatConversation) {
        let didSwitch = current?.id != conversation.id
        current = conversation
        visibleMessages = loadMessages(for: conversation)
        if didSwitch {
            pendingAttachments.removeAll()
            attachmentStates.removeAll()
        }
        // Deliberately does NOT touch any in-flight turn (issue #324):
        // the previous conversation's stream keeps accumulating in its
        // own `ChatTurnStream` and persists into its own conversation
        // when it finishes; switching back re-attaches the live surface
        // through the mirror properties. Only the visible error banner
        // is per-surface state worth resetting here.
        lastError = nil
        syncLiveDecodeObservable()
    }

    public func delete(_ conversation: ChatConversation) async {
        // Stop the conversation's in-flight turn (visible or not)
        // before the model row disappears; skip the partial persist -
        // it would write into the conversation being deleted.
        if let stream = turnStreams[conversation.id] {
            await cancelTurn(stream, persistPartial: false)
        }
        heldDecodeReadings[conversation.id] = nil
        if current?.id == conversation.id {
            current = nil
            visibleMessages = []
        }
        context.delete(conversation)
        saveContext()
        refreshConversations()
        if current == nil, let next = conversations.first {
            select(next)
        } else {
            syncLiveDecodeObservable()
        }
    }

    // MARK: - Attachments
    //
    // Extraction (PDFKit page walk, a docx unzip that waits on a child
    // process, image decoding) runs OFF the main actor. `attach` is a
    // main-actor method, so it used to do that work inline and a large
    // file froze the whole app - composer, transcript and any streaming
    // reply - for seconds. Now every file gets its card at once, marked
    // extracting, the work runs detached one file at a time, and each
    // card settles to ready (with a truncation note when the caps cut
    // something) or to a visible failure. The card is the surface for
    // attachment problems; the transcript's error card (and its Retry)
    // is for replies.

    /// Everything extraction produces for one file, as a value that can
    /// cross back to the main actor (the `ChatAttachment` model object
    /// is built there).
    public struct ExtractedAttachment: Sendable, Equatable {
        public var filename: String
        public var mimeType: String
        public var sizeBytes: Int
        public var extractedText: String
        public var imageData: Data?
        public var truncation: ExtractionTruncation?

        public init(
            filename: String,
            mimeType: String,
            sizeBytes: Int,
            extractedText: String,
            imageData: Data? = nil,
            truncation: ExtractionTruncation? = nil
        ) {
            self.filename = filename
            self.mimeType = mimeType
            self.sizeBytes = sizeBytes
            self.extractedText = extractedText
            self.imageData = imageData
            self.truncation = truncation
        }
    }

    /// Where a pending attachment is in its life on the composer strip.
    public enum AttachmentExtractionState: Equatable, Sendable {
        case extracting
        case ready(truncation: ExtractionTruncation?)
        case failed(message: String)
    }

    public typealias AttachmentExtractor = @Sendable (URL) throws -> ExtractedAttachment

    @Published public private(set) var attachmentStates: [UUID: AttachmentExtractionState] = [:]

    public var isExtractingAttachments: Bool {
        attachmentStates.values.contains(.extracting)
    }

    public func extractionState(for attachment: ChatAttachment) -> AttachmentExtractionState? {
        attachmentStates[attachment.id]
    }

    /// The picture formats the server reads. Any other one macOS can open goes out as PNG.
    nonisolated private static let serverImageTypes: Set<UTType> = [.png, .jpeg, .webP]
    nonisolated private static let imageAttachmentMaxBytes = 20 * 1024 * 1024
    nonisolated private static let imageAttachmentMaxDimension = 2048

    /// Whether `url` would attach as an image (and so needs a model that
    /// can see). One answer for the extractor and the vision gate. An SVG
    /// is a picture to macOS, but its text is what a model can use.
    nonisolated private static func isImageAttachment(_ url: URL) -> Bool {
        guard let type = UTType(filenameExtension: url.pathExtension) else { return false }
        return type.conforms(to: .image) && type != .svg
    }

    /// Why an image stays off the message when the served model has no
    /// vision tower. The card carries it, so the refusal is never silent.
    private static var imagesUnsupportedMessage: String {
        tr("This model can't see images.")
    }

    /// Attaches files from the file panel, a drop, or a Finder paste.
    ///
    /// `visionEnabled` is passed by the caller rather than read from a
    /// store: the composer is the one place attachments enter, and it
    /// already holds the served model's vision capability for the
    /// paperclip's type filter. Passing the same value at the moment of
    /// attaching keeps one fact in one place, with no second copy to keep
    /// in sync and no new wiring at the view model's construction. An
    /// image attached while the model cannot see gets a card that says so
    /// instead of quietly riding along and being ignored by the server.
    public func attach(_ urls: [URL], visionEnabled: Bool) async {
        // Every file gets its card immediately, so the strip shows the
        // whole drop while the work is still running.
        let extractor = attachmentExtractor
        var queued: [PendingExtraction] = []
        for url in urls {
            let placeholder = ChatAttachment(
                filename: url.lastPathComponent,
                mimeType: FileExtractor.mimeType(for: url.pathExtension),
                sizeBytes: 0,
                extractedText: ""
            )
            pendingAttachments.append(placeholder)
            if !visionEnabled, Self.isImageAttachment(url) {
                attachmentStates[placeholder.id] = .failed(message: Self.imagesUnsupportedMessage)
                continue
            }
            attachmentStates[placeholder.id] = .extracting
            queued.append(PendingExtraction(attachment: placeholder) { try extractor(url) })
        }
        await settle(queued)
    }

    /// Attaches an image pasted from the clipboard. There is no file
    /// behind it: the bytes go through the same cap, validity check and
    /// downscale a dropped image file gets, and the card follows the
    /// same life. `filename` is the caller's, since only it knows the
    /// paste happened (`ComposerPasteClassifier.pastedImageFilename`).
    public func attachPastedImage(_ data: Data, filename: String, visionEnabled: Bool) async {
        let placeholder = ChatAttachment(
            filename: filename,
            mimeType: "image/png",
            sizeBytes: 0,
            extractedText: ""
        )
        pendingAttachments.append(placeholder)
        guard visionEnabled else {
            attachmentStates[placeholder.id] = .failed(message: Self.imagesUnsupportedMessage)
            return
        }
        attachmentStates[placeholder.id] = .extracting
        await settle([
            PendingExtraction(attachment: placeholder) {
                try Self.imageAttachment(data: data, filename: filename)
            },
        ])
    }

    /// A card already on the strip in the extracting state, and the work
    /// that settles it.
    private struct PendingExtraction {
        let attachment: ChatAttachment
        let extract: @Sendable () throws -> ExtractedAttachment
    }

    /// Runs each extraction off the main actor, one at a time, and
    /// settles its card to ready or to a visible failure. Every attach
    /// path ends here so the strip behaves the same whatever the source.
    private func settle(_ queued: [PendingExtraction]) async {
        for pending in queued {
            let attachment = pending.attachment
            let extract = pending.extract
            // Detached, not a child task: a child would inherit this
            // method's main-actor isolation and run on the main thread.
            let outcome = await Task.detached(priority: .userInitiated) {
                Result { try extract() }
            }.value
            // Removed from the strip while extracting: nothing to update.
            guard pendingAttachments.contains(where: { $0.id == attachment.id }) else {
                attachmentStates[attachment.id] = nil
                continue
            }
            objectWillChange.send()
            switch outcome {
            case .success(let extracted):
                attachment.filename = extracted.filename
                attachment.mimeType = extracted.mimeType
                attachment.sizeBytes = extracted.sizeBytes
                attachment.extractedText = extracted.extractedText
                attachment.imageData = extracted.imageData
                attachmentStates[attachment.id] = .ready(truncation: extracted.truncation)
            case .failure(let error):
                attachmentStates[attachment.id] = .failed(message: error.localizedDescription)
            }
        }
    }

    /// The production extractor: images decode (and downscale) to
    /// `imageData`; everything else goes through `FileExtractor`, whose
    /// caps report what they cut.
    nonisolated public static func extractAttachment(from url: URL) throws -> ExtractedAttachment {
        if isImageAttachment(url) {
            return try imageAttachment(from: url)
        }
        let extracted = try FileExtractor.extract(from: url)
        return ExtractedAttachment(
            filename: extracted.filename,
            mimeType: extracted.mimeType,
            sizeBytes: extracted.sizeBytes,
            extractedText: extracted.combinedText,
            truncation: extracted.truncation
        )
    }

    public var hasSendablePendingAttachments: Bool {
        pendingAttachments.contains(where: Self.isSendableAttachment)
    }

    public var canRetryLastUserMessage: Bool {
        guard lastError != nil, !isStreaming else { return false }
        return visibleMessages.last(where: { $0.role == .user }) != nil
    }

    public func removeAttachment(_ attachment: ChatAttachment) {
        pendingAttachments.removeAll { $0.id == attachment.id }
        attachmentStates[attachment.id] = nil
    }

    // MARK: - Send / cancel

    public func send(_ rawText: String) {
        let text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty || hasSendablePendingAttachments else { return }
        guard !isStreaming else { return }
        // A file still extracting would otherwise be left behind on the
        // strip and ride along with the NEXT message; the composer
        // disables Send for the same reason.
        guard !isExtractingAttachments else { return }

        let conversation: ChatConversation
        if let current {
            conversation = current
        } else {
            // The first message of a fresh chat creates its conversation,
            // which selects it, and selecting another chat clears the
            // strip. These files belong to the message being sent: without
            // this the first message lost its image or document.
            let (pending, states) = (pendingAttachments, attachmentStates)
            conversation = createNewConversation()
            (pendingAttachments, attachmentStates) = (pending, states)
        }
        let attachments = pendingAttachments.filter(Self.isSendableAttachment)
        pendingAttachments.removeAll(where: Self.isSendableAttachment)
        for attachment in attachments {
            attachmentStates[attachment.id] = nil
        }

        let fencedAttachmentText = Self.buildAttachmentContext(attachments: attachments)
        let visibleUserContent = text
        let fullUserContent: String =
            attachments.isEmpty
            ? visibleUserContent
            : (visibleUserContent.isEmpty
                ? fencedAttachmentText
                : "\(visibleUserContent)\n\n\(fencedAttachmentText)")

        let userMessage = ChatMessage(
            role: .user,
            visibleContent: visibleUserContent,
            createdAt: Date(),
            conversation: conversation,
            attachments: attachments
        )
        for attachment in attachments {
            attachment.message = userMessage
        }
        context.insert(userMessage)
        conversation.messages.append(userMessage)
        conversation.updatedAt = userMessage.createdAt
        if conversation.titleIsPlaceholder, !visibleUserContent.isEmpty {
            conversation.title = ChatConversationTitle.derived(from: visibleUserContent)
        }
        saveContext()
        publishVisibleMessages(for: conversation, ensuring: userMessage)
        refreshConversations()

        startStream(fullUserContent: fullUserContent, conversation: conversation)
    }

    public func retryLastUserMessage() {
        guard !isStreaming, let conversation = current else { return }
        let messages = loadMessages(for: conversation)
        guard let userMessage = messages.last(where: { $0.role == .user }) else { return }
        let fullUserContent = Self.fullUserContent(for: userMessage)
        let retryMessages = Self.buildRetryRequestMessages(
            from: messages,
            retrying: userMessage,
            fullUserContent: fullUserContent,
            systemPrompt: systemPromptProvider()
        )
        guard !retryMessages.isEmpty else { return }
        startStream(
            fullUserContent: fullUserContent,
            conversation: conversation,
            requestMessages: retryMessages
        )
    }

    /// User Stop for the VISIBLE conversation's turn (composer stop
    /// button, Esc). Background conversations' turns keep running -
    /// stopping generation you cannot see is never what Stop means.
    public func cancel() async {
        guard let current, let stream = turnStreams[current.id] else { return }
        await cancelTurn(stream)
    }

    /// Stop every in-flight turn, whichever conversation owns it.
    /// App-teardown path (stop-all coordinator / termination).
    public func cancelAllTurns() async {
        for stream in Array(turnStreams.values) {
            await cancelTurn(stream)
        }
    }

    private func cancelTurn(_ stream: ChatTurnStream, persistPartial: Bool = true) async {
        // Already superseded/finished - its owner did the teardown.
        guard turnStreams[stream.conversationID] === stream else { return }
        flushStreamingBuffers(of: stream)
        // Detach BEFORE awaiting the task: late SSE events the draining
        // task emits resolve against the registry, find no entry, and
        // are dropped instead of bleeding into a later turn.
        publishTurnState(stream)
        turnStreams[stream.conversationID] = nil
        stopStreamFlushLoopIfIdle()
        let task = stream.task
        stream.task = nil
        task?.cancel()
        if let requestId = stream.requestId {
            await chatClientProvider().cancel(requestId: requestId)
        }
        // Wait for the stream task to actually stop before finalizing,
        // so a new send() can't race a still-draining cancelled task.
        await task?.value
        // The conversation keeps its server session across a Stop. The
        // daemon never commits a cancelled generation, so its session
        // still stands at the last finished turn, and that session is
        // what lets the next message put the earlier turns' reasoning
        // back and restore their state. A fresh id after every Stop (the
        // behavior before 2.12.0) reached the daemon as an unknown
        // conversation: the whole history was prefilled again (26,294
        // tokens, 24.5 s to the first token, 2026-09-20) and the old
        // session's state stayed in memory with nothing left to use it.
        if persistPartial {
            finalizePartialAssistantTurn(of: stream, reason: "cancelled")
        } else {
            finalizeTurnUI(of: stream)
        }
    }

    // MARK: - Streaming

    private func startStream(
        fullUserContent: String,
        conversation: ChatConversation,
        requestMessages: [ChatRequestMessage]? = nil
    ) {
        let stream = ChatTurnStream(
            conversation: conversation,
            phase: reasoningEnabledProvider() == false ? .generating : .thinking
        )
        objectWillChange.send()
        turnStreams[conversation.id] = stream
        // A cancelled turn has no final receipt. Never resurface the prior turn's rate.
        heldDecodeReadings[conversation.id] = nil
        syncLiveDecodeObservable()
        uiPerfProbe.turnStarted()
        lastError = nil
        ensureStreamFlushLoop()

        // Take a snapshot of the request shape so the loop is reentrant.
        let initialMessages = requestMessages ?? Self.buildRequestMessages(
            from: visibleMessages,
            overrideLastUserContent: fullUserContent,
            systemPrompt: systemPromptProvider()
        )
        // One conversation is one daemon session for its whole life,
        // across Stop and across app restarts (see cancelTurn).
        let sessionId = conversation.id
        let useTools = conversation.webSearchEnabled
        let tools = useTools ? toolFactory.toolDefinitions() : nil
        let toolChoice: String? = useTools ? "auto" : nil
        let model = modelName()

        let client = chatClientProvider()
        stream.task = Task { [weak self] in
            guard let self else { return }
            await self.toolFactory.beginTurn()
            await self.runToolLoop(
                stream: stream,
                client: client,
                sessionId: sessionId,
                messages: initialMessages,
                model: model,
                tools: tools,
                toolChoice: toolChoice
            )
        }
    }

    private func runToolLoop(
        stream: ChatTurnStream,
        client: MTPLXChatClient,
        sessionId: UUID,
        messages initial: [ChatRequestMessage],
        model: String?,
        tools: [ChatRequestTool]?,
        toolChoice initialToolChoice: String?
    ) async {
        let conversation = stream.conversation
        // Sendable identity for the SSE closure: events re-resolve the
        // stream through the registry, so a cancelled/replaced turn's
        // late events are dropped at the door.
        let conversationID = stream.conversationID
        let turnID = stream.turnID
        var messages = initial
        var toolChoice = initialToolChoice
        var round = 0

        loop: while !Task.isCancelled {
            round += 1
            let request = ChatRequest(
                model: model,
                messages: messages,
                stream: true,
                tools: tools,
                toolChoice: toolChoice
            )
            stream.roundToolCalls.removeAll(keepingCapacity: true)
            stream.roundFinishReason = nil
            stream.roundUsage = nil
            stream.roundStats = nil
            stream.roundServerError = nil
            var streamError: Error?
            do {
                try await client.stream(
                    request: request,
                    sessionId: sessionId
                ) { [weak self] event in
                    await self?.handleEvent(
                        event,
                        conversationID: conversationID,
                        turnID: turnID
                    )
                }
            } catch is CancellationError {
                // User Stop: cancelTurn() owns teardown/finalization. Do
                // not persist a turn or report an error.
                return
            } catch let error as MTPLXChatClientError {
                streamError = error
            } catch {
                // Transport-level cancellation (URLError.cancelled) arrives
                // here, not as CancellationError; recognize it via the
                // registry detach that cancelTurn() performs.
                if !isRegistered(stream) { return }
                streamError = error
            }

            // Superseded by a cancelTurn() (which detaches the stream and
            // owns finalization) - don't fall through to persistence.
            // Keyed on registry identity, not Task.isCancelled, because
            // the latter can read true transiently and would wrongly drop
            // a normal finish.
            if !isRegistered(stream) {
                return
            }

            flushLeakedThinkingSplitter(of: stream)
            flushStreamingBuffers(of: stream)

            if let streamError {
                handleStreamError(streamError, stream: stream)
                return
            }

            // The daemon failed the request and said why (memory guard,
            // context overflow, tool-loop exception). Whatever partial
            // text arrived is kept, but the turn is a failure: Retry
            // card now, "Failed: <message>" on the settled bubble.
            if let serverMessage = stream.roundServerError {
                handleServerFailure(serverMessage, stream: stream)
                return
            }

            // The bytes stopped without a terminal chunk: the daemon
            // died or the connection was cut mid-reply. URLSession ends
            // the byte stream normally in both cases (a clean close and
            // a chunked body cut before its last chunk alike), so the
            // absence of the finish frame is the only evidence - and a
            // half answer must never be filed as a finished one.
            guard let finishReason = stream.roundFinishReason else {
                handleStreamLost(stream: stream)
                return
            }

            let accumulatedToolCalls = stream.roundToolCalls
            let finalUsage = stream.roundUsage
            let finalStats = stream.roundStats

            if finishReason == "tool_calls", round <= maxToolRounds {
                // Close this round's think span before persisting so
                // the final "Thought · Ns" chip sums every round.
                closeThinkingSpan(of: stream)
                // Persist the assistant turn that requested the tool
                // calls, then dispatch each call and append role:"tool"
                // responses, then continue the loop. The message stores
                // only THIS round's reasoning (the live document now
                // accumulates across rounds for the single-card UI);
                // traces are persisted with real args/results in the
                // dispatch loop below - passing pendingToolTraces here
                // re-persisted the PREVIOUS round's traces as arg-less
                // duplicates on the next message (the query-less
                // "Web Search" chips in pre-2026-07-02 transcripts).
                let assistantMessage = persistAssistantTurn(
                    of: stream,
                    finishReason: finishReason,
                    usage: finalUsage,
                    stats: finalStats,
                    toolCalls: Array(accumulatedToolCalls.values),
                    traces: [],
                    reasoningOverride: currentRoundReasoning(of: stream)
                )
                messages.append(
                    Self.assistantRequestMessage(from: assistantMessage)
                )

                for call in accumulatedToolCalls.values {
                    if Task.isCancelled { break }
                    // pendingToolTraces accumulates across rounds (the
                    // live strip shows the whole turn), so the UI trace
                    // id is round-prefixed - engine call ids can repeat
                    // between rounds and must not collide.
                    let traceId = "r\(round)-\(call.id)"
                    publishTurnState(stream)
                    stream.pendingToolTraces.append(
                        PendingToolTrace(
                            id: traceId,
                            name: call.name,
                            subtitle: Self.shortArgsSubtitle(for: call),
                            detail: Self.liveDetail(for: call.name),
                            activityLog: [],
                            status: .pending
                        )
                    )
                    stream.phase = Self.streamingPhase(forTool: call.name)
                    let outcome = await toolFactory.dispatch(
                        name: call.name,
                        argumentsJSON: call.arguments
                    )
                    // A failed call is recorded as a failure everywhere
                    // it shows: the live strip, the persisted trace,
                    // and (through resultJSON) the model's tool result.
                    let result = outcome.resultJSON
                    let status: ToolTraceStatus = outcome.succeeded ? .success : .failed
                    updatePendingTrace(of: stream, id: traceId) { trace in
                        trace.status = status
                        trace.detail = outcome.failure.map(Self.failureDetail)
                            ?? Self.shortResultDetail(for: call.name, json: result)
                    }
                    // A failed fetch has a URL in its arguments but no
                    // page was read: it is not a source.
                    if outcome.succeeded {
                        accumulateTurnSources(
                            into: stream,
                            toolName: call.name,
                            argumentsJSON: call.arguments,
                            resultJSON: result
                        )
                    }
                    persistToolTrace(
                        on: assistantMessage,
                        id: call.id,
                        name: call.name,
                        argumentsJSON: call.arguments,
                        resultJSON: result,
                        status: status
                    )
                    let requestResult = Self.compactToolResultContent(result)
                    messages.append(
                        ChatRequestMessage(
                            role: "tool",
                            content: requestResult,
                            toolCallId: call.id
                        )
                    )
                    let toolStorageMessage = ChatMessage(
                        role: .tool,
                        visibleContent: result,
                        toolCallId: call.id,
                        turnGroupID: stream.turnID,
                        createdAt: Date(),
                        conversation: conversation
                    )
                    context.insert(toolStorageMessage)
                    conversation.messages.append(toolStorageMessage)
                }
                saveContext()
                refreshVisibleMessages()

                // Single-card continuity: the thinking document is NOT
                // reset between rounds. Any visible narration the model
                // emitted before calling tools ("Let me search for…")
                // is process talk, not the answer - fold it into the
                // thinking stream so it never pops up as a stray
                // half-answer bubble, then mark the round boundary.
                publishTurnState(stream)
                let narration = stream.contentText
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !narration.isEmpty {
                    appendThinkingRoundSeparatorIfNeeded(of: stream)
                    stream.reasoningDocument.append(narration)
                    stream.hasReasoning = true
                }
                appendThinkingRoundSeparatorIfNeeded(of: stream)
                stream.roundReasoningStartOffset = stream.reasoningText.count

                stream.contentDocument.reset()
                stream.contentBuffer = ""
                stream.typewriterPacer.noteDrainedAll()
                stream.hasContent = false
                stream.phase = .thinking
                // Start the next round from a fully flushed document so
                // the live thought viewport can never sit on a stale
                // pre-boundary state while round-2 tokens buffer.
                flushStreamingBuffers(of: stream)
                if round == maxToolRounds {
                    // Final pass: stop the model from issuing more tool
                    // calls so the user always gets a concrete answer.
                    toolChoice = "none"
                }
                continue loop
            }

            // Plain finish (stop / length / unknown). Persist into the
            // stream's OWN conversation and stop - whichever
            // conversation happens to be visible (issue #324).
            closeThinkingSpan(of: stream)
            let assistantMessage = persistAssistantTurn(
                of: stream,
                finishReason: finishReason,
                usage: finalUsage,
                stats: finalStats,
                toolCalls: Array(accumulatedToolCalls.values),
                traces: [],
                publishImmediately: false,
                reasoningOverride: currentRoundReasoning(of: stream),
                sourcesJSON: SourceRecord.encodeJSON(stream.liveTurnSources),
                thinkingTimeMs: stream.completedThinkingMs > 0 ? stream.completedThinkingMs : nil
            )
            // #349 hardening: a "tool_calls" finish that lands HERE was not
            // dispatched (the round budget is spent, or a server ignored
            // tool_choice "none"). Persisting the calls with no results would
            // replay a transcript of unanswered tool calls into every later
            // request -- the model then truthfully reports "I invoke the tool,
            // but I do not receive any result or output back". Every call
            // gets a non-empty, truthful error result instead of silence.
            if finishReason == "tool_calls", !accumulatedToolCalls.isEmpty {
                for call in accumulatedToolCalls.values {
                    let result = Self.unexecutedToolResultJSON(toolName: call.name)
                    persistToolTrace(
                        on: assistantMessage,
                        id: call.id,
                        name: call.name,
                        argumentsJSON: call.arguments,
                        resultJSON: result,
                        status: .failed
                    )
                    let toolStorageMessage = ChatMessage(
                        role: .tool,
                        visibleContent: result,
                        toolCallId: call.id,
                        turnGroupID: stream.turnID,
                        createdAt: Date(),
                        conversation: conversation
                    )
                    context.insert(toolStorageMessage)
                    conversation.messages.append(toolStorageMessage)
                }
                saveContext()
            }
            updateChatDecodeReading(of: stream, from: finalStats)
            publishVisibleMessages(for: conversation, ensuring: assistantMessage)
            refreshConversations()
            publishTurnState(stream)
            stream.handoffAssistantMessageID = assistantMessage.id
            finalizeTurnUI(of: stream)
            return
        }
        // Reached only if the task was cancelled between rounds. If
        // cancelTurn() detached the stream it owns finalization;
        // otherwise (e.g. the task was cancelled by teardown) finalize
        // the partial turn here.
        if Task.isCancelled, isRegistered(stream) {
            finalizePartialAssistantTurn(of: stream, reason: "cancelled")
        }
    }

    /// The stream still owns its conversation's live-turn slot. False
    /// once cancelTurn() detached it or a newer turn replaced it - the
    /// per-turn equivalent of the old generation-token check.
    private func isRegistered(_ stream: ChatTurnStream) -> Bool {
        turnStreams[stream.conversationID] === stream
    }

    /// `objectWillChange` for mutations of a turn stream's
    /// UI-mirrored state - but only when that stream belongs to the
    /// visible conversation. Background turns accumulate silently.
    /// Call BEFORE the mutation (willSet semantics).
    private func publishTurnState(_ stream: ChatTurnStream) {
        guard stream.conversationID == current?.id else { return }
        objectWillChange.send()
    }

    // MARK: - Event folding

    private func handleEvent(
        _ event: ChatStreamEvent,
        conversationID: UUID,
        turnID: UUID
    ) async {
        // Resolve the owning turn through the registry. A cancelled
        // turn was detached and a replaced turn carries a different
        // turnID, so a still-draining task's late events can't fold
        // tokens into a conversation's next message.
        guard let stream = turnStreams[conversationID],
              stream.turnID == turnID
        else { return }
        switch event {
        case .requestId(let id):
            stream.requestId = id
        case .role:
            break
        case .reasoningDelta(let fragment):
            uiPerfProbe.chunkArrived(bytes: fragment.utf8.count)
            appendStreamingReasoning(fragment, to: stream)
        case .contentDelta(let fragment):
            uiPerfProbe.chunkArrived(bytes: fragment.utf8.count)
            let split = stream.leakedThinkingSplitter.feed(fragment)
            appendStreamingReasoning(split.reasoning, to: stream)
            appendStreamingContent(split.content, to: stream)
        case .toolCallStart(let index, let id, let name):
            stream.roundToolCalls[index] = AccumulatingToolCall(id: id, name: name, arguments: "")
        case .toolCallArgumentsDelta(let index, let fragment):
            stream.roundToolCalls[index, default: AccumulatingToolCall(
                id: "call_\(index)", name: "", arguments: ""
            )].arguments.append(fragment)
        case .progress(let frame):
            updateChatDecodeReading(of: stream, from: frame)
        case .finished(let reason, let usage, let stats):
            stream.roundFinishReason = reason
            stream.roundUsage = usage
            stream.roundStats = stats
        case .serverError(let message):
            stream.roundServerError = message
        }
    }

    private func appendStreamingReasoning(_ fragment: String, to stream: ChatTurnStream) {
        guard !fragment.isEmpty else { return }
        // NOT `reasoningText.isEmpty`: that computed property
        // concatenates the whole transcript per call, and this runs per
        // delta - O(answer) per token (2026-08-17 field regression).
        // The has-flag mirrors emptiness exactly (set with first
        // append, cleared with every reset).
        let wasEmpty = !stream.hasReasoning
        let now = ProcessInfo.processInfo.systemUptime
        streamDisplayLinkLastActiveUptime = now
        if stream.reasoningStartedAt == nil {
            stream.reasoningStartedAt = Date()
        }
        stream.reasoningBuffer.append(fragment)
        if wasEmpty {
            publishTurnState(stream)
            stream.hasReasoning = true
            flushStreamingBuffers(of: stream)
        } else if stream.reasoningBuffer.count > Self.streamBufferFlushBackstop {
            // Backstop: the display-cadence flush loop is the cadence;
            // this bound guarantees the live viewport can never lag more
            // than ~1KB behind the stream even if that task stalls.
            flushStreamingBuffers(of: stream, drainCompletely: false)
        }
        if !stream.reasoningBuffer.isEmpty {
            resumeStreamFlushLoopIfNeeded(for: stream, now: now)
        }
        if !stream.hasContent, stream.phase != .thinking {
            publishTurnState(stream)
            stream.phase = .thinking
        }
    }

    private func appendStreamingContent(_ fragment: String, to stream: ChatTurnStream) {
        guard !fragment.isEmpty else { return }
        let wasEmpty = !stream.hasContent
        let now = ProcessInfo.processInfo.systemUptime
        streamDisplayLinkLastActiveUptime = now
        stream.contentBuffer.append(fragment)
        stream.typewriterPacer.recordArrival(
            chars: fragment.count,
            now: now
        )
        if !wasEmpty, stream.contentBuffer.count > Self.streamBufferFlushBackstop {
            flushStreamingBuffers(of: stream, drainCompletely: false)
        }
        if wasEmpty {
            publishTurnState(stream)
            stream.hasContent = true
            // The think span ends the moment answer tokens start; a
            // later reasoningDelta (interleaved thinking) opens a new
            // span, so multi-burst turns sum every burst.
            closeThinkingSpan(of: stream)
        }
        if stream.phase != .answering {
            publishTurnState(stream)
            stream.phase = .answering
        }
        if wasEmpty {
            // Paced, not a whole drain: a context-copy round can open
            // the answer with a two-line block, and pasting it would be
            // the very burst the typewriter exists to smooth.
            flushStreamingBuffers(of: stream, drainCompletely: false)
        }
        if !stream.contentBuffer.isEmpty {
            resumeStreamFlushLoopIfNeeded(for: stream, now: now)
        }
    }

    private func updateChatDecodeReading(of stream: ChatTurnStream, from frame: ChatProgressFrame) {
        guard let value = Self.liveDecodeValue(of: stream, from: frame) else { return }
        let now = Date()
        guard stream.decodeReading == .absent
            || now.timeIntervalSince(stream.lastLiveDecodeUpdateAt) >= Self.liveDecodeUpdateInterval
        else { return }
        let next = HeadlineDecodeReading.live(value)
        let previous = stream.decodeReading
        // Publish on ChatViewModel ONLY on lifecycle phase transitions
        // (.absent -> .live) so ChatHeaderView flips the chip on immediately
        // without re-evaluating the entire transcript, sidebar, and streaming
        // answer bubble on every live tok/s tick. Live numeric ticks flow
        // through `liveDecode` and ChatHeaderView's own 0.5 s poll.
        if case .live = previous {
            // Same lifecycle phase - keep ChatViewModel silent.
        } else {
            publishTurnState(stream)
        }
        stream.lastLiveDecodeUpdateAt = now
        stream.decodeReading = next
        if stream.conversationID == current?.id,
           !Self.sameDisplayedReading(liveDecode.reading, next) {
            liveDecode.reading = next
        }
    }

    private func syncLiveDecodeObservable() {
        let next = chatDecodeReading
        if liveDecode.reading != next {
            liveDecode.reading = next
        }
    }

    /// Two readings the header chip would render identically: the same
    /// lifecycle phase and, while live, the same whole tok/s.
    private static func sameDisplayedReading(
        _ lhs: HeadlineDecodeReading,
        _ rhs: HeadlineDecodeReading
    ) -> Bool {
        switch (lhs, rhs) {
        case (.live(let a), .live(let b)):
            return Int(a.rounded()) == Int(b.rounded())
        default:
            return lhs == rhs
        }
    }

    // MARK: Live decode window (2026-07-31 founder: "it says 50 but it
    // looks like 30 - are you sure it's not average?")
    //
    // It was: the live chip showed tokens/decode-elapsed since turn
    // start, so once long-context decay sets in, the average reads high
    // (a 10k-token turn that started at 55 tok/s and is now doing 35
    // averages ~48). The chip now shows a sliding ~5 s window computed
    // from progress-frame token counts, so mid-generation it tracks
    // what the stream is doing NOW. The held reading after completion
    // stays the full-turn cumulative - the honest summary number. The
    // 0.5 s display latch in ChatHeaderView still smooths the strobe.
    private static let decodeWindowSpanS = 5.0

    private static func recordDecodeWindowSample(into stream: ChatTurnStream, from frame: ChatProgressFrame) {
        guard let tokens = frame.completionTokens.map(Double.init)
            ?? frame.raw.values["completion_tokens"]?.doubleValue,
            tokens > 0
        else { return }
        let now = ProcessInfo.processInfo.systemUptime
        if let last = stream.decodeWindowSamples.last, tokens < last.tokens {
            // Token count went backwards: a new tool round started a
            // fresh request. Restart the window rather than mixing.
            stream.decodeWindowSamples = []
        }
        stream.decodeWindowSamples.append((t: now, tokens: tokens))
        while let first = stream.decodeWindowSamples.first,
              now - first.t > Self.decodeWindowSpanS {
            stream.decodeWindowSamples.removeFirst()
        }
    }

    static func liveDecodeValue(of stream: ChatTurnStream, from frame: ChatProgressFrame) -> Double? {
        // Use the same producer timestamps as the dashboard. Only older engines
        // need a window based on when the main actor received each progress frame.
        let values = frame.raw.values
        if values["decode_phase"] != nil || values["phase_tok_s"] != nil {
            return MTPLXBackendStore.headlineDecodeTPS(values: values, live: true)
        }
        recordDecodeWindowSample(into: stream, from: frame)
        if let first = stream.decodeWindowSamples.first,
           let last = stream.decodeWindowSamples.last,
           last.t - first.t >= 1.2,
           last.tokens > first.tokens {
            let rate = (last.tokens - first.tokens) / (last.t - first.t)
            if rate.isFinite, rate > 0 { return rate }
        }
        // Early in the turn (window not yet meaningful): cumulative.
        return Self.chatDecodeTokS(from: frame)
    }

    private func updateChatDecodeReading(of stream: ChatTurnStream, from stats: ChatStreamStats?) {
        publishTurnState(stream)
        if let value = Self.chatDecodeTokS(from: stats) {
            stream.decodeReading = .held(value: value, completedAt: Date())
        } else if case .live(let value) = stream.decodeReading {
            stream.decodeReading = .held(value: value, completedAt: Date())
        }
        if stream.conversationID == current?.id {
            syncLiveDecodeObservable()
        }
    }

    private static func chatDecodeTokS(from frame: ChatProgressFrame) -> Double? {
        // Open WebUI-style cumulative decode rate: generated tokens /
        // decode time. A single converging value, never the raw-vs-window
        // flip that made the chip strobe between two integers.
        let tokens = frame.completionTokens.map(Double.init)
            ?? frame.raw.values["completion_tokens"]?.doubleValue
        if let tokens, tokens > 0,
           let decodeElapsed = frame.raw.values["decode_elapsed_s"]?.doubleValue,
           decodeElapsed > 0.05 {
            let tps = tokens / decodeElapsed
            if tps.isFinite, tps > 0 { return tps }
        }
        // Early-frame fallback: raw rate only (never the sliding window).
        return firstPositiveFinite(frame.decodeTokS)
    }

    private static func chatDecodeTokS(from stats: ChatStreamStats?) -> Double? {
        guard let stats else { return nil }
        // Completed chat TPS is the full-request cumulative average.
        if let tokens = stats.raw.values["completion_tokens"]?.doubleValue, tokens > 0,
           let decodeElapsed = stats.raw.values["decode_elapsed_s"]?.doubleValue,
           decodeElapsed > 0.05 {
            let tps = tokens / decodeElapsed
            if tps.isFinite, tps > 0 { return tps }
        }
        return firstPositiveFinite(stats.rawDecodeTokS)
    }

    private static func firstPositiveFinite(_ values: Double?...) -> Double? {
        for value in values {
            guard let value, value.isFinite, value > 0 else { continue }
            return value
        }
        return nil
    }

    private func updatePendingTrace(
        of stream: ChatTurnStream,
        id: String,
        _ mutate: (inout PendingToolTrace) -> Void
    ) {
        guard let index = stream.pendingToolTraces.firstIndex(where: { $0.id == id }) else { return }
        publishTurnState(stream)
        var trace = stream.pendingToolTraces[index]
        mutate(&trace)
        stream.pendingToolTraces[index] = trace
    }

    // MARK: - Turn aggregation (single-card thinking + sources footer)

    /// The slice of the live reasoning document that belongs to the
    /// round currently streaming. Earlier rounds' reasoning stays in
    /// the document (one continuously-growing card) but is already
    /// persisted on earlier messages. The slice is stored VERBATIM -
    /// trimming is only used to decide emptiness, so a single-round
    /// turn persists byte-for-byte what the model emitted.
    private func currentRoundReasoning(of stream: ChatTurnStream) -> String? {
        let full = stream.reasoningText
        guard stream.roundReasoningStartOffset < full.count else { return nil }
        let slice = String(full.dropFirst(stream.roundReasoningStartOffset))
        let isBlank = slice
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .isEmpty
        return isBlank ? nil : slice
    }

    private func appendThinkingRoundSeparatorIfNeeded(of stream: ChatTurnStream) {
        let text = stream.reasoningDocument.rawText
        guard !text.isEmpty, !text.hasSuffix("\n\n") else { return }
        stream.reasoningDocument.append(text.hasSuffix("\n") ? "\n" : "\n\n")
    }

    /// Fold the live think span (if one is open) into the turn total.
    private func closeThinkingSpan(of stream: ChatTurnStream, at end: Date = Date()) {
        guard let start = stream.reasoningStartedAt else { return }
        stream.completedThinkingMs += max(0, Int(end.timeIntervalSince(start) * 1000))
        stream.reasoningStartedAt = nil
    }

    private func accumulateTurnSources(
        into stream: ChatTurnStream,
        toolName: String,
        argumentsJSON: String?,
        resultJSON: String?
    ) {
        let extracted = SourceRecord.extract(
            toolName: toolName,
            argumentsJSON: argumentsJSON,
            resultJSON: resultJSON
        )
        guard !extracted.isEmpty else { return }
        publishTurnState(stream)
        stream.turnSourceAccumulator.append(contentsOf: extracted)
        stream.liveTurnSources = SourceRecord.dedupe(stream.turnSourceAccumulator)
    }

    // MARK: - Stream UI coalescing

    /// Frame-rate range for the streaming reveal display link, from
    /// `StreamCadencePolicy`: up to `120 Hz` on ProMotion panels (floor
    /// `60 Hz`), `60 Hz` on standard panels, or `30 Hz` in Performance mode
    /// (`performanceLock`) to leave WindowServer compositing time to decode.
    static func preferredDisplayLinkFrameRateRange(
        maximumFramesPerSecond: Int,
        performanceLock: Bool = false
    ) -> CAFrameRateRange {
        StreamCadencePolicy.frameRateRange(
            screenMaximumFramesPerSecond: maximumFramesPerSecond,
            performanceLock: performanceLock
        )
    }

    private func updateStreamDisplayLinkFrameRate() {
        guard let link = streamDisplayLink else { return }
        let maxFPS = (NSScreen.main ?? NSScreen.screens.first)?.maximumFramesPerSecond ?? 60
        link.preferredFrameRateRange = Self.preferredDisplayLinkFrameRateRange(
            maximumFramesPerSecond: maxFPS,
            performanceLock: performanceLock
        )
    }

    /// True while at least one active turn has buffered reasoning or content
    /// characters waiting to be revealed on the next vsync tick.
    var hasPendingStreamBuffer: Bool {
        turnStreams.values.contains { !$0.reasoningBuffer.isEmpty || !$0.contentBuffer.isEmpty }
    }

    /// Test-visible pause state of the demand-driven streaming display link.
    var isStreamDisplayLinkPaused: Bool {
        streamDisplayLink?.isPaused ?? true
    }

    /// Pure policy helper: pause the display link only after buffers remain
    /// empty for `displayLinkIdleGraceSeconds` (300 ms), avoiding 0-ms VRR
    /// pause/resume thrash between verify rounds while burning zero idle CPU
    /// during prefill, tool calls, and finished turns.
    static func shouldPauseDisplayLink(
        hasPendingReasoning: Bool,
        hasPendingContent: Bool,
        idleSeconds: Double = displayLinkIdleGraceSeconds
    ) -> Bool {
        guard !hasPendingReasoning && !hasPendingContent else { return false }
        return idleSeconds >= displayLinkIdleGraceSeconds
    }

    private var nominalDisplayLinkFrameInterval: Double {
        let maxFPS = (NSScreen.main ?? NSScreen.screens.first)?.maximumFramesPerSecond ?? 60
        return StreamCadencePolicy.nominalFrameInterval(
            screenMaximumFramesPerSecond: maxFPS,
            performanceLock: performanceLock
        )
    }

    private func resumeStreamFlushLoopIfNeeded(for stream: ChatTurnStream, now: Double) {
        streamDisplayLinkLastActiveUptime = now
        guard let link = streamDisplayLink else { return }
        if link.isPaused {
            let interval = nominalDisplayLinkFrameInterval
            stream.typewriterPacer.noteResumeFromIdle(now: now, frameInterval: interval)
            link.isPaused = false
        }
    }

    private func pauseStreamFlushLoopIfBuffersEmpty(now: Double? = nil, immediate: Bool = false) {
        guard let link = streamDisplayLink, !link.isPaused else { return }
        let hasPendingReasoning = turnStreams.values.contains { !$0.reasoningBuffer.isEmpty }
        let hasPendingContent = turnStreams.values.contains { !$0.contentBuffer.isEmpty }
        let idleSeconds: Double
        if immediate || turnStreams.isEmpty {
            idleSeconds = Self.displayLinkIdleGraceSeconds
        } else {
            let current = now ?? ProcessInfo.processInfo.systemUptime
            idleSeconds = max(0, current - streamDisplayLinkLastActiveUptime)
        }
        if Self.shouldPauseDisplayLink(
            hasPendingReasoning: hasPendingReasoning,
            hasPendingContent: hasPendingContent,
            idleSeconds: idleSeconds
        ) {
            link.isPaused = true
        }
    }

    /// One shared reveal loop drives EVERY in-flight turn stream (the
    /// pacing state itself is per-stream). Started with the first live
    /// turn, demand-paused whenever all buffers are empty (prefill, tool
    /// rounds, inter-round idle gaps), and invalidated when the last turn
    /// settles.
    private func ensureStreamFlushLoop() {
        guard streamDisplayLink == nil, streamFlushTask == nil else { return }
        // Reveal on the DISPLAY clock at the screen's native refresh rate
        // (120 Hz on ProMotion Macs, 60 Hz on standard displays, or 30 Hz
        // when Performance mode is active). Demand-pausing when buffers are
        // empty keeps ProMotion from locking at 120 Hz with zero new bytes,
        // freeing GPU/WindowServer budget for model prefill and decode.
        if let screen = NSScreen.main ?? NSScreen.screens.first {
            streamDisplayLinkTarget.onTick = { [weak self] in
                self?.flushLiveTurnStreams()
            }
            let link = screen.displayLink(
                target: streamDisplayLinkTarget,
                selector: #selector(StreamFlushLinkTarget.tick(_:))
            )
            link.preferredFrameRateRange = Self.preferredDisplayLinkFrameRateRange(
                maximumFramesPerSecond: screen.maximumFramesPerSecond,
                performanceLock: performanceLock
            )
            link.isPaused = !hasPendingStreamBuffer
            link.add(to: .main, forMode: .common)
            streamDisplayLink = link
            return
        }
        // Headless fallback (no attached display; unit tests).
        streamFlushTask = Task { [weak self] in
            while !Task.isCancelled {
                let interval = (self?.performanceLock == true)
                    ? Self.performanceLockStreamFlushInterval
                    : Self.streamFlushInterval
                do {
                    try await Task.sleep(for: interval)
                } catch {
                    return
                }
                self?.flushLiveTurnStreams()
            }
        }
    }

    private func stopStreamFlushLoop() {
        streamDisplayLink?.invalidate()
        streamDisplayLink = nil
        streamDisplayLinkTarget.onTick = {}
        streamDisplayLinkLastActiveUptime = 0
        streamFlushTask?.cancel()
        streamFlushTask = nil
    }

    private func stopStreamFlushLoopIfIdle() {
        guard turnStreams.isEmpty else { return }
        stopStreamFlushLoop()
    }

    private func flushLiveTurnStreams() {
        let now = ProcessInfo.processInfo.systemUptime
        var flushedAny = false
        for stream in turnStreams.values {
            if !stream.reasoningBuffer.isEmpty || !stream.contentBuffer.isEmpty {
                flushedAny = true
                flushStreamingBuffers(of: stream, drainCompletely: false)
            } else {
                stream.typewriterPacer.noteIdleTick(now: now)
            }
        }
        if flushedAny {
            streamDisplayLinkLastActiveUptime = now
        }
        pauseStreamFlushLoopIfBuffersEmpty(now: now, immediate: false)
    }

    // MARK: Typewriter pacing (2026-07-31 founder: "I like it when I can
    // see every individual character typing")
    //
    // The display-cadenced flush loop used to drain the WHOLE arrival buffer each
    // tick, so any main-thread hiccup turned into a multi-word paste -
    // the "vomits five words at a time" feel. Paced mode reveals a
    // bounded slice per tick instead: at steady state it reveals a few
    // characters every 32 ms, and after a stall the backlog drains
    // geometrically (quarter per tick) so catch-up looks like fast
    // typing, not a paste. Bounded latency: steady-state lag is ~70 ms,
    // and backlogs over 4 KB drain whole. Lifecycle flushes (finalize,
    // cancel, error, tool-round handoff) always drain completely -
    // `drainCompletely` defaults to true so only the display-link tick and
    // the mid-event backstop opt into pacing. `MTPLX_STREAM_TYPEWRITER=0`
    // restores the old drain-everything behavior.
    private static let typewriterPacingEnabled: Bool = {
        switch ProcessInfo.processInfo.environment["MTPLX_STREAM_TYPEWRITER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "0", "false", "off", "no": return false
        default: return true
        }
    }()
    private static let typewriterMinRevealCharacters = 3
    /// Per-tick reveal ceiling. Bounds single-frame catch-up after a stall
    /// so a multi-KB backlog still types across frames instead of pasting
    /// whole, while giving 120 Hz / 60 Hz high-TPS (350+ tok/s) bursts ample
    /// headroom without ceiling saturation.
    static let typewriterMaxRevealCharacters = 512

    // Rate-based reveal (streamwar 2026-08-19, re-estimated 2026-09-02):
    // the budget tracks the ARRIVAL rate, not the backlog size, so
    // recovery from a stall looks like the same typing, just briefly
    // faster. The estimate itself lives in `StreamTypewriterPacer`: it is
    // taken over wall-clock time including idle frames and paired with a
    // drain-to-next-arrival deadline, because sampling only on frames
    // that received bytes read a context-copy block (about 110
    // characters in one frame) as thousands of characters per second
    // and pasted it whole: "two lines, freeze, two lines".
    private func typewriterTickBudget(of stream: ChatTurnStream, now: Double) -> Int {
        stream.typewriterPacer.tickBudget(backlog: stream.contentBuffer.count, now: now)
    }

    // Internal (not private) so the regression test can pin the reveal
    // ceiling - the unbounded whole-drain WAS the "vomit" paste.
    static func pacedCut(
        _ buffer: String,
        budget: Int
    ) -> (reveal: String, rest: String) {
        let count = buffer.count
        guard count > typewriterMinRevealCharacters else { return (buffer, "") }
        let reveal = min(
            max(typewriterMinRevealCharacters, budget),
            typewriterMaxRevealCharacters
        )
        guard reveal < count else { return (buffer, "") }
        let rawCut = buffer.index(buffer.startIndex, offsetBy: reveal)
        let cut = alignedMarkdownBoundaryCut(
            in: buffer,
            from: rawCut,
            currentLength: reveal,
            maxLength: min(count, typewriterMaxRevealCharacters)
        )
        if cut >= buffer.endIndex {
            return (buffer, "")
        }
        return (String(buffer[..<cut]), String(buffer[cut...]))
    }

    /// Prevents `pacedCut` from slicing across already-buffered newline breaks
    /// (`\n`, `\n\n`) or Markdown line prefixes (`## `, `- `, `1. `, `> `,
    /// ```` ```lang\n ````). Only looks ahead inside characters ALREADY in
    /// `buffer` (never holds back pending bytes, bounded by `maxLookahead` and
    /// `maxLength`) so paragraph breaks and formatted lines enter cleanly on
    /// one frame with zero dead newline tick and zero raw-syntax prefix flash.
    private static func alignedMarkdownBoundaryCut(
        in buffer: String,
        from rawCut: String.Index,
        currentLength: Int,
        maxLength: Int
    ) -> String.Index {
        let maxLookahead = 12
        let remainingAllowance = min(maxLookahead, max(0, maxLength - currentLength))
        guard remainingAllowance > 0 else { return rawCut }

        // Fast path: scan backward at most 16 chars from `rawCut` for '\n'.
        // Non-newline mid-line reveals exit immediately with zero extra work.
        var scan = rawCut
        var lookedBack = 0
        var lastNewline: String.Index?
        while scan > buffer.startIndex, lookedBack < 16 {
            scan = buffer.index(before: scan)
            lookedBack += 1
            if buffer[scan] == "\n" {
                lastNewline = scan
                break
            }
        }
        guard let newlineIdx = lastNewline else { return rawCut }

        let lineStart = buffer.index(after: newlineIdx)
        let partialLine = buffer[lineStart..<rawCut]
        var cursor = rawCut
        var extra = 0

        func canAdvance() -> Bool {
            cursor < buffer.endIndex && extra < remainingAllowance
        }

        func step() {
            cursor = buffer.index(after: cursor)
            extra += 1
        }

        // Case 1: reveal ended right on '\n' - coalesce consecutive newlines
        // (`\n\n`) and include any already-buffered Markdown prefix + first
        // visible character so no dead tick or blank-line twitch occurs.
        if partialLine.isEmpty {
            while canAdvance(), buffer[cursor] == "\n" || buffer[cursor] == "\r" {
                step()
            }
            guard canAdvance() else { return cursor }
            let nextLineStart = cursor
            if let aligned = advancePastBufferedLinePrefix(
                in: buffer,
                lineStart: nextLineStart,
                from: cursor,
                extraBudget: remainingAllowance - extra
            ) {
                return aligned
            }
            // Plain next line: pull its first visible character into this tick
            // so the new line paints immediately instead of pausing a frame.
            if canAdvance(), buffer[cursor] != "\n", buffer[cursor] != "\r" {
                step()
            }
            return cursor
        }

        // Case 2: reveal landed inside an incomplete Markdown line prefix right
        // after '\n' (e.g. "\n#", "\n-", "\n1.", "\n``", "\n```sw") - advance
        // past the already-buffered completion so the line lands styled at once.
        if let aligned = advancePastBufferedLinePrefix(
            in: buffer,
            lineStart: lineStart,
            from: rawCut,
            extraBudget: remainingAllowance
        ) {
            return aligned
        }
        return rawCut
    }

    /// If `buffer[lineStart...]` begins with a Markdown block prefix whose
    /// completion lies within `extraBudget` characters past `from`, returns
    /// the index just past that prefix (plus 1 body char when appropriate).
    private static func advancePastBufferedLinePrefix(
        in buffer: String,
        lineStart: String.Index,
        from rawCut: String.Index,
        extraBudget: Int
    ) -> String.Index? {
        guard extraBudget > 0 else { return nil }
        let limitIndex = buffer.index(
            rawCut,
            offsetBy: extraBudget,
            limitedBy: buffer.endIndex
        ) ?? buffer.endIndex

        var p = lineStart
        while p < limitIndex, buffer[p] == " " || buffer[p] == "\t" {
            p = buffer.index(after: p)
        }
        guard p < limitIndex else { return nil }
        let first = buffer[p]

        // Heading: 1..6 '#' followed by ' '
        if first == "#" {
            var q = p
            var hashes = 0
            while q < limitIndex, buffer[q] == "#", hashes < 6 {
                hashes += 1
                q = buffer.index(after: q)
            }
            if hashes > 0, q < limitIndex, buffer[q] == " " {
                var end = buffer.index(after: q)
                if end < limitIndex, buffer[end] != "\n", buffer[end] != "\r" {
                    end = buffer.index(after: end)
                }
                return end > rawCut ? end : nil
            }
            return nil
        }

        // Code fence line: "```...(\n)" - include full fence line atomically.
        if first == "`" {
            var q = p
            var ticks = 0
            while q < limitIndex, buffer[q] == "`", ticks < 3 {
                ticks += 1
                q = buffer.index(after: q)
            }
            if ticks == 3 {
                while q < limitIndex, buffer[q] != "\n" {
                    q = buffer.index(after: q)
                }
                if q < limitIndex, buffer[q] == "\n" {
                    let end = buffer.index(after: q)
                    return end > rawCut ? end : nil
                }
            }
            return nil
        }

        // Bullet (`- `, `* `, `+ `) or horizontal rule (`---`, `***`, `___`)
        if first == "-" || first == "*" || first == "_" || first == "+" {
            let afterFirst = buffer.index(after: p)
            if first != "_", afterFirst < limitIndex, buffer[afterFirst] == " " {
                var end = buffer.index(after: afterFirst)
                if end < limitIndex, buffer[end] != "\n", buffer[end] != "\r" {
                    end = buffer.index(after: end)
                }
                return end > rawCut ? end : nil
            }
            if first != "+" {
                var q = p
                var count = 0
                while q < limitIndex, buffer[q] == first {
                    count += 1
                    q = buffer.index(after: q)
                }
                if count >= 3, q > rawCut {
                    return q
                }
            }
            return nil
        }

        // Blockquote: `> ` (up to 3 levels)
        if first == ">" {
            var q = p
            var depth = 0
            while q < limitIndex, buffer[q] == ">", depth < 3 {
                depth += 1
                q = buffer.index(after: q)
                while q < limitIndex, buffer[q] == " " {
                    q = buffer.index(after: q)
                }
            }
            if q < limitIndex, buffer[q] != "\n", buffer[q] != "\r" {
                q = buffer.index(after: q)
            }
            return q > rawCut ? q : nil
        }

        // Ordered list: 1..3 digits + '.' or ')' + ' '
        if first.isASCII && first.isNumber {
            var q = p
            var digits = 0
            while q < limitIndex, buffer[q].isASCII && buffer[q].isNumber, digits < 3 {
                digits += 1
                q = buffer.index(after: q)
            }
            if digits > 0, q < limitIndex, buffer[q] == "." || buffer[q] == ")" {
                let afterDelim = buffer.index(after: q)
                if afterDelim < limitIndex, buffer[afterDelim] == " " {
                    var end = buffer.index(after: afterDelim)
                    if end < limitIndex, buffer[end] != "\n", buffer[end] != "\r" {
                        end = buffer.index(after: end)
                    }
                    return end > rawCut ? end : nil
                }
            }
        }

        return nil
    }

    private func flushStreamingBuffers(of stream: ChatTurnStream, drainCompletely: Bool = true) {
        let paced = Self.typewriterPacingEnabled && !drainCompletely
        var drainedBytes = 0
        let probeEnabled = uiPerfProbe.enabled
        let applyStarted = (probeEnabled || paced)
            ? ProcessInfo.processInfo.systemUptime
            : 0
        if !stream.reasoningBuffer.isEmpty {
            // Reasoning is diagnostic plain text, so show the daemon's real
            // cadence. Quarter-buffer "typewriter" recovery made thought
            // output alternately crawl and burst even while production was
            // steady; one display-cadenced drain is ordered and still bounds
            // paint work to the display-cadence flush loop.
            let delta = stream.reasoningBuffer
            stream.reasoningBuffer = ""
            drainedBytes += delta.utf8.count
            stream.reasoningDocument.append(delta)
        }
        var oldestArrivalBeforeCut: Double?
        if !stream.contentBuffer.isEmpty {
            oldestArrivalBeforeCut = stream.oldestBufferedArrivalUptime
            let delta: String
            if paced {
                let cut = Self.pacedCut(
                    stream.contentBuffer,
                    budget: typewriterTickBudget(
                        of: stream,
                        now: applyStarted
                    )
                )
                delta = cut.reveal
                stream.contentBuffer = cut.rest
                if stream.contentBuffer.isEmpty {
                    stream.typewriterPacer.noteDrainedAll()
                } else {
                    stream.typewriterPacer.noteRevealed(chars: delta.count)
                }
            } else {
                delta = stream.contentBuffer
                stream.contentBuffer = ""
                stream.typewriterPacer.noteDrainedAll()
            }
            drainedBytes += delta.utf8.count
            stream.contentDocument.append(delta)
        } else if paced {
            stream.typewriterPacer.noteIdleTick(now: applyStarted)
        }
        if drainCompletely {
            pauseStreamFlushLoopIfBuffersEmpty(immediate: true)
        }
        if probeEnabled, drainedBytes > 0 {
            let finishedAt = ProcessInfo.processInfo.systemUptime
            let applyMs = (finishedAt - applyStarted) * 1000
            let lagMs = oldestArrivalBeforeCut.map { max(0, (finishedAt - $0) * 1000) } ?? 0
            uiPerfProbe.flushApplied(
                drainedBytes: drainedBytes,
                applyMs: applyMs,
                blocksAfter: stream.contentDocument.blocks.count
                    + stream.reasoningDocument.blocks.count,
                linesFinalizedTotal: stream.contentDocument.liveFinalizedCount
                    + stream.reasoningDocument.liveFinalizedCount,
                mergesTotal: stream.contentDocument.liveSegmentMergeCount
                    + stream.reasoningDocument.liveSegmentMergeCount,
                backlogChars: stream.contentBuffer.count,
                lagMs: lagMs
            )
        }
    }

    private func flushLeakedThinkingSplitter(of stream: ChatTurnStream) {
        let split = stream.leakedThinkingSplitter.finish()
        appendStreamingReasoning(split.reasoning, to: stream)
        appendStreamingContent(split.content, to: stream)
    }

    // MARK: - Persistence helpers

    @discardableResult
    private func persistAssistantTurn(
        of stream: ChatTurnStream,
        finishReason: String,
        usage: ChatUsage?,
        stats: ChatStreamStats?,
        toolCalls: [AccumulatingToolCall],
        traces: [PendingToolTrace],
        publishImmediately: Bool = true,
        reasoningOverride: String?,
        sourcesJSON: String? = nil,
        thinkingTimeMs: Int? = nil
    ) -> ChatMessage {
        let conversation = stream.conversation
        let toolCallRecords = toolCalls.map { call in
            ToolCallRecord(id: call.id, name: call.name, arguments: call.arguments)
        }
        let toolCallsJSON: String?
        if toolCallRecords.isEmpty {
            toolCallsJSON = nil
        } else if let data = try? JSONEncoder().encode(toolCallRecords),
            let str = String(data: data, encoding: .utf8)
        {
            toolCallsJSON = str
        } else {
            toolCallsJSON = nil
        }

        let chatStats = ChatTurnStats(
            rawDecodeTokS: stats?.rawDecodeTokS,
            displayDecodeTokS: stats?.displayDecodeTokS,
            promptTokens: usage?.promptTokens,
            completionTokens: usage?.completionTokens,
            ttftS: stats?.ttftS,
            acceptedByDepth: stats?.acceptedByDepth,
            draftedByDepth: stats?.draftedByDepth,
            verifyCalls: stats?.verifyCalls,
            verifyTimeS: stats?.verifyTimeS,
            thinkingTimeMs: thinkingTimeMs
        )
        let statsJSON: String? = {
            guard let data = try? JSONEncoder().encode(chatStats),
                let str = String(data: data, encoding: .utf8)
            else { return nil }
            return str
        }()

        // The live reasoning document accumulates across tool rounds
        // (single-card UI); each persisted message stores only its own
        // round's slice via `reasoningOverride` so replays and the
        // grouped transcript never double-count a round. Content is
        // read from the STREAM being persisted - never the visible
        // conversation's mirror (issue #324).
        let reasoning = reasoningOverride
        let message = ChatMessage(
            role: .assistant,
            visibleContent: stream.contentText,
            reasoningContent: reasoning,
            toolCallsJSON: toolCallsJSON,
            statsJSON: statsJSON,
            finishReason: finishReason,
            turnGroupID: stream.turnID,
            sourcesJSON: sourcesJSON,
            createdAt: Date(),
            conversation: conversation
        )
        context.insert(message)
        conversation.messages.append(message)
        conversation.updatedAt = message.createdAt
        for trace in traces {
            persistToolTrace(
                on: message,
                id: trace.id,
                name: trace.name,
                argumentsJSON: nil,
                resultJSON: nil,
                status: trace.status
            )
        }
        saveContext()
        if publishImmediately {
            refreshVisibleMessages()
            refreshConversations()
        }
        return message
    }

    private func persistToolTrace(
        on message: ChatMessage,
        id: String,
        name: String,
        argumentsJSON: String?,
        resultJSON: String?,
        status: ToolTraceStatus
    ) {
        let trace = ToolTraceRecord(
            id: UUID(),
            name: name,
            status: status,
            argumentsJSON: argumentsJSON,
            resultJSON: resultJSON,
            startedAt: Date(),
            completedAt: status == .pending ? nil : Date(),
            message: message
        )
        context.insert(trace)
        message.toolTraces.append(trace)
    }

    /// End-of-life for a turn stream: drain what's left into its
    /// documents, deregister it (its conversation's live surface goes
    /// idle), and stash the held decode summary. The stream object
    /// itself - documents included - simply dies with its last
    /// reference; nothing shared needs resetting anymore.
    private func finalizeTurnUI(of stream: ChatTurnStream) {
        publishTurnState(stream)
        flushStreamingBuffers(of: stream)
        if isRegistered(stream) {
            turnStreams[stream.conversationID] = nil
        }
        if case .held = stream.decodeReading {
            heldDecodeReadings[stream.conversationID] = stream.decodeReading
        }
        syncLiveDecodeObservable()
        stopStreamFlushLoopIfIdle()
        uiPerfProbe.turnEnded(requestId: stream.requestId)
        stream.task = nil
    }

    /// Persists whatever the interrupted turn produced. `failure` is
    /// the daemon's own message for a server-reported error; it rides
    /// in `statsJSON` so the settled bubble can read "Failed: <message>".
    private func finalizePartialAssistantTurn(
        of stream: ChatTurnStream,
        reason: String,
        failure: ChatTurnFailure? = nil
    ) {
        let conversation = stream.conversation
        flushLeakedThinkingSplitter(of: stream)
        flushStreamingBuffers(of: stream)
        closeThinkingSpan(of: stream)
        var partialMessage: ChatMessage?
        let content = stream.contentText
        let roundReasoning = currentRoundReasoning(of: stream)
        if !content.isEmpty || roundReasoning != nil {
            // Store only the interrupted ROUND's reasoning - earlier
            // rounds of this turn were already persisted on their own
            // messages, and the shared turnGroupID re-unites them in
            // the transcript.
            let message = ChatMessage(
                role: .assistant,
                visibleContent: content,
                reasoningContent: roundReasoning,
                statsJSON: ChatTurnFailure.statsJSON(stats: nil, failure: failure),
                finishReason: reason,
                turnGroupID: stream.turnID,
                sourcesJSON: SourceRecord.encodeJSON(stream.liveTurnSources),
                createdAt: Date(),
                conversation: conversation
            )
            context.insert(message)
            conversation.messages.append(message)
            conversation.updatedAt = message.createdAt
            saveContext()
            partialMessage = message
        }
        if let partialMessage {
            publishVisibleMessages(for: conversation, ensuring: partialMessage)
        } else if current?.id == conversation.id {
            refreshVisibleMessages(preferRelationshipFirst: true)
        }
        refreshConversations()
        finalizeTurnUI(of: stream)
    }

    private func handleStreamError(_ error: Error, stream: ChatTurnStream) {
        var reportedError: ChatError
        switch error {
        case let chatError as MTPLXChatClientError:
            switch chatError {
            case .unauthorized: reportedError = .unauthorized
            case .daemonUnreachable:
                // Daemon-level state: surface app-wide regardless of
                // which conversation's stream tripped it.
                onDaemonUnreachable()
                reportedError = .daemonStopped
            case .httpStatus(let code, let body): reportedError = .http(code, body)
            case .bodyEncodingFailed: reportedError = .malformedRequest
            case .invalidResponse: reportedError = .streamLost
            }
        case let urlError as URLError where urlError.code == .networkConnectionLost:
            // The transport reported the cut itself (the other way a
            // dying daemon shows up); same outcome as a silent end.
            reportedError = .streamLost
        default:
            reportedError = .unknown(error.localizedDescription)
        }
        // The error banner is per-surface UI: show it only when the
        // failing stream's conversation is the visible one. A
        // background failure still persists its partial below with
        // finishReason "error", so the transcript shows the truncation
        // when the user returns.
        if stream.conversationID == current?.id {
            lastError = reportedError
        }
        finalizePartialAssistantTurn(
            of: stream,
            reason: reportedError == .streamLost ? Self.streamLostFinishReason : "error"
        )
    }

    /// Finish reason persisted for a reply the daemon never finished:
    /// the bytes stopped with no terminal chunk. Distinct from "error"
    /// (the daemon said why) and "cancelled" (the user stopped it).
    nonisolated public static let streamLostFinishReason = "incomplete"

    /// The byte stream ended with no terminal chunk and no transport
    /// error. Keep the partial, persist it as incomplete, and offer
    /// Retry - never file it as a completed answer.
    private func handleStreamLost(stream: ChatTurnStream) {
        if stream.conversationID == current?.id {
            lastError = .streamLost
        }
        finalizePartialAssistantTurn(of: stream, reason: Self.streamLostFinishReason)
    }

    /// The daemon's own failure frame (`finish_reason: "error"`). Same
    /// surface rules as a transport error - banner only for the visible
    /// conversation, partial persisted with finishReason "error" - plus
    /// the server's message, persisted so the transcript can show it.
    private func handleServerFailure(_ message: String, stream: ChatTurnStream) {
        if stream.conversationID == current?.id {
            lastError = .server(message)
        }
        finalizePartialAssistantTurn(
            of: stream,
            reason: "error",
            failure: ChatTurnFailure(errorMessage: message)
        )
    }

    // MARK: - Glue

    private func refreshVisibleMessages(preferRelationshipFirst: Bool = false) {
        guard let current else {
            visibleMessages = []
            return
        }
        visibleMessages = loadMessages(for: current, preferRelationshipFirst: preferRelationshipFirst)
    }

    private func publishVisibleMessages(
        for conversation: ChatConversation,
        ensuring message: ChatMessage
    ) {
        guard current?.id == conversation.id else { return }
        var loaded = loadMessages(for: conversation, preferRelationshipFirst: true)
        if !loaded.contains(where: { $0.id == message.id }) {
            loaded.append(message)
            loaded.sort { $0.createdAt < $1.createdAt }
        }
        visibleMessages = loaded
    }

    private func loadMessages(
        for conversation: ChatConversation,
        preferRelationshipFirst: Bool = false
    ) -> [ChatMessage] {
        let conversationID = conversation.id
        let relationshipMessages = conversation.messages.sorted { $0.createdAt < $1.createdAt }
        if preferRelationshipFirst, !relationshipMessages.isEmpty {
            return uniqueSortedMessages(relationshipMessages)
        }

        var candidates = relationshipMessages

        let idDescriptor = FetchDescriptor<ChatMessage>(
            predicate: #Predicate<ChatMessage> { message in
                message.conversationID == conversationID
            },
            sortBy: [SortDescriptor(\.createdAt)]
        )
        if let fetchedByID = try? context.fetch(idDescriptor) {
            candidates.append(contentsOf: fetchedByID)
        }

        let relationshipDescriptor = FetchDescriptor<ChatMessage>(
            predicate: #Predicate<ChatMessage> { message in
                message.conversation?.id == conversationID
            },
            sortBy: [SortDescriptor(\.createdAt)]
        )
        if let fetchedByRelationship = try? context.fetch(relationshipDescriptor) {
            candidates.append(contentsOf: fetchedByRelationship)
        }

        let merged = uniqueSortedMessages(candidates)
        if !merged.isEmpty {
            return merged
        }

        let allDescriptor = FetchDescriptor<ChatMessage>(
            sortBy: [SortDescriptor(\.createdAt)]
        )
        let allMessages = (try? context.fetch(allDescriptor)) ?? []
        return uniqueSortedMessages(
            allMessages.filter { message in
                message.conversationID == conversationID
                    || message.conversation?.id == conversationID
            }
        )
    }

    private func uniqueSortedMessages(_ messages: [ChatMessage]) -> [ChatMessage] {
        var seen = Set<UUID>()
        return messages
            .sorted {
                if $0.createdAt == $1.createdAt {
                    return $0.id.uuidString < $1.id.uuidString
                }
                return $0.createdAt < $1.createdAt
            }
            .filter { message in
                if seen.contains(message.id) { return false }
                seen.insert(message.id)
                return true
            }
    }

    private func saveContext() {
        do {
            try context.save()
        } catch {
            lastError = .unknown("Persist failed: \(error.localizedDescription)")
        }
    }

    // MARK: - Static helpers

    private static func buildAttachmentContext(attachments: [ChatAttachment]) -> String {
        guard !attachments.isEmpty else { return "" }
        return attachments
            .filter(isSendableAttachment)
            .map { attachment in
                "[Attached file: \(attachment.filename)]\n\(attachment.extractedText)\n[End of attachment]"
            }
            .joined(separator: "\n\n")
    }

    private static func fullUserContent(for message: ChatMessage) -> String {
        // The store keeps no order; the strip they were sent from is oldest first.
        let attachmentText = buildAttachmentContext(
            attachments: message.attachments.sorted { $0.createdAt < $1.createdAt })
        guard !attachmentText.isEmpty else { return message.visibleContent }
        let text = message.visibleContent.trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? attachmentText : "\(message.visibleContent)\n\n\(attachmentText)"
    }

    private static func isSendableAttachment(_ attachment: ChatAttachment) -> Bool {
        attachment.imageData != nil
            || !attachment.extractedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    nonisolated private static func imageAttachment(from url: URL) throws -> ExtractedAttachment {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw FileExtractorError.unreadable(
                filename: url.lastPathComponent,
                reason: error.localizedDescription
            )
        }
        return try imageAttachment(data: data, filename: url.lastPathComponent)
    }

    /// One implementation for an image file and for pasted image bytes:
    /// the size cap, the decodability check and the redraw live here only.
    /// The bytes say what the picture is, not the file's name: a photo
    /// from an iPhone is HEIC, also when something called it .jpg.
    nonisolated private static func imageAttachment(
        data: Data,
        filename: String
    ) throws -> ExtractedAttachment {
        guard data.count <= imageAttachmentMaxBytes else {
            throw FileExtractorError.unreadable(
                filename: filename,
                reason: tr("image exceeds the 20MB attachment limit")
            )
        }
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
            CGImageSourceGetCount(source) > 0,
            let type = (CGImageSourceGetType(source) as String?).flatMap({ UTType($0) }),
            case let png = redrawnImageData(source, evenIfItFits: !serverImageTypes.contains(type)),
            png != nil || serverImageTypes.contains(type)
        else {
            throw FileExtractorError.unreadable(
                filename: filename,
                reason: tr("not a readable image")
            )
        }
        return ExtractedAttachment(
            filename: filename,
            mimeType: png != nil ? "image/png" : type.preferredMIMEType ?? "image/png",
            sizeBytes: (png ?? data).count,
            extractedText: "",
            imageData: png ?? data
        )
    }

    /// The picture as PNG, at most the max dimension on a side and turned
    /// the way it was taken. Nil when it already fits (keep the original
    /// bytes and format), unless `evenIfItFits`.
    nonisolated private static func redrawnImageData(_ source: CGImageSource, evenIfItFits: Bool) -> Data? {
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let width = (properties?[kCGImagePropertyPixelWidth] as? Int) ?? 0
        let height = (properties?[kCGImagePropertyPixelHeight] as? Int) ?? 0
        guard evenIfItFits || max(width, height) > imageAttachmentMaxDimension else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: imageAttachmentMaxDimension,
            kCGImageSourceCreateThumbnailWithTransform: true,
        ]
        guard let thumbnail = CGImageSourceCreateThumbnailAtIndex(
            source, 0, options as CFDictionary
        ) else {
            return nil
        }
        let output = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            output, "public.png" as CFString, 1, nil
        ) else {
            return nil
        }
        CGImageDestinationAddImage(destination, thumbnail, nil)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return output as Data
    }

    private static func imageDataURLs(for message: ChatMessage) -> [String]? {
        let urls = message.attachments
            .filter { $0.imageData != nil }
            .sorted { $0.createdAt < $1.createdAt }
            .compactMap { attachment -> String? in
                guard let data = attachment.imageData else { return nil }
                return "data:\(attachment.mimeType);base64,\(data.base64EncodedString())"
            }
        return urls.isEmpty ? nil : urls
    }

    static func buildRequestMessages(
        from persisted: [ChatMessage],
        overrideLastUserContent: String?,
        systemPrompt: String? = nil
    ) -> [ChatRequestMessage] {
        var output: [ChatRequestMessage] = []
        if let prompt = MTPLXAppConfiguration.normalizedChatSystemPrompt(systemPrompt) {
            output.append(ChatRequestMessage(role: "system", content: prompt))
        }
        for (index, message) in persisted.enumerated() {
            switch message.role {
            case .user:
                // Every turn sends what the first one sent, attachments included: a
                // follow-up asks about the same document, and the server goes on from
                // the chat it kept only while the words before are the same.
                let isLast = (index == persisted.count - 1)
                let content = (isLast ? overrideLastUserContent : nil) ?? fullUserContent(for: message)
                output.append(
                    ChatRequestMessage(
                        role: "user",
                        content: content,
                        imageDataURLs: Self.imageDataURLs(for: message)
                    )
                )
            case .assistant:
                output.append(assistantRequestMessage(from: message))
            case .tool:
                output.append(
                    ChatRequestMessage(
                        role: "tool",
                        content: compactToolResultContent(message.visibleContent),
                        toolCallId: message.toolCallId
                    )
                )
            case .system:
                output.append(ChatRequestMessage(role: "system", content: message.visibleContent))
            }
        }
        return compactRequestMessagesIfNeeded(output)
    }

    static func buildRetryRequestMessages(
        from persisted: [ChatMessage],
        retrying userMessage: ChatMessage,
        fullUserContent: String,
        systemPrompt: String? = nil
    ) -> [ChatRequestMessage] {
        guard let retryIndex = persisted.lastIndex(where: { $0.id == userMessage.id }) else {
            return []
        }
        let retryWindow = Array(persisted.prefix(through: retryIndex))
        return buildRequestMessages(
            from: retryWindow,
            overrideLastUserContent: fullUserContent,
            systemPrompt: systemPrompt
        )
    }

    private static func compactRequestMessagesIfNeeded(
        _ messages: [ChatRequestMessage]
    ) -> [ChatRequestMessage] {
        guard requestCharacterCount(messages) > requestContextCharacterBudget else {
            return messages
        }

        let verbatimStart = max(0, messages.count - requestRecentVerbatimMessageCount)
        var compacted = messages.enumerated().map { index, message in
            index < verbatimStart ? compactHistoricalRequestMessage(message) : message
        }
        var omittedCount = 0

        while requestCharacterCount(compacted) > requestContextCharacterBudget,
              compacted.count > requestRecentVerbatimMessageCount {
            guard let removalIndex = compacted.indices.first(where: { index in
                index < compacted.count - requestRecentVerbatimMessageCount
                    && compacted[index].role != "system"
            }) else {
                break
            }
            compacted.remove(at: removalIndex)
            omittedCount += 1
        }

        if omittedCount > 0 {
            let insertIndex = compacted.firstIndex(where: { $0.role != "system" }) ?? compacted.endIndex
            compacted.insert(
                ChatRequestMessage(
                    role: "system",
                    content: "Earlier conversation turns were omitted from this request to keep local chat responsive. The full transcript remains visible in the app."
                ),
                at: insertIndex
            )
        }
        return compacted
    }

    private static func compactHistoricalRequestMessage(
        _ message: ChatRequestMessage
    ) -> ChatRequestMessage {
        if message.role == "system" {
            return message
        }
        var copy = message
        guard let content = message.content, !content.isEmpty else {
            return copy
        }
        let withoutLargeCode: String
        if message.role == "assistant" {
            withoutLargeCode = compactCodeFences(in: content)
        } else {
            withoutLargeCode = content
        }
        copy.content = clampHistoricalContent(withoutLargeCode)
        return copy
    }

    private static func requestCharacterCount(_ messages: [ChatRequestMessage]) -> Int {
        messages.reduce(0) { total, message in
            let contentCount = message.content?.count ?? 0
            let toolCallCount = message.toolCalls?.reduce(0) { partial, call in
                partial + call.function.arguments.count + call.function.name.count
            } ?? 0
            return total + contentCount + toolCallCount
        }
    }

    private static func clampHistoricalContent(_ content: String) -> String {
        guard content.count > requestHistoricalContentLimit else { return content }
        let headCount = requestHistoricalContentLimit / 2
        let tailCount = requestHistoricalContentLimit - headCount
        let omitted = max(0, content.count - requestHistoricalContentLimit)
        return """
        \(content.prefix(headCount))

        [omitted \(omitted) historical characters]

        \(content.suffix(tailCount))
        """
    }

    static func compactToolResultContent(_ content: String) -> String {
        guard content.count > requestToolResultContentLimit else { return content }
        if let compactedJSON = compactToolResultJSON(content) {
            return compactedJSON.count > requestToolResultContentLimit
                ? clampToolResultContent(compactedJSON)
                : compactedJSON
        }
        return clampToolResultContent(content)
    }

    private static func compactToolResultJSON(_ content: String) -> String? {
        guard let data = content.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data),
              let dictionary = object as? [String: Any]
        else {
            return nil
        }

        var compacted: [String: Any] = [
            "compact_notice": "Tool result compacted from \(content.count) characters to keep local chat responsive."
        ]
        for key in ["query", "url", "title", "host"] {
            if let value = dictionary[key] as? String, !value.isEmpty {
                compacted[key] = value
            }
        }

        if let results = dictionary["results"] as? [[String: Any]], !results.isEmpty {
            compacted["results"] = results.prefix(requestToolResultMaxResults).map(compactToolSearchResult)
            if results.count > requestToolResultMaxResults {
                compacted["omitted_results"] = results.count - requestToolResultMaxResults
            }
        }

        if let content = dictionary["content"] as? String, !content.isEmpty {
            compacted["content_excerpt"] = excerptToolText(content)
            let omitted = max(0, content.count - requestToolResultExcerptLimit)
            if omitted > 0 {
                compacted["content_omitted_chars"] = omitted
            }
        }

        guard compacted.count > 1,
              let compactedData = try? JSONSerialization.data(
                withJSONObject: compacted,
                options: [.sortedKeys]
              )
        else {
            return nil
        }
        return String(data: compactedData, encoding: .utf8)
    }

    private static func compactToolSearchResult(_ result: [String: Any]) -> [String: Any] {
        var compacted: [String: Any] = [:]
        for key in ["title", "url", "host", "snippet"] {
            if let value = result[key] as? String, !value.isEmpty {
                compacted[key] = value
            }
        }
        if let pageContent = result["page_content"] as? String, !pageContent.isEmpty {
            compacted["page_excerpt"] = excerptToolText(pageContent)
            let omitted = max(0, pageContent.count - requestToolResultExcerptLimit)
            if omitted > 0 {
                compacted["page_content_omitted_chars"] = omitted
            }
        }
        return compacted
    }

    private static func excerptToolText(_ content: String) -> String {
        let cleanedLines = content
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { line in
                guard !line.isEmpty else { return false }
                if line.hasPrefix("--") || line.hasPrefix(".") || line.hasPrefix("#") {
                    return false
                }
                if line.contains("{") || line.contains("}") || line.contains("var(") {
                    return false
                }
                return true
            }
        let cleaned = cleanedLines.isEmpty
            ? content.trimmingCharacters(in: .whitespacesAndNewlines)
            : cleanedLines.joined(separator: "\n")
        guard cleaned.count > requestToolResultExcerptLimit else {
            return cleaned
        }
        return String(cleaned.prefix(requestToolResultExcerptLimit))
    }

    private static func clampToolResultContent(_ content: String) -> String {
        guard content.count > requestToolResultContentLimit else { return content }
        let headCount = requestToolResultContentLimit / 2
        let tailCount = requestToolResultContentLimit - headCount
        let omitted = max(0, content.count - requestToolResultContentLimit)
        return """
        \(content.prefix(headCount))

        [omitted \(omitted) tool result characters to keep local chat responsive]

        \(content.suffix(tailCount))
        """
    }

    private static func compactCodeFences(in source: String) -> String {
        guard source.contains("```") else { return source }
        var result = ""
        var cursor = source.startIndex

        while cursor < source.endIndex {
            guard let openingFence = source.range(of: "```", range: cursor..<source.endIndex) else {
                result.append(contentsOf: source[cursor..<source.endIndex])
                break
            }

            result.append(contentsOf: source[cursor..<openingFence.upperBound])
            let languageStart = openingFence.upperBound
            guard let languageEnd = source[languageStart...].firstIndex(of: "\n") else {
                result.append(contentsOf: source[languageStart..<source.endIndex])
                break
            }

            let rawLanguage = String(source[languageStart..<languageEnd])
            result.append(rawLanguage)
            result.append("\n")
            let bodyStart = source.index(after: languageEnd)
            let closingFence = source.range(of: "```", range: bodyStart..<source.endIndex)
            let bodyEnd = closingFence?.lowerBound ?? source.endIndex
            let code = source[bodyStart..<bodyEnd]
            let languageLabel = rawLanguage.trimmingCharacters(in: .whitespacesAndNewlines)
            let label = languageLabel.isEmpty ? "code" : languageLabel

            if code.count > requestHistoricalContentLimit {
                result.append("[omitted historical \(label) code block, \(code.count) characters]\n")
            } else {
                result.append(contentsOf: code)
            }

            if let closingFence {
                result.append("```")
                cursor = closingFence.upperBound
            } else {
                cursor = source.endIndex
            }
        }

        return result
    }

    private static func assistantRequestMessage(from message: ChatMessage) -> ChatRequestMessage {
        var toolCalls: [ChatRequestToolCall]? = nil
        if let json = message.toolCallsJSON,
            let data = json.data(using: .utf8),
            let records = try? JSONDecoder().decode([ToolCallRecord].self, from: data),
            !records.isEmpty
        {
            toolCalls = records.map { record in
                ChatRequestToolCall(
                    id: record.id,
                    function: ChatRequestToolCallFunction(
                        name: record.name,
                        arguments: record.arguments
                    )
                )
            }
        }
        return ChatRequestMessage(
            role: "assistant",
            content: message.visibleContent.isEmpty ? nil : message.visibleContent,
            toolCalls: toolCalls
        )
    }

    private static func streamingPhase(forTool name: String) -> StreamingPhase {
        switch name {
        case "web_search": return .searching
        case "fetch_url": return .reading
        default: return .answering
        }
    }

    private static func shortArgsSubtitle(for call: AccumulatingToolCall) -> String {
        switch call.name {
        case "web_search":
            if let data = call.arguments.data(using: .utf8),
                let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let query = dict["query"] as? String, !query.isEmpty
            {
                return tr("Searching: %@", query)
            }
            return tr("Searching")
        case "fetch_url":
            if let data = call.arguments.data(using: .utf8),
                let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let url = dict["url"] as? String, !url.isEmpty
            {
                return url
            }
            return tr("Reading URL")
        default:
            return call.name.replacingOccurrences(of: "_", with: " ")
        }
    }

    private static func liveDetail(for toolName: String) -> String {
        switch toolName {
        case "web_search": return tr("Querying DuckDuckGo + Brave…")
        case "fetch_url": return tr("Fetching page content…")
        default: return tr("Running tool…")
        }
    }

    /// Truthful tool-result payload for a call the app did NOT execute
    /// (#349). Internal (not private) so the regression test can pin that a
    /// skipped call always produces a non-empty, explanatory result - an
    /// empty string here is exactly the "tool calls going out into the void"
    /// bug.
    static func unexecutedToolResultJSON(toolName: String) -> String {
        let name = toolName.isEmpty ? "unknown" : toolName
        let note =
            "MTPLX chat did not execute this call: the turn's tool phase was "
            + "already closed. There is no output to wait for. Answer from "
            + "what you already have, and if the task needs file or terminal "
            + "access, tell the user this chat cannot provide it."
        let payload: [String: Any] = [
            "error": "tool_not_executed",
            "tool": name,
            "note": note,
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
            let text = String(data: data, encoding: .utf8), !text.isEmpty
        else {
            return "{\"error\":\"tool_not_executed\",\"note\":\"MTPLX chat did not execute this call.\"}"
        }
        return text
    }

    /// Activity-strip caption for a failed call: a localised label for
    /// what failed, then the reason as the tool reported it.
    static func failureDetail(_ failure: ChatToolFailure) -> String {
        switch failure.kind {
        case .searchFailed, .emptyQuery:
            return tr("Search failed: %@", failure.detail)
        case .fetchFailed, .invalidURL:
            return tr("Fetch failed: %@", failure.detail)
        case .unknownTool:
            return tr("Tool failed: %@", failure.detail)
        }
    }

    private static func shortResultDetail(for toolName: String, json: String) -> String {
        guard let data = json.data(using: .utf8),
            let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return tr("Done") }
        if let error = dict["error"] as? String {
            return tr("Error: %@", error)
        }
        switch toolName {
        case "web_search":
            if let results = dict["results"] as? [[String: Any]] {
                let titles = results.prefix(3)
                    .compactMap { $0["title"] as? String }
                    .joined(separator: " · ")
                return tr("Found %lld results: %@", results.count, titles)
            }
            return tr("Done")
        case "fetch_url":
            if let title = dict["title"] as? String, !title.isEmpty {
                return tr("Read: %@", title)
            }
            return tr("Read")
        default:
            return tr("Done")
        }
    }
}

// MARK: - Internal accumulator

// Internal (not private): `ChatTurnStream` carries the per-round
// accumulator and splitter for its turn.
struct AccumulatingToolCall: Sendable {
    var id: String
    var name: String
    var arguments: String
}

struct ChatThinkingTagSplitter {
    struct Split {
        var reasoning = ""
        var content = ""
    }

    private static let openTag = "<think>"
    private static let closeTag = "</think>"

    private var pending = ""
    private var insideThinking = false

    mutating func reset() {
        pending = ""
        insideThinking = false
    }

    mutating func feed(_ fragment: String) -> Split {
        guard !fragment.isEmpty else { return Split() }
        pending.append(fragment)
        return drain(flush: false)
    }

    mutating func finish() -> Split {
        drain(flush: true)
    }

    private mutating func drain(flush: Bool) -> Split {
        var split = Split()
        while !pending.isEmpty {
            if insideThinking {
                if let close = pending.range(of: Self.closeTag, options: [.caseInsensitive]) {
                    split.reasoning.append(contentsOf: pending[..<close.lowerBound])
                    pending.removeSubrange(..<close.upperBound)
                    insideThinking = false
                    continue
                }
                if flush {
                    split.reasoning.append(pending)
                    pending.removeAll()
                    break
                }
                Self.emitPrefix(
                    of: &pending,
                    holdingPossiblePrefixOf: Self.closeTag,
                    into: &split.reasoning
                )
            } else {
                if let open = pending.range(of: Self.openTag, options: [.caseInsensitive]) {
                    split.content.append(contentsOf: pending[..<open.lowerBound])
                    pending.removeSubrange(..<open.upperBound)
                    insideThinking = true
                    continue
                }
                if flush {
                    split.content.append(pending)
                    pending.removeAll()
                    break
                }
                Self.emitPrefix(
                    of: &pending,
                    holdingPossiblePrefixOf: Self.openTag,
                    into: &split.content
                )
            }
            break
        }
        return split
    }

    private static func emitPrefix(
        of buffer: inout String,
        holdingPossiblePrefixOf tag: String,
        into output: inout String
    ) {
        let hold = holdCount(in: buffer, tag: tag)
        guard hold < buffer.count else { return }
        let emitEnd = buffer.index(buffer.endIndex, offsetBy: -hold)
        output.append(contentsOf: buffer[..<emitEnd])
        buffer.removeSubrange(..<emitEnd)
    }

    private static func holdCount(in text: String, tag: String) -> Int {
        let lowerText = text.lowercased()
        let lowerTag = tag.lowercased()
        let maxHold = min(max(lowerTag.count - 1, 0), lowerText.count)
        guard maxHold > 0 else { return 0 }
        for count in stride(from: maxHold, through: 1, by: -1) {
            if lowerTag.hasPrefix(String(lowerText.suffix(count))) {
                return count
            }
        }
        return 0
    }
}

/// CADisplayLink requires an NSObject target; ChatViewModel is a plain
/// ObservableObject. The link retains this target, the closure holds the
/// view model weakly, and stopStreamFlushLoop's invalidate() releases the
/// link's retain - no cycles. The link is added to the main runloop, so
/// the tick always runs on the MainActor.
@MainActor
private final class StreamFlushLinkTarget: NSObject {
    var onTick: () -> Void = {}

    @objc func tick(_ link: CADisplayLink) {
        onTick()
    }
}
