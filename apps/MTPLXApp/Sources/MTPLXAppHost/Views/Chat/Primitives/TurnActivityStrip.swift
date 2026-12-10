import AppKit
import Combine
import SwiftUI
import MTPLXAppCore

// MARK: - TurnActivityStrip
//
// THE surface for an assistant turn's activity (2026-07-03 chat-UX
// redesign, founder-directed). One strip serves both the streaming
// turn and the settled transcript bubble:
//
//   [ 🧠 Thinking ⋯ ]  [ 🌐 Searched ×3 ]              ← content-hugging chips
//   ┌───────────────────────────────────────────┐
//   │ …one detail well, only ever one open…     │     ← morphs per phase
//   └───────────────────────────────────────────┘
//
// Rules:
//   - Chips sit BESIDE each other (never stacked) and hug their
//     content - the classic chunky capsules (founder reverted the
//     brief equal-width experiment on sight, 2026-07-03 ~02:50).
//   - Exactly one well below the row. While streaming it auto-follows
//     the active tool (thinking → thought lines, searching → query
//     rows); the first answer token closes it. After the turn settles
//     the chips become manual toggles.
//   - The strip renders in the SAME geometry live and settled, so the
//     handoff from streaming surface to persisted bubble doesn't jump.
//
// This replaces the ThinkingCard + AssistantTraceSurface pair, whose
// separate stacked cards (plus the mid-turn persisted rounds rendering
// as a second, settled copy of the same turn) produced the cluttered
// transcript in the founder's 03:00 screenshots.

struct TurnActivityStrip<ThoughtWell: View, SearchWell: View>: View {
    let model: TurnActivityModel
    @Binding var expandedDetail: TurnActivityModel.Detail
    /// Disabled on the live streaming bubble so closing the 72 pt reasoning
    /// well on the first answer token does not run a 340 ms spring height
    /// animation fighting the live scroll driver.
    var animatesTransitions: Bool = true
    @ViewBuilder var thoughtWell: () -> ThoughtWell
    @ViewBuilder var searchWell: () -> SearchWell

    private var disclosureAnimation: Animation {
        .spring(response: 0.34, dampingFraction: 0.88, blendDuration: 0.12)
    }

    var body: some View {
        if !model.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    ForEach(model.chips) { chip in
                        chipView(chip)
                            .transition(animatesTransitions ? .opacity.combined(with: .scale(scale: 0.96)) : .identity)
                    }
                }

                switch activeDetail {
                case .thought:
                    wellContainer { thoughtWell() }
                case .search:
                    wellContainer { searchWell() }
                case .none:
                    EmptyView()
                }
            }
            // Value-scoped so these survive the transcript's
            // streaming-wide `transaction { animation = nil }` guard on
            // settled bubbles, while staying instant on the live bubble.
            .animation(animatesTransitions ? disclosureAnimation : nil, value: model)
            .animation(animatesTransitions ? disclosureAnimation : nil, value: expandedDetail)
        }
    }

    /// A well only opens for a chip that exists - a stale `.search`
    /// selection on a turn that never searched renders as closed.
    private var activeDetail: TurnActivityModel.Detail {
        switch expandedDetail {
        case .thought: return model.hasChip(.thought) ? .thought : .none
        case .search: return model.hasChip(.search) ? .search : .none
        case .none: return .none
        }
    }

    private func toggle(_ chip: TurnActivityModel.Chip) {
        let next: TurnActivityModel.Detail = expandedDetail == chip.kind.detail ? .none : chip.kind.detail
        if animatesTransitions {
            withAnimation(disclosureAnimation) {
                expandedDetail = next
            }
        } else {
            expandedDetail = next
        }
    }

    private func chipView(_ chip: TurnActivityModel.Chip) -> some View {
        let isOpen = activeDetail == chip.kind.detail
        return Button {
            toggle(chip)
        } label: {
            HStack(spacing: 6) {
                Image(systemName: chip.systemName)
                    .font(.system(size: 11, weight: .medium))
                Text(chip.label)
                    .font(.system(size: 12, weight: .medium, design: .rounded))
                    .contentTransition(.opacity)
                if let caption = chip.caption {
                    Text(caption)
                        .font(.system(size: 11, design: .rounded))
                        .foregroundStyle(Brand.typeTertiary)
                }
                if chip.isLive {
                    ThinkingIndicatorDots()
                }
                Image(systemName: "chevron.right")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(Brand.typeTertiary)
                    .rotationEffect(.degrees(isOpen ? 90 : 0))
            }
            .foregroundStyle(chip.isLive || isOpen ? Brand.typeHi.opacity(0.85) : Brand.typeSecondary)
            .lineLimit(1)
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(
                Capsule(style: .continuous)
                    .fill(Brand.wash.opacity(chip.isLive || isOpen ? 0.10 : 0.06))
            )
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(
            isOpen ? tr("Collapse %@", chip.label) : tr("Expand %@", chip.label)
        )
    }

    private func wellContainer<Content: View>(
        @ViewBuilder _ content: () -> Content
    ) -> some View {
        content()
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(Brand.wash.opacity(0.04))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .stroke(Brand.separator, lineWidth: 1)
                    )
            )
            .transition(animatesTransitions ? .opacity.combined(with: .offset(y: -4)) : .identity)
    }
}

// MARK: - Search well

/// One line of tool activity inside the search well
/// ("claude opus 4.8 release · Found 5 results").
struct ThinkingActivityRow: Identifiable, Equatable {
    let id: String
    var systemName: String
    var text: String
    var detail: String
    var isLive: Bool
}

struct SearchActivityWell: View {
    let rows: [ThinkingActivityRow]

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(rows) { row in
                HStack(spacing: 7) {
                    Image(systemName: row.systemName)
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(Brand.typeTertiary)
                        .frame(width: 12)
                    Text(row.text)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Brand.typeSecondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    if row.isLive {
                        ThinkingIndicatorDots()
                    } else if !row.detail.isEmpty {
                        Text(row.detail)
                            .font(.system(size: 11))
                            .foregroundStyle(Brand.typeTertiary)
                            .lineLimit(1)
                    }
                    Spacer(minLength: 0)
                }
                .transition(.opacity.combined(with: .offset(y: -2)))
            }
        }
        .animation(.spring(response: 0.3, dampingFraction: 0.9), value: rows)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - Thought wells
//
// The 72pt / 3-line fading tail viewport and its line shaping are the
// Aphanes V2 port previously hosted in ThinkingCard - constants and
// ramp values carried over verbatim (they were hand-tuned there).

enum ThoughtViewportMetrics {
    static let viewportHeight: CGFloat = 72
    static let settledMaxHeight: CGFloat = 360
}

/// Live reasoning is one literal append-only text surface. It intentionally
/// bypasses Markdown and SwiftUI line shaping: the previous three-slot view
/// rewrapped words, changed each slot's font/inset/opacity, and concatenated a
/// parent-captured pending suffix with the already-flushed document. That
/// stale overlap briefly duplicated and reordered text (for example
/// `offline. L` becoming `Loffline`) before a later repaint corrected it.
struct StreamingThoughtWell: View {
    let document: StreamingDocumentStore
    @Environment(\.mtplxPerformanceLock) private var performanceLock

    var body: some View {
        ThoughtStreamViewport(document: document, performanceLock: performanceLock)
            .frame(height: ThoughtViewportMetrics.viewportHeight)
    }
}

/// Settled thought well: the whole turn's reasoning as PLAIN TEXT,
/// scrollable past `settledMaxHeight`. Deliberately not markdown
/// (founder order, 2026-08-18): reasoning is the model talking to
/// itself, styling it buys nothing, and running MarkdownUI over a
/// 10k-char thought dump is real parse + layout work.
///
/// Backed by an AppKit TextKit 1 `NSTextView` inside `NSScrollView`
/// rather than a SwiftUI `ScrollView { Text(...) }`: a single SwiftUI
/// `Text` backs its full laid-out height with one non-tiled
/// `CGDrawingLayer`. On long reasoning dumps (such as stopping a model
/// mid-thought after a repetition loop, issue #697) that backing layer
/// exceeds Metal's 16,384 px texture ceiling (8,192 pt at 2x Retina)
/// and renders completely invisible even though mouse selection and
/// right-click "Look Up" still hit-test the text. TextKit 1 with
/// `allowsNonContiguousLayout` renders into a single viewport-sized
/// `ContentLayer` regardless of document height or line length.
struct SettledThoughtWell: View {
    let content: String
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        SettledThoughtTextViewport(content: content, colorScheme: colorScheme)
    }

    static let font = NSFont.monospacedSystemFont(ofSize: 13, weight: .regular)
    static let textColor = BrandPalette.nsColor(\.typeSecondary)

    /// Measures the wrapped height for `content` at `width`, clamped to
    /// `maxHeight`. Bounds measurement to a generous leading prefix so
    /// 100k-character repetition loops hit the cap in <1 ms instead of
    /// laying out the entire thought on disclosure expand.
    static func measuredHeight(
        for content: String,
        width: CGFloat,
        maxHeight: CGFloat = ThoughtViewportMetrics.settledMaxHeight
    ) -> CGFloat {
        let clampedWidth = max(1, width)
        let singleLineHeight = ceil(font.ascender - font.descender + font.leading)
        guard !content.isEmpty else { return singleLineHeight }

        // A 13pt monospace character is ~7.8pt wide and ~16pt tall; 8,192
        // characters fills several times the 360pt viewport at any chat width.
        let sampleLimit = 8_192
        let sample: String
        if content.count > sampleLimit {
            sample = String(content.prefix(sampleLimit))
        } else {
            sample = content
        }

        let storage = NSTextStorage(
            string: sample,
            attributes: [.font: font]
        )
        let layoutManager = NSLayoutManager()
        let container = NSTextContainer(
            size: NSSize(width: clampedWidth, height: .greatestFiniteMagnitude)
        )
        container.lineFragmentPadding = 0
        layoutManager.addTextContainer(container)
        storage.addLayoutManager(layoutManager)
        layoutManager.ensureLayout(for: container)

        var usedHeight = layoutManager.usedRect(for: container).height
        if layoutManager.extraLineFragmentTextContainer === container {
            usedHeight = max(usedHeight, layoutManager.extraLineFragmentUsedRect.maxY)
        }
        return min(maxHeight, max(singleLineHeight, ceil(usedHeight) + 2))
    }
}

@MainActor
final class SettledThoughtContainerScrollView: NSScrollView {
    let thoughtTextView: NSTextView

    override init(frame frameRect: NSRect = .zero) {
        let textView = NSTextView(frame: NSRect(x: 0, y: 0, width: max(1, frameRect.width), height: 0))
        // Activate TextKit 1 explicitly with non-contiguous layout so
        // AppKit paints into a viewport-sized ContentLayer even for huge
        // single-line or multi-thousand-line repetition thoughts (#697).
        _ = textView.layoutManager
        textView.layoutManager?.allowsNonContiguousLayout = true
        textView.drawsBackground = false
        textView.isEditable = false
        textView.isSelectable = true
        textView.isRichText = false
        textView.allowsUndo = false
        textView.font = SettledThoughtWell.font
        textView.textColor = SettledThoughtWell.textColor
        textView.textContainerInset = .zero
        textView.textContainer?.lineFragmentPadding = 0
        textView.textContainer?.widthTracksTextView = true
        textView.isHorizontallyResizable = false
        textView.isVerticallyResizable = true
        textView.autoresizingMask = [.width]
        textView.minSize = NSSize(width: 0, height: 0)
        textView.maxSize = NSSize(
            width: CGFloat.greatestFiniteMagnitude,
            height: CGFloat.greatestFiniteMagnitude
        )
        self.thoughtTextView = textView

        super.init(frame: frameRect)
        drawsBackground = false
        borderType = .noBorder
        hasVerticalScroller = true
        hasHorizontalScroller = false
        autohidesScrollers = true
        documentView = textView
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private var needsVerticalScroll: Bool {
        thoughtTextView.bounds.height > contentView.bounds.height + 1
    }

    func apply(content: String) {
        let contentChanged = thoughtTextView.string != content
        if contentChanged {
            thoughtTextView.string = content
            thoughtTextView.scroll(NSPoint(x: 0, y: 0))
        }
        thoughtTextView.font = SettledThoughtWell.font
        thoughtTextView.textColor = SettledThoughtWell.textColor
        syncDocumentWidthAndScrollers()
        thoughtTextView.needsDisplay = true
    }

    override func layout() {
        super.layout()
        syncDocumentWidthAndScrollers()
    }

    override func scrollWheel(with event: NSEvent) {
        if !needsVerticalScroll {
            nextResponder?.scrollWheel(with: event)
            return
        }
        super.scrollWheel(with: event)
    }

    private func syncDocumentWidthAndScrollers() {
        let targetWidth = max(1, contentSize.width)
        if abs(thoughtTextView.frame.width - targetWidth) > 0.5 {
            var frame = thoughtTextView.frame
            frame.size.width = targetWidth
            thoughtTextView.frame = frame
        }
        if let container = thoughtTextView.textContainer,
           abs(container.containerSize.width - targetWidth) > 0.5
        {
            container.containerSize = NSSize(width: targetWidth, height: .greatestFiniteMagnitude)
        }
        let scrollable = needsVerticalScroll
        if hasVerticalScroller != scrollable {
            hasVerticalScroller = scrollable
        }
    }
}

private struct SettledThoughtTextViewport: NSViewRepresentable {
    let content: String
    let colorScheme: ColorScheme

    func makeNSView(context: Context) -> SettledThoughtContainerScrollView {
        let scrollView = SettledThoughtContainerScrollView(frame: .zero)
        scrollView.apply(content: content)
        return scrollView
    }

    func updateNSView(_ scrollView: SettledThoughtContainerScrollView, context: Context) {
        _ = colorScheme
        scrollView.apply(content: content)
    }

    func sizeThatFits(
        _ proposal: ProposedViewSize,
        nsView: SettledThoughtContainerScrollView,
        context: Context
    ) -> CGSize? {
        let width = max(1, proposal.width ?? 552)
        let maxHeight = min(
            ThoughtViewportMetrics.settledMaxHeight,
            proposal.height ?? ThoughtViewportMetrics.settledMaxHeight
        )
        let height = SettledThoughtWell.measuredHeight(
            for: content,
            width: width,
            maxHeight: max(1, maxHeight)
        )
        return CGSize(width: width, height: height)
    }
}

/// Hosts the live tail surface and reports when it enters or leaves a
/// window or is hidden, so the box repaints only while someone can see it.
@MainActor
final class ThoughtViewportHost: NSView {
    let surface = LiveTailTextSurface(frame: .zero)
    var onVisibilityChange: (() -> Void)?
    /// A test states what the window would report; nil reads the window.
    var visibilityOverride: StreamCadencePolicy.SurfaceVisibility?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        // Layer-backed like the surface it holds, so a repaint of the box
        // stays in the box and never dirties the hosting window. The host
        // draws nothing itself.
        wantsLayer = true
        surface.frame = bounds
        surface.autoresizingMask = [.width, .height]
        surface.setAccessibilityElement(false)
        addSubview(surface)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override var isFlipped: Bool { true }

    var visibility: StreamCadencePolicy.SurfaceVisibility {
        if let visibilityOverride { return visibilityOverride }
        return StreamCadencePolicy.SurfaceVisibility(
            isInWindow: window != nil,
            windowIsVisible: window?.occlusionState.contains(.visible) ?? false,
            isHidden: isHiddenOrHasHiddenAncestor
        )
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        onVisibilityChange?()
    }

    override func viewDidHide() {
        super.viewDidHide()
        onVisibilityChange?()
    }

    override func viewDidUnhide() {
        super.viewDidUnhide()
        onVisibilityChange?()
    }
}

/// The 72pt reasoning box. It mirrors the document's bounded trailing window
/// and touches its text view only when that window's revision has changed:
/// a SwiftUI update that brings no new text costs two integer compares.
struct ThoughtStreamViewport: NSViewRepresentable {
    let document: StreamingDocumentStore
    var performanceLock: Bool = false

    @MainActor
    final class Coordinator {
        private weak var document: StreamingDocumentStore?
        private weak var host: ThoughtViewportHost?
        private var subscription: AnyCancellable?
        private var occlusionSubscription: AnyCancellable?
        /// What the text view shows now, in the document's own counters.
        private var shownRevision: Int?
        private var shownTrimCount = 0
        private var shownUTF16Length = 0
        /// Times the text view was written, for the tests.
        private(set) var textMutationCount = 0
        private let textAttributes: [NSAttributedString.Key: Any] = {
            let paragraph = NSMutableParagraphStyle()
            paragraph.lineBreakMode = .byCharWrapping
            paragraph.minimumLineHeight = 24
            paragraph.maximumLineHeight = 24
            return [
                .font: NSFont.monospacedSystemFont(ofSize: 13, weight: .regular),
                .foregroundColor: NSColor.secondaryLabelColor,
                .paragraphStyle: paragraph,
            ]
        }()

        func attach(
            document: StreamingDocumentStore,
            host: ThoughtViewportHost,
            performanceLock: Bool
        ) {
            if document.mode == .tailOnly {
                document.setTailDisplayInterval(
                    StreamCadencePolicy.reasoningDisplayInterval(performanceLock: performanceLock)
                )
            }
            let hostChanged = self.host !== host
            if hostChanged {
                self.host = host
                host.onVisibilityChange = { [weak self] in self?.visibilityChanged() }
                // Occlusion is a window fact with no view callback. The
                // notification carries no state the box needs: it reads its
                // own window when any window's occlusion changes.
                occlusionSubscription = NotificationCenter.default
                    .publisher(for: NSWindow.didChangeOcclusionStateNotification)
                    .sink { [weak self] _ in
                        MainActor.assumeIsolated { self?.visibilityChanged() }
                    }
            }
            if self.document !== document {
                // Another conversation's turn is now the one on screen: the
                // document this box was showing goes quiet.
                if let previous = self.document, previous.mode == .tailOnly {
                    previous.setTailDisplayPaused(true)
                }
                self.document = document
                subscription = Self.changes(of: document).sink { [weak self] in
                    self?.sync()
                }
                shownRevision = nil
            } else if hostChanged {
                shownRevision = nil
            }
            visibilityChanged()
        }

        func detach() {
            subscription = nil
            occlusionSubscription = nil
            host?.onVisibilityChange = nil
            if let document, document.mode == .tailOnly {
                document.setTailDisplayPaused(true)
            }
            document = nil
        }

        /// A tail-only document publishes its window at the reasoning
        /// cadence. Any other mode publishes every append.
        private static func changes(of document: StreamingDocumentStore) -> AnyPublisher<Void, Never> {
            document.mode == .tailOnly
                ? document.tailPublisher.map { _ in () }.eraseToAnyPublisher()
                : document.revisionPublisher.map { _ in () }.eraseToAnyPublisher()
        }

        private func visibilityChanged() {
            guard let document, let host else { return }
            let paused = StreamCadencePolicy.shouldPauseDisplay(host.visibility)
            if document.mode == .tailOnly {
                // Resuming publishes whatever arrived while nobody looked.
                document.setTailDisplayPaused(paused)
            }
            if !paused {
                sync()
            }
        }

        private func sync() {
            guard let document, let host else { return }
            let tailOnly = document.mode == .tailOnly
            let revision = tailOnly ? document.tailRevision : document.revision
            guard shownRevision != revision else { return }
            guard !StreamCadencePolicy.shouldPauseDisplay(host.visibility) else { return }

            let storage = host.surface.textStorage
            let tail = tailOnly
                ? document.displayTail
                : document.recentText(characterLimit: StreamingDocumentStore.tailLowWaterUTF16)
            let grewAtEndOnly = tailOnly
                && shownRevision != nil
                && shownUTF16Length > 0
                && shownTrimCount == document.tailTrimCount
                && document.displayTailUTF16Length >= shownUTF16Length
                && storage.length == shownUTF16Length
            if grewAtEndOnly {
                let added = (tail as NSString).substring(from: shownUTF16Length)
                if !added.isEmpty {
                    storage.append(NSAttributedString(string: added, attributes: textAttributes))
                }
            } else {
                storage.setAttributedString(NSAttributedString(
                    string: tail.isEmpty ? tr("Processing…") : tail,
                    attributes: textAttributes
                ))
            }
            shownRevision = revision
            shownTrimCount = document.tailTrimCount
            shownUTF16Length = tail.isEmpty ? 0 : storage.length
            textMutationCount += 1
            host.surface.textDidChange()
            if !tail.isEmpty {
                document.noteFirstGlyphOnNextCommit()
            }
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> ThoughtViewportHost {
        let host = ThoughtViewportHost(frame: .zero)
        context.coordinator.attach(document: document, host: host, performanceLock: performanceLock)
        return host
    }

    func updateNSView(_ host: ThoughtViewportHost, context: Context) {
        context.coordinator.attach(document: document, host: host, performanceLock: performanceLock)
    }

    static func dismantleNSView(_ host: ThoughtViewportHost, coordinator: Coordinator) {
        coordinator.detach()
    }
}
