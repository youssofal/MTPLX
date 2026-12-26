import AppKit
import Combine
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// What the chat surface and the store may cost the model while it decodes,
/// and what a launch from the app must share with `mtplx start`.
///
/// Streaming: the collapsed reasoning box keeps the whole trace but shows a
/// bounded tail, repaints on every second tick of the answer link (30 Hz,
/// 15 Hz in Performance mode), never holds the first token for a frame and
/// repaints nothing while nobody can see it. The answer link runs at exactly
/// 60 Hz. The line being typed in a code block is not lexed.
///
/// Store: a progress frame wakes the store's observers only while someone
/// reads the live numbers; the model update check waits for the answer; the
/// fans are handed back with the privileged command first, once, and never
/// when the forbid switch is set.
///
/// Launch: Hermes keeps earlier thinking, the Adaptive depth switch states
/// the same tuning values on every target, and the sampler handed to a fresh
/// daemon follows the launch argv's own rule.
final class W1F2StreamingAndParityTests: XCTestCase {

    // MARK: - Cadence

    /// The box repaints at 60 Hz, or 15 Hz in Performance mode: every
    /// second tick of the link that feeds it. The interval is that period
    /// less the tick slack, so the tick a repaint falls due on admits it.
    func testTheReasoningBoxRepaintsOnEverySecondLinkTick() {
        let key = StreamCadencePolicy.maxFPSEnvironmentKey
        let slack = StreamCadencePolicy.linkTickSlackSeconds
        XCTAssertEqual(
            StreamCadencePolicy.reasoningDisplayInterval(environment: [:]),
            1.0 / 60.0 - slack,
            accuracy: 1e-9
        )
        XCTAssertEqual(
            StreamCadencePolicy.reasoningDisplayInterval(performanceLock: true, environment: [:]),
            1.0 / 15.0 - slack,
            accuracy: 1e-9
        )
        // An override above 60 Hz never speeds the box past 60 Hz.
        XCTAssertEqual(
            StreamCadencePolicy.reasoningDisplayInterval(environment: [key: "120"]),
            1.0 / 60.0 - slack,
            accuracy: 1e-9
        )
        // A lower one slows it, to the 15 Hz floor at most.
        XCTAssertEqual(
            StreamCadencePolicy.reasoningDisplayInterval(environment: [key: "15"]),
            1.0 / 15.0 - slack,
            accuracy: 1e-9
        )
        // Two link periods, less the slack, in both modes: the box has no
        // rate of its own to beat against the link.
        for performanceLock in [false, true] {
            let link = StreamCadencePolicy.resolve(
                screenMaximumFramesPerSecond: 120,
                performanceLock: performanceLock,
                environment: [:]
            ).nominalFrameIntervalSeconds
            XCTAssertEqual(
                StreamCadencePolicy.reasoningDisplayInterval(performanceLock: performanceLock, environment: [:]),
                2 * link - slack,
                accuracy: 1e-9
            )
        }
    }

    func testTheAnswerLinkRunsAt120HzOnProMotionAndAnOverrideStillCapsTo60Hz() {
        let proMotion = StreamCadencePolicy.resolve(
            screenMaximumFramesPerSecond: 120,
            environment: [:]
        )
        XCTAssertEqual(proMotion.preferredFPS, StreamCadencePolicy.answerMaxFPS)
        XCTAssertEqual(proMotion.minimumFPS, 60)
        XCTAssertEqual(proMotion.maximumFPS, 120)
        XCTAssertEqual(proMotion.nominalFrameIntervalSeconds * 1000, 8.33, accuracy: 0.01)

        // The like-for-like 60 Hz cap override is still there.
        let capped60 = StreamCadencePolicy.resolve(
            screenMaximumFramesPerSecond: 120,
            environment: [StreamCadencePolicy.maxFPSEnvironmentKey: "60"]
        )
        XCTAssertEqual(capped60.mode, .envCapped(60))
    }

    func testTheFirstPublishIsNeverHeldAndLaterOnesAreSpaced() {
        var gate = StreamDisplayGate(minimumInterval: 0.050)
        // The first visible token: zero frames of wait.
        XCTAssertEqual(gate.decide(now: 100.000), .publishNow)
        gate.notePublished(now: 100.000)

        XCTAssertEqual(gate.decide(now: 100.010), .deferUntil(100.050))
        XCTAssertEqual(gate.decide(now: 100.049), .deferUntil(100.050))
        XCTAssertEqual(gate.decide(now: 100.050), .publishNow)
        // A timer that fires a hair early is on time.
        XCTAssertEqual(gate.decide(now: 100.0497), .publishNow)

        gate.isPaused = true
        XCTAssertEqual(gate.decide(now: 200), .paused)
        gate.isPaused = false

        // A new turn's first token is not held by the last turn's publish.
        gate.notePublished(now: 300.000)
        gate.reset()
        XCTAssertEqual(gate.decide(now: 300.001), .publishNow)
    }

    func testASurfaceNobodyCanSeeIsPaused() {
        typealias Visibility = StreamCadencePolicy.SurfaceVisibility
        XCTAssertFalse(StreamCadencePolicy.shouldPauseDisplay(
            Visibility(isInWindow: true, windowIsVisible: true, isHidden: false)
        ))
        // Another tab: the chat surface is unmounted.
        XCTAssertTrue(StreamCadencePolicy.shouldPauseDisplay(
            Visibility(isInWindow: false, windowIsVisible: false, isHidden: false)
        ))
        // Minimized, hidden or fully covered.
        XCTAssertTrue(StreamCadencePolicy.shouldPauseDisplay(
            Visibility(isInWindow: true, windowIsVisible: false, isHidden: false)
        ))
        XCTAssertTrue(StreamCadencePolicy.shouldPauseDisplay(
            Visibility(isInWindow: true, windowIsVisible: true, isHidden: true)
        ))
    }

    // MARK: - Tail-only reasoning store

    /// The trace of the 7 December session: 125,000 characters of thought
    /// behind a three-line box.
    @MainActor
    func testTailOnlyStoreKeepsTheWholeTraceAndBuildsNoBlocks() {
        let store = StreamingDocumentStore(mode: .tailOnly)
        var blockPublishes = 0
        let observer = store.objectWillChange.sink { blockPublishes += 1 }
        defer { observer.cancel() }

        var expected = ""
        for line in 0..<2_500 {
            let chunk = "thought \(line) " + String(repeating: "x", count: 36) + "\n"
            expected += chunk
            store.append(chunk)
            XCTAssertLessThanOrEqual(
                store.displayTailUTF16Length,
                StreamingDocumentStore.tailHighWaterUTF16,
                "the shown window grew with the trace at line \(line)"
            )
        }

        XCTAssertGreaterThan(expected.count, 120_000)
        // Expand and copy still have every character.
        XCTAssertEqual(store.rawText, expected)
        // Nothing was built, published or merged for a box that shows 3 lines.
        XCTAssertTrue(store.blocks.isEmpty)
        XCTAssertEqual(blockPublishes, 0)
        XCTAssertEqual(store.liveSegmentMergeCount, 0)
        XCTAssertEqual(store.liveFinalizedCount, 2_500)
        // The window is the end of the trace, and its length is bookkept.
        XCTAssertTrue(expected.hasSuffix(store.displayTail))
        XCTAssertEqual(store.displayTailUTF16Length, store.displayTail.utf16.count)
        XCTAssertGreaterThan(store.displayTailUTF16Length, 800)
        XCTAssertGreaterThan(store.tailTrimCount, 0)
        XCTAssertEqual(store.recentText(characterLimit: 40), String(expected.suffix(40)))
    }

    @MainActor
    func testTheTailWindowNeverSplitsACharacter() {
        let store = StreamingDocumentStore(mode: .tailOnly)
        // Flags and combining marks: surrogate pairs and multi-scalar
        // characters that a cut at a raw UTF-16 offset would tear.
        let unit = "e\u{301}🇯🇵👩‍👩‍👧‍👦 "
        var expected = ""
        for _ in 0..<1_200 {
            expected += unit
            store.append(unit)
        }
        XCTAssertEqual(store.rawText, expected)
        XCTAssertTrue(expected.hasSuffix(store.displayTail))
        XCTAssertEqual(store.displayTailUTF16Length, store.displayTail.utf16.count)
        XCTAssertLessThanOrEqual(store.displayTailUTF16Length, StreamingDocumentStore.tailHighWaterUTF16)
    }

    @MainActor
    func testTheFirstTextPublishesAtOnceAndTheRestAtTheReasoningCadence() {
        let store = StreamingDocumentStore(mode: .tailOnly)
        var clock = 50.0
        store.uptimeProvider = { clock }
        store.setTailDisplayInterval(0.050)
        store.setTailDisplayPaused(false)
        var revisions: [Int] = []
        let observer = store.tailPublisher.sink { revisions.append($0) }
        defer { observer.cancel() }

        store.append("first")
        XCTAssertEqual(revisions.count, 1, "the first token waited for a frame")

        clock += 0.010
        store.append(" second")
        clock += 0.010
        store.append(" third")
        XCTAssertEqual(revisions.count, 1, "the box repainted faster than its cadence")

        clock += 0.040
        store.append(" fourth")
        XCTAssertEqual(revisions.count, 2)
        XCTAssertEqual(store.displayTail, "first second third fourth")
        XCTAssertEqual(store.tailRevision, revisions.last)
    }

    /// Reasoning text arrives on the 60 Hz reveal link. The box must repaint
    /// on exactly every second tick, including ticks that land a little
    /// early, and the tick itself must carry the repaint: no timer of its
    /// own is left running to fire between two frames.
    @MainActor
    func testAt120HzTheBoxRepaintsOnEverySecondTickAndLeavesNoTimerRunning() {
        let tick = 1.0 / Double(StreamCadencePolicy.answerMaxFPS)
        for jitter in [0.0, -0.0008, 0.0008] {
            let store = StreamingDocumentStore(mode: .tailOnly)
            var clock = 50.0
            store.uptimeProvider = { clock }
            store.setTailDisplayInterval(StreamCadencePolicy.reasoningDisplayInterval(environment: [:]))
            store.setTailDisplayPaused(false)
            var publishedOnTick: [Int] = []
            var current = 0
            let observer = store.tailPublisher.sink { _ in publishedOnTick.append(current) }
            defer { observer.cancel() }

            for index in 0...8 {
                current = index
                // The ticks that should publish land early or late by the jitter.
                clock = 50.0 + Double(index) * tick + (index > 0 && index.isMultiple(of: 2) ? jitter : 0)
                store.append("t\(index) ")
            }
            XCTAssertEqual(publishedOnTick, [0, 2, 4, 6, 8], "jitter \(jitter)")
            XCTAssertFalse(store.hasPendingTailFlush, "a timer outlived the tick that published, jitter \(jitter)")
        }
    }

    /// A tick that falls due a hair early still publishes; without the
    /// slack it would wait a whole frame and the box would lurch.
    @MainActor
    func testAnEarlyTickIsOnTime() {
        let store = StreamingDocumentStore(mode: .tailOnly)
        var clock = 10.0
        store.uptimeProvider = { clock }
        store.setTailDisplayInterval(StreamCadencePolicy.reasoningDisplayInterval(environment: [:]))
        store.setTailDisplayPaused(false)
        var publishes = 0
        let observer = store.tailPublisher.sink { _ in publishes += 1 }
        defer { observer.cancel() }

        store.append("a")
        clock = 10.0 + 2.0 / Double(StreamCadencePolicy.answerMaxFPS) - 0.0012
        store.append("b")
        XCTAssertEqual(publishes, 2)
    }

    @MainActor
    func testTextThatArrivesInsideTheIntervalIsShownOnceItElapses() async throws {
        let store = StreamingDocumentStore(mode: .tailOnly)
        store.setTailDisplayInterval(0.030)
        store.setTailDisplayPaused(false)
        var revisions: [Int] = []
        let observer = store.tailPublisher.sink { revisions.append($0) }
        defer { observer.cancel() }

        store.append("the last words")
        store.append(" before a pause")
        XCTAssertEqual(revisions.count, 1)

        // No further text arrives: the trailing publish must still happen.
        try await Task.sleep(nanoseconds: 250_000_000)
        XCTAssertEqual(revisions.count, 2)
        XCTAssertEqual(store.displayTail, "the last words before a pause")
    }

    @MainActor
    func testAPausedBoxPublishesNothingAndCatchesUpInOnePublish() {
        let store = StreamingDocumentStore(mode: .tailOnly)
        // No viewport has said it is visible: paused from the start.
        XCTAssertTrue(store.isTailDisplayPaused)
        var revisions: [Int] = []
        let observer = store.tailPublisher.sink { revisions.append($0) }
        defer { observer.cancel() }

        for line in 0..<200 {
            store.append("line \(line)\n")
        }
        XCTAssertTrue(revisions.isEmpty, "a box nobody can see published")
        XCTAssertTrue(store.rawText.hasSuffix("line 199\n"))

        store.setTailDisplayPaused(false)
        XCTAssertEqual(revisions.count, 1)
        XCTAssertTrue(store.displayTail.hasSuffix("line 199\n"))

        store.setTailDisplayPaused(true)
        store.append("more\n")
        XCTAssertEqual(revisions.count, 1)
    }

    // MARK: - Reasoning viewport

    private static let visible = StreamCadencePolicy.SurfaceVisibility(
        isInWindow: true, windowIsVisible: true, isHidden: false
    )
    private static let occluded = StreamCadencePolicy.SurfaceVisibility(
        isInWindow: true, windowIsVisible: false, isHidden: false
    )

    @MainActor
    private func makeViewport(
        store: StreamingDocumentStore
    ) -> (host: ThoughtViewportHost, coordinator: ThoughtStreamViewport.Coordinator) {
        let host = ThoughtViewportHost(frame: NSRect(x: 0, y: 0, width: 576, height: 72))
        host.visibilityOverride = Self.visible
        let coordinator = ThoughtStreamViewport.Coordinator()
        coordinator.attach(document: store, host: host, performanceLock: false)
        return (host, coordinator)
    }

    /// `updateNSView` used to invalidate the text view's layout and mark it
    /// for redraw on every SwiftUI update, new text or not.
    @MainActor
    func testTheReasoningBoxTouchesItsTextViewOnlyWhenTheTailChanged() {
        let store = StreamingDocumentStore(mode: .tailOnly)
        var clock = 10.0
        store.uptimeProvider = { clock }
        let (host, coordinator) = makeViewport(store: store)
        let afterAttach = coordinator.textMutationCount

        for _ in 0..<50 {
            coordinator.attach(document: store, host: host, performanceLock: false)
        }
        XCTAssertEqual(coordinator.textMutationCount, afterAttach)

        store.append("thinking")
        XCTAssertEqual(coordinator.textMutationCount, afterAttach + 1)
        XCTAssertEqual(host.surface.textStorage.string, "thinking")

        for _ in 0..<50 {
            coordinator.attach(document: store, host: host, performanceLock: false)
        }
        XCTAssertEqual(coordinator.textMutationCount, afterAttach + 1)

        clock += 1
        store.append(" harder")
        XCTAssertEqual(coordinator.textMutationCount, afterAttach + 2)
        XCTAssertEqual(host.surface.textStorage.string, "thinking harder")
    }

    /// It read "light p / referentially" and "tides pa / rtially" on 26 December.
    @MainActor
    func testTheReasoningBoxBreaksLinesBetweenWords() throws {
        let store = StreamingDocumentStore(mode: .tailOnly)
        let (host, coordinator) = makeViewport(store: store)
        defer { withExtendedLifetime(coordinator) {} }
        store.append(String(repeating: "Water scatters light preferentially while tides partially cancel. ", count: 12))
        host.surface.layout()

        let storage = host.surface.textStorage
        let text = storage.string as NSString
        let layout = try XCTUnwrap(storage.layoutManagers.first)
        layout.ensureLayout(forCharacterRange: NSRange(location: 0, length: text.length))
        var lineEnds: [Int] = []
        layout.enumerateLineFragments(forGlyphRange: NSRange(location: 0, length: layout.numberOfGlyphs)) { _, _, _, glyphs, _ in
            lineEnds.append(NSMaxRange(layout.characterRange(forGlyphRange: glyphs, actualGlyphRange: nil)))
        }
        XCTAssertGreaterThan(lineEnds.count, 8)
        for end in lineEnds.dropLast() {
            XCTAssertEqual(text.substring(with: NSRange(location: end - 1, length: 1)), " ", "a line ends inside a word")
        }
    }

    @MainActor
    func testTheReasoningBoxHoldsABoundedTailOfALongTrace() {
        let store = StreamingDocumentStore(mode: .tailOnly)
        var clock = 10.0
        store.uptimeProvider = { clock }
        // SwiftUI keeps the coordinator alive for the view's lifetime.
        let (host, coordinator) = makeViewport(store: store)

        for line in 0..<3_000 {
            clock += 0.1
            store.append("reasoning step \(line): weigh the next move against the last\n")
            XCTAssertLessThanOrEqual(
                host.surface.textStorage.length,
                StreamingDocumentStore.tailHighWaterUTF16,
                "the text view's storage grew with the trace at line \(line)"
            )
        }
        // One write of the text view per published window, never more.
        XCTAssertEqual(coordinator.textMutationCount, 3_001)
        XCTAssertGreaterThan(store.rawText.count, 150_000)
        XCTAssertEqual(host.surface.textStorage.string, store.displayTail)
        XCTAssertTrue(host.surface.textStorage.string.hasSuffix("step 2999: weigh the next move against the last\n"))
    }

    @MainActor
    func testAReasoningBoxNobodyCanSeeIsNotRepaintedUntilItIsSeenAgain() {
        let store = StreamingDocumentStore(mode: .tailOnly)
        var clock = 10.0
        store.uptimeProvider = { clock }
        let (host, coordinator) = makeViewport(store: store)
        store.append("seen")
        let whileVisible = coordinator.textMutationCount

        host.visibilityOverride = Self.occluded
        host.onVisibilityChange?()
        XCTAssertTrue(store.isTailDisplayPaused)
        for line in 0..<100 {
            clock += 0.1
            store.append(" unseen \(line)")
        }
        XCTAssertEqual(coordinator.textMutationCount, whileVisible, "an occluded box was repainted")
        XCTAssertEqual(host.surface.textStorage.string, "seen")

        host.visibilityOverride = Self.visible
        host.onVisibilityChange?()
        XCTAssertFalse(store.isTailDisplayPaused)
        XCTAssertEqual(coordinator.textMutationCount, whileVisible + 1)
        XCTAssertEqual(host.surface.textStorage.string, store.displayTail)
        XCTAssertTrue(host.surface.textStorage.string.hasSuffix("unseen 99"))

        // Leaving the tab unmounts the box: the document goes quiet.
        coordinator.detach()
        XCTAssertTrue(store.isTailDisplayPaused)
    }

    // MARK: - Send to first glyph

    func testSendIsTheInputEventWhenTheTurnStartsInsideIt() {
        let fromKeyPress = ChatTurnLatency.started(
            now: 100.030, inputEventUptime: 100.000, isSendGesture: true
        )
        XCTAssertEqual(fromKeyPress.sendUptime, 100.000)
        XCTAssertTrue(fromKeyPress.sendIsInputEvent)

        // Attachments were read first: the event is too old to be the send.
        let stale = ChatTurnLatency.started(
            now: 105.0, inputEventUptime: 100.0, isSendGesture: true
        )
        XCTAssertEqual(stale.sendUptime, 105.0)
        XCTAssertFalse(stale.sendIsInputEvent)

        // A mouse move or a scroll is not a send.
        let otherEvent = ChatTurnLatency.started(
            now: 100.030, inputEventUptime: 100.000, isSendGesture: false
        )
        XCTAssertEqual(otherEvent.sendUptime, 100.030)
        XCTAssertFalse(otherEvent.sendIsInputEvent)

        XCTAssertEqual(ChatTurnLatency.started(now: 7, inputEvent: nil).sendUptime, 7)
    }

    func testLatencyRunsFromSendToFirstTokenToFirstGlyph() throws {
        var latency = ChatTurnLatency(sendUptime: 10.000, sendIsInputEvent: true)
        // A frame painted before any token (the "Processing" placeholder)
        // is not the first glyph.
        XCTAssertFalse(latency.noteFirstGlyph(now: 10.100))
        XCTAssertNil(latency.sendToFirstGlyphMs)

        XCTAssertTrue(latency.noteFirstToken(now: 10.250))
        XCTAssertFalse(latency.noteFirstToken(now: 11.000))
        XCTAssertTrue(latency.noteFirstGlyph(now: 10.262))
        XCTAssertFalse(latency.noteFirstGlyph(now: 12.000))

        XCTAssertEqual(try XCTUnwrap(latency.sendToFirstTokenMs), 250, accuracy: 0.001)
        XCTAssertEqual(try XCTUnwrap(latency.firstTokenToFirstGlyphMs), 12, accuracy: 0.001)
        XCTAssertEqual(try XCTUnwrap(latency.sendToFirstGlyphMs), 262, accuracy: 0.001)

        // The line an outside driver reads back from the unified log.
        let turnID = UUID()
        let line = latency.logLine(turnID: turnID, requestId: "chatcmpl-1")
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any]
        )
        XCTAssertEqual(object["event"] as? String, "chat_turn_latency")
        XCTAssertEqual(object["turn_id"] as? String, turnID.uuidString)
        XCTAssertEqual(object["request_id"] as? String, "chatcmpl-1")
        XCTAssertEqual(object["send_is_input_event"] as? Bool, true)
        XCTAssertEqual(try XCTUnwrap(object["send_to_first_token_ms"] as? Double), 250, accuracy: 0.05)
        XCTAssertEqual(try XCTUnwrap(object["send_to_first_glyph_ms"] as? Double), 262, accuracy: 0.05)
        XCTAssertEqual(latency.diagnosticFields["send_to_first_glyph_ms"], .double(262.0))

        // A turn whose request id never arrived still logs valid JSON.
        let anonymous = latency.logLine(turnID: turnID, requestId: nil)
        XCTAssertNotNil(try JSONSerialization.jsonObject(with: Data(anonymous.utf8)))
    }

    @MainActor
    func testADocumentReportsItsFirstGlyphOncePerRun() {
        let store = StreamingDocumentStore(mode: .plainLines)
        var stamps: [Double] = []
        store.onFirstGlyph = { stamps.append($0) }

        store.recordFirstGlyph(now: 1)
        XCTAssertTrue(stamps.isEmpty, "an empty document has no glyph")

        store.append("a")
        XCTAssertNotNil(store.firstAppendUptime)
        store.recordFirstGlyph(now: 2)
        store.recordFirstGlyph(now: 3)
        XCTAssertEqual(stamps, [2])
        XCTAssertEqual(store.firstGlyphUptime, 2)

        // A tool round clears the answer: the next text is a new first glyph.
        store.reset()
        XCTAssertNil(store.firstGlyphUptime)
        store.append("b")
        store.recordFirstGlyph(now: 4)
        XCTAssertEqual(stamps, [2, 4])
    }

    @MainActor
    func testTheFirstGlyphIsStampedOnceTheFrameIsCommitted() {
        let store = StreamingDocumentStore(mode: .tailOnly)
        var stamped = false
        store.onFirstGlyph = { _ in stamped = true }
        store.append("x")
        store.noteFirstGlyphOnNextCommit()
        XCTAssertFalse(stamped, "stamped before the pass was committed")

        RunLoop.main.run(until: Date().addingTimeInterval(0.2))
        XCTAssertTrue(stamped)
        XCTAssertNotNil(store.firstGlyphUptime)
    }

    @MainActor
    func testATurnTimesItsFirstTokenAndFirstGlyphAndStreamsReasoningTailOnly() throws {
        let stream = ChatTurnStream(conversation: ChatConversation(), phase: .thinking)
        XCTAssertEqual(stream.reasoningDocument.mode, .tailOnly)
        XCTAssertEqual(stream.contentDocument.mode, .plainLines)
        XCTAssertNil(stream.latency.firstTokenUptime)

        // What `ChatViewModel` does with the first reasoning fragment: into
        // the buffer, then straight into the document.
        stream.reasoningBuffer.append("Let me think.")
        let firstToken = try XCTUnwrap(stream.latency.firstTokenUptime)
        XCTAssertGreaterThanOrEqual(firstToken, stream.latency.sendUptime)
        stream.reasoningDocument.append(stream.reasoningBuffer)
        stream.reasoningBuffer = ""

        // Later fragments do not move the first-token stamp.
        stream.contentBuffer.append("Answer")
        XCTAssertEqual(stream.latency.firstTokenUptime, firstToken)

        XCTAssertNil(stream.latency.sendToFirstGlyphMs)
        stream.reasoningDocument.recordFirstGlyph(now: firstToken + 0.004)
        XCTAssertEqual(
            try XCTUnwrap(stream.latency.firstTokenToFirstGlyphMs), 4, accuracy: 0.01
        )
        let sendToGlyph = try XCTUnwrap(stream.latency.sendToFirstGlyphMs)
        XCTAssertGreaterThanOrEqual(sendToGlyph, 4)

        // The answer painting later does not restart the clock.
        stream.contentDocument.append("Answer")
        stream.contentDocument.recordFirstGlyph(now: firstToken + 9)
        XCTAssertEqual(stream.latency.sendToFirstGlyphMs, sendToGlyph)
    }

    // MARK: - Thinking dots

    func testTheThinkingDotsStepAtMostFourTimesASecondAndHoldStillOnRequest() {
        XCTAssertLessThanOrEqual(ThinkingIndicatorDots.stepsPerSecond, 4.0)

        // One dot at a time, then a rest beat, once a second.
        let base = 1_000.0
        XCTAssertEqual(ThinkingIndicatorDots.litDot(at: base + 0.00), 0)
        XCTAssertEqual(ThinkingIndicatorDots.litDot(at: base + 0.24), 0)
        XCTAssertEqual(ThinkingIndicatorDots.litDot(at: base + 0.25), 1)
        XCTAssertEqual(ThinkingIndicatorDots.litDot(at: base + 0.50), 2)
        XCTAssertNil(ThinkingIndicatorDots.litDot(at: base + 0.75))
        XCTAssertEqual(ThinkingIndicatorDots.litDot(at: base + 1.00), 0)

        XCTAssertFalse(ThinkingIndicatorDots.holdsStill(
            performanceLock: false, reduceMotionPreference: false, systemReduceMotion: false
        ))
        // Performance mode used to leave the 30 Hz pulse running.
        XCTAssertTrue(ThinkingIndicatorDots.holdsStill(
            performanceLock: true, reduceMotionPreference: false, systemReduceMotion: false
        ))
        XCTAssertTrue(ThinkingIndicatorDots.holdsStill(
            performanceLock: false, reduceMotionPreference: true, systemReduceMotion: false
        ))
        XCTAssertTrue(ThinkingIndicatorDots.holdsStill(
            performanceLock: false, reduceMotionPreference: false, systemReduceMotion: true
        ))

        // Still dots are one even tone; a stepping row has one lit dot.
        XCTAssertEqual(
            Set((0..<3).map { ThinkingIndicatorDots.opacity(dot: $0, lit: nil, still: true) }).count, 1
        )
        let stepping = (0..<3).map { ThinkingIndicatorDots.opacity(dot: $0, lit: 1, still: false) }
        XCTAssertEqual(stepping.filter { $0 > 0.9 }.count, 1)
        XCTAssertGreaterThan(stepping[1], stepping[0])
    }

    // MARK: - Finalized lines only

    @MainActor
    private func codeFragment(id: Int, text: String, finalized: Bool) -> StreamingCodeFragment {
        StreamingCodeFragment(
            block: StreamingDocumentBlock(
                id: id,
                text: text,
                kind: finalized ? .plain : .unfinished,
                finalized: finalized
            ),
            entryTag: MTPLXCodeHighlighter.LexState.none.cacheTag
        )
    }

    /// Distinct foreground colors in `range` of the surface's storage.
    @MainActor
    private func colorCount(in storage: NSTextStorage, range: NSRange) -> Int {
        var colors = Set<String>()
        storage.enumerateAttribute(.foregroundColor, in: range) { value, _, _ in
            if let color = value as? NSColor {
                colors.insert(color.description)
            }
        }
        return colors.count
    }

    @MainActor
    func testTheLineBeingTypedIsDrawnPlainAndColoredOnceItCompletes() {
        let surface = LiveTailTextSurface(frame: NSRect(x: 0, y: 0, width: 576, height: 420))
        let coordinator = StreamingCodeTextViewport.Coordinator()
        let finished = "let total = 42 // the sum"
        let typing = "let name = \"streaming\" // tail"

        StreamingCodeTextViewport.apply(
            fragments: [
                codeFragment(id: 1, text: finished, finalized: true),
                codeFragment(id: 2, text: typing, finalized: false),
            ],
            language: .swift,
            to: surface,
            coordinator: coordinator
        )
        let storage = surface.textStorage
        XCTAssertEqual(storage.string, finished + "\n" + typing)
        let finishedRange = NSRange(location: 0, length: finished.utf16.count)
        let typingRange = NSRange(location: finished.utf16.count + 1, length: typing.utf16.count)
        XCTAssertGreaterThan(colorCount(in: storage, range: finishedRange), 1, "a complete line lost its colors")
        XCTAssertEqual(colorCount(in: storage, range: typingRange), 1, "the line being typed was lexed")
        XCTAssertEqual(coordinator.applied.map(\.highlighted), [true, false])

        // Its line break arrives: same text, now owed its colors.
        StreamingCodeTextViewport.apply(
            fragments: [
                codeFragment(id: 1, text: finished, finalized: true),
                codeFragment(id: 2, text: typing, finalized: true),
            ],
            language: .swift,
            to: surface,
            coordinator: coordinator
        )
        XCTAssertEqual(storage.string, finished + "\n" + typing)
        XCTAssertGreaterThan(colorCount(in: storage, range: typingRange), 1)
        XCTAssertEqual(coordinator.applied.map(\.highlighted), [true, true])
    }

    // MARK: - Under an interrupted reply

    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    /// The 538 s watchdog message of 7 December, once set in heavy
    /// monospace above the reply.
    private static let watchdogMessage =
        "model owner made no progress for 538s; request aborted by the stream stall watchdog (MTPLX_STREAM_STALL_DEADLINE_S)"

    func testAPartialReplysLabelIsShortWhateverTheDaemonSaid() {
        let failure = ChatTurnFailure(errorMessage: Self.watchdogMessage)
        XCTAssertEqual(
            AssistantBubbleView.interruptedReplyStatus(finishReason: "error", failure: failure), .failed
        )
        XCTAssertEqual(
            AssistantBubbleView.interruptedReplyStatus(finishReason: "error", failure: nil), .failed
        )
        XCTAssertEqual(
            AssistantBubbleView.interruptedReplyStatus(finishReason: "cancelled", failure: nil), .stopped
        )
        XCTAssertEqual(
            AssistantBubbleView.interruptedReplyStatus(
                finishReason: ChatViewModel.streamLostFinishReason, failure: nil
            ),
            .interrupted
        )
        // A word or two, never the daemon's sentence.
        XCTAssertEqual(AssistantBubbleView.InterruptedReplyStatus.failed.label, "Error")
        XCTAssertEqual(AssistantBubbleView.InterruptedReplyStatus.stopped.label, "Stopped")
        XCTAssertEqual(AssistantBubbleView.InterruptedReplyStatus.interrupted.label, "Interrupted reply")
    }

    @MainActor
    func testAFailureMessageIsShownInExactlyOnePlace() {
        let failure = ChatTurnFailure(errorMessage: Self.watchdogMessage)
        let failed = ChatMessage(
            role: .assistant,
            visibleContent: "<style>\n*{margin:0}\n",
            statsJSON: ChatTurnFailure.statsJSON(stats: nil, failure: failure),
            finishReason: "error"
        )
        let group = AssistantTurnGroup(id: failed.id, members: [failed])

        // The turn just failed: the notice under the transcript carries the
        // message (and Retry), so the bubble does not repeat it.
        XCTAssertTrue(ChatConversationView.noticeShowsFailure(
            of: group, error: .server(Self.watchdogMessage), isLastItem: true
        ))
        XCTAssertNil(AssistantBubbleView.failureNotice(failure: failure, shownByConversationNotice: true))

        // The notice is gone (another conversation, a relaunch): the bubble
        // shows the persisted message itself.
        XCTAssertFalse(ChatConversationView.noticeShowsFailure(of: group, error: nil, isLastItem: true))
        XCTAssertEqual(
            AssistantBubbleView.failureNotice(failure: failure, shownByConversationNotice: false),
            "Failed: " + Self.watchdogMessage
        )

        // A notice about something else, or about a later turn, is not this
        // turn's message.
        XCTAssertFalse(ChatConversationView.noticeShowsFailure(
            of: group, error: .server("MTPLX ran out of memory while generating."), isLastItem: true
        ))
        XCTAssertFalse(ChatConversationView.noticeShowsFailure(
            of: group, error: .streamLost, isLastItem: true
        ))
        XCTAssertFalse(ChatConversationView.noticeShowsFailure(
            of: group, error: .server(Self.watchdogMessage), isLastItem: false
        ))

        // A stopped reply has no message to show anywhere.
        XCTAssertNil(AssistantBubbleView.failureNotice(failure: nil, shownByConversationNotice: false))
    }

    // MARK: - Store: live telemetry

    @MainActor
    private func makeStore(
        _ configuration: MTPLXAppConfiguration = MTPLXAppConfiguration(),
        localFanRestorer: (@Sendable () async -> Bool)? = nil,
        localFanAutoVerifier: (@Sendable () async -> Bool)? = nil,
        modelUpdateChecker: (@Sendable () async throws -> [ModelUpdateInfo])? = nil
    ) -> MTPLXBackendStore {
        let settings = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-w1f2-\(UUID().uuidString)")
            .appendingPathComponent("settings.json")
        return MTPLXBackendStore(
            configuration: configuration,
            settingsStore: MTPLXSettingsStore(settingsURL: settings),
            localFanRestorer: localFanRestorer,
            localFanAutoVerifier: localFanAutoVerifier,
            modelUpdateChecker: modelUpdateChecker
        )
    }

    private func progressFrame(_ tokS: Double, request: String = "chatcmpl-live") -> MetricsStreamEvent {
        .progress(DynamicObject(values: [
            "progress": .object([
                "request_id": .string(request),
                "decode_tok_s": .number(tokS),
                "phase_tok_s": .number(tokS),
                "decode_phase": .string("answer"),
                "completion_tokens": .number(tokS * 3),
            ]),
        ]))
    }

    /// Settings open, or the chat: nothing on screen reads the live numbers.
    /// Ten frames a second used to wake every observer of the store.
    @MainActor
    func testProgressFramesNobodyReadsDoNotWakeTheStoresObservers() {
        let store = makeStore()
        var wakes = 0
        let observer = store.objectWillChange.sink { wakes += 1 }
        defer { observer.cancel() }
        var headline: [HeadlineDecodeReading] = []
        let gauge = store.$headlineDecode.sink { headline.append($0) }
        defer { gauge.cancel() }

        // The first frames announce themselves: nobody is known to be absent.
        for frame in 0..<4 {
            store.applyMetricsEventForTesting(progressFrame(100 + Double(frame)))
        }
        let settled = wakes
        let silentBefore = store.silentProgressFrameCount

        for frame in 0..<100 {
            store.applyMetricsEventForTesting(progressFrame(150 + Double(frame)))
        }
        XCTAssertEqual(wakes, settled, "progress frames woke the store's observers with nobody reading")
        XCTAssertEqual(store.silentProgressFrameCount, silentBefore + 100)

        // The field's own publisher carried every frame (the menu bar item
        // reads the decode speed from it).
        XCTAssertEqual(headline.last, .live(249))
        XCTAssertGreaterThanOrEqual(headline.count, 104)
        // And the storage is current for whoever looks next.
        XCTAssertEqual(store.headlineDecode, .live(249))
        XCTAssertEqual(store.latest?.values["decode_tok_s"]?.doubleValue, 249)
    }

    /// The window shell is mounted on every screen and rebuilds its Model
    /// controls readout after each wake while the engine runs. If that
    /// rebuild counted as someone watching the frames, every wake would ask
    /// for the next one and the frames would never go quiet anywhere.
    @MainActor
    func testTheWindowShellsReadoutDoesNotKeepProgressFramesAwake() {
        let store = makeStore()
        store.setDaemonStateForTesting(.running)
        var wakes = 0
        var rebuilds = 0
        let observer = store.objectWillChange.sink { wakes += 1 }
        defer { observer.cancel() }
        func frame(_ tokS: Double) {
            let before = wakes
            store.applyMetricsEventForTesting(progressFrame(tokS))
            if wakes != before {
                _ = InferenceParamsSnapshot(backend: store, configuredModelFamily: "qwen4")
                rebuilds += 1
            }
        }

        for index in 0..<4 { frame(100 + Double(index)) }
        XCTAssertGreaterThan(rebuilds, 0, "the shell never rebuilt, so this would prove nothing")
        let settled = wakes
        let silentBefore = store.silentProgressFrameCount
        for index in 0..<100 { frame(150 + Double(index)) }
        XCTAssertEqual(wakes, settled, "the shell's own rebuild kept the frames coming")
        XCTAssertEqual(store.silentProgressFrameCount, silentBefore + 100)
        // The readout still gets the current frame when a snapshot wakes it.
        XCTAssertEqual(store.latestAtRest?.values["decode_tok_s"]?.doubleValue, 249)
    }

    /// The live gauge reads the numbers on every pass, so it gets every frame.
    @MainActor
    func testASurfaceThatReadsTheLiveNumbersIsWokenOnEveryFrame() {
        let store = makeStore()
        var wakes = 0
        var seen: [Double] = []
        let observer = store.objectWillChange.sink { wakes += 1 }
        defer { observer.cancel() }

        for frame in 0..<50 {
            let before = wakes
            store.applyMetricsEventForTesting(progressFrame(200 + Double(frame)))
            XCTAssertGreaterThan(wakes, before, "a watched frame \(frame) was applied in silence")
            // What a projection does after `objectWillChange`: read.
            if let value = store.headlineDecode.value {
                seen.append(value)
            }
        }
        XCTAssertEqual(seen.count, 50)
        XCTAssertEqual(seen.last, 249)
        XCTAssertEqual(store.silentProgressFrameCount, 0)
    }

    @MainActor
    func testASurfaceThatAppearsMidStreamIsWokenFromItsFirstRead() {
        let store = makeStore()
        for frame in 0..<20 {
            store.applyMetricsEventForTesting(progressFrame(100 + Double(frame)))
        }
        XCTAssertGreaterThan(store.silentProgressFrameCount, 0)

        var wakes = 0
        let observer = store.objectWillChange.sink { wakes += 1 }
        defer { observer.cancel() }
        // The Live tab mounts and reads; it sees the current value at once.
        XCTAssertEqual(store.headlineDecode, .live(119))
        store.applyMetricsEventForTesting(progressFrame(300))
        XCTAssertGreaterThan(wakes, 0)
        XCTAssertEqual(store.headlineDecode, .live(300))
    }

    /// A finished request always announces itself, watched or not.
    @MainActor
    func testACompletionAlwaysWakesTheStoresObservers() {
        let store = makeStore()
        for frame in 0..<20 {
            store.applyMetricsEventForTesting(progressFrame(100 + Double(frame)))
        }
        var wakes = 0
        let observer = store.objectWillChange.sink { wakes += 1 }
        defer { observer.cancel() }
        store.applyMetricsEventForTesting(.completed(DynamicObject(values: [
            "envelope": .object([
                "request_id": .string("chatcmpl-live"),
                "decode_tok_s": .number(142.5),
                "completion_tokens": .number(900),
            ]),
        ])))
        XCTAssertGreaterThan(wakes, 0)
        XCTAssertTrue(store.headlineDecode.isHeld)
        XCTAssertTrue(store.hasObservedCurrentRunMetrics)
    }

    // MARK: - Store: model update check

    @MainActor
    func testTheModelUpdateCheckWaitsForTheAnswerToFinish() async throws {
        let calls = CallCounter()
        let store = makeStore(modelUpdateChecker: {
            await calls.increment()
            return []
        })

        // Mid-answer: opening Settings must not start the subprocess.
        store.applyMetricsEventForTesting(progressFrame(180))
        await store.refreshModelUpdates()
        var count = await calls.value
        XCTAssertEqual(count, 0, "the update check ran beside a decode")
        XCTAssertTrue(store.modelUpdateCheckDeferred)

        // The answer finishes: the owed check runs by itself.
        store.applyMetricsEventForTesting(.completed(DynamicObject(values: [
            "envelope": .object([
                "request_id": .string("chatcmpl-live"),
                "decode_tok_s": .number(180),
            ]),
        ])))
        for _ in 0..<100 {
            count = await calls.value
            if count > 0 { break }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertEqual(count, 1)
        XCTAssertFalse(store.modelUpdateCheckDeferred)

        // A check asked for by hand never waits.
        store.applyMetricsEventForTesting(progressFrame(190, request: "chatcmpl-next"))
        await store.refreshModelUpdates(force: true)
        count = await calls.value
        XCTAssertEqual(count, 2)
    }

    // MARK: - Store: fans

    func testTheForbidSwitchIsReadAsTheEngineReadsIt() {
        let key = MTPLXBackendStore.forbidLiveThermalforgeKey
        XCTAssertEqual(key, "MTPLX_THERMALFORGE_FORBID_LIVE")
        for value in ["1", "true", "TRUE", " yes ", "on", "On"] {
            XCTAssertTrue(MTPLXBackendStore.liveThermalforgeForbidden(environment: [key: value]), value)
        }
        for value in ["", "0", "false", "no", "off", "2"] {
            XCTAssertFalse(MTPLXBackendStore.liveThermalforgeForbidden(environment: [key: value]), value)
        }
        XCTAssertFalse(MTPLXBackendStore.liveThermalforgeForbidden(environment: [:]))
        // A test run never reaches the fans, with or without the switch.
        XCTAssertFalse(MTPLXBackendStore.fanHardwareAllowed)
    }

    func testTheFansAreHandedBackPrivilegedFirst() {
        let helper = "/Users/someone/.mtplx/bin/thermalforge"
        let withSudo = MTPLXBackendStore.fanRestoreInvocations(
            thermalforge: helper, sudoPath: "/usr/bin/sudo"
        )
        XCTAssertEqual(withSudo.map(\.executable), ["/usr/bin/sudo", helper])
        XCTAssertEqual(withSudo.map(\.arguments), [["-n", helper, "auto"], ["auto"]])

        // No privileged launcher (a test run, the forbid switch).
        let unprivileged = MTPLXBackendStore.fanRestoreInvocations(thermalforge: helper, sudoPath: nil)
        XCTAssertEqual(unprivileged.map(\.executable), [helper])
    }

    /// Stand-ins for the helper and for sudo, each recording its calls.
    private func makeFanStandIns() throws -> (helper: URL, sudo: URL, log: URL, marker: URL) {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-w1f2-fans-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let log = directory.appendingPathComponent("calls.log")
        let marker = directory.appendingPathComponent("max-active.json")
        let helper = directory.appendingPathComponent("thermalforge")
        let sudo = directory.appendingPathComponent("sudo")
        try """
        #!/bin/sh
        echo "helper $1" >> "\(log.path)"
        if [ "$1" = "status" ]; then
          echo '{"fans":[{"mode":"auto","target_rpm":0}]}'
        fi
        exit 0
        """.write(to: helper, atomically: true, encoding: .utf8)
        try """
        #!/bin/sh
        echo "sudo $1 $3" >> "\(log.path)"
        exit 0
        """.write(to: sudo, atomically: true, encoding: .utf8)
        for url in [helper, sudo] {
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        }
        try "{}".write(to: marker, atomically: true, encoding: .utf8)
        return (helper, sudo, log, marker)
    }

    /// The unprivileged call used to run first: it reset nothing, returned 0
    /// and wrote a false "Reset to Apple defaults" line on every Stop.
    func testTheRestoreRunsThePrivilegedCommandAndNeverTheUnprivilegedOneWhenItWorks() async throws {
        let standIns = try makeFanStandIns()
        let restored = await MTPLXBackendStore.restoreFanModeWithLocalThermalforge(
            candidates: [standIns.helper.path],
            marker: standIns.marker,
            hardwareAllowed: true,
            sudoPath: standIns.sudo.path
        )
        XCTAssertTrue(restored)
        let calls = try String(contentsOf: standIns.log, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        XCTAssertEqual(calls, ["sudo -n auto", "helper status"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: standIns.marker.path))
    }

    func testTheDefaultRestoreRunsNothingInATestRunOrUnderTheForbidSwitch() async throws {
        let standIns = try makeFanStandIns()
        let restored = await MTPLXBackendStore.restoreFanModeWithLocalThermalforge(
            candidates: [standIns.helper.path],
            marker: standIns.marker
        )
        XCTAssertFalse(restored)
        XCTAssertFalse(FileManager.default.fileExists(atPath: standIns.log.path), "the fan helper ran")

        // The status read is skipped too: it reports "nothing contradicts".
        let auto = await MTPLXBackendStore.localFansReportAuto(candidates: [standIns.helper.path])
        XCTAssertTrue(auto)
        XCTAssertFalse(FileManager.default.fileExists(atPath: standIns.log.path), "the fan helper ran")
    }

    @MainActor
    func testStopHandsTheFansBackOnceWhenTheyStayOnAuto() async {
        let restores = CallCounter()
        let store = makeStore(
            MTPLXAppConfiguration(port: 9, pinFansAtMaxOnStart: true),
            localFanRestorer: {
                await restores.increment()
                return true
            },
            localFanAutoVerifier: { true }
        )
        store.ownServerRanSinceFanRestore = true

        await store.stopDaemon()
        await store.awaitDaemonTeardown()

        let count = await restores.value
        XCTAssertEqual(count, 1, "Stop ran the fan restore a second time")
        XCTAssertEqual(store.currentFanMode, MTPLXFanMode.default.rawValue)
    }

    /// The safety net stays: a stopping daemon that pinned the fans again on
    /// its way out is caught by the status read, and they are handed back.
    @MainActor
    func testStopHandsTheFansBackAgainWhenTheStoppingDaemonPinnedThem() async {
        let restores = CallCounter()
        let store = makeStore(
            MTPLXAppConfiguration(port: 9, pinFansAtMaxOnStart: true),
            localFanRestorer: {
                await restores.increment()
                return true
            },
            localFanAutoVerifier: { false }
        )
        store.ownServerRanSinceFanRestore = true

        await store.stopDaemon()
        await store.awaitDaemonTeardown()

        let count = await restores.value
        XCTAssertEqual(count, 2)
    }

    func testOneRuleDecidesWhichFanModesPinTheFansAtMax() {
        XCTAssertTrue(MTPLXCommandBuilder.fanModePinsMaxFans(.max))
        XCTAssertFalse(MTPLXCommandBuilder.fanModePinsMaxFans(.smart))
        XCTAssertFalse(MTPLXCommandBuilder.fanModePinsMaxFans(.default))
    }

    // MARK: - Store: live settings

    func testTheSamplerHandedToAFreshDaemonFollowsTheLaunchArgvsRule() throws {
        let live = MutableSettings(
            temperature: 0.7,
            topP: 0.8,
            topK: 35,
            reasoning: "on",
            reasoningEffort: "xhigh"
        )
        let configuration = MTPLXAppConfiguration(
            model: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        )
        let targets: [LaunchTarget?] = [
            nil, .chat, .benchmark, .openWebUI,
            .pi, .openCode, .hermes, .claudeCode, .codex, .deepseekHarness, .other,
        ]
        for target in targets {
            let carriesSampler = MTPLXCommandBuilder.targetCarriesSettingsSampler(target)
            let carried = try XCTUnwrap(MTPLXBackendStore.liveSettingsCarriedIntoTarget(
                live, target: target, configuration: configuration
            ))
            let label = String(describing: target)
            XCTAssertEqual(carried.temperature, carriesSampler ? 0.7 : nil, label)
            XCTAssertEqual(carried.topP, carriesSampler ? 0.8 : nil, label)
            XCTAssertEqual(carried.topK, carriesSampler ? 35 : nil, label)
            // Reasoning rides on every target's argv, so it is carried too.
            XCTAssertEqual(carried.reasoning, "on", label)
            XCTAssertEqual(carried.reasoningEffort, "xhigh", label)
        }
        // The split itself: chat lanes yes, coding agents no.
        XCTAssertTrue(MTPLXCommandBuilder.targetCarriesSettingsSampler(.chat))
        for agent in [LaunchTarget.pi, .openCode, .hermes, .claudeCode, .codex] {
            XCTAssertFalse(MTPLXCommandBuilder.targetCarriesSettingsSampler(agent), "\(agent)")
        }
        // A sampler alone is nothing to hand to a coding agent.
        XCTAssertNil(MTPLXBackendStore.liveSettingsCarriedIntoTarget(
            MutableSettings(temperature: 0.7, topP: 0.8, topK: 35),
            target: .pi,
            configuration: configuration
        ))
    }

    /// 7 December: effort set to xhigh, Adaptive depth toggled, and the next
    /// request ran at high.
    @MainActor
    func testAPatchThatDoesNotNameTheEffortLeavesTheSavedEffortAlone() async throws {
        var configuration = MTPLXAppConfiguration(
            model: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        )
        configuration.reasoningEffort = "xhigh"
        let store = makeStore(configuration)

        try await store.updateLiveSettings(MutableSettings(adaptivePolicy: "none"))
        XCTAssertEqual(store.configuration.reasoningEffort, "xhigh")

        try await store.updateLiveSettings(MutableSettings(temperature: 0.9, prefillChunkTokens: 2048))
        XCTAssertEqual(store.configuration.reasoningEffort, "xhigh")
        XCTAssertEqual(store.configuration.temperature, 0.9)

        // "auto" is what a daemon started without an effort reports. A
        // patch that echoes it back is not the user choosing it.
        try await store.updateLiveSettings(MutableSettings(reasoningEffort: "auto"))
        XCTAssertEqual(store.configuration.reasoningEffort, "xhigh")

        // A real choice is still saved.
        try await store.updateLiveSettings(MutableSettings(reasoningEffort: "medium"))
        XCTAssertEqual(store.configuration.reasoningEffort, "medium")

        // The settings file agrees with the store.
        let saved = try JSONSerialization.jsonObject(
            with: Data(contentsOf: store.settingsURL)
        ) as? [String: Any]
        XCTAssertEqual(saved?["reasoning_effort"] as? String, "medium")
    }

    func testAOneKeyPatchPostsOneKey() throws {
        let patch = MTPLXBackendStore.liveSettingsUpdatePatch(
            from: MutableSettings(adaptivePolicy: "expected_value")
        )
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(patch)) as? [String: Any]
        )
        XCTAssertEqual(Array(object.keys), ["adaptive_policy"])
    }

    // MARK: - Launch parity

    private static let qwen4MoE = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    private static let qwen38 = "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
    private static let harnesses: [LaunchTarget] = [
        .chat, .pi, .openCode, .hermes, .claudeCode, .codex, .deepseekHarness,
    ]

    private func makeBuilder() throws -> (builder: MTPLXCommandBuilder, executable: URL) {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-w1f2-launch-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("mtplx")
        try "#!/bin/sh\nexit 0\n".write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return (MTPLXCommandBuilder(environment: ["PATH": directory.path]), url)
    }

    private func flag(_ name: String, in arguments: [String]) -> String? {
        MTPLXCommandBuilder.flagValue(name, in: arguments)
    }

    /// `mtplx start hermes` keeps earlier turns' thinking
    /// (mtplx/launch_lane.py); the app's Hermes did not say so.
    func testHermesKeepsEarlierThinkingAsTheCLIDoes() throws {
        let (builder, executable) = try makeBuilder()
        for model in [Self.qwen4MoE, Self.qwen38] {
            let hermes = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: executable.path, model: model),
                target: .hermes
            )
            XCTAssertEqual(flag("--preserve-thinking", in: hermes.arguments), "auto", model)
            let pi = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: executable.path, model: model),
                target: .pi
            )
            XCTAssertEqual(
                flag("--preserve-thinking", in: hermes.arguments),
                flag("--preserve-thinking", in: pi.arguments),
                model
            )
        }
        // Reasoning off turns it off, on Hermes as on Pi.
        let off = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: executable.path, model: Self.qwen38, reasoning: "off"
            ),
            target: .hermes
        )
        XCTAssertEqual(flag("--preserve-thinking", in: off.arguments), "off")
    }

    /// The Adaptive depth switch produced two argv shapes: Pi and Hermes
    /// stated the policy's four tuning values, the other targets left them
    /// to the engine's defaults.
    func testAdaptiveDepthOnStatesTheSameTuningValuesOnEveryTarget() throws {
        let (builder, executable) = try makeBuilder()
        let tuning = [
            "--adaptive-min-depth": "1",
            "--adaptive-ev-base-depth": "2",
            "--adaptive-ev-warmup-full-depth-cycles": "4",
            "--adaptive-ev-exploration-interval": "32",
        ]
        for model in [Self.qwen4MoE, Self.qwen38] {
            for target in Self.harnesses {
                let on = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(
                        executablePath: executable.path,
                        model: model,
                        adaptiveDepth: true,
                        modelControlsMode: "advanced"
                    ),
                    target: target
                )
                let cell = "\(target) / \(model)"
                XCTAssertEqual(flag("--adaptive-policy", in: on.arguments), "expected_value", cell)
                for (name, value) in tuning {
                    XCTAssertEqual(flag(name, in: on.arguments), value, "\(name) for \(cell)")
                }

                // Off names no policy and none of its values.
                let off = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(
                        executablePath: executable.path,
                        model: model,
                        adaptiveDepth: false,
                        modelControlsMode: "advanced"
                    ),
                    target: target
                )
                XCTAssertEqual(flag("--adaptive-policy", in: off.arguments), "none", cell)
                for name in tuning.keys {
                    XCTAssertFalse(off.arguments.contains(name), "\(name) for \(cell)")
                }
            }
        }
        // Untouched, the released Qwen 4 names nothing on any target.
        for target in Self.harnesses {
            let untouched = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: executable.path, model: Self.qwen4MoE),
                target: target
            )
            XCTAssertFalse(untouched.arguments.contains("--adaptive-policy"), "\(target)")
            for name in tuning.keys {
                XCTAssertFalse(untouched.arguments.contains(name), "\(name) for \(target)")
            }
        }
    }

    /// The n-gram table placement is the page's own setting, in Simple and
    /// Advanced mode, on every target of the model that offers it.
    func testTheNgramTableFlagIsTheSettingOnEveryTarget() throws {
        let (builder, executable) = try makeBuilder()
        let cases: [(stored: String, flag: String?)] = [
            ("ssd", nil), ("storage", nil), ("auto", "auto"), ("gpu", "gpu"), ("RAM", "gpu"),
        ]
        for mode in ["simple", "advanced"] {
            for (stored, expected) in cases {
                for target in Self.harnesses {
                    let command = try builder.buildServeCommand(
                        configuration: MTPLXAppConfiguration(
                            executablePath: executable.path,
                            model: Self.qwen4MoE,
                            modelControlsMode: mode,
                            ngramTableMode: stored
                        ),
                        target: target
                    )
                    let cell = "\(stored) / \(mode) / \(target)"
                    XCTAssertEqual(flag("--ngram-table", in: command.arguments), expected, cell)
                    XCTAssertEqual(
                        command.arguments.filter { $0 == "--ngram-table" }.count,
                        expected == nil ? 0 : 1,
                        cell
                    )
                }
            }
        }
        // A model with no table to place sends no flag whatever is stored.
        let other = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: executable.path,
                model: Self.qwen38,
                ngramTableMode: "ssd"
            ),
            target: .chat
        )
        XCTAssertFalse(other.arguments.contains("--ngram-table"))
    }

    /// Tool prompt mode and chat template: a flag where the engine's lane
    /// names one, the environment block on every coding agent, and never a
    /// flag that says something else than the environment.
    func testClaudeCodeAndCodexCarryTheAgentBlockInTheEnvironmentAsTheCLIDoes() throws {
        let (builder, executable) = try makeBuilder()
        for model in [Self.qwen4MoE, Self.qwen38] {
            for target in [LaunchTarget.claudeCode, .codex, .deepseekHarness] {
                let command = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(executablePath: executable.path, model: model),
                    target: target
                )
                let cell = "\(target) / \(model)"
                // As `mtplx start`: the block rides in the environment...
                XCTAssertEqual(command.environment["MTPLX_TOOL_PROMPT_MODE"], "hybrid", cell)
                XCTAssertEqual(command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], "local_qwen36", cell)
                // ...and the argv names neither, so the family's own
                // template applies exactly as it does from the CLI.
                XCTAssertFalse(command.arguments.contains("--tool-prompt-mode"), cell)
                XCTAssertFalse(command.arguments.contains("--chat-template-profile"), cell)
            }
            for target in Self.harnesses {
                let command = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(executablePath: executable.path, model: model),
                    target: target
                )
                let cell = "\(target) / \(model)"
                if let typed = flag("--tool-prompt-mode", in: command.arguments),
                   let exported = command.environment["MTPLX_TOOL_PROMPT_MODE"] {
                    XCTAssertEqual(typed, exported, "tool prompt mode for \(cell)")
                }
                if let typed = flag("--chat-template-profile", in: command.arguments),
                   let exported = command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"] {
                    XCTAssertEqual(typed, exported, "chat template for \(cell)")
                }
            }
        }
    }

    func testMaxFansAreRequiredExactlyWhereTheFanModePinsThem() throws {
        let (builder, executable) = try makeBuilder()
        for mode in MTPLXFanMode.allCases {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: executable.path,
                    model: Self.qwen4MoE,
                    fanMode: mode.rawValue
                ),
                target: .chat
            )
            let expectedFlag = mode == .overdrive ? MTPLXFanMode.max.rawValue : mode.rawValue
            XCTAssertEqual(flag("--fan-mode", in: command.arguments), expectedFlag)
            XCTAssertFalse(command.arguments.contains("--overdrive"), mode.rawValue)
            // The app never asks the engine to refuse a start over fans.
            XCTAssertFalse(command.arguments.contains("--require-max-fans"), mode.rawValue)
        }
    }
}

/// A count shared with a `@Sendable` closure.
private actor CallCounter {
    private(set) var value = 0

    func increment() {
        value += 1
    }
}
