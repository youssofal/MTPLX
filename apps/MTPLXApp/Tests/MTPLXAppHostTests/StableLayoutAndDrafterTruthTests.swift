import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// Nothing moves when a mode is picked, the streamed text stays on whole
/// pixels and repaints only its own lines, the HUD names what really
/// drafts, and the CLI's spoken name for S-Mode reads as S-Mode.
@MainActor
final class StableLayoutAndDrafterTruthTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    private static func fittingSize<V: View>(_ view: V) -> CGSize {
        NSHostingView(rootView: view).fittingSize
    }

    private func health(_ extra: String, generationMode: String = "mtp") throws -> HealthPayload {
        let json = """
        {
          "ok": true, "model": "m", "model_path": "/m", "generation_mode": "\(generationMode)",
          "load_mtp": true, "mtp_enabled": true, "depth": 2, "profile": {},
          "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen4"
          \(extra.isEmpty ? "" : "," + extra)
        }
        """
        return try JSONDecoder().decode(HealthPayload.self, from: Data(json.utf8))
    }

    // MARK: Nothing moves when the mode changes

    func testSpeedAndCacheKeepTheSameHeightAcrossTurns() {
        for width: CGFloat in [380, 720] {
            let waiting = ActivityTab.turnCard("Speed", subtitle: "Where the last agent turn spent time.") {
                EmptyView()
            } content: {
                Text("No request completed yet.")
            }
            let height = Self.fittingSize(waiting.frame(width: width)).height
            XCTAssertGreaterThan(height, 200)
            for (title, count) in [("Speed", 7), ("Cache", 6)] {
                let card = ActivityTab.turnCard(title, subtitle: "Why the last agent turn was fast or slow.") {
                    PillBadge(text: "Long status label", systemImage: "bolt.fill")
                } content: {
                    VStack(spacing: 8) {
                        ForEach(0..<count, id: \.self) { _ in
                            Text(String(repeating: "Long request details ", count: 24))
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                XCTAssertEqual(Self.fittingSize(card.frame(width: width)).height, height, title)
            }
        }
    }

    func testInFlightReboundsDoubleTheDelayThenItDecays() {
        var panel = InFlightHeight.Reservation()
        var now = ContinuousClock.now
        panel.commit(100, at: now)
        XCTAssertEqual(panel.delay(at: now), .seconds(2))
        for expected in [4, 8, 10, 10] {
            now += panel.delay(at: now)
            panel.commit(20, at: now)
            now += .seconds(2)
            panel.commit(100, at: now)
            panel.commit(200, at: now)
            XCTAssertEqual(panel.delay(at: now), .seconds(expected))
        }
        XCTAssertEqual(panel.delay(at: now + .seconds(9)), .seconds(10))
        XCTAssertEqual(panel.delay(at: now + .seconds(10)), .seconds(9))
        XCTAssertEqual(panel.delay(at: now + .seconds(50)), .seconds(5))
        XCTAssertEqual(panel.delay(at: now + .seconds(100)), .seconds(2))
    }

    func testInFlightGrowthOutsideReboundWindowKeepsTheBaseDelay() {
        var panel = InFlightHeight.Reservation()
        let now = ContinuousClock.now
        panel.commit(100, at: now)
        panel.commit(20, at: now + .seconds(2))
        let late = now + .milliseconds(4001)
        panel.commit(100, at: late)
        XCTAssertEqual(panel.delay(at: late), .seconds(2))
    }

    func testInFlightHeightGrowsImmediatelyAndDelaysOnlyShrinkage() async throws {
        func panel(_ height: CGFloat) -> some View {
            Color.clear.frame(width: 420, height: height).modifier(InFlightHeight())
        }
        let host = NSHostingView(rootView: panel(100))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 420, height: 240),
                              styleMask: .borderless, backing: .buffered, defer: false)
        window.contentView = host
        window.display()
        func show(_ height: CGFloat) async throws -> CGFloat {
            host.rootView = panel(height)
            host.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(50))
            return host.fittingSize.height
        }
        let active = try await show(100)
        let gap = try await show(20)
        let moreRequests = try await show(200)
        XCTAssertEqual(active, 100)
        XCTAssertEqual(gap, 100)
        XCTAssertEqual(moreRequests, 200)
        let fewerRequests = try await show(100)
        XCTAssertEqual(fewerRequests, 200)
        try await Task.sleep(for: .milliseconds(2200))
        XCTAssertEqual(host.fittingSize.height, 100)
    }

    /// The dial is the same size on Default and on S-Mode, in every
    /// language: one label weight, one label width.
    func testTheDialIsTheSameSizeInBothModes() {
        for language in [AppLanguage.english, .german, .japanese, .arabic] {
            L10n.activate(language)
            let sizes = MTPLXComputeMode.allCases.map { mode in
                Self.fittingSize(SModeRedDialView(mode: .constant(mode), identifier: "dial"))
            }
            XCTAssertEqual(sizes[0], sizes[1], "\(language.code)")
            XCTAssertGreaterThan(sizes[0].width, 100)
        }
    }

    /// `EXACT` and `FASTER` are different widths. The slot is as wide as
    /// the wider one whichever it shows, so the text beside it never moves.
    func testTheTagSlotKeepsTheWidthOfItsWidestWord() {
        let tags = ModelControlWording.computeModeTags
        XCTAssertEqual(tags, ["Exact", "Faster"])
        let bare = tags.map { Self.fittingSize(ChromeTag(text: $0)).width }
        XCTAssertNotEqual(bare[0], bare[1], "the two tags no longer differ in width; the slot proves nothing")
        let slots = tags.map { Self.fittingSize(ChromeTagSlot(text: $0, candidates: tags)).width }
        XCTAssertEqual(slots[0], slots[1])
        XCTAssertEqual(slots[0], bare.max())
    }

    /// The readout plate under the dial: one line for Default, more and a
    /// command for S-Mode. Laid out together it has one size for both.
    func testTheComputeModeReadoutHasOneSizeForBothModes() {
        func plate(_ selection: MTPLXComputeMode) -> some View {
            StableReadoutStack(choices: MTPLXComputeMode.allCases, selection: selection) { choice in
                ModelControlReadout(
                    tag: ModelControlWording.computeModeTag(choice),
                    text: choice.explanation,
                    flag: choice.cliFlagDisplay,
                    reservedTags: ModelControlWording.computeModeTags,
                    identifier: "readout"
                )
            }
            .frame(width: 520)
        }
        let sizes = MTPLXComputeMode.allCases.map { Self.fittingSize(plate($0)) }
        XCTAssertEqual(sizes[0], sizes[1])

        // Shown one at a time they do differ, which is what used to move
        // every row under the plate.
        let alone = MTPLXComputeMode.allCases.map { mode in
            Self.fittingSize(
                ModelControlReadout(
                    tag: ModelControlWording.computeModeTag(mode),
                    text: mode.explanation,
                    flag: mode.cliFlagDisplay,
                    identifier: "readout"
                )
                .frame(width: 520)
            )
        }
        XCTAssertNotEqual(alone[0].height, alone[1].height)
        XCTAssertEqual(sizes[0].height, alone.map(\.height).max())
    }

    /// A segmented bar is the same width whichever segment is picked: the
    /// selected title's heavier weight is reserved for every segment.
    func testASegmentedBarIsTheSameWidthForEverySelection() {
        let modes = MTPLXNgramTableMode.allCases
        let widths = modes.map { selected in
            Self.fittingSize(
                ChromeSegmentedControl(
                    segments: modes.map { .init(id: $0.rawValue, value: $0, title: $0.title) },
                    selection: .constant(selected),
                    identifier: "bar",
                    label: "bar"
                )
            ).width
        }
        XCTAssertGreaterThan(widths.count, 1)
        XCTAssertEqual(Set(widths).count, 1, "\(widths)")
    }

    /// The narrow window's section chips: an unsaved edit lights a dot that
    /// was always laid out, so no chip grows and none after it is pushed.
    func testSectionChipsDoNotGrowWhenAnEditIsUnsaved() {
        func chips(_ unsaved: Set<SettingsSection>) -> CGSize {
            Self.fittingSize(
                SettingsSectionChips(
                    selection: .constant(.model),
                    search: SettingsSearch(),
                    unsaved: unsaved,
                    onSelect: { _ in }
                )
                .fixedSize()
            )
        }
        XCTAssertEqual(chips([]), chips([.model]))
        XCTAssertEqual(chips([]), chips(Set(SettingsSection.allCases)))
    }

    /// Clicking FanModeToggle never inserts a 22 pt spinner sibling in either
    /// popover (`fillsWidth: true`) or Settings (`fillsWidth: false`) mode.
    func testFanModeToggleGeometryIsInvariantAcrossPendingState() {
        for fillsWidth in [true, false] {
            let idle = Self.fittingSize(
                FanModeToggle(
                    activeMode: .max,
                    pending: false,
                    fillsWidth: fillsWidth,
                    tiers: MTPLXFanMode.allCases,
                    onSelect: { _ in }
                )
            )
            let busy = Self.fittingSize(
                FanModeToggle(
                    activeMode: .max,
                    pending: true,
                    fillsWidth: fillsWidth,
                    tiers: MTPLXFanMode.allCases,
                    onSelect: { _ in }
                )
            )
            XCTAssertEqual(idle.width, busy.width, accuracy: 0.5, "fillsWidth=\(fillsWidth)")
            XCTAssertEqual(idle.height, busy.height, accuracy: 0.5, "fillsWidth=\(fillsWidth)")
        }
    }

    /// Stopped-daemon edits save immediately and never flash the Apply + Restart bar.
    func testInferenceOverlayOnlyShowsApplyBarWhileEngineIsRunning() {
        XCTAssertFalse(InferenceParamsOverlay.showsApplyBar(engineUp: false, restartChoicesDirty: true))
        XCTAssertFalse(InferenceParamsOverlay.showsApplyBar(engineUp: false, restartChoicesDirty: false))
        XCTAssertFalse(InferenceParamsOverlay.showsApplyBar(engineUp: true, restartChoicesDirty: false))
        XCTAssertTrue(InferenceParamsOverlay.showsApplyBar(engineUp: true, restartChoicesDirty: true))
    }

    /// Mid-stream `**word*` (and `__word_`, `***word**`) must stay plain text
    /// until the closing delimiter arrives, never flashing as `*` + *italic*.
    func testPartialBoldDelimiterDoesNotFlashItalicMidStream() {
        let surface = StreamingProseNSView(frame: NSRect(x: 0, y: 0, width: 548, height: 100))
        surface.layout()
        let coordinator = StreamingProseTextSurface.Coordinator()

        func hasItalicTrait(in storage: NSTextStorage) -> Bool {
            var found = false
            storage.enumerateAttribute(
                .font,
                in: NSRange(location: 0, length: storage.length)
            ) { value, _, stop in
                if let font = value as? NSFont,
                   NSFontManager.shared.traits(of: font).contains(.italicFontMask)
                {
                    found = true
                    stop.pointee = true
                }
            }
            return found
        }

        func hasBoldTrait(in storage: NSTextStorage) -> Bool {
            var found = false
            storage.enumerateAttribute(
                .font,
                in: NSRange(location: 0, length: storage.length)
            ) { value, _, stop in
                if let font = value as? NSFont,
                   NSFontManager.shared.traits(of: font).contains(.boldFontMask)
                {
                    found = true
                    stop.pointee = true
                }
            }
            return found
        }

        for partial in ["Hello **word*", "Hello __word_", "Hello ***word**"] {
            let block = StreamingDocumentBlock(id: 0, text: partial, kind: .unfinished, finalized: false)
            StreamingProseTextSurface.apply(blocks: [block], to: surface, coordinator: coordinator)
            XCTAssertEqual(surface.textStorage.string, partial, partial)
            XCTAssertFalse(hasItalicTrait(in: surface.textStorage), "italic flash on \(partial)")
            XCTAssertFalse(hasBoldTrait(in: surface.textStorage), "premature bold on \(partial)")
        }

        // Completing the closing `*` snaps cleanly to bold with zero italic.
        let completedBold = StreamingDocumentBlock(id: 0, text: "Hello **word**", kind: .unfinished, finalized: false)
        StreamingProseTextSurface.apply(blocks: [completedBold], to: surface, coordinator: coordinator)
        XCTAssertEqual(surface.textStorage.string, "Hello word")
        XCTAssertTrue(hasBoldTrait(in: surface.textStorage))
        XCTAssertFalse(hasItalicTrait(in: surface.textStorage))

        // True single-asterisk italic still renders italic.
        let trueItalic = StreamingDocumentBlock(id: 0, text: "Hello *word*", kind: .unfinished, finalized: false)
        StreamingProseTextSurface.apply(blocks: [trueItalic], to: surface, coordinator: coordinator)
        XCTAssertEqual(surface.textStorage.string, "Hello word")
        XCTAssertTrue(hasItalicTrait(in: surface.textStorage))
    }

    // MARK: Streamed text: whole pixels, small repaints

    func testTheDevicePixelSnapCancelsTheSubPixelRemainder() {
        typealias Surface = StreamingProseNSView
        // On whole pixels already: nothing to do, at either scale.
        XCTAssertEqual(Surface.devicePixelSnapOffset(windowOrigin: NSPoint(x: 120, y: 48), scale: 1), .zero)
        XCTAssertEqual(Surface.devicePixelSnapOffset(windowOrigin: NSPoint(x: 120.5, y: 48.5), scale: 2), .zero)
        // A centered column on a 1x display sits on a half point.
        let half = Surface.devicePixelSnapOffset(windowOrigin: NSPoint(x: 120.5, y: 48.25), scale: 1)
        XCTAssertEqual((120.5 + half.width).truncatingRemainder(dividingBy: 1), 0, accuracy: 1e-9)
        XCTAssertEqual(abs(half.width), 0.5, accuracy: 1e-9)
        // Window y runs up and the view's runs down: the correction that
        // lowers the origin by a quarter point in the window is +0.25 here.
        XCTAssertEqual(half.height, 0.25, accuracy: 1e-9)
        // A quarter point at 2x is half a pixel.
        let quarter = Surface.devicePixelSnapOffset(windowOrigin: NSPoint(x: 10.25, y: 0), scale: 2)
        XCTAssertEqual(abs(quarter.width), 0.25, accuracy: 1e-9)
        // The shift never exceeds half a pixel, and float noise is not one.
        XCTAssertEqual(Surface.devicePixelSnapOffset(windowOrigin: NSPoint(x: 99.9999999, y: 0), scale: 2), .zero)
        XCTAssertEqual(Surface.devicePixelSnapOffset(windowOrigin: .zero, scale: 0), .zero)
    }

    /// A tick that extends the last line repaints that line, not the rest
    /// of its 256 pt band.
    func testATailEditRepaintsItsOwnLinesNotTheWholeBand() {
        let surface = StreamingProseNSView(frame: NSRect(x: 0, y: 0, width: 548, height: 100))
        surface.layout()
        let coordinator = StreamingProseTextSurface.Coordinator()
        var blocks = (0..<3).map { line in
            StreamingDocumentBlock(
                id: line,
                text: "Settled line \(line) of the answer.",
                kind: .plain,
                finalized: true
            )
        }
        blocks.append(StreamingDocumentBlock(id: 3, text: "The line being", kind: .unfinished, finalized: false))
        StreamingProseTextSurface.apply(blocks: blocks, to: surface, coordinator: coordinator)
        XCTAssertEqual(surface.bandCount, 1)

        blocks[3] = StreamingDocumentBlock(id: 3, text: "The line being typed", kind: .unfinished, finalized: false)
        StreamingProseTextSurface.apply(blocks: blocks, to: surface, coordinator: coordinator)

        let dirty = try? XCTUnwrap(surface.lastPartialBandDirtyRect)
        let height = dirty?.height ?? .infinity
        XCTAssertLessThan(height, 64, "a one-line edit dirtied \(height) pt of a 256 pt band")
        XCTAssertGreaterThanOrEqual(height, 16)
        // It ends where the text ends, a few points of margin past it.
        XCTAssertLessThanOrEqual(dirty?.maxY ?? .infinity, surface.measuredHeight + 8)
        XCTAssertLessThan(surface.measuredHeight, StreamingProseNSView.bandHeight / 2)
    }

    // MARK: The HUD names what drafts

    /// The daemon's own statement of what speculates is the truth, in both
    /// directions.
    func testTheDaemonsOwnStatementDecidesTheDrafter() throws {
        let block = try health(#""smode_runtime": {"mode": "smode_std", "speculation_active": "block-drafter"}"#)
        XCTAssertNotNil(BlockDrafterReadout(health: block, settings: MutableSettings(generationMode: "mtp")))

        let mtp = try health(
            #""smode_runtime": {"mode": "smode_std", "speculation_active": "mtp"}"#,
            generationMode: "block-drafter"
        )
        XCTAssertNil(BlockDrafterReadout(health: mtp, settings: MutableSettings(generationMode: "block-drafter")))
    }

    /// The daemon says nothing about speculation, and its two endpoints
    /// disagree for a poll after a mode change. A stale "mtp" must never put
    /// D2 on screen while blocks are drafted.
    func testAStaleMTPSettingNeverHidesTheBlockDrafter() throws {
        let draftingNow = try health("", generationMode: "block-drafter")
        XCTAssertNil(draftingNow.effectiveSModeRuntime)
        let staleSettings = MutableSettings(generationMode: "mtp")
        XCTAssertEqual(
            BlockDrafterReadout(health: draftingNow, settings: staleSettings)?.label,
            "Block Drafter"
        )
        // The other way round: /health is the stale one.
        let staleHealth = try health("", generationMode: "mtp")
        XCTAssertNotNil(
            BlockDrafterReadout(health: staleHealth, settings: MutableSettings(generationMode: "dflash2-block-draft"))
        )
        // Both agree on MTP: the depth is the truth, whatever an old request used.
        let oldRequest = MetricsLatest(values: ["request_generation_mode": .string("block-drafter")])
        XCTAssertNil(BlockDrafterReadout(health: staleHealth, settings: staleSettings, latest: oldRequest))
    }

    /// Default mode drafts with the block drafter too (MTPLX 3), so the
    /// compute mode is no veto: a daemon that reports Default and names the
    /// block drafter is believed, as one that reports S-Mode is.
    func testADaemonThatReportsDefaultCanShowTheBlockDrafter() throws {
        let named = MutableSettings(generationMode: "block-drafter")
        let reportsDefault = try health(#""compute_mode": "lossless""#)
        XCTAssertEqual(BlockDrafterReadout(health: reportsDefault, settings: named)?.label, "Block Drafter")
        // Its own statement of what speculates still comes first.
        let statesMTP = try health(#""compute_mode": "lossless", "smode_runtime": {"mode": "lossless", "speculation_active": "mtp"}"#)
        XCTAssertNil(BlockDrafterReadout(health: statesMTP, settings: named))
        let statesDrafter = try health(#""compute_mode": "lossless", "smode_runtime": {"mode": "lossless", "speculation_active": "block-drafter"}"#)
        XCTAssertNotNil(BlockDrafterReadout(health: statesDrafter, settings: MutableSettings(generationMode: "mtp")))
        // A daemon that reports S-Mode, or none at all, keeps it.
        let reportsSMode = try health(#""compute_mode": "smode_std""#)
        XCTAssertNotNil(BlockDrafterReadout(health: reportsSMode, settings: named))
        XCTAssertNotNil(BlockDrafterReadout(health: try health(""), settings: named))
    }

    // MARK: CLI parity

    /// `mtplx serve --shit-mode` is the CLI's spoken name for S-Mode. A
    /// settings file or a daemon that names it reads as S-Mode, and the app
    /// still launches with the one canonical flag.
    func testTheSpokenAliasReadsAsSModeAndLaunchesWithTheCanonicalFlag() {
        for spelling in ["shit_mode", "shitmode", "shit-mode", " Shit_Mode ", "SHITMODE"] {
            let mode = MTPLXComputeMode.normalized(spelling)
            XCTAssertEqual(mode, .smodeStandard, spelling)
            XCTAssertEqual(mode.cliArguments, ["--s-mode"], spelling)
            XCTAssertFalse(MTPLXComputeMode.namesRetiredExtremeTier(spelling))
        }
        // Nothing nearby is swept in with it.
        for other in ["shit", "mode", "lossless", "", "s"] {
            XCTAssertEqual(MTPLXComputeMode.normalized(other), .lossless, other)
        }
        XCTAssertEqual(MTPLXComputeMode.normalized(nil), .lossless)
    }
}
