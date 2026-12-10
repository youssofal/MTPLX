import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

final class CuaPass1FixHostTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.resetBundleCache()
        L10n.activate(.english)
    }

    @MainActor
    func testRegisteredStageFormatsBlockDrafterAcceptanceWithoutFabricatingZeroAtD3() {
        let withMeasured = ForgeVerification(
            arTokS: 190.0,
            tokSByDepth: [0: 190.0, 3: 284.7],
            acceptanceByDepth: [:],
            bestDepth: 3,
            multiplierVsAr: 1.50,
            verifiedOnHardware: "Apple M5 Max",
            sampler: ForgeSampler(temperature: 1.0, topP: 0.95, topK: 20),
            generationMode: "block-drafter",
            acceptanceRate: 997.0 / 1742.0,
            acceptedDrafts: 997,
            draftedTokens: 1742
        )
        let line = RegisteredStage.formattedVerificationLine(withMeasured)
        XCTAssertTrue(line.contains("Block Drafter"), line)
        XCTAssertTrue(line.contains("57% accept"), line)
        XCTAssertFalse(line.contains("0%"), line)
        XCTAssertFalse(line.contains("D3"), line)

        let withoutRate = ForgeVerification(
            arTokS: 190.0,
            tokSByDepth: [3: 284.7],
            acceptanceByDepth: [:],
            bestDepth: 3,
            multiplierVsAr: 1.50,
            verifiedOnHardware: "Apple M5 Max",
            sampler: ForgeSampler(temperature: 1.0, topP: 0.95, topK: 20),
            generationMode: "block-drafter"
        )
        let fallbackLine = RegisteredStage.formattedVerificationLine(withoutRate)
        XCTAssertTrue(fallbackLine.contains("Block Drafter"), fallbackLine)
        XCTAssertFalse(fallbackLine.contains("0%"), fallbackLine)
        XCTAssertFalse(fallbackLine.contains("D3"), fallbackLine)
    }

    @MainActor
    func testModelPickerRemovalSizePrefersMeasuredInstalledDirectorySize() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-picker-size-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try Data(repeating: 0x42, count: 48_000).write(to: dir.appendingPathComponent("model.safetensors"))

        let staleSourceEstimate: Int64 = 113_650_000_000
        let measured = ModelPickerOverlay.removalSizeBytes(
            installedPath: dir.path,
            fallbackSizeBytes: staleSourceEstimate
        )
        XCTAssertGreaterThanOrEqual(measured, 48_000)
        XCTAssertLessThan(measured, 1_000_000)
    }

    @MainActor
    func testStreamingProseCanAppendPlainDeltaForMarkdownLinesAndGuardsDelimiters() {
        XCTAssertTrue(StreamingProseMarkdownFormatter.canAppendPlainDelta(
            to: "1. **Architecture** keeps streaming",
            delta: " smooth"
        ))
        XCTAssertTrue(StreamingProseMarkdownFormatter.canAppendPlainDelta(
            to: "- Bullet item with `code` and",
            delta: " more text"
        ))
        XCTAssertTrue(StreamingProseMarkdownFormatter.canAppendPlainDelta(
            to: "## Section Heading",
            delta: " Title"
        ))
        // Trailing space on a formatted markdown line must fall back so CommonMark
        // whitespace stripping never drops the space between tokens.
        XCTAssertFalse(StreamingProseMarkdownFormatter.canAppendPlainDelta(
            to: "1. **Architecture** keeps streaming ",
            delta: "smooth"
        ))
        // Unclosed bold/italic markers MUST fall back so `**word*` never flashes italic.
        XCTAssertFalse(StreamingProseMarkdownFormatter.canAppendPlainDelta(
            to: "1. **word",
            delta: "s"
        ))
        XCTAssertFalse(StreamingProseMarkdownFormatter.canAppendPlainDelta(
            to: "1. **word*",
            delta: "more"
        ))
        XCTAssertFalse(StreamingProseMarkdownFormatter.canAppendPlainDelta(
            to: "Plain line ",
            delta: "**bold"
        ))
    }

    @MainActor
    func testStreamingProseSurfaceTailDeltaMatchesFullFormatOnNumberedBoldLine() {
        let surface = StreamingProseNSView(frame: NSRect(x: 0, y: 0, width: 520, height: 200))
        let coordinator = StreamingProseTextSurface.Coordinator()

        let step1 = [StreamingDocumentBlock(id: 1, text: "1. **Setup** install", kind: .unfinished, finalized: false)]
        StreamingProseTextSurface.apply(blocks: step1, to: surface, coordinator: coordinator)

        let step2 = [StreamingDocumentBlock(id: 1, text: "1. **Setup** install cleanly on Mac", kind: .unfinished, finalized: false)]
        StreamingProseTextSurface.apply(blocks: step2, to: surface, coordinator: coordinator)

        let expected = StreamingProseMarkdownFormatter.formatLine("1. **Setup** install cleanly on Mac", finalized: false)
        XCTAssertEqual(surface.textStorage.string, expected.string)

        // Trailing-space split must also preserve exact text without losing whitespace.
        let surface2 = StreamingProseNSView(frame: NSRect(x: 0, y: 0, width: 520, height: 200))
        let coordinator2 = StreamingProseTextSurface.Coordinator()
        StreamingProseTextSurface.apply(
            blocks: [StreamingDocumentBlock(id: 1, text: "1. **Setup** install ", kind: .unfinished, finalized: false)],
            to: surface2,
            coordinator: coordinator2
        )
        StreamingProseTextSurface.apply(
            blocks: [StreamingDocumentBlock(id: 1, text: "1. **Setup** install cleanly on Mac", kind: .unfinished, finalized: false)],
            to: surface2,
            coordinator: coordinator2
        )
        XCTAssertEqual(surface2.textStorage.string, expected.string)
    }

    @MainActor
    func testSModeRedDialNonInteractivePreservesVisualState() {
        var mode: MTPLXComputeMode = .smodeStandard
        let binding = Binding(get: { mode }, set: { mode = $0 })
        let dial = SModeRedDialView(mode: binding, identifier: "test.dial", isInteractive: false)
        XCTAssertFalse(dial.isInteractive)
    }
}
