import AppKit
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// What the live app showed on a Retina panel: streamed text drawn at 1x
/// and stretched, a decode dial pinned at 100, puck rings that touched,
/// and helper lines that outlived the response they were waiting for.
@MainActor
final class LiveQAPolishTests: XCTestCase {
    func testAHandMadeLayerTakesTheWindowScaleThenTheScreenThenRetina() {
        XCTAssertEqual(StreamingStaticLayer.backingScale(window: 2, screen: 1), 2)
        XCTAssertEqual(StreamingStaticLayer.backingScale(window: 1, screen: 2), 1)
        XCTAssertEqual(StreamingStaticLayer.backingScale(window: nil, screen: 1), 1)
        XCTAssertEqual(StreamingStaticLayer.backingScale(window: nil, screen: nil), 2)
    }

    func testLiveTailLayerIsAtThePanelScaleBeforeAndAfterItJoinsAWindow() throws {
        let surface = LiveTailTextSurface(frame: NSRect(x: 0, y: 0, width: 200, height: 72))
        let layer = try XCTUnwrap(surface.layer)
        XCTAssertTrue(layer is StreamingStaticLayer)
        // AppKit leaves a custom backing layer at 1x for good, so before
        // there is a window the view has already taken the screen's scale.
        XCTAssertEqual(
            layer.contentsScale,
            StreamingStaticLayer.backingScale(window: nil, screen: NSScreen.main?.backingScaleFactor)
        )

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 240, height: 120),
            styleMask: [.borderless],
            backing: .buffered,
            defer: true
        )
        window.isReleasedWhenClosed = false
        window.contentView?.addSubview(surface)
        XCTAssertEqual(layer.contentsScale, window.backingScaleFactor)

        // The window moves to a panel of another scale.
        layer.contentsScale = window.backingScaleFactor == 1 ? 2 : 1
        surface.needsDisplay = false
        surface.viewDidChangeBackingProperties()
        XCTAssertEqual(layer.contentsScale, window.backingScaleFactor)
        XCTAssertTrue(surface.needsDisplay, "a new scale has to redraw the text at it")
    }

    func testDecodeDialTakesTheFaceThatHoldsThePeak() {
        XCTAssertEqual(GaugeMode.tps(decode: 62, max: 0).tickStops, [0, 5, 10, 25, 50, 75, 100])
        XCTAssertEqual(GaugeMode.tps(decode: 150, max: 160).axisMax, 200)
        XCTAssertEqual(GaugeMode.tps(decode: 194, max: 218).axisMax, 300)
        XCTAssertEqual(GaugeMode.tps(decode: 194, max: 345).axisMax, 400)
        XCTAssertEqual(GaugeMode.tps(decode: 427, max: 427).axisMax, 800)
        XCTAssertEqual(GaugeMode.tps(decode: 5_000, max: 0).axisMax, 800)
        // A slower turn keeps the face its fastest one earned.
        XCTAssertEqual(GaugeMode.tps(decode: 150, max: 345).axisMax, 400)
    }

    func testDecodeRecordHasNoPositionDuringPrefill() {
        let decode = GaugeMode.tps(decode: 30, max: 75)
        let prefill = GaugeMode.prefill(progress: 0.4, livePrefillTPS: 800, eta: nil, requestId: nil)
        let position = GaugeMode.tps(decode: 75, max: 75).scaledValue
        XCTAssertEqual([decode, prefill, decode].map { $0.stickyMaxFraction(75) }, [position, nil, position])
        XCTAssertNil(decode.stickyMaxFraction(0))
        XCTAssertNil(GaugeMode.loading(phase: .starting).stickyMaxFraction(75))
    }

    func testDecodeNeedleSweepsAndNeverRestsOnTheEndStop() {
        var last = 0.0
        for speed in stride(from: 10.0, through: 790, by: 5) {
            let fraction = GaugeMode.tps(decode: speed, max: speed).scaledValue
            XCTAssertLessThan(fraction, 1, "\(speed) tok/s pegs the dial")
            if speed >= 100 {
                // A faster face is taken only once it reads past its middle.
                XCTAssertGreaterThan(fraction, 0.5, "\(speed) tok/s sits low on its face")
            }
            last = fraction
        }
        XCTAssertGreaterThan(last, 0.9)
        // On one face the needle only rises with speed.
        let onOneFace = [194.0, 218, 300, 345].map {
            GaugeMode.tps(decode: $0, max: 345).scaledValue
        }
        XCTAssertEqual(onOneFace, onOneFace.sorted())
        XCTAssertEqual(Set(onOneFace).count, onOneFace.count)
    }

    func testEveryDecodeFaceKeepsTheSameSevenMarks() {
        for face in GaugeMode.decodeFaces {
            XCTAssertEqual(face.count, 7)
            XCTAssertEqual(face.first, 0)
            XCTAssertEqual(face, face.sorted())
        }
        let tops = GaugeMode.decodeFaces.compactMap(\.last)
        XCTAssertEqual(tops, [100, 200, 300, 400, 800])
    }

    func testNeighbouringPuckRingsStayClearOfEachOther() {
        XCTAssertGreaterThanOrEqual(SModePuckRing.clearance, 4)
        XCTAssertEqual(SModePuckRing.outset, SModePuckRing.gap + SModePuckRing.lineWidth)
    }

    func testAcceptanceHintsEndWithTheFirstResponse() {
        let blockDrafter = tr("Block drafter acceptance appears after your first response.")
        let open = tr("Counters appear after your first response.")
        // S-Mode, or a block drafter the engine reports, never reads as MTP, and before
        // the engine has said which drafter runs the line names none.
        XCTAssertFalse(open.contains("MTP"))
        XCTAssertEqual(
            AcceptanceSection.emptyStateText(blockDrafter: true, arMode: false, awaitingFirstResponse: true),
            blockDrafter
        )
        XCTAssertEqual(
            AcceptanceSection.emptyStateText(blockDrafter: false, arMode: false, awaitingFirstResponse: true),
            open
        )
        // After a response the mean P is live, so neither line stays.
        XCTAssertNil(AcceptanceSection.emptyStateText(blockDrafter: true, arMode: false, awaitingFirstResponse: false))
        XCTAssertNil(AcceptanceSection.emptyStateText(blockDrafter: false, arMode: false, awaitingFirstResponse: false))
        // No draft depth is a standing fact, not a wait.
        XCTAssertNotNil(AcceptanceSection.emptyStateText(blockDrafter: false, arMode: true, awaitingFirstResponse: false))
    }
}
