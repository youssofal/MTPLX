import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// Regression tests for issue #697: expanding the Thought disclosure after
/// stopping a model mid-thought (especially after a long repetition loop)
/// must render visible, selectable text inside a bounded viewport-sized layer
/// rather than a single giant CGDrawingLayer that exceeds Metal's 16,384 px
/// backing texture limit.
final class SettledThoughtWellTests: XCTestCase {
    @MainActor
    func testShortThoughtHugsContentHeightAndIsNonZero() {
        let short = "First step of reasoning.\nSecond step."
        let measured = SettledThoughtWell.measuredHeight(for: short, width: 552)
        XCTAssertGreaterThan(measured, 16)
        XCTAssertLessThan(measured, ThoughtViewportMetrics.settledMaxHeight)
    }

    @MainActor
    func testLongRepeatingThoughtClampsHeightUsesTextKit1AndKeepsBackingLayerBounded() {
        let repeatedLines = (1...800)
            .map { "Repeating thought line \($0): checking the same hypothesis over and over again." }
            .joined(separator: "\n")
        let singleUnbrokenLine = String(
            repeating: "repeating thought token without newline ",
            count: 1_500
        )

        for (label, thought) in [
            ("multi-line repetition", repeatedLines),
            ("single-line repetition", singleUnbrokenLine),
        ] {
            let measured = SettledThoughtWell.measuredHeight(for: thought, width: 552)
            XCTAssertEqual(
                measured,
                ThoughtViewportMetrics.settledMaxHeight,
                "long \(label) must clamp to settledMaxHeight"
            )

            let view = ScrollView(.vertical) {
                VStack(alignment: .leading, spacing: 16) {
                    SettledThoughtWell(content: thought)
                        .padding(12)
                        .frame(maxWidth: 576, alignment: .leading)
                }
                .frame(maxWidth: 768)
                .padding(24)
                .frame(maxWidth: .infinity)
            }

            let host = NSHostingView(rootView: view)
            let window = NSWindow(
                contentRect: NSRect(x: 0, y: 0, width: 800, height: 600),
                styleMask: [.titled],
                backing: .buffered,
                defer: false
            )
            window.contentView = host
            host.frame = NSRect(x: 0, y: 0, width: 800, height: 600)
            window.display()
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.05))

            let scrollView = findSubview(of: SettledThoughtContainerScrollView.self, in: host)
            XCTAssertNotNil(scrollView, "expected SettledThoughtContainerScrollView for \(label)")
            guard let scrollView else { continue }

            let textView = scrollView.thoughtTextView
            XCTAssertEqual(textView.string, thought, "full thought must be preserved for \(label)")
            XCTAssertFalse(textView.isEditable)
            XCTAssertTrue(textView.isSelectable)
            XCTAssertNotNil(textView.layoutManager, "must use TextKit 1 layout manager for \(label)")
            XCTAssertTrue(
                textView.layoutManager?.allowsNonContiguousLayout == true,
                "must enable non-contiguous layout for \(label)"
            )
            XCTAssertEqual(
                scrollView.bounds.height,
                ThoughtViewportMetrics.settledMaxHeight,
                accuracy: 2.0,
                "viewport height must match settledMaxHeight for \(label)"
            )

            // No single SwiftUI CGDrawingLayer should exist for the thought text,
            // and the NSTextView's rendered ContentLayer must stay viewport-sized
            // (well below Metal's 8,192 pt @2x = 16,384 px texture ceiling).
            if let contentLayer = textView.layer?.sublayers?.first {
                XCTAssertLessThanOrEqual(
                    contentLayer.bounds.height,
                    ThoughtViewportMetrics.settledMaxHeight + 64,
                    "rendered backing ContentLayer exceeded viewport height for \(label)"
                )
            }
            XCTAssertFalse(
                hasOversizedCGDrawingLayer(in: host, limitPoints: 4_096),
                "found oversized non-tiled CGDrawingLayer for \(label)"
            )

            // Verify actual non-empty glyph pixels are painted inside the viewport.
            let rep = scrollView.bitmapImageRepForCachingDisplay(in: scrollView.bounds)
            XCTAssertNotNil(rep)
            if let rep {
                scrollView.cacheDisplay(in: scrollView.bounds, to: rep)
                var visibleGlyphPixels = 0
                for y in stride(from: 0, to: rep.pixelsHigh, by: 2) {
                    for x in stride(from: 0, to: rep.pixelsWide, by: 2) {
                        if let color = rep.colorAt(x: x, y: y), color.alphaComponent > 0.1 {
                            visibleGlyphPixels += 1
                        }
                    }
                }
                XCTAssertGreaterThan(
                    visibleGlyphPixels,
                    100,
                    "thought viewport rendered blank pixels for \(label)"
                )
            }
        }
    }

    @MainActor
    private func findSubview<T: NSView>(of type: T.Type, in root: NSView) -> T? {
        if let match = root as? T { return match }
        for subview in root.subviews {
            if let match = findSubview(of: type, in: subview) { return match }
        }
        return nil
    }

    @MainActor
    private func hasOversizedCGDrawingLayer(in root: NSView, limitPoints: CGFloat) -> Bool {
        func checkLayer(_ layer: CALayer) -> Bool {
            let name = String(describing: type(of: layer))
            if name.contains("CGDrawingLayer") && layer.bounds.height > limitPoints {
                return true
            }
            return (layer.sublayers ?? []).contains(where: checkLayer)
        }
        if let layer = root.layer, checkLayer(layer) { return true }
        return root.subviews.contains { hasOversizedCGDrawingLayer(in: $0, limitPoints: limitPoints) }
    }
}
