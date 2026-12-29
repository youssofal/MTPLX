import SwiftUI
import XCTest

@testable import MTPLXAppHost

/// Why a start failed was cut after two lines, about 50 letters at 420
/// points, and what to do about it stood in the rest.
@MainActor
final class WindowNoticeTests: XCTestCase {
    private func height(_ words: String, in width: CGFloat) -> CGFloat {
        NSHostingController(rootView: WindowNotice(symbol: "fan", words: words, tint: .red) {
            Button("View Logs") {}
            Button("Dismiss") {}
        }).sizeThatFits(in: CGSize(width: width, height: 2_000)).height
    }

    func testANarrowWindowShowsAllTheWords() {
        let reason = "Model failed to start: my-own-27b was moved, renamed or deleted. "
            + "Put it back and start again, or pick another model."
        let line = height("two\nlines", in: 420) - height("one", in: 420)
        XCTAssertGreaterThan(line, 10)
        XCTAssertGreaterThanOrEqual(height(reason, in: 420), height("one", in: 420) + 2 * line)
        XCTAssertLessThanOrEqual(height(String(repeating: reason, count: 30), in: 420), height("one", in: 420) + 7 * line + 1)
        XCTAssertLessThanOrEqual(height(reason, in: 731), height("two\nlines", in: 731), "a wider window stays as it is")
    }
}
