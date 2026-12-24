import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// A finished answer is drawn by other code than the one being written. It
/// flattened nested lists, wrote "---" out as three dashes and cut the end
/// off code with long lines, all of which the live text had shown right.
final class FinishedAnswerLayoutTests: XCTestCase {
    func testAFinishedAnswerKeepsItsNestedListsRulesAndQuotes() {
        let source = """
        1. First
           goes on
        2. Second
           - inside
             1. deeper
        ---
        > said
        > twice
        > > and an answer to it
        * * *
        Plain - and not a list.
        """
        XCTAssertEqual(AssistantProseLine.parse(source).map(\.kind), [
            .ordered(depth: 0, marker: "1.", text: "First"),
            .paragraph(depth: 1, text: "goes on"),
            .ordered(depth: 0, marker: "2.", text: "Second"),
            .bullet(depth: 1, text: "inside"),
            .ordered(depth: 2, marker: "1.", text: "deeper"),
            .rule,
            .quote(depth: 1, text: "said\ntwice"),
            .quote(depth: 2, text: "and an answer to it"),
            .rule,
            .paragraph(depth: 0, text: "Plain - and not a list."),
        ])
    }

    /// The window on a code block must hold all of it, wrapped lines too, or
    /// be the full 420 points that scroll.
    @MainActor
    func testACodeBlockShowsItsLastLineWhenLongLinesWrap() throws {
        for (lines, letters) in [(1, 20), (3, 200), (10, 150), (20, 60), (24, 30), (200, 40)] {
            let code = (1...lines).map { "line_\($0) = " + String(repeating: "value ", count: letters / 6) }.joined(separator: "\n")
            let host = NSHostingView(rootView: AssistantMarkdownView("```python\n\(code)\n```").frame(width: 548))
            host.frame = NSRect(origin: .zero, size: host.fittingSize)
            host.layoutSubtreeIfNeeded()
            let text = try XCTUnwrap(Self.textView(in: host)), window = try XCTUnwrap(text.enclosingScrollView)
            XCTAssertEqual(text.string, code)
            let layout = try XCTUnwrap(text.layoutManager), container = try XCTUnwrap(text.textContainer)
            layout.ensureLayout(for: container)
            let needed = layout.usedRect(for: container).height + 2 * text.textContainerInset.height
            let shown = window.contentSize.height
            XCTAssertGreaterThanOrEqual(shown, min(420, needed) - 0.5, "\(lines) lines of \(letters) letters")
            XCTAssertLessThanOrEqual(shown, min(420, needed) + 8, "\(lines) lines of \(letters) letters")
        }
    }

    @MainActor
    private static func textView(in view: NSView) -> NSTextView? {
        (view as? NSTextView) ?? view.subviews.lazy.compactMap { textView(in: $0) }.first
    }
}
