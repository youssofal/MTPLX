import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// 2026-08-19 release blocker: Return in the composer silently did nothing.
///
/// macOS 14+ inline predictions arrive as marked text during plain typing;
/// the IME publish gate then never syncs the NSTextView string into the
/// SwiftUI binding, so the send guard reads an empty binding and swallows
/// the submit. These tests pin the two-part fix: predictions are disabled
/// on the composer, and Return syncs the authoritative view string into the
/// binding before invoking onSubmit - a stale binding can never eat a send.
final class ComposerReturnToSendTests: XCTestCase {
    @MainActor
    private final class Box {
        var text = ""
        var submitted = 0
        var textAtSubmit: [String] = []
    }

    @MainActor
    private func mountComposer(
        box: Box
    ) throws -> (host: NSHostingView<ComposerInputTextView>, textView: NSTextView) {
        let view = ComposerInputTextView(
            text: Binding(get: { box.text }, set: { box.text = $0 }),
            measuredHeight: .constant(44),
            minHeight: 44,
            maxHeight: 160,
            onSubmit: {
                box.submitted += 1
                box.textAtSubmit.append(box.text)
            },
            onFileDrop: { _ in },
            onImagePaste: { _ in }
        )
        let host = NSHostingView(rootView: view)
        host.frame = NSRect(x: 0, y: 0, width: 420, height: 64)
        host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
        guard let textView = Self.firstTextView(in: host) else {
            throw XCTSkip("composer NSTextView did not mount under NSHostingView")
        }
        return (host, textView)
    }

    @MainActor
    private static func firstTextView(in view: NSView) -> NSTextView? {
        if let textView = view as? NSTextView { return textView }
        for child in view.subviews {
            if let found = firstTextView(in: child) { return found }
        }
        return nil
    }

    @MainActor
    func testInlinePredictionsDisabledOnComposer() throws {
        let box = Box()
        let (host, textView) = try mountComposer(box: box)
        defer { _ = host }
        XCTAssertEqual(
            textView.inlinePredictionType,
            .no,
            "inline predictions deliver marked text during ASCII typing and starve the send guard"
        )
    }

    @MainActor
    func testReturnSubmitsWithAuthoritativeTextEvenWhenBindingIsStale() throws {
        let box = Box()
        let (host, textView) = try mountComposer(box: box)
        defer { _ = host }
        // Reproduce the field bug: the view holds text the binding never saw.
        textView.string = "ship it"
        XCTAssertEqual(box.text, "", "precondition: binding is stale")
        textView.doCommand(by: #selector(NSResponder.insertNewline(_:)))
        XCTAssertEqual(box.submitted, 1, "Return must submit")
        XCTAssertEqual(
            box.textAtSubmit.first,
            "ship it",
            "submit must read the committed view string, not the stale binding"
        )
    }
    @MainActor
    func testLongComposerKeepsFullDocumentHeight() throws {
        let box = Box()
        let (host, textView) = try mountComposer(box: box)
        defer { _ = host }
        textView.string = (1...20).map { "line \($0)" }.joined(separator: "\n")
        textView.setSelectedRange(NSRange(location: textView.string.utf16.count, length: 0))
        textView.delegate?.textDidChange?(Notification(name: NSText.didChangeNotification, object: textView))

        let layoutManager = try XCTUnwrap(textView.layoutManager)
        let container = try XCTUnwrap(textView.textContainer)
        layoutManager.ensureLayout(for: container)
        let contentHeight = layoutManager.usedRect(for: container).height
            + textView.textContainerInset.height * 2
        XCTAssertGreaterThan(contentHeight, 160)
        XCTAssertGreaterThanOrEqual(textView.frame.height, contentHeight)
        let scrollView = try XCTUnwrap(textView.enclosingScrollView)
        XCTAssertTrue(scrollView.hasVerticalScroller)
        textView.scrollRangeToVisible(textView.selectedRange())
        XCTAssertGreaterThan(scrollView.contentView.bounds.origin.y, 0)

        textView.string = "short draft"
        textView.delegate?.textDidChange?(Notification(name: NSText.didChangeNotification, object: textView))
        XCTAssertLessThanOrEqual(textView.frame.height, 160)
        XCTAssertFalse(scrollView.hasVerticalScroller)
    }

    /// Send turns into Stop at once: the second click of a double click
    /// landed on it and ended the answer. A key press has no click count.
    @MainActor
    func testTheSecondClickOfADoubleClickIsNoPressOfItsOwn() throws {
        func click(_ count: Int) throws -> NSEvent {
            try XCTUnwrap(NSEvent.mouseEvent(
                with: .leftMouseUp, location: .zero, modifierFlags: [], timestamp: 0, windowNumber: 0,
                context: nil, eventNumber: 0, clickCount: count, pressure: 0
            ))
        }
        let space = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0, windowNumber: 0,
            context: nil, characters: " ", charactersIgnoringModifiers: " ", isARepeat: false, keyCode: 49
        ))
        XCTAssertTrue(ChatComposerView.isSecondClick(try click(2)))
        XCTAssertTrue(ChatComposerView.isSecondClick(try click(3)))
        XCTAssertFalse(ChatComposerView.isSecondClick(try click(1)))
        XCTAssertFalse(ChatComposerView.isSecondClick(space))
        XCTAssertFalse(ChatComposerView.isSecondClick(nil))
    }
}
