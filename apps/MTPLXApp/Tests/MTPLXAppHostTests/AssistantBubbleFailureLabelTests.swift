import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The settled bubble's label for a turn the daemon failed: the server's
/// own message, verbatim, behind a localised "Failed:" prefix. A user
/// stop or a failure recorded before the message was persisted keeps
/// the plain "Interrupted reply" caption.
final class AssistantBubbleFailureLabelTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    func testErrorFinishWithPersistedMessageReadsAsFailedWithTheServerMessage() {
        let statsJSON = ChatTurnFailure.statsJSON(
            stats: nil,
            failure: ChatTurnFailure(errorMessage: "MTPLX ran out of memory while generating.")
        )
        let failure = AssistantBubbleView.failure(finishReason: "error", statsJSON: statsJSON)
        XCTAssertEqual(failure?.errorMessage, "MTPLX ran out of memory while generating.")
        XCTAssertEqual(
            AssistantBubbleView.interruptedReplyTitle(failure: failure),
            "Failed: MTPLX ran out of memory while generating."
        )
    }

    /// The notice under the chat stopped after four lines: in a narrow window
    /// a refusal lost its end, where it says what to do.
    @MainActor
    func testTheNoticeDrawsARefusalToItsLastWord() {
        let sentence = String(repeating: "close some apps and try again, or shorten the prompt. ", count: 16)
        func height(_ words: String) -> CGFloat {
            NSHostingView(rootView: ChatErrorNotice(error: .server(words), canRetry: true, onRetry: {}).frame(width: 420)).fittingSize.height
        }
        XCTAssertGreaterThan(height(sentence), 1.7 * height(String(sentence.prefix(sentence.count / 2))))
    }

    /// Beside the open list of chats the narrowest window has 162 points for
    /// the notice. The button stood next to the words there and left them a
    /// strip of 36, about five letters a line.
    @MainActor
    func testTheNoticeKeepsRoomForItsWordsInANarrowChat() {
        let sentence = String(repeating: "close some apps and try again, or shorten the prompt. ", count: 16)
        func height(_ width: CGFloat) -> CGFloat {
            NSHostingView(rootView: ChatErrorNotice(error: .server(sentence), canRetry: true, onRetry: {}).frame(width: width)).fittingSize.height
        }
        XCTAssertLessThan(height(162), 3.5 * height(420))
    }

    func testFailedLabelIsLocalisedAroundTheVerbatimServerMessage() {
        L10n.activate(.german)
        let title = AssistantBubbleView.interruptedReplyTitle(
            failure: ChatTurnFailure(errorMessage: "context window exceeded")
        )
        XCTAssertEqual(title, "Fehlgeschlagen: context window exceeded")
    }

    func testCancelledAndLegacyErrorTurnsKeepInterruptedReply() {
        // A user stop never carries a failure, whatever the blob holds.
        let blob = ChatTurnFailure.statsJSON(stats: nil, failure: ChatTurnFailure(errorMessage: "x"))
        XCTAssertNil(AssistantBubbleView.failure(finishReason: "cancelled", statsJSON: blob))
        // An error persisted before the message existed has stats only.
        let statsOnly = ChatTurnFailure.statsJSON(stats: ChatTurnStats(rawDecodeTokS: 30), failure: nil)
        XCTAssertNil(AssistantBubbleView.failure(finishReason: "error", statsJSON: statsOnly))
        XCTAssertNil(AssistantBubbleView.failure(finishReason: "error", statsJSON: nil))
        XCTAssertEqual(AssistantBubbleView.interruptedReplyTitle(failure: nil), "Interrupted reply")
    }

    /// After Stop the words a person was reading were gone: a box named
    /// "Interrupted reply" took their place, and its preview drew nothing.
    /// The reply now takes the room it takes when it is finished, and one
    /// line more that says it was stopped.
    @MainActor
    func testAStoppedReplyStaysOnScreenAsItWas() {
        func height(_ finishReason: String) -> CGFloat {
            let text = (1...60).map { "Paragraph \($0) of what the model had written." }.joined(separator: "\n\n")
            let bubble = AssistantBubbleView(message: ChatMessage(role: .assistant, visibleContent: text, finishReason: finishReason))
            return NSHostingView(rootView: bubble.frame(width: 800)).fittingSize.height
        }
        let finished = height("stop"), stopped = height("cancelled")
        XCTAssertGreaterThan(finished, 1_000)
        XCTAssertGreaterThan(stopped, finished)
        XCTAssertLessThan(stopped, finished + 40)
    }

    /// Stopped, or cut by a quit or a lost server, while the model was still
    /// thinking: the chat showed "Thought" and not a word about the end.
    @MainActor
    func testAnAnswerStoppedWhileItThinksSaysSoToo() {
        func height(_ finishReason: String, thought: String?) -> CGFloat {
            let message = ChatMessage(
                role: .assistant, visibleContent: "", reasoningContent: thought, finishReason: finishReason
            )
            return NSHostingView(rootView: AssistantBubbleView(message: message).frame(width: 800)).fittingSize.height
        }
        let finished = height("stop", thought: "The Moon pulls")
        for reason in ["cancelled", ChatViewModel.streamLostFinishReason] {
            XCTAssertGreaterThan(height(reason, thought: "The Moon pulls"), finished + 10, reason)
        }
        // Before the first word there was a box: "No visible answer generated."
        XCTAssertLessThan(height("cancelled", thought: nil), height("stop", thought: nil))
    }

    func testStreamLostTurnsReadAsInterruptedAndCompletionsDoNot() {
        // A reply the daemon never finished (bytes stopped without a
        // terminal chunk) is an interrupted reply, without a server message.
        XCTAssertTrue(AssistantBubbleView.isInterruptedFinishReason(ChatViewModel.streamLostFinishReason))
        XCTAssertNil(
            AssistantBubbleView.failure(finishReason: ChatViewModel.streamLostFinishReason, statsJSON: nil)
        )
        XCTAssertTrue(AssistantBubbleView.isInterruptedFinishReason("cancelled"))
        XCTAssertTrue(AssistantBubbleView.isInterruptedFinishReason("error"))
        XCTAssertFalse(AssistantBubbleView.isInterruptedFinishReason("stop"))
        XCTAssertFalse(AssistantBubbleView.isInterruptedFinishReason("length"))
        XCTAssertFalse(AssistantBubbleView.isInterruptedFinishReason(nil))
    }
}
