import XCTest
@testable import MTPLXAppCore

/// The words of a turn stay the same for the rest of the chat. The app used to send an attached
/// document only with the question it came with: the follow-up was answered without it. And the
/// server goes on from the chat it kept only while the words before are the same, so the follow-up
/// to a pasted picture was read again from the first word (0 of 725 reused, 23 December 2026).
final class FollowUpKeepsAttachmentTests: XCTestCase {

    @MainActor
    func testAFollowUpSendsTheEarlierTurnExactlyAsItFirstWentOut() async throws {
        let daemon = try await ChatFakeDaemon.start(chatHandler: """
        with open(os.path.join(os.path.dirname(CANCEL_MARKER), "request-%d" % count), "wb") as f:
            f.write(body)
        self.wfile.write(sse({"id": "chatcmpl-%d" % count,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Answer %d." % count}}]}))
        self.wfile.write(sse({"id": "chatcmpl-%d" % count,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
        self.wfile.write(b"data: [DONE]\\n\\n")
        """)
        defer { daemon.terminate() }
        let (viewModel, _) = try makeChatViewModel(daemon: daemon)
        func messages(ofRequest number: Int) throws -> [NSDictionary] {
            let file = daemon.cancelMarkerURL.deletingLastPathComponent().appendingPathComponent("request-\(number)")
            let body = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? NSDictionary
            return try XCTUnwrap(body?["messages"] as? [NSDictionary])
        }
        func ask(_ question: String, answer: String) async throws {
            viewModel.send(question)
            try await pollUntil("the turn settles") {
                !viewModel.isStreaming && viewModel.visibleMessages.last?.visibleContent == answer
            }
        }

        // Several files, so that the order the store gives them back in cannot hide.
        viewModel.pendingAttachments = (1...6).map { number in
            ChatAttachment(
                filename: "section-\(number).pdf", mimeType: "application/pdf", sizeBytes: 9,
                extractedText: "Section \(number): \(number * 1_204) units",
                createdAt: Date(timeIntervalSince1970: Double(number)))
        } + [
            ChatAttachment(
                filename: "shot.png", mimeType: "image/png", sizeBytes: 3, extractedText: "",
                imageData: Data([0x89, 0x50, 0x4E]), createdAt: Date(timeIntervalSince1970: 7))
        ]
        try await ask("What does section 3 say?", answer: "Answer 1.")
        try await ask("And section 4?", answer: "Answer 2.")
        try await ask("And section 5?", answer: "Answer 3.")
        viewModel.retryLastUserMessage()
        try await pollUntil("the retry settles") {
            !viewModel.isStreaming && viewModel.visibleMessages.last?.visibleContent == "Answer 4."
        }

        let first = try XCTUnwrap(messages(ofRequest: 1).first)
        XCTAssertTrue("\(first)".contains("Section 4: 4816 units"))
        XCTAssertEqual(try messages(ofRequest: 2).first, first, "the second turn sends the first one unchanged")
        XCTAssertEqual(try Array(messages(ofRequest: 3).prefix(3)), try messages(ofRequest: 2), "and the third turn both")
        XCTAssertEqual(try messages(ofRequest: 3).last?["content"] as? String, "And section 5?")
        XCTAssertEqual(try messages(ofRequest: 4), try messages(ofRequest: 3), "Retry asks the very same again")
        XCTAssertEqual(viewModel.visibleMessages.first?.visibleContent, "What does section 3 say?")
    }
}
