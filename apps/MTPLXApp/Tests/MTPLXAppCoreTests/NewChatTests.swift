import XCTest
@testable import MTPLXAppCore

/// Every press of New Chat used to add an empty "New Chat" row, and so did every start of the app
/// followed by one.
final class NewChatTests: XCTestCase {

    @MainActor
    func testNewChatGoesToTheEmptyChatThatIsAlreadyThere() async throws {
        let daemon = try await ChatFakeDaemon.start(chatHandler: """
        self.wfile.write(sse({"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"content": "Hello."}}]}))
        self.wfile.write(sse({"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
        self.wfile.write(b"data: [DONE]\\n\\n")
        """)
        defer { daemon.terminate() }
        let (viewModel, _) = try makeChatViewModel(daemon: daemon)

        let first = viewModel.createNewConversation()
        XCTAssertEqual(viewModel.createNewConversation().id, first.id)
        XCTAssertEqual(viewModel.conversations.count, 1)

        viewModel.send("Hi")
        try await pollUntil("the turn settles") { !viewModel.isStreaming && viewModel.visibleMessages.count == 2 }
        let second = viewModel.createNewConversation()
        XCTAssertNotEqual(second.id, first.id, "a chat somebody wrote in is not new")
        XCTAssertTrue(viewModel.visibleMessages.isEmpty)

        viewModel.select(first)
        XCTAssertEqual(viewModel.createNewConversation().id, second.id)
        XCTAssertEqual(viewModel.current?.id, second.id)
        XCTAssertEqual(viewModel.conversations.map(\.id), [second.id, first.id], "the new chat stands on top")

        viewModel.webSearchEnabled = true
        XCTAssertNotEqual(viewModel.createNewConversation().id, second.id, "a chat already set up is kept as it is")
    }
}
