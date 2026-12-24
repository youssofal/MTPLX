import Foundation
import SwiftData
import XCTest

@testable import MTPLXAppCore

/// Regression tests for Issue #621: optional system prompt for built-in macOS Chat.
final class ChatSystemPromptTests: XCTestCase {
    func testConfigurationDefaultIsEmptyAndMissingKeyDecodesCleanly() throws {
        let defaults = MTPLXAppConfiguration()
        XCTAssertEqual(defaults.chatSystemPrompt, "")
        XCTAssertNil(defaults.effectiveChatSystemPrompt)

        let issues = SettingsDecodeIssues()
        let decoder = JSONDecoder()
        decoder.userInfo[SettingsDecodeIssues.userInfoKey] = issues
        let legacyJSON = Data(#"{"host":"127.0.0.1","port":8000}"#.utf8)
        let decoded = try decoder.decode(MTPLXAppConfiguration.self, from: legacyJSON)

        XCTAssertEqual(decoded.chatSystemPrompt, "")
        XCTAssertNil(decoded.effectiveChatSystemPrompt)
        XCTAssertTrue(issues.all.isEmpty, "missing chat_system_prompt must be backward compatible")
    }

    func testConfigurationRoundTripsMultilineSystemPromptAndDegradesWrongTypeLeniently() throws {
        var config = MTPLXAppConfiguration()
        config.chatSystemPrompt = "Be concise.\n\nCite exact file paths."

        let data = try JSONEncoder().encode(config)
        let jsonObject = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(
            jsonObject["chat_system_prompt"] as? String,
            "Be concise.\n\nCite exact file paths."
        )

        let roundTripped = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)
        XCTAssertEqual(roundTripped.chatSystemPrompt, "Be concise.\n\nCite exact file paths.")
        XCTAssertEqual(roundTripped.effectiveChatSystemPrompt, "Be concise.\n\nCite exact file paths.")

        let issues = SettingsDecodeIssues()
        let decoder = JSONDecoder()
        decoder.userInfo[SettingsDecodeIssues.userInfoKey] = issues
        let badJSON = Data(#"{"chat_system_prompt": 42, "port": 8123}"#.utf8)
        let recovered = try decoder.decode(MTPLXAppConfiguration.self, from: badJSON)
        XCTAssertEqual(recovered.chatSystemPrompt, "")
        XCTAssertEqual(recovered.port, 8123)
        XCTAssertEqual(issues.all.map(\.path), ["chat_system_prompt"])
    }

    @MainActor
    func testBuildRequestMessagesOmitsSystemMessageWhenEmptyOrWhitespace() {
        let conversation = ChatConversation(title: "Empty prompt")
        let user = ChatMessage(
            role: .user,
            visibleContent: "Hello",
            createdAt: Date(timeIntervalSince1970: 100),
            conversation: conversation
        )

        for candidate in [nil, "", "   ", "\n\t  \n"] {
            let messages = ChatViewModel.buildRequestMessages(
                from: [user],
                systemPrompt: candidate
            )
            XCTAssertEqual(messages.map(\.role), ["user"])
            XCTAssertEqual(messages.first?.content, "Hello")
        }
    }

    @MainActor
    func testBuildRequestMessagesPrependsTrimmedSystemPromptWithoutBreakingAttachments() {
        let conversation = ChatConversation(title: "With image")
        let attachment = ChatAttachment(
            filename: "shot.png",
            mimeType: "image/png",
            sizeBytes: 3,
            extractedText: "",
            imageData: Data([0x89, 0x50, 0x4E])
        )
        let user = ChatMessage(
            role: .user,
            visibleContent: "What is in this screenshot?",
            createdAt: Date(timeIntervalSince1970: 200),
            conversation: conversation,
            attachments: [attachment]
        )

        let messages = ChatViewModel.buildRequestMessages(
            from: [user],
            systemPrompt: "  \nYou are a precise Mac assistant.\nKeep answers short.  \n"
        )

        XCTAssertEqual(messages.map(\.role), ["system", "user"])
        XCTAssertEqual(
            messages[0].content,
            "You are a precise Mac assistant.\nKeep answers short."
        )
        XCTAssertEqual(
            messages[1].content,
            "What is in this screenshot?\n\n[Attached file: shot.png]\n\n[End of attachment]"
        )
        XCTAssertEqual(messages[1].imageDataURLs?.count, 1)
        XCTAssertEqual(user.visibleContent, "What is in this screenshot?")
    }

    @MainActor
    func testARetriedAnswerIsSentWithoutTheFailedOneAndAfterTheSystemPrompt() {
        let conversation = ChatConversation(title: "Retry with system prompt")
        let user = ChatMessage(
            role: .user,
            visibleContent: "Try again",
            createdAt: Date(timeIntervalSince1970: 300),
            conversation: conversation
        )
        let failed = ChatMessage(
            role: .assistant,
            visibleContent: "partial error",
            finishReason: "error",
            turnGroupID: UUID(),
            createdAt: Date(timeIntervalSince1970: 301),
            conversation: conversation
        )
        let retried = ChatMessage(
            role: .assistant,
            visibleContent: "- whole answer",
            finishReason: "stop",
            turnGroupID: UUID(),
            createdAt: Date(timeIntervalSince1970: 302),
            conversation: conversation
        )

        let messages = ChatViewModel.buildRequestMessages(
            from: [user, failed, retried],
            systemPrompt: "  Answer in bullet points.  "
        )

        XCTAssertEqual(messages.map(\.role), ["system", "user", "assistant"])
        XCTAssertEqual(messages.map(\.content), ["Answer in bullet points.", "Try again", "- whole answer"])
    }

    @MainActor
    func testAShortenedChatKeepsTheWholeSystemPromptFirst() {
        let conversation = ChatConversation(title: "Long history")
        let longSystemPrompt = String(repeating: "SYSTEM_RULE ", count: 200)
        var persisted: [ChatMessage] = []
        for idx in 0..<24 {
            persisted.append(
                ChatMessage(
                    role: idx.isMultiple(of: 2) ? .user : .assistant,
                    visibleContent: String(repeating: "turn-\(idx)-payload ", count: 350),
                    createdAt: Date(timeIntervalSince1970: Double(1000 + idx)),
                    conversation: conversation
                )
            )
        }
        persisted.append(
            ChatMessage(
                role: .user,
                visibleContent: "Final question",
                createdAt: Date(timeIntervalSince1970: 2000),
                conversation: conversation
            )
        )

        XCTAssertTrue(ChatWindow.fit(persisted, into: 16_384))
        let messages = ChatViewModel.buildRequestMessages(
            from: persisted,
            systemPrompt: longSystemPrompt
        )
        XCTAssertLessThan(messages.count, persisted.count)

        XCTAssertEqual(messages.first?.role, "system")
        XCTAssertEqual(
            messages.first?.content,
            longSystemPrompt.trimmingCharacters(in: .whitespacesAndNewlines),
            "system prompt must stay at index 0, whole"
        )
        XCTAssertEqual(messages.last?.content, "Final question")
    }

    @MainActor
    func testChatViewModelStreamsWithAndWithoutSystemPromptWithoutMutatingSavedMessages() async throws {
        let captureURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-sysprompt-requests-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: captureURL) }

        let daemon = try await ChatFakeDaemon.start(
            chatHandler: """
            with open(r'''\(captureURL.path)''', 'ab') as f:
                f.write(body + b'\\n')
            self.wfile.write(sse({
                "id": f"chatcmpl-{count}",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": f"reply-{count}"}, "finish_reason": None}],
            }))
            self.wfile.write(sse({
                "id": f"chatcmpl-{count}",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }))
            self.wfile.write(b"data: [DONE]\\n\\n")
            """
        )
        defer { daemon.terminate() }

        @MainActor
        final class PromptBox {
            var value = ""
        }
        let promptBox = PromptBox()
        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: daemon.baseURL))
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" },
            systemPromptProvider: { promptBox.value }
        )

        // Turn 1: empty default sends no system message.
        viewModel.send("first question")
        try await pollUntil("first turn finished") { !viewModel.isStreaming && viewModel.visibleMessages.count == 2 }

        // Turn 2: non-empty prompt prepends trimmed system message without mutating persisted turns.
        promptBox.value = "  Always reply concisely.\n  "
        viewModel.send("second question")
        try await pollUntil("second turn finished") { !viewModel.isStreaming && viewModel.visibleMessages.count == 4 }

        XCTAssertEqual(viewModel.visibleMessages.map(\.role), [.user, .assistant, .user, .assistant])

        let lines = try String(contentsOf: captureURL, encoding: .utf8)
            .split(separator: "\n")
            .map(String.init)
        XCTAssertEqual(lines.count, 2)

        let firstBody = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(lines[0].utf8)) as? [String: Any]
        )
        let firstMessages = try XCTUnwrap(firstBody["messages"] as? [[String: Any]])
        XCTAssertEqual(firstMessages.compactMap { $0["role"] as? String }, ["user"])
        XCTAssertEqual(firstMessages[0]["content"] as? String, "first question")

        let secondBody = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(lines[1].utf8)) as? [String: Any]
        )
        let secondMessages = try XCTUnwrap(secondBody["messages"] as? [[String: Any]])
        XCTAssertEqual(
            secondMessages.compactMap { $0["role"] as? String },
            ["system", "user", "assistant", "user"]
        )
        XCTAssertEqual(secondMessages[0]["content"] as? String, "Always reply concisely.")
        XCTAssertEqual(secondMessages[1]["content"] as? String, "first question")
        XCTAssertEqual(secondMessages[2]["content"] as? String, "reply-1")
        XCTAssertEqual(secondMessages[3]["content"] as? String, "second question")
    }
}
