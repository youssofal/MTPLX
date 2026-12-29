import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The chat opens with the list of chats beside it. In the narrowest window,
/// 420 points, the two were 454 wide: the logo, the list and the stop button
/// were cut off at the sides.
@MainActor
final class ChatNarrowWindowTests: XCTestCase {
    func testTheChatAndItsListFitTheNarrowestWindow() throws {
        let suite = "chat-narrow-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let chat = ChatViewModel(
            container: try ChatStore.makeInMemoryContainer(),
            chatClientProvider: {
                MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:1")!))
            },
            defaults: defaults
        )
        let page = ChatView(
            daemonState: .running, startupPhase: .idle, selectedModel: "a model",
            visionEnabled: true, performanceLock: false
        )
        let host = NSHostingController(
            rootView: page
                .environmentObject(chat)
                .environmentObject(AppRouter())
                .environmentObject(ChatStoreRecoveryState())
                .environmentObject(ThemeStore())
        )
        for width: CGFloat in [420, 480, 731] {
            XCTAssertLessThanOrEqual(host.sizeThatFits(in: CGSize(width: width, height: 700)).width, width)
        }
    }

    /// A picture or files take no more room than their column. The card was 200
    /// wide in one of about 100: the chat lay over the list beside it and was
    /// cut off at the right.
    func testAMessageWithAPictureOrFilesFitsItsColumn() {
        for names in [["friend.png"], ["report.pdf", "a much longer name of a table.xlsx"]] {
            let bubble = UserBubbleView(message: ChatMessage(
                role: .user, visibleContent: "What is this?", attachments: names.map(file)
            ))
            // 162: the narrowest window without the list and the margins.
            for width: CGFloat in [162, 372, 731] {
                XCTAssertLessThanOrEqual(size(of: bubble, in: width).width, width, "\(names)")
            }
        }
    }

    /// Only a narrow column makes the card smaller.
    func testACardIsTwoHundredWideWhereThereIsRoom() {
        let strip = MessageAttachmentStrip(attachments: [file("friend.png")])
        XCTAssertEqual(size(of: strip, in: 240), CGSize(width: 200, height: 56))
        XCTAssertEqual(size(of: strip, in: 731), CGSize(width: 200, height: 56))
        XCTAssertEqual(size(of: strip.fixedSize(), in: 50), CGSize(width: 200, height: 56))
        XCTAssertEqual(size(of: strip, in: 102), CGSize(width: 102, height: 56))
    }

    private func file(_ name: String) -> ChatAttachment {
        ChatAttachment(filename: name, mimeType: "", sizeBytes: 12_000, extractedText: "words")
    }

    private func size(of view: some View, in width: CGFloat) -> CGSize {
        NSHostingController(rootView: view).sizeThatFits(in: CGSize(width: width, height: 700))
    }
}
