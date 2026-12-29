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
}
