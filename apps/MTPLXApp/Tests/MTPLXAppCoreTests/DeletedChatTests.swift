import SwiftData
import XCTest
@testable import MTPLXAppCore

/// #802: a chat somebody deletes must not stay readable on the disk, neither in what the app
/// keeps nor in what the engine saved of it.
final class DeletedChatTests: XCTestCase {
    private var folder: URL!
    private var defaults: UserDefaults!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appendingPathComponent("deleted-chat-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defaults = UserDefaults(suiteName: folder.lastPathComponent)
        FakeEngine.start()
    }

    override func tearDownWithError() throws {
        defaults.removePersistentDomain(forName: folder.lastPathComponent)
        try FileManager.default.removeItem(at: folder)
    }

    @MainActor
    private func makeViewModel(_ container: ModelContainer) -> ChatViewModel {
        let client = FakeEngine.client()
        return ChatViewModel(
            container: container,
            chatClientProvider: { MTPLXChatClient(apiClient: client, session: client.session) },
            defaults: defaults
        )
    }

    private func filesThatHold(_ word: String) throws -> [String] {
        try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
            .filter { try Data(contentsOf: $0).range(of: Data(word.utf8)) != nil }
            .map(\.lastPathComponent)
    }

    @MainActor
    func testItsTextLeavesTheChatStore() async throws {
        let store = folder.appendingPathComponent("chats.store")
        let container = try ChatStore.makeContainer(at: store)
        let context = container.mainContext
        for number in 0..<20 {
            let chat = ChatConversation(title: "Kept \(number)")
            context.insert(chat)
            for _ in 0..<10 { context.insert(ChatMessage(role: .user, visibleContent: "KEPTWORD", conversation: chat)) }
        }
        let secret = ChatConversation(title: "SHORTSECRET title")
        context.insert(secret)
        for number in 0..<30 {
            let long = "LONGSECRET " + String(repeating: "and more ", count: 4_000)
            let text = number.isMultiple(of: 2) ? "SHORTSECRET" : long
            context.insert(ChatMessage(role: .assistant, visibleContent: text, conversation: secret))
        }
        try context.save()
        ChatStore.eraseDeletedText(at: store)  // folds the log in, as closing the app does
        XCTAssertEqual(try filesThatHold("SHORTSECRET"), ["chats.store"], "the test must look where the text is")
        XCTAssertEqual(try filesThatHold("LONGSECRET"), ["chats.store"])

        let viewModel = makeViewModel(container)
        await viewModel.delete(secret)

        XCTAssertEqual(try filesThatHold("SHORTSECRET"), [])
        XCTAssertEqual(try filesThatHold("LONGSECRET"), [])
        XCTAssertEqual(try filesThatHold("KEPTWORD"), ["chats.store"])
        context.insert(ChatConversation(title: "After"))
        try context.save()
        XCTAssertEqual(try ModelContext(container).fetchCount(FetchDescriptor<ChatConversation>()), 21)
    }

    @MainActor
    func testTheEngineForgetsItAtOnceWhenItRuns() async throws {
        let viewModel = makeViewModel(try ChatStore.makeInMemoryContainer())
        let chat = viewModel.createNewConversation()
        let id = chat.id.uuidString
        await viewModel.delete(chat)
        XCTAssertEqual(FakeEngine.paths, ["/admin/sessions/\(id)/clear"])
        XCTAssertEqual(defaults.stringArray(forKey: ChatViewModel.deletedChatsKey), [])
    }

    @MainActor
    func testAnEngineThatWasNotRunningHearsOfItWithTheNextMessage() async throws {
        FakeEngine.isRunning = false
        let first = makeViewModel(try ChatStore.makeInMemoryContainer())
        let chat = first.createNewConversation()
        let id = chat.id.uuidString
        await first.delete(chat)
        XCTAssertEqual(FakeEngine.paths, [])

        FakeEngine.isRunning = true
        let afterRestart = makeViewModel(try ChatStore.makeInMemoryContainer())
        afterRestart.send("Hi")
        try await pollUntil("the engine is told") { FakeEngine.paths.contains("/admin/sessions/\(id)/clear") }
        try await pollUntil("the note is gone") { self.defaults.stringArray(forKey: ChatViewModel.deletedChatsKey) == [] }
    }

    func testClearingThePromptCacheClearsTheDiskToo() async throws {
        try await FakeEngine.client().clearCache()
        XCTAssertEqual(FakeEngine.paths, ["/admin/cache/clear", "/admin/cache/ssd/clear"])
    }

    func testTheAppKeepsNoWebCache() throws {
        let macOSDefault = URLCache.shared
        defer { URLCache.shared = macOSDefault }
        AppWebCache.keepNothing()
        let cache = try XCTUnwrap(URLSession(configuration: .default).configuration.urlCache)
        XCTAssertEqual(cache.diskCapacity, 0)
        XCTAssertEqual(cache.memoryCapacity, 0)
    }

    func testWhatEarlierVersionsStoredIsDeleted() throws {
        for name in ["Cache.db", "Cache.db-wal", "Cache.db-shm", "keep.txt"] {
            try Data("SECRET".utf8).write(to: folder.appendingPathComponent(name))
        }
        let replies = folder.appendingPathComponent("fsCachedData")
        try FileManager.default.createDirectory(at: replies, withIntermediateDirectories: true)
        try Data("SECRET".utf8).write(to: replies.appendingPathComponent(UUID().uuidString))
        AppWebCache.deleteLeftovers(in: folder)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path), ["keep.txt"])
    }
}

/// An engine that notes what it is asked, or is not there.
private final class FakeEngine: URLProtocol {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var asked: [String] = []
    nonisolated(unsafe) private static var running = true

    static var paths: [String] { lock.withLock { asked } }
    static var isRunning: Bool {
        get { lock.withLock { running } }
        set { lock.withLock { running = newValue } }
    }
    static func start() { lock.withLock { asked = []; running = true } }

    static func client() -> MTPLXAPIClient {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [FakeEngine.self]
        return MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:1")!, session: URLSession(configuration: configuration))
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}
    override func startLoading() {
        guard Self.isRunning, let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.cannotConnectToHost))
            return
        }
        Self.lock.withLock { Self.asked.append(url.path) }
        let reply = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
        client?.urlProtocol(self, didReceive: reply, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data("{}".utf8))
        client?.urlProtocolDidFinishLoading(self)
    }
}
