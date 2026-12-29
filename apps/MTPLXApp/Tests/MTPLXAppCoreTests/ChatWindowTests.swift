import XCTest
@testable import MTPLXAppCore

/// The chat sends every turn exactly as it first went out for as long as the
/// chat fits the engine's window. Until 3.2 it cut every message older than
/// the last eight as soon as a request passed 64,000 characters: the model
/// forgot what was said, and because the eight moved with every turn, the
/// chat the server had kept never fitted again.
@MainActor
final class ChatWindowTests: XCTestCase {

    // MARK: A chat and an engine to send it to

    /// Counts a request like the engine does and remembers the last one, to
    /// say how much of the next it has already.
    private struct Engine {
        var window = 131_072
        var bytesPerToken = 4
        /// Whether earlier thinking is part of the next prompt.
        var keepsThinking = true
        var kept: [String] = []
        var read: [Int] = []
        var requests: [[String]] = []
        var refusals = 0

        func tokens(_ parts: ArraySlice<String>) -> Int { parts.reduce(0) { $0 + $1.utf8.count } / bytesPerToken }
    }

    private var chat: [ChatMessage] = []
    private var engine = Engine()
    private var clock = Date(timeIntervalSinceNow: -100_000)

    override func setUp() async throws {
        chat = []
        engine = Engine()
        clock = Date(timeIntervalSinceNow: -100_000)
    }

    /// Later than everything before it, and in real time, because a cut is
    /// dated with the clock.
    private func now() -> Date {
        clock = max(clock.addingTimeInterval(0.000_1), Date())
        return clock
    }

    private func wire(_ messages: [ChatRequestMessage]) throws -> [String] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try messages.map { String(decoding: try encoder.encode($0), as: UTF8.self) }
    }

    /// Sends the last question the way the view model does and saves the
    /// answer with what the engine counted.
    private func answer(_ text: String, thinking: Int = 0, system: String? = nil) throws {
        let asked = Array(chat[...chat.lastIndex { $0.role == .user }!])
        ChatWindow.fit(asked, into: engine.window)
        while true {
            let request = try wire(ChatViewModel.buildRequestMessages(from: asked, systemPrompt: system))
            // Thinking the engine puts back into the answers it wrote.
            let thought = engine.keepsThinking
                ? ChatWindow.sent(asked).reduce(0) { $0 + ($1.reasoningContent?.utf8.count ?? 0) } / 4 : 0
            let prompt = engine.tokens(request[...]) + thought
            guard prompt < engine.window else {
                engine.refusals += 1
                XCTAssertTrue(ChatWindow.fit(asked, into: engine.window, refused: true), "a refused chat gets shorter")
                continue
            }
            let same = zip(request, engine.kept).prefix { $0 == $1 }.count
            engine.read.append(engine.tokens(request[same...]))
            engine.requests.append(request)
            let stats = ChatTurnStats(promptTokens: prompt, completionTokens: thinking + engine.tokens([text]))
            let message = ChatMessage(
                role: .assistant, visibleContent: text,
                reasoningContent: thinking > 0 ? String(repeating: "hmm ", count: thinking) : nil,
                statsJSON: String(decoding: try JSONEncoder().encode(stats), as: UTF8.self),
                finishReason: "stop", turnGroupID: UUID(), createdAt: now())
            chat.append(message)
            engine.kept = request + (try wire(ChatViewModel.buildRequestMessages(from: [message])))
            return
        }
    }

    private func ask(_ text: String, files: [ChatAttachment] = []) {
        chat.append(ChatMessage(role: .user, visibleContent: text, createdAt: now(), attachments: files))
    }

    private func text(_ tokens: Int, _ name: String) -> String {
        String((0..<tokens).map { "\(name)\($0) " }.joined().prefix(tokens * 4))
    }

    private func pdf(_ tokens: Int, _ name: String) -> ChatAttachment {
        ChatAttachment(filename: "\(name).pdf", mimeType: "application/pdf", sizeBytes: 1, extractedText: text(tokens, name))
    }

    private var leftOut: Int { chat.filter { $0.leftOut != nil }.count }

    // MARK: Whole and unchanged

    func testFortyTurnsGoOutWholeAndUnchangedAndOnlyTheNewWordsAreRead() throws {
        let code = "```swift\n\(text(900, "let"))\n```"
        for turn in 0..<40 {
            ask("Question \(turn)? \(text(40, "q"))", files: turn == 3 ? [pdf(2_000, "report")] : [])
            try answer("Answer \(turn).\n\(turn.isMultiple(of: 5) ? code : text(500, "a"))", system: "Be brief.")
        }
        let last = try XCTUnwrap(engine.requests.last)
        XCTAssertGreaterThan(engine.tokens(last[...]), 25_000, "far past the 64,000 characters of before")
        for (earlier, later) in zip(engine.requests, engine.requests.dropFirst()) {
            XCTAssertEqual(Array(later.prefix(earlier.count)), earlier, "a turn has the same bytes in every later request")
        }
        XCTAssertLessThan(try XCTUnwrap(engine.read.dropFirst(4).max()), 100, "nothing is read twice")
        XCTAssertEqual(leftOut, 0)
        XCTAssertEqual(last.count, 1 + 40 + 39)
        XCTAssertEqual(
            ChatViewModel.buildRequestMessages(from: chat).filter { $0.role == "assistant" }.map(\.content),
            chat.filter { $0.role == .assistant }.map(\.visibleContent), "code it wrote itself is there to the last line")
    }

    // MARK: The one cut

    func testAChatThatOutgrowsTheWindowIsShortenedOnceInABigStep() throws {
        engine.window = 32_768
        var cuts: [Int] = []
        for turn in 0..<100 {
            let before = leftOut
            ask("Question \(turn)?")
            try answer(text(600, "a"), system: "Be brief.")
            if leftOut != before { cuts.append(turn) }
        }
        XCTAssertEqual(engine.refusals, 0, "the count of the last answer is enough")
        XCTAssertEqual(cuts.count, 3, "100 turns of 600 tokens in a window of 32,768: \(cuts)")
        XCTAssertTrue(zip(cuts, cuts.dropFirst()).allSatisfy { $1 - $0 >= 20 }, "\(cuts)")
        for (index, request) in engine.requests.enumerated() {
            let size = engine.tokens(request[...])
            XCTAssertLessThan(size, 32_768 - 32_768 / 4 + 100, "a quarter stays free for the answer")
            XCTAssertTrue(request[0].contains("Be brief."), "the system prompt stays first")
            XCTAssertTrue(request[1].contains(#""role":"user""#), "and a question follows it")
            XCTAssertTrue(request.last?.contains("Question \(index)?") == true)
            if index > 0, !cuts.contains(index) {
                XCTAssertEqual(Array(request.prefix(engine.requests[index - 1].count)), engine.requests[index - 1])
                XCTAssertLessThan(engine.read[index], 100)
            }
            if index == cuts[0] { XCTAssertGreaterThan(size, 10_000, "half of the chat is still there") }
        }
    }

    func testRetryBeforeAndAfterTheCutSendsTheSameRequest() throws {
        engine.window = 16_384
        func failThenRetry() throws {
            ChatWindow.fit(chat, into: engine.window)
            let first = try wire(ChatViewModel.buildRequestMessages(from: chat))
            let cut = leftOut
            // The daemon went away: half an answer, no count. Then Retry.
            let half = ChatMessage(role: .assistant, visibleContent: "Half an ans", finishReason: "incomplete", turnGroupID: UUID(), createdAt: now())
            ChatWindow.fit(chat, into: engine.window)
            XCTAssertEqual(try wire(ChatViewModel.buildRequestMessages(from: chat)), first)
            XCTAssertEqual(leftOut, cut, "a chat that was just shortened is not shortened again")
            chat.append(half)
        }
        ask("Question")
        try failThenRetry()
        try answer("Whole answer 0")
        for turn in 1..<30 {
            let before = leftOut
            ask("Question \(turn)")
            ChatWindow.fit(chat, into: engine.window)
            if leftOut != before { try failThenRetry() }
            try answer(text(500, "a"))
        }
        XCTAssertGreaterThan(leftOut, 0)
        XCTAssertFalse(engine.requests.joined().contains { $0.contains("Half an ans") }, "the retried answer never saw it")
    }

    func testADocumentStaysThroughTheCutAndAnOlderOneGoesFirst() throws {
        engine.window = 32_768
        ask("First", files: [pdf(7_000, "old")])
        try answer("Old one read.")
        ask("Second", files: [pdf(9_000, "new")])
        try answer("New one read.")
        for turn in 0..<60 {
            ask("Question \(turn) about it")
            try answer(text(400, "a"))
        }
        let last = try XCTUnwrap(engine.requests.last).joined()
        XCTAssertTrue(last.contains("new8999") || last.contains("[Attached file: new.pdf]"), "the document asked about is still there")
        XCTAssertFalse(last.contains("[Attached file: old.pdf]"), "both do not leave room for the talk")
        XCTAssertTrue(last.contains("Question 58 about it"))
        XCTAssertEqual(engine.refusals, 0)
    }

    func testADocumentThatFillsMostOfTheWindowStaysAndSoDoesTheTalkAboutIt() throws {
        engine.window = 32_768
        ask("Read this", files: [pdf(27_000, "long")])
        try answer("Read.")
        var cuts = 0
        for turn in 0..<30 {
            let before = leftOut
            ask("Question \(turn)?")
            try answer(text(300, "a"))
            cuts += leftOut == before ? 0 : 1
            let request = try XCTUnwrap(engine.requests.last).joined()
            XCTAssertTrue(request.contains("[Attached file: long.pdf]"))
            XCTAssertTrue(turn == 0 || request.contains("Question \(turn - 1)?"), "the question before is still there")
            XCTAssertLessThan(try XCTUnwrap(engine.read.last), 2_000, "the document is not read again")
        }
        XCTAssertLessThanOrEqual(cuts, 6)
        XCTAssertEqual(engine.refusals, 0)
        // Two of them do not fit: the engine refuses, and the older one goes.
        ask("Another one", files: [pdf(27_000, "next")])
        try answer("Read too.")
        XCTAssertFalse(try XCTUnwrap(engine.requests.last).joined().contains("[Attached file: long.pdf]"))
        ask("And now?")
        try answer("Still know it.")
        XCTAssertTrue(try XCTUnwrap(engine.requests.last).joined().contains("[Attached file: next.pdf]"))
    }

    /// 56,724 tokens pasted into the message on a Mac with 36 GB: the second
    /// question went out without them, and the chat said that it was longer
    /// than the window.
    func testALongTextPastedIntoTheQuestionStaysLikeAFile() throws {
        engine.window = 65_536
        ask("Read this.\n\(text(56_724, "paste"))")
        try answer("Read.")
        ask("And who wrote it?")
        try answer("Nobody says.")
        XCTAssertEqual(leftOut, 0, "all of it fits, so nothing is left out and the chat says nothing")
        XCTAssertEqual(engine.requests[1].count, 3)
        XCTAssertLessThan(try XCTUnwrap(engine.read.last), 100, "the text is not read again")
        var cuts = 0
        for turn in 0..<30 {
            let before = leftOut
            ask("Question \(turn)?")
            try answer(text(300, "a"))
            cuts += leftOut == before ? 0 : 1
            let request = try XCTUnwrap(engine.requests.last)
            XCTAssertTrue(request[0].contains("Read this."), "the talk about the text goes, the text stays")
            XCTAssertTrue(turn == 0 || request.joined().contains("Question \(turn - 1)?"), "the question before is still there")
        }
        XCTAssertTrue((1...6).contains(cuts), "\(cuts)")
        XCTAssertNil(chat[0].leftOut)
        XCTAssertEqual(engine.refusals, 0)
    }

    func testAPastedTextUnderAQuarterOfTheWindowIsTalkLikeAnyOther() throws {
        for (tokens, stays) in [(15_000, false), (17_000, true)] {
            chat = []
            engine = Engine(window: 65_536)
            ask("Read this.\n\(text(tokens, "paste"))")
            try answer("Read.")
            for turn in 0..<120 {
                ask("Question \(turn)?")
                try answer(text(400, "a"))
            }
            XCTAssertGreaterThan(leftOut, 0)
            XCTAssertEqual(chat[0].leftOut == nil, stays, "\(tokens) of 65,536")
            XCTAssertEqual(engine.refusals, 0)
        }
    }

    func testAFileAndAPastedTextAreTwoDocumentsAndEachCountsOnce() throws {
        // Both together take less than half of the room: they stay, and so does the newest talk.
        engine.window = 32_768
        ask("First", files: [pdf(3_000, "file")])
        try answer("File read.")
        ask("Second.\n\(text(8_600, "paste"))")
        try answer("Text read.")
        for turn in 0..<60 {
            ask("Question \(turn)?")
            try answer(text(400, "a"))
            let request = try XCTUnwrap(engine.requests.last)
            XCTAssertTrue(request[0].contains("[Attached file: file.pdf]") && request[2].contains("Second."))
            XCTAssertTrue(turn < 5 || request.count > 2 * 7, "the text is not taken off the room for the talk as well: \(request.count)")
        }
        XCTAssertGreaterThan(leftOut, 0)
        // Too much for that: the newest one stays, the other goes, whichever it is.
        for pasteIsNewer in [true, false] {
            chat = []
            engine = Engine(window: 32_768)
            for paste in [!pasteIsNewer, pasteIsNewer] {
                ask(paste ? "Paste.\n\(text(9_000, "paste"))" : "File.", files: paste ? [] : [pdf(7_000, "file")])
                try answer("Read.")
            }
            for turn in 0..<60 {
                ask("Question \(turn)?")
                try answer(text(400, "a"))
            }
            let last = try XCTUnwrap(engine.requests.last).joined()
            XCTAssertEqual(last.contains("Paste."), pasteIsNewer)
            XCTAssertEqual(last.contains("[Attached file: file.pdf]"), !pasteIsNewer)
            XCTAssertEqual(engine.refusals, 0)
        }
    }

    func testAPastedTextGoesWhenTheNextOneNeedsItsRoom() throws {
        for (next, both) in [(24_000, true), (30_000, false), (50_000, false)] {
            chat = []
            engine = Engine(window: 65_536)
            for (name, tokens) in [("First", 35_000), ("Second", next)] {
                ask("\(name).\n\(text(tokens, "paste"))")
                try answer("Read.")
            }
            let last = try XCTUnwrap(engine.requests.last).joined()
            XCTAssertEqual(last.contains("First."), both, "35,000 and \(next) of 65,536")
            XCTAssertTrue(last.contains("Second."))
            XCTAssertEqual(engine.refusals, 0)
        }
    }

    /// Guessed to fit, counted to be too long: the talk before it is not what
    /// goes for its sake.
    func testAPastedTextTheEngineRefusedIsNoDocument() throws {
        engine.window = 32_768
        engine.bytesPerToken = 3
        for turn in 0..<10 {
            ask("Question \(turn)?")
            try answer(text(600, "a"))
        }
        ask(text(25_000, "log"))
        ask("Without the log: what was the first thing I asked?")
        try answer("Question 0.")
        XCTAssertEqual(engine.refusals, 0)
        XCTAssertEqual(leftOut, 1)
        XCTAssertEqual(engine.requests.last?.count, 21)
    }

    func testPicturesStayTheSameAndCountAsMuchAsTheEngineSays() throws {
        engine.window = 32_768
        let shot = ChatAttachment(
            filename: "shot.png", mimeType: "image/png", sizeBytes: 3, extractedText: "", imageData: Data([0x89, 0x50, 0x4E]))
        ask("What is this?", files: [shot])
        try answer("A cat.")
        for turn in 0..<40 {
            ask("Question \(turn)?")
            try answer(text(400, "a"))
            XCTAssertEqual(engine.requests.last?.first, engine.requests.first?.first, "the picture's turn never changes")
        }
    }

    // MARK: What the engine counts

    func testThinkingThatIsSentAgainCountsAndThinkingThatIsNotDoesNot() throws {
        for keepsThinking in [true, false] {
            chat = []
            engine = Engine(window: 32_768, keepsThinking: keepsThinking)
            var turns = 0
            while leftOut == 0, turns < 200 {
                ask("Question \(turns)?")
                try answer(text(100, "a"), thinking: 2_000)
                turns += 1
            }
            XCTAssertEqual(engine.refusals, 0)
            // 24,576 tokens of room, 2,100 a turn with the thinking and about 120 without it.
            XCTAssertTrue(keepsThinking ? (11...14).contains(turns) : turns >= 180, "\(keepsThinking): \(turns)")
        }
    }

    func testAnEngineThatCountsMoreThanWasGuessedIsBelievedAndTheChatGoesOn() throws {
        engine.window = 16_384
        engine.bytesPerToken = 2
        ask(text(2_000, "q"))
        try answer("Yes.")
        ask("And this?", files: [pdf(7_000, "big")])
        try answer("Read.")
        XCTAssertEqual(engine.refusals, 1, "counted 4,000 and guessed 7,000: it was 18,000")
        XCTAssertEqual(leftOut, 1)
        ask("And?")
        try answer("Yes.")
        XCTAssertTrue(try XCTUnwrap(engine.requests.last).joined().contains("[Attached file: big.pdf]"))
    }

    func testAQuestionThatIsTooLongByItselfLeavesNothingToShorten() {
        ask(text(9_000, "q"))
        XCTAssertFalse(ChatWindow.fit(chat, into: 8_192, refused: true))
        XCTAssertFalse(ChatWindow.fit(chat, into: nil, refused: true))
        XCTAssertEqual(leftOut, 0)
    }

    func testAQuestionTheEngineRefusedIsPassedOverLaterAndTheTalkBeforeItStays() throws {
        engine.window = 32_768
        for turn in 0..<10 {
            ask("Question \(turn)?")
            try answer(text(600, "a"))
        }
        ask(text(60_000, "log"))
        ask("Without the log: what was the first thing I asked?")
        try answer("Question 0.")
        XCTAssertEqual(engine.refusals, 0)
        XCTAssertEqual(leftOut, 1)
        XCTAssertEqual(engine.requests.last?.count, 21)
    }

    // MARK: Chats and engines that change

    func testASavedChatFromBeforeIsSentWholeAgain() throws {
        for turn in 0..<30 {
            ask("Question \(turn)?")
            // What older versions saved: the count of the shortened request, or none.
            chat.append(ChatMessage(
                role: .assistant, visibleContent: text(1_500, "code"),
                statsJSON: turn > 10 ? #"{"promptTokens":16100,"completionTokens":1500}"# : nil,
                finishReason: "stop", createdAt: now()))
        }
        ask("What was the first code?")
        XCTAssertFalse(ChatWindow.fit(chat, into: 131_072))
        XCTAssertEqual(ChatViewModel.buildRequestMessages(from: chat).count, 61)
        // On a small Mac its count is of the shortened request: the engine refuses once, and then it fits.
        engine.window = 32_768
        try answer("This one.")
        XCTAssertLessThanOrEqual(engine.refusals, 1)
        XCTAssertGreaterThan(leftOut, 10)
        ask("And the last?")
        try answer("That one.")
        XCTAssertLessThan(try XCTUnwrap(engine.read.last), 100)
    }

    /// Versions 2.0 to 2.9 lost the group when another chat was opened during
    /// a search: the call has one, its result and the answer do not.
    func testASearchSavedByAnOlderVersionKeepsItsCallAndItsResult() {
        let call = #"[{"id":"call_1","name":"web_search","arguments":"{}"}]"#
        ask("What is new?")
        chat.append(ChatMessage(role: .assistant, visibleContent: "", toolCallsJSON: call, finishReason: "tool_calls", turnGroupID: UUID(), createdAt: now()))
        chat.append(ChatMessage(role: .tool, visibleContent: "Results", toolCallId: "call_1", createdAt: now()))
        chat.append(ChatMessage(role: .assistant, visibleContent: "This is new.", finishReason: "stop", createdAt: now()))
        ask("And else?")
        XCTAssertEqual(ChatViewModel.buildRequestMessages(from: chat).map(\.role), ["user", "assistant", "tool", "assistant", "user"])
    }

    func testABiggerWindowStartsOverWithTheWholeChatAndTheSameOneNever() throws {
        engine.window = 16_384
        for turn in 0..<60 {
            ask("Question \(turn)?")
            try answer(text(600, "a"), thinking: 200)
        }
        ask("Now on a bigger model")
        let cut = leftOut
        XCTAssertGreaterThan(cut, 40)
        XCTAssertFalse(ChatWindow.fit(chat, into: 16_384))
        XCTAssertEqual(leftOut, cut, "the same window sends the same chat")
        XCTAssertTrue(ChatWindow.fit(chat, into: 32_768), "too small for all 36,000 tokens as well")
        XCTAssertLessThan(leftOut, cut, "but it takes more of them")
        XCTAssertFalse(ChatWindow.fit(chat, into: 32_768))
        XCTAssertFalse(ChatWindow.fit(chat, into: 262_144))
        XCTAssertEqual(leftOut, 0)
        XCTAssertEqual(ChatViewModel.buildRequestMessages(from: chat).count, 121)
    }

    func testNothingIsLeftOutWhileTheEngineHasNotSaidItsWindow() {
        for turn in 0..<50 { ask("\(turn) \(text(5_000, "q"))") }
        XCTAssertFalse(ChatWindow.fit(chat, into: nil))
        XCTAssertTrue(ChatWindow.fit(chat, into: nil, refused: true))
    }

    // MARK: The line in the chat

    func testTheLineStandsAtTheCutAndOnTopWhileThatPlaceIsHidden() throws {
        for turn in 0..<6 {
            ask("Question \(turn)?")
            chat.append(ChatMessage(role: .assistant, visibleContent: "Answer \(turn)", createdAt: now()))
        }
        func line(shownFrom first: Int) -> UUID? {
            ChatTranscriptGrouping.firstItemAfterCut(in: ChatTranscriptGrouping.items(from: chat), shownFrom: first)
        }
        XCTAssertNil(line(shownFrom: 0), "a chat that is sent whole says nothing")
        chat[2].leftOut = LeftOutTurn(at: Date(), window: 8_192)
        chat[4].leftOut = LeftOutTurn(at: Date(), window: 8_192)
        XCTAssertEqual(line(shownFrom: 0), chat[6].id)
        XCTAssertEqual(line(shownFrom: 8), chat[8].id)
    }

    // MARK: Through the view model

    func testTheAppShortensARefusedChatAndSendsItAgainByItself() async throws {
        // The first refusal comes as HTTP 400, the second inside the open stream.
        let daemon = try await ChatFakeDaemon.start(
            chatHandler: """
            with open(os.path.join(os.path.dirname(CANCEL_MARKER), "request-%d" % count), "wb") as f:
                f.write(body)
            if len(body) > 9000:
                self.wfile.write(sse({"id": "chatcmpl-%d" % count,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
                    "error": {"message": "insufficient memory", "code": "insufficient_memory",
                              "detail": {"memory": {"retry_when": "not_without_a_shorter_prompt", "holders": {"weights_bytes": 1}}}}}))
                self.wfile.write(b"data: [DONE]\\n\\n")
                return
            self.wfile.write(sse({"id": "chatcmpl-%d" % count,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Answer %d. " % count + "word " * 700}}]}))
            self.wfile.write(sse({"id": "chatcmpl-%d" % count, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
            self.wfile.write(b"data: [DONE]\\n\\n")
            """,
            refusal: """
            {"message": "This model's maximum context length is 4096 tokens.", "code": "context_length_exceeded"} \
            if len(body) > 16000 else None
            """)
        defer { daemon.terminate() }
        let (viewModel, _) = try makeChatViewModel(daemon: daemon)
        func messages(ofRequest number: Int) throws -> [NSDictionary] {
            let file = daemon.cancelMarkerURL.deletingLastPathComponent().appendingPathComponent("request-\(number)")
            let body = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? NSDictionary
            return try XCTUnwrap(body?["messages"] as? [NSDictionary])
        }
        for turn in 1...4 {
            viewModel.send("Question \(turn)")
            try await pollUntil("turn \(turn) settles") { !viewModel.isStreaming && viewModel.visibleMessages.count == 2 * turn }
            XCTAssertNil(viewModel.lastError, "turn \(turn)")
        }
        // Turn 4 was refused inside the stream and went out again, shorter.
        let shortened = try messages(ofRequest: 5)
        XCTAssertLessThan(shortened.count, try messages(ofRequest: 4).count)
        XCTAssertEqual(shortened.first?["role"] as? String, "user")
        XCTAssertEqual(shortened.last?["content"] as? String, "Question 4")
        XCTAssertGreaterThan(viewModel.visibleMessages.filter { $0.leftOut != nil }.count, 0)
        XCTAssertEqual(viewModel.visibleMessages.filter { $0.role == .assistant }.count, 4, "no half answer is left behind")

        // A question that is too long by itself: the engine's own words, no
        // request without end, and nothing more is left out for its sake.
        let leftOut = viewModel.visibleMessages.filter { $0.leftOut != nil }.map(\.id)
        viewModel.send(String(repeating: "long ", count: 5_000))
        try await pollUntil("the refusal shows") { !viewModel.isStreaming && viewModel.lastError != nil }
        XCTAssertEqual(viewModel.lastError, .server("This model's maximum context length is 4096 tokens."))
        XCTAssertEqual(viewModel.visibleMessages.filter { $0.leftOut != nil }.map(\.id), leftOut)
        // The chat goes on without it.
        viewModel.send("Shorter, then")
        try await pollUntil("the next answer") { !viewModel.isStreaming && viewModel.visibleMessages.last?.role == .assistant }
        XCTAssertNil(viewModel.lastError)
    }
}
