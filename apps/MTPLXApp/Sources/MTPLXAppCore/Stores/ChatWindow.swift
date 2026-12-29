import Foundation

// MARK: - ChatWindow
//
// Which turns of a chat the engine is sent: all of them, each exactly as it
// first went out, while the chat fits the window of the running engine. The
// engine goes on from the chat it kept only while the words before are the
// same. A chat that no longer fits is shortened once, in one big step, and
// what was left out stays out, so the many turns after it begin the same way
// again.

/// Written on a question whose turn is no longer sent. It lives in the
/// question's `statsJSON`, which only answers use, so the store's schema and
/// every chat saved before stay as they are.
public struct LeftOutTurn: Codable, Equatable, Sendable {
    /// When the chat was shortened: what the engine counted before that is
    /// the longer chat.
    public var at: Date
    /// The window the chat did not fit. A bigger one starts over with the
    /// whole chat.
    public var window: Int
}

extension ChatMessage {
    public internal(set) var leftOut: LeftOutTurn? {
        get { role == .user ? stats(LeftOutTurn.self) : nil }
        set { statsJSON = newValue.flatMap { try? JSONEncoder().encode($0) }.map { String(decoding: $0, as: UTF8.self) } }
    }

    fileprivate func stats<T: Decodable>(_ type: T.Type) -> T? {
        statsJSON.flatMap { try? JSONDecoder().decode(type, from: Data($0.utf8)) }
    }
}

@MainActor
enum ChatWindow {
    /// The messages the engine is sent. Of a question that was asked again
    /// (Retry) only the last answer goes: it was written without the others.
    /// Older versions saved some messages without their answer's group; those
    /// always go.
    static func sent(_ messages: [ChatMessage]) -> [ChatMessage] {
        turns(messages).filter { $0[0].leftOut == nil }.flatMap { turn in
            let last = turn.last?.turnGroupID
            return turn.filter { last == nil || $0.turnGroupID == nil || $0.turnGroupID == last }
        }
    }

    /// Shortens the chat when its next request leaves too little of `window`
    /// for the answer, or when the engine `refused` it for its length. False
    /// when nothing was left out.
    @discardableResult
    static func fit(_ messages: [ChatMessage], into window: Int?, refused: Bool = false) -> Bool {
        let marks = messages.compactMap(\.leftOut)
        var now = sent(messages)
        var size = tokens(now, countedAfter: marks.map(\.at).max() ?? .distantPast)
        guard let window = window ?? (refused ? size : nil) else { return false }
        if !refused, let old = marks.map(\.window).max(), old < window {
            for message in messages where message.leftOut != nil { message.leftOut = nil }
            size -= bytes(now) / 4
            now = sent(messages)
            size += bytes(now) / 4
        }

        // What each turn takes, from the chat's own ratio: the engine counted
        // the whole of it, thinking and pictures included.
        let perByte = Double(refused ? max(size, window) : size) / Double(max(1, bytes(now, thinking: true)))
        func cost(_ turn: [ChatMessage]) -> Double { Double(bytes(turn, thinking: true)) * perByte }
        guard let newest = turns(now).last.map(cost) else { return false }
        let earlier = Array(turns(now).dropLast().reversed())
        // A long text pasted into the question itself is a document like a
        // file, while it leaves the answer some room. Only once it was
        // answered: one the engine refused goes first, not the talk before it.
        func isDocument(_ turn: [ChatMessage]) -> Bool {
            let pasted = Double(turn[0].visibleContent.utf8.count) * perByte
            return !turn[0].attachments.isEmpty
                || turn.count > 1 && pasted > Double(window) / 4 && newest + pasted + 4_096 < Double(window)
        }
        let documents = earlier.filter(isDocument)

        // The answer needs room too: a quarter of the window, or half of what
        // a long document or question leaves of it.
        let fixed = newest + (documents.first.map(cost) ?? 0)
        let room = max(Double(window - min(window / 4, 32_768)), (fixed + Double(window)) / 2)
        guard refused || Double(size) > room else { return false }

        // Documents stay first, because the questions after one are about it:
        // the newest in any case, older ones up to half of the room.
        var kept = Set<UUID>()
        var files = 0.0
        for turn in documents where kept.isEmpty || files + cost(turn) <= (room - newest) / 2 {
            files += cost(turn)
            kept.insert(turn[0].id)
        }
        // Then the newest of the other turns, up to half of what is left, so
        // that the next cut is far away. One that is longer by itself, a
        // question the engine refused, is passed over.
        let half = (room - newest - files) / 2
        var others = 0.0
        for turn in earlier where !isDocument(turn) && cost(turn) <= half {
            others += cost(turn)
            guard others <= half else { break }
            kept.insert(turn[0].id)
        }

        var dropped = earlier.filter { !kept.contains($0[0].id) }
        if refused, dropped.isEmpty { dropped = earlier }
        let mark = LeftOutTurn(at: Date(), window: window)
        for turn in dropped { turn[0].leftOut = mark }
        return !dropped.isEmpty
    }

    /// Takes back what was left out since `start`: the engine still refused, so
    /// it was not the talk before that made the request too long.
    static func takeBack(_ messages: [ChatMessage], since start: Date) {
        for message in messages where (message.leftOut?.at ?? .distantPast) >= start { message.leftOut = nil }
    }

    /// The size of the next request: what the engine counted for the last one,
    /// and four bytes a token for what came after it. The guess runs low on
    /// purpose: a chat is not shortened before it must be, and the engine
    /// refuses what does not fit.
    private static func tokens(_ messages: [ChatMessage], countedAfter cut: Date) -> Int {
        let counts = messages.indices.reversed().lazy.compactMap { index -> (index: Int, prompt: Int, answer: Int)? in
            guard messages[index].createdAt > cut, let stats = messages[index].stats(ChatTurnStats.self),
                  let prompt = stats.promptTokens, let answer = stats.completionTokens
            else { return nil }
            return (index, prompt, answer)
        }.prefix(2)
        guard let last = counts.first else { return bytes(messages) / 4 }
        // Some models are sent their earlier thinking again and others are
        // not; the last two counts tell which.
        if let before = counts.dropFirst().first, last.prompt >= before.prompt + before.answer {
            return last.prompt + last.answer + bytes(messages[(last.index + 1)...]) / 4
        }
        return last.prompt + bytes(messages[last.index...]) / 4
    }

    private static func bytes(_ messages: some Sequence<ChatMessage>, thinking: Bool = false) -> Int {
        messages.reduce(0) { total, message in
            switch message.role {
            case .user, .system:
                return total + message.visibleContent.utf8.count
                    + message.attachments.reduce(0) { $0 + ($1.isImage ? 6_000 : $1.extractedText.utf8.count) }
            case .assistant:
                return total + message.visibleContent.utf8.count + (message.toolCallsJSON?.utf8.count ?? 0)
                    + (thinking ? message.reasoningContent?.utf8.count ?? 0 : 0)
            case .tool:
                return total + ChatViewModel.compactToolResultContent(message.visibleContent).utf8.count
            }
        }
    }

    /// A turn is a question and everything that answered it.
    private static func turns(_ messages: [ChatMessage]) -> [[ChatMessage]] {
        messages.reduce(into: []) { turns, message in
            if message.role == .user || turns.isEmpty { turns.append([]) }
            turns[turns.count - 1].append(message)
        }
    }
}
