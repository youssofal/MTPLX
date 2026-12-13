import Darwin
import Foundation

public struct LogEntry: Equatable, Sendable, Identifiable {
    public enum Stream: String, Codable, Sendable {
        case stdout
        case stderr
        case system
    }

    public let id: UUID
    public let date: Date
    public let stream: Stream
    public let message: String

    public init(
        id: UUID = UUID(),
        date: Date = Date(),
        stream: Stream,
        message: String
    ) {
        self.id = id
        self.date = date
        self.stream = stream
        self.message = message
    }
}

public actor BoundedLogStore {
    public static let logFileName = "app.jsonl"
    private struct PersistedRecord: Codable { let ts: Date; let stream: LogEntry.Stream; let message: String }

    private static let secretHints = ["://", "bearer", "hf_", "-key", "-token", "-secret", "-password", "authorization", "api_key", "auth_token"]
    private static let secretPatterns = [
        #"(?i)((?:^|(?<=\s))--?[A-Za-z0-9_-]*-(?:key|token|secret|password)(?:\s*=\s*|\s+))\S+"#,
        #"(?i)((?:x-api-key|authorization)\s*:\s*(?:(?:bearer|basic|token)\s+)?)\S+"#,
        #"(?i)(\b[A-Z0-9_]*(?:API_KEY|AUTH_TOKEN|HF_TOKEN)\s*=\s*)\S+"#,
    ]

    private let capacity: Int
    public let persistenceURL: URL?
    /// `sequence == 0` marks restored prior-run history; current-process appends start at `1`.
    private var entries: [(sequence: UInt64, entry: LogEntry)] = []
    private var nextSequence: UInt64 = 1
    private var hasLoadedPersistedTail: Bool
    private var writeHandle: FileHandle?
    private var needsLeadingNewline = false
    private let decoder = MTPLXAPIClient.makeDefaultDecoder()
    private let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let style = Date.ISO8601FormatStyle(includingFractionalSeconds: true)
        encoder.dateEncodingStrategy = .custom { date, enc in
            var container = enc.singleValueContainer()
            try container.encode(date.ISO8601Format(style))
        }
        return encoder
    }()

    public init(capacity: Int = 500, persistenceURL: URL? = nil) {
        self.capacity = max(1, capacity)
        self.persistenceURL = persistenceURL
        self.hasLoadedPersistedTail = (persistenceURL == nil)
    }

    public static func defaultPersistenceURL(
        home: URL = FileManager.default.homeDirectoryForCurrentUser,
        bundleIdentifier: String? = Bundle.main.bundleIdentifier
    ) -> URL {
        let cleaned = (bundleIdentifier ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: #"[^A-Za-z0-9._-]+"#, with: "-", options: .regularExpression)
            .replacingOccurrences(of: #"\.{2,}"#, with: ".", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: ".-"))
        return home
            .appendingPathComponent("Library/Logs/MTPLX", isDirectory: true)
            .appendingPathComponent(cleaned.isEmpty ? "unbundled" : cleaned, isDirectory: true)
            .appendingPathComponent(logFileName, isDirectory: false)
    }

    public func append(_ message: String, stream: LogEntry.Stream, date: Date = Date()) {
        append(contentsOf: [message], stream: stream, date: date)
    }

    public func append(contentsOf messages: [String], stream: LogEntry.Stream, date: Date = Date()) {
        ensureLoaded()
        var batch = Data()
        for message in messages {
            let normalized = message.trimmingCharacters(in: .newlines)
            guard !normalized.isEmpty else { continue }
            let sanitized = Self.sanitizeMessage(normalized)
            guard !sanitized.isEmpty else { continue }
            entries.append((nextSequence, LogEntry(date: date, stream: stream, message: sanitized)))
            nextSequence &+= 1
            if persistenceURL != nil,
               let encoded = try? encoder.encode(PersistedRecord(ts: date, stream: stream, message: sanitized)) {
                batch.append(encoded)
                batch.append(0x0A)
            }
        }
        if entries.count > capacity { entries.removeFirst(entries.count - capacity) }
        if !batch.isEmpty { persistToDisk(batch) }
    }

    public func snapshot() -> [LogEntry] { ensureLoaded(); return entries.map { $0.entry } }
    public func latestSequence() -> UInt64 { nextSequence > 1 ? nextSequence - 1 : 0 }
    public func clear() { hasLoadedPersistedTail = true; entries.removeAll(keepingCapacity: true) }

    public func currentSessionSnapshot(sinceSequence minSequence: UInt64 = 1) -> [LogEntry] {
        ensureLoaded()
        let floor = max(UInt64(1), minSequence)
        return entries.compactMap { $0.sequence >= floor ? $0.entry : nil }
    }

    static func sanitizeMessage(_ message: String) -> String {
        let lowered = message.lowercased()
        guard secretHints.contains(where: { lowered.contains($0) }) else { return message }
        let indent = message.prefix { $0 == " " || $0 == "\t" }
        let body = String(message.dropFirst(indent.count))
        var out = body.isEmpty ? message : String(indent) + ModelDownloader.scrubbedFailureText(body)
        for pattern in secretPatterns {
            out = out.replacingOccurrences(of: pattern, with: "$1\(DaemonCommand.redactedValue)", options: .regularExpression)
        }
        return out
    }

    private func ensureLoaded() {
        guard !hasLoadedPersistedTail else { return }
        hasLoadedPersistedTail = true
        guard let url = persistenceURL else { return }
        entries = loadTailFromDisk(at: url).map { (0, $0) }
    }

    private func openRegular(_ url: URL, flags: Int32, mode: mode_t = 0) -> (FileHandle, stat)? {
        let fd = open(url.path, flags | O_CLOEXEC | O_NOFOLLOW, mode)
        guard fd >= 0 else { return nil }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { return nil }
        return (handle, st)
    }

    private func loadTailFromDisk(at url: URL) -> [LogEntry] {
        guard let (handle, st) = openRegular(url, flags: O_RDONLY), st.st_size > 0 else { return [] }
        let fileSize = UInt64(st.st_size)
        let maxBytes = UInt64(max(4 * 1024 * 1024, min(capacity, 65_536) * 4096))
        let readStart = fileSize > maxBytes ? fileSize - maxBytes : 0
        var cursor = fileSize
        var carry = Data()
        var reversed: [LogEntry] = []

        func decode(_ data: Data) -> LogEntry? {
            guard let rec = try? decoder.decode(PersistedRecord.self, from: data) else { return nil }
            let msg = rec.message.trimmingCharacters(in: .newlines)
            return msg.isEmpty ? nil : LogEntry(date: rec.ts, stream: rec.stream, message: msg)
        }

        while reversed.count < capacity && cursor > readStart {
            let len = Int(min(UInt64(64 * 1024), cursor - readStart))
            cursor -= UInt64(len)
            guard (try? handle.seek(toOffset: cursor)) != nil,
                  let chunk = try? handle.read(upToCount: len), chunk.count == len
            else { break }
            let lines = (carry.isEmpty ? chunk : chunk + carry).split(separator: 0x0A, omittingEmptySubsequences: false)
            guard let first = lines.first else { break }
            carry = Data(first)
            for slice in lines.dropFirst().reversed() where !slice.isEmpty {
                if let entry = decode(Data(slice)) {
                    reversed.append(entry)
                    if reversed.count >= capacity { return Array(reversed.reversed()) }
                }
            }
        }
        if cursor == 0 && !carry.isEmpty && reversed.count < capacity, let entry = decode(carry) {
            reversed.append(entry)
        }
        return Array(reversed.reversed())
    }

    private func persistToDisk(_ payload: Data) {
        let handle: FileHandle
        if let existing = writeHandle {
            handle = existing
        } else {
            guard let url = persistenceURL else { return }
            let dir = url.deletingLastPathComponent()
            var dirStat = stat()
            guard (try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])) != nil,
                  lstat(dir.path, &dirStat) == 0, (dirStat.st_mode & S_IFMT) == S_IFDIR
            else { return }
            try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path)
            guard let (opened, st) = openRegular(url, flags: O_RDWR | O_CREAT | O_APPEND, mode: 0o600),
                  fchmod(opened.fileDescriptor, 0o600) == 0
            else { return }
            needsLeadingNewline = st.st_size > 0
                && (try? opened.seek(toOffset: UInt64(st.st_size - 1))) != nil
                && (try? opened.read(upToCount: 1))?.first != 0x0A
            writeHandle = opened
            handle = opened
        }
        do {
            try handle.write(contentsOf: needsLeadingNewline ? (Data([0x0A]) + payload) : payload)
            needsLeadingNewline = false
        } catch {
            writeHandle = nil
        }
    }
}
