import Darwin
import Foundation

public struct LogEntry: Equatable, Sendable, Identifiable {
    public enum Stream: String, Sendable {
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
    public static let defaultCapacity = 500
    public static let productionBundleIdentifier = "com.youssofal.mtplx"
    public static let logFileName = "app.jsonl"

    private static let tailReadChunkBytes = 64 * 1024
    private static let minimumTailScanBytes: Int64 = 4 * 1024 * 1024
    private static let newlineByte: UInt8 = 0x0A

    private struct StoredEntry {
        /// `0` marks entries loaded from durable prior-run history; entries
        /// appended in this process start at `1` so failure attribution never
        /// mistakes a prior run's tail for the current launch's output.
        let sequence: UInt64
        let entry: LogEntry
    }

    private struct PersistedRecord: Codable {
        let ts: String
        let stream: String
        let message: String
    }

    private let capacity: Int
    public let persistenceURL: URL?
    private var entries: [StoredEntry] = []
    private var nextSequence: UInt64 = 1
    private var hasLoadedPersistedTail: Bool
    private var writeHandle: FileHandle?
    private var needsLeadingNewline = false
    private let encoder: JSONEncoder
    private let decoder: JSONDecoder
    private let timestampEncoder: ISO8601DateFormatter
    private let fractionalTimestampDecoder: ISO8601DateFormatter
    private let plainTimestampDecoder: ISO8601DateFormatter

    /// Pure in-memory by default (`persistenceURL == nil`) so tests never
    /// touch the user's home directory. When `persistenceURL` is set, startup
    /// tail loading happens lazily on the actor's executor (off main) and
    /// new entries are appended to the private durable JSONL file without
    /// rewriting or truncating prior history.
    public init(
        capacity: Int = 500,
        persistenceURL: URL? = nil
    ) {
        self.capacity = max(1, capacity)
        self.persistenceURL = persistenceURL
        self.hasLoadedPersistedTail = (persistenceURL == nil)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        self.encoder = encoder
        self.decoder = JSONDecoder()

        let utc = TimeZone(secondsFromGMT: 0) ?? TimeZone.current
        let timestampEncoder = ISO8601DateFormatter()
        timestampEncoder.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        timestampEncoder.timeZone = utc
        self.timestampEncoder = timestampEncoder

        let fractionalDecoder = ISO8601DateFormatter()
        fractionalDecoder.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        self.fractionalTimestampDecoder = fractionalDecoder

        let plainDecoder = ISO8601DateFormatter()
        plainDecoder.formatOptions = [.withInternetDateTime]
        self.plainTimestampDecoder = plainDecoder
    }

    /// User-controlled, per-variant log path under `~/Library/Logs/MTPLX/<variant>/app.jsonl`.
    /// Performs no disk I/O so it is safe to call from `MTPLXApp.init()`.
    public static func defaultPersistenceURL(
        home: URL? = nil,
        bundleIdentifier: String? = Bundle.main.bundleIdentifier,
        bundleName: String? = Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String
    ) -> URL {
        let logsRoot: URL
        if let home {
            logsRoot = home
                .appendingPathComponent("Library", isDirectory: true)
                .appendingPathComponent("Logs", isDirectory: true)
        } else if let library = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask).first {
            logsRoot = library.appendingPathComponent("Logs", isDirectory: true)
        } else {
            logsRoot = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Library", isDirectory: true)
                .appendingPathComponent("Logs", isDirectory: true)
        }
        let variant = variantDirectoryName(
            bundleIdentifier: bundleIdentifier,
            bundleName: bundleName
        )
        return logsRoot
            .appendingPathComponent("MTPLX", isDirectory: true)
            .appendingPathComponent(variant, isDirectory: true)
            .appendingPathComponent(logFileName, isDirectory: false)
    }

    /// Keeps production, Nightly, isolated QA bundles, and unbundled dev runs
    /// in separate log directories without allowing path traversal.
    public static func variantDirectoryName(
        bundleIdentifier: String?,
        bundleName: String? = nil
    ) -> String {
        let sanitizedID = sanitizePathComponent(bundleIdentifier)
        let sanitizedName = sanitizePathComponent(bundleName)
        if sanitizedID.isEmpty {
            if sanitizedName.isEmpty {
                return "unbundled"
            }
            return "unbundled-\(sanitizedName.lowercased())"
        }
        if sanitizedID == productionBundleIdentifier,
           !sanitizedName.isEmpty,
           sanitizedName.lowercased() != "mtplx" {
            return "\(sanitizedID)-\(sanitizedName.lowercased())"
        }
        return sanitizedID
    }

    public func append(_ message: String, stream: LogEntry.Stream, date: Date = Date()) {
        append(contentsOf: [message], stream: stream, date: date)
    }

    public func append(contentsOf messages: [String], stream: LogEntry.Stream, date: Date = Date()) {
        ensureLoaded()
        guard !messages.isEmpty else { return }
        var batchData = Data()
        let shouldPersist = persistenceURL != nil
        let encodedTimestamp = shouldPersist ? timestampEncoder.string(from: date) : ""

        for message in messages {
            let normalized = message.trimmingCharacters(in: .newlines)
            guard !normalized.isEmpty else { continue }
            let sanitized = Self.sanitizeMessage(normalized)
            guard !sanitized.isEmpty else { continue }

            let entry = LogEntry(date: date, stream: stream, message: sanitized)
            let sequence = nextSequence
            nextSequence &+= 1
            entries.append(StoredEntry(sequence: sequence, entry: entry))

            if shouldPersist {
                let record = PersistedRecord(
                    ts: encodedTimestamp,
                    stream: stream.rawValue,
                    message: sanitized
                )
                if let encoded = try? encoder.encode(record) {
                    batchData.append(encoded)
                    batchData.append(Self.newlineByte)
                }
            }
        }

        if entries.count > capacity {
            entries.removeFirst(entries.count - capacity)
        }
        if !batchData.isEmpty {
            persistToDisk(batchData)
        }
    }

    public func snapshot() -> [LogEntry] {
        ensureLoaded()
        return entries.map(\.entry)
    }

    /// Entries appended during the current app process at or after `minSequence`.
    /// Always excludes entries loaded from durable prior-run history so launch
    /// and health failure attribution never blames an earlier run.
    public func currentSessionSnapshot(sinceSequence minSequence: UInt64 = 1) -> [LogEntry] {
        ensureLoaded()
        let floor = max(UInt64(1), minSequence)
        return entries.compactMap { $0.sequence >= floor ? $0.entry : nil }
    }

    /// Sequence number of the latest entry appended in the current process (`0` if none).
    public func latestSequence() -> UInt64 {
        nextSequence > 1 ? nextSequence - 1 : 0
    }

    /// Clears the in-memory live view while preserving the private append-only
    /// history file on disk. Suppresses any deferred startup reload so an
    /// immediate `snapshot()` stays empty.
    public func clear() {
        hasLoadedPersistedTail = true
        entries.removeAll(keepingCapacity: true)
    }

    // MARK: - Sanitization

    static func sanitizeMessage(_ message: String) -> String {
        let lowered = message.lowercased()
        var sanitized = message
        if lowered.contains("http://")
            || lowered.contains("https://")
            || lowered.contains("bearer")
            || lowered.contains("hf_") {
            let leadingWhitespace = sanitized.prefix { $0 == " " || $0 == "\t" }
            let body = String(sanitized.dropFirst(leadingWhitespace.count))
            if !body.isEmpty {
                sanitized = String(leadingWhitespace) + ModelDownloader.scrubbedFailureText(body)
            }
        }
        if lowered.contains("-key")
            || lowered.contains("-token")
            || lowered.contains("-secret")
            || lowered.contains("-password") {
            sanitized = redactSecretFlagsPreservingWhitespace(in: sanitized)
        }
        return sanitized
    }

    private static func redactSecretFlagsPreservingWhitespace(in text: String) -> String {
        var result = ""
        result.reserveCapacity(text.count)
        var index = text.startIndex
        var maskNext = false
        while index < text.endIndex {
            if text[index].isWhitespace {
                let wsStart = index
                while index < text.endIndex && text[index].isWhitespace {
                    index = text.index(after: index)
                }
                result.append(contentsOf: text[wsStart..<index])
            } else {
                let tokenStart = index
                while index < text.endIndex && !text[index].isWhitespace {
                    index = text.index(after: index)
                }
                let token = String(text[tokenStart..<index])
                if maskNext {
                    result.append(DaemonCommand.redactedValue)
                    maskNext = false
                } else if DaemonCommand.isSecretFlag(token) {
                    if let equals = token.firstIndex(of: "=") {
                        result.append(contentsOf: token[...equals])
                        result.append(DaemonCommand.redactedValue)
                    } else {
                        result.append(token)
                        maskNext = true
                    }
                } else {
                    result.append(token)
                }
            }
        }
        return result
    }

    private static func sanitizePathComponent(_ raw: String?) -> String {
        guard let raw else { return "" }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        var output = ""
        output.reserveCapacity(trimmed.count)
        var lastWasSeparator = false
        for scalar in trimmed.unicodeScalars {
            let isAllowed = (scalar.value >= 0x30 && scalar.value <= 0x39)
                || (scalar.value >= 0x41 && scalar.value <= 0x5A)
                || (scalar.value >= 0x61 && scalar.value <= 0x7A)
                || scalar == "."
                || scalar == "_"
                || scalar == "-"
            if isAllowed {
                output.unicodeScalars.append(scalar)
                lastWasSeparator = false
            } else if !lastWasSeparator {
                output.append("-")
                lastWasSeparator = true
            }
        }
        while output.contains("..") {
            output = output.replacingOccurrences(of: "..", with: ".")
        }
        return output.trimmingCharacters(in: CharacterSet(charactersIn: ".-"))
    }

    // MARK: - Durable Append-Only Persistence

    private func ensureLoaded() {
        guard !hasLoadedPersistedTail else { return }
        hasLoadedPersistedTail = true
        guard let url = persistenceURL else { return }
        let restored = loadTailFromDisk(at: url)
        entries = restored.map { StoredEntry(sequence: 0, entry: $0) }
    }

    private func loadTailFromDisk(at url: URL) -> [LogEntry] {
        let fd = open(url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else { return [] }
        defer { _ = Darwin.close(fd) }

        var st = stat()
        guard Darwin.fstat(fd, &st) == 0,
              (st.st_mode & S_IFMT) == S_IFREG,
              st.st_size > 0
        else {
            return []
        }

        let fileSize = Int64(st.st_size)
        let capacityBudget = Int64(min(capacity, 65_536)) * 4096
        let maxScanBytes = max(Self.minimumTailScanBytes, capacityBudget)
        var offset = fileSize
        var bytesScanned: Int64 = 0
        var carry = Data()
        var parsedReversed: [LogEntry] = []
        parsedReversed.reserveCapacity(min(capacity, 4096))

        while parsedReversed.count < capacity && bytesScanned < maxScanBytes && offset > 0 {
            let remainingBudget = maxScanBytes - bytesScanned
            let readLength = Int(min(Int64(Self.tailReadChunkBytes), min(offset, remainingBudget)))
            guard readLength > 0 else { break }
            offset -= Int64(readLength)
            bytesScanned += Int64(readLength)
            guard let chunk = Self.readExact(fd: fd, offset: offset, length: readLength) else {
                break
            }

            var combined = chunk
            if !carry.isEmpty {
                combined.append(carry)
                carry.removeAll(keepingCapacity: true)
            }

            var segmentEnd = combined.endIndex
            var index = combined.endIndex
            var foundNewline = false
            while index > combined.startIndex {
                index = combined.index(before: index)
                if combined[index] == Self.newlineByte {
                    foundNewline = true
                    let lineStart = combined.index(after: index)
                    if lineStart < segmentEnd {
                        let lineData = Data(combined[lineStart..<segmentEnd])
                        if let entry = decodeRecord(from: lineData) {
                            parsedReversed.append(entry)
                            if parsedReversed.count >= capacity {
                                break
                            }
                        }
                    }
                    segmentEnd = index
                }
            }

            if parsedReversed.count >= capacity {
                break
            }

            if foundNewline {
                if combined.startIndex < segmentEnd {
                    carry = Data(combined[combined.startIndex..<segmentEnd])
                }
            } else {
                carry = combined
            }
        }

        if offset == 0 && parsedReversed.count < capacity && !carry.isEmpty {
            if let entry = decodeRecord(from: carry) {
                parsedReversed.append(entry)
            }
        }

        return Array(parsedReversed.reversed())
    }

    private func decodeRecord(from data: Data) -> LogEntry? {
        guard !data.isEmpty,
              let record = try? decoder.decode(PersistedRecord.self, from: data),
              let stream = LogEntry.Stream(rawValue: record.stream)
        else {
            return nil
        }
        let message = record.message.trimmingCharacters(in: .newlines)
        guard !message.isEmpty else { return nil }
        guard let date = parseTimestamp(record.ts) else { return nil }
        return LogEntry(date: date, stream: stream, message: message)
    }

    private func parseTimestamp(_ raw: String) -> Date? {
        if let date = fractionalTimestampDecoder.date(from: raw) {
            return date
        }
        if let date = plainTimestampDecoder.date(from: raw) {
            return date
        }
        if let seconds = Double(raw) {
            return Date(timeIntervalSince1970: seconds)
        }
        return nil
    }

    private func openWriteHandleIfNeeded() -> FileHandle? {
        if let writeHandle {
            return writeHandle
        }
        guard let url = persistenceURL else { return nil }
        let directory = url.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try? FileManager.default.setAttributes(
                [.posixPermissions: 0o700],
                ofItemAtPath: directory.path
            )
        } catch {
            return nil
        }

        let fd = open(url.path, O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { return nil }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)

        var st = stat()
        guard Darwin.fstat(fd, &st) == 0,
              (st.st_mode & S_IFMT) == S_IFREG,
              fchmod(fd, 0o600) == 0
        else {
            return nil
        }

        needsLeadingNewline = false
        if st.st_size > 0,
           let tailByte = Self.readExact(fd: fd, offset: Int64(st.st_size) - 1, length: 1),
           tailByte.first != Self.newlineByte {
            needsLeadingNewline = true
        }

        writeHandle = handle
        return handle
    }

    private func persistToDisk(_ payload: Data) {
        guard !payload.isEmpty, let handle = openWriteHandleIfNeeded() else { return }
        let bytesToWrite: Data
        if needsLeadingNewline {
            var prefixed = Data([Self.newlineByte])
            prefixed.append(payload)
            bytesToWrite = prefixed
        } else {
            bytesToWrite = payload
        }
        if Self.writeAll(fd: handle.fileDescriptor, data: bytesToWrite) {
            needsLeadingNewline = false
        } else {
            writeHandle = nil
        }
    }

    private static func readExact(fd: Int32, offset: Int64, length: Int) -> Data? {
        guard length > 0 else { return Data() }
        var data = Data(count: length)
        let succeeded = data.withUnsafeMutableBytes { rawBuffer -> Bool in
            guard let baseAddress = rawBuffer.baseAddress else { return false }
            var totalRead = 0
            while totalRead < length {
                let count = Darwin.pread(
                    fd,
                    baseAddress.advanced(by: totalRead),
                    length - totalRead,
                    off_t(offset + Int64(totalRead))
                )
                if count > 0 {
                    totalRead += count
                } else if count < 0 && errno == EINTR {
                    continue
                } else {
                    return false
                }
            }
            return true
        }
        return succeeded ? data : nil
    }

    private static func writeAll(fd: Int32, data: Data) -> Bool {
        data.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress else { return true }
            var totalWritten = 0
            while totalWritten < rawBuffer.count {
                let written = Darwin.write(
                    fd,
                    baseAddress.advanced(by: totalWritten),
                    rawBuffer.count - totalWritten
                )
                if written > 0 {
                    totalWritten += written
                } else if written < 0 && errno == EINTR {
                    continue
                } else {
                    return false
                }
            }
            return true
        }
    }
}
