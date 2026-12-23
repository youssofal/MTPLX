import CryptoKit
import Foundation

// MARK: - PackCheckMemo
//
// The checks that decide whether a pack folder is complete, intact and
// takes images read megabytes of JSON and every weight file's header. Their
// answer depends only on the files in the folder, so it is remembered
// against a fingerprint of those files: the name, size and modified time of
// everything in the folder and one level below it (drafter and pair
// folders), links followed. A file that is added, removed, grown, truncated
// or rewritten changes the fingerprint and the check runs again in full.
//
// Answers are saved beside the settings file, stamped with the app
// build, so the first look after a launch costs a directory listing per
// pack instead of a full verification. A new build verifies everything once.
//
// That one verification takes seconds with twenty packs, and it falls on the
// launch after an install or an update, when the model list is the first
// thing pressed. So the list is drawn first from a guess (`guessing`): what
// the build before this one remembered about the same files, or, coming
// from a version that kept no such memory, which folders its last scan
// found a complete pack in (`ModelFolderIndex`). The full checks run behind
// it and replace the guesses; Start never guesses.

public enum PackCheckMemo {
    private struct Entry: Codable {
        var fingerprint: String
        var answers: [String: Bool]
    }

    private struct File: Codable {
        var build: String
        var entries: [String: Entry]
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [String: Entry] = [:]
    /// What another build of the app remembered: good for a guess only.
    nonisolated(unsafe) private static var earlier: [String: Entry] = [:]
    nonisolated(unsafe) private static var storedLocation: URL?
    nonisolated(unsafe) private static var changed = false

    private static let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? ""

    /// Where answers are saved. Setting it loads what was saved by
    /// this build; nil (tests, a scratch settings file) keeps them in memory.
    public static var location: URL? {
        get { lock.withLock { storedLocation } }
        set {
            let saved = newValue.flatMap { try? Data(contentsOf: $0) }
                .flatMap { try? JSONDecoder().decode(File.self, from: $0) }
            lock.withLock {
                storedLocation = newValue
                guard let saved else { return }
                if saved.build == build {
                    entries.merge(saved.entries) { current, _ in current }
                } else {
                    earlier = saved.entries
                }
            }
        }
    }

    /// True while the calling task draws a first list: a question nobody
    /// has answered for the folder's files gets `guess` and nothing is kept.
    @TaskLocal public static var guessing = false

    /// Whether there is anything to draw a first list from. On a Mac that
    /// never ran the app there is not, and the list waits for the check.
    public static var canGuess: Bool {
        lock.withLock { !entries.isEmpty || !earlier.isEmpty } || ModelFolderIndex.remembersAnything
    }

    /// The remembered answer to `question` about the folder, or `compute()`
    /// when the folder's files changed since it was given. A folder that
    /// cannot be listed is never remembered, nor is a NO from one with a
    /// file that cannot be opened: a drive hiccuped or a permission is
    /// wrong, and both are put right without changing a file.
    public static func answer(
        _ question: String,
        directory: String,
        guess: (() -> Bool)? = nil,
        compute: () -> Bool
    ) -> Bool {
        let guess = guessing ? guess : nil
        if let guess {
            // A folder nobody remembers is not even listed for a guess.
            let known = lock.withLock { entries[directory] != nil || earlier[directory] != nil }
            if !known { return guess() }
        }
        guard let fingerprint = fingerprint(of: directory) else { return compute() }
        let remembered: Bool? = lock.withLock {
            if let entry = entries[directory], entry.fingerprint == fingerprint,
               let answer = entry.answers[question] { return answer }
            guard guess != nil, let entry = earlier[directory], entry.fingerprint == fingerprint else { return nil }
            return entry.answers[question]
        }
        if let remembered { return remembered }
        if let guess { return guess() }
        let answer = compute()
        guard answer || everyFileOpens(in: directory, descend: true) else { return false }
        lock.withLock {
            if entries[directory]?.fingerprint != fingerprint {
                entries[directory] = Entry(fingerprint: fingerprint, answers: [:])
            }
            entries[directory]?.answers[question] = answer
            changed = true
        }
        return answer
    }

    /// Write what changed since the last save. Call off the main thread.
    public static func save() {
        let pending: (URL, File)? = lock.withLock {
            guard changed, let storedLocation else { return nil }
            changed = false
            return (storedLocation, File(build: build, entries: entries))
        }
        guard let (url, file) = pending, let data = try? JSONEncoder().encode(file) else { return }
        try? data.write(to: url, options: .atomic)
    }

    /// Forget everything (tests).
    static func reset() {
        lock.withLock {
            entries = [:]
            earlier = [:]
            changed = false
        }
    }

    private static func everyFileOpens(in directory: String, descend: Bool) -> Bool {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: directory) else { return false }
        return names.allSatisfy { name in
            let path = directory + "/" + name
            var info = stat()
            guard stat(path, &info) == 0 else { return true } // a dangling link: its return changes the fingerprint
            if info.st_mode & S_IFMT == S_IFDIR { return !descend || everyFileOpens(in: path, descend: false) }
            let file = open(path, O_RDONLY | O_NONBLOCK)
            guard file >= 0 else { return false }
            close(file)
            return true
        }
    }

    /// Name, size and modified time of every entry in the folder and in
    /// its immediate subfolders. Links are followed, so a pack made of
    /// links into a blob store changes with the blobs.
    static func fingerprint(of directory: String) -> String? {
        var hasher = SHA256()
        guard list(directory, into: &hasher, descend: true) else { return nil }
        return hasher.finalize().prefix(12).map { String(format: "%02x", $0) }.joined()
    }

    private static func list(_ directory: String, into hasher: inout SHA256, descend: Bool) -> Bool {
        guard let handle = opendir(directory) else { return false }
        defer { closedir(handle) }
        let descriptor = dirfd(handle)
        var rows: [String] = []
        var folders: [String] = []
        while let entry = readdir(handle) {
            let name = withUnsafePointer(to: &entry.pointee.d_name) {
                $0.withMemoryRebound(to: CChar.self, capacity: Int(entry.pointee.d_namlen) + 1) {
                    String(cString: $0)
                }
            }
            if name == "." || name == ".." { continue }
            var info = stat()
            guard fstatat(descriptor, name, &info, 0) == 0 else {
                rows.append("\(name)|gone")
                continue
            }
            if info.st_mode & S_IFMT == S_IFDIR {
                rows.append("\(name)|dir")
                folders.append(name)
            } else {
                rows.append("\(name)|\(info.st_size)|\(info.st_mtimespec.tv_sec).\(info.st_mtimespec.tv_nsec)")
            }
        }
        for row in rows.sorted() {
            hasher.update(data: Data(row.utf8))
            hasher.update(data: Data([0]))
        }
        guard descend else { return true }
        for folder in folders.sorted() {
            hasher.update(data: Data("/\(folder)/".utf8))
            _ = list(directory + "/" + folder, into: &hasher, descend: false)
        }
        return true
    }
}

// MARK: - SmallJSONMemo
//
// `config.json`, `tokenizer_config.json` and the pack markers are read by
// the model list, the chrome and the controls many times a second. A parsed
// copy is kept per file and reused while the file's size and modified time
// are unchanged. Large files (weight indexes) are never kept.

enum SmallJSONMemo {
    private struct Entry {
        let size: Int64
        let modifiedSeconds: Int
        let modifiedNanoseconds: Int
        let object: [String: Any]
    }

    private static let largestKeptBytes: Int64 = 512 * 1024
    private static let mostFiles = 512
    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [String: Entry] = [:]
    /// What another build of the app remembered: good for a guess only.
    nonisolated(unsafe) private static var earlier: [String: Entry] = [:]

    static func object(at path: String, read: (String) -> [String: Any]?) -> [String: Any]? {
        var info = stat()
        guard stat(path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
        guard info.st_size <= largestKeptBytes else { return read(path) }
        let kept: Entry? = lock.withLock { entries[path] }
        if let kept,
           kept.size == info.st_size,
           kept.modifiedSeconds == info.st_mtimespec.tv_sec,
           kept.modifiedNanoseconds == info.st_mtimespec.tv_nsec
        {
            return kept.object
        }
        guard let object = read(path) else { return nil }
        lock.withLock {
            if entries.count >= mostFiles { entries.removeAll(keepingCapacity: true) }
            entries[path] = Entry(
                size: info.st_size,
                modifiedSeconds: info.st_mtimespec.tv_sec,
                modifiedNanoseconds: info.st_mtimespec.tv_nsec,
                object: object
            )
        }
        return object
    }
}
