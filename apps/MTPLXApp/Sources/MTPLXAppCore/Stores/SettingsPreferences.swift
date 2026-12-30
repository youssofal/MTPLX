import Foundation

/// The three preferences the web panel syncs 1:1 through `settings.json`
/// (`app_language`, `app_appearance`, `sound_enabled`), plus the file
/// watcher that applies a change the panel wrote to the running app
/// without a relaunch.
///
/// The stores that own these preferences (`LanguageStore`, `ThemeStore`)
/// read them at launch, write them on every change, and register a refresh
/// callback here. The watcher fires those callbacks whenever the settings
/// file changes on disk — a write from the app's own UI or one from the
/// panel alike. An app-side write comes back through the same path as a
/// no-op: the store compares the file's value against the one it already
/// holds.
///
/// Every read and write takes the file to act on: the stores pass their
/// own (tests inject a scratch file, production passes the app's real
/// one), so no call ever depends on global mutable state.
///
/// Writes are read-modify-write and atomic, mirroring what the panel's
/// `/admin/web/app-settings` route and the CLI do to the same file. A
/// file that exists but cannot be read is left untouched: recovery of an
/// unreadable settings file belongs to the app's load path
/// (`MTPLXSettingsStore.loadWithRecovery`), and a preference write must
/// never destroy a file it cannot parse.
public enum SettingsPreferences {
    /// The settings file these keys live in by default: the app's real
    /// one, with the environment/argument overrides it honours.
    public static var settingsURL: URL { MTPLXSettingsStore.defaultSettingsURL() }

    // MARK: Reading

    /// A string preference; nil when absent, unreadable or wrong-typed.
    public static func readCode(_ key: String, from url: URL? = nil) -> String? {
        readObject(from: url ?? settingsURL)[key] as? String
    }

    /// A boolean preference; nil when absent, unreadable or wrong-typed.
    public static func readFlag(_ key: String, from url: URL? = nil) -> Bool? {
        readObject(from: url ?? settingsURL)[key] as? Bool
    }

    private static func readObject(from url: URL) -> [String: Any] {
        guard let data = try? Data(contentsOf: url),
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return [:] }
        return object
    }

    // MARK: Writing

    /// Read-modify-write one key atomically; `nil` removes it. A file
    /// that exists but cannot be read is left alone (see the type note).
    public static func write(_ key: String, _ value: String?, to url: URL? = nil) {
        mutate(at: url ?? settingsURL) { object in
            if let value {
                object[key] = value
            } else {
                object.removeValue(forKey: key)
            }
        }
    }

    /// Read-modify-write one boolean key atomically; `nil` removes it.
    public static func write(_ key: String, _ value: Bool?, to url: URL? = nil) {
        mutate(at: url ?? settingsURL) { object in
            if let value {
                object[key] = value
            } else {
                object.removeValue(forKey: key)
            }
        }
    }

    private static func mutate(at url: URL, _ change: (inout [String: Any]) -> Void) {
        var object: [String: Any] = [:]
        if FileManager.default.fileExists(atPath: url.path) {
            guard let data = try? Data(contentsOf: url),
                  let parsed = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            else { return }
            object = parsed
        }
        change(&object)
        guard let data = try? JSONSerialization.data(
            withJSONObject: object,
            options: [.prettyPrinted, .sortedKeys]
        ) else { return }
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try? data.write(to: url, options: [.atomic])
    }

    // MARK: Watching

    /// Observers live for as long as the token they were given; each
    /// store removes its token in `deinit`. Both mutable statics are
    /// guarded by `lock`; `nonisolated(unsafe)` documents that the lock,
    /// not the type system, owns the mutual exclusion.
    nonisolated(unsafe) private static var observers: [UUID: () -> Void] = [:]
    private static let lock = NSLock()
    nonisolated(unsafe) private static var eventStream: FSEventStreamRef?

    /// Registers a callback fired (on the main thread) whenever the
    /// default settings file changes on disk. Returns the token to pass
    /// to `removeObserver`. The watch covers the production file only:
    /// a store constructed with a scratch file (tests) reads it directly
    /// and does not need the watcher.
    @discardableResult
    public static func observe(_ callback: @escaping () -> Void) -> UUID {
        let token = UUID()
        lock.lock()
        observers[token] = callback
        lock.unlock()
        startWatcherIfNeeded()
        return token
    }

    public static func removeObserver(_ token: UUID) {
        lock.lock()
        observers.removeValue(forKey: token)
        lock.unlock()
    }

    /// The folder watch runs on. Atomic writes replace the file by
    /// rename, which a watch on the file itself would miss; the folder
    /// sees every replacement, and the callback filters the paths.
    private static func startWatcherIfNeeded() {
        lock.lock()
        guard eventStream == nil else {
            lock.unlock()
            return
        }
        lock.unlock()
        let folder = settingsURL.deletingLastPathComponent().path
        guard let stream = FSEventStreamCreate(
            kCFAllocatorDefault,
            fileChangedCallback,
            nil,
            [folder] as NSArray,
            FSEventStreamEventId(kFSEventStreamEventIdSinceNow),
            0.15,
            FSEventStreamCreateFlags(
                kFSEventStreamCreateFlagNoDefer | kFSEventStreamCreateFlagUseCFTypes
            )
        ) else { return }
        lock.lock()
        eventStream = stream
        lock.unlock()
        // The stream delivers on its own queue; the callback hops the
        // observers back to the main thread. (The run-loop schedule API
        // is deprecated since macOS 13.)
        FSEventStreamSetDispatchQueue(stream, DispatchQueue(label: "mtplx.settings-preferences.watch"))
        FSEventStreamStart(stream)
    }
}

/// FSEvents delivers a C array of paths; with `kFSEventStreamCreateFlagUseCFTypes`
/// that is a CFArray of CFStrings. Only events touching the settings file
/// itself fire the observers.
private func fileChangedCallback(
    _ streamRef: FSEventStreamRef,
    info: UnsafeMutableRawPointer?,
    numEvents: Int,
    eventPaths: UnsafeMutableRawPointer,
    eventFlags: UnsafePointer<FSEventStreamEventFlags>,
    eventId: UnsafePointer<FSEventStreamEventId>
) {
    guard numEvents > 0 else { return }
    let paths = unsafeBitCast(eventPaths, to: NSArray.self) as? [String] ?? []
    let fileName = SettingsPreferences.settingsURL.lastPathComponent
    guard paths.contains(where: { ($0 as NSString).lastPathComponent == fileName }) else { return }
    DispatchQueue.main.async {
        SettingsPreferences.snapshotObservers().forEach { $0() }
    }
}

extension SettingsPreferences {
    /// The registered callbacks, copied under the lock.
    fileprivate static func snapshotObservers() -> [() -> Void] {
        lock.lock()
        defer { lock.unlock() }
        return Array(observers.values)
    }
}