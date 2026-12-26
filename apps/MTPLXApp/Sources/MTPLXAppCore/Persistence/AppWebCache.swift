import Foundation

/// macOS keeps what a web session sends and receives in a cache on disk. For this app that was
/// whole chats, still there after they were deleted (#802), so it keeps no such cache.
public enum AppWebCache {
    /// Call before the app makes its first session: a session takes the cache it finds.
    public static func keepNothing() {
        URLCache.shared = URLCache(memoryCapacity: 0, diskCapacity: 0)
    }

    /// Deletes what versions before 3.2 stored.
    public static func deleteLeftovers(in folder: URL? = folderOfThisApp) {
        for name in ["Cache.db", "Cache.db-wal", "Cache.db-shm", "fsCachedData"] {
            if let file = folder?.appendingPathComponent(name) { try? FileManager.default.removeItem(at: file) }
        }
    }

    public static var folderOfThisApp: URL? {
        guard let name = Bundle.main.bundleIdentifier else { return nil }
        return FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent(name, isDirectory: true)
    }
}
