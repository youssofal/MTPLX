import Foundation

/// The volume that will actually hold downloaded models.
///
/// The wizard, the download step and Forge measured free space on the home
/// volume. A user who keeps `~/.mtplx/models` on an external drive (a symlink,
/// or `MTPLX_MODEL_DIR`) was refused with "insufficient space" while that
/// drive had hundreds of gigabytes free (#466). Measure the models
/// directory's own volume instead: resolve symlinks and, while the directory
/// does not exist yet (a first launch has no `~/.mtplx`), the nearest existing
/// ancestor - which is the home volume exactly when nothing is redirected.
public enum ModelStoreVolume {
    /// The existing, symlink-resolved location whose volume is measured for
    /// `root`. Nothing is created on disk.
    public static func measurementURL(
        for root: URL,
        fileManager: FileManager = .default
    ) -> URL {
        var url = root.standardizedFileURL
        while !fileManager.fileExists(atPath: url.path) {
            let parent = url.deletingLastPathComponent()
            if parent.path == url.path { break }
            url = parent
        }
        return url.resolvingSymlinksInPath()
    }

    /// Whether `path` lies on a drive other than the Mac's own SSD, links
    /// followed. Can wait for a drive that sleeps.
    public static func isExternal(_ path: String) -> Bool {
        let values = try? measurementURL(for: URL(fileURLWithPath: path)).resourceValues(forKeys: [.volumeIsInternalKey])
        return values?.volumeIsInternal == false
    }

    /// Free space, in GiB, on the volume that holds the model store. Zero
    /// when that store is on a drive that is not plugged in: walking up from
    /// `/Volumes/<drive>` would otherwise measure the startup disk, which no
    /// download can reach.
    public static func freeGiB(
        env: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default
    ) -> Double {
        freeGiB(forStore: ModelDownloader.defaultCacheRoot(env: env), fileManager: fileManager)
    }

    /// Free space, in GiB, for downloads into `root` (the wizard, the
    /// download step and Forge all ask through here).
    public static func freeGiB(forStore root: URL, fileManager: FileManager = .default) -> Double {
        if case .notConnected = SharedModelFolders.availability(of: root.path) {
            return 0
        }
        return freeGiB(at: measurementURL(for: root, fileManager: fileManager))
    }

    static func freeGiB(at url: URL) -> Double {
        let values = try? url.resourceValues(
            forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey]
        )
        return freeGiB(
            withWhatCanBeCleared: values?.volumeAvailableCapacityForImportantUsage,
            plain: values?.volumeAvailableCapacity
        )
    }

    /// macOS counts what it could clear by itself for the startup disk only.
    /// For any other drive that figure is 0 with hundreds of gigabytes free.
    static func freeGiB(withWhatCanBeCleared important: Int64?, plain: Int?) -> Double {
        Double(max(important ?? 0, Int64(plain ?? 0))) / 1_073_741_824.0
    }
}
