import XCTest

@testable import MTPLXAppCore

/// Model folders on an external drive (night 4, D5 follow-up): the two past
/// failures of this feature, proven not to come back through the shared
/// `model_dir` / `model_dirs` setting.
///
/// #466: the wizard measured free space on the home volume while downloads
/// went to an external drive. #573: a pack the user picked from another
/// folder was swapped for a fresh download on the next start. Scratch
/// folders and a `/Volumes` name that is never mounted stand in for the
/// drive; no real drive, model or server is touched.
final class ModelDriveNotConnectedTests: XCTestCase {
    private var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-drive-\(UUID().uuidString.lowercased())", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: scratch)
    }

    private var unplugged: String { "/Volumes/mtplx-test-unplugged-\(UUID().uuidString)" }

    /// #466 through the shared setting: `mtplx folders downloads` (or the
    /// app's "Use for Downloads") writes `model_dir`; every free-space read
    /// and the downloader's own default then use that folder, not the home
    /// volume.
    func testTheSharedDownloadFolderIsTheStoreThatIsMeasured() throws {
        let home = scratch.appendingPathComponent("home", isDirectory: true)
        let ssd = scratch.appendingPathComponent("ssd/models", isDirectory: true)
        try FileManager.default.createDirectory(at: ssd, withIntermediateDirectories: true)
        let config = home.appendingPathComponent(".mtplx/config.toml")
        try SharedModelFolders.write(
            primary: ssd.path, additional: [], to: config, environment: ["HOME": home.path]
        )
        let env = ["HOME": home.path]
        XCTAssertEqual(ModelDownloader.defaultCacheRoot(env: env).path, ssd.path)
        XCTAssertEqual(
            ModelStoreVolume.measurementURL(for: ModelDownloader.defaultCacheRoot(env: env)).path,
            ssd.resolvingSymlinksInPath().path
        )
        XCTAssertGreaterThan(ModelStoreVolume.freeGiB(env: env), 0)
        // MTPLX_MODEL_DIR still wins, and without the setting the default
        // is ~/.mtplx/models as before.
        XCTAssertEqual(
            ModelDownloader.defaultCacheRoot(env: ["HOME": home.path, "MTPLX_MODEL_DIR": "/tmp/x"]).path,
            "/tmp/x"
        )
        let bare = scratch.appendingPathComponent("bare", isDirectory: true)
        XCTAssertEqual(
            ModelDownloader.defaultCacheRoot(env: ["HOME": bare.path]).path,
            bare.appendingPathComponent(".mtplx/models").path
        )
    }

    /// A download folder on a drive that is unplugged has no free space for
    /// MTPLX: walking up from /Volumes/<drive> must not measure the startup
    /// disk instead.
    func testAnUnpluggedDownloadFolderHasNoFreeSpace() {
        XCTAssertEqual(ModelStoreVolume.freeGiB(forStore: URL(fileURLWithPath: unplugged + "/models")), 0)
        XCTAssertGreaterThan(ModelStoreVolume.freeGiB(forStore: scratch), 0)
    }

    /// #573's shape in the app: the selected pack lives on an unplugged
    /// drive. Start says which drive to plug in; it neither launches nor
    /// offers to download the pack again onto this Mac.
    @MainActor
    func testStartWithThePacksDriveUnpluggedSaysSoAndNeverDownloads() async throws {
        let daemon = try ReconnectFakeDaemon.make()
        var configuration = daemon.configuration(fanMode: .default)
        let drive = unplugged
        configuration.model = drive + "/models/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed"
        let store = daemon.makeStore(configuration: configuration, fans: FanCallRecorder())
        addTeardownBlock { @MainActor in await store.stopDaemon() }

        let message = try XCTUnwrap(store.modelDriveNotConnectedMessage(for: configuration))
        XCTAssertTrue(message.contains((drive as NSString).lastPathComponent), message)

        await store.startDaemon()

        XCTAssertNil(store.pendingModelDownload, "a pack on an unplugged drive is never downloaded again")
        XCTAssertEqual(store.startupPhase, .failed(message))
        XCTAssertEqual(store.daemonState, .degraded(message))
        XCTAssertNil(store.health, "nothing was launched")

        // A plain path that is simply missing, or a repo id, is not this case.
        var missing = configuration
        missing.model = scratch.appendingPathComponent("gone/Youssofal--X").path
        XCTAssertNil(store.modelDriveNotConnectedMessage(for: missing))
        missing.model = "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
        XCTAssertNil(store.modelDriveNotConnectedMessage(for: missing))
    }

    /// #573's shape through the shared folders: a pack the user keeps in a
    /// folder named in `model_dirs` is found there by the app on every
    /// start (the app adopts the shared list), so it is never queued for a
    /// download into the primary folder.
    func testAPackInASharedFolderIsFoundNotDownloaded() throws {
        let ssd = scratch.appendingPathComponent("ssd", isDirectory: true)
        let pack = ssd.appendingPathComponent("Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed", isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        let settings = scratch.appendingPathComponent("settings.json")
        let shared = scratch.appendingPathComponent("config.toml")
        try SharedModelFolders.write(
            primary: scratch.appendingPathComponent("primary").path,
            additional: [ssd.path],
            to: shared,
            environment: ["HOME": scratch.path]
        )
        let loaded = try MTPLXSettingsStore(settingsURL: settings, modelFolderSharing: .at(shared)).load()
        XCTAssertEqual(loaded.additionalModelDirectories, [ssd.path])
        XCTAssertTrue(
            loaded.modelLibrary.candidatePaths(for: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed")
                .map { ModelLibrary.canonicalURL(for: $0).path }
                .contains(ModelLibrary.canonicalURL(for: pack.path).path),
            "the shared folder is searched for the picked pack"
        )
    }
}
