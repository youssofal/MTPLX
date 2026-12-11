import XCTest

@testable import MTPLXAppCore

/// Sparkle-for-models (2.9.0): the app surfaces `mtplx models --check`
/// verdicts and drives one-click delta updates through the ordinary pull
/// pipeline. These tests pin the CLI JSON contract and the store plumbing.
final class ModelUpdateServiceTests: XCTestCase {
    private actor Counter {
        private(set) var value = 0
        func increment() { value += 1 }
    }

    func testModelUpdatePayloadDecodesCLIJSON() throws {
        let json = #"""
        {"cache_dir": "/x", "engine_version": "2.9.0", "updates_available": 1,
         "models": [{"repo_id": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
           "path": "/x/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed",
           "state": "update-available", "local_revision": "aaa",
           "remote_revision": "bbb", "source": "manifest",
           "note": "Quantized MTP head: smaller and faster",
           "min_engine_version": "2.7.0", "update_bytes": 451270880,
           "changed_files": ["mtp.safetensors", "config.json"]}]}
        """#
        let payload = try JSONDecoder().decode(
            ModelUpdateCheckPayload.self,
            from: Data(json.utf8)
        )
        XCTAssertEqual(payload.updatesAvailable, 1)
        let row = try XCTUnwrap(payload.models.first)
        XCTAssertTrue(row.isUpdateAvailable)
        XCTAssertFalse(row.requiresEngineUpdate)
        XCTAssertEqual(row.shortName, "Qwen3.8-27B-MTPLX-Optimized-Speed")
        XCTAssertEqual(row.updateBytes, 451_270_880)
        XCTAssertEqual(row.changedFiles, ["mtp.safetensors", "config.json"])
    }

    func testEngineGateStateDecodes() throws {
        let json = #"""
        {"models": [{"repo_id": "a/b", "path": null,
          "state": "engine-update-required", "local_revision": null,
          "remote_revision": "ccc", "source": "manifest", "note": null,
          "min_engine_version": "9.9.9", "update_bytes": null,
          "changed_files": []}]}
        """#
        let payload = try JSONDecoder().decode(
            ModelUpdateCheckPayload.self,
            from: Data(json.utf8)
        )
        let row = try XCTUnwrap(payload.models.first)
        XCTAssertTrue(row.requiresEngineUpdate)
        XCTAssertFalse(row.isUpdateAvailable)
        XCTAssertEqual(row.minEngineVersion, "9.9.9")
    }

    func testDuplicateRepositoriesKeepInstalledPathIdentity() {
        let first = ModelUpdateInfo(
            repoID: "owner/pack",
            path: "/models/one/owner--pack",
            state: "current"
        )
        let second = ModelUpdateInfo(
            repoID: "owner/pack",
            path: "/models/two/owner--pack",
            state: "current"
        )

        XCTAssertNotEqual(first.id, second.id)
    }

    func testDiscoveryOnlyUpdateIsNotActionable() {
        let row = ModelUpdateInfo(
            repoID: "owner/pack",
            path: "/archive/owner--pack",
            state: "update-available",
            root: "/archive",
            rootIndex: 1,
            isPrimary: false
        )

        XCTAssertTrue(row.isUpdateAvailable)
        XCTAssertFalse(row.canUpdateInPlace)
    }

    @MainActor
    func testDiscoveryOnlyUpdateIsExcludedFromAvailableActions() async {
        let row = ModelUpdateInfo(
            repoID: "owner/pack",
            path: "/archive/owner--pack",
            state: "update-available",
            root: "/archive",
            rootIndex: 1,
            isPrimary: false
        )
        let store = MTPLXBackendStore(modelUpdateChecker: { [row] })

        await store.refreshModelUpdates(force: true)

        XCTAssertEqual(store.modelUpdates, [row])
        XCTAssertTrue(store.availableModelPackUpdates.isEmpty)
    }

    @MainActor
    func testRefreshModelUpdatesPublishesAndThrottles() async {
        let calls = Counter()
        let row = ModelUpdateInfo(
            repoID: "Youssofal/Pack",
            state: "update-available",
            updateBytes: 42
        )
        let store = MTPLXBackendStore(
            modelUpdateChecker: {
                await calls.increment()
                return [row]
            }
        )
        await store.refreshModelUpdates()
        XCTAssertEqual(store.modelUpdates, [row])
        XCTAssertEqual(store.availableModelPackUpdates, [row])

        // Within the 6 h window a plain refresh is a no-op.
        await store.refreshModelUpdates()
        let afterThrottle = await calls.value
        XCTAssertEqual(afterThrottle, 1)

        await store.refreshModelUpdates(force: true)
        let afterForce = await calls.value
        XCTAssertEqual(afterForce, 2)
    }

    /// A pack that finishes downloading is not in the last check's rows.
    /// The 6 h throttle once held those rows, so a fresh install showed no
    /// drafter or update action until it ran out: the picker had been
    /// opened (and the check made) before the download.
    @MainActor
    func testAFinishedModelDownloadLetsTheNextLookCheckAgain() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-update-service-tests-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let pack = root.appendingPathComponent("Example--Qwen3.6-Downloaded", isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        for (name, contents) in [
            ("config.json", #"{"arch_id":"qwen3_next"}"#), ("tokenizer.json", "{}"), ("mtplx_runtime.json", "{}"),
        ] {
            try contents.write(to: pack.appendingPathComponent(name), atomically: true, encoding: .utf8)
        }
        let minimalSafetensors = Data([2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d])
        try minimalSafetensors.write(to: pack.appendingPathComponent("mtp.safetensors"))
        try minimalSafetensors.write(to: pack.appendingPathComponent("model.safetensors"))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: pack.path))

        let calls = Counter()
        let installed = ModelUpdateInfo(repoID: "Example/Qwen3.6-Downloaded", path: pack.path, state: "current")
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/Other"),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelUpdateChecker: {
                await calls.increment()
                // The check answers from disk: nothing before the download.
                return await calls.value == 1 ? [] : [installed]
            }
        )
        // The picker is opened before the download: an empty list is cached.
        await store.refreshModelUpdates()
        await store.refreshModelUpdates()
        let beforeDownload = await calls.value
        XCTAssertEqual(beforeDownload, 1)
        XCTAssertEqual(store.modelUpdates, [])

        await store.handleModelDownloadEvent(
            .complete(bytesOnDisk: 10, path: pack.path),
            request: PendingModelDownload(
                repoID: "Example/Qwen3.6-Downloaded",
                displayName: "Qwen 3.6 Downloaded",
                shortName: "Qwen Downloaded",
                target: .chat,
                launchAction: .restart,
                totalBytes: 10,
                destinationPath: pack.path
            )
        )

        // The picker is opened again, well inside the 6 hours.
        await store.refreshModelUpdates()
        let afterDownload = await calls.value
        XCTAssertEqual(afterDownload, 2)
        XCTAssertEqual(store.modelUpdates, [installed])
        store.cancelPendingModelTune()
    }

    @MainActor
    func testRefreshFailureKeepsPriorRowsAndStaysQuiet() async {
        struct Boom: Error {}
        let store = MTPLXBackendStore(
            modelUpdateChecker: { throw Boom() }
        )
        await store.refreshModelUpdates()
        XCTAssertEqual(store.modelUpdates, [])
        XCTAssertNil(store.modelPackUpdatingRepoID)
    }

    func testUpdateStreamInvokesModelsUpdateNotPull() {
        // The 2.9.0 Update button shelled plain `pull`, which reuses
        // fresh-looking legacy caches and silently no-ops on exactly the
        // packs an update targets. Updates must go through models --update.
        XCTAssertEqual(
            ModelDownloader.streamArguments(repo: "owner/pack", update: true),
            ["models", "--update", "owner/pack", "--progress-json"]
        )
        XCTAssertEqual(
            ModelDownloader.streamArguments(repo: "owner/pack", update: false),
            ["pull", "owner/pack", "--progress-json"]
        )
        XCTAssertEqual(
            ModelDownloader.streamArguments(
                repo: "owner/pack",
                update: true,
                destinationPath: "/models/legacy-pack"
            ),
            [
                "models", "--update", "owner/pack", "--progress-json",
                "--installed-path", "/models/legacy-pack",
            ]
        )
    }
}
