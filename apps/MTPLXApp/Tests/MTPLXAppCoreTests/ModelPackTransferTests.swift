import XCTest

@testable import MTPLXAppCore

/// Delta transfers into an installed pack: the optional faster drafter
/// (`mtplx models --install-drafter`), and the repair of a pack with
/// required files missing (`repair-needed`, through `models --update`).
/// These pin the CLI contract the app decodes and the argv it sends, and
/// drive the store end to end against a stand-in CLI: no network, no model.
final class ModelPackTransferTests: XCTestCase {
    private static let inklingRepo = "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed"
    private static let drafterBytes: Int64 = 989_975_616

    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    private func temporaryDirectory() -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-pack-transfer-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// A stand-in `mtplx` that records its argv, runs `body`, and exits.
    private func makeCLI(argvLog: URL, body: String) throws -> URL {
        let url = temporaryDirectory().appendingPathComponent("mtplx")
        try """
        #!/bin/sh
        printf '%s\\n' "$*" >> '\(argvLog.path)'
        \(body)
        """.write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }

    private func downloader(cli: URL, home: URL) -> ModelDownloader {
        ModelDownloader(
            processEnvironment: [
                "HOME": home.path,
                "PATH": cli.deletingLastPathComponent().path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            ],
            executableOverride: cli
        )
    }

    private static func inklingRow(pack: URL, installed: Bool = false, isPrimary: Bool = true) -> ModelUpdateInfo {
        ModelUpdateInfo(
            repoID: inklingRepo,
            path: pack.path,
            state: "current",
            isPrimary: isPrimary,
            optionalDrafter: OptionalDrafterInfo(
                available: true,
                installed: installed,
                kind: "dflash2",
                repoID: "incoai/Inkling-2-Mini-DFlash2",
                approxBytes: drafterBytes,
                targetPath: pack.appendingPathComponent("drafter").path
            )
        )
    }

    @MainActor
    private func waitUntilIdle(_ store: MTPLXBackendStore) async throws {
        let deadline = ContinuousClock.now + .seconds(20)
        // The pack is checked after its download, before the transfer has an outcome.
        while store.modelPackUpdatingRepoID != nil || store.modelPackTransfer?.isRunning == true,
              ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertNil(store.modelPackUpdatingRepoID, "the pack transfer did not finish")
    }

    // MARK: CLI contract

    func testCheckRowDecodesRepairAndOptionalDrafter() throws {
        // The shape `mtplx models --check --json` prints, extra keys and all.
        let json = #"""
        {"cache_dir": "/m", "engine_version": "3.0.0", "updates_available": 0,
         "repairs_needed": 1, "automatic_repairs_needed": 1,
         "models": [
          {"repo_id": "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
           "path": "/m/Youssofal--Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
           "state": "repair-needed", "local_revision": "aaa", "remote_revision": "aaa",
           "source": "manifest", "note": null, "min_engine_version": null,
           "update_bytes": 13648, "changed_files": ["ngram.bin"],
           "missing_files": ["ngram.bin"], "wrong_size_files": [],
           "optional_drafter": null, "root": "/m", "root_index": 0, "is_primary": true},
          {"repo_id": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
           "path": "/m/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed",
           "state": "current", "local_revision": "bbb", "remote_revision": "bbb",
           "source": "manifest", "note": null, "min_engine_version": null,
           "update_bytes": null, "changed_files": [],
           "missing_files": [], "wrong_size_files": [],
           "optional_drafter": {"available": true, "installed": false, "kind": "dflash2",
             "repo_id": "incoai/Inkling-2-Mini-DFlash2", "target_subdir": "drafter",
             "approx_bytes": 989975616,
             "install_command": "mtplx models --install-drafter Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
             "target_path": "/m/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed/drafter",
             "config_only": false, "location": null},
           "root": "/m", "root_index": 0, "is_primary": true}]}
        """#
        let rows = try JSONDecoder().decode(ModelUpdateCheckPayload.self, from: Data(json.utf8)).models

        let repair = try XCTUnwrap(rows.first)
        XCTAssertTrue(repair.isRepairNeeded)
        XCTAssertFalse(repair.isUpdateAvailable)
        XCTAssertEqual(repair.repairFiles, ["ngram.bin"])
        XCTAssertEqual(repair.updateBytes, 13_648)
        XCTAssertFalse(repair.isDrafterInstallable, "a family with no drafter offers none")

        let inkling = try XCTUnwrap(rows.last)
        XCTAssertFalse(inkling.isRepairNeeded, "the old Inkling pack needs zero mandatory bytes")
        XCTAssertTrue(inkling.isDrafterInstallable)
        XCTAssertEqual(inkling.optionalDrafter?.approxBytes, Self.drafterBytes)
        XCTAssertEqual(inkling.optionalDrafter?.kind, "dflash2")
        XCTAssertEqual(
            inkling.optionalDrafter?.targetPath,
            "/m/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed/drafter"
        )
    }

    func testRowsFromAnEngineWithoutTheNewFieldsStillDecode() throws {
        // A 2.13 engine prints neither `missing_files` nor `optional_drafter`.
        let json = #"{"models": [{"repo_id": "a/b", "path": "/m/a--b", "state": "current"}]}"#
        let row = try XCTUnwrap(
            JSONDecoder().decode(ModelUpdateCheckPayload.self, from: Data(json.utf8)).models.first
        )
        XCTAssertFalse(row.isRepairNeeded)
        XCTAssertFalse(row.isDrafterInstallable)
        XCTAssertNil(row.optionalDrafter)
    }

    func testDrafterWithNoPublishedRepoIsNotOffered() throws {
        // Qwen4-35B-A3B registers a block drafter with no repo yet.
        let json = #"""
        {"available": false, "installed": false, "kind": "block_drafter", "repo_id": null,
         "target_subdir": "block_drafter", "approx_bytes": null, "config_only": false}
        """#
        let drafter = try JSONDecoder().decode(OptionalDrafterInfo.self, from: Data(json.utf8))
        let row = ModelUpdateInfo(repoID: "a/b", path: "/m/a--b", state: "current", optionalDrafter: drafter)
        XCTAssertFalse(row.isDrafterInstallable)
        XCTAssertNil(FasterDrafterState.resolve(check: row, transfer: nil, status: nil))
    }

    func testDrafterInstallArgvIsTheDeltaCommand() {
        XCTAssertEqual(
            ModelDownloader.drafterInstallArguments(target: "/m/Youssofal--Pack"),
            ["models", "--install-drafter", "/m/Youssofal--Pack", "--progress-json"]
        )
        XCTAssertEqual(
            ModelDownloader.drafterInstallArguments(
                target: "/m/Youssofal--Pack",
                cacheRoot: URL(fileURLWithPath: "/m")
            ),
            ["models", "--install-drafter", "/m/Youssofal--Pack", "--progress-json", "--cache-dir", "/m"]
        )
    }

    /// A model that is a folder on disk has the row of that folder or none.
    /// The lookup once fell back to another copy of the same repo, and
    /// "Download faster drafter" on one folder wrote into the other.
    func testCheckRowLookupNeverAnswersAFolderWithAnotherCopyOfItsRepo() {
        let primary = ModelUpdateInfo(repoID: "Org/Pack", path: "/a/Org--Pack", state: "current", isPrimary: true)
        let archive = ModelUpdateInfo(repoID: "Org/Pack", path: "/b/Org--Pack", state: "current", isPrimary: false)
        let rows = [archive, primary]
        XCTAssertEqual(rows.checkRow(installedPath: "/b/Org--Pack", repoID: "Org/Pack"), archive)
        XCTAssertEqual(rows.checkRow(installedPath: "/a/Org--Pack", repoID: "Org/Pack"), primary)
        XCTAssertNil(rows.checkRow(installedPath: "/elsewhere/Org--Pack", repoID: "Org/Pack"))
        // Only a model known by its repo alone takes the repo's pack, the writable copy first.
        XCTAssertEqual(rows.checkRow(installedPath: nil, repoID: "org/pack"), primary)
        XCTAssertNil(rows.checkRow(installedPath: nil, repoID: "Other/Pack"))

        // Through to the action: the drafter the engine listed for one
        // folder is offered on that folder and on no other copy.
        let listed = URL(fileURLWithPath: "/library/Youssofal--Inkling", isDirectory: true)
        let drafterRows = [Self.inklingRow(pack: listed)]
        XCTAssertEqual(
            drafterRows.checkRow(installedPath: listed.path, repoID: Self.inklingRepo)?.optionalDrafter?.targetPath,
            listed.appendingPathComponent("drafter").path
        )
        XCTAssertNil(drafterRows.checkRow(installedPath: "/elsewhere/Youssofal--Inkling", repoID: Self.inklingRepo))
    }

    // MARK: One state for both surfaces

    func testFasterDrafterStateFollowsTheCheckRowAndTheTransfer() throws {
        let pack = URL(fileURLWithPath: "/m/Youssofal--Inkling")
        let row = Self.inklingRow(pack: pack)

        XCTAssertEqual(
            FasterDrafterState.resolve(check: row, transfer: nil, status: nil),
            .available(size: "990 MB")
        )
        XCTAssertEqual(
            FasterDrafterState.resolve(
                check: row,
                transfer: ModelPackTransfer(packID: row.id, kind: .drafter),
                status: "42% · 12 MB/s"
            ),
            .installing(status: "42% · 12 MB/s")
        )
        XCTAssertEqual(
            FasterDrafterState.resolve(
                check: row,
                transfer: ModelPackTransfer(packID: row.id, kind: .drafter, failure: "It stopped."),
                status: nil
            ),
            .failed(reason: "It stopped.")
        )
        // Another pack's transfer, or this pack's update, is not this drafter's.
        XCTAssertEqual(
            FasterDrafterState.resolve(
                check: row,
                transfer: ModelPackTransfer(packID: "/m/other", kind: .drafter),
                status: "x"
            ),
            .available(size: "990 MB")
        )
        XCTAssertEqual(
            FasterDrafterState.resolve(
                check: row,
                transfer: ModelPackTransfer(packID: row.id, kind: .update),
                status: "x"
            ),
            .available(size: "990 MB")
        )
        XCTAssertEqual(
            FasterDrafterState.resolve(check: Self.inklingRow(pack: pack, installed: true), transfer: nil, status: nil),
            .installed
        )
        // A pack in a folder the app only reads is told how, never hidden.
        let readOnly = try XCTUnwrap(
            FasterDrafterState.resolve(check: Self.inklingRow(pack: pack, isPrimary: false), transfer: nil, status: nil)
        )
        XCTAssertEqual(readOnly, .readOnly(command: "mtplx models --install-drafter '/m/Youssofal--Inkling'"))
    }

    func testTheOfferSaysOnlyTheDrafterIsDownloaded() {
        XCTAssertEqual(FasterDrafterState.actionTitle, "Download faster drafter")
        let withSize = FasterDrafterState.reassurance(size: "990 MB")
        XCTAssertTrue(withSize.contains("only the drafter (990 MB)"), withSize)
        XCTAssertTrue(withSize.contains("not downloaded again"), withSize)
        XCTAssertTrue(FasterDrafterState.reassurance(size: nil).contains("not downloaded again"))
    }

    // MARK: Store, end to end

    @MainActor
    func testInstallingTheDrafterRunsTheDeltaCommandAndShowsItAtOnce() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed", isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        let trunk = pack.appendingPathComponent("model-00001-of-00002.safetensors")
        try Data(repeating: 7, count: 4096).write(to: trunk)
        let drafterFolder = pack.appendingPathComponent("drafter", isDirectory: true)
        let argvLog = root.appendingPathComponent("argv.log")
        // The stand-in does what the CLI does: one dropped connection that
        // it retries by itself, then the drafter lands in the pack.
        let cli = try makeCLI(argvLog: argvLog, body: """
        echo '{"event":"resolving","target":"x"}'
        echo '{"event":"start","total_bytes":1000}'
        echo '{"event":"retrying","attempt":1,"max_attempts":8,"next_delay_s":0.1,"reason":"ReadTimeout","phase":"download","file":"model.safetensors","byte_offset":300,"http_status":null}'
        echo '{"event":"progress","downloaded_bytes":600,"total_bytes":1000,"rate_bps":250000}'
        /bin/mkdir -p '\(drafterFolder.path)'
        printf '{"model_type":"dflash2"}' > '\(drafterFolder.path)/config.json'
        printf '\\002\\000\\000\\000\\000\\000\\000\\000{}' > '\(drafterFolder.path)/model.safetensors'
        echo '{"event":"complete","size_bytes":1000,"total_bytes":1000}'
        echo '{"event":"result","action":"install_drafter","dry_run":false,"trunk_redownload":false}'
        exit 0
        """)
        // The check answers from disk, as `mtplx models --check` does.
        let checker: @Sendable () async throws -> [ModelUpdateInfo] = {
            let installed = FileManager.default.fileExists(
                atPath: drafterFolder.appendingPathComponent("model.safetensors").path
            )
            return [Self.inklingRow(pack: pack, installed: installed)]
        }
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader(cli: cli, home: root),
            modelUpdateChecker: checker
        )
        await store.refreshModelUpdates(force: true)
        let row = try XCTUnwrap(store.modelUpdates.first)
        XCTAssertTrue(row.isDrafterInstallable)

        store.installFasterDrafter(for: row)
        XCTAssertEqual(store.modelPackTransfer, ModelPackTransfer(packID: row.id, kind: .drafter))
        XCTAssertEqual(store.modelPackUpdatingRepoID, Self.inklingRepo, "one transfer runs at a time")

        try await waitUntilIdle(store)

        XCTAssertEqual(
            try String(contentsOf: argvLog, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
            "models --install-drafter \(pack.path) --progress-json --cache-dir \(root.path)"
        )
        XCTAssertNil(store.modelPackTransfer, "a finished install leaves no note behind")
        XCTAssertNil(store.modelPackUpdateStatus)
        let after = try XCTUnwrap(store.modelUpdates.first)
        XCTAssertEqual(after.optionalDrafter?.installed, true)
        XCTAssertFalse(after.isDrafterInstallable, "the button is gone without an app restart")
        XCTAssertEqual(FasterDrafterState.resolve(check: after, transfer: nil, status: nil), .installed)
        XCTAssertEqual(try Data(contentsOf: trunk), Data(repeating: 7, count: 4096), "the trunk is never touched")
        XCTAssertNil(store.modelPackUpdateNeedsRestart, "nothing is serving, so nothing to restart")
    }

    @MainActor
    func testADrafterInstallShowsInstalledEvenWhenTheNextCheckCannotRun() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Youssofal--Inkling", isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        let drafterFolder = pack.appendingPathComponent("drafter", isDirectory: true)
        let cli = try makeCLI(argvLog: root.appendingPathComponent("argv.log"), body: """
        /bin/mkdir -p '\(drafterFolder.path)'
        printf '{"model_type":"dflash2"}' > '\(drafterFolder.path)/config.json'
        printf '\\002\\000\\000\\000\\000\\000\\000\\000{}' > '\(drafterFolder.path)/model.safetensors'
        exit 0
        """)
        let calls = Counter()
        let seed = Self.inklingRow(pack: pack)
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader(cli: cli, home: root),
            modelUpdateChecker: {
                // The first check seeds the row; the one after the install
                // fails, as it would with the network gone.
                if await calls.next() == 1 { return [seed] }
                struct Offline: Error {}
                throw Offline()
            }
        )
        await store.refreshModelUpdates(force: true)

        store.installFasterDrafter(for: seed)
        try await waitUntilIdle(store)

        XCTAssertEqual(store.modelUpdates.first?.optionalDrafter?.installed, true)
    }

    @MainActor
    func testAFailedDrafterInstallKeepsTheReasonAndCanBeTriedAgain() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Youssofal--Inkling", isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        // The CLI retries by itself and only then reports the failure, with
        // a signed address in it as a raw exception would carry.
        let cli = try makeCLI(argvLog: root.appendingPathComponent("argv.log"), body: """
        echo '{"event":"retrying","attempt":1,"max_attempts":8,"next_delay_s":0}'
        echo '{"event":"retrying","attempt":2,"max_attempts":8,"next_delay_s":0}'
        echo '{"event":"failed","error":"install_drafter_failed","message":"The server answered 503 for https://cdn.example/drafter.safetensors?X-Amz-Signature=abc123"}'
        exit 1
        """)
        let row = Self.inklingRow(pack: pack)
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader(cli: cli, home: root),
            modelUpdateChecker: { [row] }
        )
        await store.refreshModelUpdates(force: true)

        store.installFasterDrafter(for: row)
        try await waitUntilIdle(store)

        let transfer = try XCTUnwrap(store.modelPackTransfer)
        XCTAssertFalse(transfer.isRunning)
        let failure = try XCTUnwrap(transfer.failure)
        XCTAssertTrue(failure.contains("automatic retries used: 2"), failure)
        XCTAssertFalse(failure.contains("X-Amz-Signature"), failure)
        XCTAssertFalse(failure.contains("abc123"), failure)
        XCTAssertEqual(
            FasterDrafterState.resolve(check: row, transfer: transfer, status: nil),
            .failed(reason: failure)
        )
        XCTAssertTrue(store.modelUpdates.first?.isDrafterInstallable == true, "a failed install installs nothing")

        // Nothing is running, so the same button starts it again.
        store.installFasterDrafter(for: row)
        XCTAssertEqual(store.modelPackTransfer, ModelPackTransfer(packID: row.id, kind: .drafter))
        try await waitUntilIdle(store)
        store.dismissModelPackTransferFailure()
        XCTAssertNil(store.modelPackTransfer)
    }

    /// Stop holds the transfer as the running one until its CLI has exited.
    /// The CLI is still writing the pack's staging folder on its way out;
    /// the busy state once cleared at the press, and an immediate Try again
    /// put a second writer into that folder beside it.
    @MainActor
    func testStoppingADrafterInstallStaysBusyUntilTheCLIHasExited() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Youssofal--Inkling", isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        let argvLog = root.appendingPathComponent("argv.log")
        let exited = root.appendingPathComponent("exited")
        // A CLI that takes a while to leave once interrupted, as the real
        // one does while it closes its files. It ends by itself in any case.
        let cli = try makeCLI(argvLog: argvLog, body: """
        trap 'exit 130' INT
        trap '/bin/sleep 0.4; : > "\(exited.path)"' EXIT
        echo '{"event":"start","total_bytes":1000}'
        i=0
        while [ $i -lt 100 ]; do /bin/sleep 0.05; i=$((i+1)); done
        """)
        let row = Self.inklingRow(pack: pack)
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader(cli: cli, home: root),
            modelUpdateChecker: { [row] }
        )
        func launches() -> Int {
            ((try? String(contentsOf: argvLog, encoding: .utf8)) ?? "").split(separator: "\n").count
        }
        func waitForLaunch(_ count: Int) async throws {
            let deadline = ContinuousClock.now + .seconds(20)
            while launches() < count, ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(20))
            }
            XCTAssertEqual(launches(), count, "the CLI is running")
        }
        store.installFasterDrafter(for: row)
        try await waitForLaunch(1)

        store.cancelModelPackTransfer()

        // The CLI has not exited: the transfer is still the running one.
        XCTAssertFalse(FileManager.default.fileExists(atPath: exited.path))
        XCTAssertEqual(store.modelPackUpdatingRepoID, Self.inklingRepo)
        XCTAssertEqual(store.modelPackTransfer?.isStopping, true)
        XCTAssertEqual(
            FasterDrafterState.resolve(
                check: row, transfer: store.modelPackTransfer, status: store.modelPackUpdateStatus
            ),
            .stopping
        )
        // Neither a second Stop nor an immediate retry does anything.
        store.cancelModelPackTransfer()
        store.installFasterDrafter(for: row)

        try await waitUntilIdle(store)

        XCTAssertTrue(FileManager.default.fileExists(atPath: exited.path), "idle only once the CLI is gone")
        XCTAssertEqual(launches(), 1, "no second writer was started beside the one on its way out")
        XCTAssertNil(store.modelPackTransfer, "stopping leaves no failure behind")
        XCTAssertNil(store.modelPackUpdateStatus)

        // With the CLI gone the same button starts it again.
        store.installFasterDrafter(for: row)
        XCTAssertEqual(store.modelPackTransfer, ModelPackTransfer(packID: row.id, kind: .drafter))
        try await waitForLaunch(2)
        store.cancelModelPackTransfer()
        try await waitUntilIdle(store)
    }

    @MainActor
    func testRepairFetchesThroughTheDeltaUpdateCommand() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Youssofal--Pack", isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        let argvLog = root.appendingPathComponent("argv.log")
        let cli = try makeCLI(argvLog: argvLog, body: "exit 0")
        let repair = ModelUpdateInfo(
            repoID: "Youssofal/Pack",
            path: pack.path,
            state: "repair-needed",
            updateBytes: 13_648,
            changedFiles: ["ngram.bin"],
            isPrimary: true,
            missingFiles: ["ngram.bin"]
        )
        let readOnlyRepair = ModelUpdateInfo(
            repoID: "Youssofal/Archive",
            path: "/archive/Youssofal--Archive",
            state: "repair-needed",
            isPrimary: false
        )
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader(cli: cli, home: root),
            modelUpdateChecker: { [repair, readOnlyRepair] }
        )
        await store.refreshModelUpdates(force: true)
        XCTAssertEqual(store.repairableModelPacks, [repair], "only the writable folder is repaired in place")
        XCTAssertTrue(store.availableModelPackUpdates.isEmpty, "a repair is not an update")

        store.updateModelPack(readOnlyRepair)
        XCTAssertNil(store.modelPackUpdatingRepoID, "a folder the app only reads is never written to")

        store.updateModelPack(repair)
        XCTAssertEqual(store.modelPackTransfer, ModelPackTransfer(packID: repair.id, kind: .repair))
        try await waitUntilIdle(store)

        XCTAssertEqual(
            try String(contentsOf: argvLog, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
            "models --update Youssofal/Pack --progress-json --installed-path \(pack.path) --cache-dir \(root.path)"
        )
        XCTAssertNil(store.modelPackTransfer)
    }

    @MainActor
    func testAFailedUpdateSaysWhyInsteadOfSilentlyOfferingUpdateAgain() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Youssofal--Pack", isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        let cli = try makeCLI(argvLog: root.appendingPathComponent("argv.log"), body: """
        echo '{"event":"failed","error":"update_failed","message":"The published file list could not be read."}'
        exit 1
        """)
        let update = ModelUpdateInfo(
            repoID: "Youssofal/Pack",
            path: pack.path,
            state: "update-available",
            updateBytes: 1024,
            isPrimary: true
        )
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader(cli: cli, home: root),
            modelUpdateChecker: { [update] }
        )

        store.updateModelPack(update)
        try await waitUntilIdle(store)

        XCTAssertEqual(
            store.modelPackTransfer,
            ModelPackTransfer(
                packID: update.id,
                kind: .update,
                failure: "The published file list could not be read."
            )
        )
    }

    private actor Counter {
        private var value = 0
        func next() -> Int {
            value += 1
            return value
        }
    }
}
