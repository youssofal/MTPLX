import XCTest

@testable import MTPLXAppCore

/// A pack already on disk from an older version has no block drafter. The
/// Play that would draft with it fetches it first, and a fetch that cannot
/// finish never stands between the user and a running model. The CLI here is
/// a shell stand-in: nothing reaches the network, the GPU or a real model.
final class DrafterAutoFetchTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    private func temporaryDirectory() -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-drafter-fetch-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// A pack folder as an older version left it: weights, no drafter.
    private func makePack(_ name: String, in root: URL) throws -> URL {
        let pack = root.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: pack.appendingPathComponent("config.json"))
        try Data(repeating: 7, count: 2048).write(to: pack.appendingPathComponent("model.safetensors"))
        return pack
    }

    private func makeCLI(in root: URL, body: String) throws -> (cli: URL, argvLog: URL) {
        let argvLog = root.appendingPathComponent("argv.log")
        let cli = root.appendingPathComponent("cli-\(UUID().uuidString)/mtplx")
        try FileManager.default.createDirectory(
            at: cli.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try """
        #!/bin/sh
        printf '%s\\n' "$*" >> '\(argvLog.path)'
        \(body)
        """.write(to: cli, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: cli.path)
        return (cli, argvLog)
    }

    private func validMinimalSafetensors() throws -> Data {
        let header: [String: Any] = [
            "draft.weight": [
                "dtype": "BF16",
                "shape": [2, 2],
                "data_offsets": [0, 8],
            ],
        ]
        let headerBytes = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var lengthLE = UInt64(headerBytes.count).littleEndian
        var out = Data(bytes: &lengthLE, count: MemoryLayout<UInt64>.size)
        out.append(headerBytes)
        out.append(Data(repeating: 0x2a, count: 8))
        return out
    }

    /// A CLI that does what `--install-drafter` does: the drafter lands in
    /// the pack's own folder.
    private func installingCLI(in root: URL, drafterFolder: URL) throws -> (cli: URL, argvLog: URL) {
        let validWeights = root.appendingPathComponent("valid-drafter-\(UUID().uuidString).safetensors")
        try validMinimalSafetensors().write(to: validWeights)
        return try makeCLI(in: root, body: """
        echo '{"event":"start","total_bytes":1000}'
        /bin/mkdir -p '\(drafterFolder.path)'
        printf '{"model_type":"dflash2"}' > '\(drafterFolder.path)/config.json'
        /bin/cp '\(validWeights.path)' '\(drafterFolder.path)/model.safetensors'
        echo '{"event":"complete","size_bytes":1000,"total_bytes":1000}'
        exit 0
        """)
    }

    private func downloader(cli: URL, home: URL) -> ModelDownloader {
        ModelDownloader(
            processEnvironment: [
                "HOME": home.path,
                "PATH": cli.deletingLastPathComponent().path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            ],
            pollInterval: 0.05,
            executableOverride: cli
        )
    }

    private func configuration(
        _ pack: URL,
        computeMode: MTPLXComputeMode = .lossless,
        speculation: MTPLXSpeculationMode = .auto
    ) -> MTPLXAppConfiguration {
        var configuration = MTPLXAppConfiguration(model: pack.path)
        configuration.computeMode = computeMode.rawValue
        configuration.speculationMode = speculation.rawValue
        // An override reaches the launch only in Advanced mode.
        configuration.modelControlsMode = (speculation == .auto
            ? MTPLXModelControlsMode.simple
            : MTPLXModelControlsMode.advanced).rawValue
        return configuration
    }

    private func decision(
        _ configuration: MTPLXAppConfiguration,
        row: OptionalDrafterInfo? = nil
    ) -> DrafterAutoFetch.Decision {
        DrafterAutoFetch.decision(configuration: configuration, checkRow: row)
    }

    /// The engine's answer for a pack whose drafter is not on this Mac.
    private func missing(usedByDefault: Bool = true, in folder: URL? = nil) -> OptionalDrafterInfo {
        OptionalDrafterInfo(
            available: true,
            installed: false,
            targetPath: folder?.path,
            defaultInLossless: usedByDefault
        )
    }

    private func argv(_ log: URL) -> [String] {
        ((try? String(contentsOf: log, encoding: .utf8)) ?? "")
            .split(separator: "\n")
            .map(String.init)
    }

    private static let inkling = "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed"
    private static let qwen4 = "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    private static let qwen38 = "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed"

    // MARK: (a) The engine decides, the app follows

    func testTheAppFollowsTheEnginesAnswerAndNothingElse() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.inkling, in: root)
        let folder = pack.appendingPathComponent("drafter", isDirectory: true)
        let row = missing(in: folder)

        // An untouched launch drafts with it, and it is not here: fetch it.
        XCTAssertEqual(decision(configuration(pack), row: row), .fetch(pack: pack, drafterFolder: folder))
        // The engine says an untouched launch does not use it on this Mac
        // (too little memory, or the model's own heads are faster).
        XCTAssertEqual(
            decision(configuration(pack), row: missing(usedByDefault: false, in: folder)),
            .skip(.leftToTheEngine)
        )
        // No answer yet, or no drafter published: the app does not guess.
        XCTAssertEqual(decision(configuration(pack)), .skip(.leftToTheEngine))
        XCTAssertEqual(
            decision(configuration(pack), row: OptionalDrafterInfo(available: false, installed: false)),
            .skip(.leftToTheEngine)
        )
        // Usable from the shared cache.
        XCTAssertEqual(
            decision(configuration(pack), row: OptionalDrafterInfo(available: true, installed: true, defaultInLossless: true)),
            .skip(.drafterInstalled)
        )
        // A pack that is not on this Mac.
        XCTAssertEqual(
            decision(MTPLXAppConfiguration(model: "SomeOrg/Inkling-2-Mini-Custom-Not-Downloaded"), row: row),
            .skip(.packNotOnDisk)
        )

        // The fetch runs the delta command and nothing else, then proceeds.
        let (cli, argvLog) = try installingCLI(in: root, drafterFolder: folder)
        let outcome = await DrafterAutoFetch.fetch(
            pack: pack,
            drafterFolder: folder,
            downloader: downloader(cli: cli, home: root)
        )
        XCTAssertEqual(outcome, .installed)
        XCTAssertEqual(argv(argvLog), ["models --install-drafter \(pack.path) --progress-json"])
        XCTAssertTrue(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: pack.path))

        // With the drafter in place the next Play checks one folder and
        // starts: no subprocess, no network.
        XCTAssertEqual(decision(configuration(pack), row: row), .skip(.drafterInstalled))
    }

    func testASavedChoiceAlwaysWins() throws {
        let root = temporaryDirectory()
        // Its own heads are faster, so an untouched launch never fetches the
        // 1.84 GB drafter, in either mode.
        let nano = try makePack("Youssofal--NemoChonk-Nano-95B-A7B-MTPLX-Bare-Speed", in: root)
        let folder = nano.appendingPathComponent("block_drafter", isDirectory: true)
        let row = missing(usedByDefault: false, in: folder)
        for mode in MTPLXComputeMode.allCases {
            XCTAssertEqual(decision(configuration(nano, computeMode: mode), row: row), .skip(.leftToTheEngine))
            // Picked by name, it is fetched.
            XCTAssertEqual(
                decision(configuration(nano, computeMode: mode, speculation: .blockDrafter), row: row),
                .fetch(pack: nano, drafterFolder: folder)
            )
        }
        // The model's own heads, or no drafting, picked where the engine
        // would use the block drafter: nothing to fetch.
        let qwen4 = try makePack(Self.qwen4, in: root)
        for pinned in [MTPLXSpeculationMode.mtp, .off] {
            for mode in MTPLXComputeMode.allCases {
                XCTAssertEqual(
                    decision(configuration(qwen4, computeMode: mode, speculation: pinned), row: missing()),
                    .skip(.speculationPinned)
                )
            }
        }
    }

    func testSModeStartsAtOnceAndTheEngineFetches() throws {
        // The 27B drafts with it in S-Mode only. The engine starts on the
        // model's own heads, says so, and fetches while it answers.
        let root = temporaryDirectory()
        let pack = try makePack(Self.qwen38, in: root)
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: pack.path), "qwen3_8")
        XCTAssertEqual(
            decision(configuration(pack, computeMode: .smodeStandard), row: missing(usedByDefault: false)),
            .skip(.leftToTheEngine)
        )
    }

    func testASlowerDrafterIsNeverOfferedAsTheFasterOne() throws {
        func state(_ json: String) throws -> FasterDrafterState? {
            let drafter = try JSONDecoder().decode(OptionalDrafterInfo.self, from: Data(json.utf8))
            let row = ModelUpdateInfo(repoID: "x/y", path: "/packs/y", state: "up-to-date", optionalDrafter: drafter)
            return FasterDrafterState.resolve(check: row, transfer: nil, status: nil)
        }
        XCTAssertNil(try state(#"{"available": true, "default_in_lossless": false, "default_in_s_mode": false}"#))
        XCTAssertNotNil(try state(#"{"available": true, "default_in_lossless": false, "default_in_s_mode": true}"#))
        // An engine that does not say.
        XCTAssertNotNil(try state(#"{"available": true}"#))
    }

    func testTheEnginesNoteIsReadAndAnyOtherShapeIsNothingToSay() throws {
        func note(_ json: String) throws -> String? {
            try JSONDecoder().decode(DrafterHealth.self, from: Data(json.utf8)).note
        }
        XCTAssertEqual(try note(#"{"wanted": "block-drafter", "using": "mtp", "note": "It is downloading now."}"#), "It is downloading now.")
        XCTAssertNil(try note(#"{"wanted": "mtp", "note": null}"#))
        XCTAssertNil(try note(#"{"note": 3}"#))
        XCTAssertNil(try note("[]"))
    }

    // MARK: (b) Offline or an error fails open

    func testAFailedInstallFailsOpenWithTheReason() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.inkling, in: root)
        let (cli, _) = try makeCLI(in: root, body: """
        echo '{"event":"failed","error":"install_drafter_failed","message":"The hub answered 503"}'
        exit 1
        """)
        let outcome = await DrafterAutoFetch.fetch(
            pack: pack,
            drafterFolder: pack.appendingPathComponent("drafter"),
            downloader: downloader(cli: cli, home: root)
        )
        guard case .failedOpen(let reason) = outcome else {
            return XCTFail("a failed install must fail open, got \(outcome)")
        }
        XCTAssertTrue(reason.contains("503"), reason)
        XCTAssertFalse(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: pack.path))
        // Nothing was installed, so the pack still reads as missing its
        // drafter and the engine drafts with the model's own MTP head.
        let folder = pack.appendingPathComponent("drafter", isDirectory: true)
        XCTAssertEqual(
            decision(configuration(pack), row: missing(in: folder)),
            .fetch(pack: pack, drafterFolder: folder)
        )
    }

    func testAnOfflineMacIsNotHeldThroughTheRetries() async throws {
        // Offline: the CLI announces a retry and would keep trying for a
        // long time. The launch must not wait for that.
        let root = temporaryDirectory()
        let pack = try makePack(Self.inkling, in: root)
        let (cli, _) = try makeCLI(in: root, body: """
        echo '{"event":"start","total_bytes":1000}'
        echo '{"event":"retrying","attempt":1,"max_attempts":8,"next_delay_s":30,"reason":"ConnectError"}'
        sleep 30
        echo '{"event":"failed","error":"install_drafter_failed","message":"offline"}'
        exit 1
        """)
        let started = Date()
        let outcome = await DrafterAutoFetch.fetch(
            pack: pack,
            drafterFolder: pack.appendingPathComponent("drafter"),
            downloader: downloader(cli: cli, home: root)
        )
        XCTAssertEqual(outcome, .failedOpen("no connection to the model hub"))
        XCTAssertLessThan(Date().timeIntervalSince(started), 10, "the launch waited on the CLI's retries")
    }

    func testAnInstallThatLeavesNoDrafterFailsOpen() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.inkling, in: root)
        let (cli, _) = try makeCLI(in: root, body: "exit 0")
        let outcome = await DrafterAutoFetch.fetch(
            pack: pack,
            drafterFolder: pack.appendingPathComponent("drafter"),
            downloader: downloader(cli: cli, home: root)
        )
        // It exited clean and installed nothing: still not a drafter.
        guard case .failedOpen = outcome else {
            return XCTFail("an install that leaves no drafter must fail open, got \(outcome)")
        }
    }

    func testStopEndsTheFetch() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.qwen38, in: root)
        let (cli, _) = try makeCLI(in: root, body: """
        echo '{"event":"start","total_bytes":1000}'
        sleep 30
        """)
        let downloader = downloader(cli: cli, home: root)
        let fetch = Task.detached {
            await DrafterAutoFetch.fetch(
                pack: pack,
                drafterFolder: pack.appendingPathComponent("block_drafter"),
                downloader: downloader
            )
        }
        try await Task.sleep(nanoseconds: 400_000_000)
        let started = Date()
        fetch.cancel()
        let outcome = await fetch.value
        guard case .failedOpen = outcome else {
            return XCTFail("a stopped fetch must fail open, got \(outcome)")
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 10)
    }

    // MARK: The store, as Play runs it

    /// A store whose last update check carried the engine's answer for `pack`.
    @MainActor
    private func makeStore(
        pack: URL, cli: URL, root: URL, drafter: OptionalDrafterInfo?
    ) async -> MTPLXBackendStore {
        let row = ModelUpdateInfo(
            repoID: "Youssofal/\(pack.lastPathComponent)",
            path: pack.path,
            state: "up-to-date",
            optionalDrafter: drafter
        )
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader(cli: cli, home: root),
            modelUpdateChecker: { [row] }
        )
        await store.refreshModelUpdates(force: true)
        return store
    }

    @MainActor
    func testPlayFetchesTheDrafterOnceAndGoesOn() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.inkling, in: root)
        let (cli, argvLog) = try installingCLI(
            in: root,
            drafterFolder: pack.appendingPathComponent("drafter", isDirectory: true)
        )
        let store = await makeStore(pack: pack, cli: cli, root: root, drafter: missing())
        XCTAssertFalse(store.configuredModelHasLocalDrafter)
        let phaseBefore = store.startupPhase

        let outcome = await store.installDrafterIfLaunchUsesIt(configuration: store.configuration)

        XCTAssertEqual(outcome, .installed)
        XCTAssertEqual(argv(argvLog).count, 1)
        XCTAssertTrue(store.configuredModelHasLocalDrafter, "the launch that follows sees the drafter")
        XCTAssertEqual(store.startupPhase, phaseBefore, "the phase is handed back for the launch")

        // Every later Play: the drafter is there, nothing runs.
        let again = await store.installDrafterIfLaunchUsesIt(configuration: store.configuration)
        XCTAssertNil(again)
        XCTAssertEqual(argv(argvLog).count, 1)
    }

    @MainActor
    func testAFailedFetchIsTriedOncePerAppRunAndNeverBlocksPlay() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.qwen4, in: root)
        let (cli, argvLog) = try makeCLI(in: root, body: """
        echo '{"event":"failed","error":"install_drafter_failed","message":"offline"}'
        exit 1
        """)
        let store = await makeStore(pack: pack, cli: cli, root: root, drafter: missing())

        let first = await store.installDrafterIfLaunchUsesIt(configuration: store.configuration)
        guard case .failedOpen = first else {
            return XCTFail("an offline fetch must fail open, got \(String(describing: first))")
        }
        XCTAssertFalse(store.configuredModelHasLocalDrafter)
        XCTAssertNotEqual(store.startupPhase, .installingDrafter)

        // The next Play in this app run does not pay for it again.
        let second = await store.installDrafterIfLaunchUsesIt(configuration: store.configuration)
        XCTAssertNil(second)
        XCTAssertEqual(argv(argvLog).count, 1, "one attempt per pack per app run")
    }

    @MainActor
    func testPlayRunsNothingWhenTheEngineDoesNotUseTheDrafter() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.qwen4, in: root)
        let (cli, argvLog) = try installingCLI(
            in: root,
            drafterFolder: pack.appendingPathComponent("block_drafter", isDirectory: true)
        )
        // Not on this Mac, no answer yet, and the model's own heads picked.
        for drafter in [missing(usedByDefault: false), nil] {
            let store = await makeStore(pack: pack, cli: cli, root: root, drafter: drafter)
            let outcome = await store.installDrafterIfLaunchUsesIt(configuration: store.configuration)
            XCTAssertNil(outcome)
        }
        let store = await makeStore(pack: pack, cli: cli, root: root, drafter: missing())
        let pinned = await store.installDrafterIfLaunchUsesIt(configuration: configuration(pack, speculation: .mtp))
        XCTAssertNil(pinned)
        XCTAssertFalse(FileManager.default.fileExists(atPath: argvLog.path), "no CLI may run")
        XCTAssertFalse(store.configuredModelHasLocalDrafter)
    }

    func testCorruptDrafterConfigIsNotTreatedAsInstalledByDecisionOrFetch() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.qwen4, in: root)
        let drafterDir = pack.appendingPathComponent("block_drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: drafterDir, withIntermediateDirectories: true)
        try Data("{malformed".utf8).write(to: drafterDir.appendingPathComponent("config.json"))
        try validMinimalSafetensors().write(to: drafterDir.appendingPathComponent("model.safetensors"))

        // Malformed config.json must not look installed, even with stale check metadata.
        let staleInstalledRow = OptionalDrafterInfo(
            available: true,
            installed: true,
            kind: "block_drafter",
            targetSubdir: "block_drafter",
            targetPath: drafterDir.path,
            defaultInLossless: true
        )
        XCTAssertEqual(
            decision(configuration(pack), row: staleInstalledRow),
            .fetch(pack: pack, drafterFolder: drafterDir)
        )
        XCTAssertFalse(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: pack.path))

        // A CLI that exits 0 while leaving a malformed config.json must fail open, not report installed.
        let (badCLI, _) = try makeCLI(in: root, body: """
        echo '{"event":"complete","size_bytes":20,"total_bytes":20}'
        exit 0
        """)
        let badOutcome = await DrafterAutoFetch.fetch(
            pack: pack,
            drafterFolder: drafterDir,
            downloader: downloader(cli: badCLI, home: root)
        )
        guard case .failedOpen(let reason) = badOutcome else {
            return XCTFail("malformed drafter config.json must not report installed, got \(badOutcome)")
        }
        XCTAssertTrue(reason.contains("config.json"), reason)

        // Repairing config.json + weights via --install-drafter succeeds and is then skipped as installed.
        let (goodCLI, _) = try installingCLI(in: root, drafterFolder: drafterDir)
        let goodOutcome = await DrafterAutoFetch.fetch(
            pack: pack,
            drafterFolder: drafterDir,
            downloader: downloader(cli: goodCLI, home: root)
        )
        XCTAssertEqual(goodOutcome, .installed)
        XCTAssertEqual(
            decision(configuration(pack), row: staleInstalledRow),
            .skip(.drafterInstalled)
        )
    }

    func testCorruptDrafterWeightHeaderIsNotTreatedAsInstalledByDecisionOrFetch() async throws {
        let root = temporaryDirectory()
        let qwen4 = try makePack(Self.qwen4, in: root)
        let validWeights = try validMinimalSafetensors()
        var corruptHeader = Data(repeating: 0x00, count: validWeights.count)
        // Declare an impossible 8-byte little-endian header length larger than the file.
        var badLength = UInt64(validWeights.count * 99).littleEndian
        withUnsafeBytes(of: &badLength) { corruptHeader.replaceSubrange(0..<8, with: $0) }
        XCTAssertEqual(corruptHeader.count, validWeights.count)

        let qwen4Drafter = qwen4.appendingPathComponent("block_drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: qwen4Drafter, withIntermediateDirectories: true)
        try Data(#"{"model_type":"dflash2"}"#.utf8).write(to: qwen4Drafter.appendingPathComponent("config.json"))
        try corruptHeader.write(to: qwen4Drafter.appendingPathComponent("model.safetensors"))

        // Same-size corrupt safetensors header must be flagged as corrupt, never valid.
        XCTAssertFalse(DrafterAutoFetch.hasValidLocalDrafter(atPack: qwen4, repoID: qwen4.path))
        XCTAssertTrue(DrafterAutoFetch.hasCorruptLocalDrafter(atPack: qwen4, repoID: qwen4.path))

        let negativeRow = OptionalDrafterInfo(
            available: true,
            installed: false,
            kind: "block_drafter",
            targetSubdir: "block_drafter",
            targetPath: qwen4Drafter.path,
            defaultInLossless: true
        )
        let stalePositiveRow = OptionalDrafterInfo(
            available: true,
            installed: true,
            kind: "block_drafter",
            targetSubdir: "block_drafter",
            targetPath: qwen4Drafter.path,
            defaultInLossless: true
        )
        // Play must fetch ahead of the engine's start with a negative row and with a stale positive one.
        XCTAssertEqual(decision(configuration(qwen4), row: negativeRow), .fetch(pack: qwen4, drafterFolder: qwen4Drafter))
        XCTAssertEqual(decision(configuration(qwen4), row: stalePositiveRow), .fetch(pack: qwen4, drafterFolder: qwen4Drafter))

        // Auto-fetch completion rejects weights whose safetensors header is still corrupt.
        let (badCLI, _) = try makeCLI(in: root, body: """
        echo '{"event":"complete","size_bytes":20,"total_bytes":20}'
        exit 0
        """)
        let badOutcome = await DrafterAutoFetch.fetch(
            pack: qwen4,
            drafterFolder: qwen4Drafter,
            downloader: downloader(cli: badCLI, home: root)
        )
        guard case .failedOpen(let reason) = badOutcome else {
            return XCTFail("corrupt drafter safetensors header must not report installed, got \(badOutcome)")
        }
        XCTAssertTrue(reason.contains("model.safetensors"), reason)

        // Installing valid safetensors weights succeeds and subsequent Play skips cleanly.
        let (goodCLI, _) = try installingCLI(in: root, drafterFolder: qwen4Drafter)
        let goodOutcome = await DrafterAutoFetch.fetch(
            pack: qwen4,
            drafterFolder: qwen4Drafter,
            downloader: downloader(cli: goodCLI, home: root)
        )
        XCTAssertEqual(goodOutcome, .installed)
        XCTAssertTrue(DrafterAutoFetch.hasValidLocalDrafter(atPack: qwen4, repoID: qwen4.path))
        XCTAssertFalse(DrafterAutoFetch.hasCorruptLocalDrafter(atPack: qwen4, repoID: qwen4.path))
        XCTAssertEqual(
            decision(configuration(qwen4), row: stalePositiveRow),
            .skip(.drafterInstalled)
        )
    }
}
