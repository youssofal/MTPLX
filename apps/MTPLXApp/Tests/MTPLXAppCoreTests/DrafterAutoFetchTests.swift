import XCTest

@testable import MTPLXAppCore

/// A pack already on disk from an older version has no block drafter. The
/// Play that would draft with it fetches it first, and a fetch that cannot
/// finish never stands between the user and a running model. The CLI here is
/// a shell stand-in: nothing reaches the network, the GPU or a real model.
final class DrafterAutoFetchTests: XCTestCase {
    private static let gib: UInt64 = 1 << 30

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
        generation: Int?,
        gib: UInt64,
        row: OptionalDrafterInfo? = nil
    ) -> DrafterAutoFetch.Decision {
        DrafterAutoFetch.decision(
            configuration: configuration,
            chipGeneration: generation,
            memoryBytes: gib * Self.gib,
            checkRow: row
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
    private static let qwen36 = "Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed"

    // MARK: (a) Default mode on an eligible Mac

    func testNanoAutoSkipsTheUnusedDownloadButHonorsExplicitBlocks() throws {
        guard #available(macOS 26.2, *) else { return }
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let pack = try makePack("Youssofal--NemoChonk-Nano-95B-A7B-MTPLX-Bare-Speed", in: root)
        let row = OptionalDrafterInfo(available: true, installed: false, defaultInLossless: true)
        for mode in MTPLXComputeMode.allCases {
            let config = configuration(pack, computeMode: mode)
            XCTAssertEqual(decision(config, generation: 5, gib: 128, row: row), .skip(.nativeMTPDefault))
        }
        let pinned = configuration(pack, computeMode: .smodeStandard, speculation: .blockDrafter)
        XCTAssertEqual(decision(pinned, generation: 5, gib: 128),
                       .fetch(pack: pack, drafterFolder: pack.appendingPathComponent("block_drafter", isDirectory: true)))
    }

    func testDefaultModeOnAllAppleSiliconMacsFetchesTheMissingDrafter() async throws {
        // The upgrader this exists for: a 2.13.3 pack on disk, any Apple
        // Silicon Mac meeting the family's memory floor (36 GB for Qwen 4,
        // 32 GB for Inkling), nothing changed in Settings.
        let root = temporaryDirectory()
        let inkling = try makePack(Self.inkling, in: root)
        let qwen4 = try makePack(Self.qwen4, in: root)
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: qwen4.path), Qwen4Family.moe)
        XCTAssertEqual(DrafterAutoFetch.defaultModeMinimumGeneration, 1)
        XCTAssertEqual(DrafterAutoFetch.defaultModeMinimumMemoryBytes, 36 << 30)
        XCTAssertEqual(DrafterAutoFetch.minimumMemoryBytes(forFamily: Qwen4Family.moe), 36 << 30)
        XCTAssertEqual(DrafterAutoFetch.minimumMemoryBytes(forFamily: "inkling2"), 32 << 30)
        XCTAssertEqual(DrafterAutoFetch.minimumMemoryBytes(forFamily: "inkling2_loop"), 32 << 30)
        XCTAssertEqual(DrafterAutoFetch.minimumMemoryBytes(forFamily: "unknown"), 36 << 30)

        // M1 through M5+ all qualify at their family's memory floor.
        for generation in [1, 2, 3, 4, 5, 7] {
            XCTAssertEqual(
                decision(configuration(inkling), generation: generation, gib: 32),
                .fetch(pack: inkling, drafterFolder: inkling.appendingPathComponent("drafter", isDirectory: true)),
                "Inkling M\(generation) 32 GB"
            )
            XCTAssertEqual(
                decision(configuration(qwen4), generation: generation, gib: 36),
                .fetch(pack: qwen4, drafterFolder: qwen4.appendingPathComponent("block_drafter", isDirectory: true)),
                "Qwen 4 M\(generation) 36 GB"
            )
        }

        // The fetch runs the delta command and nothing else, then proceeds.
        let drafterFolder = inkling.appendingPathComponent("drafter", isDirectory: true)
        let (cli, argvLog) = try installingCLI(in: root, drafterFolder: drafterFolder)
        let outcome = await DrafterAutoFetch.fetch(
            pack: inkling,
            drafterFolder: drafterFolder,
            downloader: downloader(cli: cli, home: root)
        )
        XCTAssertEqual(outcome, .installed)
        XCTAssertEqual(argv(argvLog), ["models --install-drafter \(inkling.path) --progress-json"])
        XCTAssertTrue(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: inkling.path))

        // With the drafter in place the next Play checks one folder and
        // starts: no subprocess, no network.
        XCTAssertEqual(decision(configuration(inkling), generation: 1, gib: 32), .skip(.drafterInstalled))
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
        XCTAssertEqual(
            decision(configuration(pack), generation: 5, gib: 48),
            .fetch(pack: pack, drafterFolder: pack.appendingPathComponent("drafter", isDirectory: true))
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

    // MARK: (c) Macs and choices that never fetch in Default mode

    func testSmallerMacsUnknownChipsAndPinnedSpeculationNeverFetch() throws {
        let root = temporaryDirectory()
        let qwen4 = try makePack(Self.qwen4, in: root)
        let inkling = try makePack(Self.inkling, in: root)

        // Qwen 4 below 36 GB skips on any generation (including M1..M5).
        for generation in 1...5 {
            for memory: UInt64 in [16, 24, 32] {
                XCTAssertEqual(
                    decision(configuration(qwen4), generation: generation, gib: memory),
                    .skip(.macBelowDefaultModeFloor),
                    "Qwen 4 M\(generation) \(memory) GB"
                )
            }
        }
        // Inkling below 32 GB skips on any generation (24 GB stays safe on DSpark).
        for generation in 1...5 {
            for memory: UInt64 in [16, 24] {
                XCTAssertEqual(
                    decision(configuration(inkling), generation: generation, gib: memory),
                    .skip(.macBelowDefaultModeFloor),
                    "Inkling M\(generation) \(memory) GB"
                )
            }
        }
        // A chip the app could not name (or generation < 1) is not assumed to qualify.
        XCTAssertEqual(decision(configuration(qwen4), generation: nil, gib: 128), .skip(.macBelowDefaultModeFloor))
        XCTAssertEqual(decision(configuration(qwen4), generation: 0, gib: 128), .skip(.macBelowDefaultModeFloor))

        // Native MTP and Off: the user chose not to draft with it, on any
        // Mac and in either mode.
        for pinned in [MTPLXSpeculationMode.mtp, .off] {
            XCTAssertEqual(
                decision(configuration(qwen4, speculation: pinned), generation: 5, gib: 128),
                .skip(.speculationPinned)
            )
            XCTAssertEqual(
                decision(
                    configuration(qwen4, computeMode: .smodeStandard, speculation: pinned),
                    generation: 5, gib: 128
                ),
                .skip(.speculationPinned)
            )
        }

        // A model with no drafter, and a repo id that is not on this Mac.
        let qwen36 = try makePack(Self.qwen36, in: root)
        XCTAssertEqual(decision(configuration(qwen36), generation: 5, gib: 128), .skip(.noDrafterForModel))
        XCTAssertEqual(
            decision(
                MTPLXAppConfiguration(model: "SomeOrg/Inkling-2-Mini-Custom-Not-Downloaded"),
                generation: 5, gib: 128
            ),
            .skip(.packNotOnDisk)
        )
    }

    // MARK: S-Mode fetches on any Mac

    func testSModeOnQwen38FetchesItsDrafterOnAnyMac() throws {
        // The 27B's drafter serves S-Mode only. With S-Mode switched on and
        // no drafter in the pack, the launch used to run Default mode and
        // say nothing.
        let root = temporaryDirectory()
        let pack = try makePack(Self.qwen38, in: root)
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: pack.path), "qwen3_8")
        let expected = DrafterAutoFetch.Decision.fetch(
            pack: pack,
            drafterFolder: pack.appendingPathComponent("block_drafter", isDirectory: true)
        )

        // An M2 with 36 GB and an M5 with 128 GB alike.
        XCTAssertEqual(decision(configuration(pack, computeMode: .smodeStandard), generation: 2, gib: 36), expected)
        XCTAssertEqual(decision(configuration(pack, computeMode: .smodeStandard), generation: 5, gib: 128), expected)
        // The block drafter picked by name asks for it too.
        XCTAssertEqual(decision(configuration(pack, speculation: .blockDrafter), generation: 2, gib: 36), expected)

        // Default mode never fetches it, even on the fastest Mac: Default
        // mode does not draft with this one.
        XCTAssertEqual(decision(configuration(pack), generation: 5, gib: 128), .skip(.sModeOnlyDrafter))

        // S-Mode on a small or older Mac fetches the Default-mode drafters
        // as well: S-Mode drafts with them everywhere.
        let qwen4 = try makePack(Self.qwen4, in: root)
        XCTAssertEqual(
            decision(configuration(qwen4, computeMode: .smodeStandard), generation: 3, gib: 36),
            .fetch(pack: qwen4, drafterFolder: qwen4.appendingPathComponent("block_drafter", isDirectory: true))
        )
    }

    // MARK: The last update check, when there is one

    func testACachedCheckRowWinsOverTheFamilyTable() throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.inkling, in: root)
        func row(available: Bool = true, installed: Bool = false, defaultMode: Bool = true, target: String? = nil) -> OptionalDrafterInfo {
            OptionalDrafterInfo(
                available: available,
                installed: installed,
                targetPath: target,
                defaultInLossless: defaultMode
            )
        }
        // Already usable from the shared cache: nothing to fetch.
        XCTAssertEqual(
            decision(configuration(pack), generation: 5, gib: 48, row: row(installed: true)),
            .skip(.drafterInstalled)
        )
        // The engine says this pack has no drafter.
        XCTAssertEqual(
            decision(configuration(pack), generation: 5, gib: 48, row: row(available: false)),
            .skip(.noDrafterForModel)
        )
        // The engine says Default mode does not draft with it.
        XCTAssertEqual(
            decision(configuration(pack), generation: 5, gib: 48, row: row(defaultMode: false)),
            .skip(.sModeOnlyDrafter)
        )
        // The folder the engine names is the one watched.
        let target = pack.appendingPathComponent("somewhere-else", isDirectory: true)
        XCTAssertEqual(
            decision(configuration(pack), generation: 5, gib: 48, row: row(target: target.path)),
            .fetch(pack: pack, drafterFolder: target)
        )
        // A family this build does not know still fetches when the engine
        // says a drafter is published and S-Mode is on.
        let unknown = try makePack("SomeOrg--Future-Model-MTPLX", in: root)
        XCTAssertEqual(decision(configuration(unknown, computeMode: .smodeStandard), generation: 5, gib: 48), .skip(.noDrafterForModel))
        guard case .fetch = decision(
            configuration(unknown, computeMode: .smodeStandard),
            generation: 5, gib: 48, row: row(defaultMode: false)
        ) else {
            return XCTFail("a published drafter the engine reports must be fetched for S-Mode")
        }
    }

    // MARK: The store, as Play runs it

    @MainActor
    private func makeStore(pack: URL, cli: URL, root: URL) -> MTPLXBackendStore {
        MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader(cli: cli, home: root),
            modelUpdateChecker: { [] }
        )
    }

    @MainActor
    func testPlayFetchesTheDrafterOnceAndGoesOn() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.inkling, in: root)
        let (cli, argvLog) = try installingCLI(
            in: root,
            drafterFolder: pack.appendingPathComponent("drafter", isDirectory: true)
        )
        let store = makeStore(pack: pack, cli: cli, root: root)
        XCTAssertFalse(store.configuredModelHasLocalDrafter)
        let phaseBefore = store.startupPhase

        let outcome = await store.installDrafterIfLaunchUsesIt(
            configuration: store.configuration,
            chipGeneration: 5,
            memoryBytes: 48 * Self.gib
        )

        XCTAssertEqual(outcome, .installed)
        XCTAssertEqual(argv(argvLog).count, 1)
        XCTAssertTrue(store.configuredModelHasLocalDrafter, "the launch that follows sees the drafter")
        XCTAssertEqual(store.startupPhase, phaseBefore, "the phase is handed back for the launch")

        // Every later Play: the drafter is there, nothing runs.
        let again = await store.installDrafterIfLaunchUsesIt(
            configuration: store.configuration,
            chipGeneration: 5,
            memoryBytes: 48 * Self.gib
        )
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
        let store = makeStore(pack: pack, cli: cli, root: root)

        let first = await store.installDrafterIfLaunchUsesIt(
            configuration: store.configuration,
            chipGeneration: 5,
            memoryBytes: 64 * Self.gib
        )
        guard case .failedOpen = first else {
            return XCTFail("an offline fetch must fail open, got \(String(describing: first))")
        }
        XCTAssertFalse(store.configuredModelHasLocalDrafter)
        XCTAssertNotEqual(store.startupPhase, .installingDrafter)

        // The next Play in this app run does not pay for it again.
        let second = await store.installDrafterIfLaunchUsesIt(
            configuration: store.configuration,
            chipGeneration: 5,
            memoryBytes: 64 * Self.gib
        )
        XCTAssertNil(second)
        XCTAssertEqual(argv(argvLog).count, 1, "one attempt per pack per app run")
    }

    @MainActor
    func testPlayOnAnIneligibleMacRunsNothing() async throws {
        let root = temporaryDirectory()
        let pack = try makePack(Self.qwen4, in: root)
        let (cli, argvLog) = try installingCLI(
            in: root,
            drafterFolder: pack.appendingPathComponent("block_drafter", isDirectory: true)
        )
        let store = makeStore(pack: pack, cli: cli, root: root)

        // Unknown chip, Qwen 4 on 32 GB (below 36 GB floor), and Native MTP picked.
        let unknownChip = await store.installDrafterIfLaunchUsesIt(
            configuration: store.configuration, chipGeneration: nil, memoryBytes: 128 * Self.gib
        )
        let small = await store.installDrafterIfLaunchUsesIt(
            configuration: store.configuration, chipGeneration: 4, memoryBytes: 32 * Self.gib
        )
        let pinned = await store.installDrafterIfLaunchUsesIt(
            configuration: configuration(pack, speculation: .mtp), chipGeneration: 5, memoryBytes: 128 * Self.gib
        )
        XCTAssertNil(unknownChip)
        XCTAssertNil(small)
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
            decision(configuration(pack), generation: 5, gib: 64),
            .fetch(pack: pack, drafterFolder: drafterDir)
        )
        XCTAssertEqual(
            decision(configuration(pack), generation: 5, gib: 64, row: staleInstalledRow),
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
            decision(configuration(pack), generation: 5, gib: 64, row: staleInstalledRow),
            .skip(.drafterInstalled)
        )
    }

    func testCorruptDrafterWeightHeaderIsNotTreatedAsInstalledByDecisionOrFetch() async throws {
        let root = temporaryDirectory()
        let qwen4 = try makePack(Self.qwen4, in: root)
        let qwen38 = try makePack(Self.qwen38, in: root)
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
        // Play decision must fetch ahead of daemon startup with negative row, stale positive row, or no row.
        XCTAssertEqual(decision(configuration(qwen4), generation: 5, gib: 64), .fetch(pack: qwen4, drafterFolder: qwen4Drafter))
        XCTAssertEqual(decision(configuration(qwen4), generation: 5, gib: 64, row: negativeRow), .fetch(pack: qwen4, drafterFolder: qwen4Drafter))
        XCTAssertEqual(decision(configuration(qwen4), generation: 5, gib: 64, row: stalePositiveRow), .fetch(pack: qwen4, drafterFolder: qwen4Drafter))

        // Qwen3.8 27B S-Mode also fetches when the local drafter header is corrupt.
        let qwen38Drafter = qwen38.appendingPathComponent("block_drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: qwen38Drafter, withIntermediateDirectories: true)
        try Data(#"{"model_type":"dflash2"}"#.utf8).write(to: qwen38Drafter.appendingPathComponent("config.json"))
        try corruptHeader.write(to: qwen38Drafter.appendingPathComponent("model.safetensors"))
        XCTAssertEqual(
            decision(configuration(qwen38, computeMode: .smodeStandard), generation: 5, gib: 64),
            .fetch(pack: qwen38, drafterFolder: qwen38Drafter)
        )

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
            decision(configuration(qwen4), generation: 5, gib: 64, row: stalePositiveRow),
            .skip(.drafterInstalled)
        )
    }
}
