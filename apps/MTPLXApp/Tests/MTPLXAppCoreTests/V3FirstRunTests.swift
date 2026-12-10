import Foundation
import XCTest
@testable import MTPLXAppCore

/// First run on MTPLX 3: the hardware is read again once the runtime is
/// installed (the V3 badge), Qwen 4 35B-A3B can be picked, and a pack's
/// block drafter arrives with the pack.
final class V3FirstRunTests: XCTestCase {
    private final class Flag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false
        var isSet: Bool {
            lock.lock()
            defer { lock.unlock() }
            return value
        }
        func set() {
            lock.lock()
            value = true
            lock.unlock()
        }
    }

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-v3-first-run-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func fakeCLI(in directory: URL) throws -> URL {
        let url = directory.appendingPathComponent("mtplx")
        try "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo \"mtplx 3.0.0 (3.0.0)\"; fi\nexit 0\n"
            .write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }

    // MARK: V3 badge

    /// A clean Mac has no `mtplx` at the scan step, so the first read knows
    /// the chip and the memory and nothing of the Metal engine. Once the
    /// runtime setup has finished, the engine is asked again and its answer
    /// replaces the first one.
    @MainActor
    func testHardwareIsReadAgainOnceTheRuntimeIsInstalled() async throws {
        let home = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: home) }
        let bin = home.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let engine = try fakeCLI(in: bin)
        let environment = ["HOME": home.path, "PATH": bin.path, "MTPLX_APP_DISABLE_STANDARD_PATHS": "1"]

        let installed = Flag()
        let scans = Flag()
        let inspector = HardwareInspector(processEnvironment: environment) { _, _ in
            // Before the install the CLI cannot answer; the inspector falls back to sysctl.
            guard installed.isSet else { return (1, Data(), Data()) }
            scans.set()
            let payload = """
            {"chip":"Apple M5 Max","apple_silicon_generation":"m5","unified_memory_bytes":68719476736,"gpu_cores":40,
             "native_engine":{"active":true,"api":2,"serves":["qwen4_moe"],"dense_shapes":[]}}
            """
            return (0, Data(payload.utf8), Data())
        }
        // No real installer, fan tool or Homebrew is ever called.
        let setup = RuntimeSetupService(
            processEnvironment: environment,
            appVersion: "3.0.0",
            engineInstaller: { _ in
                installed.set()
                return engine
            },
            fanControlEnsurer: { _, _ in FanControlSetupResult(ok: true, exitCode: 0, message: "Fan control ready") },
            homebrewUpgrader: { engine }
        )
        let orchestrator = OnboardingOrchestrator(hardwareInspector: inspector, runtimeSetup: setup)
        let flagship = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "qwen4-35b-a3b-optimized-quality" })

        orchestrator.detectHardware()
        try await waitUntil { orchestrator.state.hardware != nil }
        let first = try XCTUnwrap(orchestrator.state.hardware)
        XCTAssertFalse(first.nativeEngineActive)
        XCTAssertFalse(first.nativeEngineServes(flagship))
        XCTAssertFalse(scans.isSet)

        orchestrator.startRuntimeSetup()
        try await waitUntil { orchestrator.state.hardware?.nativeEngineActive == true }
        let second = try XCTUnwrap(orchestrator.state.hardware)
        XCTAssertTrue(orchestrator.runtimeSetupComplete)
        XCTAssertTrue(second.nativeEngineServes(flagship))
        XCTAssertEqual(second.gpuCoreCount, 40)
        XCTAssertEqual(second.unifiedMemoryGiB, 64)
        orchestrator.cancelAll()
    }

    @MainActor
    func testAFailedRuntimeSetupLeavesTheFirstScanInPlace() async throws {
        struct InstallError: LocalizedError { var errorDescription: String? { "No Python." } }
        let home = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: home) }
        let environment = ["HOME": home.path, "PATH": home.path, "MTPLX_APP_DISABLE_STANDARD_PATHS": "1"]
        let scans = Flag()
        let inspector = HardwareInspector(processEnvironment: environment) { _, _ in
            scans.set()
            return (1, Data(), Data())
        }
        let setup = RuntimeSetupService(
            processEnvironment: environment,
            appVersion: "3.0.0",
            engineInstaller: { _ in throw InstallError() },
            fanControlEnsurer: { _, _ in FanControlSetupResult(ok: true, exitCode: 0, message: "Fan control ready") }
        )
        let orchestrator = OnboardingOrchestrator(hardwareInspector: inspector, runtimeSetup: setup)
        orchestrator.detectHardware()
        try await waitUntil { orchestrator.state.hardware != nil }
        let first = orchestrator.state.hardware

        orchestrator.startRuntimeSetup()
        try await waitUntil { orchestrator.runtimeSetupOutcome != nil }
        XCTAssertFalse(orchestrator.runtimeSetupComplete)
        XCTAssertEqual(orchestrator.state.hardware, first)
        // No `mtplx` was ever found, so the inspector never ran the CLI.
        XCTAssertFalse(scans.isSet)
        orchestrator.cancelAll()
    }

    @MainActor
    private func waitUntil(
        _ condition: @MainActor () -> Bool,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async throws {
        for _ in 0..<500 {
            if condition() { return }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTFail("condition not met within 5 s", file: file, line: line)
    }

    // MARK: Qwen 4 35B-A3B picks

    func testQwen4PicksResolveToThePackForTheChip() throws {
        let picks: [(ModelPickChoice, String)] = [
            (.curatedQwen4BareSpeed, "qwen4-35b-a3b-bare-speed"),
            (.curatedQwen4OptimizedSpeed, "qwen4-35b-a3b-optimized-speed"),
            (.curatedQwen4OptimizedQuality, "qwen4-35b-a3b-optimized-quality"),
        ]
        for (generation, suffix) in [("m5", ""), ("m3", ""), ("m2", "-fp16"), ("m1", "-fp16")] {
            for (choice, id) in picks {
                var state = OnboardingFeatureState()
                state.step = .modelPick
                state.hardware = DetectedHardware(
                    chipName: "Apple \(generation.uppercased())",
                    appleSiliconGeneration: generation,
                    unifiedMemoryBytes: 64 * 1_073_741_824
                )
                state.select(choice)
                XCTAssertEqual(state.resolvedModel?.id, id + suffix, generation)
                XCTAssertEqual(state.resolvedRepoID, state.resolvedModel?.hfModelID)
                XCTAssertEqual(state.resolvedModelFamily, "qwen4_moe")
                XCTAssertTrue(state.canAdvance)
                // The engine picks the drafter for this family: no depth sweep at first run.
                XCTAssertFalse(state.supportsTune)
            }
        }
    }

    // MARK: Block drafter with the pack

    private func events(_ lines: [String], destination: URL, state: DownloadProgressJSONState) -> [DownloadEvent] {
        lines.flatMap {
            ModelDownloader.events(fromProgressJSONLine: $0, destination: destination, fallbackTotalBytes: 1_000, state: state)
        }
    }

    /// The bytes and path of each `complete` among `events`.
    private func completions(_ events: [DownloadEvent]) -> [String] {
        events.compactMap {
            if case .complete(let bytes, let path) = $0 { return "\(bytes) \(path)" }
            return nil
        }
    }

    /// `mtplx pull` fetches the pack, then its block drafter into a folder
    /// inside it, then prints `result`. The caller hears `complete` once, at
    /// the end, for the pack's own folder: never for the drafter's, which is
    /// not a model and would read as a broken download.
    func testAPackAndItsDrafterAreOneDownload() throws {
        let pack = URL(fileURLWithPath: "/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed")
        let drafter = pack.appendingPathComponent("block_drafter").path
        let state = DownloadProgressJSONState(displayBaseBytes: 0)

        let packEvents = events([
            #"{"event":"start","path":"\#(pack.path)","size_bytes":0,"total_bytes":1000}"#,
            #"{"event":"progress","path":"\#(pack.path)","size_bytes":1000,"total_bytes":1000,"rate_bps":4096}"#,
            #"{"event":"complete","path":"\#(pack.path)","size_bytes":1000,"total_bytes":1000}"#,
        ], destination: pack, state: state)
        XCTAssertEqual(completions(packEvents), [])
        XCTAssertFalse(state.sawTerminalEvent)
        XCTAssertEqual(state.heldCompletion?.bytes, 1000)
        XCTAssertEqual(state.heldCompletion?.path, pack.path)

        let drafterEvents = events([
            #"{"event":"start","path":"\#(drafter)","repo_id":"owner/drafter","size_bytes":0,"total_bytes":200}"#,
            #"{"event":"progress","path":"\#(drafter)","size_bytes":50,"total_bytes":200,"rate_bps":2048}"#,
            #"{"event":"complete","path":"\#(drafter)","size_bytes":200,"total_bytes":200}"#,
        ], destination: pack, state: state)
        // One line of progress, counted on top of the finished pack.
        XCTAssertEqual(drafterEvents.count, 1)
        guard case .progress(let bytes, let total, _, let eta) = try XCTUnwrap(drafterEvents.first) else {
            return XCTFail("expected progress, got \(drafterEvents)")
        }
        XCTAssertEqual(bytes, 1050)
        XCTAssertEqual(total, 1200)
        XCTAssertEqual(try XCTUnwrap(eta), 150.0 / 2048.0, accuracy: 0.001)
        XCTAssertFalse(state.sawTerminalEvent)

        let end = events(
            [#"{"event":"result","path":"\#(pack.path)","repo_id":"Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"}"#],
            destination: pack, state: state
        )
        XCTAssertEqual(end.count, 1)
        XCTAssertEqual(completions(end), ["1000 \(pack.path)"])
        XCTAssertTrue(state.sawTerminalEvent)
    }

    /// A resumed pack carries a non-zero `displayBaseBytes` for its own bytes,
    /// and the optional drafter phase that follows must NEVER add that resume
    /// base a second time on either `downloaded_bytes` or `size_bytes` lines.
    func testResumedPackDoesNotDoubleCountDisplayBaseBytesDuringDrafterPhase() throws {
        let pack = URL(fileURLWithPath: "/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed")
        let drafter = pack.appendingPathComponent("block_drafter").path
        let state = DownloadProgressJSONState(displayBaseBytes: 400)

        let packEvents = events([
            #"{"event":"resume","path":"\#(pack.path)","downloaded_bytes":0,"total_bytes":1000}"#,
            #"{"event":"progress","path":"\#(pack.path)","downloaded_bytes":600,"total_bytes":1000,"rate_bps":4096}"#,
            #"{"event":"complete","path":"\#(pack.path)","downloaded_bytes":600,"total_bytes":1000}"#,
        ], destination: pack, state: state)
        XCTAssertEqual(completions(packEvents), [])
        XCTAssertEqual(state.heldCompletion?.bytes, 1000)

        let drafterEvents = events([
            #"{"event":"start","path":"\#(drafter)","repo_id":"owner/drafter","size_bytes":0,"total_bytes":200}"#,
            #"{"event":"progress","path":"\#(drafter)","downloaded_bytes":50,"total_bytes":200,"rate_bps":2048}"#,
            #"{"event":"progress","path":"\#(drafter)","size_bytes":120,"total_bytes":200,"rate_bps":2048}"#,
            #"{"event":"complete","path":"\#(drafter)","size_bytes":200,"total_bytes":200}"#,
        ], destination: pack, state: state)
        XCTAssertEqual(drafterEvents.count, 2)
        guard case .progress(let bytes1, let total1, _, let eta1) = drafterEvents[0] else {
            return XCTFail("expected progress, got \(drafterEvents)")
        }
        XCTAssertEqual(bytes1, 1050)
        XCTAssertEqual(total1, 1200)
        XCTAssertEqual(try XCTUnwrap(eta1), 150.0 / 2048.0, accuracy: 0.001)

        guard case .progress(let bytes2, let total2, _, let eta2) = drafterEvents[1] else {
            return XCTFail("expected progress, got \(drafterEvents)")
        }
        XCTAssertEqual(bytes2, 1120)
        XCTAssertEqual(total2, 1200)
        XCTAssertEqual(try XCTUnwrap(eta2), 80.0 / 2048.0, accuracy: 0.001)

        let end = events(
            [#"{"event":"result","path":"\#(pack.path)","repo_id":"Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"}"#],
            destination: pack, state: state
        )
        XCTAssertEqual(completions(end), ["1000 \(pack.path)"])
        XCTAssertTrue(state.sawTerminalEvent)
    }

    /// A pack with no drafter, an update and a drafter install all end the
    /// same way: `complete`, then `result`.
    func testAPackWithoutADrafterCompletesOnItsResult() throws {
        let pack = URL(fileURLWithPath: "/models/pack")
        let state = DownloadProgressJSONState(displayBaseBytes: 0)
        XCTAssertTrue(events([#"{"event":"complete","path":"/models/pack","size_bytes":700}"#], destination: pack, state: state).isEmpty)
        XCTAssertEqual(
            completions(events([#"{"event":"result","ok":true,"path":"/models/pack"}"#], destination: pack, state: state)),
            ["700 /models/pack"]
        )
        // A stated failure after the pack landed is still reported.
        let failing = DownloadProgressJSONState(displayBaseBytes: 0)
        _ = events([#"{"event":"complete","path":"/models/pack","size_bytes":700}"#], destination: pack, state: failing)
        let failed = events([#"{"event":"result","ok":false,"message":"checksum mismatch"}"#], destination: pack, state: failing)
        guard case .failed = try XCTUnwrap(failed.first) else { return XCTFail("expected failed, got \(failed)") }
    }

    /// The engine says which drafters Default mode drafts with; an engine
    /// from before MTPLX 3 says nothing, and its drafters serve S-Mode alone.
    func testOptionalDrafterCarriesTheEnginesDefaultModeFlag() throws {
        let v3 = try JSONDecoder().decode(OptionalDrafterInfo.self, from: Data("""
        {"available": true, "installed": false, "kind": "block_drafter", "repo_id": "owner/drafter",
         "approx_bytes": 790333844, "target_path": "/models/pack/block_drafter", "default_in_lossless": true}
        """.utf8))
        XCTAssertTrue(v3.defaultInLossless)
        XCTAssertEqual(v3.approxBytes, 790_333_844)
        let older = try JSONDecoder().decode(OptionalDrafterInfo.self, from: Data(#"{"available": true, "installed": true}"#.utf8))
        XCTAssertFalse(older.defaultInLossless)
        let roundTrip = try JSONDecoder().decode(OptionalDrafterInfo.self, from: JSONEncoder().encode(v3))
        XCTAssertEqual(roundTrip, v3)
    }

    // MARK: Speculation

    /// Auto sends nothing, so the engine's own default applies (DFlash2 in
    /// Default mode where it qualifies); Native MTP is the opt-in flag.
    func testSpeculationAutoSendsNothingAndNativeMTPIsTheOptIn() {
        XCTAssertEqual(MTPLXSpeculationMode.auto.cliArguments, [])
        XCTAssertEqual(MTPLXSpeculationMode.mtp.cliArguments, ["--speculation", "mtp"])
        XCTAssertEqual(MTPLXSpeculationMode.blockDrafter.cliArguments, ["--speculation", "block-drafter"])
        XCTAssertEqual(MTPLXSpeculationMode.off.cliArguments, ["--speculation", "off"])

        L10n.activate(.english)
        let auto = MTPLXSpeculationMode.auto.help
        for phrase in ["DFlash2, the block drafter", "Default mode", "Qwen 4 35B-A3B", "Inkling 2 Mini", "Apple Silicon", "enough memory", "stay exact", "MTP head"] {
            XCTAssertTrue(auto.contains(phrase), "\(phrase) missing from: \(auto)")
        }
        XCTAssertFalse(auto.contains("M5 or newer"), auto)
        XCTAssertFalse(auto.contains("48 GB"), auto)
        XCTAssertTrue(MTPLXSpeculationMode.mtp.help.contains("even where DFlash2 is the default"))
        XCTAssertTrue(MTPLXSpeculationMode.mtp.help.hasSuffix("Exact."))
        let block = MTPLXSpeculationMode.blockDrafter.help
        XCTAssertTrue(block.contains("every token is still verified against the model's weights"), block)
        XCTAssertFalse(block.contains("Approximate"), block)
        // Translated, in every language the app ships.
        let modes = [MTPLXSpeculationMode.auto, .mtp, .blockDrafter]
        let english = modes.map(\.help)
        for language in AppLanguage.allCases where language != .english {
            L10n.activate(language)
            for (mode, englishHelp) in zip(modes, english) {
                XCTAssertNotEqual(mode.help, englishHelp, "\(language.code): \(mode.rawValue)")
                XCTAssertFalse(mode.help.contains("\u{2014}"), language.code)
            }
            XCTAssertTrue(MTPLXSpeculationMode.auto.help.contains("DFlash2"), language.code)
        }
        L10n.activate(.english)
    }
}
