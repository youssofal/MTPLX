import Foundation
import XCTest

@testable import MTPLXAppCore

/// W1-UI core contract tests:
/// - S-Mode gating across all 38 official catalog packs (15 supported, 23 unsupported)
/// - Local drafter auto-detection (`block_drafter/` and `drafter/`)
/// - `SModeRuntimeHealth.namesBlockDrafter` matching `dflash2*` wire strings
/// - Additive `OverdriveHealth` fields, `636 MHz` P3 bar floor, and CLTM vs paused states
/// - `NgramTableMemoryHint.tableGigabytes == 12.80` with default `--ngram-table` kept at `auto`
final class W1UISModeAndOverdriveCoreTests: XCTestCase {
    private var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-w1ui-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: scratch)
    }

    // MARK: - S-Mode eligibility across all 38 official catalog models

    func testOfficialCatalogHas15SupportedAnd23UnsupportedSModeModels() {
        let catalog = MTPLXModelOption.officialCatalog
        XCTAssertEqual(catalog.count, 38, "expected 38 official catalog packs")

        let supported = catalog.filter { MTPLXComputeMode.isSModeSupported(forFamily: $0.modelFamily) }
        let unsupported = catalog.filter { !MTPLXComputeMode.isSModeSupported(forFamily: $0.modelFamily) }

        XCTAssertEqual(supported.count, 15, "6 qwen4_moe + 3 qwen4_exp + 6 inkling2")
        XCTAssertEqual(unsupported.count, 23, "23 unsupported official packs")
        XCTAssertEqual(
            Set(supported.map(\.modelFamily)),
            [Qwen4Family.moe, Qwen4Family.flashNext, "inkling2"]
        )

        for option in catalog {
            let expected = option.modelFamily == Qwen4Family.moe
                || option.modelFamily == Qwen4Family.flashNext
                || option.modelFamily == "inkling2"
            XCTAssertEqual(
                MTPLXComputeMode.isSModeSupported(forFamily: option.modelFamily),
                expected,
                "\(option.id) (\(option.modelFamily))"
            )
            let expectedBlockDrafter = option.modelFamily == Qwen4Family.moe
                || option.modelFamily == "inkling2"
            XCTAssertEqual(
                MTPLXComputeMode.isBlockDrafterSupported(forFamily: option.modelFamily),
                expectedBlockDrafter,
                "\(option.id) block drafter (\(option.modelFamily))"
            )
        }

        // Explicitly spot-check founder-named models.
        for id in [
            "qwen36-35b-a3b-optimized-speed",
            "qwen36-35b-a3b-optimized-speed-fp16",
            "qwen36-35b-a3b-optimized-balance",
            "qwen36-35b-a3b-optimized-balance-fp16",
            "qwen38-27b-optimized-speed",
            "bonsai-2-27b-optimized-speed",
            "qwen35-9b-optimized-speed",
            "gemma4-optimized-speed",
            "laguna-s21-oq4e",
        ] {
            let opt = catalog.first { $0.id == id }
            XCTAssertNotNil(opt, "missing catalog id \(id)")
            XCTAssertFalse(
                MTPLXComputeMode.isSModeSupported(forFamily: opt!.modelFamily),
                "\(id) must not advertise S-Mode"
            )
        }

        for id in [
            "qwen4-35b-a3b-bare-speed",
            "qwen4-35b-a3b-optimized-speed",
            "qwen4-35b-a3b-optimized-quality",
            "qwen4-35b-a3b-bare-speed-fp16",
            "qwen4-35b-a3b-optimized-speed-fp16",
            "qwen4-35b-a3b-optimized-quality-fp16",
            "flash-next-bare-speed",
            "flash-next-optimized-speed",
            "flash-next-optimized-quality",
            "inkling2-mini-bare-speed",
            "inkling2-mini-optimized-speed-fp16",
        ] {
            let opt = catalog.first { $0.id == id }
            XCTAssertNotNil(opt, "missing catalog id \(id)")
            XCTAssertTrue(
                MTPLXComputeMode.isSModeSupported(forFamily: opt!.modelFamily),
                "\(id) must support S-Mode"
            )
        }
    }

    func testLocalAndOptionalDrafterFlagsEnableSModeAndIgnoreEmptyStubs() throws {
        XCTAssertTrue(MTPLXComputeMode.isSModeSupported(forFamily: "qwen3_6", hasLocalDrafter: true))
        XCTAssertTrue(MTPLXComputeMode.isSModeSupported(forFamily: "qwen3_6", hasOptionalDrafter: true))
        XCTAssertTrue(MTPLXComputeMode.isSModeSupported(forFamily: "inkling2_loop"))
        XCTAssertFalse(MTPLXComputeMode.isSModeSupported(forFamily: "qwen4"))

        // Custom folder without drafter -> false.
        let emptyPack = scratch.appendingPathComponent("custom-qwen36", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyPack, withIntermediateDirectories: true)
        XCTAssertFalse(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: emptyPack.path))

        // Zero-byte safetensors stub -> still false.
        let stubDir = emptyPack.appendingPathComponent("block_drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: stubDir, withIntermediateDirectories: true)
        let stubFile = stubDir.appendingPathComponent("model.safetensors")
        try Data().write(to: stubFile)
        XCTAssertFalse(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: emptyPack.path))

        // Non-empty safetensors weight file -> true.
        try Data([0x01, 0x02, 0x03]).write(to: stubFile)
        XCTAssertTrue(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: emptyPack.path))

        // `drafter/` subdir works too.
        let altPack = scratch.appendingPathComponent("custom-alt", isDirectory: true)
        let altDir = altPack.appendingPathComponent("drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: altDir, withIntermediateDirectories: true)
        try Data([0x42]).write(to: altDir.appendingPathComponent("weights.safetensors"))
        XCTAssertTrue(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: altPack.path))
    }

    func testEffectiveComputeModeClampsUnsupportedWithoutErasingSavedChoice() throws {
        var config = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            computeMode: MTPLXComputeMode.smodeStandard.rawValue,
            modelControlsMode: "advanced",
            speculationMode: "block-drafter"
        )
        XCTAssertEqual(config.effectiveComputeMode(modelFamily: "qwen3_6"), .lossless)
        XCTAssertEqual(config.effectiveComputeMode(modelFamily: Qwen4Family.moe), .smodeStandard)
        XCTAssertEqual(config.effectiveSpeculationMode(modelFamily: "qwen3_6"), .auto)
        XCTAssertEqual(config.effectiveSpeculationMode(modelFamily: Qwen4Family.moe), .blockDrafter)
        XCTAssertEqual(config.computeMode, "smode_std", "saved preference stays intact")

        let builder = MTPLXCommandBuilder(environment: [:])
        let qwen36Cmd = try builder.buildServeCommand(configuration: config)
        XCTAssertFalse(qwen36Cmd.arguments.contains("--s-mode"))
        XCTAssertFalse(qwen36Cmd.arguments.contains("block-drafter"))

        config.model = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        let qwen4Cmd = try builder.buildServeCommand(configuration: config)
        XCTAssertTrue(qwen4Cmd.arguments.contains("--s-mode"))
        XCTAssertEqual(MTPLXCommandBuilder.flagValue("--speculation", in: qwen4Cmd.arguments), "block-drafter")
    }

    @MainActor
    func testBackendStoreNeverEnablesSModeForUnsupportedModel() async throws {
        let settingsURL = scratch.appendingPathComponent("settings.json")
        let initial = MTPLXAppConfiguration(
            model: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            computeMode: MTPLXComputeMode.lossless.rawValue
        )
        let store = MTPLXSettingsStore(settingsURL: settingsURL)
        try store.save(initial)
        let backend = MTPLXBackendStore(configuration: initial, settingsStore: store)

        XCTAssertFalse(backend.isSModeSupportedForConfiguredModel)
        XCTAssertEqual(backend.activeComputeMode, .lossless)

        try await backend.setComputeMode(.smodeStandard)
        XCTAssertEqual(backend.configuration.computeMode, MTPLXComputeMode.lossless.rawValue)
        XCTAssertEqual(backend.activeComputeMode, .lossless)
    }

    @MainActor
    func testFlashNextSModeEmitsFlagSkipsDrafterAutoFetchAndStaysActiveWithoutBlockDrafter() async throws {
        let flashNextModels = [
            "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
            "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
        ]
        let builder = MTPLXCommandBuilder(environment: [:])

        for model in flashNextModels {
            XCTAssertEqual(MTPLXModelOption.modelFamily(for: model), Qwen4Family.flashNext, model)
            XCTAssertTrue(MTPLXComputeMode.isSModeSupported(forFamily: Qwen4Family.flashNext))
            XCTAssertFalse(MTPLXComputeMode.isBlockDrafterSupported(forFamily: Qwen4Family.flashNext))

            let config = MTPLXAppConfiguration(
                executablePath: "/usr/bin/env",
                model: model,
                computeMode: MTPLXComputeMode.smodeStandard.rawValue,
                modelControlsMode: "advanced",
                speculationMode: "block-drafter"
            )
            XCTAssertEqual(config.effectiveComputeMode(modelFamily: Qwen4Family.flashNext), .smodeStandard)
            XCTAssertEqual(
                config.effectiveSpeculationMode(modelFamily: Qwen4Family.flashNext),
                .auto,
                "Flash-Next has no block drafter and must drop saved block-drafter override to auto"
            )

            for target in [LaunchTarget.chat, .pi, .openCode, .hermes, .claudeCode, .codex] {
                let cmd = try builder.buildServeCommand(configuration: config, target: target)
                XCTAssertTrue(cmd.arguments.contains("--s-mode"), "\(model) \(target)")
                XCTAssertFalse(cmd.arguments.contains("block-drafter"), "\(model) \(target)")
            }

            XCTAssertEqual(
                DrafterAutoFetch.decision(
                    configuration: config,
                    chipGeneration: 5,
                    memoryBytes: 512 << 30
                ),
                .skip(.noDrafterForModel),
                "\(model) must never trigger DrafterAutoFetch in S-Mode"
            )
        }

        // Local Flash-Next pack on disk also skips DrafterAutoFetch in S-Mode.
        let localPack = scratch.appendingPathComponent("Qwen3.8-Flash-Next-MTPLX-Bare-Speed", isDirectory: true)
        try FileManager.default.createDirectory(at: localPack, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen4_exp"}"#.utf8)
            .write(to: localPack.appendingPathComponent("config.json"))
        let localConfig = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: localPack.path,
            computeMode: MTPLXComputeMode.smodeStandard.rawValue
        )
        XCTAssertEqual(
            DrafterAutoFetch.decision(
                configuration: localConfig,
                chipGeneration: 5,
                memoryBytes: 512 << 30
            ),
            .skip(.noDrafterForModel)
        )

        // Store persistence and live /health activeComputeMode with MTP (blockDrafterActive == false).
        let settingsURL = scratch.appendingPathComponent("flash-next-settings.json")
        let initial = MTPLXAppConfiguration(
            model: flashNextModels[0],
            computeMode: MTPLXComputeMode.lossless.rawValue
        )
        let store = MTPLXSettingsStore(settingsURL: settingsURL)
        try store.save(initial)
        let backend = MTPLXBackendStore(configuration: initial, settingsStore: store)

        XCTAssertTrue(backend.isSModeSupportedForConfiguredModel)
        XCTAssertEqual(backend.activeComputeMode, .lossless)

        try await backend.setComputeMode(.smodeStandard)
        XCTAssertEqual(backend.configuration.computeMode, MTPLXComputeMode.smodeStandard.rawValue)
        XCTAssertEqual(backend.activeComputeMode, .smodeStandard)

        let liveHealthJSON = Data("""
        {
          "ok": true,
          "model": "mtplx-flash-next-bare-speed",
          "model_path": "\(localPack.path)",
          "generation_mode": "mtp",
          "load_mtp": true,
          "mtp_enabled": true,
          "depth": 3,
          "profile": {},
          "context_window": 262144,
          "active_requests": 0,
          "reasoning_parser": "qwen3",
          "compute_mode": "smode_std",
          "smode_runtime": {
            "mode": "smode_std",
            "speculation_active": "mtp",
            "attention_quant_active": "hc-q8",
            "kv_quant_active": "qsa_int8",
            "ngram_table_active": "ssd"
          }
        }
        """.utf8)
        let liveHealth = try JSONDecoder().decode(HealthPayload.self, from: liveHealthJSON)
        XCTAssertEqual(liveHealth.effectiveSModeRuntime?.blockDrafterActive, false)
        backend.setDaemonStateForTesting(.running)
        backend.setHealthForTesting(liveHealth)
        XCTAssertEqual(backend.activeComputeMode, .smodeStandard)
    }

    // MARK: - Block drafter HUD name matching (`dflash2*`)

    func testNamesBlockDrafterMatchesAllDFlash2VariantsAndRejectsMTP() {
        for raw in [
            "block-drafter",
            "block_drafter",
            "dflash2",
            "dflash2-block-draft",
            "dflash2_block_draft",
            "dflash2-tree-verify",
            "dflash2_tree_verify",
            "DFLASH2_M16",
            "  dflash2-block-draft \n",
        ] {
            XCTAssertTrue(SModeRuntimeHealth.namesBlockDrafter(raw), raw)
        }
        for raw in ["mtp", "ar", "off", "auto", "ngram", "", "   "] {
            XCTAssertFalse(SModeRuntimeHealth.namesBlockDrafter(raw), raw)
        }
        XCTAssertFalse(SModeRuntimeHealth.namesBlockDrafter(nil))
    }

    func testSModeRuntimeDecodesSupportFlagsLeniently() throws {
        let json = Data("""
        {
          "mode": "lossless",
          "smode_supported": false,
          "smode_unavailable_reason": "no_block_drafter",
          "speculation_active": "dflash2_block_draft",
          "block_size": 8
        }
        """.utf8)
        let runtime = try JSONDecoder().decode(SModeRuntimeHealth.self, from: json)
        XCTAssertEqual(runtime.smodeSupported, false)
        XCTAssertEqual(runtime.smodeUnavailableReason, "no_block_drafter")
        XCTAssertTrue(runtime.blockDrafterActive)
        XCTAssertEqual(runtime.blockSize, 8)
    }

    // MARK: - Overdrive additive contract & 636 MHz P3 scaling

    func testOverdriveHealthDecodesDualTempCLTMAndMinMHzAlias() throws {
        let json = Data("""
        {
          "mode": "max",
          "gpu_freq_mhz": 658,
          "max_freq_mhz": 1620,
          "mid_freq_mhz": 1278,
          "floor_freq_mhz": 636,
          "cltm_floor_freq_mhz": 636,
          "min_freq_mhz": 338,
          "gpu_temp_avg_c": 73.08,
          "soc_hotspot_temp_c": 86.0,
          "soc_hotspot_sensor": "TCMb",
          "gpu_power_w": 7.16,
          "live_powermode": 2,
          "powermode_paused_by_guard": false,
          "apple_cltm": true,
          "gpu_cltm_clamped_pct": 94.0,
          "gpu_cltm_pstate": "P3 \u{00B7} 636 MHz",
          "thermal_guard_state": "cltm_clamped",
          "recovery_countdown_s": 14.5
        }
        """.utf8)
        let od = try JSONDecoder().decode(OverdriveHealth.self, from: json)
        XCTAssertEqual(od.gpuTempAvgC, 73.08)
        XCTAssertEqual(od.socHotspotTempC, 86.0)
        XCTAssertEqual(od.socHotspotSensor, "TCMb")
        XCTAssertEqual(od.gpuPowerW, 7.16)
        XCTAssertEqual(od.livePowermode, 2)
        XCTAssertEqual(od.powermodePausedByGuard, false)
        XCTAssertEqual(od.appleCltm, true)
        XCTAssertEqual(od.gpuCltmClampedPct, 94.0)
        XCTAssertEqual(od.gpuCltmPState, "P3 \u{00B7} 636 MHz")
        XCTAssertEqual(od.cltmFloorFreqMHz, 636)
        XCTAssertEqual(od.minFreqMHz, 338)
        XCTAssertEqual(od.recoveryRemainingS, 14.5)
        XCTAssertFalse(od.isHighPowerPausedByGuard)
        XCTAssertTrue(od.isAppleCLTMClamped(thermalPressureLevel: "heavy"))
        XCTAssertTrue(od.isHighPowerActiveDuringCLTM)
        XCTAssertEqual(od.guardLevel, .steppedDown)
        XCTAssertEqual(
            try XCTUnwrap(od.clockFraction),
            (658.0 - 636.0) / (1620.0 - 636.0),
            accuracy: 1e-9
        )

        // Verify `min_mhz` alias also decodes cleanly.
        let aliasJSON = Data("""
        {"mode": "max", "gpu_freq_mhz": 658, "max_freq_mhz": 1620, "min_mhz": 600}
        """.utf8)
        let alias = try JSONDecoder().decode(OverdriveHealth.self, from: aliasJSON)
        XCTAssertEqual(alias.minFreqMHz, 600)
        XCTAssertEqual(
            try XCTUnwrap(alias.clockFraction),
            (658.0 - 600.0) / (1620.0 - 600.0),
            accuracy: 1e-9
        )

        // Verify `thermal_throttling_source: "apple_cltm"` (W1-OD wire key) activates CLTM state.
        let srcJSON = Data("""
        {
          "mode": "max",
          "thermal_guard_state": "active",
          "thermal_throttling_source": "apple_cltm",
          "powermode_paused_by_guard": false,
          "high_power_mode_active": true
        }
        """.utf8)
        let srcOD = try JSONDecoder().decode(OverdriveHealth.self, from: srcJSON)
        XCTAssertEqual(srcOD.thermalThrottlingSource, "apple_cltm")
        XCTAssertTrue(srcOD.isAppleCLTMClamped(thermalPressureLevel: nil))
        XCTAssertTrue(srcOD.isHighPowerActiveDuringCLTM)

        // Verify `active` guard state maps to `.nominal`.
        XCTAssertEqual(OverdriveHealth(thermalGuardState: "active").guardLevel, .nominal)
    }

    func testNgramDefaultIsSsdAndLegacyAutoMigratesOnce() throws {
        let cfg = MTPLXAppConfiguration()
        XCTAssertEqual(cfg.ngramTableMode, MTPLXNgramTableMode.ssd.rawValue)
        XCTAssertEqual(MTPLXNgramTableMode.ssd.cliArguments, [])
        XCTAssertEqual(MTPLXNgramTableMode.auto.cliArguments, ["--ngram-table", "auto"])
        XCTAssertEqual(MTPLXNgramTableMode.gpu.cliArguments, ["--ngram-table", "gpu"])
        XCTAssertEqual(NgramTableMemoryHint.tableGigabytes, 12.80, accuracy: 1e-9)

        // Legacy settings.json saved `"ngram_table_mode": "auto"` without the
        // one-shot migration flag -> moves once to `"ssd"`.
        let legacyAuto = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: Data(#"{"ngram_table_mode":"auto"}"#.utf8)
        )
        XCTAssertEqual(legacyAuto.ngramTableMode, MTPLXNgramTableMode.ssd.rawValue)
        XCTAssertTrue(legacyAuto.ngramTableDefaultMigrated)

        // Deliberate `"auto"` saved AFTER migration sticks across reloads.
        let explicitAuto = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: Data(#"{"ngram_table_mode":"auto","ngram_table_default_migrated":true}"#.utf8)
        )
        XCTAssertEqual(explicitAuto.ngramTableMode, MTPLXNgramTableMode.auto.rawValue)
        XCTAssertTrue(explicitAuto.ngramTableDefaultMigrated)

        // A new install has no legacy default: the Auto its user picks in the
        // first session survives the save and the next launch's load.
        var fresh = MTPLXAppConfiguration()
        fresh.ngramTableMode = MTPLXNgramTableMode.auto.rawValue
        let reloaded = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: JSONEncoder().encode(fresh)
        )
        XCTAssertEqual(reloaded.ngramTableMode, MTPLXNgramTableMode.auto.rawValue)

        // Legacy `"gpu"` (explicit RAM pin) survives untouched.
        let legacyGPU = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: Data(#"{"ngram_table_mode":"gpu"}"#.utf8)
        )
        XCTAssertEqual(legacyGPU.ngramTableMode, MTPLXNgramTableMode.gpu.rawValue)
        XCTAssertTrue(legacyGPU.ngramTableDefaultMigrated)

        // Health placement ignores "off" and "auto" instead of misreporting Storage.
        let offRT = try JSONDecoder().decode(
            SModeRuntimeHealth.self,
            from: Data(#"{"mode":"lossless","ngram_table_active":"off"}"#.utf8)
        )
        XCTAssertNil(offRT.ngramTablePlacement)
        let autoRT = try JSONDecoder().decode(
            SModeRuntimeHealth.self,
            from: Data(#"{"mode":"lossless","ngram_table_active":"auto"}"#.utf8)
        )
        XCTAssertNil(autoRT.ngramTablePlacement)
        let gpuRT = try JSONDecoder().decode(
            SModeRuntimeHealth.self,
            from: Data(#"{"mode":"smode_std","ngram_table_active":"gpu"}"#.utf8)
        )
        XCTAssertEqual(gpuRT.ngramTablePlacement, .gpu)
        let ssdRT = try JSONDecoder().decode(
            SModeRuntimeHealth.self,
            from: Data(#"{"mode":"smode_std","ngram_table_active":"ssd"}"#.utf8)
        )
        XCTAssertEqual(ssdRT.ngramTablePlacement, .ssd)
    }

    func testHasLocalBlockDrafterFollowsSymlinkedHFBlobs() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-drafter-sym-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let blobs = root.appendingPathComponent("blobs", isDirectory: true)
        let snapshot = root.appendingPathComponent("snapshot", isDirectory: true)
        let pack = root.appendingPathComponent("pack", isDirectory: true)
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)

        // Extensionless content-hash blob, matching HF hub layout.
        let blob = blobs.appendingPathComponent("50dd263ecee4e8e8ec26c1a7c3d3b963")
        try Data([1, 2, 3, 4]).write(to: blob)
        let linkedWeights = snapshot.appendingPathComponent("model.safetensors")
        try FileManager.default.createSymbolicLink(at: linkedWeights, withDestinationURL: blob)
        let drafterLink = pack.appendingPathComponent("block_drafter")
        try FileManager.default.createSymbolicLink(at: drafterLink, withDestinationURL: snapshot)

        XCTAssertTrue(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: pack.path))

        // Empty blob target returns false.
        let emptyBlob = blobs.appendingPathComponent("emptyblob")
        try Data().write(to: emptyBlob)
        try FileManager.default.removeItem(at: linkedWeights)
        try FileManager.default.createSymbolicLink(at: linkedWeights, withDestinationURL: emptyBlob)
        XCTAssertFalse(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: pack.path))

        // Broken symlink returns false.
        try FileManager.default.removeItem(at: emptyBlob)
        XCTAssertFalse(MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: pack.path))
    }
}
