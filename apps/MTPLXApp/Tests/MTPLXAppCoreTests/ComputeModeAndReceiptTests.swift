import Foundation
import XCTest
@testable import MTPLXAppCore

final class ComputeModeAndReceiptTests: XCTestCase {
    func testComputeModeIsDefaultOrSModeAndNormalizesAliases() {
        XCTAssertEqual(MTPLXComputeMode.allCases, [.lossless, .smodeStandard])
        XCTAssertEqual(MTPLXComputeMode.defaultMode, .lossless)

        XCTAssertEqual(MTPLXComputeMode.normalized(nil), .lossless)
        XCTAssertEqual(MTPLXComputeMode.normalized(""), .lossless)
        XCTAssertEqual(MTPLXComputeMode.normalized("off"), .lossless)
        XCTAssertEqual(MTPLXComputeMode.normalized("lossless"), .lossless)
        XCTAssertEqual(MTPLXComputeMode.normalized("unknown_junk"), .lossless)
        XCTAssertFalse(MTPLXComputeMode.lossless.isSMode)
        XCTAssertEqual(MTPLXComputeMode.lossless.cliArguments, [])
        XCTAssertNil(MTPLXComputeMode.lossless.cliFlagDisplay)

        XCTAssertEqual(MTPLXComputeMode.normalized("s-mode"), .smodeStandard)
        XCTAssertEqual(MTPLXComputeMode.normalized("standard"), .smodeStandard)
        XCTAssertEqual(MTPLXComputeMode.normalized("smode_std"), .smodeStandard)
        XCTAssertTrue(MTPLXComputeMode.smodeStandard.isSMode)
        XCTAssertEqual(MTPLXComputeMode.smodeStandard.cliArguments, ["--s-mode"])
        XCTAssertEqual(MTPLXComputeMode.smodeStandard.cliFlagDisplay, "--s-mode")
    }

    func testTheRetiredExtremeTierReadsAsSMode() {
        for stored in ["smode_extreme", "extreme", " SMODE-EXTREME ", "Extreme"] {
            XCTAssertEqual(MTPLXComputeMode.normalized(stored), .smodeStandard, stored)
            XCTAssertTrue(MTPLXComputeMode.namesRetiredExtremeTier(stored), stored)
        }
        for stored in ["smode_std", "lossless", "", "s-mode"] {
            XCTAssertFalse(MTPLXComputeMode.namesRetiredExtremeTier(stored), stored)
        }
        XCTAssertFalse(MTPLXComputeMode.namesRetiredExtremeTier(nil))
        // No mode sends the flag the retired tier used.
        for mode in MTPLXComputeMode.allCases {
            XCTAssertFalse(mode.cliArguments.contains("--s-mode=extreme"))
        }
    }

    func testTheControlIsNamedDefaultAndCarriesTheApprovedWording() {
        L10n.activate(.english)
        XCTAssertEqual(MTPLXComputeMode.lossless.title, "Default")
        XCTAssertEqual(MTPLXComputeMode.smodeStandard.title, "S-Mode")
        XCTAssertEqual(
            MTPLXComputeMode.lossless.explanation,
            "Exact. Every token is verified against the model's weights."
        )
        XCTAssertEqual(
            MTPLXComputeMode.smodeStandard.explanation,
            "Faster decode and prefill. Output can differ slightly from Default."
        )
    }

    func testConfigurationDefaultsToLosslessAndRoundTripsComputeMode() throws {
        let defaults = MTPLXAppConfiguration()
        XCTAssertEqual(defaults.computeMode, "lossless")

        var custom = defaults
        custom.computeMode = MTPLXComputeMode.smodeStandard.rawValue
        let data = try JSONEncoder().encode(custom)
        let decoded = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)
        XCTAssertEqual(decoded.computeMode, "smode_std")

        // Older config JSON without compute_mode fails closed to lossless.
        let legacyJSON = Data("{\"port\": 8000}".utf8)
        let legacy = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: legacyJSON)
        XCTAssertEqual(legacy.computeMode, "lossless")
    }

    func testAStoredExtremeTierMigratesToSModeAndIsWrittenBackAsSMode() throws {
        let stored = Data("{\"compute_mode\": \"smode_extreme\"}".utf8)
        let decoded = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: stored)
        XCTAssertEqual(decoded.computeMode, "smode_std")

        let rewritten = try JSONEncoder().encode(decoded)
        let text = try XCTUnwrap(String(data: rewritten, encoding: .utf8))
        XCTAssertFalse(text.contains("smode_extreme"), "the retired tier must not be written again")
        XCTAssertTrue(text.contains("smode_std"))
    }

    func testCommandBuilderPassesSModeFlagOnlyWhenOptedIn() throws {
        let builder = MTPLXCommandBuilder()
        let base = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        )

        let losslessInvocation = try builder.buildServeCommand(configuration: base)
        XCTAssertFalse(
            losslessInvocation.arguments.contains(where: { $0.hasPrefix("--s-mode") }),
            "Default must never pass --s-mode"
        )

        var std = base
        std.computeMode = MTPLXComputeMode.smodeStandard.rawValue
        let stdInvocation = try builder.buildServeCommand(configuration: std)
        XCTAssertEqual(stdInvocation.arguments.filter { $0.hasPrefix("--s-mode") }, ["--s-mode"])

        // A settings file that still names the retired tier launches S-Mode on supported models.
        let stored = Data(
            "{\"compute_mode\": \"smode_extreme\", \"executable_path\": \"/usr/bin/env\", \"model\": \"Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed\"}".utf8
        )
        let migrated = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: stored)
        let migratedInvocation = try builder.buildServeCommand(configuration: migrated)
        XCTAssertEqual(migratedInvocation.arguments.filter { $0.hasPrefix("--s-mode") }, ["--s-mode"])

        // Flash-Next (`qwen4_exp`) supports native S-Mode kernels without a block drafter.
        var flashNext = base
        flashNext.model = "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"
        let flashNextDefault = try builder.buildServeCommand(configuration: flashNext)
        XCTAssertFalse(
            flashNextDefault.arguments.contains(where: { $0.hasPrefix("--s-mode") }),
            "Default on Flash-Next must never pass --s-mode"
        )
        flashNext.computeMode = MTPLXComputeMode.smodeStandard.rawValue
        let flashNextSMode = try builder.buildServeCommand(configuration: flashNext)
        XCTAssertEqual(flashNextSMode.arguments.filter { $0.hasPrefix("--s-mode") }, ["--s-mode"])

        // Unsupported models never receive --s-mode even when compute_mode is smode_std.
        for unsupported in [
            "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
            "Youssofal/Gemma4-MTPLX-Optimized-Speed",
        ] {
            var cfg = base
            cfg.model = unsupported
            cfg.computeMode = MTPLXComputeMode.smodeStandard.rawValue
            let inv = try builder.buildServeCommand(configuration: cfg)
            XCTAssertFalse(
                inv.arguments.contains(where: { $0.hasPrefix("--s-mode") }),
                "\(unsupported) must not receive --s-mode"
            )
        }
    }

    func testHealthPayloadDecodesC6RuntimeReceiptAndEnergyUnavailableFallback() throws {
        let activeJSON = """
        {
          "ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
          "load_mtp": true, "mtp_enabled": true, "depth": 3, "profile": {},
          "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen3",
          "native_engine_active": true,
          "native_engine_version": "0.7.0",
          "native_engine_api": 2,
          "native_engine": {
            "active": true,
            "api": 2,
            "sites": {
              "qwen35_verify": {"native": 197},
              "v3_affine_panel": {"native": 197}
            }
          },
          "compute_mode": "smode_std",
          "profile_digest": "abcd1234",
          "native_round_pct": 98.5,
          "top_decline_reason": null,
          "pipelines_created_while_serving": 0,
          "energy_source": "ioreport",
          "energy_joules": 4.25,
          "runtime_receipt": {
            "abi_version": 1,
            "engine_active": true,
            "engine_version": "0.7.0",
            "engine_api_version": 2,
            "compute_mode": "smode_std",
            "chip_tier": "M5_NAX",
            "profile_digest": "abcd1234",
            "phase_operators": [
              {"phase": "verify", "backend": "v3_metal", "operator_id": "v3_round_builder"}
            ],
            "native_round_pct": 98.5,
            "total_rounds": 200,
            "native_rounds": 197,
            "decline_count": 3,
            "top_decline_reason": "warmup",
            "top_decline_reason_count": 3,
            "pipelines_created_while_serving": 0,
            "energy_source": "ioreport",
            "energy_joules": 4.25
          }
        }
        """
        let active = try JSONDecoder().decode(HealthPayload.self, from: Data(activeJSON.utf8))
        XCTAssertTrue(active.effectiveNativeEngineActive)
        XCTAssertEqual(active.effectiveNativeEngineAPI, 2)
        XCTAssertEqual(active.effectiveActiveV3Routes, ["v3_round_builder", "qwen35_verify", "v3_affine_panel"])
        XCTAssertEqual(active.effectiveComputeMode, .smodeStandard)
        XCTAssertEqual(active.effectiveNativeRoundPct, 98.5)
        XCTAssertEqual(active.effectiveTopDeclineReason, "warmup")
        XCTAssertEqual(active.effectiveEnergySource, "ioreport")
        XCTAssertEqual(active.effectiveEnergyJoules, 4.25)
        XCTAssertEqual(active.formattedEnergyReadout, "4.25 J (IOREPORT)")
        XCTAssertEqual(active.effectiveEnergyJoulesPerToken(completionTokens: 100) ?? -1, 0.0425, accuracy: 1e-6)
        XCTAssertEqual(active.formattedEnergyPerTokenReadout(completionTokens: 100), "0.043 J/tok")

        // Inactive native engine + unavailable energy telemetry must fail closed cleanly.
        let fallbackJSON = """
        {
          "ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
          "load_mtp": true, "mtp_enabled": true, "depth": 3, "profile": {},
          "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen3",
          "native_engine_active": false,
          "compute_mode": "lossless",
          "energy_source": "unavailable",
          "energy_joules": null,
          "runtime_receipt": {
            "abi_version": 1,
            "engine_active": false,
            "engine_version": "0.0.0",
            "engine_api_version": 2,
            "compute_mode": "lossless",
            "native_round_pct": 0.0,
            "top_decline_reason": "module_missing",
            "pipelines_created_while_serving": 0,
            "energy_source": "unavailable",
            "energy_joules": null
          }
        }
        """
        let fallback = try JSONDecoder().decode(HealthPayload.self, from: Data(fallbackJSON.utf8))
        XCTAssertFalse(fallback.effectiveNativeEngineActive)
        XCTAssertEqual(fallback.effectiveComputeMode, .lossless)
        // No round total behind the figure: nothing is claimed.
        XCTAssertNil(fallback.effectiveNativeRoundPct)
        XCTAssertEqual(fallback.effectiveTopDeclineReason, "module_missing")
        XCTAssertNil(fallback.effectiveEnergyJoules)
        XCTAssertNil(fallback.effectiveEnergyJoulesPerToken(completionTokens: 100))
        XCTAssertEqual(fallback.formattedEnergyReadout, "Unavailable")
        XCTAssertEqual(fallback.formattedEnergyPerTokenReadout(completionTokens: 100), "Unavailable")
    }

    /// A drafting daemon unless told otherwise, as the default launch is.
    private func health(
        _ extra: String,
        generationMode: String = "mtp",
        mtpEnabled: Bool = true
    ) throws -> HealthPayload {
        let json = """
        {
          "ok": true, "model": "m", "model_path": "/m", "generation_mode": "\(generationMode)",
          "load_mtp": \(mtpEnabled), "mtp_enabled": \(mtpEnabled), "depth": 3, "profile": {},
          "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen3"
          \(extra.isEmpty ? "" : ", " + extra)
        }
        """
        return try JSONDecoder().decode(HealthPayload.self, from: Data(json.utf8))
    }

    func testAStageThatHasRunNothingReadsAsTwoDashesNeverOneHundred() throws {
        XCTAssertEqual(NativeStageCoverage.text(nil), "--")
        XCTAssertEqual(NativeStageCoverage.text(.nan), "--")
        XCTAssertEqual(NativeStageCoverage.text(98.44), "98.4%")

        // The daemon's shape before the first request: zero totals, null shares.
        let idle = try health("""
          "prefill_native_steps": 0, "prefill_total_steps": 0, "prefill_native_pct": null,
          "draft_native_rounds": 0, "draft_total_rounds": 0, "draft_native_pct": null,
          "verify_native_rounds": 0, "verify_total_rounds": 0, "verify_native_pct": null,
          "native_round_pct": null, "decline_counters": {}
        """)
        XCTAssertNil(idle.effectiveNativeRoundPct)
        XCTAssertNil(idle.nativeStageCoverage.prefillNativePct)
        XCTAssertNil(idle.nativeStageCoverage.draftNativePct)
        XCTAssertNil(idle.nativeStageCoverage.verifyNativePct)
        XCTAssertTrue(idle.effectiveDeclineCounters.isEmpty)

        // A daemon that reports 100 with no rounds behind it proves nothing.
        let fabricated = try health("""
          "draft_total_rounds": 0, "draft_native_pct": 100.0,
          "verify_total_rounds": 0, "verify_native_pct": 100.0,
          "native_round_pct": 100.0
        """)
        XCTAssertNil(fabricated.effectiveNativeRoundPct)
        XCTAssertEqual(NativeStageCoverage.text(fabricated.effectiveNativeRoundPct), "--")
        XCTAssertNil(fabricated.nativeStageCoverage.draftNativePct)
        XCTAssertNil(fabricated.nativeStageCoverage.verifyNativePct)

        // The same from an older daemon: one figure, and no round total.
        let legacyNoRounds = try health("\"native_round_pct\": 100.0")
        XCTAssertNil(legacyNoRounds.effectiveNativeRoundPct)
        let legacyZeroRounds = try health("""
          "runtime_receipt": {"native_round_pct": 100.0, "total_rounds": 0}
        """)
        XCTAssertNil(legacyZeroRounds.effectiveNativeRoundPct)
    }

    func testNativeRoundShareIsTheSmallerOfDraftAndVerify() throws {
        let both = try health("""
          "prefill_native_steps": 40, "prefill_total_steps": 40, "prefill_native_pct": 100.0,
          "draft_native_rounds": 90, "draft_total_rounds": 100, "draft_native_pct": 90.0,
          "verify_native_rounds": 99, "verify_total_rounds": 100, "verify_native_pct": 99.0,
          "native_round_pct": 99.0
        """)
        // Never verify alone while a draft stage ran: the weaker stage is the figure.
        XCTAssertEqual(both.effectiveNativeRoundPct, 90.0)
        XCTAssertEqual(both.nativeStageCoverage.prefillNativePct, 100.0)
        XCTAssertEqual(both.nativeStageCoverage.draftNativePct, 90.0)
        XCTAssertEqual(both.nativeStageCoverage.verifyNativePct, 99.0)

        // A lane that does not draft: verify alone.
        let verifyOnly = try health("""
          "draft_native_rounds": 0, "draft_total_rounds": 0, "draft_native_pct": null,
          "verify_native_rounds": 197, "verify_total_rounds": 200, "verify_native_pct": 98.5
        """, generationMode: "ar")
        XCTAssertEqual(verifyOnly.effectiveNativeRoundPct, 98.5)
        XCTAssertNil(verifyOnly.nativeStageCoverage.draftNativePct)

        // Draft ran, verify has not: no figure yet.
        let draftOnly = try health("""
          "draft_total_rounds": 12, "draft_native_pct": 100.0,
          "verify_total_rounds": 0, "verify_native_pct": null
        """)
        XCTAssertNil(draftOnly.effectiveNativeRoundPct)

        // The receipt wins over the top level when both are sent.
        let receipt = try health("""
          "draft_total_rounds": 10, "draft_native_pct": 50.0,
          "verify_total_rounds": 10, "verify_native_pct": 50.0,
          "runtime_receipt": {
            "draft_total_rounds": 10, "draft_native_pct": 80.0,
            "verify_total_rounds": 10, "verify_native_pct": 70.0
          }
        """)
        XCTAssertEqual(receipt.effectiveNativeRoundPct, 70.0)
    }

    /// On a drafting lane, verify rounds with no draft round measured say
    /// nothing about the round: the app once showed 100% native for ten
    /// native verifies and a draft stage nobody had counted. The server's
    /// rule for the same counts, case by case.
    func testADraftingLaneWithNoDraftRoundMeasuredClaimsNoNativeRoundShare() throws {
        let unmeasuredDraft = """
          "draft_native_rounds": 0, "draft_total_rounds": 0, "draft_native_pct": null,
          "verify_native_rounds": 10, "verify_total_rounds": 10, "verify_native_pct": 100.0,
          "native_round_pct": 100.0
        """
        let drafting = try health(unmeasuredDraft)
        XCTAssertTrue(drafting.draftsTokens)
        XCTAssertNil(drafting.effectiveNativeRoundPct)
        XCTAssertEqual(NativeStageCoverage.text(drafting.effectiveNativeRoundPct), "--")
        XCTAssertEqual(drafting.nativeStageCoverage.verifyNativePct, 100.0, "the verify stage keeps its own figure")

        // The daemon's own word on what it runs comes first.
        let blockDrafter = try health(
            unmeasuredDraft + #", "smode_runtime": {"speculation_active": "block-drafter"}"#,
            generationMode: "ar"
        )
        XCTAssertTrue(blockDrafter.draftsTokens)
        XCTAssertNil(blockDrafter.effectiveNativeRoundPct)

        // No figure at either end: the engine answers null for a verify
        // share of zero as well.
        let nothingNative = try health("""
          "draft_total_rounds": 0, "draft_native_pct": null,
          "verify_native_rounds": 0, "verify_total_rounds": 10, "verify_native_pct": 0.0
        """)
        XCTAssertNil(nothingNative.effectiveNativeRoundPct)

        // One token at a time, however the daemon says so: verify is the round.
        let lanes: [(String, HealthPayload)] = [
            ("generation mode", try health(unmeasuredDraft, generationMode: "ar")),
            ("no MTP head", try health(unmeasuredDraft, mtpEnabled: false)),
            ("speculation off", try health(
                unmeasuredDraft + #", "smode_runtime": {"speculation_active": "off"}"#
            )),
            ("in the receipt", try health(
                unmeasuredDraft + #", "runtime_receipt": {"smode_runtime": {"speculation_active": "off"}}"#
            )),
        ]
        for (name, baseline) in lanes {
            XCTAssertFalse(baseline.draftsTokens, name)
            XCTAssertEqual(baseline.effectiveNativeRoundPct, 100.0, name)
        }
    }

    func testFallbackCountersAreRankedAndAWrongTypedEntryDropsOnlyItself() throws {
        let payload = try health("""
          "decline_counters": {
            "image_request_not_dense": 2, "warmup": 7, "never_happened": 0,
            "alpha_tie": 2, "bad_entry": "many"
          },
          "smode_runtime": {
            "mode": "smode_std", "speculation_active": "mtp", "attention_quant_active": "hc-q8",
            "kv_quant_active": "off", "ngram_table_active": "ssd"
          }
        """)
        XCTAssertEqual(payload.effectiveDeclineCounters.map(\.reason), ["warmup", "alpha_tie", "image_request_not_dense"])
        XCTAssertEqual(payload.effectiveDeclineCounters.map(\.count), [7, 2, 2])
        XCTAssertEqual(payload.effectiveTopDeclineReason, "warmup")
        let runtime = try XCTUnwrap(payload.effectiveSModeRuntime)
        XCTAssertEqual(runtime.speculationActive, "mtp")
        XCTAssertEqual(runtime.attentionQuantActive, "hc-q8")
        XCTAssertEqual(runtime.ngramTablePlacement, .ssd)

        // An `smode_runtime` or `decline_counters` of the wrong shape must not
        // make /health undecodable: the liveness watchdog reads the same payload.
        let malformed = try health("\"decline_counters\": 3, \"smode_runtime\": \"on\", \"draft_total_rounds\": \"x\"")
        XCTAssertTrue(malformed.effectiveDeclineCounters.isEmpty)
        XCTAssertNil(malformed.effectiveSModeRuntime?.ngramTablePlacement)
        XCTAssertNil(malformed.effectiveNativeRoundPct)
    }

    func testRedV3BadgeStrictLiveGatingRequiresActiveApi2AndNonEmptyRoutes() throws {
        func decode(_ extra: String) throws -> HealthPayload {
            let json = """
            {
              "ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
              "load_mtp": true, "mtp_enabled": true, "depth": 3, "profile": {},
              "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen3",
              \(extra)
            }
            """
            return try JSONDecoder().decode(HealthPayload.self, from: Data(json.utf8))
        }

        // Wrong API (v1) must NEVER light up the V3 badge even with active=true and routes.
        let wrongAPI = try decode("""
          "native_engine_active": true,
          "native_api": 1,
          "active_v3_routes": ["v3_gdn_tree"]
        """)
        XCTAssertFalse(wrongAPI.effectiveNativeEngineActive)

        // Missing API must NEVER light up the V3 badge.
        let missingAPI = try decode("""
          "native_engine_active": true,
          "active_v3_routes": ["v3_gdn_tree"]
        """)
        XCTAssertFalse(missingAPI.effectiveNativeEngineActive)

        // Empty active V3 routes must NEVER light up the V3 badge even with active=true and api=2.
        let emptyRoutes = try decode("""
          "native_engine_active": true,
          "native_engine_api": 2,
          "native_engine": {"active": true, "api": 2, "sites": {}},
          "runtime_receipt": {
            "engine_active": true,
            "engine_api_version": 2,
            "phase_operators": [{"phase": "verify", "backend": "mlx_fallback", "operator_id": "mlx"}]
          }
        """)
        XCTAssertTrue(emptyRoutes.effectiveActiveV3Routes.isEmpty)
        XCTAssertFalse(emptyRoutes.effectiveNativeEngineActive)

        // Active + API 2 + non-empty V3 routes lights up the badge.
        let validV3 = try decode("""
          "native_engine_active": true,
          "native_api": 2,
          "active_v3_routes": ["v3_gdn_tree", "v3_affine_panel"]
        """)
        XCTAssertTrue(validV3.effectiveNativeEngineActive)
        XCTAssertEqual(validV3.effectiveActiveV3Routes, ["v3_gdn_tree", "v3_affine_panel"])
    }
}
