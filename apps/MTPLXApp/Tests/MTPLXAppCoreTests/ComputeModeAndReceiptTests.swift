import Foundation
import XCTest
@testable import MTPLXAppCore

final class ComputeModeAndReceiptTests: XCTestCase {
    func testComputeModeDefaultsToLosslessAndNormalizesAliases() {
        XCTAssertEqual(MTPLXComputeMode.normalized(nil), .lossless)
        XCTAssertEqual(MTPLXComputeMode.normalized(""), .lossless)
        XCTAssertEqual(MTPLXComputeMode.normalized("off"), .lossless)
        XCTAssertEqual(MTPLXComputeMode.normalized("lossless"), .lossless)
        XCTAssertEqual(MTPLXComputeMode.normalized("unknown_junk"), .lossless)
        XCTAssertFalse(MTPLXComputeMode.lossless.isSMode)
        XCTAssertEqual(MTPLXComputeMode.lossless.cliArguments, [])

        XCTAssertEqual(MTPLXComputeMode.normalized("s-mode"), .smodeStandard)
        XCTAssertEqual(MTPLXComputeMode.normalized("standard"), .smodeStandard)
        XCTAssertEqual(MTPLXComputeMode.normalized("smode_std"), .smodeStandard)
        XCTAssertTrue(MTPLXComputeMode.smodeStandard.isSMode)
        XCTAssertEqual(MTPLXComputeMode.smodeStandard.cliArguments, ["--s-mode"])

        XCTAssertEqual(MTPLXComputeMode.normalized("extreme"), .smodeExtreme)
        XCTAssertEqual(MTPLXComputeMode.normalized("smode_extreme"), .smodeExtreme)
        XCTAssertTrue(MTPLXComputeMode.smodeExtreme.isSMode)
        XCTAssertEqual(MTPLXComputeMode.smodeExtreme.cliArguments, ["--s-mode=extreme"])
    }

    func testConfigurationDefaultsToLosslessAndRoundTripsComputeMode() throws {
        let defaults = MTPLXAppConfiguration()
        XCTAssertEqual(defaults.computeMode, "lossless")

        var custom = defaults
        custom.computeMode = MTPLXComputeMode.smodeExtreme.rawValue
        let data = try JSONEncoder().encode(custom)
        let decoded = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)
        XCTAssertEqual(decoded.computeMode, "smode_extreme")

        // Older config JSON without compute_mode fails closed to lossless.
        let legacyJSON = Data("{\"port\": 8000}".utf8)
        let legacy = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: legacyJSON)
        XCTAssertEqual(legacy.computeMode, "lossless")
    }

    func testCommandBuilderPassesSModeFlagsOnlyWhenOptedIn() throws {
        let builder = MTPLXCommandBuilder()
        let base = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
        )

        let losslessInvocation = try builder.buildServeCommand(configuration: base)
        XCTAssertFalse(
            losslessInvocation.arguments.contains(where: { $0.hasPrefix("--s-mode") }),
            "Lossless default must never pass --s-mode"
        )

        var std = base
        std.computeMode = MTPLXComputeMode.smodeStandard.rawValue
        let stdInvocation = try builder.buildServeCommand(configuration: std)
        XCTAssertTrue(stdInvocation.arguments.contains("--s-mode"))
        XCTAssertFalse(stdInvocation.arguments.contains("--s-mode=extreme"))

        var extreme = base
        extreme.computeMode = MTPLXComputeMode.smodeExtreme.rawValue
        let extremeInvocation = try builder.buildServeCommand(configuration: extreme)
        XCTAssertTrue(extremeInvocation.arguments.contains("--s-mode=extreme"))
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
        XCTAssertEqual(fallback.effectiveNativeRoundPct, 0.0)
        XCTAssertEqual(fallback.effectiveTopDeclineReason, "module_missing")
        XCTAssertNil(fallback.effectiveEnergyJoules)
        XCTAssertNil(fallback.effectiveEnergyJoulesPerToken(completionTokens: 100))
        XCTAssertEqual(fallback.formattedEnergyReadout, "Unavailable")
        XCTAssertEqual(fallback.formattedEnergyPerTokenReadout(completionTokens: 100), "Unavailable")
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
