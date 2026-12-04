import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

final class SModeAndRuntimeReceiptHostTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    func testComputeModeSettingIsDiscoverableBySearch() {
        XCTAssertTrue(SettingsItem.computeMode.isOffered)
        XCTAssertEqual(SettingsItem.computeMode.section, .model)
        XCTAssertEqual(SettingsItem.computeMode.group, .speedQuality)
        XCTAssertTrue(SettingsSearch(query: "s-mode").matches(.computeMode))
        XCTAssertTrue(SettingsSearch(query: "lossless").matches(.computeMode))
        XCTAssertTrue(SettingsSearch(query: "extreme").matches(.computeMode))
    }

    func testActiveComputeModePersistsSModeAcrossRelaunchWhenStopped() async {
        await MainActor.run {
            let store = MTPLXBackendStore(configuration: MTPLXAppConfiguration(computeMode: MTPLXComputeMode.smodeExtreme.rawValue))
            XCTAssertEqual(store.activeComputeMode, .smodeExtreme)
            XCTAssertTrue(store.activeComputeMode.isSMode)

            let losslessStore = MTPLXBackendStore(configuration: MTPLXAppConfiguration())
            XCTAssertEqual(losslessStore.activeComputeMode, .lossless)
            XCTAssertFalse(losslessStore.activeComputeMode.isSMode)
        }
    }

    func testRuntimeReceiptViewsInstantiateCleanlyForBothEngineStates() async throws {
        let activeJSON = """
        {
          "ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
          "load_mtp": true, "mtp_enabled": true, "depth": 3, "profile": {},
          "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen3",
          "native_engine_active": true, "native_engine_version": "0.7.0",
          "native_engine_api": 2,
          "native_engine": {"active": true, "api": 2, "sites": {"qwen35_verify": {"native": 10}}},
          "compute_mode": "smode_std", "native_round_pct": 99.1,
          "energy_source": "ioreport", "energy_joules": 2.5
        }
        """
        let fallbackJSON = """
        {
          "ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
          "load_mtp": true, "mtp_enabled": true, "depth": 3, "profile": {},
          "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen3",
          "native_engine_active": false,
          "compute_mode": "lossless", "native_round_pct": 0.0,
          "energy_source": "unavailable", "energy_joules": null
        }
        """
        let active = try JSONDecoder().decode(HealthPayload.self, from: Data(activeJSON.utf8))
        let fallback = try JSONDecoder().decode(HealthPayload.self, from: Data(fallbackJSON.utf8))
        XCTAssertTrue(active.effectiveNativeEngineActive)
        XCTAssertFalse(fallback.effectiveNativeEngineActive)

        await MainActor.run {
            let banner = SModeWarningBanner(mode: .smodeStandard, compact: false) {}
            _ = banner.body
            let compactBanner = SModeWarningBanner(mode: .smodeExtreme, compact: true) {}
            _ = compactBanner.body
            let activeHUD = RuntimeReceiptHUD(
                health: active,
                activeComputeMode: .smodeStandard,
                completionTokens: 250
            )
            _ = activeHUD.body
            let fallbackHUD = RuntimeReceiptHUD(health: fallback, activeComputeMode: .lossless)
            _ = fallbackHUD.body
        }
    }
}
