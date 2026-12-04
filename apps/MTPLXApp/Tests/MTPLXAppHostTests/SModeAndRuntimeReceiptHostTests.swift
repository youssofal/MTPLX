import AppKit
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
        XCTAssertTrue(SettingsSearch(query: "red dial").matches(.computeMode))
        XCTAssertTrue(SettingsSearch(query: "turbo").matches(.computeMode))
        XCTAssertTrue(SettingsSearch(query: "int8").matches(.computeMode))
    }

    @MainActor
    private static func renderHostedView<V: View>(
        _ view: V,
        size: CGSize,
        appearanceName: NSAppearance.Name
    ) -> NSBitmapImageRep? {
        let colorScheme: ColorScheme = appearanceName == .darkAqua ? .dark : .light
        let host = NSHostingView(
            rootView: view
                .frame(width: size.width, height: size.height, alignment: .topLeading)
                .environment(\.colorScheme, colorScheme)
                .preferredColorScheme(colorScheme)
        )
        host.appearance = NSAppearance(named: appearanceName)
        host.frame = CGRect(origin: .zero, size: size)
        host.layoutSubtreeIfNeeded()
        guard let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds) else {
            return nil
        }
        host.cacheDisplay(in: host.bounds, to: rep)
        return rep
    }

    func testSModeRedDialInstantiatesAcrossAllModesAndStyles() async throws {
        try await MainActor.run {
            let styles: [(SModeDialStyle, CGSize)] = [
                (.dashboard, CGSize(width: 720, height: 120)),
                (.dashboard, CGSize(width: 380, height: 170)),
                (.settings, CGSize(width: 680, height: 150)),
                (.compact, CGSize(width: 312, height: 110)),
            ]
            for appearance in [NSAppearance.Name.darkAqua, NSAppearance.Name.aqua] {
                for (style, size) in styles {
                    for mode in MTPLXComputeMode.allCases {
                        let idleRep = Self.renderHostedView(
                            SModeRedDialView(
                                selection: mode,
                                style: style,
                                availableWidth: size.width,
                                pending: false,
                                disabled: false,
                                motionEnabled: false,
                                onSelect: { _ in }
                            ),
                            size: size,
                            appearanceName: appearance
                        )
                        XCTAssertNotNil(idleRep)

                        let pendingRep = Self.renderHostedView(
                            SModeRedDialView(
                                selection: mode,
                                style: style,
                                availableWidth: size.width,
                                pending: true,
                                disabled: false,
                                motionEnabled: false,
                                onSelect: { _ in }
                            ),
                            size: size,
                            appearanceName: appearance
                        )
                        XCTAssertNotNil(pendingRep)
                    }
                }
            }

            var boundMode: MTPLXComputeMode = .lossless
            let boundRep = Self.renderHostedView(
                SModeRedDialView(
                    selection: Binding(get: { boundMode }, set: { boundMode = $0 }),
                    style: .settings,
                    motionEnabled: false
                ),
                size: CGSize(width: 680, height: 150),
                appearanceName: .darkAqua
            )
            XCTAssertNotNil(boundRep)
            XCTAssertEqual(boundMode, .lossless)
        }
    }

    func testSModeDialPaletteMeetsWCAGAAContrastInDarkAndLightMode() {
        let darkSurfaces: [BrandPalette.Tone] = [
            BrandPalette.dark.cardSurface,
            BrandPalette.dark.raisedSurface,
            BrandPalette.dark.bgInner,
        ]
        for surface in darkSurfaces {
            XCTAssertGreaterThanOrEqual(
                BrandPaletteTests.contrastRatio(SModeDialPalette.dark.standardRed.hex, surface.hex),
                4.5,
                "dark standardRed must meet WCAG AA"
            )
            XCTAssertGreaterThanOrEqual(
                BrandPaletteTests.contrastRatio(SModeDialPalette.dark.extremeRed.hex, surface.hex),
                4.5,
                "dark extremeRed must meet WCAG AA"
            )
        }

        let lightSurfaces: [BrandPalette.Tone] = [
            BrandPalette.light.cardSurface,
            BrandPalette.light.raisedSurface,
            BrandPalette.light.bgInner,
        ]
        for surface in lightSurfaces {
            XCTAssertGreaterThanOrEqual(
                BrandPaletteTests.contrastRatio(SModeDialPalette.light.standardRed.hex, surface.hex),
                4.5,
                "light standardRed must meet WCAG AA"
            )
            XCTAssertGreaterThanOrEqual(
                BrandPaletteTests.contrastRatio(SModeDialPalette.light.extremeRed.hex, surface.hex),
                4.5,
                "light extremeRed must meet WCAG AA"
            )
        }

        // Indicator needles on extreme red knobs must stay razor sharp in both appearances.
        XCTAssertGreaterThanOrEqual(
            BrandPaletteTests.contrastRatio(
                SModeDialPalette.dark.extremeIndicator.hex,
                SModeDialPalette.dark.extremeKnobTop.hex
            ),
            4.5
        )
        XCTAssertGreaterThanOrEqual(
            BrandPaletteTests.contrastRatio(
                SModeDialPalette.light.extremeIndicator.hex,
                SModeDialPalette.light.extremeKnobTop.hex
            ),
            4.5
        )
    }

    func testCommitImmediateComputeModeSyncsDraftWithoutDirtyingSettings() async {
        await MainActor.run {
            let initial = MTPLXAppConfiguration()
            let drafts = SettingsDraftStore(configuration: initial)
            XCTAssertFalse(drafts.hasUnsavedChanges)
            XCTAssertEqual(drafts.draft.computeMode, MTPLXComputeMode.lossless.rawValue)

            drafts.commitImmediateComputeMode(.smodeStandard)
            XCTAssertEqual(drafts.draft.computeMode, MTPLXComputeMode.smodeStandard.rawValue)
            XCTAssertEqual(drafts.lastSynced.computeMode, MTPLXComputeMode.smodeStandard.rawValue)
            XCTAssertFalse(drafts.hasUnsavedChanges)

            // Unrelated pending edit stays intact when S-Mode updates immediately from the dial.
            drafts.draft.port = 8123
            XCTAssertTrue(drafts.hasUnsavedChanges)
            drafts.commitImmediateComputeMode(.smodeExtreme)
            XCTAssertEqual(drafts.draft.computeMode, MTPLXComputeMode.smodeExtreme.rawValue)
            XCTAssertEqual(drafts.lastSynced.computeMode, MTPLXComputeMode.smodeExtreme.rawValue)
            XCTAssertEqual(drafts.draft.port, 8123)
            XCTAssertTrue(drafts.hasUnsavedChanges)
        }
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
            let bannerRep = Self.renderHostedView(
                SModeWarningBanner(mode: .smodeStandard, compact: false) {},
                size: CGSize(width: 640, height: 72),
                appearanceName: .darkAqua
            )
            XCTAssertNotNil(bannerRep)
            let compactBannerRep = Self.renderHostedView(
                SModeWarningBanner(mode: .smodeExtreme, compact: true) {},
                size: CGSize(width: 300, height: 80),
                appearanceName: .aqua
            )
            XCTAssertNotNil(compactBannerRep)
            let activeHUDRep = Self.renderHostedView(
                RuntimeReceiptHUD(
                    health: active,
                    activeComputeMode: .smodeStandard,
                    completionTokens: 250
                ),
                size: CGSize(width: 720, height: 72),
                appearanceName: .darkAqua
            )
            XCTAssertNotNil(activeHUDRep)
            let fallbackHUDRep = Self.renderHostedView(
                RuntimeReceiptHUD(health: fallback, activeComputeMode: .lossless),
                size: CGSize(width: 720, height: 72),
                appearanceName: .aqua
            )
            XCTAssertNotNil(fallbackHUDRep)
        }
    }
}
