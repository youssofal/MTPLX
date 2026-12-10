import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// W1-UI host view and readout contract tests:
/// - Clickable unavailable `SModeRedDialView` (steel only, never crimson, blocks `.smodeStandard`)
/// - `BlockDrafterReadout` showing `Block Drafter · M=...` (never `D2`) on `dflash2*`
/// - `OverdriveReadout` dual temperature, GPU power, `636 MHz` P3 bar, and truthful CLTM pill
/// - `MenuBarDashboard.thermalStatusTag` gating `"High Power paused"` on `powermode_paused_by_guard`
@MainActor
final class W1UISModeAndOverdriveHostTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    private static func hasCrimson(_ bitmap: NSBitmapImageRep) -> Bool {
        for y in 0..<bitmap.pixelsHigh {
            for x in 0..<bitmap.pixelsWide {
                guard let c = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { continue }
                if c.redComponent > 0.7, c.greenComponent < 0.45, c.blueComponent < 0.45 {
                    return true
                }
            }
        }
        return false
    }

    func testUnavailableDialBlocksSModeSelectionAndRendersNoCrimson() throws {
        let blocked = SModeRedDialView.resolveSelection(
            current: .lossless,
            target: .smodeStandard,
            unavailable: true
        )
        XCTAssertNil(blocked.next)
        XCTAssertTrue(blocked.blocked)

        let noop = SModeRedDialView.resolveSelection(
            current: .smodeStandard,
            target: .lossless,
            unavailable: true
        )
        XCTAssertNil(noop.next)
        XCTAssertFalse(noop.blocked)

        let allowed = SModeRedDialView.resolveSelection(
            current: .lossless,
            target: .smodeStandard,
            unavailable: false
        )
        XCTAssertEqual(allowed.next, .smodeStandard)
        XCTAssertFalse(allowed.blocked)

        // Even if the underlying saved preference is `.smodeStandard`, an unavailable
        // dial locks visually to Default steel with zero crimson pixels.
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            var selection: MTPLXComputeMode = .smodeStandard
            let dial = SModeRedDialView(
                mode: Binding(get: { selection }, set: { selection = $0 }),
                identifier: "test.dial.unavailable",
                motionEnabled: false,
                sModeUnavailableReason: tr("S-Mode isn't available for this model."),
                onUnavailableTap: {}
            )
            .frame(width: 312, height: 52)
            .background(Brand.raisedSurface)

            let host = NSHostingView(rootView: dial)
            host.appearance = NSAppearance(named: appearance)
            host.frame = CGRect(x: 0, y: 0, width: 312, height: 52)
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            XCTAssertFalse(Self.hasCrimson(bitmap), appearance.rawValue)
        }
    }

    func testFlashNextSModeDialStaysRedAndNeverClaimsBlockDrafter() throws {
        // Flash-Next (`qwen4_exp`) supports S-Mode both stopped and running with MTP (`blockDrafterActive == false`).
        XCTAssertTrue(
            InferenceParamsOverlay.resolveSModeSupported(
                engineUp: false,
                healthSModeSupported: nil,
                reportedFamily: Qwen4Family.flashNext,
                configuredFamily: Qwen4Family.flashNext,
                activeComputeMode: .smodeStandard,
                blockDrafterActive: false
            )
        )
        XCTAssertTrue(
            InferenceParamsOverlay.resolveSModeSupported(
                engineUp: true,
                healthSModeSupported: nil,
                reportedFamily: Qwen4Family.flashNext,
                configuredFamily: Qwen4Family.flashNext,
                activeComputeMode: .smodeStandard,
                blockDrafterActive: false
            )
        )
        XCTAssertEqual(
            InferenceParamsOverlay.effectiveSModeFamily(
                reportedFamily: "qwen4",
                configuredFamily: Qwen4Family.flashNext,
                liveModelRef: "/models/custom-local-pack"
            ),
            Qwen4Family.flashNext
        )

        // Popover header subtitle never calls Flash-Next "Block Drafter" when stopped in S-Mode.
        XCTAssertEqual(
            InferenceParamsOverlay.resolvedHeaderSubtitle(
                blockDrafter: nil,
                engineUp: false,
                computeMode: .smodeStandard,
                sModeSupported: true,
                supportsBlockDrafter: MTPLXComputeMode.isBlockDrafterSupported(forFamily: Qwen4Family.flashNext),
                displayName: "Qwen 3.8 Flash-Next Bare Speed"
            ),
            "Qwen 3.8 Flash-Next Bare Speed"
        )
        XCTAssertEqual(
            InferenceParamsOverlay.resolvedHeaderSubtitle(
                blockDrafter: nil,
                engineUp: false,
                computeMode: .smodeStandard,
                sModeSupported: true,
                supportsBlockDrafter: MTPLXComputeMode.isBlockDrafterSupported(forFamily: Qwen4Family.moe),
                displayName: "Qwen 4 35B-A3B Bare Speed"
            ),
            "Block Drafter"
        )

        // Dial stays red in both appearances when S-Mode is active on Flash-Next.
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            var selection: MTPLXComputeMode = .smodeStandard
            let dial = SModeRedDialView(
                mode: Binding(get: { selection }, set: { selection = $0 }),
                identifier: "test.dial.flash-next-smode",
                motionEnabled: false,
                sModeUnavailableReason: nil
            )
            .frame(width: 312, height: 52)
            .background(Brand.raisedSurface)

            let host = NSHostingView(rootView: dial)
            host.appearance = NSAppearance(named: appearance)
            host.frame = CGRect(x: 0, y: 0, width: 312, height: 52)
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            XCTAssertTrue(Self.hasCrimson(bitmap), appearance.rawValue)
        }
    }

    func testBlockDrafterReadoutHandlesDFlash2WithoutLeakingD2() throws {
        for wireName in ["dflash2", "dflash2-block-draft", "dflash2_block_draft", "dflash2_tree_verify"] {
            let json = """
            {
              "ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
              "load_mtp": true, "mtp_enabled": true, "depth": 2, "profile": {},
              "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen4",
              "smode_runtime": {
                "mode": "smode_std",
                "speculation_active": "\(wireName)",
                "block_size": 8,
                "active_block_width": 8
              }
            }
            """
            let health = try JSONDecoder().decode(HealthPayload.self, from: Data(json.utf8))
            let readout = try XCTUnwrap(BlockDrafterReadout(health: health, settings: nil), wireName)
            XCTAssertEqual(readout.label, "Block Drafter \u{00B7} M=8", wireName)
            XCTAssertFalse(readout.label.contains("D2"), wireName)
        }
    }

    func testOverdriveReadoutShowsDualTempsWattsCLTMPillAnd636MHzScale() throws {
        let clamped = OverdriveHealth(
            mode: "max",
            activeTier: "max",
            gpuFreqMHz: 658,
            maxFreqMHz: 1620,
            midFreqMHz: 1278,
            floorFreqMHz: 796,
            cltmFloorFreqMHz: 636,
            minFreqMHz: 338,
            dieTempC: 86.0,
            gpuTempAvgC: 73.08,
            socHotspotTempC: 86.0,
            socHotspotSensor: "TCMb",
            fanRPM: 7821,
            thermalGuardState: "cltm_clamped",
            livePowermode: 2,
            powermodePausedByGuard: false,
            appleCltm: true,
            gpuCltmClampedPct: 92.0,
            gpuCltmPState: "P3 \u{00B7} 636 MHz",
            controlMode: "thermal_headroom",
            chassisClass: "macbook_pro",
            supported: true,
            fanMaxRPM: 7826,
            fanMode: "overdrive",
            tempSensor: "TCMb",
            gpuPowerW: 7.16
        )
        let readout = try XCTUnwrap(OverdriveReadout(clamped, thermalPressureLevel: "heavy"))
        XCTAssertEqual(readout.gpuDieTemperature, "73")
        XCTAssertEqual(readout.hotspotTemperature, "86")
        XCTAssertEqual(readout.hotspotSensor, "TCMb")
        XCTAssertEqual(readout.gpuPower, "7.2")
        XCTAssertTrue(readout.appleCltmActive)
        XCTAssertFalse(readout.highPowerPaused)
        XCTAssertEqual(readout.guardLevel, .steppedDown)
        XCTAssertEqual(readout.guardState, "Apple thermal throttling (High Power still ON)")
        XCTAssertEqual(readout.rungs.first?.label, "Low")
        XCTAssertEqual(readout.rungs.first?.value, Format.integer(636))
        let frac = try XCTUnwrap(readout.clockFraction)
        XCTAssertEqual(frac, (658.0 - 636.0) / (1620.0 - 636.0), accuracy: 1e-9)
        XCTAssertGreaterThan(frac, 0, "658 MHz must render inside the bar above 636 MHz")

        // Balanced / non-High-Power CLTM throttling uses neutral wording.
        var balanced = clamped
        balanced.mode = "balanced"
        balanced.livePowermode = 0
        XCTAssertEqual(
            OverdriveReadout(balanced, thermalPressureLevel: "moderate")?.guardState,
            "macOS thermal throttling active"
        )

        // Menu bar pill never claims "High Power paused" unless `powermode_paused_by_guard == true`.
        XCTAssertEqual(
            MenuBarDashboard.thermalStatusTag(overdrive: clamped, thermalPressureLevel: "heavy"),
            "Apple thermal throttling (High Power still ON)"
        )
        XCTAssertEqual(
            MenuBarDashboard.thermalStatusTag(overdrive: balanced, thermalPressureLevel: "moderate"),
            "macOS thermal throttling active"
        )
        var paused = clamped
        paused.powermodePausedByGuard = true
        paused.appleCltm = false
        paused.thermalGuardState = "emergency_released"
        XCTAssertEqual(
            MenuBarDashboard.thermalStatusTag(overdrive: paused, thermalPressureLevel: "heavy"),
            "High Power paused"
        )

        // Passive Max Fans (`mode: "off"`, `fanMode: "max"`, `highPowerModeActive: false`)
        // reporting `live_powermode == 2` must still report High Power ON cleanly under CLTM.
        let passiveMaxHighPower = OverdriveHealth(
            mode: "off",
            activeTier: "stock",
            fanRPM: 7826,
            thermalGuardState: "inactive",
            livePowermode: 2,
            powermodePausedByGuard: false,
            highPowerModeActive: false,
            controlMode: "telemetry_only",
            chassisClass: "macbook_pro",
            supported: true,
            fanMaxRPM: 7826,
            fanMode: "max"
        )
        XCTAssertEqual(
            MenuBarDashboard.thermalStatusTag(overdrive: passiveMaxHighPower, thermalPressureLevel: "heavy"),
            "Apple thermal throttling (High Power still ON)"
        )
        XCTAssertNil(
            MenuBarDashboard.thermalStatusTag(overdrive: passiveMaxHighPower, thermalPressureLevel: "nominal")
        )
        var passiveMaxAuto = passiveMaxHighPower
        passiveMaxAuto.livePowermode = 0
        XCTAssertEqual(
            MenuBarDashboard.thermalStatusTag(overdrive: passiveMaxAuto, thermalPressureLevel: "heavy"),
            "macOS thermal throttling active"
        )

        // When Overdrive requested High Power Mode on a Mac confirmed to support it,
        // and `pmset` could not switch it, the card surfaces clear manual guidance.
        var pmsetUnavailable = clamped
        pmsetUnavailable.highPowerModeSupported = true
        pmsetUnavailable.livePowermode = 0
        pmsetUnavailable.highPowerModeActive = false
        let manualHintReadout = try XCTUnwrap(OverdriveReadout(pmsetUnavailable, thermalPressureLevel: "nominal"))
        XCTAssertEqual(
            manualHintReadout.highPowerModeManualHint,
            "High Power Mode is off: turn it on in System Settings > Battery."
        )
        // Macs without High Power Mode (or unconfirmed capability) must NOT show the hint.
        var hpUnsupported = pmsetUnavailable
        hpUnsupported.highPowerModeSupported = false
        XCTAssertNil(OverdriveReadout(hpUnsupported, thermalPressureLevel: "nominal")?.highPowerModeManualHint)
        var hpUnknown = pmsetUnavailable
        hpUnknown.highPowerModeSupported = nil
        XCTAssertNil(OverdriveReadout(hpUnknown, thermalPressureLevel: "nominal")?.highPowerModeManualHint)
        XCTAssertNil(readout.highPowerModeManualHint, "High Power is already ON (live_powermode == 2)")
        XCTAssertNil(OverdriveReadout(paused, thermalPressureLevel: "heavy")?.highPowerModeManualHint)
        XCTAssertNil(OverdriveReadout(passiveMaxAuto, thermalPressureLevel: "nominal")?.highPowerModeManualHint)

        // Card renders cleanly and stays compact at both 700pt and 360pt.
        for width in [CGFloat(700), 360] {
            let renderer = ImageRenderer(
                content: OverdriveTelemetryCard(readout: readout, motionEnabled: false).frame(width: width)
            )
            renderer.scale = 2
            let image = try XCTUnwrap(renderer.cgImage, "nothing drawn at \(width)")
            XCTAssertEqual(CGFloat(image.width) / 2, width, accuracy: 1)
            XCTAssertLessThan(CGFloat(image.height) / 2, 260, "compact card at \(width)")
        }
    }

    func testHybridPayloadWithOnlyGpuTempAvgAndLegacyDieTempShowsBoth() throws {
        let hybrid = OverdriveHealth(
            mode: "max",
            dieTempC: 86.2,
            gpuTempAvgC: 73.1,
            tempSensor: "TCMb"
        )
        let readout = try XCTUnwrap(OverdriveReadout(hybrid))
        XCTAssertEqual(readout.gpuDieTemperature, "73")
        XCTAssertEqual(readout.hotspotTemperature, "86")
        XCTAssertEqual(readout.hotspotSensor, "TCMb")
    }

    func testMenuBarCLTMPillFitsPopoverWidthAcrossAllLocales() throws {
        // MenuBarDashboard popover is 320 pt wide with 14 pt horizontal padding (292 pt content width).
        let maxContentWidth: CGFloat = 292.0
        let horizontalPadding: CGFloat = 12.0
        let minScale: CGFloat = 0.72
        let font = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .heavy)
        let key = "Apple thermal throttling (High Power still ON)"

        for language in AppLanguage.allCases {
            let localized = L10n.string(key, language: language)
            XCTAssertFalse(localized.isEmpty, language.code)

            // Verify SwiftUI pill never overflows the 292 pt container (unlike ChromeTag.fixedSize()).
            let host = NSHostingView(
                rootView: MenuBarDashboard.thermalStatusPill(localized)
                    .frame(maxWidth: maxContentWidth, alignment: .leading)
            )
            host.frame = CGRect(x: 0, y: 0, width: maxContentWidth, height: 40)
            host.layoutSubtreeIfNeeded()
            XCTAssertLessThanOrEqual(
                host.fittingSize.width,
                maxContentWidth + 0.5,
                "\(language.code) pill overflowed 292 pt popover content width"
            )

            // Verify scaled single-line glyph width (with tracking conservative/unscaled) fits without truncation.
            let rawGlyphWidth = (localized as NSString).size(withAttributes: [.font: font]).width
            let unscaledTracking = CGFloat(max(localized.count - 1, 0)) * 0.2
            XCTAssertLessThanOrEqual(
                rawGlyphWidth * minScale + unscaledTracking + horizontalPadding,
                maxContentWidth,
                "\(language.code) CLTM pill needs smaller minimumScaleFactor: \(localized)"
            )
        }
    }
}
