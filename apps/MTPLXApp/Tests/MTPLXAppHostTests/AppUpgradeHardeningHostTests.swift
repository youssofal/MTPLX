import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// What the window shows for the upgrade fixes: the cooling control on a
/// Mac without fans, the notice when the Metal engine did not load, and
/// the first Play after an update naming the runtime install.
@MainActor
final class AppUpgradeHardeningHostTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    private func health(_ extra: String) throws -> HealthPayload {
        let json = """
        {
          "ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
          "load_mtp": true, "mtp_enabled": true, "depth": 3, "profile": {},
          "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen3"\(extra)
        }
        """
        return try JSONDecoder().decode(HealthPayload.self, from: Data(json.utf8))
    }

    // MARK: Cooling on a Mac without fans

    func testCoolingPickerDisablesPinnedTiersWithoutFans() {
        // The picker on a fanless Mac: Default and Smart, nothing that pins.
        let fanless = FanModeToggle(
            activeMode: .default,
            pending: false,
            tiers: MTPLXFanMode.offered(fanless: true),
            onSelect: { _ in }
        )
        XCTAssertEqual(fanless.tiers, [.default, .smart])
        XCTAssertFalse(fanless.tiers.contains { $0.pinsFansAtMax })
        // A Mac with fans keeps all four, lowest first.
        let fans = FanModeToggle(
            activeMode: .max,
            pending: false,
            tiers: MTPLXFanMode.offered(fanless: false),
            onSelect: { _ in }
        )
        XCTAssertEqual(fans.tiers, [.default, .smart, .max])
        XCTAssertFalse(fans.tiers.contains(.overdrive))
        // The test host's own fan count is never read: the default is all three offered fan modes.
        XCTAssertEqual(FanModeToggle.offeredTiers, [.default, .smart, .max])
        XCTAssertFalse(FanModeToggle.offeredTiers.contains(.overdrive))
        XCTAssertNil(FanModeToggle.fanlessNote)
    }

    func testTheFanlessNoteIsPlainAndNamesNoChip() throws {
        XCTAssertNil(FanModeToggle.fanlessNote(fanless: false))
        let note = try XCTUnwrap(FanModeToggle.fanlessNote(fanless: true))
        XCTAssertEqual(note, "This Mac has no fans, so Max is not available on it.")
        XCTAssertFalse(note.localizedCaseInsensitiveContains("overdrive"))
        // True of a fanless Mac of any generation, including ones not built yet.
        for chip in ["M1", "M2", "M3", "M4", "M5", "M6"] {
            XCTAssertFalse(note.contains(chip), "the note must not name \(chip)")
        }
        XCTAssertFalse(note.contains("\u{2014}"), "no em dash in user-facing copy")
    }

    func testASavedPinnedTierReadsAsDefaultOnAFanlessMac() {
        func tier(fan: MTPLXFanMode, overdrive: MTPLXOverdriveMode, fanless: Bool) -> MTPLXFanMode {
            CoolingTierReadout(
                effectiveFanMode: fan,
                configuredOverdrive: overdrive,
                daemonRunning: false,
                liveOverdriveMode: nil,
                fanless: fanless
            ).tier
        }
        // Max or legacy Overdrive carried over in a settings file: the control
        // shows the tier the launch runs, which is one it still offers.
        XCTAssertEqual(tier(fan: .max, overdrive: .off, fanless: true), .default)
        XCTAssertEqual(tier(fan: .overdrive, overdrive: .max, fanless: true), .default)
        XCTAssertEqual(tier(fan: .smart, overdrive: .off, fanless: true), .smart)
        // With fans, Max stays Max and legacy Overdrive normalizes to Max.
        XCTAssertEqual(tier(fan: .max, overdrive: .off, fanless: false), .max)
        XCTAssertEqual(tier(fan: .max, overdrive: .max, fanless: false), .max)
        XCTAssertEqual(tier(fan: .overdrive, overdrive: .off, fanless: false), .max)
        for mode in MTPLXFanMode.allCases {
            XCTAssertTrue(
                MTPLXFanMode.offered(fanless: true).contains(tier(fan: mode, overdrive: .off, fanless: true)),
                "\(mode) must read as a tier the fanless control offers"
            )
        }
    }

    // MARK: Engine fallback

    func testRuntimeReceiptRaisesTheEngineFallbackToANotice() throws {
        let broken = try health(#", "native_engine_active": false, "native_engine_reason": "module_unusable: built for mlx 0.32.2, running mlx 0.33.0""#)
        let readout = RuntimeReceiptReadout(health: broken, activeComputeMode: .lossless)
        XCTAssertFalse(readout.nativeEngineActive)
        let notice = try XCTUnwrap(readout.engineFallback, "a broken engine is a notice, not only a tag")
        XCTAssertEqual(notice.title, "Running without the Metal engine")
        XCTAssertTrue(notice.message.contains("module_unusable"))

        // A model the loaded engine simply does not serve keeps the small
        // tag and gets no notice: nothing is broken.
        let unserved = try health(#", "native_engine_active": true, "native_engine_api": 2"#)
        let quiet = RuntimeReceiptReadout(health: unserved, activeComputeMode: .lossless)
        XCTAssertFalse(quiet.nativeEngineActive, "no active route, so no V3 badge")
        XCTAssertNil(quiet.engineFallback)
        XCTAssertEqual(NativeEngineFallbackBanner.identifier, "runtime.native-engine-fallback")
    }

    // MARK: First Play after an update

    func testTheRuntimeInstallHasItsOwnStartupLabel() {
        XCTAssertEqual(LoadingPhase.updatingRuntime.label, "UPDATING RUNTIME")
        XCTAssertNotEqual(LoadingPhase.updatingRuntime.label, LoadingPhase.starting.label)
        XCTAssertEqual(LoadingPhase.preparingForThisMac.label, "ONE-TIME SETUP")
        XCTAssertNotEqual(DaemonStartupPhase.updatingRuntime, DaemonStartupPhase.launching)
    }
}

/// The Forge Advanced editor offers a Qwen 4 mixture-of-experts source only
/// the formats the Metal engine serves.
@MainActor
final class ForgeAdvancedFormatTests: XCTestCase {
    private func editor(bits: Int, group: Int, formats: [ForgeRecipe.BodyFormat]) -> RecipeAdvancedEditor {
        RecipeAdvancedEditor(
            recipe: .constant(ForgeRecipe(bodyBits: bits, bodyGroupSize: group)),
            formats: formats,
            onChange: { _ in }
        )
    }

    func testQwen4AdvancedOffersOnlyServedWidthsAndGroups() {
        let qwen4 = ForgeRecipe.bodyFormats(forSource: "Qwen/Qwen4-35B-A3B")
        let at4 = editor(bits: 4, group: 64, formats: qwen4)
        XCTAssertEqual(at4.bitsOptions, [4, 8], "never 3, 5 or 6-bit")
        XCTAssertEqual(at4.groupSizeOptions, [32, 64], "never g128")
        XCTAssertTrue(at4.isRestricted)
        // 8-bit is served at group 64 only.
        XCTAssertEqual(editor(bits: 8, group: 64, formats: qwen4).groupSizeOptions, [64])
    }

    func testOtherSourcesKeepEveryFormat() {
        let all = ForgeRecipe.bodyFormats(forSource: "Qwen/Qwen3.6-27B")
        let unrestricted = editor(bits: 4, group: 64, formats: all)
        XCTAssertEqual(unrestricted.bitsOptions, [3, 4, 5, 6, 8])
        XCTAssertEqual(unrestricted.groupSizeOptions, [32, 64, 128])
        XCTAssertFalse(unrestricted.isRestricted)
    }
}
