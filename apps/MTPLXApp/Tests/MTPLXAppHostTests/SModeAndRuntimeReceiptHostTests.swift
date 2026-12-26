import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The model controls at the top of Settings > Model (`Default | S-Mode`,
/// Overdrive, N-Gram Table), the one S-Mode line on the Live tab, and the
/// runtime receipt on the System tab.
final class SModeAndRuntimeReceiptHostTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    // MARK: Catalog

    func testComputeModeLeadsTheModelPageAndIsFoundBySearch() {
        XCTAssertTrue(SettingsItem.computeMode.isOffered)
        XCTAssertEqual(SettingsItem.computeMode.section, .model)
        XCTAssertEqual(SettingsItem.computeMode.group, .modelMode)
        XCTAssertEqual(SettingsSection.model.groups.first, .modelMode)
        XCTAssertEqual(SettingsGroupID.modelMode.items.first, .computeMode)
        for query in ["s-mode", "default", "lossless", "exact", "faster"] {
            XCTAssertTrue(SettingsSearch(query: query).matches(.computeMode), query)
        }
        // The retired tier and its dial are not words the page answers to.
        for query in ["extreme", "red dial", "max danger"] {
            XCTAssertFalse(SettingsSearch(query: query).matches(.computeMode), query)
        }
    }

    func testAdvancedSettingsIsTheLastGroupOnTheModelPage() {
        XCTAssertEqual(SettingsSection.model.groups.last, .advancedModel)
        XCTAssertEqual(SettingsGroupID.advancedModel.title, "Advanced Settings")
        XCTAssertEqual(
            SettingsGroupID.advancedModel.items,
            [.advancedControls, .speculation, .draftDepth, .adaptiveDepth, .attentionQuant,
             .kvQuantization, .ngramPrewarm, .profile]
        )
        // A search for a row behind the disclosure shows the switch that opens it.
        XCTAssertTrue(SettingsSearch(query: "block drafter").matches(.speculation))
        XCTAssertEqual(
            SettingsItem.advancedControls.reveals,
            [.speculation, .draftDepth, .adaptiveDepth, .attentionQuant, .kvQuantization, .ngramPrewarm, .profile]
        )
    }

    func testAccessibilityIdentifiersArePinned() {
        // UI automation addresses the controls by these names.
        XCTAssertEqual(ModelControlIdentifier.computeMode, "settings.model.compute-mode")
        XCTAssertEqual(ModelControlIdentifier.overdrive, "settings.model.overdrive")
        XCTAssertEqual(ModelControlIdentifier.ngramTable, "settings.model.ngram-table")
        XCTAssertEqual(ModelControlIdentifier.advancedDisclosure, "settings.model.advanced")
        XCTAssertEqual(ModelControlIdentifier.advancedMode, "settings.model.advanced.mode")
        XCTAssertEqual(ModelControlIdentifier.runtimeReceipt, "system.runtime-receipt")
        XCTAssertEqual(ModelControlIdentifier.computeModeStrip, "live.compute-mode-strip")
    }

    // MARK: Rendering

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

    func testModelControlsRenderInBothAppearances() async {
        await MainActor.run {
            for appearance in [NSAppearance.Name.darkAqua, NSAppearance.Name.aqua] {
                for mode in MTPLXComputeMode.allCases {
                    var selection = mode
                    let control = ChromeSegmentedControl(
                        segments: [
                            .init(id: "default", value: MTPLXComputeMode.lossless, title: MTPLXComputeMode.lossless.title),
                            .init(id: "s-mode", value: MTPLXComputeMode.smodeStandard, title: MTPLXComputeMode.smodeStandard.title),
                        ],
                        selection: Binding(get: { selection }, set: { selection = $0 }),
                        identifier: ModelControlIdentifier.computeMode,
                        label: "Mode"
                    )
                    XCTAssertNotNil(Self.renderHostedView(control, size: CGSize(width: 320, height: 44), appearanceName: appearance))
                    let readout = ModelControlReadout(
                        tag: ModelControlWording.computeModeTag(mode),
                        text: mode.explanation,
                        flag: mode.cliFlagDisplay,
                        identifier: ModelControlIdentifier.computeModeExplanation
                    )
                    XCTAssertNotNil(Self.renderHostedView(readout, size: CGSize(width: 640, height: 90), appearanceName: appearance))
                }
                for controls in MTPLXModelControlsMode.allCases {
                    var expanded = controls == .advanced
                    let header = AdvancedSettingsHeader(
                        expanded: Binding(get: { expanded }, set: { expanded = $0 }),
                        mode: controls,
                        overrideCount: controls == .advanced ? 3 : 0,
                        motionEnabled: false
                    )
                    XCTAssertNotNil(Self.renderHostedView(header, size: CGSize(width: 640, height: 64), appearanceName: appearance))
                }
                for pending in [false, true] {
                    let strip = ComputeModeStrip(pending: pending) {}
                    XCTAssertNotNil(Self.renderHostedView(strip, size: CGSize(width: 720, height: 44), appearanceName: appearance))
                    XCTAssertNotNil(Self.renderHostedView(strip, size: CGSize(width: 360, height: 64), appearanceName: appearance))
                }
            }
        }
    }

    func testSModeIsNamedByWhatItGivesAndDefaultByWhatItIs() {
        XCTAssertEqual(ModelControlWording.computeModeTag(.lossless), "Exact")
        XCTAssertEqual(ModelControlWording.computeModeTag(.smodeStandard), "Faster")
    }

    // MARK: N-Gram Table wording

    func testNgramTableReadoutStatesTheMemoryCostOfEachChoiceOnA36GBMac() throws {
        // Qwen4-35B-A3B Bare Speed: a 35.3 GB pack with a 12.80 GB table.
        let hint = try XCTUnwrap(NgramTableMemoryHint(packBytes: 35_300_000_000, macBytes: 36 * 1_073_741_824))
        XCTAssertEqual(hint.pinnedGigabytes, 36)
        XCTAssertEqual(hint.streamedGigabytes, 23)
        XCTAssertEqual(hint.macGigabytes, 36)
        XCTAssertTrue(hint.pinnedIsTight)

        let auto = try XCTUnwrap(ModelControlWording.ngramTableDetail(.auto, hint: hint, running: nil))
        XCTAssertEqual(auto.text, "With this pack: about 23 GB in memory from Storage, about 36 GB from RAM.")
        XCTAssertFalse(auto.caution)

        let pinned = try XCTUnwrap(ModelControlWording.ngramTableDetail(.gpu, hint: hint, running: nil))
        XCTAssertEqual(pinned.text, "RAM needs about 36 GB and this Mac has 36 GB. Storage is the safe choice here.")
        XCTAssertTrue(pinned.caution)

        let streamed = try XCTUnwrap(ModelControlWording.ngramTableDetail(.ssd, hint: hint, running: .ssd))
        XCTAssertEqual(streamed.text, "About 23 GB in memory with this pack. Running now: Storage.")
        XCTAssertFalse(streamed.caution)

        // A roomy Mac pins without a caution.
        let roomy = try XCTUnwrap(NgramTableMemoryHint(packBytes: 35_300_000_000, macBytes: 128 * 1_073_741_824))
        XCTAssertFalse(roomy.pinnedIsTight)
        let roomyPinned = try XCTUnwrap(ModelControlWording.ngramTableDetail(.gpu, hint: roomy, running: nil))
        XCTAssertEqual(roomyPinned.text, "About 36 GB in memory with this pack.")
        XCTAssertFalse(roomyPinned.caution)

        // Flash-Next 125B (32 GB table) on 128 GB warns and shows running placement.
        let fn128 = try XCTUnwrap(NgramTableMemoryHint(
            packBytes: 115_061_256_248,
            macBytes: 128 * 1_073_741_824,
            tableGigabytes: NgramTableMemoryHint.tableGigabytes(forFamily: Qwen4Family.flashNext)
        ))
        XCTAssertTrue(fn128.pinnedIsTight)
        let fnCaution = try XCTUnwrap(ModelControlWording.ngramTableDetail(.gpu, hint: fn128, running: .ssd))
        XCTAssertEqual(
            fnCaution.text,
            "RAM needs about 116 GB and this Mac has 128 GB. Storage is the safe choice here. Running now: Storage."
        )
        XCTAssertTrue(fnCaution.caution)

        // A 64 GB Mac keeps part of Bare Speed on the SSD: "About 75 GB in
        // memory with this pack" would be wrong there, the caution is not.
        let fn64 = try XCTUnwrap(NgramTableMemoryHint(
            packBytes: 106_300_000_000,
            macBytes: 64 * 1_073_741_824,
            tableGigabytes: NgramTableMemoryHint.tableGigabytes(forFamily: Qwen4Family.flashNext)
        ))
        XCTAssertEqual(ModelControlWording.ngramTableDetail(.ssd, hint: fn64, running: nil)?.text, "About 75 GB in memory with this pack.")
        XCTAssertNil(ModelControlWording.ngramTableDetail(.ssd, hint: fn64, running: nil, partlyOnSSD: true))
        XCTAssertNil(ModelControlWording.ngramTableDetail(.auto, hint: fn64, running: nil, partlyOnSSD: true))
        XCTAssertEqual(
            ModelControlWording.ngramTableDetail(.gpu, hint: fn64, running: nil, partlyOnSSD: true)?.text,
            "RAM needs about 107 GB and this Mac has 64 GB. Storage is the safe choice here."
        )

        // On a 256 GB Mac, Flash-Next pins cleanly with no caution.
        let fn256 = try XCTUnwrap(NgramTableMemoryHint(
            packBytes: 115_061_256_248,
            macBytes: 256 * 1_073_741_824,
            tableGigabytes: NgramTableMemoryHint.tableGigabytes(forFamily: Qwen4Family.flashNext)
        ))
        XCTAssertFalse(fn256.pinnedIsTight)
        let fnRoomy = try XCTUnwrap(ModelControlWording.ngramTableDetail(.gpu, hint: fn256, running: nil))
        XCTAssertFalse(fnRoomy.caution)

        // A pack of unknown size says nothing rather than guess.
        XCTAssertNil(NgramTableMemoryHint(packBytes: 0, macBytes: 36 * 1_073_741_824))
        XCTAssertNil(ModelControlWording.ngramTableDetail(.auto, hint: nil, running: nil))
    }

    // MARK: Draft store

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

            // An unrelated pending edit stays intact when the Live tab's
            // "Switch to Default" applies at once.
            drafts.draft.port = 8123
            XCTAssertTrue(drafts.hasUnsavedChanges)
            drafts.commitImmediateComputeMode(.lossless)
            XCTAssertEqual(drafts.draft.computeMode, MTPLXComputeMode.lossless.rawValue)
            XCTAssertEqual(drafts.lastSynced.computeMode, MTPLXComputeMode.lossless.rawValue)
            XCTAssertEqual(drafts.draft.port, 8123)
            XCTAssertTrue(drafts.hasUnsavedChanges)
        }
    }

    func testActiveComputeModePersistsSModeAcrossRelaunchWhenStopped() async {
        await MainActor.run {
            let supportedModel = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
            let store = MTPLXBackendStore(
                configuration: MTPLXAppConfiguration(
                    model: supportedModel,
                    computeMode: MTPLXComputeMode.smodeStandard.rawValue
                )
            )
            XCTAssertEqual(store.activeComputeMode, .smodeStandard)
            XCTAssertTrue(store.activeComputeMode.isSMode)

            // A configuration that still names the retired tier is S-Mode on supported models.
            let retired = MTPLXBackendStore(
                configuration: MTPLXAppConfiguration(model: supportedModel, computeMode: "smode_extreme")
            )
            XCTAssertEqual(retired.activeComputeMode, .smodeStandard)

            // Switching to an unsupported model stays on Default without wiping saved preference.
            let unsupported = MTPLXBackendStore(
                configuration: MTPLXAppConfiguration(
                    model: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
                    computeMode: MTPLXComputeMode.smodeStandard.rawValue
                )
            )
            XCTAssertEqual(unsupported.activeComputeMode, .lossless)
            XCTAssertFalse(unsupported.activeComputeMode.isSMode)
            XCTAssertEqual(unsupported.configuration.computeMode, MTPLXComputeMode.smodeStandard.rawValue)

            let losslessStore = MTPLXBackendStore(configuration: MTPLXAppConfiguration(model: supportedModel))
            XCTAssertEqual(losslessStore.activeComputeMode, .lossless)
            XCTAssertFalse(losslessStore.activeComputeMode.isSMode)
        }
    }

    // MARK: Runtime receipt

    private func health(_ extra: String) throws -> HealthPayload {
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

    func testReceiptShowsTwoDashesBeforeTheFirstRoundAndNeverOneHundred() throws {
        let idle = try health("""
          "native_engine_active": true, "native_engine_version": "3.0.0", "native_engine_api": 2,
          "native_engine": {"active": true, "api": 2, "sites": {"qwen4_verify": {"native": 0}}},
          "prefill_native_steps": 0, "prefill_total_steps": 0, "prefill_native_pct": null,
          "draft_native_rounds": 0, "draft_total_rounds": 0, "draft_native_pct": 100.0,
          "verify_native_rounds": 0, "verify_total_rounds": 0, "verify_native_pct": 100.0,
          "native_round_pct": 100.0, "decline_counters": {},
          "energy_source": "unavailable", "energy_joules": null
        """)
        let readout = RuntimeReceiptReadout(health: idle, activeComputeMode: .lossless)
        XCTAssertEqual(readout.stages.map(\.id), ["native-rounds", "prefill", "draft", "verify"])
        XCTAssertEqual(readout.stages.map(\.value), ["--", "--", "--", "--"])
        XCTAssertTrue(readout.stages.allSatisfy { $0.fraction == nil && !$0.isShort })
        XCTAssertFalse(readout.stages.contains { $0.value.contains("100") })
        XCTAssertTrue(readout.fallbacks.isEmpty)
        XCTAssertEqual(readout.engineVersion, "3.0.0")
        // Energy is shown only when it is measured.
        XCTAssertNil(readout.energy)
        XCTAssertNil(readout.energyPerToken)
        XCTAssertEqual(readout.settings.map(\.label), ["Mode"])
        XCTAssertEqual(readout.settings.first?.value, "Default")
    }

    func testReceiptListsEachStageTheFallbacksAndWhatTheDaemonRunsAs() throws {
        let busy = try health("""
          "native_engine_active": true, "native_engine_version": "3.0.0", "native_engine_api": 2,
          "native_engine": {"active": true, "api": 2, "sites": {"qwen4_verify": {"native": 10}}},
          "prefill_native_steps": 64, "prefill_total_steps": 64, "prefill_native_pct": 100.0,
          "draft_native_rounds": 180, "draft_total_rounds": 200, "draft_native_pct": 90.0,
          "verify_native_rounds": 199, "verify_total_rounds": 200, "verify_native_pct": 99.5,
          "decline_counters": {"a": 9, "b": 7, "c": 5, "d": 3, "e": 2, "f": 1, "zero": 0},
          "smode_runtime": {
            "mode": "smode_std", "speculation_active": "mtp", "attention_quant_active": "hc-q8",
            "kv_quant_active": "off", "ngram_table_active": "gpu"
          },
          "energy_source": "ioreport", "energy_joules": 12.4
        """)
        let readout = RuntimeReceiptReadout(health: busy, activeComputeMode: .smodeStandard, joulesPerToken: 0.2847)
        XCTAssertTrue(readout.nativeEngineActive)
        XCTAssertEqual(readout.stages.map(\.value), ["90.0%", "100.0%", "90.0%", "99.5%"])
        // Native rounds is the weaker of draft and verify, and it is drawn as short.
        XCTAssertEqual(readout.stages.map(\.isShort), [true, false, true, false])
        XCTAssertEqual(readout.stages[1].fraction, 1.0)

        XCTAssertEqual(readout.fallbacks.map(\.reason), ["a", "b", "c", "d"])
        XCTAssertEqual(readout.fallbacks.map(\.count), ["9", "7", "5", "3"])
        XCTAssertEqual(readout.moreFallbacks, 2)

        XCTAssertEqual(
            readout.settings.map(\.label),
            ["Mode", "Speculation", "Attention quant", "KV cache quant", "N-Gram Table"]
        )
        XCTAssertEqual(readout.settings.map(\.value), ["S-Mode", "mtp", "hc-q8", "off", "RAM"])
        XCTAssertEqual(readout.energy, "12.40 J (IOREPORT)")
        // The engine's own figure. 12.4 J is everything since the start, the
        // time without an answer included: over one answer's tokens it was
        // shown as 4.346 J/tok where 0.285 was right.
        XCTAssertEqual(readout.energyPerToken, "0.285 J/tok")
        XCTAssertNil(RuntimeReceiptReadout(health: busy, activeComputeMode: .lossless).energyPerToken)
    }

    /// 26 December: agents that came eight seconds after a start read
    /// "Fallbacks: recording 21, verifying 17" in the warning color.
    func testFirstRoundsOfASizeAreNoFallbacksAndTheEngineSaysHowFarItIs() throws {
        func receipt(_ declines: String, plan: String, native: Int = 1118) throws -> RuntimeReceiptReadout {
            try RuntimeReceiptReadout(health: health("""
              "native_engine_active": true, "native_engine_version": "0.7.0", "native_engine_api": 2,
              "native_engine": {"active": true, "api": 2, "sites": {"qwen4_verify": {"native": 10}}},
              "prefill_total_steps": 40, "prefill_native_pct": 100.0,
              "draft_total_rounds": 667, "draft_native_pct": 97.6012,
              "verify_total_rounds": 1140, "verify_native_pct": \(Double(native) * 100 / 1140),
              "decline_counters": {\(declines)},
              "startup": {"warmup": {"background": \(plan)}}
            """), activeComputeMode: .lossless)
        }
        func plan(_ state: String, _ steps: String...) -> String {
            let rows = steps.map { step in
                let parts = step.split(separator: " ")
                return #"{"kind":"\#(parts[0])","state":"\#(parts[1])"}"#
            }
            return #"{"mode":"background","state":"\#(state)","steps":[\#(rows.joined(separator: ","))]}"#
        }
        let agents = #""recording": 21, "verifying": 17"#
        let waiting = plan("running", "rehearsal ok", "rehearsal incomplete", "picture failed", "lane waiting_idle", "rehearsal pending", "ladder pending")

        let early = try receipt(agents, plan: waiting)
        XCTAssertEqual(early.gettingReady, "3 of 5")
        XCTAssertEqual(early.firstTimeRounds, "38")
        XCTAssertTrue(early.fallbacks.isEmpty)
        XCTAssertEqual(early.stages.map(\.value), ["97.6%", "100.0%", "97.6%", "98.1%"])
        XCTAssertFalse(early.stages.contains(where: \.isShort), "nothing is wrong, so nothing wears the warning color")

        // Only the prompt ladder is left, or the plan was given up: no more "getting ready".
        for over in [plan("running", "rehearsal ok", "ladder waiting_idle"), plan("done", "rehearsal ok"),
                     plan("abandoned_busy", "rehearsal pending"), "null", "7"] {
            let later = try receipt(agents, plan: over)
            XCTAssertNil(later.gettingReady, over)
            XCTAssertEqual(later.firstTimeRounds, "38")
        }

        // A real fallback beside them keeps its name, its count and its color.
        let real = try receipt(agents + #", "unavailable": 30"#, plan: waiting, native: 1088)
        XCTAssertEqual(real.fallbacks.map(\.reason), ["unavailable"])
        XCTAssertEqual(real.firstTimeRounds, "38")
        XCTAssertEqual(real.stages.map(\.isShort), [true, false, true, true])
        // So do rounds that ran outside the engine and that nothing explains.
        XCTAssertTrue(try receipt(agents, plan: waiting, native: 1088).stages.contains(where: \.isShort))
        // And an engine that never stops recording: that is no first time any more.
        let forever = try receipt(#""recording": 300, "verifying": 200"#, plan: "null", native: 656)
        XCTAssertNil(forever.firstTimeRounds)
        XCTAssertEqual(forever.fallbacks.map(\.reason), ["recording", "verifying"])
        XCTAssertEqual(forever.stages.map(\.isShort), [true, false, true, true])
    }

    func testRuntimeReceiptRendersForBothEngineStates() async throws {
        let active = try health("""
          "native_engine_active": true, "native_engine_version": "3.0.0", "native_engine_api": 2,
          "native_engine": {"active": true, "api": 2, "sites": {"qwen4_verify": {"native": 10}}},
          "draft_total_rounds": 50, "draft_native_pct": 100.0,
          "verify_total_rounds": 50, "verify_native_pct": 98.0,
          "decline_counters": {"warmup": 1},
          "energy_source": "ioreport", "energy_joules": 2.5
        """)
        let fallback = try health("""
          "native_engine_active": false, "compute_mode": "lossless",
          "energy_source": "unavailable", "energy_joules": null
        """)
        XCTAssertTrue(active.effectiveNativeEngineActive)
        XCTAssertFalse(fallback.effectiveNativeEngineActive)
        XCTAssertFalse(RuntimeReceiptReadout(health: fallback, activeComputeMode: .lossless).nativeEngineActive)

        await MainActor.run {
            for appearance in [NSAppearance.Name.darkAqua, NSAppearance.Name.aqua] {
                for width in [CGFloat(920), 420] {
                    XCTAssertNotNil(Self.renderHostedView(
                        RuntimeReceiptHUD(health: active, activeComputeMode: .smodeStandard, joulesPerToken: 0.285),
                        size: CGSize(width: width, height: 260),
                        appearanceName: appearance
                    ))
                    XCTAssertNotNil(Self.renderHostedView(
                        RuntimeReceiptHUD(health: fallback, activeComputeMode: .lossless),
                        size: CGSize(width: width, height: 200),
                        appearanceName: appearance
                    ))
                }
            }
        }
    }
}
