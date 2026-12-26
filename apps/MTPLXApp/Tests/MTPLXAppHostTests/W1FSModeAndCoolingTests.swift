import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The S-Mode dial, the S-Mode crimson that outlines and never recolors,
/// the truthful block drafter readout, the reasoning effort that must
/// survive unrelated commits, and the four cooling tiers with Overdrive
/// above Max.
@MainActor
final class W1FSModeAndCoolingTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        MainActor.assumeIsolated { Brand.setSModeActive(false) }
        super.tearDown()
    }

    // MARK: Helpers

    private static func luminance(_ hex: UInt32) -> Double {
        func channel(_ value: UInt32) -> Double {
            let c = Double(value) / 255.0
            return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
        }
        return 0.2126 * channel((hex >> 16) & 0xFF)
            + 0.7152 * channel((hex >> 8) & 0xFF)
            + 0.0722 * channel(hex & 0xFF)
    }

    private static func contrast(_ a: UInt32, _ b: UInt32) -> Double {
        let (la, lb) = (luminance(a), luminance(b))
        return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
    }

    /// Renders `view` in `host` (a fresh one when nil) and returns it with
    /// the bitmap, so a second call can draw the same mounted view again.
    private static func render<V: View>(
        _ view: V,
        size: CGSize,
        appearance: NSAppearance.Name = .darkAqua,
        in host: NSHostingView<V>? = nil
    ) -> (host: NSHostingView<V>, bitmap: NSBitmapImageRep)? {
        let host = host ?? NSHostingView(rootView: view)
        host.appearance = NSAppearance(named: appearance)
        host.frame = CGRect(origin: .zero, size: size)
        host.layoutSubtreeIfNeeded()
        guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return nil }
        host.cacheDisplay(in: host.bounds, to: bitmap)
        return (host, bitmap)
    }

    private static func rgb(_ bitmap: NSBitmapImageRep, x: Int, y: Int) -> (r: Double, g: Double, b: Double)? {
        guard let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { return nil }
        return (Double(color.redComponent), Double(color.greenComponent), Double(color.blueComponent))
    }

    /// True when any pixel is clearly red: strong red, weak green and blue.
    private static func hasCrimson(_ bitmap: NSBitmapImageRep) -> Bool {
        for y in 0..<bitmap.pixelsHigh {
            for x in 0..<bitmap.pixelsWide {
                guard let p = rgb(bitmap, x: x, y: y) else { continue }
                if p.r > 0.7, p.g < 0.45, p.b < 0.45 { return true }
            }
        }
        return false
    }

    private func health(_ extra: String) throws -> HealthPayload {
        let json = """
        {
          "ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
          "load_mtp": true, "mtp_enabled": true, "depth": 2, "profile": {},
          "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen4"
          \(extra.isEmpty ? "" : "," + extra)
        }
        """
        return try JSONDecoder().decode(HealthPayload.self, from: Data(json.utf8))
    }

    /// A store on a throwaway settings file, with no engine running.
    private func stoppedBackend(
        _ configuration: MTPLXAppConfiguration
    ) throws -> (backend: MTPLXBackendStore, settings: MTPLXSettingsStore, cleanup: () -> Void) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-w1f-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let settings = MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        try settings.save(configuration)
        let backend = MTPLXBackendStore(configuration: configuration, settingsStore: settings)
        return (backend, settings, { try? FileManager.default.removeItem(at: root) })
    }

    // MARK: S-Mode accent (D-16)

    func testSModeAccentIsTheCalibratedCrimsonAndHoldsFiveToOne() {
        XCTAssertEqual(BrandPalette.dark.sModeAccent.hex, 0xF25555)
        XCTAssertEqual(BrandPalette.light.sModeAccent.hex, 0xC42323)

        let surfaces: [(String, KeyPath<BrandPalette, BrandPalette.Tone>)] = [
            ("bgOuter", \.bgOuter), ("bgMid", \.bgMid), ("bgInner", \.bgInner),
            ("cardSurface", \.cardSurface), ("raisedSurface", \.raisedSurface),
            ("panelSurfaceTop", \.panelSurfaceTop), ("panelSurfaceBottom", \.panelSurfaceBottom),
            ("floorCenter", \.floorCenter),
        ]
        for (name, palette) in [("dark", BrandPalette.dark), ("light", BrandPalette.light)] {
            for (surface, key) in surfaces {
                let ratio = Self.contrast(palette.sModeAccent.hex, palette[keyPath: key].hex)
                XCTAssertGreaterThanOrEqual(ratio, 5.0, "\(name) accent on \(surface): \(ratio)")
            }
            // The floor's vignette edge is never painted on directly; it
            // still holds text contrast.
            XCTAssertGreaterThanOrEqual(
                Self.contrast(palette.sModeAccent.hex, palette.floorEdge.hex), 4.5, "\(name) floorEdge"
            )
            // The sheen's stops read as large type on every surface.
            for stop in [palette.sModeSheenBright, palette.sModeSheenDeep] {
                for (surface, key) in surfaces + [("floorEdge", \.floorEdge)] {
                    let ratio = Self.contrast(stop.hex, palette[keyPath: key].hex)
                    XCTAssertGreaterThanOrEqual(ratio, 3.0, "\(name) sheen on \(surface): \(ratio)")
                }
            }
        }
        // White on the light crimson fill (a prominent button) is legible.
        XCTAssertGreaterThanOrEqual(
            Self.contrast(BrandPalette.light.onAccent.hex, BrandPalette.light.sModeAccent.hex), 4.5
        )
    }

    /// S-Mode never recolors the app: the accent, the chrome sheen and
    /// every standard control stay steel while it is the active mode.
    func testTheAccentStaysSteelInSMode() {
        let sheenInDefault = Brand.chromeAccentStops
        for active in [false, true, false] {
            Brand.setSModeActive(active)
            XCTAssertEqual(Brand.isSModeActive, active)
            XCTAssertEqual(Brand.accentChrome, Brand.steel)
            XCTAssertEqual(Color.mtplxAccent, Brand.steel)
            XCTAssertEqual(Brand.chromeAccentStops, sheenInDefault)
        }
        XCTAssertNotEqual(Brand.sModeRed, Brand.steel)
    }

    /// A view that is on screen and names the accent stays steel when the
    /// mode flips: what the founder ruled out was red replacing the white.
    func testAMountedAccentViewDoesNotTurnRedWhenTheModeFlips() throws {
        struct Swatch: View {
            var body: some View { Rectangle().fill(Brand.accentChrome) }
        }
        Brand.setSModeActive(false)
        let size = CGSize(width: 24, height: 24)
        let first = try XCTUnwrap(Self.render(Swatch(), size: size))
        let steel = try XCTUnwrap(Self.rgb(first.bitmap, x: 12, y: 12))
        XCTAssertEqual(steel.r, 0xC8 / 255.0, accuracy: 0.02)
        XCTAssertEqual(steel.b, 0xD5 / 255.0, accuracy: 0.02)

        Brand.setSModeActive(true)
        RunLoop.main.run(until: Date().addingTimeInterval(0.1))
        let second = try XCTUnwrap(Self.render(Swatch(), size: size, in: first.host))
        let still = try XCTUnwrap(Self.rgb(second.bitmap, x: 12, y: 12))
        XCTAssertEqual(still.r, steel.r, accuracy: 0.005)
        XCTAssertEqual(still.g, steel.g, accuracy: 0.005)
        XCTAssertEqual(still.b, steel.b, accuracy: 0.005)
        XCTAssertFalse(Self.hasCrimson(second.bitmap))
    }

    /// S-Mode is a crimson rule outside the surface: the surface keeps its
    /// own color to its own edge, a clear gap follows, then the rule. It
    /// takes no part in layout and is gone in Default.
    func testTheSModeOutlineSitsOutsideTheSurfaceAndMovesNoLayout() throws {
        struct Plate: View {
            let outlined: Bool
            var body: some View {
                // A 40 pt white plate with 10 pt of room around it.
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(Color.white)
                    .frame(width: 40, height: 40)
                    .sModeOutline(RoundedRectangle(cornerRadius: 8, style: .continuous), isOn: outlined)
                    .padding(10)
                    .background(Color.black)
            }
        }
        let size = CGSize(width: 60, height: 60)
        XCTAssertEqual(
            NSHostingView(rootView: Plate(outlined: true)).fittingSize,
            NSHostingView(rootView: Plate(outlined: false)).fittingSize
        )

        let off = try XCTUnwrap(Self.render(Plate(outlined: false), size: size))
        XCTAssertFalse(Self.hasCrimson(off.bitmap))

        let on = try XCTUnwrap(Self.render(Plate(outlined: true), size: size))
        let scale = on.bitmap.pixelsWide / Int(size.width)
        func pixel(_ x: Double, _ y: Double) throws -> (r: Double, g: Double, b: Double) {
            try XCTUnwrap(Self.rgb(on.bitmap, x: Int(x * Double(scale)), y: Int(y * Double(scale))))
        }
        // The plate is still white, at its center and just inside its edge.
        for point in [(30.0, 30.0), (11.0, 30.0)] {
            let p = try pixel(point.0, point.1)
            XCTAssertGreaterThan(min(p.r, p.g, p.b), 0.95, "plate at \(point)")
        }
        // 1 pt outside the plate's left edge: the gap, still the backdrop.
        let gap = try pixel(9.0, 30.0)
        XCTAssertLessThan(max(gap.r, gap.g, gap.b), 0.2)
        // 2.75 pt outside: the middle of the 1.5 pt rule.
        let rule = try pixel(7.25, 30.0)
        XCTAssertGreaterThan(rule.r, 0.7)
        XCTAssertLessThan(rule.g, 0.45)
        XCTAssertLessThan(rule.b, 0.45)
    }

    // MARK: The dial (D-15)

    func testTheDialHasTwoDetentsEitherSideOfStraightUp() {
        XCTAssertEqual(MTPLXComputeMode.allCases, [.lossless, .smodeStandard])
        XCTAssertEqual(SModeRedDialView.angle(for: .lossless).degrees, -45)
        XCTAssertEqual(SModeRedDialView.angle(for: .smodeStandard).degrees, 45)
        XCTAssertEqual(SModeRedDialView.tint(for: .lossless), Brand.steel)
        XCTAssertEqual(SModeRedDialView.tint(for: .smodeStandard), Brand.sModeRed)
        // A drag picks a side only past the dead zone.
        XCTAssertNil(SModeRedDialView.detent(forDragTranslation: 3))
        XCTAssertNil(SModeRedDialView.detent(forDragTranslation: -3))
        XCTAssertEqual(SModeRedDialView.detent(forDragTranslation: 20), .smodeStandard)
        XCTAssertEqual(SModeRedDialView.detent(forDragTranslation: -20), .lossless)
        XCTAssertEqual(InferenceParamsOverlay.computeModeIdentifier, "model-controls.compute-mode")
        // The dial's own words exist; the retired dial's do not come back.
        XCTAssertEqual(tr("S-Mode Dial"), "S-Mode Dial")
        XCTAssertEqual(tr("Compute Mode"), "Compute Mode")
    }

    /// Default draws in steel with no red anywhere; S-Mode draws its detent
    /// in crimson. In both looks, at the width the popover gives it.
    func testTheDialDrawsSteelOnDefaultAndCrimsonOnSMode() throws {
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            for mode in MTPLXComputeMode.allCases {
                var selection = mode
                let dial = SModeRedDialView(
                    mode: Binding(get: { selection }, set: { selection = $0 }),
                    identifier: "test.dial",
                    motionEnabled: false
                )
                .frame(width: 312, height: 52)
                .background(Brand.raisedSurface)
                let drawn = try XCTUnwrap(
                    Self.render(dial, size: CGSize(width: 312, height: 52), appearance: appearance)
                )
                XCTAssertEqual(
                    Self.hasCrimson(drawn.bitmap), mode.isSMode,
                    "\(appearance.rawValue) \(mode.rawValue)"
                )
            }
        }
    }

    // MARK: Block drafter truth (D-17)

    func testBlockDrafterReadsItsWidthAndNeverAnMTPDepth() throws {
        XCTAssertEqual(BlockDrafterReadout.widthText(blockSize: 4), "4")
        XCTAssertEqual(BlockDrafterReadout.widthText(activeWidth: 8, blockSize: 4), "8")
        XCTAssertEqual(BlockDrafterReadout.widthText(lastCounts: ["4": 90, "8": 12, "16": 0]), "4-8")
        XCTAssertEqual(BlockDrafterReadout.widthText(requestCounts: ["4": 7], lastCounts: ["8": 3]), "4")
        XCTAssertEqual(BlockDrafterReadout.widthText(candidates: [4, 8, 16]), "4-16")
        XCTAssertNil(BlockDrafterReadout.widthText())

        let drafting = try health("""
          "smode_runtime": {
            "mode": "smode_std", "speculation_active": "block-drafter",
            "attention_quant_active": "hc-q8", "block_size": 4, "depth_candidates": [4, 8],
            "active_block_width": 4, "last_verify_width_counts": {"4": 210}
          }
        """)
        let readout = try XCTUnwrap(BlockDrafterReadout(health: drafting, settings: nil))
        XCTAssertEqual(readout.label, "Block Drafter \u{00B7} M=4")
        XCTAssertFalse(readout.label.contains("D2"))

        // The latest request's own widths win over the daemon's last ones.
        let latest = MetricsLatest(values: [
            "generation_mode": .string("block-drafter"),
            "verify_width_counts": .object(["4": .number(40), "8": .number(9)]),
            "mtp_depth": .null,
        ])
        XCTAssertEqual(
            BlockDrafterReadout(health: drafting, settings: nil, latest: latest)?.label,
            "Block Drafter \u{00B7} M=4-8"
        )
        // The settings endpoint alone is enough to know.
        let settings = try JSONDecoder().decode(MutableSettings.self, from: Data("""
          {"generation_mode": "block-drafter", "adaptive_depth_supported": false,
           "block_draft_width": 8, "block_draft_candidates": [4, 8, 16], "draft_control": null}
        """.utf8))
        XCTAssertEqual(settings.blockDraftWidth, 8)
        XCTAssertEqual(settings.adaptiveDepthSupported, false)
        XCTAssertEqual(BlockDrafterReadout(health: nil, settings: settings)?.label, "Block Drafter \u{00B7} M=8")
        // A daemon that names the drafter and no width.
        let bare = try health(#""smode_runtime": {"mode": "smode_std", "speculation_active": "block-drafter"}"#)
        XCTAssertEqual(BlockDrafterReadout(health: bare, settings: nil)?.label, "Block Drafter")
        XCTAssertEqual(BlockDrafterReadout.positionLabel(0), "B1")
    }

    func testMTPLanesGetNoBlockDrafterReadoutAndOlderDaemonsStillDecode() throws {
        // S-Mode drafting with the model's own MTP head keeps its depth, even
        // if an older request in metrics had used block-drafter.
        let staleBlockDraft = MetricsLatest(values: [
            "request_generation_mode": .string("block-drafter"),
            "generation_mode": .string("block-drafter"),
            "block_draft_width": .number(4),
        ])
        let mtp = try health(#""smode_runtime": {"mode": "smode_std", "speculation_active": "mtp"}"#)
        XCTAssertNil(BlockDrafterReadout(health: mtp, settings: MutableSettings(generationMode: "mtp")))
        XCTAssertNil(BlockDrafterReadout(health: mtp, settings: nil, latest: staleBlockDraft))
        XCTAssertNil(BlockDrafterReadout(health: nil, settings: MutableSettings(generationMode: "off"), latest: staleBlockDraft))
        XCTAssertEqual(
            BlockDrafterReadout(health: nil, settings: nil, latest: staleBlockDraft)?.label,
            "Block Drafter \u{00B7} M=4"
        )
        XCTAssertEqual(mtp.effectiveSModeRuntime?.blockDrafterActive, false)
        XCTAssertNil(mtp.effectiveSModeRuntime?.blockSize)
        // A daemon from before any of this.
        let old = try health("")
        XCTAssertNil(old.effectiveSModeRuntime)
        XCTAssertNil(BlockDrafterReadout(health: old, settings: nil))
        let oldSettings = try JSONDecoder().decode(
            MutableSettings.self, from: Data(#"{"generation_mode": "mtp", "depth": 2}"#.utf8)
        )
        XCTAssertNil(oldSettings.blockDraftWidth)
        // A field of the wrong type drops itself, not the whole report.
        let odd = try health(#"""
          "smode_runtime": {"speculation_active": "block_drafter", "block_size": "four",
                            "last_verify_width_counts": [1, 2]}
        """#)
        XCTAssertEqual(odd.effectiveSModeRuntime?.blockDrafterActive, true)
        XCTAssertNil(odd.effectiveSModeRuntime?.blockSize)
        XCTAssertEqual(BlockDrafterReadout(health: odd, settings: nil)?.label, "Block Drafter")
    }

    func testTheAgentLaneNamesTheBlockDrafterInsteadOfADepth() throws {
        let latest = MetricsLatest(values: [
            "request_client_hint": .string("pi"),
            "request_generation_mode": .string("mtp"),
            "mtp_depth": .number(2),
            "request_reasoning_mode": .string("on"),
        ])
        XCTAssertTrue(AgentLaneReadout.text(latest: latest).contains("depth 2"))

        let drafting = try health(#"""
          "smode_runtime": {"mode": "smode_std", "speculation_active": "block-drafter", "block_size": 4}
        """#)
        let readout = try XCTUnwrap(BlockDrafterReadout(health: drafting, settings: nil, latest: latest))
        let lane = AgentLaneReadout.text(latest: latest, blockDrafter: readout)
        XCTAssertTrue(lane.contains("Block Drafter \u{00B7} M=4"), lane)
        XCTAssertFalse(lane.contains("depth"), lane)
        XCTAssertFalse(lane.contains("MTP"), lane)
    }

    // MARK: Reasoning effort (D-18)

    func testAnExplicitEffortIsNeverReplacedByTheFamilyDefault() {
        // The founder's case: the engine reports "auto", xhigh is saved,
        // and the family default is high.
        XCTAssertEqual(
            InferenceParamsOverlay.seededReasoningEffort(live: "auto", saved: "xhigh", familyDefault: "high"),
            "xhigh"
        )
        XCTAssertEqual(
            InferenceParamsOverlay.seededReasoningEffort(live: nil, saved: "xhigh", familyDefault: "high"),
            "xhigh"
        )
        // The running engine's own level comes first.
        XCTAssertEqual(
            InferenceParamsOverlay.seededReasoningEffort(live: "low", saved: "xhigh", familyDefault: "high"),
            "low"
        )
        // Only with nothing live and nothing saved does the default apply.
        XCTAssertEqual(
            InferenceParamsOverlay.seededReasoningEffort(live: " ", saved: nil, familyDefault: "high"),
            "high"
        )
        XCTAssertNil(InferenceParamsOverlay.seededReasoningEffort(live: nil, saved: nil, familyDefault: nil))
    }

    /// Before the first start nothing names a mode, and that start drafts:
    /// the panel said "MTP off" to every new user until a setting was saved.
    func testAFreshInstallDoesNotOpenOnMTPOff() {
        XCTAssertEqual(InferenceParamsOverlay.seededGenerationMode(live: nil, saved: nil), "mtp")
        XCTAssertEqual(InferenceParamsOverlay.seededGenerationMode(live: nil, saved: "ar"), "ar")
        XCTAssertEqual(InferenceParamsOverlay.seededGenerationMode(live: "mtp", saved: "ar"), "mtp")
    }

    /// What one control sends is that control's field and nothing else.
    func testAnAdaptiveDepthCommitCarriesNoReasoningEffort() throws {
        let patch = MTPLXBackendStore.liveSettingsUpdatePatch(from: MutableSettings(adaptivePolicy: "none"))
        let sent = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(patch)) as? [String: Any]
        )
        XCTAssertEqual(Array(sent.keys), ["adaptive_policy"])

        let sampler = MTPLXBackendStore.liveSettingsUpdatePatch(from: MutableSettings(topK: 40))
        let sentSampler = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(sampler)) as? [String: Any]
        )
        XCTAssertEqual(Array(sentSampler.keys), ["top_k"])
    }

    func testASavedXHighSurvivesAnAdaptiveDepthAndASamplerCommit() async throws {
        var configuration = MTPLXAppConfiguration(model: "mtplx-qwen4-35b-a3b-optimized-speed")
        configuration.reasoningEffort = "xhigh"
        configuration.temperature = 1.0
        let context = try stoppedBackend(configuration)
        defer { context.cleanup() }

        try await context.backend.updateLiveSettings(MutableSettings(adaptivePolicy: "none"))
        try await context.backend.updateLiveSettings(MutableSettings(topK: 40))
        let saved = try context.settings.load()
        XCTAssertEqual(saved.reasoningEffort, "xhigh")
        XCTAssertEqual(saved.topK, 40)
        XCTAssertEqual(saved.temperature, 1.0)
        XCTAssertEqual(context.backend.configuration.reasoningEffort, "xhigh")
    }

    func testEffortSurvivesASwitchBetweenModelsThatOfferIt() {
        // Released Qwen 4, dense and mixture-of-experts: xhigh / high / low.
        XCTAssertEqual(ModelPickerOverlay.reasoningEffortKept("xhigh", forFamily: "qwen4_moe", model: "m"), "xhigh")
        XCTAssertEqual(ModelPickerOverlay.reasoningEffortKept("XHigh ", forFamily: "qwen4", model: "m"), "xhigh")
        XCTAssertEqual(ModelPickerOverlay.reasoningEffortKept("xhigh", forFamily: "qwen4_exp", model: "m"), "xhigh")
        // Flash-Next has no "high"; Inkling offers "xhigh"; a model with no levels keeps none.
        XCTAssertNil(ModelPickerOverlay.reasoningEffortKept("high", forFamily: "qwen4_exp", model: "m"))
        XCTAssertEqual(ModelPickerOverlay.reasoningEffortKept("xhigh", forFamily: "inkling2", model: "m"), "xhigh")
        XCTAssertNil(ModelPickerOverlay.reasoningEffortKept("xhigh", forFamily: "qwen3_6", model: "m"))
        XCTAssertNil(ModelPickerOverlay.reasoningEffortKept(nil, forFamily: "qwen4_moe", model: "m"))

        // Through a cross-family switch (Flash-Next -> 35B-A3B): sampler resets; effort stays.
        var config = MTPLXAppConfiguration(model: "mtplx-qwen4-35b-a3b-optimized-speed")
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: config.model), "qwen4_moe")
        config.liveSettingsModelFamily = "qwen4_exp"
        config.reasoningEffort = "xhigh"
        config.temperature = 0.3
        ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: nil)
        XCTAssertEqual(config.reasoningEffort, "xhigh")
        XCTAssertNil(config.temperature)
        XCTAssertEqual(config.liveSettingsModelFamily, "qwen4_moe")

        // Between released Qwen 4 scopes ("qwen4" <-> "qwen4_moe"): settings stay compatible.
        var released = MTPLXAppConfiguration(model: "mtplx-qwen4-35b-a3b-optimized-speed")
        released.liveSettingsModelFamily = "qwen4"
        released.reasoningEffort = "xhigh"
        released.temperature = 0.3
        ModelPickerOverlay.normalizeModelScopedDefaults(&released, previousModel: nil)
        XCTAssertEqual(released.reasoningEffort, "xhigh")
        XCTAssertEqual(released.temperature, 0.3)
        XCTAssertEqual(released.liveSettingsModelFamily, "qwen4_moe")
    }

    func testEffortRestoresAfterHopThroughModelWithoutEffortLevels() {
        // S5-7 P2: Qwen 4 (xhigh) -> Qwen 3.6 35B -> Qwen 4 Bare Speed.
        let qwen4OptQ = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality"
        let qwen36 = "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed"
        let qwen4Bare = "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed"

        var config = MTPLXAppConfiguration(model: qwen36)
        config.liveSettingsModelFamily = "qwen4_moe"
        config.reasoningEffort = "xhigh"
        ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: qwen4OptQ)
        XCTAssertNil(config.reasoningEffort, "Qwen 3.6 has no effort levels")
        XCTAssertEqual(config.reasoningEffortByFamily["qwen4"], "xhigh")

        config.model = qwen4Bare
        ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: qwen36)
        XCTAssertEqual(config.reasoningEffort, "xhigh", "Returning to Qwen 4 restores xhigh")

        // Explicitly clearing effort on Qwen 4 before hopping does not resurrect xhigh.
        config.reasoningEffort = nil
        config.model = qwen36
        ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: qwen4Bare)
        XCTAssertNil(config.reasoningEffortByFamily["qwen4"])

        config.model = qwen4OptQ
        ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: qwen36)
        XCTAssertNil(config.reasoningEffort)
    }

    func testRunningSModeDialRemainsEnabledWhenServerReportsCoarseQwen4() {
        // S5-7 P1: live server emits model_family "qwen4" for Qwen 4 35B-A3B.
        let barePath = "/models/Qwen4-35B-A3B-MTPLX-Bare-Speed-v5-LM4-GPTQ"
        XCTAssertEqual(
            InferenceParamsOverlay.effectiveSModeFamily(
                reportedFamily: "qwen4",
                configuredFamily: "qwen4_moe",
                liveModelRef: barePath
            ),
            "qwen4_moe"
        )
        XCTAssertTrue(
            InferenceParamsOverlay.resolveSModeSupported(
                engineUp: true,
                healthSModeSupported: nil,
                reportedFamily: "qwen4",
                configuredFamily: "qwen4_moe",
                liveModelRef: barePath,
                activeComputeMode: .smodeStandard,
                blockDrafterActive: true,
                hasLocalDrafter: false,
                hasOptionalDrafter: false
            )
        )
        // Also supported when running lossless on Qwen 4 35B-A3B with coarse "qwen4".
        XCTAssertTrue(
            InferenceParamsOverlay.resolveSModeSupported(
                engineUp: true,
                healthSModeSupported: nil,
                reportedFamily: "qwen4",
                configuredFamily: "qwen4_moe",
                liveModelRef: barePath,
                activeComputeMode: .lossless,
                blockDrafterActive: false,
                hasLocalDrafter: false,
                hasOptionalDrafter: false
            )
        )
        // True dense Qwen 4 without a drafter stays gated off.
        XCTAssertFalse(
            InferenceParamsOverlay.resolveSModeSupported(
                engineUp: true,
                healthSModeSupported: nil,
                reportedFamily: "qwen4",
                configuredFamily: "qwen4",
                liveModelRef: "/models/Qwen4-9B-MTPLX-Optimized-Speed",
                activeComputeMode: .lossless,
                blockDrafterActive: false,
                hasLocalDrafter: false,
                hasOptionalDrafter: false
            )
        )
        // Dense Qwen 4 WITH a local drafter is allowed.
        XCTAssertTrue(
            InferenceParamsOverlay.resolveSModeSupported(
                engineUp: true,
                healthSModeSupported: nil,
                reportedFamily: "qwen4",
                configuredFamily: "qwen4",
                liveModelRef: "/models/Qwen4-9B-MTPLX-Optimized-Speed",
                activeComputeMode: .lossless,
                blockDrafterActive: false,
                hasLocalDrafter: true,
                hasOptionalDrafter: false
            )
        )
        // Explicit server denial always wins.
        XCTAssertFalse(
            InferenceParamsOverlay.resolveSModeSupported(
                engineUp: true,
                healthSModeSupported: false,
                reportedFamily: "qwen4",
                configuredFamily: "qwen4_moe",
                liveModelRef: barePath,
                activeComputeMode: .smodeStandard,
                blockDrafterActive: true,
                hasLocalDrafter: true,
                hasOptionalDrafter: true
            )
        )
        // Qwen 3.6 stays gated off.
        XCTAssertFalse(
            InferenceParamsOverlay.resolveSModeSupported(
                engineUp: false,
                healthSModeSupported: nil,
                reportedFamily: "qwen3_6",
                configuredFamily: "qwen3_6"
            )
        )
    }

    // MARK: Cooling tiers (D-21)

    func testCoolingOffersPlainFanTiersAndMigratesLegacyOverdriveToMax() {
        XCTAssertEqual(MTPLXFanMode.offered(fanless: false), [.default, .smart, .max])
        XCTAssertFalse(MTPLXFanMode.offered(fanless: false).contains(.overdrive))
        XCTAssertFalse(FanModeToggle.offeredTiers.contains(.overdrive))
        XCTAssertEqual(MTPLXFanMode.offered(fanless: false).map(\.title), ["Default", "Smart", "Max"])
        XCTAssertEqual(MTPLXFanMode.normalized("overdrive"), .max)
        XCTAssertEqual(MTPLXFanMode.normalized(" Overdrive "), .max)
        XCTAssertEqual(MTPLXFanMode.normalized("max"), .max)

        XCTAssertEqual(MTPLXFanMode.allCases.map(\.pinsFansAtMax), [false, false, true, true])
        XCTAssertEqual(MTPLXFanMode.allCases.map(\.overdriveMode), [.off, .off, .off, .off])
        XCTAssertEqual(MTPLXFanMode.overdrive.title, "Max")
        XCTAssertEqual(MTPLXFanMode.overdrive.help, MTPLXFanMode.max.help)
        XCTAssertFalse(MTPLXFanMode.max.help.contains("High Power"))

        // Legacy settings with Overdrive enabled or fan_mode "overdrive" resolve to Max Fans.
        XCTAssertEqual(MTPLXFanMode.tier(fanMode: "max", overdrive: .max), .max)
        XCTAssertEqual(MTPLXFanMode.tier(fanMode: "smart", overdrive: .balanced), .max)
        XCTAssertEqual(MTPLXFanMode.tier(fanMode: "max", overdrive: .off), .max)
        XCTAssertEqual(MTPLXFanMode.tier(fanMode: "smart", overdrive: .off), .smart)
        XCTAssertEqual(MTPLXFanMode.tier(fanMode: "overdrive", overdrive: .off), .max)
    }

    func testCoolingSettingsExcludeOverdriveAndKeepFanControls() {
        XCTAssertEqual(SettingsGroupID.fans.items, [.fanMode, .thermalPolling])
        XCTAssertEqual(SettingsGroupID.modelMode.items.first, .computeMode)
        for query in ["cooling", "fan"] {
            XCTAssertTrue(SettingsSearch(query: query).matches(.fanMode), query)
        }
        XCTAssertFalse(SettingsSearch(query: "overdrive").hasMatches(.cooling))
        XCTAssertFalse(SettingsSearch(query: "overdrive").matches(.fanMode))
        XCTAssertEqual(FanModeToggle.identifier, "cooling.fan-mode")
    }

    func testCoolingTierReadoutNeverRequestsOverdriveRestart() {
        func readout(_ fan: MTPLXFanMode, _ saved: MTPLXOverdriveMode, running: Bool, live: String?) -> CoolingTierReadout {
            CoolingTierReadout(
                effectiveFanMode: fan, configuredOverdrive: saved, daemonRunning: running, liveOverdriveMode: live
            )
        }
        XCTAssertEqual(readout(.overdrive, .max, running: false, live: nil).tier, .max)
        XCTAssertFalse(readout(.overdrive, .max, running: false, live: nil).restartPending)
        XCTAssertEqual(readout(.max, .max, running: true, live: "off").tier, .max)
        XCTAssertFalse(readout(.max, .max, running: true, live: "off").restartPending)
        XCTAssertEqual(readout(.max, .off, running: true, live: "max").tier, .max)
        XCTAssertFalse(readout(.max, .off, running: true, live: "max").restartPending)
        XCTAssertEqual(readout(.smart, .off, running: true, live: "off").tier, .smart)
        XCTAssertFalse(readout(.smart, .off, running: true, live: "off").restartPending)
    }

    /// Picking any fan tier saves that tier cleanly with Overdrive off;
    /// legacy `.overdrive` input normalizes to `.max` with `overdriveMode == .off`.
    func testPickingATierSavesFanModeWithOverdriveAlwaysOff() async throws {
        let context = try stoppedBackend(MTPLXAppConfiguration(fanMode: "smart"))
        defer { context.cleanup() }
        let drafts = SettingsDraftStore(configuration: context.backend.configuration)

        try await CoolingTierCommit.apply(.overdrive, backend: context.backend, drafts: drafts)
        var saved = try context.settings.load()
        XCTAssertEqual(saved.fanMode, "max")
        XCTAssertEqual(saved.overdriveMode, .off)
        XCTAssertEqual(CoolingTierReadout(backend: context.backend).tier, .max)
        XCTAssertFalse(CoolingTierReadout(backend: context.backend).restartPending)
        XCTAssertEqual(drafts.draft.overdriveMode, .off)
        XCTAssertFalse(drafts.hasUnsavedChanges, "an immediate pick is not a pending edit")

        try await CoolingTierCommit.apply(.max, backend: context.backend, drafts: drafts)
        saved = try context.settings.load()
        XCTAssertEqual(saved.fanMode, "max")
        XCTAssertEqual(saved.overdriveMode, .off)
        XCTAssertEqual(CoolingTierReadout(backend: context.backend).tier, .max)
        XCTAssertFalse(drafts.hasUnsavedChanges)

        let shown = await InferenceParamsOverlay.applyFanMode(.default, backend: context.backend)
        XCTAssertEqual(shown, .default)
        XCTAssertEqual(try context.settings.load().overdriveMode, .off)
    }

    // MARK: Overdrive card truth (D-21)

    func testAnOverTemperatureReleaseSaysTheFansAreStillHeld() throws {
        let overtemp = OverdriveHealth(
            mode: "max", activeTier: "stock", gpuFreqMHz: 900, maxFreqMHz: 1620, midFreqMHz: 1278,
            floorFreqMHz: 636, dieTempC: 93.4, fanRPM: 7826, thermalGuardState: "emergency_released",
            powermodePausedByGuard: true,
            fanMaxRPM: 7826, fanMode: "overdrive", tempSensor: "TCMb", gpuPowerW: 11.88,
            emergencyCause: "overtemp_emergency", recoveryRemainingS: 23.2
        )
        let readout = try XCTUnwrap(OverdriveReadout(overtemp, thermalPressureLevel: "heavy"))
        XCTAssertEqual(readout.guardState, "High Power paused, fans holding Max")
        XCTAssertNotEqual(readout.guardState, "Back on Apple's defaults")
        XCTAssertEqual(readout.recovery, "High Power returns in about 24 s")
        XCTAssertEqual(readout.clock, Format.integer(900))
        XCTAssertEqual(readout.clockCeiling, Format.integer(1620))
        XCTAssertEqual(readout.clockShare, "56%")
        XCTAssertEqual(readout.temperatureSensor, "TCMb")
        XCTAssertEqual(readout.fanRPM, Format.integer(7826))
        XCTAssertEqual(readout.fanCeiling, Format.integer(7826))
        XCTAssertEqual(readout.gpuPower, "11.9")
        XCTAssertEqual(readout.thermalPressure, "Heavy (throttling)")
        XCTAssertTrue(readout.thermalThrottling)
        XCTAssertNil(readout.lowBatteryNotice)

        // When powermode was NOT stepped down (_mutated == false), never claim High Power paused.
        var unmutated = overtemp
        unmutated.powermodePausedByGuard = false
        let cltmReadout = try XCTUnwrap(OverdriveReadout(unmutated, thermalPressureLevel: "heavy"))
        XCTAssertEqual(cltmReadout.guardState, "Apple thermal throttling (High Power still ON)")
        XCTAssertFalse(cltmReadout.highPowerPaused)
        XCTAssertTrue(cltmReadout.appleCltmActive)
        XCTAssertNil(cltmReadout.recovery)

        // A sensor failure hands the fans back too, and says so.
        var sensor = overtemp
        sensor.emergencyCause = "sensor_failure"
        XCTAssertEqual(OverdriveReadout(sensor)?.guardState, "Back on Apple's defaults")
        XCTAssertNil(OverdriveReadout(sensor)?.recovery)

        // When the guard actually stepped powermode down with no explicit cause, fan speed decides.
        let atMax = OverdriveHealth(
            mode: "max", fanRPM: 7700, thermalGuardState: "emergency_released",
            powermodePausedByGuard: true
        )
        XCTAssertEqual(
            OverdriveReadout(atMax, fanMaxRPM: 7826)?.guardState, "High Power paused, fans holding Max"
        )
        let spunDown = OverdriveHealth(
            mode: "max", fanRPM: 2100, thermalGuardState: "emergency_released",
            powermodePausedByGuard: true
        )
        XCTAssertEqual(OverdriveReadout(spunDown, fanMaxRPM: 7826)?.guardState, "Back on Apple's defaults")
    }

    func testTheCardNeverClaimsToSetTheClockAndTheBatteryNoticeIsRare() throws {
        // Every word the card can say about the clock is a reading.
        for text in [tr("GPU clock"), tr("set by macOS"), tr("High Power paused, fans holding Max"),
                     tr("High Power returns in about %lld s", 5), MTPLXFanMode.overdrive.help] {
            let lowered = text.lowercased()
            for claim in ["locked", "locks the", "unlock", "overclock", "holds the clock", "sets the clock"] {
                XCTAssertFalse(lowered.contains(claim), "\(claim) in: \(text)")
            }
        }
        XCTAssertEqual(tr("set by macOS"), "set by macOS")

        func notice(_ source: String?, _ pct: Double?) -> String? {
            OverdriveReadout(OverdriveHealth(mode: "max", powerSource: source, batteryPct: pct))?.lowBatteryNotice
        }
        XCTAssertEqual(notice("battery", 6), "Battery at 6%. macOS limits power until it charges.")
        XCTAssertEqual(notice("battery", 10), "Battery at 10%. macOS limits power until it charges.")
        XCTAssertNil(notice("battery", 11))
        XCTAssertNil(notice("ac", 3), "only on battery")
        XCTAssertNil(notice("battery", nil))
        XCTAssertNil(notice(nil, 4))
    }

    func testTheNewOverdriveFieldsDecodeLenientlyAndOlderReportsStillRead() throws {
        let full = try JSONDecoder().decode(OverdriveHealth.self, from: Data("""
          {"mode": "max", "fan_rpm": 7826, "fan_max_rpm": 7826.0, "fan_mode": "overdrive",
           "temp_sensor": "TCMb", "gpu_power_w": 28.4, "emergency_cause": "overtemp_emergency",
           "recovery_remaining_s": 12, "power_source": "battery", "battery_pct": 6}
        """.utf8))
        XCTAssertEqual(full.fanMaxRPM, 7826)
        XCTAssertEqual(full.tempSensor, "TCMb")
        XCTAssertEqual(full.gpuPowerW, 28.4)
        XCTAssertTrue(full.fansHeldAtMax)
        XCTAssertTrue(full.isOnLowBattery)

        let base = try JSONDecoder().decode(OverdriveHealth.self, from: Data("""
          {"mode": "max", "active_tier": "max", "gpu_freq_mhz": 1578, "fan_rpm": 3200,
           "thermal_guard_state": "normal", "battery_pct": "low", "fan_max_rpm": []}
        """.utf8))
        XCTAssertEqual(base.gpuFreqMHz, 1578)
        XCTAssertNil(base.fanMaxRPM)
        XCTAssertNil(base.batteryPct)
        XCTAssertFalse(base.fansHeldAtMax)
        XCTAssertFalse(base.isOnLowBattery)
    }

    func testTheCardDrawsTheNewReadingsAndStaysCompact() throws {
        let health = OverdriveHealth(
            mode: "max", activeTier: "stock", gpuFreqMHz: 900, maxFreqMHz: 1620, midFreqMHz: 1278,
            floorFreqMHz: 796, dieTempC: 93.4, fanRPM: 7826, thermalGuardState: "emergency_released",
            fanMaxRPM: 7826, tempSensor: "TCMb", gpuPowerW: 11.88,
            emergencyCause: "overtemp_emergency", recoveryRemainingS: 23, powerSource: "battery", batteryPct: 6
        )
        let readout = try XCTUnwrap(OverdriveReadout(health, thermalPressureLevel: "heavy"))
        for width in [CGFloat(700), 360] {
            let renderer = ImageRenderer(
                content: OverdriveTelemetryCard(readout: readout, motionEnabled: false).frame(width: width)
            )
            renderer.scale = 2
            let image = try XCTUnwrap(renderer.cgImage, "nothing drawn at \(width)")
            XCTAssertEqual(CGFloat(image.width) / 2, width, accuracy: 1)
            XCTAssertLessThan(CGFloat(image.height) / 2, 320, "at \(width)")
        }
    }

    // MARK: Words

    func testTheNewWordsAreTranslated() {
        let keys = [
            "S-Mode Dial", "Compute Mode", "set by macOS", "GPU power", "Thermal pressure",
            "The block drafter is drafting, so MTP depth is not in use.",
            "Block drafter acceptance appears after your first response.",
            "High Power paused, fans holding Max",
            "Applies until MTPLX restarts. Turn on Advanced in Settings to keep it.",
        ]
        for language in AppLanguage.allCases where language != .english {
            L10n.activate(language)
            for key in keys {
                XCTAssertNotEqual(tr(key), key, "\(language.rawValue): \(key)")
            }
            // The two with a number format it in the language's own digits.
            for formatted in [
                tr("High Power returns in about %lld s", 24),
                tr("Battery at %lld%%. macOS limits power until it charges.", 6),
            ] {
                XCTAssertFalse(formatted.contains("%lld"), "\(language.rawValue): \(formatted)")
                XCTAssertFalse(formatted.hasPrefix("High Power") || formatted.hasPrefix("Battery"), language.rawValue)
            }
        }
        L10n.activate(.german)
        XCTAssertEqual(tr("Compute Mode"), "Rechenmodus")
    }
}
