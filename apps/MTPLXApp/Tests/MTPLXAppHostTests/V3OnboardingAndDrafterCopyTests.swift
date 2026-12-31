import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// MTPLX 3 on the onboarding cards and in the drafter's words: Qwen 4
/// 35B-A3B leads from its tier, an 8 GB M1 or M2 has a card it can pick, the
/// V3 badge follows the hardware read after the runtime install, and the
/// faster drafter says which mode drafts with it.
@MainActor
final class V3OnboardingAndDrafterCopyTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    /// An empty library on the test volume: nothing is installed.
    private func emptyLibrary() -> ModelLibrary {
        ModelLibrary(
            primaryDirectory: FileManager.default.temporaryDirectory
                .appendingPathComponent("mtplx-v3-onboarding-\(UUID().uuidString)", isDirectory: true).path
        )
    }

    private func mac(
        _ generation: String,
        gib: Int64,
        serves architectures: [String] = []
    ) -> DetectedHardware {
        DetectedHardware(
            chipName: "Apple \(generation.uppercased())",
            appleSiliconGeneration: generation,
            unifiedMemoryBytes: gib * 1_073_741_824,
            nativeEngineArchitectures: architectures
        )
    }

    // MARK: Cards

    func testQwen4CardsLeadOnboardingFromTheirTier() throws {
        let library = emptyLibrary()
        let expected: [(Int64, ModelPickChoice, String, String)] = [
            (36, .curatedQwen4BareSpeed, "Qwen 4 35B-A3B Bare Speed", "qwen4-35b-a3b-bare-speed"),
            (48, .curatedQwen4OptimizedSpeed, "Qwen 4 35B-A3B Optimized Speed", "qwen4-35b-a3b-optimized-speed"),
            (64, .curatedQwen4OptimizedSpeed, "Qwen 4 35B-A3B Optimized Speed", "qwen4-35b-a3b-optimized-speed"),
            (96, .curatedQwen4OptimizedQuality, "Qwen 4 35B-A3B Optimized Quality", "qwen4-35b-a3b-optimized-quality"),
            (128, .curatedQwen4OptimizedQuality, "Qwen 4 35B-A3B Optimized Quality", "qwen4-35b-a3b-optimized-quality"),
        ]
        for (generation, suffix) in [("m5", ""), ("m2", "-fp16")] {
            for (gib, choice, title, id) in expected {
                let rows = ModelPickStep.makePreparedRows(for: mac(generation, gib: gib), library: library)
                let lead = try XCTUnwrap(rows.first, "\(generation) \(gib)")
                XCTAssertEqual(lead.choice, choice, "\(generation) \(gib)")
                XCTAssertEqual(lead.title, title)
                // M1 and M2 get the FP16 sibling under the same card.
                XCTAssertEqual(lead.id, id + suffix, "\(generation) \(gib)")
                XCTAssertEqual(lead.model.hfModelID.hasSuffix("-FP16"), !suffix.isEmpty, lead.id)
                // Memory never disables a card that is offered.
                for row in rows {
                    if case .insufficientMemory = row.verdict { XCTFail("\(generation) \(gib): \(row.id) is offered and cannot load") }
                }
            }
            // At 32 GiB Inkling leads and Qwen 4 Bare Speed is offered below as a tight fit;
            // below 32 GiB the family is not offered.
            let small32 = ModelPickStep.makePreparedRows(for: mac(generation, gib: 32), library: library)
            XCTAssertEqual(small32.first?.id, "inkling2-mini-bare-speed" + suffix, generation)
            let bare32 = try XCTUnwrap(small32.first { $0.id == "qwen4-35b-a3b-bare-speed" + suffix }, generation)
            XCTAssertEqual(bare32.verdict, .tightFit, generation)
            XCTAssertFalse(small32.contains { $0.id.hasPrefix("qwen4-35b-a3b-optimized") }, generation)
            let small24 = ModelPickStep.makePreparedRows(for: mac(generation, gib: 24), library: library)
            XCTAssertFalse(small24.contains { $0.id.hasPrefix("qwen4-35b") }, generation)
        }
        // Each catalog row has its card, and the card names the catalog's own text.
        for id in ["qwen4-35b-a3b-bare-speed", "qwen4-35b-a3b-optimized-speed", "qwen4-35b-a3b-optimized-quality"] {
            let row = try XCTUnwrap(RecommendedModelRow.row(for: id))
            let sibling = try XCTUnwrap(RecommendedModelRow.row(for: "\(id)-fp16"))
            let catalog = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == id })
            XCTAssertEqual(row.choice, sibling.choice)
            XCTAssertEqual(row.modelID, id)
            XCTAssertEqual(row.title, catalog.displayName)
            XCTAssertEqual(row.detailLocalizationKey, catalog.detail)
        }
    }

    /// Mistral 5 Nano: one card, with its share of full speed, where part of it stays
    /// on the SSD, the last one on a 36 GB Mac; all three where it is held whole.
    func testMistralCardsSayWhatThisMacGets() throws {
        let library = emptyLibrary()
        for (generation, suffix) in [("m5", ""), ("m2", "-fp16")] {
            func cards(_ gib: Int64) -> [PreparedRecommendedModelRow] {
                ModelPickStep.makePreparedRows(for: mac(generation, gib: gib), library: library)
                    .filter { $0.id.hasPrefix("mistral5-nano-") }
            }
            XCTAssertTrue(cards(32).isEmpty, generation)
            // No M1 or M2 came with 36 GB.
            XCTAssertEqual(cards(36).map(\.verdict), suffix.isEmpty ? [.streamsFromSSD(speedPercent: 45)] : [], generation)
            for (gib, percent) in [(Int64(48), 65), (64, 75)] {
                XCTAssertEqual(cards(gib).map(\.id), ["mistral5-nano-bare-speed" + suffix], "\(generation) \(gib)")
                XCTAssertEqual(cards(gib).map(\.verdict), [.streamsFromSSD(speedPercent: percent)], "\(generation) \(gib)")
            }
            let whole = cards(128)
            XCTAssertEqual(whole.map(\.id), ["optimized-speed", "bare-speed", "optimized-quality"].map { "mistral5-nano-\($0)\(suffix)" })
            for card in whole {
                XCTAssertEqual(card.model.displayName, card.title + (suffix.isEmpty ? "" : " FP16"))
                XCTAssertTrue(card.model.detail.hasPrefix(card.detailLocalizationKey), card.id)
                var state = OnboardingFeatureState(step: .modelPick, hardware: mac(generation, gib: 128))
                state.select(card.choice)
                XCTAssertEqual(state.resolvedModel?.id, card.id)
                XCTAssertTrue(state.canAdvance, card.id)
            }
        }
    }

    /// An 8 GB M1 or M2 used to see one greyed-out card. Safe 4B Speed stays #1
    /// Recommended, 4B V2 FP16 sits right below as an honest tight fit, and 4B Quality follows.
    func testAnEightGigabyteM1OrM2CanPickAModel() throws {
        let library = emptyLibrary()
        for generation in ["m1", "m2"] {
            let rows = ModelPickStep.makePreparedRows(for: mac(generation, gib: 8), library: library)
            XCTAssertEqual(
                rows.map(\.id),
                ["qwen35-4b-optimized-speed", "qwen35-4b-optimized-speed-v2-fp16", "qwen35-4b-optimized-quality"],
                generation
            )
            XCTAssertEqual(rows.map(\.verdict), [.recommended, .tightFit, .recommended], generation)
            XCTAssertTrue(rows.allSatisfy(\.isUsable), generation)
            XCTAssertEqual(rows.filter(\.isCatalogRecommendation).map(\.id), ["qwen35-4b-optimized-speed"], generation)

            var state = OnboardingFeatureState(step: .modelPick, hardware: mac(generation, gib: 8))
            state.select(try XCTUnwrap(rows.first).choice)
            XCTAssertEqual(state.resolvedModel?.id, "qwen35-4b-optimized-speed")
            XCTAssertTrue(state.canAdvance)
        }
    }

    /// 4B V2 6-bit (BF16 on modern, FP16 sibling on M1/M2) needs 5.46 GiB measured
    /// (8.19 GiB comfortable): on an 8 GB Mac old 4-bit stays #1 Recommended with
    /// V2 / V2 FP16 right below as an honest tight fit; from 12 GB V2 / V2 FP16
    /// leads as Recommended.
    func testFourBV2OnboardingRankingAndTightFitOnModernMacs() throws {
        let library = emptyLibrary()

        let rows8 = ModelPickStep.makePreparedRows(for: mac("m5", gib: 8), library: library)
        XCTAssertEqual(
            rows8.map(\.id),
            ["qwen35-4b-optimized-speed", "qwen35-4b-optimized-speed-v2", "qwen35-4b-optimized-quality"]
        )
        XCTAssertEqual(rows8.map(\.verdict), [.recommended, .tightFit, .recommended])
        XCTAssertEqual(rows8.filter(\.isCatalogRecommendation).map(\.id), ["qwen35-4b-optimized-speed"])

        let rows12 = ModelPickStep.makePreparedRows(for: mac("m5", gib: 12), library: library)
        XCTAssertEqual(
            rows12.map(\.id),
            ["qwen35-4b-optimized-speed-v2", "qwen35-4b-optimized-speed", "qwen35-4b-optimized-quality"]
        )
        XCTAssertEqual(rows12.map(\.verdict), [.recommended, .recommended, .recommended])
        XCTAssertEqual(rows12.filter(\.isCatalogRecommendation).map(\.id), ["qwen35-4b-optimized-speed-v2"])

        let row = try XCTUnwrap(RecommendedModelRow.row(for: "qwen35-4b-optimized-speed-v2"))
        let catalog = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "qwen35-4b-optimized-speed-v2" })
        XCTAssertEqual(row.choice, .curatedQwen35FourBSpeedV2)
        XCTAssertEqual(row.title, catalog.displayName)
        XCTAssertEqual(row.detailLocalizationKey, catalog.detail)

        // M1/M2 at 12 GiB: V2 FP16 leads as Recommended with its FP16 title and detail.
        for generation in ["m1", "m2"] {
            let legacyRows12 = ModelPickStep.makePreparedRows(for: mac(generation, gib: 12), library: library)
            XCTAssertEqual(
                legacyRows12.map(\.id),
                ["qwen35-4b-optimized-speed-v2-fp16", "qwen35-4b-optimized-speed", "qwen35-4b-optimized-quality"],
                generation
            )
            XCTAssertEqual(legacyRows12.map(\.verdict), [.recommended, .recommended, .recommended], generation)
            XCTAssertEqual(
                legacyRows12.filter(\.isCatalogRecommendation).map(\.id),
                ["qwen35-4b-optimized-speed-v2-fp16"],
                generation
            )
            var state = OnboardingFeatureState(step: .modelPick, hardware: mac(generation, gib: 12))
            state.select(try XCTUnwrap(legacyRows12.first).choice)
            XCTAssertEqual(state.resolvedModel?.id, "qwen35-4b-optimized-speed-v2-fp16", generation)
            XCTAssertTrue(state.canAdvance, generation)
        }
        let fp16Row = try XCTUnwrap(RecommendedModelRow.row(for: "qwen35-4b-optimized-speed-v2-fp16"))
        let fp16Catalog = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "qwen35-4b-optimized-speed-v2-fp16" })
        XCTAssertEqual(fp16Row.choice, .curatedQwen35FourBSpeedV2)
        XCTAssertEqual(fp16Row.title, fp16Catalog.displayName)
        XCTAssertEqual(fp16Row.detailLocalizationKey, fp16Catalog.detail)
    }

    /// The badge is drawn from the hardware the cards were prepared for. The
    /// read after the runtime install carries what the Metal engine serves.
    func testTheV3BadgeAppearsOnceTheEngineHasAnswered() throws {
        let library = emptyLibrary()
        let beforeInstall = ModelPickStep.makePreparedRows(for: mac("m5", gib: 64), library: library)
        XCTAssertFalse(beforeInstall.contains(where: \.servedByNativeEngine))

        let afterInstall = ModelPickStep.makePreparedRows(
            for: mac("m5", gib: 64, serves: ["qwen4_moe"]), library: library
        )
        let badged = afterInstall.filter(\.servedByNativeEngine).map(\.id)
        XCTAssertEqual(badged, [
            "qwen4-35b-a3b-optimized-speed",
            "qwen4-35b-a3b-bare-speed",
            "qwen4-35b-a3b-optimized-quality",
        ])
        XCTAssertEqual(
            afterInstall.first { $0.id == "qwen4-35b-a3b-optimized-quality" }?.verdict,
            .tightFit
        )
        XCTAssertEqual(beforeInstall.map(\.id), afterInstall.map(\.id))
    }

    // MARK: Words

    /// Qwen 4 35B-A3B and Inkling 2 Mini: the engine drafts with the drafter
    /// in Default mode where the Mac qualifies, and the caption says so.
    func testADefaultModeDrafterSaysWhichModesDraftWithIt() {
        let offer = FasterDrafterSettingsWording.caption(.available(size: "790 MB"), servesDefaultMode: true)
        XCTAssertTrue(offer.hasPrefix("The block drafter for this model."), offer)
        XCTAssertTrue(offer.contains("only the drafter (790 MB)"), offer)
        XCTAssertTrue(offer.contains("not downloaded again"), offer)
        XCTAssertTrue(offer.contains("Default mode drafts with it on Apple Silicon Macs with enough memory and stays exact"), offer)
        XCTAssertFalse(offer.contains("M5 or newer"), offer)
        XCTAssertFalse(offer.contains("48 GB"), offer)
        XCTAssertTrue(offer.contains("S-Mode drafts with it too"), offer)
        XCTAssertFalse(offer.contains("does not use it"), offer)

        let installed = FasterDrafterSettingsWording.caption(.installed, servesDefaultMode: true)
        XCTAssertTrue(installed.hasPrefix("Installed. From the next start, Default mode drafts with it on Apple Silicon Macs with enough memory"), installed)
        XCTAssertFalse(installed.contains("M5 or newer"), installed)
        XCTAssertFalse(installed.contains("48 GB"), installed)
        XCTAssertTrue(installed.hasSuffix("Default stays exact."), installed)

        let readOnly = FasterDrafterSettingsWording.caption(.readOnly(command: "mtplx models --install-drafter /p"), servesDefaultMode: true)
        XCTAssertTrue(readOnly.hasPrefix("The block drafter for this model is available."), readOnly)
        XCTAssertTrue(readOnly.hasSuffix("add it from Terminal:"), readOnly)

        // The states that say nothing of the mode read the same either way.
        for state in [FasterDrafterState.installing(status: "1%"), .stopping, .failed(reason: "The server answered 503.")] {
            XCTAssertEqual(
                FasterDrafterSettingsWording.caption(state, servesDefaultMode: true),
                FasterDrafterSettingsWording.caption(state)
            )
        }
    }

    /// A drafter the engine uses in S-Mode alone (Qwen 3.8 27B, and every
    /// drafter of an engine before MTPLX 3) keeps the words it had.
    func testAnSModeOnlyDrafterKeepsItsWords() {
        let offer = FasterDrafterSettingsWording.caption(.available(size: "3.85 GB"), servesDefaultMode: false)
        XCTAssertTrue(offer.contains("makes S-Mode draft faster on this model"), offer)
        XCTAssertTrue(offer.contains("Default mode stays exact and does not use it"), offer)
        XCTAssertEqual(offer, FasterDrafterSettingsWording.caption(.available(size: "3.85 GB")))
        let installed = FasterDrafterSettingsWording.caption(.installed)
        XCTAssertTrue(installed.contains("S-Mode drafts with it on this model at the next start"), installed)
    }

    func testTheNewDrafterWordsAreInEveryLanguage() {
        let offer = FasterDrafterSettingsWording.caption(.available(size: nil), servesDefaultMode: true)
        let installed = FasterDrafterSettingsWording.caption(.installed, servesDefaultMode: true)
        let readOnly = FasterDrafterSettingsWording.caption(.readOnly(command: "c"), servesDefaultMode: true)
        let search = (SettingsItem.fasterDrafter.caption ?? "")
        let depth = tr("The block drafter is drafting, so MTP depth is not in use.")
        let ready = tr("MTPLX picks the draft settings for this model.")
        XCTAssertFalse(search.contains("S-Mode"), search)
        for language in AppLanguage.allCases where language != .english {
            L10n.activate(language)
            XCTAssertNotEqual(FasterDrafterSettingsWording.caption(.available(size: nil), servesDefaultMode: true), offer, language.code)
            XCTAssertNotEqual(FasterDrafterSettingsWording.caption(.installed, servesDefaultMode: true), installed, language.code)
            XCTAssertNotEqual(FasterDrafterSettingsWording.caption(.readOnly(command: "c"), servesDefaultMode: true), readOnly, language.code)
            XCTAssertNotEqual((SettingsItem.fasterDrafter.caption ?? ""), search, language.code)
            XCTAssertNotEqual(tr("The block drafter is drafting, so MTP depth is not in use."), depth, language.code)
            XCTAssertNotEqual(tr("MTPLX picks the draft settings for this model."), ready, language.code)
        }
    }
}
