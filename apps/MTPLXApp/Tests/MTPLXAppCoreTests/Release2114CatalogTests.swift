import Foundation
import XCTest
@testable import MTPLXAppCore

final class Release2114CatalogTests: XCTestCase {
    private struct MatrixRow: Decodable {
        let ram_gib: Int
        let tier: String
        let raw: [String]
        let visible: [String]
        let `default`: String?

        var hardware: DetectedHardware {
            DetectedHardware(
                chipName: tier == "legacy" ? "Apple M2" : "Apple M5",
                appleSiliconGeneration: tier == "legacy" ? "m2" : "m5",
                unifiedMemoryBytes: Int64(ram_gib) * 1_073_741_824
            )
        }
    }

    /// The 13 memory tiers x 2 chip tiers the Python catalog generated.
    private func matrix() throws -> [MatrixRow] {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { root.deleteLastPathComponent() }
        let data = try Data(contentsOf: root.appendingPathComponent("tests/fixtures/release_2114_recommendations.json"))
        return try JSONDecoder().decode([MatrixRow].self, from: data)
    }

    private func mac(_ generation: String, gib: Double) -> DetectedHardware {
        DetectedHardware(
            chipName: "Apple \(generation.uppercased())",
            appleSiliconGeneration: generation,
            unifiedMemoryBytes: Int64(gib * 1_073_741_824)
        )
    }

    func testSharedPythonSwiftRAMMatrix() throws {
        let rows = try matrix()
        XCTAssertEqual(rows.count, 26)
        XCTAssertEqual(Set(rows.map { "\($0.tier)-\($0.ram_gib)" }).count, 26)
        for row in rows {
            let hardware = row.hardware
            let label = "\(row.tier) \(row.ram_gib)"
            XCTAssertEqual(MTPLXModelOption.recommendedCatalogIDs(for: hardware), row.raw, label)
            XCTAssertEqual(
                MTPLXModelOption.hardwareAwareOfficialCatalog(hardware: hardware, includeInstalledOverrides: false).map(\.id),
                row.visible,
                label
            )
            // Every tier has a default, and it is the first card.
            let firstID = try XCTUnwrap(row.visible.first, label)
            XCTAssertEqual(row.default, firstID, label)
            XCTAssertEqual(MTPLXModelOption.option(matching: MTPLXAppConfiguration.defaultLocalModelPath(for: hardware))?.id, firstID, label)
        }
        // 32 through 2.13, plus the Qwen 4 35B-A3B trio + FP16 siblings (MTPLX 3),
        // plus Qwen 3.5 4B Optimized Speed V2 6-bit + FP16 sibling (3.1),
        // plus the Mistral 5 Nano trio + FP16 siblings (3.2).
        XCTAssertEqual(MTPLXModelOption.officialCatalog.count, 46)
    }

    /// The Models menu and onboarding read one list. Qwen 4 35B-A3B appears as
    /// a tight-fit option at 32 GiB (Bare Speed), then leads from 36 GiB (Bare
    /// Speed), 48 and 64 GiB (Optimized Speed, with Optimized Quality below as
    /// a tight fit at 64 GiB), and 96 GiB+ (Optimized Quality), as the FP16
    /// sibling on M1 and M2.
    func testQwen4LeadsFromItsTierOnBothChipTiers() throws {
        for (generation, suffix) in [("m5", ""), ("m2", "-fp16")] {
            let bare = "qwen4-35b-a3b-bare-speed\(suffix)"
            let speed = "qwen4-35b-a3b-optimized-speed\(suffix)"
            let quality = "qwen4-35b-a3b-optimized-quality\(suffix)"
            func menu(_ gib: Double) -> [String] {
                MTPLXModelOption.hardwareAwareOfficialCatalog(
                    hardware: mac(generation, gib: gib), includeInstalledOverrides: false
                ).map(\.id)
            }
            XCTAssertFalse(menu(24).contains { $0.hasPrefix("qwen4-35b") }, generation)
            let menu32 = menu(32)
            XCTAssertEqual(menu32.first, "inkling2-mini-bare-speed\(suffix)", generation)
            XCTAssertTrue(menu32.contains(bare), generation)
            XCTAssertFalse(menu32.contains(speed) || menu32.contains(quality), generation)
            XCTAssertEqual(menu(36).first, bare, generation)
            XCTAssertFalse(menu(36).contains(speed) || menu(36).contains(quality), generation)
            XCTAssertEqual(Array(menu(48).prefix(2)), [speed, bare], generation)
            XCTAssertFalse(menu(48).contains(quality), generation)
            XCTAssertEqual(Array(menu(64).prefix(3)), [speed, bare, quality], generation)
            for gib in [96.0, 128, 192, 256, 512] {
                XCTAssertEqual(menu(gib).first, quality, "\(generation) \(gib)")
                XCTAssertTrue(menu(gib).contains(speed) && menu(gib).contains(bare), "\(generation) \(gib)")
            }
        }
        // Nothing known about the Mac: the flagship trio still leads.
        XCTAssertEqual(
            Array(MTPLXModelOption.recommendedCatalogIDs(for: nil).prefix(3)),
            ["qwen4-35b-a3b-optimized-quality", "qwen4-35b-a3b-optimized-speed", "qwen4-35b-a3b-bare-speed"]
        )
    }

    /// An 8 GB M1 or M2 used to get one greyed-out 9B card. It now keeps the
    /// smaller 4B Speed pack as the safe #1 default, shows 4B V2 FP16 right
    /// below as an honest tight fit, and includes 4B Quality.
    func testEightGigabyteM1AndM2HaveAModelToPick() throws {
        let evaluator = ModelFeasibility()
        for generation in ["m1", "m2"] {
            let hardware = mac(generation, gib: 8)
            XCTAssertEqual(hardware.tier, .legacyApple)
            let offered = MTPLXModelOption.hardwareAwareOfficialCatalog(hardware: hardware, includeInstalledOverrides: false)
            XCTAssertEqual(
                offered.map(\.id),
                ["qwen35-4b-optimized-speed", "qwen35-4b-optimized-speed-v2-fp16", "qwen35-4b-optimized-quality"]
            )
            XCTAssertEqual(
                offered.map { evaluator.evaluate(model: $0, chipTier: hardware.tier, ramGiB: 8, diskFreeGiB: 1000) },
                [.recommended, .tightFit, .recommended],
                generation
            )
            XCTAssertEqual(
                MTPLXModelOption.option(matching: MTPLXAppConfiguration.defaultLocalModelPath(for: hardware))?.id,
                "qwen35-4b-optimized-speed"
            )
        }
    }

    /// The filter and the card's fit read one figure, so on no Mac in the
    /// matrix is an offered model one that cannot load. 32 and 36 GB Macs
    /// are the tight ones: the packs that need more are not on their list.
    func testNoOfferedModelFailsToLoadOnItsMac() throws {
        let evaluator = ModelFeasibility()
        for row in try matrix() {
            let hardware = row.hardware
            for model in MTPLXModelOption.hardwareAwareOfficialCatalog(hardware: hardware, includeInstalledOverrides: false) {
                let verdict = evaluator.evaluate(
                    model: model, chipTier: hardware.tier, ramGiB: hardware.unifiedMemoryGiB, diskFreeGiB: 1000
                )
                switch verdict {
                case .recommended, .tightFit: break
                case .streamsFromSSD:
                    let flashNext = model.id == "flash-next-bare-speed" && row.tier == "modern" && row.ram_gib == 64
                    XCTAssertTrue(flashNext || model.modelFamily == "nemochonk", "\(row.tier) \(row.ram_gib) \(model.id)")
                default: XCTFail("\(row.tier) \(row.ram_gib) \(model.id): \(verdict)")
                }
                XCTAssertLessThanOrEqual(model.effectiveResidentMemoryGiB, hardware.unifiedMemoryGiB, model.id)
            }
            if row.ram_gib < 48 {
                XCTAssertFalse(row.visible.contains { $0.hasPrefix("qwen4-35b-a3b-optimized") }, "\(row.tier) \(row.ram_gib)")
            }
            if row.ram_gib == 32 {
                XCTAssertFalse(row.visible.contains { $0.hasPrefix("qwen4-35b-a3b-optimized") || $0.hasPrefix("qwen38-27b-optimized-quality") })
                let expectedBare = row.tier == "legacy" ? "qwen4-35b-a3b-bare-speed-fp16" : "qwen4-35b-a3b-bare-speed"
                XCTAssertTrue(row.visible.contains(expectedBare), "\(row.tier) 32")
            }
        }
    }

    /// The Qwen 4 35B-A3B rows carry the measured peak with the n-gram table
    /// streamed from SSD (scorecard of 8 to 9 December 2026); `peakMemoryGiB`
    /// stays the figure shared with model_catalog.py. A pack with no table to
    /// stream has one figure.
    func testQwen4RowsCarryMeasuredStreamedPeaks() throws {
        let expected: [(String, Double, Double)] = [
            ("qwen4-35b-a3b-bare-speed", 36, 24.0),
            ("qwen4-35b-a3b-optimized-speed", 48, 26.0),
            ("qwen4-35b-a3b-optimized-quality", 64, 43.0),
            ("qwen4-35b-a3b-bare-speed-fp16", 36, 24.0),
            ("qwen4-35b-a3b-optimized-speed-fp16", 48, 26.0),
            ("qwen4-35b-a3b-optimized-quality-fp16", 64, 43.0),
        ]
        for (id, peak, streamed) in expected {
            let model = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == id })
            XCTAssertEqual(model.peakMemoryGiB, peak, id)
            XCTAssertEqual(model.ssdResidentMemoryGiB, streamed, id)
            XCTAssertEqual(model.effectiveResidentMemoryGiB, streamed, id)
            let requirement = ModelFeasibility.memoryRequirementGiB(for: model)
            XCTAssertEqual(requirement.minimum, streamed, id)
            XCTAssertEqual(requirement.comfortable, streamed * 1.5, accuracy: 0.001, id)
            // The figure survives a settings round trip.
            let decoded = try JSONDecoder().decode(MTPLXModelOption.self, from: JSONEncoder().encode(model))
            XCTAssertEqual(decoded.ssdResidentMemoryGiB, streamed, id)
        }
        let dense = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "qwen38-27b-optimized-speed" })
        XCTAssertNil(dense.ssdResidentMemoryGiB)
        XCTAssertEqual(dense.effectiveResidentMemoryGiB, dense.peakMemoryGiB)
        // On a 36 GB Mac Bare-Speed's 24.0 GiB SSD-streamed residency hits 24.0 * 1.5 = 36.0 GiB,
        // so both BF16 (M3-M5) and FP16 (M1-M2) score green `.recommended`.
        let bare = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "qwen4-35b-a3b-bare-speed" })
        let bareFP16 = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "qwen4-35b-a3b-bare-speed-fp16" })
        let optQuality = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "qwen4-35b-a3b-optimized-quality" })
        let optQualityFP16 = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "qwen4-35b-a3b-optimized-quality-fp16" })
        let evaluator = ModelFeasibility()
        XCTAssertEqual(evaluator.evaluate(model: bare, chipTier: .modernApple, ramGiB: 32, diskFreeGiB: 1000), .tightFit)
        XCTAssertEqual(evaluator.evaluate(model: bareFP16, chipTier: .legacyApple, ramGiB: 32, diskFreeGiB: 1000), .tightFit)
        XCTAssertEqual(evaluator.evaluate(model: bare, chipTier: .modernApple, ramGiB: 36, diskFreeGiB: 1000), .recommended)
        XCTAssertEqual(evaluator.evaluate(model: bareFP16, chipTier: .legacyApple, ramGiB: 36, diskFreeGiB: 1000), .recommended)
        XCTAssertEqual(evaluator.evaluate(model: bare, chipTier: .modernApple, ramGiB: 48, diskFreeGiB: 1000), .recommended)
        // Optimized Quality needs 43.0 GiB resident (64.5 GiB comfortable), so 64 GB Macs show
        // an honest amber tight-fit warning naming 65 GB, and 96 GB+ Macs score green recommended.
        XCTAssertEqual(evaluator.evaluate(model: optQuality, chipTier: .modernApple, ramGiB: 64, diskFreeGiB: 1000), .tightFit)
        XCTAssertEqual(evaluator.evaluate(model: optQualityFP16, chipTier: .legacyApple, ramGiB: 64, diskFreeGiB: 1000), .tightFit)
        XCTAssertEqual(evaluator.evaluate(model: optQuality, chipTier: .modernApple, ramGiB: 96, diskFreeGiB: 1000), .recommended)
        XCTAssertEqual(evaluator.evaluate(model: optQualityFP16, chipTier: .legacyApple, ramGiB: 96, diskFreeGiB: 1000), .recommended)
        let tightNote = try XCTUnwrap(ModelFeasibility.note(for: .tightFit, model: optQuality))
        XCTAssertTrue(tightNote.contains("96 GB or more is comfortable."), tightNote)
    }

    func testBonsaiJoinsAtItsBoundBehindTheTierLead() {
        XCTAssertEqual(MTPLXModelOption.bonsaiRecommendationMinGiB, 16)
        let bonsai = "bonsai-2-27b-optimized-speed"
        XCTAssertFalse(MTPLXModelOption.recommendedCatalogIDs(for: mac("m5", gib: 15.9)).contains(bonsai))
        for (ram, lead) in [(16.0, "mimo-v26-qwen-9b-optimized-speed"), (18, "mimo-v26-qwen-9b-optimized-speed"), (24, "inkling2-mini-bare-speed")] {
            let ids = MTPLXModelOption.recommendedCatalogIDs(for: mac("m5", gib: ram))
            XCTAssertEqual(ids.first, lead, "\(ram)")
            XCTAssertTrue(ids.contains(bonsai), "\(ram)")
            // No FP16 Bonsai exists, so M1 and M2 never list it.
            XCTAssertFalse(MTPLXModelOption.recommendedCatalogIDs(for: mac("m2", gib: ram)).contains(bonsai), "\(ram)")
        }
    }

    func testNewIdentitiesFamiliesAndClientIDs() throws {
        for (id, family) in [("flash-next-optimized-quality", "qwen4_exp"), ("bonsai-2-27b-optimized-speed", "qwen3_8")] {
            let model = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == id })
            for ref in [id, model.hfModelID] + model.aliases.filter({ !$0.contains(" ") }) + model.localCandidates {
                XCTAssertEqual(MTPLXModelOption.option(matching: ref)?.id, id, ref)
                XCTAssertEqual(MTPLXModelOption.modelFamily(for: ref), family, ref)
                XCTAssertEqual(OpenCodeIntegration.modelID(for: ref), "mtplx-\(id)")
                XCTAssertEqual(PiIntegration.modelID(for: ref), "mtplx-\(id)")
                XCTAssertTrue(HermesIntegration.launchCommand(for: ref).contains("mtplx-\(id)"))
            }
            let derivative = model.hfModelID + "-third-party"
            XCTAssertNil(MTPLXModelOption.option(matching: derivative))
            XCTAssertNotEqual(OpenCodeIntegration.modelID(for: derivative), "mtplx-\(id)")
        }
    }

    func testLegacyMetadataKeepsBonsaiFamilyAfterRename() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("identity-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let metadata = ["public_model_id": "mtplx-bonsai-38-27b-optimized-speed", "arch_id": "qwen3-next-mtp"]
        try JSONSerialization.data(withJSONObject: metadata).write(to: directory.appendingPathComponent("mtplx_runtime.json"))
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: directory.path), "qwen3_8")
        XCTAssertEqual(OpenCodeIntegration.reasoningEffortLevels(forModelID: "mtplx-bonsai-2-27b-optimized-speed"), ["xhigh", "medium"])
        XCTAssertEqual(OpenCodeIntegration.reasoningEffortLevels(forModelID: directory.path), ["xhigh", "medium"])
    }

    func testNewCuratedChoicesResolveAndCanAdvance() throws {
        for (choice, id) in [(ModelPickChoice.curatedQwen35FourBit, "qwen35-4b-optimized-speed"), (.curatedQwen35FourBQuality, "qwen35-4b-optimized-quality"), (.curatedBonsaiOptimizedSpeed, "bonsai-2-27b-optimized-speed"), (.curatedFlashNextOptimizedQuality, "flash-next-optimized-quality")] {
            var state = OnboardingFeatureState()
            state.step = .modelPick
            state.select(choice)
            XCTAssertEqual(state.resolvedModel?.id, id)
            XCTAssertEqual(state.resolvedRepoID, state.resolvedModel?.hfModelID)
            XCTAssertTrue(state.canAdvance)
        }
        XCTAssertEqual(OnboardingFeatureState().pick, .none)
        XCTAssertEqual(MTPLXAppConfiguration(model: "User/SavedModel").model, "User/SavedModel")
    }

    func testNewPackFeasibilityAndUnchangedBadgeBoundaries() throws {
        let evaluator = ModelFeasibility()
        for (id, ram, verdict) in [("flash-next-optimized-quality", 256.0, ModelFeasibilityVerdict.recommended), ("bonsai-2-27b-optimized-speed", 16.0, .tightFit), ("bonsai-2-27b-optimized-speed", 24.0, .recommended)] {
            let model = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == id })
            XCTAssertEqual(evaluator.evaluate(model: model, chipTier: .modernApple, ramGiB: ram, diskFreeGiB: 1000), verdict)
            if case .insufficientDisk = evaluator.evaluate(model: model, chipTier: .modernApple, ramGiB: ram, diskFreeGiB: 1) {} else { XCTFail("Disk gate must apply") }
        }
        var model = try XCTUnwrap(MTPLXModelOption.officialCatalog.first)
        for (ram, peak, expected) in [(256.0, 170.7, ModelFeasibilityVerdict.tightFit), (256, 170.6, .recommended), (16, 10.7, .tightFit), (16, 10.6, .recommended)] {
            model.peakMemoryGiB = peak
            XCTAssertEqual(evaluator.evaluate(model: model, chipTier: .modernApple, ramGiB: ram, diskFreeGiB: 1000), expected)
        }
    }
}
