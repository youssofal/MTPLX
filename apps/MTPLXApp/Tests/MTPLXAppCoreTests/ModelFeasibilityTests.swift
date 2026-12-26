import XCTest
@testable import MTPLXAppCore

final class ModelFeasibilityTests: XCTestCase {
    private let evaluator = ModelFeasibility()

    private var speed: MTPLXModelOption {
        MTPLXModelOption.officialCatalog.first { $0.id == "optimized-speed" }!
    }
    private var quality: MTPLXModelOption {
        MTPLXModelOption.officialCatalog.first { $0.id == "optimized-quality" }!
    }
    private var fp16: MTPLXModelOption {
        MTPLXModelOption.officialCatalog.first { $0.id == "optimized-speed-fp16" }!
    }

    // Ample disk free for every case below; we exercise the disk gate
    // separately at the bottom of the file.
    private let ampleDiskGiB: Double = 500

    // MARK: - Speed (~17 GiB peak)

    func testSpeedOnLegacy8GBIsInsufficient() {
        let v = evaluator.evaluate(model: speed, chipTier: .legacyApple, ramGiB: 8, diskFreeGiB: ampleDiskGiB)
        XCTAssertEqual(v, .insufficientMemory(needsGiB: 17.0 * 1.5))
    }

    func testSpeedOnLegacy16GBIsInsufficient() {
        // 16 GiB RAM is below the 17 GiB raw peak - insufficient.
        let v = evaluator.evaluate(model: speed, chipTier: .legacyApple, ramGiB: 16, diskFreeGiB: ampleDiskGiB)
        if case .insufficientMemory = v { return }
        XCTFail("Expected insufficientMemory, got \(v)")
    }

    func testSpeedOnModern24GBIsTightFit() {
        // 24 GiB > 17 (peak) but < 25.5 (safe floor 17 * 1.5).
        let v = evaluator.evaluate(model: speed, chipTier: .modernApple, ramGiB: 24, diskFreeGiB: ampleDiskGiB)
        XCTAssertEqual(v, .tightFit)
    }

    func testSpeedOnModern36GBIsRecommended() {
        let v = evaluator.evaluate(model: speed, chipTier: .modernApple, ramGiB: 36, diskFreeGiB: ampleDiskGiB)
        XCTAssertEqual(v, .recommended)
    }

    // MARK: - Quality (~28 GiB peak)

    func testQualityOnLegacy16GBIsInsufficient() {
        let v = evaluator.evaluate(model: quality, chipTier: .legacyApple, ramGiB: 16, diskFreeGiB: ampleDiskGiB)
        if case .insufficientMemory = v { return }
        XCTFail("Expected insufficientMemory, got \(v)")
    }

    func testQualityOnModern36GBIsTightFit() {
        // 36 > 28 (peak) but < 42 (safe floor 28 * 1.5).
        let v = evaluator.evaluate(model: quality, chipTier: .modernApple, ramGiB: 36, diskFreeGiB: ampleDiskGiB)
        XCTAssertEqual(v, .tightFit)
    }

    func testQualityOnModern48GBIsRecommended() {
        let v = evaluator.evaluate(model: quality, chipTier: .modernApple, ramGiB: 48, diskFreeGiB: ampleDiskGiB)
        XCTAssertEqual(v, .recommended)
    }

    func testQualityOnModern128GBIsRecommended() {
        let v = evaluator.evaluate(model: quality, chipTier: .modernApple, ramGiB: 128, diskFreeGiB: ampleDiskGiB)
        XCTAssertEqual(v, .recommended)
    }

    // MARK: - FP16 (~17.5 GiB peak)

    func testFP16OnLegacy16GBIsInsufficient() {
        let v = evaluator.evaluate(model: fp16, chipTier: .legacyApple, ramGiB: 16, diskFreeGiB: ampleDiskGiB)
        if case .insufficientMemory = v { return }
        XCTFail("Expected insufficientMemory, got \(v)")
    }

    func testFP16OnLegacy24GBIsTightFit() {
        // 24 > 17.5 (peak) but < 26.25 (safe floor 17.5 * 1.5).
        let v = evaluator.evaluate(model: fp16, chipTier: .legacyApple, ramGiB: 24, diskFreeGiB: ampleDiskGiB)
        XCTAssertEqual(v, .tightFit)
    }

    func testFP16OnLegacy32GBIsRecommended() {
        let v = evaluator.evaluate(model: fp16, chipTier: .legacyApple, ramGiB: 32, diskFreeGiB: ampleDiskGiB)
        XCTAssertEqual(v, .recommended)
    }

    // MARK: - Intel always insufficient

    func testIntelMacAlwaysInsufficientForCuratedModels() {
        for model in [speed, quality, fp16] {
            let v = evaluator.evaluate(model: model, chipTier: .intel, ramGiB: 64, diskFreeGiB: ampleDiskGiB)
            if case .insufficientMemory = v { continue }
            XCTFail("\(model.id) on Intel should be insufficientMemory, got \(v)")
        }
    }

    // MARK: - Disk gate beats memory gate

    func testInsufficientDiskBlocksEvenWhenMemoryFits() {
        // 128 GiB RAM is plenty for Quality, but 20 GiB free disk is not
        // enough for its 28 GiB download plus the 5 GiB pull headroom.
        let v = evaluator.evaluate(model: quality, chipTier: .modernApple, ramGiB: 128, diskFreeGiB: 20)
        if case .insufficientDisk(let needs) = v {
            XCTAssertEqual(needs, Double(quality.sizeBytes) / 1_073_741_824 + 5, accuracy: 1e-9)
            return
        }
        XCTFail("Expected insufficientDisk, got \(v)")
    }

    func testDiskGateIsTheMTPLXPullRule() throws {
        let flashQuality = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "flash-next-optimized-quality" })
        // 163.3 GiB for the 170 GB pack; the old 2.5x rule asked 395.7.
        let needs = Double(flashQuality.sizeBytes) / 1_073_741_824 + 5
        XCTAssertEqual(evaluator.evaluate(model: flashQuality, chipTier: .modernApple, ramGiB: 256, diskFreeGiB: needs), .recommended)
        XCTAssertEqual(
            evaluator.evaluate(model: flashQuality, chipTier: .modernApple, ramGiB: 256, diskFreeGiB: needs - 0.01),
            .insufficientDisk(needsGiB: needs)
        )
        // A paused download needs only its remaining bytes.
        let half = flashQuality.sizeBytes / 2
        let resumeFree = Double(flashQuality.sizeBytes - half) / 1_073_741_824 + 5
        XCTAssertEqual(
            evaluator.evaluate(model: flashQuality, chipTier: .modernApple, ramGiB: 256, diskFreeGiB: resumeFree, downloadedBytes: half),
            .recommended
        )
        // Unknown size (a Forge probe stub): no disk gate, as before.
        XCTAssertEqual(ModelFeasibility.requiredFreeDiskGiB(sizeBytes: 0), 0)
    }

    /// Mistral 5 Nano: refused, streamed from the SSD at a stated share of its
    /// speed, or whole, by the same Mac sizes the engine uses
    /// (tests/test_expert_stream.py holds the pair together).
    func testNanoStreamsWhereItDoesNotFit() throws {
        for (id, smallest) in [("bare-speed", 36.0), ("optimized-speed", 36), ("optimized-quality", 48)] {
            let nano = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "mistral5-nano-\(id)" })
            for gib in [16.0, 24, 32, 36, 48, 64, 96, 128] {
                let verdict = evaluator.evaluate(model: nano, chipTier: .modernApple, ramGiB: gib, diskFreeGiB: ampleDiskGiB)
                if gib < smallest {
                    XCTAssertEqual(verdict, .insufficientMemory(needsGiB: smallest), "\(id) \(gib)")
                } else if gib < 96 {
                    let percent = try XCTUnwrap(nano.streamedSpeed?[Int(gib)])
                    XCTAssertEqual(verdict, .streamsFromSSD(speedPercent: percent), "\(id) \(gib)")
                    XCTAssertEqual(
                        ModelFeasibility.note(for: verdict, model: nano),
                        "Runs partly from the SSD on this Mac, at about \(percent)% of full speed."
                    )
                } else {
                    XCTAssertTrue(verdict == .recommended || verdict == .tightFit, "\(id) \(gib): \(verdict)")
                }
            }
            XCTAssertEqual(
                ModelFeasibility.note(for: .insufficientMemory(needsGiB: smallest), model: nano),
                String(format: "Needs a Mac with %.0f GB of memory or more.", smallest)
            )
        }
    }

    // MARK: - A limit on a model's memory

    private func model(_ id: String) throws -> MTPLXModelOption {
        try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == id })
    }

    /// 36 GB is what a 48 GB Mac gives a model by itself. With that limit a
    /// larger Mac runs the model as the 48 GB Mac does, and says the same.
    /// tests/test_expert_stream.py holds the engine to it.
    /// A model that came over from a larger Mac: Start knows by its name as
    /// by its folder that this Mac is too small, and asks no engine.
    func testStartKnowsAModelThisMacIsTooSmallFor() {
        func tooLarge(_ model: String, _ mac: Double) -> String? {
            MTPLXBackendStore.modelTooLarge(for: MTPLXAppConfiguration(model: model), macGiB: mac)?.id
        }
        for flash in ["Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed", "/models/Youssofal--Qwen3.8-Flash-Next-MTPLX-Bare-Speed"] {
            XCTAssertEqual(tooLarge(flash, 48), "flash-next-bare-speed")
            XCTAssertNil(tooLarge(flash, 128))
        }
        XCTAssertEqual(tooLarge("Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed", 32), "mistral5-nano-bare-speed")
        XCTAssertNil(tooLarge("Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed", 48), "it runs partly from the SSD there")
        XCTAssertNil(tooLarge("Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed", 16), "a model that starts with a short window is never held back")
    }

    func testALimitRunsTheModelAsTheSmallerMacDoes() throws {
        for id in ["mistral5-nano-bare-speed", "mistral5-nano-optimized-speed", "mistral5-nano-optimized-quality"] {
            let nano = try model(id)
            for mac in [36, 48, 64, 96] where nano.streamedSpeed?[mac] != nil {
                XCTAssertEqual(
                    ModelFeasibility.memoryVerdict(for: nano, ramGiB: 128, limitGB: mac * 3 / 4),
                    ModelFeasibility.memoryVerdict(for: nano, ramGiB: Double(mac)),
                    "\(id) \(mac)"
                )
            }
        }
    }

    func testTheLimitsOfferedAreTheOnesThatRunTheModel() throws {
        let nano = try model("mistral5-nano-bare-speed")
        let expected: [Double: [Int]] = [36: [], 48: [27], 64: [27, 36], 96: [27, 36, 48, 80], 128: [27, 36, 48, 72, 80, 96, 112]]
        for (mac, limits) in expected {
            XCTAssertEqual(ModelFeasibility.memoryLimitChoices(for: nano, ramGiB: mac), limits, "\(mac)")
        }
        // Flash-Next: the limits of the 64 GB and the 96 GB Mac, then what holds all of it.
        XCTAssertEqual(ModelFeasibility.memoryLimitChoices(for: try model("flash-next-bare-speed"), ramGiB: 128), [48, 72, 80, 96, 112])
        // A limit set before, at any amount, stays on the list.
        XCTAssertEqual(ModelFeasibility.memoryLimitChoices(for: nano, ramGiB: 48, current: 40), [27, 40])
        // A model the catalog does not know gets every step the Mac allows.
        XCTAssertEqual(ModelFeasibility.memoryLimitChoices(for: nil, ramGiB: 32), [8, 16])
    }

    func testOnlyAModelThatStreamsOrIsRefusedHasSomethingToSay() throws {
        let nano = try model("mistral5-nano-bare-speed"), flashNext = try model("flash-next-bare-speed")
        XCTAssertEqual(ModelMemoryNote(model: nano, ramGiB: 48)?.runs, true)
        XCTAssertNil(ModelMemoryNote(model: nano, ramGiB: 128))
        XCTAssertEqual(ModelMemoryNote(model: nano, ramGiB: 128, limitGB: 36)?.runs, true)
        XCTAssertEqual(ModelMemoryNote(model: nano, ramGiB: 32)?.runs, false)
        XCTAssertEqual(ModelMemoryNote(model: flashNext, ramGiB: 48)?.text, "Needs a Mac with 64 GB of memory or more.")
        XCTAssertEqual(ModelMemoryNote(model: flashNext, ramGiB: 64)?.text, "Runs partly from the SSD on this Mac, at about 40% of full speed.")
        XCTAssertEqual(ModelMemoryNote(model: flashNext, ramGiB: 48)?.runs, false)
        XCTAssertNil(ModelMemoryNote(model: flashNext, ramGiB: 128))
        // A dense model the Mac is small for still starts, with a short window.
        XCTAssertNil(ModelMemoryNote(model: quality, ramGiB: 24))
        XCTAssertNil(ModelMemoryNote(model: flashNext, ramGiB: 0), "nothing is known about the Mac yet")
        // The speeds are the Mac's own SSD's: from another drive none is promised.
        XCTAssertEqual(
            ModelMemoryNote(model: nano, ramGiB: 48, isExternal: true)?.text,
            "Runs partly from this external drive, much slower than from the Mac's own SSD."
        )
        XCTAssertNil(ModelMemoryNote(model: nano, ramGiB: 128, isExternal: true))
        XCTAssertFalse(ModelStoreVolume.isExternal(NSHomeDirectory()))
    }
}
