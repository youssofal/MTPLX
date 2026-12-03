import XCTest
@testable import MTPLXAppCore

/// The V3 badge follows the checkpoint architecture the Metal engine serves
/// (`native_engine.serves`, a config.json `model_type`), never a family name
/// or backend id that dense and mixture-of-experts packs share.
final class NativeEngineBadgeTests: XCTestCase {
    private func card(_ id: String) throws -> MTPLXModelOption {
        try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == id }, id)
    }

    private func mac(serving architectures: [String]) -> DetectedHardware {
        DetectedHardware(
            chipName: "Apple M5 Max",
            unifiedMemoryBytes: Int64(128) << 30,
            nativeEngineArchitectures: architectures,
            nativeEngineDenseShapes: [[2560, 9216], [4096, 12288]]
        )
    }

    func testTonightOnlyFlashNextCardsCarryTheBadge() throws {
        let mac = mac(serving: ["qwen4_exp"])
        XCTAssertTrue(mac.nativeEngineServes(try card("flash-next-optimized-speed")))
        XCTAssertTrue(mac.nativeEngineServes(try card("flash-next-bare-speed")))
        XCTAssertFalse(mac.nativeEngineServes(try card("qwen38-27b-optimized-speed")))
        XCTAssertFalse(mac.nativeEngineServes(try card("qwen36-35b-a3b-optimized-speed")))
    }

    func testListingTheMoEArchitectureBadgesNoDenseQwen36Card() throws {
        let mac = mac(serving: ["qwen4_exp", "qwen3_5_moe"])
        XCTAssertTrue(mac.nativeEngineServes(try card("qwen36-35b-a3b-optimized-speed")))
        let dense = MTPLXModelOption.officialCatalog.filter {
            $0.modelFamily == "qwen3_6" && $0.checkpointArchitecture != "qwen3_5_moe"
        }
        XCTAssertFalse(dense.isEmpty)
        for option in dense {
            XCTAssertFalse(mac.nativeEngineServes(option), option.id)
        }
        XCTAssertFalse(mac.nativeEngineServes(try card("qwen38-27b-optimized-speed")))
    }

    func testAMacWhoseEngineServesNothingShowsNoBadge() throws {
        XCTAssertFalse(mac(serving: []).nativeEngineServes(try card("flash-next-optimized-speed")))
    }

    func testInactiveNativeEngineHidesBadgeEvenWhenArchitecturesAreListed() throws {
        let inactive = DetectedHardware(
            chipName: "Apple M5 Max",
            unifiedMemoryBytes: Int64(128) << 30,
            nativeEngineArchitectures: ["qwen4_exp", "qwen3_5_moe", "qwen3_5", "inkling2_loop"],
            nativeEngineDenseShapes: [[2560, 9216], [4096, 12288]],
            nativeEngineActive: false
        )
        XCTAssertFalse(inactive.nativeEngineServes(try card("flash-next-optimized-speed")))
        XCTAssertFalse(inactive.nativeEngineServes(try card("qwen36-35b-a3b-optimized-speed")))
        XCTAssertFalse(inactive.nativeEngineServes(try card("qwen35-9b-optimized-speed")))
    }

    func testDenseVerifyCardsFollowTheAvailableDenseSite() throws {
        let dense = mac(serving: ["qwen3_5"])
        for id in ["qwen35-4b-optimized-speed", "qwen35-4b-optimized-quality", "qwen35-9b-optimized-speed",
                   "qwen35-9b-optimized-speed-fp16", "mimo-v26-qwen-9b-optimized-speed"] {
            XCTAssertTrue(dense.nativeEngineServes(try card(id)), id)
        }
        XCTAssertFalse(dense.nativeEngineServes(try card("qwen36-35b-a3b-optimized-speed")))
        XCTAssertFalse(dense.nativeEngineServes(try card("qwen38-27b-optimized-speed")))
        XCTAssertFalse(dense.nativeEngineServes(try card("bonsai-2-27b-optimized-speed")))
    }
}
