import XCTest
import MTPLXAppCore
@testable import MTPLXAppHost

final class Release2114OnboardingTests: XCTestCase {
    func testEveryRecommendationHasAnOnboardingCard() {
        for generation in ["m2", "m5"] {
            for ram in [8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512] {
                let hardware = DetectedHardware(chipName: "Apple \(generation)", appleSiliconGeneration: generation, unifiedMemoryBytes: Int64(ram) * 1_073_741_824)
                let ids = MTPLXModelOption.recommendedCatalogIDs(for: hardware)
                let rows = RecommendedModelRow.rows(for: ids)
                XCTAssertEqual(rows.count, ids.count, "\(generation) \(ram)")
                for (row, id) in zip(rows, ids) {
                    var state = OnboardingFeatureState()
                    state.hardware = hardware
                    state.select(row.choice)
                    XCTAssertEqual(state.resolvedModel?.id, id)
                }
                if ram == 8 {
                    XCTAssertEqual(rows.first?.choice, .curatedQwen35FourBit, generation)
                }
            }
            let hardware12 = DetectedHardware(chipName: "Apple \(generation)", appleSiliconGeneration: generation, unifiedMemoryBytes: Int64(12) * 1_073_741_824)
            let ids12 = MTPLXModelOption.recommendedCatalogIDs(for: hardware12)
            let rows12 = RecommendedModelRow.rows(for: ids12)
            XCTAssertEqual(rows12.first?.choice, .curatedQwen35FourBSpeedV2, generation)
            var state12 = OnboardingFeatureState(hardware: hardware12)
            state12.select(.curatedQwen35FourBSpeedV2)
            XCTAssertEqual(
                state12.resolvedModel?.id,
                generation == "m2" ? "qwen35-4b-optimized-speed-v2-fp16" : "qwen35-4b-optimized-speed-v2",
                generation
            )
        }
    }
}
