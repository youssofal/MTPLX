import Foundation
import XCTest

@testable import MTPLXAppCore

/// Regression tests for the five post-QA fixes:
/// - Retry verify passes `--verify-existing` and reuses the already-converted
///   directory in place without creating a sibling `-1` conversion.
/// - Block-drafter verification preserves aggregate `accepted_drafts / drafted_tokens`
///   acceptance instead of displaying `0% mean accept at D3`.
/// - Local folder size measurement counts only the selected folder's bytes.
final class CuaPass1FixCoreTests: XCTestCase {
    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-cua-fix-core-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    func testBuildArgumentsIncludeVerifyExistingWithoutReconversion() {
        let existingDir = "/models/Qwen4-35B-MTPLX-Speed"
        let request = ForgeBuilder.BuildRequest(
            sourceRepo: "Qwen/Qwen4-35B-A3B",
            recipe: ForgeRecipe(),
            brandedName: "Qwen4-35B-MTPLX-Speed",
            outputDir: existingDir,
            runID: "retry-1",
            maxFans: false,
            modelDirectory: "/models",
            existingConvertedPath: existingDir
        )
        let args = ForgeBuilder.buildArguments(
            for: request,
            recipeJSON: "{}",
            outputDir: existingDir
        )
        guard let flagIndex = args.firstIndex(of: "--verify-existing") else {
            return XCTFail("Expected --verify-existing in args: \(args)")
        }
        XCTAssertEqual(args[flagIndex + 1], existingDir)
    }

    func testVerifyRowAndForgeVerificationPreserveBlockDrafterAcceptance() throws {
        let payload: [String: Any] = [
            "verdict": "mtp_depth_wins",
            "converted_path": "/models/Qwen4-35B-MTPLX-Speed",
            "best_mtp_depth": 3,
            "best_mtp_tok_s": 284.7,
            "verify_rows": [
                [
                    "depth": 0,
                    "tok_s": 212.4,
                    "multiplier_vs_ar": 1.0,
                    "generation_mode": "block-drafter",
                    "acceptance_rate": 0.5723,
                    "accepted_drafts": 997,
                    "drafted_tokens": 1742,
                    "acceptance_by_position": [],
                    "verify_time_s": 4.2,
                ],
                [
                    "depth": 3,
                    "tok_s": 284.7,
                    "multiplier_vs_ar": 1.34,
                    "generation_mode": "block-drafter",
                    "acceptance_rate": 0.5723,
                    "accepted_drafts": 997,
                    "drafted_tokens": 1742,
                    "acceptance_by_position": [],
                    "verify_time_s": 3.1,
                ],
            ],
        ]

        let outcome = try XCTUnwrap(ForgeBuildOutcome.parse(payload))
        let winner = try XCTUnwrap(outcome.verifyRows.first { $0.depth == 3 })
        XCTAssertTrue(winner.isBlockDrafter)
        XCTAssertEqual(winner.acceptedDrafts, 997)
        XCTAssertEqual(winner.draftedTokens, 1742)
        let effective = try XCTUnwrap(winner.effectiveMeanAcceptance)
        XCTAssertEqual(effective, 997.0 / 1742.0, accuracy: 0.002)

        let verification = ForgeVerification(
            arTokS: 212.4,
            tokSByDepth: [0: 212.4, 3: 284.7],
            acceptanceByDepth: [:],
            bestDepth: 3,
            multiplierVsAr: 1.34,
            verifiedOnHardware: "Apple M5 Max · 128 GB",
            sampler: ForgeSampler(temperature: 1.0, topP: 0.95, topK: 20),
            generationMode: "block-drafter",
            acceptanceRate: 0.5723,
            acceptedDrafts: 997,
            draftedTokens: 1742
        )
        XCTAssertTrue(verification.isBlockDrafter)
        XCTAssertEqual(try XCTUnwrap(verification.meanAcceptance(for: 3)), 0.5723, accuracy: 0.001)
    }

    func testDirectoryAllocatedBytesCountsOnlyTargetFolder() throws {
        let root = try temporaryDirectory()
        let selected = root.appendingPathComponent("SelectedPack", isDirectory: true)
        let sibling = root.appendingPathComponent("SiblingPack", isDirectory: true)
        try FileManager.default.createDirectory(at: selected, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: sibling, withIntermediateDirectories: true)

        try Data(repeating: 0xAA, count: 65_536).write(to: selected.appendingPathComponent("weights.bin"))
        try Data(repeating: 0xBB, count: 262_144).write(to: sibling.appendingPathComponent("weights.bin"))

        let selectedSize = ForgeOrchestrator.directoryAllocatedBytes(at: selected.path)
        XCTAssertGreaterThanOrEqual(selectedSize, 65_536)
        XCTAssertLessThan(selectedSize, 200_000)
    }
}
