import XCTest
import MTPLXAppCore

@testable import MTPLXAppHost

/// What Model controls shows, and can save, for a Qwen 4 model while no
/// daemon is up to publish `model_controls`. It has to be the engine's own
/// family contract (mtplx/backends/descriptors.py): a fallback that named the
/// 3.6-era 0.6 sampler, or Flash-Next's ladder, would be written into
/// settings and launched.
final class Qwen4InferenceFallbackTests: XCTestCase {
    func testEveryQwen4FamilyFallsBackToTheNativeSampler() {
        for family in ["qwen4", "qwen4_moe", "qwen4_exp"] {
            let sampler = InferenceParamsOverlay.fallbackSamplingDefaults(forFamily: family)
            XCTAssertEqual(sampler.temperature, 1.0, family)
            XCTAssertEqual(sampler.topP, 0.95, family)
            XCTAssertEqual(sampler.topK, 20, family)
        }
        // The 3.6-era coding sampler stays where it belongs.
        XCTAssertEqual(InferenceParamsOverlay.fallbackSamplingDefaults(forFamily: "qwen3_6").temperature, 0.6)
        XCTAssertEqual(InferenceParamsOverlay.fallbackSamplingDefaults(forFamily: "unknown").temperature, 0.6)
        XCTAssertEqual(InferenceParamsOverlay.fallbackSamplingDefaults(forFamily: "qwen3_8").temperature, 1.0)
    }

    func testReleasedQwen4HasItsOwnLadderWithNoMedium() {
        for family in ["qwen4", "qwen4_moe"] {
            let policy = InferenceParamsOverlay.fallbackReasoningPolicy(
                forFamily: family,
                model: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
            )
            XCTAssertTrue(policy.supported, family)
            XCTAssertEqual(policy.parser, "qwen4", family)
            XCTAssertEqual(policy.defaultMode, "auto", family)
            XCTAssertEqual(policy.effortLevels, ["xhigh", "high", "low", "off"], family)
            XCTAssertEqual(policy.defaultEffort, "high", family)
            XCTAssertFalse(policy.effortLevels?.contains("medium") ?? true, family)
        }
    }

    func testFlashNextKeepsItsOwnLadder() {
        let policy = InferenceParamsOverlay.fallbackReasoningPolicy(
            forFamily: "qwen4_exp",
            model: "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"
        )
        XCTAssertEqual(policy.parser, "qwen3")
        XCTAssertEqual(policy.effortLevels, ["xhigh", "medium", "low"])
        XCTAssertEqual(policy.defaultEffort, "xhigh")
    }

    /// The dial shows the thinking levels low to high; the ladder's "off"
    /// rung is the Reasoning switch, not a fourth segment.
    func testTheEffortDialReadsLowToHigh() {
        let dial = Qwen4Family.releasedEffortLevels.filter { $0 != "off" }
        XCTAssertEqual(InferenceParamsOverlay.effortLevelsLowToHigh(dial), ["low", "high", "xhigh"])
    }

    func testTheMoEDraftsAtDepthTwoByDefault() {
        let moe = InferenceParamsOverlay.fallbackDraftControl(forFamily: "qwen4_moe")
        XCTAssertEqual(moe.supported, true)
        XCTAssertEqual(moe.requestField, "depth")
        XCTAssertEqual(moe.defaultValue, 2)
        XCTAssertEqual(moe.minimum, 1)
        XCTAssertEqual(moe.maximum, 3)
        // Dense Qwen 4 and Flash-Next keep the Qwen default.
        XCTAssertEqual(InferenceParamsOverlay.fallbackDraftControl(forFamily: "qwen4").defaultValue, 3)
        XCTAssertEqual(InferenceParamsOverlay.fallbackDraftControl(forFamily: "qwen4_exp").defaultValue, 3)
    }

    func testQwen4IsNamedAsANativeMTPModelNotACustomOne() {
        let native = InferenceParamsOverlay.fallbackDisplayName(forFamily: "qwen3_8")
        for family in ["qwen4", "qwen4_moe", "qwen4_exp"] {
            XCTAssertEqual(InferenceParamsOverlay.fallbackDisplayName(forFamily: family), native, family)
        }
        XCTAssertNotEqual(InferenceParamsOverlay.fallbackDisplayName(forFamily: "unknown"), native)
    }

    func testContextWindowLabelCallsAllQwen4FamiliesQwen() {
        for family in ["qwen4", "qwen4_moe", "qwen4_exp"] {
            XCTAssertEqual(
                InferenceParamsOverlay.contextWindowModelLabel(forFamily: family),
                "Qwen",
                family
            )
        }
        XCTAssertEqual(
            InferenceParamsOverlay.contextWindowModelLabel(forFamily: "unknown"),
            "this model"
        )
    }

    func testResolvedBareSymlinkAndRenamedFolderExposeQwen4ReasoningControls() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("overlay-q4-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let resolved = root.appendingPathComponent("Bare-v6-QAD-3dn8-BF16", isDirectory: true)
        try FileManager.default.createDirectory(at: resolved, withIntermediateDirectories: true)
        try JSONSerialization.data(
            withJSONObject: [
                "arch_id": "qwen4-next",
                "model_family": "qwen4_moe",
                "base_trunk": "Qwen/Qwen4-35B-A3B",
            ]
        ).write(to: resolved.appendingPathComponent("mtplx_runtime.json"))
        try JSONSerialization.data(withJSONObject: ["model_type": "qwen4_moe"])
            .write(to: resolved.appendingPathComponent("config.json"))

        let symlink = root.appendingPathComponent("Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
        try FileManager.default.createSymbolicLink(atPath: symlink.path, withDestinationPath: resolved.path)

        for modelPath in [resolved.path, symlink.path] {
            let family = MTPLXModelOption.modelFamily(for: modelPath)
            XCTAssertEqual(family, "qwen4_moe", modelPath)
            let policy = InferenceParamsOverlay.fallbackReasoningPolicy(
                forFamily: family,
                model: modelPath
            )
            XCTAssertTrue(policy.supported, modelPath)
            XCTAssertEqual(policy.parser, "qwen4", modelPath)
            XCTAssertEqual(policy.effortLevels, ["xhigh", "high", "low", "off"], modelPath)
        }
    }

    func testInklingOfflineFallbacksExposeNativeSamplerDepthAndEffort() {
        let sampler = InferenceParamsOverlay.fallbackSamplingDefaults(forFamily: "inkling2")
        XCTAssertEqual(sampler.temperature, 1.0)
        XCTAssertEqual(sampler.topP, 1.0)
        XCTAssertEqual(sampler.topK, 0)

        let draft = InferenceParamsOverlay.fallbackDraftControl(forFamily: "inkling2")
        XCTAssertEqual(draft.supported, true)
        XCTAssertEqual(draft.requestField, "depth")
        XCTAssertEqual(draft.minimum, 1)
        XCTAssertEqual(draft.maximum, 7)
        XCTAssertEqual(draft.defaultValue, 3)
        XCTAssertEqual(draft.valueLabels, ["D1", "D2", "D3", "D4", "D5", "D6", "D7"])

        let reasoning = InferenceParamsOverlay.fallbackReasoningPolicy(
            forFamily: "inkling2",
            model: "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed"
        )
        XCTAssertTrue(reasoning.supported)
        XCTAssertEqual(reasoning.parser, "qwen3")
        XCTAssertEqual(reasoning.effortLevels, ["low", "medium", "high", "xhigh"])
        XCTAssertEqual(reasoning.defaultEffort, "high")
    }
}
