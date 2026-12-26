import Foundation
import XCTest

@testable import MTPLXAppCore

/// Three Forge defects a V3 user hits in the app: a build that asked for
/// pinned fans on a Mac that cannot pin them (and was refused after the
/// whole conversion), Qwen 4 formats the Metal engine does not serve, and
/// the 27B missing its engine badge. No build, model or fan helper runs.
final class ForgeV3FixTests: XCTestCase {
    private func temporaryDirectory() -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-forge-v3-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    // MARK: - Pinned fans

    /// A Mac's fan control as the build sees it: no daemon socket, and a
    /// fan helper in `~/.mtplx/bin` only when `helperInstalled`.
    private func fanControl(helperInstalled: Bool) throws -> FanControlInstaller {
        let home = temporaryDirectory()
        if helperInstalled {
            let helper = home.appendingPathComponent(".mtplx/bin/thermalforge")
            try FileManager.default.createDirectory(
                at: helper.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try Data("#!/bin/sh\nexit 0\n".utf8).write(to: helper)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: helper.path)
        }
        return FanControlInstaller(
            processEnvironment: [
                "HOME": home.path,
                "PATH": home.appendingPathComponent("empty-bin").path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            ],
            daemonSocketPaths: []
        )
    }

    func testForgeAsksForPinnedFansOnlyWhereTheyCanBePinned() throws {
        let fans = [MTPLXFanHardware.testFanCountKey: "2"]
        let fanless = [MTPLXFanHardware.testFanCountKey: "0"]

        // Fans and a helper that can hold them: the only case that asks.
        XCTAssertTrue(ForgeBuilder.canPinFans(environment: fans, fanControl: try fanControl(helperInstalled: true)))
        // A fanless MacBook Air never asks, helper or not.
        XCTAssertFalse(ForgeBuilder.canPinFans(environment: fanless, fanControl: try fanControl(helperInstalled: true)))
        XCTAssertFalse(ForgeBuilder.canPinFans(environment: fanless, fanControl: try fanControl(helperInstalled: false)))
        // Fans with no fan helper installed: `--max` could not start there.
        XCTAssertFalse(ForgeBuilder.canPinFans(environment: fans, fanControl: try fanControl(helperInstalled: false)))
        // A test run never reaches the Mac's real fan helper.
        XCTAssertFalse(ForgeBuilder.canPinFans(environment: fans))
    }

    private func request(maxFans: Bool) -> ForgeBuilder.BuildRequest {
        ForgeBuilder.BuildRequest(
            sourceRepo: "Qwen/Qwen4-35B-A3B",
            recipe: ForgeRecipe(),
            brandedName: "My-Qwen4",
            outputDir: "/out",
            runID: "run-1",
            maxFans: maxFans,
            modelDirectory: "/models"
        )
    }

    func testTheBuildCommandCarriesMaxOnlyWhenAsked() {
        let without = ForgeBuilder.buildArguments(for: request(maxFans: false), recipeJSON: "{}", outputDir: "/out")
        XCTAssertFalse(without.contains("--max"), "\(without)")
        XCTAssertEqual(Array(without.prefix(4)), ["forge", "build", "--repo", "Qwen/Qwen4-35B-A3B"])

        let with = ForgeBuilder.buildArguments(for: request(maxFans: true), recipeJSON: "{}", outputDir: "/out")
        XCTAssertTrue(with.contains("--max"))

        // The safe default: a request that says nothing does not pin fans.
        let unspecified = ForgeBuilder.BuildRequest(
            sourceRepo: "a/b", recipe: ForgeRecipe(), brandedName: "n", outputDir: "/out", runID: "r"
        )
        XCTAssertFalse(unspecified.maxFans)
    }

    func testTheBuildChildIsToldWhereTheBundledFanHelperIs() {
        let key = "MTPLX_BUNDLED_THERMALFORGE"
        let caller = ["HOME": "/Users/tester", "PATH": "/usr/bin:/bin", "HF_HOME": "/Users/tester/.hf"]

        let environment = ForgeBuilder.buildEnvironment(
            for: request(maxFans: true),
            processEnvironment: caller,
            bundledThermalForge: "/Applications/MTPLX.app/Contents/Resources/ThermalForge/thermalforge"
        )
        XCTAssertEqual(environment[key], "/Applications/MTPLX.app/Contents/Resources/ThermalForge/thermalforge")
        XCTAssertEqual(environment["MTPLX_MODEL_DIR"], "/models")
        XCTAssertEqual(environment["MTPLX_FORGE_MODEL_ROOT"], "/models")
        XCTAssertEqual(environment["HF_HOME"], "/Users/tester/.hf", "Forge keeps its caller's variables")

        // A helper the caller named is left alone, and a build with no
        // bundled helper (a development run) names none.
        var named = caller
        named[key] = "/custom/thermalforge"
        XCTAssertEqual(
            ForgeBuilder.buildEnvironment(
                for: request(maxFans: true), processEnvironment: named, bundledThermalForge: "/bundled"
            )[key],
            "/custom/thermalforge"
        )
        XCTAssertNil(
            ForgeBuilder.buildEnvironment(
                for: request(maxFans: false), processEnvironment: caller, bundledThermalForge: nil
            )[key]
        )
    }

    func testTheAppNoLongerHardcodesPinnedFansForForge() throws {
        let source = try String(
            contentsOf: URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .appendingPathComponent("Sources/MTPLXAppCore/Forge/ForgeOrchestrator.swift"),
            encoding: .utf8
        )
        XCTAssertFalse(source.contains("maxFans: true"), "the build must ask the Mac, not assume fans")
        XCTAssertTrue(source.contains("maxFans: ForgeBuilder.canPinFans()"))
    }

    // MARK: - Qwen 4 formats

    private func format(_ bits: Int, _ group: Int) -> ForgeRecipe.BodyFormat {
        ForgeRecipe.BodyFormat(bits: bits, groupSize: group)
    }

    func testQwen4MoESourcesAreOfferedOnlyTheFormatsTheEngineServes() {
        let served = [format(4, 32), format(4, 64), format(8, 64)]
        XCTAssertEqual(ForgeRecipe.bodyFormats(forSource: "Qwen/Qwen4-35B-A3B"), served)
        XCTAssertEqual(ForgeRecipe.bodyFormats(forSource: "Qwen/Qwen3.8-Flash-Next"), served)
        // Told from the config when the name does not say it.
        XCTAssertEqual(ForgeRecipe.bodyFormats(forSource: "someone/my-finetune", modelType: "qwen4_moe"), served)
        XCTAssertEqual(ForgeRecipe.bodyFormats(forSource: "someone/my-finetune", modelType: "qwen4_exp_text"), served)
        // None of the widths or groups that decline every routed-expert layer.
        for unserved in [format(3, 64), format(5, 64), format(6, 64), format(4, 128), format(8, 128), format(8, 32)] {
            XCTAssertFalse(served.contains(unserved), "\(unserved)")
        }

        // Every other source keeps the full set.
        let all = ForgeRecipe.allBodyFormats
        XCTAssertEqual(all.count, 15)
        XCTAssertEqual(ForgeRecipe.bodyFormats(forSource: "Qwen/Qwen3.6-27B"), all)
        XCTAssertEqual(ForgeRecipe.bodyFormats(forSource: "Qwen/Qwen3.8-27B", modelType: "qwen3_5"), all)
        XCTAssertEqual(ForgeRecipe.bodyFormats(forSource: ""), all)
    }

    func testARecipeTheEngineDoesNotServeIsMovedOntoOneItDoes() {
        let served = ForgeRecipe.qwen4MoEBodyFormats
        func moved(_ bits: Int, _ group: Int) -> ForgeRecipe.BodyFormat {
            let recipe = ForgeRecipe(bodyBits: bits, bodyGroupSize: group).constrained(to: served)
            return format(recipe.bodyBits, recipe.bodyGroupSize)
        }
        // Already served: untouched.
        XCTAssertEqual(moved(4, 64), format(4, 64))
        XCTAssertEqual(moved(4, 32), format(4, 32))
        XCTAssertEqual(moved(8, 64), format(8, 64))
        // The same width at a served group.
        XCTAssertEqual(moved(4, 128), format(4, 64))
        XCTAssertEqual(moved(8, 32), format(8, 64))
        XCTAssertEqual(moved(8, 128), format(8, 64))
        // A width that is not served at all lands on the app's default.
        for bits in [3, 5, 6] {
            XCTAssertEqual(moved(bits, 64), format(4, 64), "\(bits)-bit")
            XCTAssertEqual(moved(bits, 128), format(4, 64), "\(bits)-bit g128")
        }
        // Everything but the format is kept.
        let kept = ForgeRecipe(bodyBits: 6, bodyGroupSize: 128, mtpPolicy: .extractFromSidecar, bodyDtype: .fp16)
            .constrained(to: served)
        XCTAssertEqual(kept.mtpPolicy, .extractFromSidecar)
        XCTAssertEqual(kept.bodyDtype, .fp16)
        // An unrestricted source moves nothing.
        XCTAssertEqual(
            ForgeRecipe(bodyBits: 3, bodyGroupSize: 128).constrained(to: ForgeRecipe.allBodyFormats),
            ForgeRecipe(bodyBits: 3, bodyGroupSize: 128)
        )
    }

    // MARK: - The probe's size and peak

    private func runner(_ responses: [String: String]) -> HuggingFaceProbe.HTTPRunner {
        { url, _ in
            guard let body = responses[url.absoluteString] else { return (404, Data()) }
            return (200, Data(body.utf8))
        }
    }

    private func qwen4Responses(tree: String) -> [String: String] {
        [
            "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/config.json": """
            {
              "architectures": ["Qwen4MoEForConditionalGeneration"],
              "model_type": "qwen4_moe",
              "text_config": { "model_type": "qwen4_moe_text", "mtp_num_hidden_layers": 1 }
            }
            """,
            "https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/tree/main": tree,
            "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/model.safetensors.index.json": """
            { "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "mtp.fc.weight": "model-00002-of-00002.safetensors" } }
            """,
        ]
    }

    func testTheQwen4ProbeReportsItsSizeAndPeak() async {
        // 40 GB and 30 GB shards. A large file's real size is under `lfs`;
        // the small `size` beside it is the pointer's.
        let tree = """
        [
          { "path": "config.json", "size": 2048 },
          { "path": "model.safetensors.index.json", "size": 90000 },
          { "path": "model-00001-of-00002.safetensors", "size": 135, "lfs": { "size": 40000000000 } },
          { "path": "model-00002-of-00002.safetensors", "size": 30000000000 },
          { "path": "tokenizer.json", "size": 11000000 }
        ]
        """
        let probe = HuggingFaceProbe(runner: runner(qwen4Responses(tree: tree)))
        let result = await probe.forgeProbe(repo: "Qwen/Qwen4-35B-A3B")

        XCTAssertEqual(result.verdict, .forgeable, result.message)
        XCTAssertEqual(result.sourceFormat, .bf16Native)
        XCTAssertEqual(result.modelType, "qwen4_moe_text")
        XCTAssertEqual(result.estimatedSizeBytes, 70_000_000_000, "weights only, at their real sizes")
        // 70 GB of 16-bit weights forged to about 4.5 bits, plus a fifth to run.
        let expected = 70_000_000_000.0 * (4.5 / 16) * 1.2 / 1_073_741_824
        XCTAssertEqual(result.estimatedPeakGiB ?? 0, expected, accuracy: 0.01)
        XCTAssertGreaterThan(result.estimatedPeakGiB ?? 0, 16, "an 8 GB Mac must not read as a fit")
        // The Advanced editor narrows from what the probe carries.
        XCTAssertEqual(
            ForgeRecipe.bodyFormats(forSource: result.hfRepo, modelType: result.modelType),
            ForgeRecipe.qwen4MoEBodyFormats
        )
    }

    /// Flash-Next is a download of 106 GB. A Mac that cannot run it hears
    /// that when the name is checked, and nothing is asked of the network.
    func testAModelThisMacCannotRunIsRefusedWhenItsNameIsChecked() async {
        let offline = HuggingFaceProbe(macGiB: 32, runner: { url, _ in
            XCTFail("asked the network: \(url)")
            throw URLError(.notConnectedToInternet)
        })
        for repo in ["Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed", "https://huggingface.co/Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed"] {
            let result = await offline.probe(repo: repo)
            XCTAssertEqual(result.verdict, .tooLarge, repo)
            XCTAssertTrue(result.message.hasPrefix("Needs a Mac with "), result.message)
            XCTAssertTrue(result.answers(repo))
            var state = OnboardingFeatureState(step: .modelPick, pick: .other(hfRepo: repo))
            state.record(result)
            XCTAssertFalse(state.canAdvance, "the first start must not go on to the download")
        }
    }

    func testAProbeWithNoSizesSaysNothingInsteadOfZero() async {
        let tree = """
        [
          { "path": "model.safetensors.index.json" },
          { "path": "model-00001-of-00002.safetensors" },
          { "path": "model-00002-of-00002.safetensors" }
        ]
        """
        let probe = HuggingFaceProbe(runner: runner(qwen4Responses(tree: tree)))
        let result = await probe.forgeProbe(repo: "Qwen/Qwen4-35B-A3B")
        XCTAssertEqual(result.verdict, .forgeable, result.message)
        XCTAssertNil(result.estimatedSizeBytes)
        XCTAssertNil(result.estimatedPeakGiB)
    }

    func testAnAlreadyQuantizedSourceKeepsItsSizeInTheEstimate() {
        let bytes: Int64 = 20_000_000_000
        let quantized = HuggingFaceProbe.estimatedForgedPeakGiB(sourceWeightBytes: bytes, format: .mlxAffine)
        let fullPrecision = HuggingFaceProbe.estimatedForgedPeakGiB(sourceWeightBytes: bytes, format: .bf16Native)
        XCTAssertEqual(quantized ?? 0, 20_000_000_000.0 * 1.2 / 1_073_741_824, accuracy: 0.01)
        XCTAssertLessThan(fullPrecision ?? .infinity, quantized ?? 0)
        XCTAssertNil(HuggingFaceProbe.estimatedForgedPeakGiB(sourceWeightBytes: 0, format: .bf16Native))
        XCTAssertEqual(
            HuggingFaceProbe.publishedWeightBytes([
                ["path": "a.safetensors", "size": 10],
                ["path": "b.SAFETENSORS", "size": 1, "lfs": ["size": 500]],
                ["path": "readme.md", "size": 9000],
            ]),
            510
        )
    }

    // MARK: - The 27B engine badge

    private func card(_ id: String) throws -> MTPLXModelOption {
        try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == id }, id)
    }

    private func mac(denseShapes: [[Int]]) -> DetectedHardware {
        DetectedHardware(
            chipName: "Apple M5 Max",
            unifiedMemoryBytes: Int64(128) << 30,
            nativeEngineArchitectures: ["qwen3_5"],
            nativeEngineDenseShapes: denseShapes
        )
    }

    func testEveryQwen38_27BCardCarriesTheEngineBadge() throws {
        let ids = [
            "qwen38-27b-bare-speed", "qwen38-27b-optimized-speed", "qwen38-27b-optimized-quality",
            "qwen38-27b-bare-speed-fp16", "qwen38-27b-optimized-speed-fp16", "qwen38-27b-optimized-quality-fp16",
        ]
        // The engine serves the dense line at three sizes: 4B, 9B and 27B.
        let engine = mac(denseShapes: [[2560, 9216], [4096, 12288], [5120, 17408]])
        for id in ids {
            let option = try card(id)
            XCTAssertEqual(option.denseVerifyShape, [5120, 17408], id)
            XCTAssertEqual(option.checkpointArchitecture, "qwen3_5", id)
            XCTAssertTrue(engine.nativeEngineServes(option), "\(id) must carry the badge")
        }
        // An engine that serves only the smaller two makes no claim for it.
        let smaller = mac(denseShapes: [[2560, 9216], [4096, 12288]])
        XCTAssertFalse(smaller.nativeEngineServes(try card("qwen38-27b-optimized-speed")))
        // And one that does not serve the dense line at all shows nothing.
        let none = DetectedHardware(
            chipName: "Apple M5 Max",
            unifiedMemoryBytes: Int64(128) << 30,
            nativeEngineArchitectures: ["qwen4_moe"],
            nativeEngineDenseShapes: [[5120, 17408]]
        )
        XCTAssertFalse(none.nativeEngineServes(try card("qwen38-27b-optimized-speed")))
    }

    /// A pack folder whose config states the dense hybrid geometry.
    private func installedPack(
        layers: Int, heads: Int, valueHeads: Int, width: Int, mlp: Int
    ) throws -> MTPLXModelOption {
        let folder = temporaryDirectory().appendingPathComponent("Custom-27B-Pack", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let config: [String: Any] = [
            "model_type": "qwen3_5",
            "text_config": [
                "model_type": "qwen3_5_text",
                "hidden_size": width, "intermediate_size": mlp, "num_hidden_layers": layers,
                "head_dim": 256, "num_attention_heads": heads, "num_key_value_heads": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": valueHeads,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
                "layer_types": (0..<layers).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" },
            ],
        ]
        try JSONSerialization.data(withJSONObject: config)
            .write(to: folder.appendingPathComponent("config.json"))
        return MTPLXModelOption(
            id: "custom-pack",
            displayName: "Custom",
            shortName: "Custom",
            detail: "",
            hfModelID: folder.path,
            localCandidates: [folder.path]
        )
    }

    func testAnInstalled64LayerPackReadsItsShapeFromItsConfig() throws {
        // The real 27B geometry, as the published packs state it.
        let pack27B = try installedPack(layers: 64, heads: 24, valueHeads: 48, width: 5120, mlp: 17408)
        XCTAssertEqual(pack27B.denseVerifyShape, [5120, 17408])
        XCTAssertTrue(mac(denseShapes: [[5120, 17408]]).nativeEngineServes(pack27B))

        // The 32-layer sizes keep working.
        let pack9B = try installedPack(layers: 32, heads: 16, valueHeads: 32, width: 4096, mlp: 12288)
        XCTAssertEqual(pack9B.denseVerifyShape, [4096, 12288])

        // A depth the engine has no geometry for, and a 64-layer pack with
        // the 32-layer heads, make no claim.
        XCTAssertNil(try installedPack(layers: 48, heads: 24, valueHeads: 48, width: 5120, mlp: 17408).denseVerifyShape)
        XCTAssertNil(try installedPack(layers: 64, heads: 16, valueHeads: 32, width: 5120, mlp: 17408).denseVerifyShape)
        XCTAssertNil(try installedPack(layers: 32, heads: 24, valueHeads: 48, width: 4096, mlp: 12288).denseVerifyShape)
    }
}
