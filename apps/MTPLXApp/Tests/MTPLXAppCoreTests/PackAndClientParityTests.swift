import Foundation
import XCTest
import os

@testable import MTPLXAppCore

/// Places where the app has to answer as the engine does: what counts as an
/// installed Qwen 4 pack, whether a pack has a vision tower, which id a pack
/// serves, which depth a launch pins, and where a client connects.
@MainActor
final class PackAndClientParityTests: XCTestCase {
    private var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("parity-fixture-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: scratch)
    }

    private func write(_ text: String, to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        try text.write(to: url, atomically: true, encoding: .utf8)
    }

    private func value(after flag: String, in arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: flag), index + 1 < arguments.count else { return nil }
        return arguments[index + 1]
    }

    // MARK: - Qwen4-35B packs: tokenizer-compat/tokenizer.json

    /// The files a Qwen4-35B-A3B pack ships, as on disk: no `tokenizer.json`
    /// at the root; the Hugging Face tokenizer sits under `tokenizer-compat/`
    /// beside a root `tiktoken.model`.
    private func makeQwen4Pack(named name: String, under parent: URL) throws -> URL {
        let folder = parent.appendingPathComponent(name, isDirectory: true)
        try write("{}", to: folder.appendingPathComponent("config.json"))
        try write("{}", to: folder.appendingPathComponent("tokenizer_config.json"))
        try write("tiktoken", to: folder.appendingPathComponent("tiktoken.model"))
        try write("{}", to: folder.appendingPathComponent("tokenizer-compat/tokenizer.json"))
        try write("{}", to: folder.appendingPathComponent("tokenizer-compat/tokenizer_config.json"))
        try write(
            #"{"model_family":"qwen4_moe","public_model_id":"mtplx-qwen4-35b-a3b-optimized-speed","served_model_id":"mtplx-qwen4-35b-a3b-optimized-speed"}"#,
            to: folder.appendingPathComponent("mtplx_runtime.json")
        )
        try write(
            #"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
            to: folder.appendingPathComponent("model.safetensors.index.json")
        )
        try Data([1]).write(to: folder.appendingPathComponent("model-00001-of-00001.safetensors"))
        try Data([2]).write(to: folder.appendingPathComponent("mtp.safetensors"))
        return folder
    }

    func testAQwen4PackWithItsTokenizerUnderTokenizerCompatVerifiesAsComplete() throws {
        for repo in [
            "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality-FP16",
        ] {
            let parent = scratch.appendingPathComponent(UUID().uuidString, isDirectory: true)
            let folder = try makeQwen4Pack(
                named: repo.replacingOccurrences(of: "/", with: "--"), under: parent
            )
            XCTAssertFalse(
                FileManager.default.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path)
            )
            // What the download step checks once the files are in.
            XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo), repo)
            // And with the repository read from the folder alone.
            XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: folder.path), repo)

            // No tokenizer.json anywhere is still an incomplete pack.
            try FileManager.default.removeItem(
                at: folder.appendingPathComponent("tokenizer-compat/tokenizer.json")
            )
            XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo), repo)
        }
    }

    func testAQwen4PackWithItsTokenizerUnderTokenizerCompatIsDiscoveredInTheLibrary() throws {
        let repo = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        for folderName in ["Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed", "Qwen4-35B-A3B-MTPLX-Optimized-Speed"] {
            let root = scratch.appendingPathComponent(UUID().uuidString, isDirectory: true)
            let folder = try makeQwen4Pack(named: folderName, under: root)
            let library = ModelLibrary(primaryDirectory: root.path)
            let catalog = MTPLXModelOption.pickerCatalog(
                customModels: [],
                currentModel: repo,
                modelLibrary: library
            )
            let option = try XCTUnwrap(catalog.first(where: { $0.matches(repo) }), folderName)
            XCTAssertEqual(option.id, "qwen4-35b-a3b-optimized-speed", folderName)
            XCTAssertEqual(
                option.installedLocalPath(in: library).map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().path },
                folder.resolvingSymlinksInPath().path,
                folderName
            )
            XCTAssertTrue(option.isInstalled(in: library), folderName)
        }
    }

    /// Every Qwen4-35B pack names a 12.8 GB n-gram table in `config.json`
    /// that the weight index does not list. A download that stopped before
    /// it is not an installed pack.
    func testAQwen4PackMissingItsDeclaredNgramTableIsIncomplete() throws {
        let repo = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        let folder = try makeQwen4Pack(named: "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed", under: scratch)
        try write(
            #"{"mlx_lm_extra_tensors":{"mtp_file":"mtp.safetensors","ngram_file":"ngram-table.safetensors"},"text_config":{"ngram_sidecar":true}}"#,
            to: folder.appendingPathComponent("config.json")
        )
        let table = folder.appendingPathComponent("ngram-table.safetensors")
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: folder.path))
        // Present but empty is still not the table.
        try Data().write(to: table)
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo))
        try Data([3]).write(to: table)
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: folder.path))

        // `ngram_sidecar` alone names the engine's default file.
        try write(#"{"text_config":{"ngram_sidecar":true}}"#, to: folder.appendingPathComponent("config.json"))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo))
        try FileManager.default.removeItem(at: table)
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo))
    }

    /// A split n-gram table is installed only when every piece is: one whole
    /// shard beside an empty or missing sibling is a download that stopped.
    func testAQwen4PackWithAnIncompleteSplitNgramTableIsIncomplete() throws {
        let repo = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        let folder = try makeQwen4Pack(named: "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed", under: scratch)
        try write(#"{"text_config":{"ngram_sidecar":true}}"#, to: folder.appendingPathComponent("config.json"))
        func complete() -> Bool { MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo) }
        func file(_ name: String) -> URL { folder.appendingPathComponent(name) }
        func clear() throws {
            for name in try FileManager.default.contentsOfDirectory(atPath: folder.path)
            where name.hasPrefix("ngram-table") {
                try FileManager.default.removeItem(at: file(name))
            }
        }

        // One whole shard and one empty shard.
        try Data([1]).write(to: file("ngram-table-shard-0.safetensors"))
        try Data().write(to: file("ngram-table-shard-1.safetensors"))
        XCTAssertFalse(complete())
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: folder.path))
        // An empty shard still breaks the load beside a whole single table.
        try Data([1]).write(to: file("ngram-table.safetensors"))
        XCTAssertFalse(complete())
        try Data([1]).write(to: file("ngram-table-shard-1.safetensors"))
        XCTAssertTrue(complete())

        // `-of-` names carry their count: 2 of 3 is not the table.
        try clear()
        try Data([1]).write(to: file("ngram-table-shard-00001-of-00003.safetensors"))
        try Data([1]).write(to: file("ngram-table-shard-00003-of-00003.safetensors"))
        XCTAssertFalse(complete())
        try Data([1]).write(to: file("ngram-table-shard-00002-of-00003.safetensors"))
        XCTAssertTrue(complete())

        // A gap in plain numbering is a missing shard.
        try clear()
        try Data([1]).write(to: file("ngram-table-shard-0.safetensors"))
        try Data([1]).write(to: file("ngram-table-shard-2.safetensors"))
        XCTAssertFalse(complete())

        // Per-layer files must cover every layer the config names
        // (`ple_layer_ids` is one-based, the file names zero-based).
        try clear()
        try write(
            #"{"text_config":{"ngram_sidecar":true,"ple_layer_ids":[2,6]}}"#,
            to: folder.appendingPathComponent("config.json")
        )
        try Data([1]).write(to: file("ngram-table-layer-1.safetensors"))
        XCTAssertFalse(complete())
        try Data().write(to: file("ngram-table-layer-5-shard-0000.safetensors"))
        XCTAssertFalse(complete())
        try Data([1]).write(to: file("ngram-table-layer-5-shard-0000.safetensors"))
        XCTAssertTrue(complete())
    }

    /// A root `tokenizer.json` is still accepted, as on every Qwen 3.x pack.
    func testARootTokenizerJSONStillVerifies() throws {
        let repo = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        let folder = try makeQwen4Pack(named: "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed", under: scratch)
        try FileManager.default.removeItem(at: folder.appendingPathComponent("tokenizer-compat"))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo))
        try write("{}", to: folder.appendingPathComponent("tokenizer.json"))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: folder.path, expectedRepoID: repo))
    }

    // MARK: - OpenCode depth on qwen4_moe

    func testOpenCodeLeavesDepthToTheEngineOnEveryQwen4_35BPack() throws {
        let builder = MTPLXCommandBuilder(environment: [:])
        for model in [
            "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality-FP16",
            "/Users/example/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed",
        ] {
            XCTAssertEqual(MTPLXModelOption.modelFamily(for: model), Qwen4Family.moe, model)
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: "/usr/bin/env", model: model, profile: "auto"),
                target: .openCode,
                launchID: "t"
            )
            // No pin: the engine uses the family's depth 2, the depth the
            // offline controls show.
            XCTAssertFalse(command.arguments.contains("--depth"), "\(model): \(command.arguments)")
            // The rest of the OpenCode lane is untouched.
            XCTAssertEqual(value(after: "--tool-prompt-mode", in: command.arguments), "hybrid", model)
            XCTAssertEqual(value(after: "--scheduler-mode", in: command.arguments), "serial", model)
        }
    }

    /// The literal depth 3 is a dense-Qwen decision and stays one.
    func testOpenCodeKeepsDepthThreeOnDenseQwen() throws {
        let builder = MTPLXCommandBuilder(environment: [:])
        for model in ["Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed", "Qwen/Qwen4-27B"] {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: "/usr/bin/env", model: model, profile: "auto"),
                target: .openCode,
                launchID: "t"
            )
            XCTAssertEqual(value(after: "--depth", in: command.arguments), "3", model)
        }
    }

    // MARK: - Vision on a single-file pack with no index

    /// A safetensors file: 8-byte little-endian header length, the JSON
    /// header, then the tensor bytes the header describes.
    private func writeSafetensors(tensorNames: [String], to url: URL) throws {
        var header: [String: Any] = ["__metadata__": ["format": "mlx"]]
        for (index, name) in tensorNames.enumerated() {
            header[name] = ["dtype": "F16", "shape": [1], "data_offset": [index * 2, index * 2 + 2]]
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        var data = Data()
        var length = UInt64(json.count).littleEndian
        withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
        data.append(json)
        data.append(Data(count: tensorNames.count * 2))
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        try data.write(to: url)
    }

    func testAnUnindexedSingleFilePackWithAVisionTowerSupportsVision() throws {
        for (fileName, key) in [
            ("model.safetensors", "vision_tower.patch_embed.proj.weight"),
            ("model.safetensors", "model.vision_tower.patch_embed.proj.weight"),
            ("model.safetensors", "embed_vision.embedding.weight"),
            ("model.safetensors", "model.embed_vision.embedding.weight"),
            ("model.safetensors", "visual.blocks.0.attn.qkv.weight"),
            ("model.safetensors", "model.visual.patch_embed.proj.weight"),
            ("weights.safetensors", "vision_tower.patch_embed.proj.weight"),
        ] {
            let folder = scratch.appendingPathComponent(UUID().uuidString, isDirectory: true)
            try write(#"{"vision_config":{}}"#, to: folder.appendingPathComponent("config.json"))
            try writeSafetensors(
                tensorNames: ["model.embed_tokens.weight", key],
                to: folder.appendingPathComponent(fileName)
            )
            XCTAssertFalse(
                FileManager.default.fileExists(atPath: folder.appendingPathComponent("model.safetensors.index.json").path)
            )
            XCTAssertTrue(MTPLXModelOption.supportsVision(model: folder.path), "\(fileName) \(key)")
        }
    }

    func testAnUnindexedSingleFilePackWithNoTowerIsTextOnly() throws {
        let folder = scratch.appendingPathComponent("text-only", isDirectory: true)
        try write(#"{"vision_config":{}}"#, to: folder.appendingPathComponent("config.json"))
        try writeSafetensors(
            // A tensor whose name only contains the marker is not a tower.
            tensorNames: ["model.embed_tokens.weight", "model.layers.0.not_vision_tower.weight"],
            to: folder.appendingPathComponent("model.safetensors")
        )
        XCTAssertFalse(MTPLXModelOption.supportsVision(model: folder.path))

        // A tower in the weights but no vision_config is not a vision pack.
        let noConfig = scratch.appendingPathComponent("no-vision-config", isDirectory: true)
        try write("{}", to: noConfig.appendingPathComponent("config.json"))
        try writeSafetensors(
            tensorNames: ["vision_tower.patch_embed.proj.weight"],
            to: noConfig.appendingPathComponent("model.safetensors")
        )
        XCTAssertFalse(MTPLXModelOption.supportsVision(model: noConfig.path))
    }

    func testTheHeaderProbeReadsNamesOnlyAndRefusesAnOversizedOrBrokenHeader() throws {
        let file = scratch.appendingPathComponent("probe/model.safetensors")
        try writeSafetensors(tensorNames: ["a.weight", "vision_tower.b.weight"], to: file)
        XCTAssertEqual(
            MTPLXModelOption.safetensorsTensorNames(at: file).map(Set.init),
            ["a.weight", "vision_tower.b.weight"]
        )
        // A header longer than the read limit is not read.
        XCTAssertNil(MTPLXModelOption.safetensorsTensorNames(at: file, limit: 8))

        // A length that runs past the end of the file, and a file that is not safetensors.
        let truncated = scratch.appendingPathComponent("probe/truncated.safetensors")
        var claimed = UInt64(4096).littleEndian
        var bytes = Data()
        withUnsafeBytes(of: &claimed) { bytes.append(contentsOf: $0) }
        bytes.append(Data("{".utf8))
        try bytes.write(to: truncated)
        XCTAssertNil(MTPLXModelOption.safetensorsTensorNames(at: truncated))
        let tiny = scratch.appendingPathComponent("probe/tiny.safetensors")
        try Data([0]).write(to: tiny)
        XCTAssertNil(MTPLXModelOption.safetensorsTensorNames(at: tiny))
        XCTAssertNil(MTPLXModelOption.safetensorsTensorNames(at: scratch.appendingPathComponent("probe/absent")))

        // A weight file with no header to speak of leaves the pack text-only.
        let folder = scratch.appendingPathComponent("stub-weights", isDirectory: true)
        try write(#"{"vision_config":{}}"#, to: folder.appendingPathComponent("config.json"))
        try Data([0]).write(to: folder.appendingPathComponent("model.safetensors"))
        XCTAssertFalse(MTPLXModelOption.supportsVision(model: folder.path))
    }

    /// The index still decides for an indexed pack: its single file is not opened.
    func testAnIndexedPackIsAnsweredFromItsIndex() throws {
        let folder = scratch.appendingPathComponent("indexed", isDirectory: true)
        try write(#"{"vision_config":{}}"#, to: folder.appendingPathComponent("config.json"))
        try write(
            #"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#,
            to: folder.appendingPathComponent("model.safetensors.index.json")
        )
        try writeSafetensors(
            tensorNames: ["vision_tower.patch_embed.proj.weight"],
            to: folder.appendingPathComponent("model.safetensors")
        )
        XCTAssertFalse(MTPLXModelOption.supportsVision(model: folder.path))

        // Every engine prefix in artifacts._VISION_TENSOR_PREFIXES is recognized in indexed packs too.
        for key in [
            "vision_tower.patch_embed.proj.weight",
            "model.vision_tower.encoder.layers.0.weight",
            "embed_vision.proj.weight",
            "model.embed_vision.proj.weight",
            "model.visual.patch_embed.proj.weight",
            "visual.blocks.0.attn.qkv.weight",
        ] {
            let indexedVision = scratch.appendingPathComponent(UUID().uuidString, isDirectory: true)
            try write(#"{"vision_config":{}}"#, to: indexedVision.appendingPathComponent("config.json"))
            try write(
                #"{"weight_map":{"model.embed_tokens.weight":"m.safetensors","\#(key)":"m.safetensors"}}"#,
                to: indexedVision.appendingPathComponent("model.safetensors.index.json")
            )
            XCTAssertTrue(MTPLXModelOption.supportsVision(model: indexedVision.path), key)
        }

        // Substring occurrences that are not leading prefixes stay text-only.
        for key in ["foo.model.vision_tower.weight", "model.not_embed_vision.weight"] {
            let indexedText = scratch.appendingPathComponent(UUID().uuidString, isDirectory: true)
            try write(#"{"vision_config":{}}"#, to: indexedText.appendingPathComponent("config.json"))
            try write(
                #"{"weight_map":{"\#(key)":"m.safetensors"}}"#,
                to: indexedText.appendingPathComponent("model.safetensors.index.json")
            )
            XCTAssertFalse(MTPLXModelOption.supportsVision(model: indexedText.path), key)
        }
    }

    func testTheRunningDaemonsAnswerOutranksThePackOnDisk() throws {
        let tower = scratch.appendingPathComponent("tower", isDirectory: true)
        try write(#"{"vision_config":{}}"#, to: tower.appendingPathComponent("config.json"))
        try writeSafetensors(
            tensorNames: ["vision_tower.patch_embed.proj.weight"],
            to: tower.appendingPathComponent("model.safetensors")
        )
        let plain = scratch.appendingPathComponent("plain", isDirectory: true)
        try write("{}", to: plain.appendingPathComponent("config.json"))

        XCTAssertTrue(MTPLXModelOption.supportsVision(model: tower.path, liveVision: nil))
        XCTAssertFalse(MTPLXModelOption.supportsVision(model: tower.path, liveVision: false))
        XCTAssertFalse(MTPLXModelOption.supportsVision(model: plain.path, liveVision: nil))
        XCTAssertTrue(MTPLXModelOption.supportsVision(model: plain.path, liveVision: true))
    }

    // MARK: - Vision on Gemma 4 assistant-pair bundles (mtplx_pair.json)

    private func makeGemma4Pair(
        _ name: String, target: String = "target", assistant: String = "assistant", pairJSON: String? = nil,
        targetConfig: String = #"{"model_type":"gemma4","vision_config":{"model_type":"gemma4_vision"}}"#,
        targetKeys: [String] = ["language_model.embed_tokens.weight", "vision_tower.patch.weight", "embed_vision.proj.weight"],
        assistantConfig: String? = #"{"model_type":"gemma4_assistant"}"#, assistantKeys: [String] = ["model.embed_tokens.weight"]
    ) throws -> URL {
        let pair = scratch.appendingPathComponent(name, isDirectory: true)
        try write(pairJSON ?? #"{"format_version":1,"layout":{"target":"\#(target)","assistant":"\#(assistant)"}}"#, to: pair.appendingPathComponent("mtplx_pair.json"))
        for (sub, cfg, keys) in [(target, targetConfig as String?, targetKeys), (assistant, assistantConfig, assistantKeys)] {
            let dir = pair.appendingPathComponent(sub, isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            if let cfg { try write(cfg, to: dir.appendingPathComponent("config.json")) }
            try write("{}", to: dir.appendingPathComponent("tokenizer.json"))
            let map = Dictionary(uniqueKeysWithValues: keys.map { ($0, "model.safetensors") })
            try JSONSerialization.data(withJSONObject: ["weight_map": map]).write(to: dir.appendingPathComponent("model.safetensors.index.json"))
            try Data([1]).write(to: dir.appendingPathComponent("model.safetensors"))
        }
        return pair
    }

    func testLocalGemmaPairUsesEnginePreflightWithoutCatalogRegistration() throws {
        let pair = try makeGemma4Pair("direct", pairJSON:
            #"{"format_version":1,"target":{"model_type":"gemma4"},"assistant":{"model_type":"gemma4_assistant"}}"#)
        let command = try MTPLXCommandBuilder(environment: [:]).buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: "/usr/bin/env", model: pair.path, profile: "auto"),
            target: .chat, launchID: "local-pair")
        XCTAssertFalse(command.arguments.contains("--unsafe-force-unverified"))
    }

    func testGemma4PairVisionRequiresTargetConfigTowerProjectorAndSafeLayout() throws {
        let fm = FileManager.default
        let fullCfg = #"{"model_type":"gemma4","vision_config":{"model_type":"gemma4_vision"}}"#
        let fullKeys = ["vision_tower.a.weight", "embed_vision.b.weight"]
        let std = try makeGemma4Pair("gemma4-std")
        let custom = try makeGemma4Pair("gemma4-custom", target: "verifier", assistant: "draft",
                                        targetKeys: ["model.vision_tower.patch.weight", "model.embed_vision.proj.weight"])
        for dir in [std, custom] {
            XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: dir.path) && MTPLXModelOption.supportsVision(model: dir.path), dir.lastPathComponent)
        }
        XCTAssertTrue(MTPLXModelOption.supportsVision(model: std.appendingPathComponent("target").path))
        XCTAssertFalse(MTPLXModelOption.supportsVision(model: std.path, liveVision: false))

        // HF-style symlinked files (unindexed header probe) succeed; dangling index symlink fails closed.
        let blobs = scratch.appendingPathComponent("hf-blobs", isDirectory: true)
        let linked = scratch.appendingPathComponent("gemma4-hf-links", isDirectory: true)
        for (f, body) in [("pair", #"{"format_version":1,"layout":{"target":"target","assistant":"assistant"}}"#), ("tcfg", fullCfg), ("acfg", #"{"model_type":"gemma4_assistant"}"#)] { try write(body, to: blobs.appendingPathComponent(f)) }
        try writeSafetensors(tensorNames: fullKeys, to: blobs.appendingPathComponent("weights"))
        for sub in ["target", "assistant"] { try fm.createDirectory(at: linked.appendingPathComponent(sub), withIntermediateDirectories: true) }
        for (dst, src) in [("mtplx_pair.json", "pair"), ("target/config.json", "tcfg"), ("assistant/config.json", "acfg"), ("target/model.safetensors", "weights")] { try fm.createSymbolicLink(at: linked.appendingPathComponent(dst), withDestinationURL: blobs.appendingPathComponent(src)) }
        XCTAssertTrue(MTPLXModelOption.supportsVision(model: linked.path))
        try fm.createSymbolicLink(at: linked.appendingPathComponent("target/model.safetensors.index.json"), withDestinationURL: scratch.appendingPathComponent("missing"))
        XCTAssertFalse(MTPLXModelOption.supportsVision(model: linked.path))

        // Missing tower/projector, wrong prefix, bad vision_config, and assistant-only/split weights fail closed.
        let towerOnly = try makeGemma4Pair("gemma4-tower-only", targetKeys: ["vision_tower.a.weight"])
        XCTAssertFalse(MTPLXModelOption.supportsVision(model: towerOnly.appendingPathComponent("target").path))
        XCTAssertTrue(MTPLXModelOption.supportsVision(model: towerOnly.path, liveVision: true))
        for bad in [
            towerOnly, try makeGemma4Pair("gemma4-proj-only", targetKeys: ["embed_vision.b.weight"]),
            try makeGemma4Pair("gemma4-wrong-prefix", targetKeys: ["model.visual.a.weight"]),
            try makeGemma4Pair("gemma4-no-vcfg", targetConfig: #"{"model_type":"gemma4","vision_config":null}"#),
            try makeGemma4Pair("gemma4-asst-only", targetKeys: ["language_model.a.weight"], assistantConfig: fullCfg, assistantKeys: fullKeys),
            try makeGemma4Pair("gemma4-split", targetKeys: ["vision_tower.a.weight"], assistantConfig: fullCfg, assistantKeys: fullKeys),
        ] { XCTAssertFalse(MTPLXModelOption.supportsVision(model: bad.path), bad.lastPathComponent) }

        // Escaping, malformed, aliased, broken-config, and dangling pair layouts fail closed for both APIs.
        let outside = try makeGemma4Pair("outside-vision").appendingPathComponent("target", isDirectory: true)
        for bad in [
            try makeGemma4Pair("gemma4-dotdot", pairJSON: #"{"layout":{"target":"../outside-vision/target","assistant":"assistant"}}"#),
            try makeGemma4Pair("gemma4-abs", pairJSON: #"{"layout":{"target":"\#(outside.path)","assistant":"assistant"}}"#),
            try makeGemma4Pair("gemma4-alias", pairJSON: #"{"layout":{"target":"target","assistant":"target"}}"#),
            try makeGemma4Pair("gemma4-bad-layout", pairJSON: #"{"layout":"target"}"#),
            try makeGemma4Pair("gemma4-no-asst", assistantConfig: nil),
            try makeGemma4Pair("gemma4-bad-asst", assistantConfig: "{broken"),
        ] { XCTAssertFalse(MTPLXModelOption.supportsVision(model: bad.path) || MTPLXModelOption.hasCompleteInstall(at: bad.path), bad.lastPathComponent) }
        for (name, dest) in [("gemma4-symlink-escape", outside), ("gemma4-dangling-dir", scratch.appendingPathComponent("missing-dir"))] {
            let bad = try makeGemma4Pair(name)
            try fm.removeItem(at: bad.appendingPathComponent("target"))
            try fm.createSymbolicLink(at: bad.appendingPathComponent("target"), withDestinationURL: dest)
            XCTAssertFalse(MTPLXModelOption.supportsVision(model: bad.path) || MTPLXModelOption.hasCompleteInstall(at: bad.path), name)
        }
    }

    /// The live answer reaches the files Pi and OpenCode read.
    func testPiAndOpenCodeTakeImageInputFromTheRunningDaemon() throws {
        let plain = scratch.appendingPathComponent("served-pack", isDirectory: true)
        try write("{}", to: plain.appendingPathComponent("config.json"))
        var configuration = MTPLXAppConfiguration(executablePath: "/usr/bin/env", model: plain.path)
        configuration.port = 18_231

        let openCodeURL = scratch.appendingPathComponent("opencode/opencode.json")
        let openCode = OpenCodeIntegration(
            configURL: openCodeURL,
            desktopSettingsStoreURL: scratch.appendingPathComponent("opencode/desktop-settings.json")
        )
        try openCode.sync(configuration: configuration, liveVision: true)
        let openCodeText = try String(contentsOf: openCodeURL, encoding: .utf8)
        XCTAssertTrue(openCodeText.contains("\"image\""), openCodeText)
        try openCode.sync(configuration: configuration)
        XCTAssertFalse(try String(contentsOf: openCodeURL, encoding: .utf8).contains("\"image\""))

        let piURL = scratch.appendingPathComponent("pi/models.json")
        let pi = PiIntegration(
            configURL: piURL,
            handoffDirectory: scratch.appendingPathComponent("pi/handoffs", isDirectory: true)
        )
        // Before the daemon is up the pack's files decide; once it reports
        // a tower, Pi is told.
        try pi.sync(configuration: configuration)
        XCTAssertFalse(try String(contentsOf: piURL, encoding: .utf8).contains("\"image\""))
        try pi.sync(configuration: configuration, liveVision: true)
        XCTAssertTrue(try String(contentsOf: piURL, encoding: .utf8).contains("\"image\""))
    }

    /// Pi keeps a model entry's fields across syncs, so "image" from a
    /// vision model outlived a switch to a daemon that loaded no tower.
    func testPiDropsImageInputWhenTheRunningDaemonReportsNoVision() throws {
        let plain = scratch.appendingPathComponent("served-pack", isDirectory: true)
        try write("{}", to: plain.appendingPathComponent("config.json"))
        var configuration = MTPLXAppConfiguration(executablePath: "/usr/bin/env", model: plain.path)
        configuration.port = 18_232
        let piURL = scratch.appendingPathComponent("pi-text-only/models.json")
        let pi = PiIntegration(
            configURL: piURL,
            handoffDirectory: scratch.appendingPathComponent("pi-text-only/handoffs", isDirectory: true)
        )
        func hasImage() throws -> Bool {
            try String(contentsOf: piURL, encoding: .utf8).contains("\"image\"")
        }
        try pi.sync(configuration: configuration, liveVision: true)
        XCTAssertTrue(try hasImage())
        // Offline, nothing is known: the entry stays as it was.
        try pi.sync(configuration: configuration)
        XCTAssertTrue(try hasImage())
        // The daemon's own answer is the truth.
        try pi.sync(configuration: configuration, liveVision: false)
        XCTAssertFalse(try hasImage())
        try pi.sync(configuration: configuration, liveVision: true)
        XCTAssertTrue(try hasImage())
    }

    /// Settings -> Executable path picks the CLI that serves; DeepSeek
    /// Harness opens through the same one, not whichever `mtplx` is on PATH.
    func testDeepSeekHarnessOpensThroughTheConfiguredExecutable() async throws {
        let custom = scratch.appendingPathComponent("custom-runtime/mtplx")
        try write("#!/bin/sh\n", to: custom)
        let seen = OSAllocatedUnfairLock<[URL]>(initialState: [])
        let harness = DeepSeekHarnessIntegration(
            processEnvironment: ["PATH": "/usr/bin:/bin"],
            runner: { executable, _, _ in
                seen.withLock { $0.append(executable) }
                return (0, Data(#"{"integration":"deepseek-harness","opened":true,"surface":"terminal"}"#.utf8), Data())
            }
        )
        let result = await harness.launch(
            port: 18_233, apiKey: nil, workspace: scratch.path, executablePath: custom.path
        )
        XCTAssertTrue(result.opened)
        XCTAssertEqual(seen.withLock { $0 }.map(\.path), [custom.path])
    }

    func testHarnessActivityOmitsPrivateLaunchURL() throws {
        let data = Data(#"{"integration":"deepseek-harness","opened":true,"surface":"web","url":"http://127.0.0.1:12345/private?token=secret#fragment"}"#.utf8)
        let result = try XCTUnwrap(DeepSeekHarnessIntegration.decode(data, command: "connect"))
        XCTAssertTrue(result.detail.contains("127.0.0.1:12345"))
        XCTAssertFalse(result.detail.contains("private"))
        XCTAssertFalse(result.detail.contains("secret"))
        XCTAssertFalse(result.detail.contains("fragment"))
    }

    // MARK: - A renamed pack folder keeps its stamped id

    func testARenamedQwen4FolderServesItsStampedIDAndKeepsItsEffortLadder() throws {
        for stamp in [
            #"{"model_family":"qwen4_moe","public_model_id":"mtplx-qwen4-35b-a3b-optimized-speed","served_model_id":"mtplx-qwen4-35b-a3b-optimized-speed"}"#,
            // Either key alone is enough.
            #"{"served_model_id":"mtplx-qwen4-35b-a3b-optimized-speed"}"#,
            #"{"public_model_id":"mtplx-qwen4-35b-a3b-optimized-speed"}"#,
        ] {
            let folder = scratch
                .appendingPathComponent(UUID().uuidString, isDirectory: true)
                .appendingPathComponent("workbench", isDirectory: true)
            try write("{}", to: folder.appendingPathComponent("config.json"))
            try write(stamp, to: folder.appendingPathComponent("mtplx_runtime.json"))

            let modelID = OpenCodeIntegration.modelID(for: folder.path)
            XCTAssertEqual(modelID, "mtplx-qwen4-35b-a3b-optimized-speed", stamp)
            XCTAssertEqual(PiIntegration.modelID(for: folder.path), modelID, stamp)
            XCTAssertEqual(
                OpenCodeIntegration.reasoningEffortLevels(forModelID: modelID),
                Qwen4Family.releasedEffortLevels,
                stamp
            )
            XCTAssertEqual(
                OpenCodeIntegration.resolvedReasoningEffort(forModelID: modelID, configuredEffort: nil),
                Qwen4Family.releasedDefaultEffort,
                stamp
            )
        }
    }

    func testAFolderWithNoStampStillFallsBackToItsName() throws {
        let folder = scratch.appendingPathComponent("workbench", isDirectory: true)
        try write("{}", to: folder.appendingPathComponent("config.json"))
        XCTAssertNil(OpenCodeIntegration.stampedModelID(inModelDirectory: folder.path))
        XCTAssertEqual(OpenCodeIntegration.modelID(for: folder.path), "workbench")

        // A stamp with nothing in it, and one that is not an object.
        try write(#"{"public_model_id":"  ","served_model_id":""}"#, to: folder.appendingPathComponent("mtplx_runtime.json"))
        XCTAssertEqual(OpenCodeIntegration.modelID(for: folder.path), "workbench")
        try write("[]", to: folder.appendingPathComponent("mtplx_runtime.json"))
        XCTAssertEqual(OpenCodeIntegration.modelID(for: folder.path), "workbench")

        // A repository id or an alias is not a folder and is never read from disk.
        XCTAssertNil(OpenCodeIntegration.stampedModelID(inModelDirectory: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"))
        XCTAssertNil(OpenCodeIntegration.stampedModelID(inModelDirectory: "workbench"))
    }

    /// The stamp is sanitized as the daemon sanitizes it.
    func testAStampedIDIsSanitizedAsTheDaemonDoes() throws {
        let folder = scratch.appendingPathComponent("derivative", isDirectory: true)
        try write(
            #"{"public_model_id":" My_Org/Custom Pack..V2- "}"#,
            to: folder.appendingPathComponent("mtplx_runtime.json")
        )
        XCTAssertEqual(OpenCodeIntegration.stampedModelID(inModelDirectory: folder.path), "my-org-custom-pack..v2")
    }

    // MARK: - DeepSeek Harness host

    func testDeepSeekHarnessConnectsToTheConfiguredBindHost() {
        func host(_ bind: String) -> String? {
            value(
                after: "--host",
                in: DeepSeekHarnessIntegration.arguments(host: bind, port: 18_080, workspace: "/tmp/w", surface: nil)
            )
        }
        // A daemon bound to one LAN address is only reachable there.
        XCTAssertEqual(host("192.168.1.20"), "192.168.1.20")
        XCTAssertEqual(host("mac-studio.local"), "mac-studio.local")
        // Wildcards and localhost connect over loopback.
        XCTAssertEqual(host("0.0.0.0"), "127.0.0.1")
        XCTAssertEqual(host("::"), "127.0.0.1")
        XCTAssertEqual(host("localhost"), "127.0.0.1")
        XCTAssertEqual(host("127.0.0.1"), "127.0.0.1")
        XCTAssertEqual(host(""), "127.0.0.1")
        // The same resolution every other client uses.
        for bind in ["192.168.1.20", "0.0.0.0", "localhost", "10.0.0.7"] {
            XCTAssertEqual(host(bind), MTPLXServerURLs.connectHost(forBind: bind), bind)
        }
        // Unnamed, it is loopback, and the rest of the command is unchanged.
        XCTAssertEqual(
            DeepSeekHarnessIntegration.arguments(port: 18_080, workspace: "/tmp/w", surface: "web"),
            [
                "connect", "deepseek-harness", "--open", "--json",
                "--host", "127.0.0.1", "--port", "18080",
                "--api-key-env", "MTPLX_API_KEY", "--workspace", "/tmp/w", "--desktop",
            ]
        )
    }

    // MARK: - settings.json: the CLI's model-menu lists survive an app save

    private func rewriteSettings(at url: URL, _ change: (inout [String: Any]) -> Void) throws {
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        )
        change(&object)
        try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted])
            .write(to: url, options: [.atomic])
    }

    func testAnOutOfBandHiddenModelsAndModelOrderSurviveAnUnrelatedAppSave() throws {
        let settingsURL = scratch.appendingPathComponent("settings/settings.json")
        let store = MTPLXSettingsStore(settingsURL: settingsURL)
        let initial = MTPLXAppConfiguration(model: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed", port: 19_941)
        try store.save(initial)
        let backend = MTPLXBackendStore(configuration: initial, settingsStore: store, localFanRestorer: { true })
        backend.loadPersistedSettings()
        XCTAssertEqual(backend.configuration.hiddenModels, [])
        XCTAssertEqual(backend.configuration.modelOrder, [])

        // `mtplx models hide` / `mtplx models order` while the app is open.
        try rewriteSettings(at: settingsURL) { object in
            object["hidden_models"] = ["qwen36-27b-optimized-speed"]
            object["model_order"] = ["flash-next-optimized-speed", "qwen38-27b-optimized-speed"]
        }

        // An unrelated setting is saved from the app.
        var next = backend.configuration
        next.enableThermalPolling.toggle()
        try backend.saveSettings(next)

        let persisted = try store.load()
        XCTAssertEqual(persisted.enableThermalPolling, next.enableThermalPolling)
        XCTAssertEqual(persisted.hiddenModels, ["qwen36-27b-optimized-speed"])
        XCTAssertEqual(persisted.modelOrder, ["flash-next-optimized-speed", "qwen38-27b-optimized-speed"])
        // The app now holds what the file holds.
        XCTAssertEqual(backend.configuration.hiddenModels, persisted.hiddenModels)
        XCTAssertEqual(backend.configuration.modelOrder, persisted.modelOrder)

        // And a second unrelated save does not undo it either.
        var again = backend.configuration
        again.enableThermalPolling.toggle()
        try backend.saveSettings(again)
        XCTAssertEqual(try store.load().hiddenModels, ["qwen36-27b-optimized-speed"])
    }

    func testAListEditedInTheAppIsWrittenAndTheOtherListKeepsTheFilesValue() throws {
        let settingsURL = scratch.appendingPathComponent("settings/settings.json")
        let store = MTPLXSettingsStore(settingsURL: settingsURL)
        let initial = MTPLXAppConfiguration(
            model: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
            port: 19_942,
            hiddenModels: ["a"],
            modelOrder: ["a", "b"]
        )
        try store.save(initial)
        let backend = MTPLXBackendStore(configuration: initial, settingsStore: store, localFanRestorer: { true })

        try rewriteSettings(at: settingsURL) { object in
            object["hidden_models"] = ["a", "cli-hid-this"]
            object["model_order"] = ["b", "a"]
        }

        // The user hides a model in the app: that list is theirs to write.
        var next = backend.configuration
        next.hiddenModels = ["a", "c"]
        try backend.saveSettings(next)

        let persisted = try store.load()
        XCTAssertEqual(persisted.hiddenModels, ["a", "c"])
        XCTAssertEqual(persisted.modelOrder, ["b", "a"])
        XCTAssertEqual(backend.configuration.modelOrder, ["b", "a"])

        // Emptying a list in the app is an edit too, not "untouched".
        var cleared = backend.configuration
        cleared.hiddenModels = []
        try backend.saveSettings(cleared)
        XCTAssertEqual(try store.load().hiddenModels, [])
    }

    func testOpeningManageModelsReadsTheListsFromDisk() throws {
        let settingsURL = scratch.appendingPathComponent("settings/settings.json")
        let store = MTPLXSettingsStore(settingsURL: settingsURL)
        let initial = MTPLXAppConfiguration(model: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed", port: 19_943)
        try store.save(initial)
        let backend = MTPLXBackendStore(configuration: initial, settingsStore: store, localFanRestorer: { true })

        try rewriteSettings(at: settingsURL) { object in
            object["hidden_models"] = ["x"]
            object["model_order"] = ["y", "x"]
        }
        backend.refreshModelArrangementFromDisk()
        XCTAssertEqual(backend.configuration.hiddenModels, ["x"])
        XCTAssertEqual(backend.configuration.modelOrder, ["y", "x"])

        // A hide in the manager now builds on the file's list.
        var next = backend.configuration
        next.hiddenModels.append("z")
        try backend.saveSettings(next)
        XCTAssertEqual(try store.load().hiddenModels, ["x", "z"])

        // A file that cannot be read leaves the app's lists alone.
        try Data("not json".utf8).write(to: settingsURL)
        backend.refreshModelArrangementFromDisk()
        XCTAssertEqual(backend.configuration.hiddenModels, ["x", "z"])
        XCTAssertEqual(backend.configuration.modelOrder, ["y", "x"])
    }

    func testTheStoreReportsOnlyTheListsTheFileStates() throws {
        let settingsURL = scratch.appendingPathComponent("settings/settings.json")
        let store = MTPLXSettingsStore(settingsURL: settingsURL)
        XCTAssertEqual(store.persistedModelArrangement(), PersistedModelArrangement(hiddenModels: nil, modelOrder: nil))

        try write(#"{"hidden_models":[" a ","a","",3,"b"],"model_order":"oops"}"#, to: settingsURL)
        XCTAssertEqual(
            store.persistedModelArrangement(),
            PersistedModelArrangement(hiddenModels: ["a", "b"], modelOrder: nil)
        )

        // A list the file does not state is never taken as "empty".
        let carried = MTPLXAppConfiguration(hiddenModels: ["k"], modelOrder: ["m", "k"])
        let merged = store.mergingExternalModelArrangement(
            into: carried,
            lastSynced: PersistedModelArrangement(carried)
        )
        XCTAssertEqual(merged.hiddenModels, ["a", "b"])
        XCTAssertEqual(merged.modelOrder, ["m", "k"])
    }
}
