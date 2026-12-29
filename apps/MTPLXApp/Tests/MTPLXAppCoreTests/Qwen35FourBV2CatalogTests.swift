import Foundation
import XCTest
@testable import MTPLXAppCore

/// Qwen 3.5 4B Optimized Speed V2 catalog, recipe-based 5-bit exclusion,
/// RAM/chip fit policy, client model-id routing, and strict command parity.
final class Qwen35FourBV2CatalogTests: XCTestCase {
    private let v2ID = "qwen35-4b-optimized-speed-v2"
    private let v2Repo = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2"
    private let v2ServedID = "qwen3.5-4b-mtplx-optimized-speed-v2"
    private let v2Detail = "Full BF16 vision and calibrated multi-token prediction."
    private let v2FP16ID = "qwen35-4b-optimized-speed-v2-fp16"
    private let v2FP16Repo = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16"
    private let v2FP16ServedID = "qwen3.5-4b-mtplx-optimized-speed-v2-fp16"
    private let v2FP16Detail = "Full FP16 vision and calibrated multi-token prediction. FP16 build for M1 and M2 Macs."
    private let old4BitID = "qwen35-4b-optimized-speed"
    private let old4BitRepo = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed"
    private let qualityID = "qwen35-4b-optimized-quality"
    private let speed27V2ID = "optimized-speed-v2"
    private let speed27V2Repo = "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2"

    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    private func mac(_ generation: String, gib: Double) -> DetectedHardware {
        DetectedHardware(
            chipName: "Apple \(generation.uppercased())",
            appleSiliconGeneration: generation,
            unifiedMemoryBytes: Int64(gib * 1_073_741_824)
        )
    }

    private func temporaryDirectory(_ label: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-4b-v2-\(label)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func writeComplete4BPack(
        at dir: URL,
        publicModelID: String,
        configBits: Int? = 6,
        runtimeBodyBits: Int? = 6,
        includeVisionShard: Bool = true,
        includeMTP: Bool = true,
        includeRuntime: Bool = true
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let quantSection: String
        if let configBits {
            quantSection = """
              "quantization": { "group_size": 64, "bits": \(configBits), "mode": "affine" },
              "quantization_config": { "group_size": 64, "bits": \(configBits), "mode": "affine" },
            """
        } else {
            quantSection = ""
        }
        let config = """
        {
          "model_type": "qwen3_5",
        \(quantSection)
          "vision_config": { "depth": 24, "hidden_size": 1024 },
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "num_hidden_layers": 32,
            "head_dim": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "max_position_embeddings": 262144
          }
        }
        """
        try config.write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        let index = """
        {
          "weight_map": {
            "model.embed_tokens.weight": "model.safetensors",
            "vision_tower.patch_embed.proj.weight": "model-vision.safetensors"
          }
        }
        """
        try index.write(to: dir.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try Data([1, 2, 3, 4]).write(to: dir.appendingPathComponent("model.safetensors"))
        if includeVisionShard {
            try Data([5, 6, 7, 8]).write(to: dir.appendingPathComponent("model-vision.safetensors"))
        }
        if includeMTP {
            try Data([9, 10, 11, 12]).write(to: dir.appendingPathComponent("mtp.safetensors"))
        }
        if includeRuntime {
            let provenanceSection: String
            if let runtimeBodyBits {
                provenanceSection = """
                  ,
                  "forge_provenance": {
                    "forged_locally": true,
                    "forge_recipe": {
                      "body_bits": \(runtimeBodyBits),
                      "body_group_size": 64,
                      "body_mode": "affine"
                    }
                  }
                """
            } else {
                provenanceSection = ""
            }
            let runtime = """
            {
              "arch_id": "qwen3-next-mtp",
              "artifact_role": "forge-local",
              "base_trunk": "Qwen/Qwen3.5-4B",
              "mtp_depth_default": 3,
              "mtp_depth_max": 3,
              "public_model_id": "\(publicModelID)",
              "verified_on": {
                "model": "\(publicModelID)"
              }\(provenanceSection)
            }
            """
            try runtime.write(to: dir.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        }
    }

    func testCatalogEntryFieldsNoBitSuffixAndAllLocaleTranslations() throws {
        let model = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == v2ID })
        XCTAssertEqual(model.displayName, "Qwen 3.5 4B Optimized Speed V2")
        XCTAssertEqual(model.shortName, "Qwen 3.5 4B Optimized Speed V2")
        XCTAssertEqual(model.detail, v2Detail)
        XCTAssertFalse(model.detail.lowercased().contains("recommended"))
        XCTAssertFalse(model.detail.lowercased().contains("bit"))
        XCTAssertFalse(model.detail.contains("\u{2014}"))
        XCTAssertEqual(model.hfModelID, v2Repo)
        XCTAssertFalse(model.hfModelID.lowercased().contains("6bit"))
        XCTAssertTrue(model.aliases.allSatisfy { !$0.lowercased().contains("bit") })
        XCTAssertTrue(model.localCandidates.allSatisfy { !$0.lowercased().contains("6bit") })
        XCTAssertEqual(model.sizeBytes, 4_521_313_534)
        XCTAssertEqual(model.peakMemoryGiB, 5.46, accuracy: 0.001)
        XCTAssertNil(model.ssdResidentMemoryGiB)
        XCTAssertEqual(model.effectiveResidentMemoryGiB, 5.46, accuracy: 0.001)
        XCTAssertEqual(model.recommendedFor, [.modernApple])
        XCTAssertFalse(model.arOnly)
        XCTAssertEqual(model.modelFamily, "qwen3_5")
        XCTAssertEqual(model.checkpointArchitecture, "qwen3_5")
        XCTAssertTrue(model.localCandidates.contains("~/.mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2"))
        XCTAssertEqual(
            ModelPickerFamilyGroup.group(displayName: model.displayName, reference: model.hfModelID),
            .qwen35
        )
        for language in AppLanguage.allCases {
            L10n.activate(language)
            let translated = model.localizedDetail
            XCTAssertFalse(translated.isEmpty, language.code)
            XCTAssertFalse(translated.contains("\u{2014}"), language.code)
            if language != .english {
                XCTAssertNotEqual(translated, v2Detail, language.code)
            }
        }

        L10n.activate(.english)
        let fp16 = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == v2FP16ID })
        XCTAssertEqual(fp16.displayName, "Qwen 3.5 4B Optimized Speed V2 FP16")
        XCTAssertEqual(fp16.shortName, "Qwen 3.5 4B Optimized Speed V2 FP16")
        XCTAssertEqual(fp16.detail, v2FP16Detail)
        XCTAssertFalse(fp16.detail.lowercased().contains("recommended"))
        XCTAssertFalse(fp16.detail.lowercased().contains("bit"))
        XCTAssertFalse(fp16.detail.contains("\u{2014}"))
        XCTAssertEqual(fp16.hfModelID, v2FP16Repo)
        XCTAssertFalse(fp16.hfModelID.lowercased().contains("6bit"))
        XCTAssertTrue(fp16.aliases.allSatisfy { !$0.lowercased().contains("bit") })
        XCTAssertTrue(fp16.localCandidates.allSatisfy { !$0.lowercased().contains("6bit") })
        XCTAssertEqual(fp16.sizeBytes, 4_521_321_027)
        XCTAssertEqual(fp16.peakMemoryGiB, 5.46, accuracy: 0.001)
        XCTAssertNil(fp16.ssdResidentMemoryGiB)
        XCTAssertEqual(fp16.effectiveResidentMemoryGiB, 5.46, accuracy: 0.001)
        XCTAssertEqual(fp16.recommendedFor, [.legacyApple])
        XCTAssertFalse(fp16.arOnly)
        XCTAssertEqual(fp16.modelFamily, "qwen3_5")
        XCTAssertEqual(fp16.checkpointArchitecture, "qwen3_5")
        XCTAssertTrue(fp16.localCandidates.contains("~/.mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16"))
        XCTAssertEqual(
            ModelPickerFamilyGroup.group(displayName: fp16.displayName, reference: fp16.hfModelID),
            .qwen35
        )
        for language in AppLanguage.allCases {
            L10n.activate(language)
            let translated = fp16.localizedDetail
            XCTAssertFalse(translated.isEmpty, language.code)
            XCTAssertFalse(translated.contains("\u{2014}"), language.code)
            if language != .english {
                XCTAssertNotEqual(translated, v2FP16Detail, language.code)
            }
        }
    }

    func testCompleteInstallVisionAndHFHubSnapshotDiscovery() throws {
        let root = try temporaryDirectory("install")
        defer { try? FileManager.default.removeItem(at: root) }

        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let officialFolder = root.appendingPathComponent("Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(at: officialFolder, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2")

        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: officialFolder.path, expectedRepoID: v2Repo))
        XCTAssertTrue(MTPLXModelOption.supportsVision(model: officialFolder.path))
        XCTAssertTrue(MTPLXModelOption.representsOfficialCatalogPack(officialFolder.path))
        XCTAssertEqual(MTPLXModelOption.option(matching: officialFolder.path)?.id, v2ID)

        // Partial installs missing vision shard, MTP sidecar, or runtime manifest must fail closed.
        let missingVision = root.appendingPathComponent("missing-vision", isDirectory: true)
        try writeComplete4BPack(at: missingVision, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", includeVisionShard: false)
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: missingVision.path, expectedRepoID: v2Repo))

        let missingMTP = root.appendingPathComponent("missing-mtp", isDirectory: true)
        try writeComplete4BPack(at: missingMTP, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", includeMTP: false)
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: missingMTP.path, expectedRepoID: v2Repo))

        let missingRuntime = root.appendingPathComponent("missing-runtime", isDirectory: true)
        try writeComplete4BPack(at: missingRuntime, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", includeRuntime: false)
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: missingRuntime.path, expectedRepoID: v2Repo))

        // HF Hub cache layout (`models--Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2/snapshots/<rev>`).
        let hfHub = root.appendingPathComponent("hf-hub", isDirectory: true)
        let repoDir = hfHub.appendingPathComponent("models--Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        let snapshot = repoDir.appendingPathComponent("snapshots/37104026ae51fd7fa857e1447c72a87f70b8e54e", isDirectory: true)
        try writeComplete4BPack(at: snapshot, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2")
        let refsDir = repoDir.appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: refsDir, withIntermediateDirectories: true)
        try "37104026ae51fd7fa857e1447c72a87f70b8e54e".write(
            to: refsDir.appendingPathComponent("main"),
            atomically: true,
            encoding: .utf8
        )

        let library = ModelLibrary(
            primaryDirectory: primary.path,
            environment: ["HF_HUB_CACHE": hfHub.path],
            includeHuggingFaceCache: true
        )
        let v2Option = try XCTUnwrap(MTPLXModelOption.option(matching: v2ID))
        let installedPath = try XCTUnwrap(v2Option.installedLocalPath(in: library))
        XCTAssertEqual(
            URL(fileURLWithPath: installedPath).resolvingSymlinksInPath().path,
            snapshot.resolvingSymlinksInPath().path
        )
        XCTAssertEqual(MTPLXModelOption.option(matching: snapshot.path)?.id, v2ID)
        XCTAssertTrue(MTPLXModelOption.representsOfficialCatalogPack(snapshot.path))

        // FP16 sibling complete install + HF Hub cache discovery.
        let officialFP16Folder = root.appendingPathComponent("Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16", isDirectory: true)
        try writeComplete4BPack(at: officialFP16Folder, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16")
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: officialFP16Folder.path, expectedRepoID: v2FP16Repo))
        XCTAssertTrue(MTPLXModelOption.supportsVision(model: officialFP16Folder.path))
        XCTAssertTrue(MTPLXModelOption.representsOfficialCatalogPack(officialFP16Folder.path))
        XCTAssertEqual(MTPLXModelOption.option(matching: officialFP16Folder.path)?.id, v2FP16ID)

        let fp16RepoDir = hfHub.appendingPathComponent("models--Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16", isDirectory: true)
        let fp16Snapshot = fp16RepoDir.appendingPathComponent("snapshots/48215137bf62ae8fb968f2558d83b98f81c9f65f", isDirectory: true)
        try writeComplete4BPack(at: fp16Snapshot, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16")
        let fp16RefsDir = fp16RepoDir.appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: fp16RefsDir, withIntermediateDirectories: true)
        try "48215137bf62ae8fb968f2558d83b98f81c9f65f".write(
            to: fp16RefsDir.appendingPathComponent("main"),
            atomically: true,
            encoding: .utf8
        )
        let fp16Option = try XCTUnwrap(MTPLXModelOption.option(matching: v2FP16ID))
        let fp16InstalledPath = try XCTUnwrap(fp16Option.installedLocalPath(in: library))
        XCTAssertEqual(
            URL(fileURLWithPath: fp16InstalledPath).resolvingSymlinksInPath().path,
            fp16Snapshot.resolvingSymlinksInPath().path
        )
        XCTAssertEqual(MTPLXModelOption.option(matching: fp16Snapshot.path)?.id, v2FP16ID)
        XCTAssertTrue(MTPLXModelOption.representsOfficialCatalogPack(fp16Snapshot.path))
    }

    func testFiveBitExperimentAtCollidingBasenameExcludedByConfigAndRecipe() throws {
        let root = try temporaryDirectory("five-bit-exclusion")
        defer { try? FileManager.default.removeItem(at: root) }

        let v2Option = try XCTUnwrap(MTPLXModelOption.option(matching: v2ID))
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let expRoot = root.appendingPathComponent("Models/mtplx", isDirectory: true)
        let fiveBitDir = expRoot.appendingPathComponent("Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(
            at: fiveBitDir,
            publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
            configBits: 5,
            runtimeBodyBits: 5
        )

        // Recipe check excludes the 5-bit experiment from official identity, reuse, and folding.
        XCTAssertNotNil(v2Option.packIdentityProblem(at: fiveBitDir.path))
        XCTAssertFalse(v2Option.matches(fiveBitDir.path))
        XCTAssertNil(MTPLXModelOption.option(matching: fiveBitDir.path))
        XCTAssertFalse(MTPLXModelOption.representsOfficialCatalogPack(fiveBitDir.path))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: fiveBitDir.path, expectedRepoID: v2Repo))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: fiveBitDir.path, expectedRepoID: nil))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(v2Repo, fiveBitDir.path))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(v2ID, fiveBitDir.path))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(old4BitRepo, fiveBitDir.path))
        XCTAssertNotEqual(ModelLibrary.listedPackName(atFolder: fiveBitDir.path), v2Option.displayName)

        // Even config-only 5-bit, runtime-only 5-bit, contradictory bits, or missing bits fail closed.
        let configOnly5 = root.appendingPathComponent("cfg5/Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(at: configOnly5, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", configBits: 5, runtimeBodyBits: nil)
        XCTAssertNotNil(v2Option.packIdentityProblem(at: configOnly5.path))
        XCTAssertNil(MTPLXModelOption.option(matching: configOnly5.path))

        let runtimeOnly5 = root.appendingPathComponent("rt5/Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(at: runtimeOnly5, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", configBits: nil, runtimeBodyBits: 5)
        XCTAssertNotNil(v2Option.packIdentityProblem(at: runtimeOnly5.path))
        XCTAssertNil(MTPLXModelOption.option(matching: runtimeOnly5.path))

        let contradictory = root.appendingPathComponent("mismatch/Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(at: contradictory, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", configBits: 6, runtimeBodyBits: 5)
        XCTAssertNotNil(v2Option.packIdentityProblem(at: contradictory.path))

        let unverifiedBits = root.appendingPathComponent("nobits/Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(at: unverifiedBits, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", configBits: nil, runtimeBodyBits: nil)
        XCTAssertNotNil(v2Option.packIdentityProblem(at: unverifiedBits.path))

        // Picker discovery with the 5-bit folder in a library root keeps it as a separate local row
        // and never attaches it to the official catalog pack.
        let library = ModelLibrary(
            primaryDirectory: primary.path,
            additionalDirectories: [expRoot.path],
            includeHuggingFaceCache: false
        )
        let rows = MTPLXModelOption.pickerCatalog(
            customModels: [],
            hardware: mac("m5", gib: 32),
            modelLibrary: library
        )
        let v2Row = try XCTUnwrap(rows.first { $0.id == v2ID })
        XCTAssertNil(v2Row.installedLocalPath(in: library))
        let canonicalFiveBit = fiveBitDir.resolvingSymlinksInPath().path
        let fiveBitRow = try XCTUnwrap(rows.first {
            $0.id.hasPrefix("local:") && $0.localCandidates.contains(canonicalFiveBit)
        })
        XCTAssertNotEqual(fiveBitRow.id, v2Row.id)

        // A genuine 6-bit official build in primary library IS matched and reused.
        let officialPull = primary.appendingPathComponent("Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(
            at: officialPull,
            publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
            configBits: 6,
            runtimeBodyBits: 6
        )
        XCTAssertNil(v2Option.packIdentityProblem(at: officialPull.path))
        XCTAssertEqual(MTPLXModelOption.option(matching: officialPull.path)?.id, v2ID)
        XCTAssertEqual(
            v2Option.installedLocalPath(in: library).map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().path },
            officialPull.resolvingSymlinksInPath().path
        )
        XCTAssertTrue(MTPLXModelOption.modelsMatch(v2Repo, officialPull.path))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(officialPull.path, fiveBitDir.path))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(v2Repo, old4BitRepo))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(v2Repo, speed27V2Repo))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(v2Repo, v2FP16Repo))

        // FP16 sibling also rejects colliding 5-bit local folders while accepting 6-bit official pulls.
        let v2FP16Option = try XCTUnwrap(MTPLXModelOption.option(matching: v2FP16ID))
        let fiveBitFP16Dir = expRoot.appendingPathComponent("Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16", isDirectory: true)
        try writeComplete4BPack(
            at: fiveBitFP16Dir,
            publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
            configBits: 5,
            runtimeBodyBits: 5
        )
        XCTAssertNotNil(v2FP16Option.packIdentityProblem(at: fiveBitFP16Dir.path))
        XCTAssertFalse(v2FP16Option.matches(fiveBitFP16Dir.path))
        XCTAssertNil(MTPLXModelOption.option(matching: fiveBitFP16Dir.path))
        XCTAssertFalse(MTPLXModelOption.representsOfficialCatalogPack(fiveBitFP16Dir.path))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: fiveBitFP16Dir.path, expectedRepoID: v2FP16Repo))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(v2FP16Repo, fiveBitFP16Dir.path))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(v2FP16Repo, fiveBitDir.path))

        let officialFP16Pull = primary.appendingPathComponent("Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16", isDirectory: true)
        try writeComplete4BPack(
            at: officialFP16Pull,
            publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
            configBits: 6,
            runtimeBodyBits: 6
        )
        XCTAssertNil(v2FP16Option.packIdentityProblem(at: officialFP16Pull.path))
        XCTAssertEqual(MTPLXModelOption.option(matching: officialFP16Pull.path)?.id, v2FP16ID)
        XCTAssertEqual(
            v2FP16Option.installedLocalPath(in: library).map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().path },
            officialFP16Pull.resolvingSymlinksInPath().path
        )
        XCTAssertTrue(MTPLXModelOption.modelsMatch(v2FP16Repo, officialFP16Pull.path))
        XCTAssertFalse(MTPLXModelOption.modelsMatch(officialFP16Pull.path, officialPull.path))
    }

    func testClientModelIDsRoute4BV2Old4Bit27BV2AndFiveBitWithoutCollapse() throws {
        let root = try temporaryDirectory("client-ids")
        defer { try? FileManager.default.removeItem(at: root) }

        let fiveBitDir = root.appendingPathComponent("Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(
            at: fiveBitDir,
            publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
            configBits: 5,
            runtimeBodyBits: 5
        )

        // Every 4B V2 reference resolves to the clean served id (no bit suffix), never 27B V2 or old 4-bit.
        for ref in [
            v2ID,
            v2Repo,
            v2ServedID,
            "Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
            "mtplx-qwen35-4b-optimized-speed-v2",
            "Qwen 3.5 4B Optimized Speed V2",
            "Qwen3.5 4B Optimized Speed V2",
            "~/.mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        ] {
            XCTAssertEqual(OpenCodeIntegration.modelID(for: ref), v2ServedID, ref)
            XCTAssertEqual(PiIntegration.modelID(for: ref), v2ServedID, ref)
            XCTAssertTrue(HermesIntegration.launchCommand(for: ref).contains(v2ServedID), ref)
            XCTAssertEqual(OpenCodeIntegration.reasoningEffortLevels(forModelID: v2ServedID), [])
            XCTAssertEqual(OpenCodeIntegration.samplerTemperature(forModelID: v2ServedID), 0.6)
            XCTAssertEqual(OpenCodeIntegration.samplerTopK(forModelID: v2ServedID), 20)
        }

        for ref in [
            v2FP16ID,
            v2FP16Repo,
            v2FP16ServedID,
            "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
            "mtplx-qwen35-4b-optimized-speed-v2-fp16",
            "mtplx-qwen35-4b-speed-v2-fp16",
            "Qwen 3.5 4B Optimized Speed V2 FP16",
            "Qwen3.5 4B Optimized Speed V2 FP16",
            "~/.mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
        ] {
            XCTAssertEqual(OpenCodeIntegration.modelID(for: ref), v2FP16ServedID, ref)
            XCTAssertEqual(PiIntegration.modelID(for: ref), v2FP16ServedID, ref)
            XCTAssertTrue(HermesIntegration.launchCommand(for: ref).contains(v2FP16ServedID), ref)
            XCTAssertEqual(OpenCodeIntegration.reasoningEffortLevels(forModelID: v2FP16ServedID), [])
            XCTAssertEqual(OpenCodeIntegration.samplerTemperature(forModelID: v2FP16ServedID), 0.6)
            XCTAssertEqual(OpenCodeIntegration.samplerTopK(forModelID: v2FP16ServedID), 20)
        }

        // Old 4-bit and 8-bit Quality remain distinct.
        for ref in [old4BitID, old4BitRepo, "mtplx-qwen35-4b-speed", "/models/Qwen3.5-4B-MTPLX-Optimized-Speed"] {
            XCTAssertEqual(OpenCodeIntegration.modelID(for: ref), "qwen3.5-4b-mtplx-optimized-speed", ref)
        }
        XCTAssertEqual(
            OpenCodeIntegration.modelID(for: "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Quality"),
            "qwen3.5-4b-mtplx-optimized-quality"
        )

        // Prior 27B V2 still resolves to mtplx-qwen36-27b-optimized-speed-v2.
        for ref in [
            speed27V2Repo,
            "Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
            "/models/Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
            "mtplx-qwen36-27b-optimized-speed-v2",
        ] {
            XCTAssertEqual(OpenCodeIntegration.modelID(for: ref), "mtplx-qwen36-27b-optimized-speed-v2", ref)
        }

        // 5-bit local folder and 4B derivatives never collapse into 27B V2 or old 4-bit.
        XCTAssertEqual(OpenCodeIntegration.modelID(for: fiveBitDir.path), "qwen3.5-4b-mtplx-optimized-speed-v2")
        for nonOfficial in [
            "Qwen3.5-4B-Custom-Optimized-Speed-V2",
            "alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
            "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-third-party",
            "Qwen3.5-4B-Custom-Optimized-Speed-V2-FP16",
            "alice/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
            "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16-third-party",
        ] {
            let resolved = OpenCodeIntegration.modelID(for: nonOfficial)
            XCTAssertNotEqual(resolved, "mtplx-qwen36-27b-optimized-speed-v2", nonOfficial)
            XCTAssertNotEqual(resolved, "mtplx-qwen36-27b-optimized-speed-fp16", nonOfficial)
            XCTAssertNotEqual(resolved, "qwen3.5-4b-mtplx-optimized-speed", nonOfficial)
            XCTAssertNotEqual(resolved, v2ServedID, nonOfficial)
            XCTAssertNotEqual(resolved, v2FP16ServedID, nonOfficial)
        }
    }

    func testFitBoundariesTierRankingAndLegacyChipCompatibility() throws {
        let v2 = try XCTUnwrap(MTPLXModelOption.option(matching: v2ID))
        let evaluator = ModelFeasibility()

        // Exact measured 5.46 GiB peak * 1.5 = 8.19 GiB comfortable floor; no rounding down to bypass 8 GB.
        let mem = ModelFeasibility.memoryRequirementGiB(for: v2)
        XCTAssertEqual(mem.minimum, 5.46, accuracy: 0.001)
        XCTAssertEqual(mem.comfortable, 8.19, accuracy: 0.001)

        XCTAssertEqual(evaluator.evaluate(model: v2, chipTier: .modernApple, ramGiB: 5.45, diskFreeGiB: 100), .insufficientMemory(needsGiB: 8.19))
        XCTAssertEqual(evaluator.evaluate(model: v2, chipTier: .modernApple, ramGiB: 8.0, diskFreeGiB: 100), .tightFit)
        XCTAssertEqual(evaluator.evaluate(model: v2, chipTier: .modernApple, ramGiB: 8.19, diskFreeGiB: 100), .recommended)
        XCTAssertEqual(evaluator.evaluate(model: v2, chipTier: .modernApple, ramGiB: 12.0, diskFreeGiB: 100), .recommended)
        XCTAssertEqual(evaluator.evaluate(model: v2, chipTier: .intel, ramGiB: 64.0, diskFreeGiB: 100), .insufficientMemory(needsGiB: 8.19))

        let tightNote = try XCTUnwrap(ModelFeasibility.note(for: .tightFit, model: v2))
        XCTAssertTrue(tightNote.contains("16 GB or more is comfortable."), tightNote)

        let diskNeeded = ModelFeasibility.requiredFreeDiskGiB(sizeBytes: v2.sizeBytes)
        XCTAssertEqual(diskNeeded, Double(4_521_313_534) / 1_073_741_824.0 + 5.0, accuracy: 0.0001)
        XCTAssertEqual(
            evaluator.evaluate(model: v2, chipTier: .modernApple, ramGiB: 16.0, diskFreeGiB: diskNeeded - 0.01),
            .insufficientDisk(needsGiB: diskNeeded)
        )
        XCTAssertEqual(
            evaluator.evaluate(model: v2, chipTier: .modernApple, ramGiB: 16.0, diskFreeGiB: diskNeeded),
            .recommended
        )

        // 8 GiB modern: 4-bit leads comfortably, V2 sits right below as an honest tight fit.
        let modern8 = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: mac("m5", gib: 8),
            includeInstalledOverrides: false
        ).map(\.id)
        XCTAssertEqual(modern8, [old4BitID, v2ID, qualityID])
        XCTAssertEqual(MTPLXAppConfiguration.defaultLocalModelPath(for: mac("m5", gib: 8)), old4BitRepo)

        // 12 GiB modern (and >= 8.19 GiB < 16 GiB): V2 fits comfortably and leads as default.
        let modern12 = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: mac("m4", gib: 12),
            includeInstalledOverrides: false
        ).map(\.id)
        XCTAssertEqual(modern12, [v2ID, old4BitID, qualityID])
        XCTAssertEqual(MTPLXAppConfiguration.defaultLocalModelPath(for: mac("m4", gib: 12)), v2Repo)

        // 4 GiB hypothetical modern: V2 (5.46 GiB) and Quality (4.75 GiB) are filtered out; 4-bit stays.
        let modern4 = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: mac("m3", gib: 4),
            includeInstalledOverrides: false
        ).map(\.id)
        XCTAssertEqual(modern4, [old4BitID])

        // 16..512 GiB modern: V2 leads the 4B tail without displacing larger flagships.
        // On 36 GiB Mistral 5 Nano Bare Speed, which runs partly from the SSD there, stands behind them all.
        for gib in [16.0, 24, 32, 36, 48, 64, 128, 256] {
            let visible = MTPLXModelOption.hardwareAwareOfficialCatalog(
                hardware: mac("m5", gib: gib),
                includeInstalledOverrides: false
            ).map(\.id)
            let behind = gib == 36 ? ["mistral5-nano-bare-speed"] : []
            XCTAssertEqual(Array(visible.suffix(3 + behind.count)), [v2ID, old4BitID, qualityID] + behind, "\(gib)")
        }

        // Legacy M1/M2: never receive BF16 V2, while modern never receives FP16 V2.
        let v2FP16 = try XCTUnwrap(MTPLXModelOption.option(matching: v2FP16ID))
        XCTAssertEqual(evaluator.evaluate(model: v2FP16, chipTier: .legacyApple, ramGiB: 5.45, diskFreeGiB: 100), .insufficientMemory(needsGiB: 8.19))
        XCTAssertEqual(evaluator.evaluate(model: v2FP16, chipTier: .legacyApple, ramGiB: 8.0, diskFreeGiB: 100), .tightFit)
        XCTAssertEqual(evaluator.evaluate(model: v2FP16, chipTier: .legacyApple, ramGiB: 8.19, diskFreeGiB: 100), .recommended)
        XCTAssertEqual(evaluator.evaluate(model: v2FP16, chipTier: .legacyApple, ramGiB: 12.0, diskFreeGiB: 100), .recommended)

        for generation in ["m1", "m2"] {
            for gib in [8.0, 12, 16, 24, 32, 64, 128] {
                let hardware = mac(generation, gib: gib)
                XCTAssertFalse(MTPLXModelOption.recommendedCatalogIDs(for: hardware).contains(v2ID), "\(generation) \(gib)")
                XCTAssertFalse(
                    MTPLXModelOption.hardwareAwareOfficialCatalog(hardware: hardware, includeInstalledOverrides: false)
                        .contains { $0.id == v2ID },
                    "\(generation) \(gib)"
                )
            }
            // 8 GiB legacy: safe 4-bit stays #1 default with V2 FP16 right below as tight fit.
            let legacy8 = MTPLXModelOption.hardwareAwareOfficialCatalog(
                hardware: mac(generation, gib: 8),
                includeInstalledOverrides: false
            ).map(\.id)
            XCTAssertEqual(legacy8, [old4BitID, v2FP16ID, qualityID], generation)
            XCTAssertEqual(MTPLXAppConfiguration.defaultLocalModelPath(for: mac(generation, gib: 8)), old4BitRepo, generation)

            // 12 GiB legacy: V2 FP16 fits comfortably and leads as #1 default.
            let legacy12 = MTPLXModelOption.hardwareAwareOfficialCatalog(
                hardware: mac(generation, gib: 12),
                includeInstalledOverrides: false
            ).map(\.id)
            XCTAssertEqual(legacy12, [v2FP16ID, old4BitID, qualityID], generation)
            XCTAssertEqual(MTPLXAppConfiguration.defaultLocalModelPath(for: mac(generation, gib: 12)), v2FP16Repo, generation)

            // 4 GiB hypothetical legacy: V2 FP16 (5.46 GiB) filtered out; 4-bit stays.
            let legacy4 = MTPLXModelOption.hardwareAwareOfficialCatalog(
                hardware: mac(generation, gib: 4),
                includeInstalledOverrides: false
            ).map(\.id)
            XCTAssertEqual(legacy4, [old4BitID], generation)

            // 16..256 GiB legacy: V2 FP16 leads the 4B tail without displacing larger flagships.
            for gib in [16.0, 24, 32, 36, 48, 64, 128, 256] {
                let visible = MTPLXModelOption.hardwareAwareOfficialCatalog(
                    hardware: mac(generation, gib: gib),
                    includeInstalledOverrides: false
                ).map(\.id)
                XCTAssertEqual(Array(visible.suffix(3)), [v2FP16ID, old4BitID, qualityID], "\(generation) \(gib)")
            }
        }
        for gib in [8.0, 12, 16, 24, 32, 64, 128] {
            let modern = mac("m5", gib: gib)
            XCTAssertFalse(MTPLXModelOption.recommendedCatalogIDs(for: modern).contains(v2FP16ID), "\(gib)")
        }
    }

    func testExplicitOnboardingChoicesDownloaderAndStrictServeCommand() throws {
        // Explicit onboarding choices resolve independently and keep old 4-bit & 27B V2 intact.
        for (choice, expectedID, expectedRepo) in [
            (ModelPickChoice.curatedQwen35FourBSpeedV2, v2ID, v2Repo),
            (.curatedQwen35FourBit, old4BitID, old4BitRepo),
            (.curatedSpeedV2, speed27V2ID, speed27V2Repo),
        ] {
            var state = OnboardingFeatureState(step: .modelPick, hardware: mac("m5", gib: 16))
            state.select(choice)
            XCTAssertEqual(state.resolvedModel?.id, expectedID)
            XCTAssertEqual(state.resolvedRepoID, expectedRepo)
            XCTAssertTrue(state.canAdvance)
        }

        // Legacy M1/M2 onboarding resolves .curatedQwen35FourBSpeedV2 to the FP16 sibling.
        for generation in ["m1", "m2"] {
            var legacyState = OnboardingFeatureState(step: .modelPick, hardware: mac(generation, gib: 12))
            legacyState.select(.curatedQwen35FourBSpeedV2)
            XCTAssertEqual(legacyState.resolvedModel?.id, v2FP16ID, generation)
            XCTAssertEqual(legacyState.resolvedRepoID, v2FP16Repo, generation)
            XCTAssertTrue(legacyState.canAdvance, generation)
        }

        // Downloader arguments target the published V2 and V2 FP16 repos cleanly.
        XCTAssertEqual(
            ModelDownloader.streamArguments(repo: v2Repo, update: false),
            ["pull", v2Repo, "--progress-json"]
        )
        XCTAssertEqual(
            ModelDownloader.streamArguments(repo: v2Repo, update: true),
            ["models", "--update", v2Repo, "--progress-json"]
        )
        XCTAssertEqual(
            ModelDownloader.streamArguments(repo: v2FP16Repo, update: false),
            ["pull", v2FP16Repo, "--progress-json"]
        )
        XCTAssertEqual(
            ModelDownloader.streamArguments(repo: v2FP16Repo, update: true),
            ["models", "--update", v2FP16Repo, "--progress-json"]
        )

        // Strict preflight (no --unsafe-force-unverified), MTP enabled, and user preferences preserved.
        let dir = try temporaryDirectory("cmd")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fake = dir.appendingPathComponent("mtplx")
        try "#!/bin/sh\nexit 0\n".write(to: fake, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fake.path)
        let builder = MTPLXCommandBuilder(environment: [
            "HOME": dir.path,
            "PATH": dir.path,
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
        ])

        for ref in [v2ID, v2Repo, v2ServedID, v2FP16ID, v2FP16Repo, v2FP16ServedID] {
            let cmd = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: fake.path, model: ref, profile: "auto"),
                target: .chat
            )
            XCTAssertFalse(cmd.arguments.contains("--unsafe-force-unverified"), ref)
            XCTAssertFalse(cmd.arguments.contains("--no-mtp"), ref)
            XCTAssertFalse(cmd.arguments.contains("--profile"), ref)
        }

        // Local 5-bit experiment is not treated as official (gets custom --unsafe-force-unverified),
        // while a local 6-bit official build stays on strict preflight.
        let fiveBit = dir.appendingPathComponent("exp/Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(at: fiveBit, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", configBits: 5, runtimeBodyBits: 5)
        let fiveBitCmd = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: fake.path, model: fiveBit.path, profile: "auto"),
            target: .chat
        )
        XCTAssertTrue(fiveBitCmd.arguments.contains("--unsafe-force-unverified"))

        let sixBit = dir.appendingPathComponent("official/Qwen3.5-4B-MTPLX-Optimized-Speed-V2", isDirectory: true)
        try writeComplete4BPack(at: sixBit, publicModelID: "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", configBits: 6, runtimeBodyBits: 6)
        let sixBitCmd = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: fake.path, model: sixBit.path, profile: "auto"),
            target: .chat
        )
        XCTAssertFalse(sixBitCmd.arguments.contains("--unsafe-force-unverified"))

        // Explicit user preferences (profile, temperature, existing old 4-bit model) are never overwritten.
        var customConfig = MTPLXAppConfiguration(executablePath: fake.path, model: v2Repo, profile: "sustained")
        customConfig.modelControlsMode = "advanced"
        customConfig.temperature = 0.7
        let customCmd = try builder.buildServeCommand(configuration: customConfig, target: .chat)
        XCTAssertEqual(MTPLXCommandBuilder.flagValue("--profile", in: customCmd.arguments), "sustained")
        XCTAssertEqual(MTPLXCommandBuilder.flagValue("--temperature", in: customCmd.arguments), "0.7")

        let legacySaved = MTPLXAppConfiguration(model: old4BitRepo)
        XCTAssertEqual(legacySaved.model, old4BitRepo)
    }
}
