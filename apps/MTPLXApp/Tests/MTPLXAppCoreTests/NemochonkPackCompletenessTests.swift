import Foundation
import XCTest
@testable import MTPLXAppCore

final class NemochonkPackCompletenessTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-nano-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    private func writeJSON(_ obj: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
        try data.write(to: url)
    }

    private func writeForgedPack(
        at dir: URL,
        recipe: String,
        precisionVariant: String?,
        displayName: String,
        includeEmbeddedMTP: Bool = true,
        includeStamp: Bool = true,
        dflash2Repo: String? = nil
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try writeJSON([
            "model_type": "nemochonk",
            "architectures": ["NemoChonkForConditionalGeneration"],
            "dim": 3072,
            "n_layers": 72,
            "mtp": ["n_layers": 1, "depth": 3],
            "gdp": ["num_householder": 3],
            "dsa": ["topk": 2048],
            "hybrid_layer_pattern": "M-M-M-*",
        ], to: dir.appendingPathComponent("config.json"))
        try Data("{\"version\": 15}".utf8).write(to: dir.appendingPathComponent("tekken.json"))
        try Data(repeating: 0x01, count: 64).write(to: dir.appendingPathComponent("model-00001.safetensors"))

        var weightMap: [String: String] = [
            "tok_embeddings.weight": "model-00001.safetensors",
            "vision_encoder.patch_conv.weight": "model-00001.safetensors",
        ]
        if includeEmbeddedMTP {
            weightMap["mtp_linear.weight"] = "model-00001.safetensors"
            weightMap["mtp_layers.0.attention.wq.weight"] = "model-00001.safetensors"
        }
        try writeJSON(["weight_map": weightMap], to: dir.appendingPathComponent("model.safetensors.index.json"))

        if includeStamp {
            var stamp: [String: Any] = [
                "source": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "display_name": displayName,
                "recipe": recipe,
            ]
            if let precisionVariant {
                stamp["precision_variant"] = precisionVariant
            }
            if let dflash2Repo {
                stamp["dflash2"] = ["enabled": true, "repo_id": dflash2Repo]
            }
            try writeJSON(stamp, to: dir.appendingPathComponent("mtplx-pack.json"))
        }
    }

    func testAllSixForgedNemochonkLayoutsPassCompletenessWithoutExternalMTPSidecar() throws {
        let packs = MTPLXModelOption.officialCatalog.filter { $0.id.hasPrefix("mistral5-nano-") }
        XCTAssertEqual(packs.count, 6)
        for option in packs {
            guard let identity = MTPLXModelOption.packIdentities[option.id] else {
                XCTFail("Missing pack identity for \(option.id)")
                continue
            }
            let dir = tempDir.appendingPathComponent(option.id, isDirectory: true)
            try writeForgedPack(
                at: dir,
                recipe: identity.recipe,
                precisionVariant: identity.precisionVariant,
                displayName: option.displayName,
                dflash2Repo: "example-org/nano-dflash2-drafter"
            )

            XCTAssertTrue(
                MTPLXModelOption.hasCompleteInstall(at: dir.path, expectedRepoID: option.hfModelID),
                "Expected forged pack \(option.id) to pass completeness with tekken.json + embedded MTP"
            )
            XCTAssertNil(option.packIdentityProblem(at: dir.path))
        }
    }

    func testBrandedNemochonkPackStillRejectsMissingOrWrongStampAndMissingEmbeddedMTP() throws {
        guard let oq = MTPLXModelOption.officialCatalog.first(where: { $0.id == "mistral5-nano-optimized-quality" }) else {
            XCTFail("Missing Optimized Quality entry")
            return
        }

        let noStampDir = tempDir.appendingPathComponent("no-stamp", isDirectory: true)
        try writeForgedPack(
            at: noStampDir,
            recipe: "optimized-quality",
            precisionVariant: nil,
            displayName: oq.displayName,
            includeStamp: false
        )
        XCTAssertNotNil(oq.packIdentityProblem(at: noStampDir.path))
        XCTAssertFalse(
            MTPLXModelOption.hasCompleteInstall(at: noStampDir.path, expectedRepoID: oq.hfModelID)
        )

        let wrongTierDir = tempDir.appendingPathComponent("wrong-tier", isDirectory: true)
        try writeForgedPack(
            at: wrongTierDir,
            recipe: "bare-speed",
            precisionVariant: nil,
            displayName: "Mistral 5 Nano Bare Speed"
        )
        XCTAssertNotNil(oq.packIdentityProblem(at: wrongTierDir.path))
        XCTAssertFalse(
            MTPLXModelOption.hasCompleteInstall(at: wrongTierDir.path, expectedRepoID: oq.hfModelID)
        )

        let noMTPDir = tempDir.appendingPathComponent("no-mtp", isDirectory: true)
        try writeForgedPack(
            at: noMTPDir,
            recipe: "optimized-quality",
            precisionVariant: nil,
            displayName: oq.displayName,
            includeEmbeddedMTP: false
        )
        XCTAssertFalse(
            MTPLXModelOption.hasCompleteInstall(at: noMTPDir.path, expectedRepoID: oq.hfModelID)
        )
    }

    func testRawMistralParamsSnapshotPassesCompleteness() throws {
        let rawDir = tempDir
            .appendingPathComponent("models--mistralai--NemoChonk-Nano-95B-A7B-Preview", isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent("8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07", isDirectory: true)
        try FileManager.default.createDirectory(at: rawDir, withIntermediateDirectories: true)
        try writeJSON([
            "dim": 3072,
            "n_layers": 72,
            "gdp": ["num_householder": 3],
            "dsa": ["topk": 2048],
            "mtp": ["n_layers": 1, "depth": 3],
            "hybrid_layer_pattern": "M-M-M-*",
        ], to: rawDir.appendingPathComponent("params.json"))
        try Data("{\"version\": 15}".utf8).write(to: rawDir.appendingPathComponent("tekken.json"))
        try Data(repeating: 0x01, count: 64).write(
            to: rawDir.appendingPathComponent("consolidated-00001-of-00001.safetensors")
        )
        try writeJSON([
            "weight_map": [
                "tok_embeddings.weight": "consolidated-00001-of-00001.safetensors",
                "mtp_linear.weight": "consolidated-00001-of-00001.safetensors",
                "mtp_layers.0.attention.wq.weight": "consolidated-00001-of-00001.safetensors",
            ]
        ], to: rawDir.appendingPathComponent("consolidated.safetensors.index.json"))

        XCTAssertTrue(MTPLXModelOption.indexContainsEmbeddedMTP(at: rawDir))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: rawDir.path))
    }

    /// Every folder of a pack names one served id, the one the engine serves
    /// (default_models._public_model_id_from_name). Mistral's own repository and
    /// a derivative keep theirs.
    func testEveryMistralFolderNamesTheServedID() throws {
        for option in MTPLXModelOption.officialCatalog where option.id.hasPrefix("mistral5-nano-") {
            let repo = String(option.hfModelID.split(separator: "/")[1])
            for ref in [option.id, option.hfModelID, "/Users/u/.mtplx/models/Youssofal--\(repo)", "/Users/u/Models/\(repo)"] {
                XCTAssertEqual(OpenCodeIntegration.modelID(for: ref), "mtplx-\(option.id)", ref)
            }
        }
        for own in ["mistralai/NemoChonk-Nano-95B-A7B-Preview", "someone/Mistral-5-Nano-MTPLX-Bare-Speed-Uncut"] {
            XCTAssertFalse(OpenCodeIntegration.modelID(for: own).hasPrefix("mtplx-mistral5-nano"), own)
        }
    }
}
