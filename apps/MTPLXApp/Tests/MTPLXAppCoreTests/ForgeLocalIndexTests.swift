import XCTest
@testable import MTPLXAppCore

/// Forge's My Models lists what the user forged on this Mac, not the
/// catalog's packs, which were forged on the maintainer's and keep that
/// stamp when downloaded.
final class ForgeLocalIndexTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("forge-local-index-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: root)
    }

    /// The fields of a catalog pack's `mtplx_runtime.json` that My Models
    /// reads (the Flash-Next Optimized Speed pack as downloaded), with or
    /// without the catalog's public model id.
    private func writePack(_ name: String, publicModelID: String?) throws {
        let folder = root.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let provenance: [String: Any] = [
            "forge_inputs": ["lane": "verify-stamp"],
            "forge_recipe": [String: Any](),
            "forged_at": "2026-08-27T01:36:36-07:00",
            "forged_locally": true,
            "mtplx_version": "2.9.3",
            "published_to_hf": NSNull(),
            "source_format": "mlx_affine_with_mtp",
            "source_repo": "Qwen/Qwen3.8-Flash-Next",
            "source_sha": NSNull(),
        ]
        var runtime: [String: Any] = [
            "arch_id": "qwen4-next",
            "artifact_role": "forge-local",
            "base_trunk": "Qwen/Qwen3.8-Flash-Next",
            "forge_provenance": provenance,
            "mtp_depth_max": 3,
            "mtplx_version": "2.9.3",
            "recommended_profile": "turbo",
            "sampler": ["temperature": 1.0, "top_k": 20, "top_p": 0.95],
        ]
        if let publicModelID {
            runtime["public_model_id"] = publicModelID
        }
        let data = try JSONSerialization.data(withJSONObject: runtime, options: [.sortedKeys])
        try data.write(to: folder.appendingPathComponent("mtplx_runtime.json"))
        try Data(count: 1_024).write(to: folder.appendingPathComponent("model.safetensors"))
    }

    func testACatalogPackIsNotListedAsForgedOnThisMac() throws {
        // The catalog's own packs: by the public id the catalog serves it
        // under, and, with no id, by the catalog's folder name.
        try writePack("Qwen3.8-Flash-Next-MTPLX-Optimized-Speed", publicModelID: "mtplx-flash-next-optimized-speed")
        try writePack("Qwen3.8-27B-MTPLX-Optimized-Speed", publicModelID: nil)
        // A user's own builds: one with the public id Forge stamps on a
        // pack it builds under a name of the user's (the name, sanitized),
        // one without.
        try writePack("My-Coder-MTPLX", publicModelID: "my-coder-mtplx")
        try writePack("My-Flash-Next-MTPLX", publicModelID: nil)

        let listed = ForgeLocalIndex(roots: [root]).scan().map(\.directoryName)

        XCTAssertEqual(listed.sorted(), ["My-Coder-MTPLX", "My-Flash-Next-MTPLX"])
    }

    /// A folder as `mtplx forge inkling --recipe speed` leaves it: the recipe
    /// and no `mtplx_runtime.json`. The recipe's name is the catalog pack's.
    private func writeInklingBuild(_ name: String, downloaded: Bool = false) throws -> URL {
        let folder = root.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let recipe = [
            "display_name": "Inkling 2 Mini Optimized Speed",
            "recipe": "speed",
            "source": "thinkingmachines/Inkling-2-Mini",
        ]
        try JSONEncoder().encode(recipe).write(to: folder.appendingPathComponent("mtplx-pack.json"))
        for file in ["config.json", "tokenizer.json"] {
            try Data("{}".utf8).write(to: folder.appendingPathComponent(file))
        }
        for file in ["model.safetensors", "mtp.safetensors"] {
            try Data(count: 1_024).write(to: folder.appendingPathComponent(file))
        }
        if downloaded {
            try Data(#"{"repo_id":"somebody/Inkling"}"#.utf8).write(to: folder.appendingPathComponent(".mtplx-source.json"))
        }
        return folder
    }

    /// #763: the pack somebody built with `mtplx forge inkling` was not listed.
    func testAnInklingPackBuiltInTheTerminalIsListed() throws {
        _ = try writeInklingBuild("Tof-Inkling-2-Mini-Optimized-Speed")
        _ = try writeInklingBuild("Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed")
        _ = try writeInklingBuild("somebody--Inkling", downloaded: true)

        let listed = ForgeLocalIndex(roots: [root]).scan()

        XCTAssertEqual(listed.map(\.brandedName), ["Tof-Inkling-2-Mini-Optimized-Speed"])
        XCTAssertEqual(listed.first?.metadata?.baseTrunk, "thinkingmachines/Inkling-2-Mini")
    }

    /// The picker showed it as a second "Inkling 2 Mini Optimized Speed".
    func testAnOwnInklingPackGoesByItsFoldersNameInThePickerAndTheTopBar() throws {
        let mine = "Tof-Inkling-2-Mini-Optimized-Speed"
        let folder = try writeInklingBuild(mine)
        let library = ModelLibrary(primaryDirectory: root.path, environment: [:], includeHuggingFaceCache: false)

        let rows = MTPLXModelOption.pickerCatalog(customModels: [], modelLibrary: library)

        XCTAssertEqual(rows.filter { $0.id.hasPrefix("local:") }.map(\.displayName), [mine])
        XCTAssertEqual(MTPLXModelOption.displayName(for: folder.path, customModels: []), mine)
        XCTAssertEqual(MTPLXModelOption.localFolderModel(path: folder.path)?.displayName, mine)
    }
}
