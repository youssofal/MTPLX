import XCTest
@testable import MTPLXAppCore

/// A model folder the user chose on this Mac must become a lasting picker
/// row: identity from the path, recognised in every form the path can be
/// written, remembered once, and launched as `--model <path>`.
final class LocalFolderModelTests: XCTestCase {
    private let home = NSHomeDirectory()

    override func setUp() {
        super.setUp()
        unsetenv("MTPLX_APP_DISABLE_LOCAL_MODEL_SCAN")
    }

    // MARK: localFolderModel factory

    func testLocalFolderModelIdentityComesFromTheFolder() throws {
        let option = try XCTUnwrap(
            MTPLXModelOption.localFolderModel(path: "/Volumes/Models/My_Model Folder")
        )
        XCTAssertEqual(option.id, "local-my-model-folder")
        XCTAssertEqual(option.displayName, "My_Model Folder")
        XCTAssertEqual(option.shortName, "My_Model Folder")
        XCTAssertEqual(option.hfModelID, "/Volumes/Models/My_Model Folder")
        XCTAssertEqual(option.localCandidates, ["/Volumes/Models/My_Model Folder"])
        XCTAssertEqual(option.aliases, ["/Volumes/Models/My_Model Folder"])
        XCTAssertTrue(option.isLocalFolder)
        XCTAssertFalse(option.arOnly)
    }

    func testLocalFolderModelMatchesRawTildeAndTrailingSlashForms() throws {
        let expanded = home + "/mtplx-local-test/Foo-Model"
        let option = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: " ~/mtplx-local-test/Foo-Model/ "))

        XCTAssertEqual(option.hfModelID, expanded, "tilde expanded, trailing slash and whitespace dropped")
        XCTAssertEqual(option.localCandidates, [expanded])
        XCTAssertEqual(option.aliases, ["~/mtplx-local-test/Foo-Model/", expanded])
        XCTAssertTrue(option.matches("~/mtplx-local-test/Foo-Model/"))
        XCTAssertTrue(option.matches("~/mtplx-local-test/Foo-Model"))
        XCTAssertTrue(option.matches(expanded))
        XCTAssertTrue(option.matches(expanded + "/"))
        XCTAssertFalse(option.matches("/elsewhere/Other-Model"))

        let fromExpanded = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: expanded))
        XCTAssertEqual(fromExpanded.id, option.id, "one folder, one identity, however it was typed")
        XCTAssertEqual(fromExpanded.hfModelID, option.hfModelID)
    }

    func testLocalFolderModelAcceptsFileURLs() throws {
        let option = try XCTUnwrap(
            MTPLXModelOption.localFolderModel(path: "file:///Volumes/Models/Foo-Model/")
        )
        XCTAssertEqual(option.hfModelID, "/Volumes/Models/Foo-Model")
        XCTAssertEqual(option.id, "local-foo-model")
    }

    func testLocalFolderModelRejectsAnythingThatIsNotAPath() {
        XCTAssertNil(MTPLXModelOption.localFolderModel(path: ""))
        XCTAssertNil(MTPLXModelOption.localFolderModel(path: "   "))
        XCTAssertNil(MTPLXModelOption.localFolderModel(path: "Foo/Bar"))
        XCTAssertNil(MTPLXModelOption.localFolderModel(path: "https://huggingface.co/Foo/Bar"))
        XCTAssertNil(MTPLXModelOption.localFolderModel(path: "optimized-speed"))
        XCTAssertNil(MTPLXModelOption.localFolderModel(path: "/"), "the root is not a model folder")
    }

    func testHuggingFaceParserRefusesFilesystemPaths() {
        // The add field accepts both forms, so the two parsers must never
        // both accept one input: "/Volumes/Foo" used to parse as the repo
        // "Volumes/Foo" once the slash trim ran.
        XCTAssertNil(MTPLXModelOption.customHuggingFaceModel(repoID: "/Volumes/Foo"))
        XCTAssertNil(MTPLXModelOption.customHuggingFaceModel(repoID: "~/Foo/Bar"))
        XCTAssertNil(MTPLXModelOption.normalizedHuggingFaceRepoID("/Volumes/Foo"))
        XCTAssertEqual(MTPLXModelOption.normalizedHuggingFaceRepoID("Foo/Bar"), "Foo/Bar")
        XCTAssertEqual(MTPLXModelOption.normalizedHuggingFaceRepoID("Foo/Bar/"), "Foo/Bar")
        XCTAssertEqual(
            MTPLXModelOption.normalizedHuggingFaceRepoID("https://huggingface.co/Foo/Bar/tree/main"),
            "Foo/Bar"
        )
    }

    // MARK: AppConfiguration.rememberLocalFolderModel

    func testRememberLocalFolderModelRecordsOnePickerRow() {
        var config = MTPLXAppConfiguration()
        config.rememberLocalFolderModel(path: "/Volumes/Models/Foo-Model")
        XCTAssertEqual(config.customModels.map(\.id), ["local-foo-model"])
        XCTAssertEqual(config.customModels[0].displayName, "Foo-Model")
    }

    func testRememberLocalFolderModelDedupesByPath() {
        var config = MTPLXAppConfiguration()
        config.rememberLocalFolderModel(path: "~/mtplx-local-test/Foo-Model")
        config.rememberLocalFolderModel(path: home + "/mtplx-local-test/Foo-Model/")
        config.rememberLocalFolderModel(path: "~/mtplx-local-test/Foo-Model")
        XCTAssertEqual(config.customModels.count, 1, "the same folder in every spelling is one row")
    }

    func testRememberLocalFolderModelDedupesByIdAndTheNewFolderWins() {
        var config = MTPLXAppConfiguration()
        config.rememberLocalFolderModel(path: "/Volumes/Old/Foo-Model")
        config.rememberLocalFolderModel(path: "/Volumes/New/Foo-Model")
        XCTAssertEqual(config.customModels.count, 1)
        XCTAssertEqual(config.customModels[0].hfModelID, "/Volumes/New/Foo-Model")
    }

    func testRememberLocalFolderModelRefusesCatalogInstallDirectories() throws {
        let official = MTPLXModelOption.officialCatalog[0]
        let installDirectory = try XCTUnwrap(official.localCandidates.first)
        var config = MTPLXAppConfiguration()
        config.rememberLocalFolderModel(path: installDirectory)
        config.rememberLocalFolderModel(path: (installDirectory as NSString).expandingTildeInPath)
        XCTAssertTrue(config.customModels.isEmpty, "the catalog row already launches its own install directory")
    }

    func testRememberLocalFolderModelKeepsAnEntryThatAlreadyPointsAtTheFolder() {
        var config = MTPLXAppConfiguration()
        config.rememberForgedModel(brandedName: "Friendly-Foo", localPath: "/tmp/forged/Foo-Model")
        config.rememberLocalFolderModel(path: "/tmp/forged/Foo-Model/")
        XCTAssertEqual(config.customModels.count, 1)
        XCTAssertEqual(config.customModels[0].id, "forged-friendly-foo", "the richer existing row stays")
    }

    func testRememberLocalFolderModelIgnoresNonPaths() {
        var config = MTPLXAppConfiguration()
        config.rememberLocalFolderModel(path: "")
        config.rememberLocalFolderModel(path: "Foo/Bar")
        XCTAssertTrue(config.customModels.isEmpty)
    }

    func testRememberedLocalFolderSurvivesSettingsRoundTrip() throws {
        var config = MTPLXAppConfiguration()
        config.rememberLocalFolderModel(path: "/Volumes/Models/Foo-Model")
        config.model = "/Volumes/Models/Foo-Model"
        let data = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)
        XCTAssertEqual(decoded.customModels, config.customModels)
        XCTAssertTrue(decoded.customModels[0].matches(decoded.model))
    }

    // MARK: pickerCatalog

    func testPickerCatalogSynthesizesARowForACurrentLocalPath() throws {
        let path = "/Volumes/Models/Foo-Model"
        let catalog = MTPLXModelOption.pickerCatalog(customModels: [], currentModel: path)
        let row = try XCTUnwrap(catalog.first { $0.id == "local-foo-model" })
        XCTAssertTrue(row.matches(path))
        XCTAssertEqual(row.resolvedReference, path, "an absent folder still launches by its path")
        XCTAssertEqual(catalog.filter { $0.matches(path) }.count, 1)
    }

    func testPickerCatalogSynthesizesARowForACurrentTildePath() throws {
        let catalog = MTPLXModelOption.pickerCatalog(
            customModels: [],
            currentModel: "~/mtplx-local-test/Foo-Model"
        )
        let row = try XCTUnwrap(catalog.first { $0.id == "local-foo-model" })
        XCTAssertTrue(row.matches("~/mtplx-local-test/Foo-Model"))
        XCTAssertEqual(row.resolvedReference, home + "/mtplx-local-test/Foo-Model")
    }

    func testPickerCatalogDoesNotSynthesizeALocalRowForHuggingFaceIdsOrCatalogModels() {
        let hf = MTPLXModelOption.pickerCatalog(customModels: [], currentModel: "Foo/Bar")
        XCTAssertTrue(hf.contains { $0.id == "custom-foo--bar" })
        XCTAssertFalse(hf.contains(where: \.isLocalFolder))

        let baseline = MTPLXModelOption.pickerCatalog(customModels: [])
        for current in ["Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed", "qwen38-27b-optimized-speed"] {
            let catalog = MTPLXModelOption.pickerCatalog(customModels: [], currentModel: current)
            XCTAssertFalse(catalog.contains(where: \.isLocalFolder), current)
            XCTAssertFalse(catalog.contains { $0.id.hasPrefix("custom-") }, current)
            XCTAssertEqual(catalog.count, baseline.count, current)
        }
    }

    func testPickerCatalogShowsARememberedFolderOnceAfterSwitchingAway() throws {
        var config = MTPLXAppConfiguration()
        config.rememberLocalFolderModel(path: "/Volumes/Models/Foo-Model")
        config.model = "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"

        let catalog = MTPLXModelOption.pickerCatalog(
            customModels: config.customModels,
            currentModel: config.model
        )
        let rows = catalog.filter { $0.matches("/Volumes/Models/Foo-Model") }
        XCTAssertEqual(rows.count, 1, "the folder stays a row while another model is current")
        XCTAssertEqual(rows.first?.resolvedReference, "/Volumes/Models/Foo-Model")
    }

    func testPickerCatalogFoldsACatalogNamedFolderIntoTheCatalogRow() throws {
        // LM Studio layout: <root>/<org>/<repo>. The basename is the catalog
        // model's folder name, so this is that model at another location.
        let folder = try makeCompleteModelFolder(named: "Qwen3.8-27B-MTPLX-Optimized-Speed")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let local = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: folder.path))

        for catalog in [
            MTPLXModelOption.pickerCatalog(customModels: [local]),
            MTPLXModelOption.pickerCatalog(customModels: [], currentModel: folder.path),
        ] {
            XCTAssertFalse(catalog.contains(where: \.isLocalFolder), "no duplicate row for the same model")
            let row = try XCTUnwrap(catalog.first { $0.id == "qwen38-27b-optimized-speed" })
            XCTAssertEqual(row.localCandidates.last, folder.path, "the catalog row learns the folder")
            XCTAssertTrue(row.isInstalled)
            XCTAssertTrue(row.matches(folder.path))
            XCTAssertEqual(catalog.filter { $0.id == row.id }.count, 1)
        }

        var config = MTPLXAppConfiguration()
        config.rememberLocalFolderModel(path: folder.path)
        XCTAssertEqual(config.customModels.map(\.id), ["local-qwen3.8-27b-mtplx-optimized-speed"],
                       "a non-standard location is remembered so the catalog row can find it later")
    }

    // MARK: Display name and launch

    func testDisplayNameForARememberedLocalFolderIsTheFolderName() throws {
        let path = "/Volumes/Models/Foo-Model"
        let option = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: path))
        XCTAssertEqual(MTPLXModelOption.displayName(for: path, customModels: [option]), "Foo-Model")
        XCTAssertEqual(
            MTPLXModelOption.displayName(for: "~/mtplx-local-test/Foo-Model", customModels: [option]),
            "Foo-Model"
        )
    }

    func testDisplayNameForACatalogNamedFolderIsTheCatalogName() throws {
        let path = "/Volumes/Models/Qwen3.8-27B-MTPLX-Optimized-Speed"
        let option = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: path))
        let official = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "qwen38-27b-optimized-speed" })
        XCTAssertEqual(
            MTPLXModelOption.displayName(for: path, customModels: [option]),
            official.displayName,
            "the chrome label agrees with the picker row the folder is folded into"
        )
    }

    func testCommandBuilderLaunchesARememberedFolderAsTheModelPath() throws {
        let folder = try makeCompleteModelFolder(named: "Foo-Model")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let fake = folder.appendingPathComponent("mtplx")
        try "#!/bin/sh\n".write(to: fake, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fake.path)

        var config = MTPLXAppConfiguration(executablePath: fake.path, profile: "auto")
        let option = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: folder.path + "/"))
        config.rememberLocalFolderModel(path: folder.path + "/")
        config.model = option.resolvedReference

        XCTAssertEqual(config.model, folder.path)
        let command = try MTPLXCommandBuilder(environment: ["PATH": folder.path])
            .buildServeCommand(configuration: config)
        let modelIndex = try XCTUnwrap(command.arguments.firstIndex(of: "--model"))
        XCTAssertEqual(command.arguments[modelIndex + 1], folder.path)
        XCTAssertFalse(command.arguments.contains("--no-mtp"))
    }

    // MARK: Installed-state, official repo inference, and custom HF snapshot matching

    func testLocalFolderWithSourceMarkerRepoIDAppearsInstalled() throws {
        let parent = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-local-source-marker-\(UUID().uuidString)", isDirectory: true)
        let folder = parent.appendingPathComponent("My-Downloaded-Pack", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: parent) }

        try "{}".write(to: folder.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: folder.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: folder.appendingPathComponent("model.safetensors"))
        try #"{"repo_id":"Acme/My-Downloaded-Pack"}"#
            .write(to: folder.appendingPathComponent(".mtplx-source.json"), atomically: true, encoding: .utf8)

        let option = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: folder.path))
        XCTAssertEqual(option.hfModelID, folder.path)
        XCTAssertTrue(
            option.isInstalled,
            "local folder row storing filesystem path in hfModelID must not fail .mtplx-source.json repo_id check"
        )
        XCTAssertEqual(
            option.installedLocalPath,
            ModelLibrary.canonicalURL(for: folder.path).path
        )
    }

    func testOrdinaryFolderOutsideModelsCacheInfersOfficialRepoIdentityForCompleteness() throws {
        let parent = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-ordinary-flash-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: parent) }

        // 1. `.mtplx-source.json` identifies Flash-Next; missing `mtplx_runtime.json` must fail.
        let bySource = parent.appendingPathComponent("plain-folder-a", isDirectory: true)
        try FileManager.default.createDirectory(at: bySource, withIntermediateDirectories: true)
        try "{}".write(to: bySource.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: bySource.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try #"{"weight_map":{"a":"model.safetensors"}}"#
            .write(to: bySource.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: bySource.appendingPathComponent("model.safetensors"))
        try Data([2]).write(to: bySource.appendingPathComponent("mtp.safetensors"))
        try #"{"repo_id":"Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed"}"#
            .write(to: bySource.appendingPathComponent(".mtplx-source.json"), atomically: true, encoding: .utf8)

        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: bySource.path))
        XCTAssertFalse(try XCTUnwrap(MTPLXModelOption.localFolderModel(path: bySource.path)).isInstalled)

        // Adding `mtplx_runtime.json` makes it complete.
        try #"{"arch_id":"qwen4-next"}"#
            .write(to: bySource.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: bySource.path))
        XCTAssertTrue(try XCTUnwrap(MTPLXModelOption.localFolderModel(path: bySource.path)).isInstalled)

        // 2. `mtplx-pack.json` identifies Flash-Next; missing `mtplx_runtime.json` must fail.
        let byPack = parent.appendingPathComponent("plain-folder-b", isDirectory: true)
        try FileManager.default.createDirectory(at: byPack, withIntermediateDirectories: true)
        try "{}".write(to: byPack.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: byPack.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try #"{"weight_map":{"a":"model.safetensors"}}"#
            .write(to: byPack.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: byPack.appendingPathComponent("model.safetensors"))
        try Data([2]).write(to: byPack.appendingPathComponent("mtp.safetensors"))
        try #"{"display_name":"Qwen 3.8 Flash-Next Optimized Quality"}"#
            .write(to: byPack.appendingPathComponent("mtplx-pack.json"), atomically: true, encoding: .utf8)
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: byPack.path))

        // 3. `mtplx_runtime.json` identifies Flash-Next; partial sharded download missing shard index must fail.
        let byRuntime = parent.appendingPathComponent("plain-folder-c", isDirectory: true)
        try FileManager.default.createDirectory(at: byRuntime, withIntermediateDirectories: true)
        try "{}".write(to: byRuntime.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: byRuntime.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try #"{"served_model_id":"mtplx-flash-next-optimized-speed"}"#
            .write(to: byRuntime.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: byRuntime.appendingPathComponent("model-00001-of-00002.safetensors"))
        try Data([2]).write(to: byRuntime.appendingPathComponent("mtp.safetensors"))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: byRuntime.path))

        // 4. Valid single-file official 4B Qwen3 MTPLX checkpoint (`model.safetensors`,
        //    no shard index) must be accepted.
        let singleFileQwen = parent.appendingPathComponent("single-file-qwen4b", isDirectory: true)
        try FileManager.default.createDirectory(at: singleFileQwen, withIntermediateDirectories: true)
        try "{}".write(to: singleFileQwen.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: singleFileQwen.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try #"{"public_model_id":"Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed"}"#
            .write(to: singleFileQwen.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: singleFileQwen.appendingPathComponent("model.safetensors"))
        try Data([2]).write(to: singleFileQwen.appendingPathComponent("mtp.safetensors"))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: singleFileQwen.path))

        // 5. Custom local folder sharing an official basename without official metadata
        //    must be accepted without requiring `mtplx_runtime.json` or an index.
        let customBasename = parent.appendingPathComponent("Qwen3.8-27B-MTPLX-Optimized-Speed", isDirectory: true)
        try FileManager.default.createDirectory(at: customBasename, withIntermediateDirectories: true)
        try "{}".write(to: customBasename.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: customBasename.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: customBasename.appendingPathComponent("model.safetensors"))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: customBasename.path))
    }

    func testCustomHFSnapshotRowMatchesOwnPathWithoutDuplicatePickerIDs() throws {
        let parent = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-hf-snap-dedupe-\(UUID().uuidString)", isDirectory: true)
        let repoDir = parent.appendingPathComponent("models--alice--Custom-MTP-Model", isDirectory: true)
        let snapA = repoDir.appendingPathComponent("snapshots/abc123def", isDirectory: true)
        let snapB = repoDir.appendingPathComponent("snapshots/999888777", isDirectory: true)
        try FileManager.default.createDirectory(at: snapA, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapB, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: parent) }

        for snap in [snapA, snapB] {
            try "{}".write(to: snap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
            try "{}".write(to: snap.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
            try Data([1]).write(to: snap.appendingPathComponent("model.safetensors"))
        }

        let remembered = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: snapA.path))
        XCTAssertTrue(remembered.matches(snapA.path))
        XCTAssertTrue(remembered.matches(snapA.path + "/"))
        XCTAssertTrue(remembered.matches("file://" + snapA.path))
        XCTAssertFalse(remembered.matches(snapB.path))
        XCTAssertNil(MTPLXModelOption.option(matching: snapA.path))

        let catalog = MTPLXModelOption.pickerCatalog(
            customModels: [remembered],
            currentModel: snapA.path
        )
        let ids = catalog.map(\.id)
        XCTAssertEqual(Set(ids).count, ids.count, "remembered + current custom HF snapshot must never produce duplicate picker IDs")
        XCTAssertEqual(catalog.filter { $0.id == remembered.id }.count, 1)
        XCTAssertEqual(catalog.filter { $0.matches(snapA.path) }.count, 1)
    }

    // MARK: Helpers

    /// A directory that passes `hasCompleteInstall`: config, tokenizer and
    /// a single-file weight set, under a fresh temporary parent.
    private func makeCompleteModelFolder(named name: String) throws -> URL {
        let parent = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-local-folder-\(UUID().uuidString)", isDirectory: true)
        let folder = parent.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try "{}".write(to: folder.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: folder.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: folder.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        try #"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#
            .write(to: folder.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: folder.appendingPathComponent("model.safetensors"))
        try Data([0]).write(to: folder.appendingPathComponent("mtp.safetensors"))
        return folder
    }
}
