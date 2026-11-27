import XCTest
import MTPLXAppCore

@testable import MTPLXAppHost

final class ModelPickerOverlayTests: XCTestCase {
    func testMissingPersistedCustomModelCanBeRemoved() throws {
        let option = try XCTUnwrap(MTPLXModelOption.customHuggingFaceModel(repoID: "Foo/Bar"))
        let row = ModelPickerPreparedOption(
            option: option,
            currentModel: "Other/Model",
            customModels: [option]
        )

        XCTAssertFalse(row.isInstalled)
        XCTAssertTrue(row.canRemoveFromPicker)
    }

    func testInstalledPersistedCustomModelCannotBeRemoved() throws {
        let directory = temporaryDirectory().appendingPathComponent("installed-model", isDirectory: true)
        try makeCompleteModelFolder(at: directory)
        defer { try? FileManager.default.removeItem(at: directory) }

        let option = MTPLXModelOption(
            id: "custom-installed",
            displayName: "Installed Custom",
            shortName: "Installed Custom",
            detail: "Test model",
            hfModelID: "Foo/Installed",
            localCandidates: [directory.path]
        )
        let row = ModelPickerPreparedOption(
            option: option,
            currentModel: "Other/Model",
            customModels: [option]
        )

        XCTAssertTrue(row.isInstalled)
        XCTAssertFalse(row.canRemoveFromPicker)
    }

    func testOfficialModelCannotBeRemoved() throws {
        let option = try XCTUnwrap(MTPLXModelOption.officialCatalog.first)
        let row = ModelPickerPreparedOption(
            option: option,
            currentModel: "Other/Model",
            customModels: [option]
        )

        XCTAssertFalse(row.canRemoveFromPicker)
    }

    func testCurrentSynthesizedModelCannotBeRemovedAndRemainsRepresentable() throws {
        let option = try XCTUnwrap(MTPLXModelOption.customHuggingFaceModel(repoID: "Foo/Current"))
        let row = ModelPickerPreparedOption(
            option: option,
            currentModel: option.hfModelID,
            customModels: []
        )

        XCTAssertTrue(row.selected)
        XCTAssertFalse(row.canRemoveFromPicker)
        XCTAssertEqual(row.resolvedReference, option.hfModelID)
    }

    // Two builds of one source used to share a row named after that source,
    // and the row launched whichever build was found first. Each build now
    // has its own row, which stores its own folder when selected.
    func testBuildsOfOneSourceEachStoreTheirOwnFolder() throws {
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let tag = String(UUID().uuidString.prefix(8))
        let source = "\(root.path)/_src-Qwen3.5-9B-V26-Distill-graft"
        let runtime = """
        {"forge_provenance": {"source_repo": "\(source)", "source_format": "bf16_native",
         "forge_recipe": {"body_bits": 4, "body_group_size": 64, "body_mode": "affine", "mtp_policy": "keep_bf16"},
         "forge_inputs": {}, "forged_at": "2026-09-22T15:03:46-07:00", "mtplx_version": "2.12.0",
         "forged_locally": true}}
        """
        let fourBit = root.appendingPathComponent("MiMo-9B-namecheck-\(tag)", isDirectory: true)
        let sixBit = root.appendingPathComponent("MiMo-9B-6bit-\(tag)", isDirectory: true)
        for folder in [fourBit, sixBit] {
            try makeCompleteModelFolder(at: folder)
            try runtime.write(to: folder.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        }
        let library = ModelLibrary(primaryDirectory: root.path)
        XCTAssertEqual(
            MTPLXRuntimeMetadata.read(
                at: fourBit.appendingPathComponent("mtplx_runtime.json").path
            )?.forgeProvenance?.sourceRepo,
            source,
            "the fixture must parse as Forge provenance"
        )

        let rows = MTPLXModelOption.pickerCatalog(
            customModels: [],
            currentModel: sixBit.path,
            modelLibrary: library
        ).map { ModelPickerPreparedOption(option: $0, currentModel: sixBit.path, customModels: []) }

        let fourBitRows = rows.filter { $0.option.localCandidates.contains(fourBit.path) }
        XCTAssertEqual(fourBitRows.map(\.displayName), [fourBit.lastPathComponent])
        XCTAssertEqual(fourBitRows.map(\.resolvedReference), [fourBit.path])
        XCTAssertEqual(fourBitRows.map(\.selected), [false])
        let sixBitRows = rows.filter { $0.option.localCandidates.contains(sixBit.path) }
        XCTAssertEqual(sixBitRows.map(\.displayName), [sixBit.lastPathComponent])
        XCTAssertEqual(sixBitRows.map(\.resolvedReference), [sixBit.path])
        XCTAssertEqual(sixBitRows.map(\.selected), [true])
        XCTAssertEqual(rows.filter(\.selected).count, 1)
    }

    func testPickingAnotherInklingPackPreservesReasoningSamplerAndFanSettings() {
        var config = MTPLXAppConfiguration(model: "inkling2-mini-bare-speed")
        config.fanMode = "max"
        config.pinFansAtMaxOnStart = true
        config.temperature = 0.7
        config.topP = 0.9
        config.topK = 40
        config.presencePenalty = 0.2
        config.reasoning = "off"
        config.reasoningEffort = "high"
        config.liveSettingsModelFamily = "inkling2"
        config.prefillChunkTokens = 4096

        let previous = config.model
        config.model = "inkling2-mini-optimized-speed"
        ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: previous)

        XCTAssertEqual(config.liveSettingsModelFamily, "inkling2")
        XCTAssertEqual(config.reasoning, "off")
        XCTAssertEqual(config.reasoningEffort, "high")
        XCTAssertEqual(config.temperature, 0.7)
        XCTAssertEqual(config.topP, 0.9)
        XCTAssertEqual(config.topK, 40)
        XCTAssertEqual(config.presencePenalty, 0.2)
        XCTAssertEqual(config.prefillChunkTokens, 4096)
        XCTAssertEqual(config.fanMode, "max")
        XCTAssertTrue(config.pinFansAtMaxOnStart)
    }

    func testPickingInklingHealsLegacyNilLiveSettingsFamilyWithoutWipingSettings() {
        var config = MTPLXAppConfiguration(model: "inkling2-mini-bare-speed")
        config.fanMode = "max"
        config.pinFansAtMaxOnStart = true
        config.temperature = 0.85
        config.topP = 0.95
        config.topK = 20
        config.reasoning = "on"
        config.reasoningEffort = "medium"
        config.liveSettingsModelFamily = nil
        config.prefillChunkTokens = 2048

        let previous = config.model
        config.model = "inkling2-mini-optimized-quality-fp16"
        ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: previous)

        XCTAssertEqual(config.liveSettingsModelFamily, "inkling2")
        XCTAssertEqual(config.reasoning, "on")
        XCTAssertEqual(config.reasoningEffort, "medium")
        XCTAssertEqual(config.temperature, 0.85)
        XCTAssertEqual(config.topP, 0.95)
        XCTAssertEqual(config.topK, 20)
        XCTAssertEqual(config.prefillChunkTokens, 2048)
        XCTAssertEqual(config.fanMode, "max")
    }

    func testSwitchingFromQwenToInklingStampsInklingFamilyAndKeepsFanMode() {
        var config = MTPLXAppConfiguration(model: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Speed")
        config.fanMode = "max"
        config.pinFansAtMaxOnStart = true
        config.temperature = 0.6
        config.topP = 0.95
        config.topK = 20
        config.presencePenalty = 0.1
        config.reasoning = "on"
        config.reasoningEffort = "high"
        config.liveSettingsModelFamily = "qwen3_6"
        config.prefillChunkTokens = 2048

        let previous = config.model
        config.model = "inkling2-mini-optimized-speed"
        ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: previous)

        XCTAssertEqual(config.liveSettingsModelFamily, "inkling2")
        XCTAssertNil(config.reasoning)
        XCTAssertNil(config.reasoningEffort)
        XCTAssertNil(config.temperature)
        XCTAssertNil(config.topP)
        XCTAssertNil(config.topK)
        XCTAssertNil(config.presencePenalty)
        XCTAssertNil(config.prefillChunkTokens)
        XCTAssertEqual(config.fanMode, "max")
        XCTAssertTrue(config.pinFansAtMaxOnStart)
    }

    func testLocalInklingRuntimeMetadataResolvesToInkling2Family() throws {
        let folder = temporaryDirectory().appendingPathComponent("custom-local-pack", isDirectory: true)
        try makeCompleteModelFolder(at: folder)
        defer { try? FileManager.default.removeItem(at: folder) }

        try """
        {"model_family": "inkling2", "source_repo": "thinkingmachines/Inkling-2-Mini"}
        """.write(
            to: folder.appendingPathComponent("mtplx_runtime.json"),
            atomically: true,
            encoding: .utf8
        )

        XCTAssertEqual(MTPLXModelOption.modelFamily(for: folder.path), "inkling2")
        XCTAssertEqual(MTPLXModelOption.liveSettingsModelFamily(for: folder.path), "inkling2")
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: "thinkingmachines/Inkling-2-Mini"), "inkling2")
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: "inkling2_loop"), "inkling2")
    }

    func testThirdPartyRepoWithSameBasenameDoesNotMatchOfficialPickerRow() throws {
        let official = try XCTUnwrap(
            MTPLXModelOption.officialCatalog.first { $0.id == "inkling2-mini-optimized-quality" }
        )
        let row = ModelPickerPreparedOption(
            option: official,
            currentModel: "alice/Inkling-2-Mini-MTPLX-Optimized-Quality",
            customModels: []
        )

        XCTAssertFalse(row.selected, "third-party repo sharing only basename must not select official row")
        XCTAssertFalse(
            row.matches("alice/Inkling-2-Mini-MTPLX-Optimized-Quality"),
            "owner-aware picker matcher must never fold alice/... into Youssofal/..."
        )
        XCTAssertFalse(
            row.matches("https://huggingface.co/alice/Inkling-2-Mini-MTPLX-Optimized-Quality")
        )
        XCTAssertTrue(row.matches("Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality"))
        XCTAssertTrue(row.matches("https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality"))
    }

    func testAddLocalFolderValidationRejectsPartialFlashNextOutsideModelsCache() throws {
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        // Case 1: Ordinary folder with `.mtplx-source.json` naming Flash-Next,
        // missing `mtplx_runtime.json`. Must be rejected.
        let missingRuntime = root.appendingPathComponent("downloaded-flash-copy", isDirectory: true)
        try makeCompleteModelFolder(at: missingRuntime)
        try Data([1]).write(to: missingRuntime.appendingPathComponent("mtp.safetensors"))
        try #"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#
            .write(to: missingRuntime.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try #"{"repo_id":"Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed"}"#
            .write(to: missingRuntime.appendingPathComponent(".mtplx-source.json"), atomically: true, encoding: .utf8)
        XCTAssertFalse(
            ModelPickerOverlay.isValidLocalFolderInstall(at: missingRuntime.path),
            "partial Flash-Next folder missing mtplx_runtime.json must be rejected in Add Folder"
        )

        // Case 2: Ordinary folder with `mtplx_runtime.json` naming Flash-Next,
        // partial shard file (`model-00001-of-00002.safetensors`) without
        // `model.safetensors.index.json`. Must be rejected.
        let missingIndex = root.appendingPathComponent("flash-runtime-no-index", isDirectory: true)
        try FileManager.default.createDirectory(at: missingIndex, withIntermediateDirectories: true)
        try "{}".write(to: missingIndex.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: missingIndex.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: missingIndex.appendingPathComponent("model-00001-of-00002.safetensors"))
        try Data([1]).write(to: missingIndex.appendingPathComponent("mtp.safetensors"))
        try #"{"public_model_id":"Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"}"#
            .write(to: missingIndex.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        XCTAssertFalse(
            ModelPickerOverlay.isValidLocalFolderInstall(at: missingIndex.path),
            "partial sharded Flash-Next folder missing model.safetensors.index.json must be rejected in Add Folder"
        )

        // Case 3: Once both `mtplx_runtime.json` and `model.safetensors.index.json`
        // exist with referenced shards and MTP sidecar, Add Folder accepts it.
        try #"{"arch_id":"qwen4-next"}"#
            .write(to: missingRuntime.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        XCTAssertTrue(ModelPickerOverlay.isValidLocalFolderInstall(at: missingRuntime.path))
    }

    func testAddLocalFolderAcceptsSingleFileCheckpointsAndCustomBasenameFolders() throws {
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        // 1. Custom local folder sharing an official Qwen3 MTPLX basename without
        //    `.mtplx-source.json` or `mtplx_runtime.json` must NOT be falsely rejected.
        let customQwenBasename = root.appendingPathComponent("Qwen3.8-27B-MTPLX-Optimized-Speed", isDirectory: true)
        try makeCompleteModelFolder(at: customQwenBasename)
        XCTAssertTrue(
            ModelPickerOverlay.isValidLocalFolderInstall(at: customQwenBasename.path),
            "custom local folder sharing an official basename must be accepted without official metadata"
        )

        // 2. Valid single-file official 4B Qwen3 MTPLX checkpoint (`model.safetensors`,
        //    `mtplx_runtime.json`, `mtp.safetensors`, no shard index) must be accepted.
        let singleFile4B = root.appendingPathComponent("Qwen3.5-4B-MTPLX-Optimized-Speed", isDirectory: true)
        try makeCompleteModelFolder(at: singleFile4B)
        try #"{"public_model_id":"Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed"}"#
            .write(to: singleFile4B.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: singleFile4B.appendingPathComponent("mtp.safetensors"))
        XCTAssertTrue(
            ModelPickerOverlay.isValidLocalFolderInstall(at: singleFile4B.path),
            "valid single-file official 4B pack must be accepted"
        )

        // 3. Manual local Laguna folder (`hf download` without `.mtplx-source.json`) must be accepted.
        let manualLaguna = root.appendingPathComponent("Laguna-S-2.1-oQ4e", isDirectory: true)
        try makeCompleteModelFolder(at: manualLaguna)
        XCTAssertTrue(
            ModelPickerOverlay.isValidLocalFolderInstall(at: manualLaguna.path),
            "manual local Laguna folder without .mtplx-source.json must be accepted in Add Folder"
        )
    }

    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-model-picker-tests-\(UUID().uuidString)", isDirectory: true)
    }

    private func makeCompleteModelFolder(at folder: URL) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try "{}".write(to: folder.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: folder.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: folder.appendingPathComponent("model.safetensors"))
    }
}