import AppKit
import SwiftUI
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

    /// The first list after an install or an update: a model whose folder
    /// is there, and which the last run did not know, is neither called
    /// installed nor offered as a download. It says "Checking" until the
    /// checked list, which reads the pack, says which it is.
    func testAFirstListCallsAFolderNobodyHasVerifiedChecking() throws {
        let directory = temporaryDirectory().appendingPathComponent("not-yet-verified", isDirectory: true)
        try makeCompleteModelFolder(at: directory)
        defer { try? FileManager.default.removeItem(at: directory) }
        let option = MTPLXModelOption(
            id: "custom-unverified",
            displayName: "Unverified Custom",
            shortName: "Unverified Custom",
            detail: "Test model",
            hfModelID: "Foo/Unverified",
            localCandidates: [directory.path]
        )
        let absent = MTPLXModelOption(
            id: "custom-absent",
            displayName: "Absent Custom",
            shortName: "Absent Custom",
            detail: "Test model",
            hfModelID: "Foo/Absent",
            localCandidates: [directory.path + "-absent"]
        )
        func row(_ option: MTPLXModelOption, guessing: Bool) -> ModelPickerPreparedOption {
            PackCheckMemo.$guessing.withValue(guessing) {
                ModelPickerPreparedOption(option: option, currentModel: "Other/Model", customModels: [option])
            }
        }

        let first = row(option, guessing: true)
        XCTAssertFalse(first.isInstalled)
        XCTAssertTrue(first.checking)
        XCTAssertNil(first.localIntegrityReport)
        XCTAssertFalse(row(absent, guessing: true).checking, "no folder: a download, as ever")

        let checked = row(option, guessing: false)
        XCTAssertTrue(checked.isInstalled)
        XCTAssertFalse(checked.checking)
        XCTAssertNotEqual(first, checked, "the checked row takes the guessed row's place")

        // The check lands on a menu that is open over the first list: the
        // rows on screen keep their places and take their checked state.
        // A row the first list did not have waits for the menu to close.
        let later = MTPLXModelOption(
            id: "custom-later",
            displayName: "Later Custom",
            shortName: "Later Custom",
            detail: "Test model",
            hfModelID: "Foo/Later",
            localCandidates: [directory.path]
        )
        let shown = [row(absent, guessing: true), first]
        let checkedList = [row(later, guessing: false), checked, row(absent, guessing: false)]
        let kept = try XCTUnwrap(ModelPickerOverlay.rowsKeptInPlace(shown, checked: checkedList))
        XCTAssertEqual(kept.map(\.id), ["custom-absent", "custom-unverified"])
        XCTAssertEqual(kept.last, checked)
        XCTAssertNil(
            ModelPickerOverlay.rowsKeptInPlace(shown, checked: [checked]),
            "a row the check dropped cannot stay: the list changes"
        )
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
        // Inkling offers "high" in its effort ladder, so the user's effort stays;
        // sampler and prefill overrides still reset to Inkling's native contract.
        XCTAssertEqual(config.reasoningEffort, "high")
        XCTAssertNil(config.temperature)
        XCTAssertNil(config.topP)
        XCTAssertNil(config.topK)
        XCTAssertNil(config.presencePenalty)
        XCTAssertNil(config.prefillChunkTokens)
        XCTAssertEqual(config.fanMode, "max")
        XCTAssertTrue(config.pinFansAtMaxOnStart)
    }

    /// A switch to another family puts drafting back on. Speculation Off is
    /// that same baseline lane, so it goes too: left behind, Settings read
    /// Auto while the launch still sent `--speculation off`.
    func testSwitchingFamiliesClearsAStoredSpeculationOffWithTheGenerationMode() throws {
        let qwen36 = "Youssofal/Qwen3.6-35B-A3B-MTPLX-Speed"
        let qwen4 = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        let builder = MTPLXCommandBuilder(environment: [:])
        var config = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: qwen36,
            modelControlsMode: "advanced"
        )
        config.liveSettingsModelFamily = "qwen3_6"
        config.temperature = 0.6
        config.selectSpeculation(.off)
        // Off on the model it was picked for is sent.
        let before = try builder.buildServeCommand(configuration: config, target: .chat, launchID: "before")
        XCTAssertEqual(MTPLXCommandBuilder.flagValue("--speculation", in: before.arguments), "off")

        config.model = qwen4
        ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: qwen36)

        XCTAssertNil(config.temperature, "the families differ, so the model-scoped settings were reset")
        XCTAssertEqual(config.generationMode, "mtp")
        XCTAssertTrue(config.loadMTP)
        XCTAssertEqual(config.speculationMode, "auto")
        XCTAssertEqual(config.speculationSelection, .auto, "what Settings shows")
        XCTAssertEqual(config.effectiveSpeculationMode, .auto, "is what the launch sends")
        let after = try builder.buildServeCommand(configuration: config, target: .chat, launchID: "after")
        XCTAssertFalse(after.arguments.contains("--speculation"))

        // A drafter the user picked is not the baseline lane and is kept.
        var picked = MTPLXAppConfiguration(
            model: qwen36,
            modelControlsMode: "advanced",
            speculationMode: "block-drafter"
        )
        picked.liveSettingsModelFamily = "qwen3_6"
        picked.model = qwen4
        ModelPickerOverlay.normalizeModelScopedDefaults(&picked, previousModel: qwen36)
        XCTAssertEqual(picked.speculationMode, "block-drafter")

        // Within one family nothing about the lane is reset, Off included.
        var sameFamily = MTPLXAppConfiguration(model: "inkling2-mini-bare-speed", modelControlsMode: "advanced")
        sameFamily.liveSettingsModelFamily = "inkling2"
        sameFamily.selectSpeculation(.off)
        sameFamily.model = "inkling2-mini-optimized-speed"
        ModelPickerOverlay.normalizeModelScopedDefaults(&sameFamily, previousModel: "inkling2-mini-bare-speed")
        XCTAssertEqual(sameFamily.speculationSelection, .off)
        XCTAssertEqual(sameFamily.generationMode, "ar")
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

    // MARK: - Manage mode: the stored order and the hidden list

    /// Four rows a user added, in catalog order, with `current` in use.
    private func makeRows(
        _ repos: [String] = ["Org/Alpha", "Org/Bravo", "Org/Charlie", "Org/Delta"],
        current: String = "Org/Alpha"
    ) throws -> [ModelPickerPreparedOption] {
        let options = try repos.map { try XCTUnwrap(MTPLXModelOption.customHuggingFaceModel(repoID: $0)) }
        return options.map {
            ModelPickerPreparedOption(option: $0, currentModel: current, customModels: options)
        }
    }

    func testWithNothingStoredTheListIsTheCatalogAndNothingIsHidden() throws {
        let rows = try makeRows()
        let layout = ModelPickerLayout(rows: rows, configuration: MTPLXAppConfiguration())
        XCTAssertEqual(layout.listed, rows)
        XCTAssertEqual(layout.hidden, [])
        XCTAssertEqual(layout.listed.filter(\.selected).map(\.id), [rows[0].id])
    }

    func testTheListOpensAtTheModelInUse() throws {
        let rows = try makeRows(current: "Org/Delta")
        let items = ModelPickerListItem.flatten(ModelPickerSection.sections(rows), includeHeaders: true)
        XCTAssertEqual(ModelPickerListItem.inUse(items), "row.\(rows[3].id)")
        XCTAssertTrue(items.contains { $0.id == "row.\(rows[3].id)" }, "the list scrolls to an id it draws")
        let none = try makeRows(current: "Somebody/Else")
        XCTAssertNil(ModelPickerListItem.inUse(
            ModelPickerListItem.flatten(ModelPickerSection.sections(none), includeHeaders: false)
        ))
    }

    func testTheNormalListFollowsTheStoredOrder() throws {
        let rows = try makeRows()
        var configuration = MTPLXAppConfiguration()
        configuration.modelOrder = [rows[3].id, rows[1].id]
        let layout = ModelPickerLayout(rows: rows, configuration: configuration)
        XCTAssertEqual(
            layout.listed.map(\.id),
            [rows[3].id, rows[1].id, rows[0].id, rows[2].id],
            "ordered rows first, the rest in catalog order"
        )
        XCTAssertEqual(layout.hidden, [])
    }

    func testHiddenRowsLeaveTheNormalListAndAreKeptForManageMode() throws {
        let rows = try makeRows()
        var configuration = MTPLXAppConfiguration()
        configuration.hiddenModels = [rows[2].id, rows[1].id]
        let layout = ModelPickerLayout(rows: rows, configuration: configuration)
        XCTAssertEqual(layout.listed.map(\.id), [rows[0].id, rows[3].id])
        XCTAssertEqual(layout.hidden.map(\.id), [rows[1].id, rows[2].id])
        // Nothing is dropped: every row is in exactly one of the two lists.
        XCTAssertEqual(
            Set(layout.listed.map(\.id)).union(layout.hidden.map(\.id)),
            Set(rows.map(\.id))
        )
        XCTAssertEqual(layout.listed.count + layout.hidden.count, rows.count)
    }

    func testTheModelInUseIsListedEvenWhenTheStoredListHidesIt() throws {
        let rows = try makeRows(current: "Org/Charlie")
        let inUse = try XCTUnwrap(rows.first(where: \.selected))
        var configuration = MTPLXAppConfiguration()
        configuration.hiddenModels = [inUse.id, rows[0].id]
        let layout = ModelPickerLayout(rows: rows, configuration: configuration)
        XCTAssertTrue(layout.listed.contains(inUse), "the model in use never disappears from the menu")
        XCTAssertEqual(layout.hidden.map(\.id), [rows[0].id])
        XCTAssertFalse(layout.arrangement.canHide(inUse.id))
        XCTAssertTrue(layout.arrangement.isFlaggedHidden(inUse.id))
        XCTAssertNil(layout.arrangement.hiddenModels(hiding: inUse.id, stored: configuration.hiddenModels))
    }

    func testShowingAHiddenRowAgainReturnsItToTheNormalList() throws {
        let rows = try makeRows()
        var configuration = MTPLXAppConfiguration()
        configuration.hiddenModels = [rows[1].id, rows[3].id]
        configuration.hiddenModels = ModelPickerLayout(rows: rows, configuration: configuration)
            .arrangement
            .hiddenModels(showing: rows[1].id, stored: configuration.hiddenModels)
        let layout = ModelPickerLayout(rows: rows, configuration: configuration)
        XCTAssertEqual(layout.listed.map(\.id), [rows[0].id, rows[1].id, rows[2].id])
        XCTAssertEqual(layout.hidden.map(\.id), [rows[3].id])
    }

    func testStoredIDsWithNoRowAreIgnoredForDisplayAndKeptWhenTheOrderIsSaved() throws {
        let rows = try makeRows()
        var configuration = MTPLXAppConfiguration()
        configuration.modelOrder = ["local:/Volumes/Away/model", rows[2].id]
        configuration.hiddenModels = ["local:/Volumes/Away/other"]
        let layout = ModelPickerLayout(rows: rows, configuration: configuration)
        XCTAssertEqual(layout.listed.map(\.id), [rows[2].id, rows[0].id, rows[1].id, rows[3].id])
        XCTAssertEqual(layout.hidden, [])

        let order = try XCTUnwrap(
            layout.arrangement.modelOrder(moving: rows[0].id, by: -1, stored: configuration.modelOrder)
        )
        XCTAssertEqual(
            order,
            [rows[0].id, rows[2].id, rows[1].id, rows[3].id, "local:/Volumes/Away/model"],
            "the model on the drive that is away keeps a place for its return"
        )
    }

    func testAMoveSavedToTheConfigurationIsWhatTheListShowsNext() throws {
        let rows = try makeRows()
        var configuration = MTPLXAppConfiguration()
        configuration.hiddenModels = [rows[1].id]
        let before = ModelPickerLayout(rows: rows, configuration: configuration)
        XCTAssertEqual(before.listed.map(\.id), [rows[0].id, rows[2].id, rows[3].id])

        // Drag the last listed row onto the first.
        configuration.modelOrder = try XCTUnwrap(
            before.arrangement.modelOrder(moving: rows[3].id, onto: rows[0].id, stored: configuration.modelOrder)
        )
        let after = ModelPickerLayout(rows: rows, configuration: configuration)
        XCTAssertEqual(after.listed.map(\.id), [rows[3].id, rows[0].id, rows[2].id])
        XCTAssertEqual(after.hidden.map(\.id), [rows[1].id], "reordering never shows or hides a row")

        // The lists survive the settings file.
        let decoded = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: JSONEncoder().encode(configuration)
        )
        XCTAssertEqual(ModelPickerLayout(rows: rows, configuration: decoded), after)
    }

    // MARK: - Manage mode: lists shared with `mtplx models`

    /// `mtplx models hide Org/Bravo` writes the repo, not the menu's row
    /// id. The menu hides the same model, and showing it again from the
    /// menu clears that entry.
    func testAnEntryWrittenByTheCommandLineHidesTheSameRow() throws {
        let rows = try makeRows()
        XCTAssertTrue(rows[1].id.hasPrefix("custom-"), "the menu's own id for an added model")
        XCTAssertEqual(rows[1].storedNames, ["Org/Bravo"])

        var configuration = MTPLXAppConfiguration()
        configuration.hiddenModels = ["Org/Bravo"]
        configuration.modelOrder = ["org/delta", "Org--Charlie"]
        let layout = ModelPickerLayout(rows: rows, configuration: configuration)
        XCTAssertEqual(layout.hidden.map(\.id), [rows[1].id])
        XCTAssertEqual(layout.listed.map(\.id), [rows[3].id, rows[2].id, rows[0].id])

        configuration.hiddenModels = layout.arrangement.hiddenModels(
            showing: rows[1].id,
            stored: configuration.hiddenModels
        )
        XCTAssertEqual(configuration.hiddenModels, [])
        XCTAssertEqual(ModelPickerLayout(rows: rows, configuration: configuration).hidden, [])
    }

    func testAnInstalledRowAnswersToItsFolderAndFolderName() throws {
        let directory = temporaryDirectory().appendingPathComponent("My-Local-Build", isDirectory: true)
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
        let row = ModelPickerPreparedOption(option: option, currentModel: "Other/Model", customModels: [option])
        let installedPath = try XCTUnwrap(row.installedPath)
        XCTAssertEqual(row.storedNames, ["Foo/Installed", installedPath, "My-Local-Build"])

        for entry in ["custom-installed", "Foo/Installed", "foo--installed", installedPath, "My-Local-Build"] {
            let layout = ModelPickerLayout(rows: [row], modelOrder: [], hiddenModels: [entry])
            XCTAssertEqual(layout.hidden, [row], entry)
            XCTAssertEqual(layout.listed, [], entry)
        }
        let unrelated = ModelPickerLayout(rows: [row], modelOrder: [], hiddenModels: ["Foo/Other"])
        XCTAssertEqual(unrelated.listed, [row])
    }

    /// A folder found in a model library is a row with the id
    /// `local:<path>`. Hiding it from the menu writes the path, the name
    /// `mtplx models` knows it by, and the menu reads it back.
    func testAFolderFoundInALibraryIsStoredByItsPath() throws {
        let folder = "/Volumes/Models/Found-Build"
        let found = ModelPickerPreparedOption(
            option: MTPLXModelOption(
                id: "local:\(folder)",
                displayName: "Found-Build",
                shortName: "Found-Build",
                detail: "Local MTPLX model in a configured library.",
                hfModelID: folder,
                localCandidates: []
            ),
            currentModel: "Other/Model",
            customModels: []
        )
        XCTAssertEqual(found.storedName, folder)
        let added = try XCTUnwrap(makeRows(["Org/Alpha"]).first)
        XCTAssertNil(added.storedName, "every other row is stored by its id")

        let rows = [added, found]
        var configuration = MTPLXAppConfiguration()
        let layout = ModelPickerLayout(rows: rows, configuration: configuration)
        configuration.hiddenModels = try XCTUnwrap(
            layout.arrangement.hiddenModels(hiding: found.id, stored: configuration.hiddenModels)
        )
        XCTAssertEqual(configuration.hiddenModels, [folder])
        let hidden = ModelPickerLayout(rows: rows, configuration: configuration)
        XCTAssertEqual(hidden.hidden, [found])
        XCTAssertEqual(hidden.listed, [added])

        // An entry an earlier build wrote under the row's own id still reads.
        let legacy = ModelPickerLayout(rows: rows, modelOrder: [], hiddenModels: ["local:\(folder)"])
        XCTAssertEqual(legacy.hidden, [found])
    }

    // MARK: - Manage mode: the row's control grid

    /// Every manage-mode row draws its controls on one grid that ends on
    /// the row inset, so the eyes of all rows share an axis and so do the
    /// trash cans, whether or not a row has something to delete.
    @MainActor
    func testManageRowControlsShareOneGridAcrossRowStates() throws {
        let width: CGFloat = 448
        let inset = ModelRowView.horizontalInset
        let side = ModelManagerRowView.controlSide
        // Trailing slot: delete. The slot before it (2 pt gap): hide or show.
        let removalSlot = (width - inset - side)...(width - inset)
        let eyeSlot = (width - inset - 2 * side - 2)...(width - inset - side - 2)

        let states: [(name: String, row: ModelManagerRowView, hasRemoval: Bool)] = [
            ("listed, downloaded", managerRow(removal: .download {}), true),
            ("listed, nothing to delete", managerRow(removal: .none), false),
            ("listed, added by the user", managerRow(removal: .pickerEntry {}), true),
            ("in use", managerRow(inUse: true, removal: .protectedInUse), true),
            ("hidden", managerRow(hidden: true, removal: .download {}), true),
            ("in use, stored as hidden", managerRow(inUse: true, flaggedHidden: true, removal: .none), false),
        ]
        for state in states {
            let image = try render(state.row, width: width)
            XCTAssertEqual(image.height, ModelManagerRowView.height, accuracy: 0.5, state.name)

            let eye = try XCTUnwrap(image.ink(inColumns: eyeSlot), "\(state.name): no hide or show control")
            XCTAssertEqual(eye.midX, eyeSlot.lowerBound + side / 2, accuracy: 1.5, "\(state.name): eye off its axis")
            XCTAssertEqual(eye.midY, ModelManagerRowView.height / 2, accuracy: 1.5, state.name)

            let removal = image.ink(inColumns: removalSlot)
            if state.hasRemoval {
                let removal = try XCTUnwrap(removal, "\(state.name): no delete control")
                XCTAssertEqual(
                    removal.midX, removalSlot.lowerBound + side / 2, accuracy: 1.5,
                    "\(state.name): delete off its axis"
                )
            } else {
                XCTAssertNil(removal, "\(state.name): the delete slot must stay empty")
            }
        }
    }

    /// A listed row offers the arrows; a hidden row has no place to move
    /// in, so its arrows are gone and only show-again and delete remain.
    @MainActor
    func testOnlyListedRowsOfferTheArrows() throws {
        let width: CGFloat = 448
        let inset = ModelRowView.horizontalInset
        let side = ModelManagerRowView.controlSide
        // The two arrow slots sit before the eye and the trash.
        let arrowSlots = (width - inset - 4 * side - 6)...(width - inset - 2 * side - 4)

        let listed = try render(managerRow(removal: .download {}), width: width)
        XCTAssertNotNil(listed.ink(inColumns: arrowSlots), "a listed row shows its arrows")

        let hidden = try render(managerRow(hidden: true, removal: .download {}), width: width)
        XCTAssertNil(hidden.ink(inColumns: arrowSlots), "a hidden row shows no arrows")
    }

    @MainActor
    private func managerRow(
        inUse: Bool = false,
        hidden: Bool = false,
        flaggedHidden: Bool? = nil,
        removal: ModelManagerRowView.Removal
    ) -> ModelManagerRowView {
        ModelManagerRowView(
            // A short name, so the title and its chip end well before the
            // control grid the tests measure.
            displayName: "Bonsai",
            isInstalled: true,
            inUse: inUse,
            hidden: hidden,
            flaggedHidden: flaggedHidden ?? hidden,
            canMoveUp: true,
            canMoveDown: true,
            removal: removal,
            removing: false,
            disabled: false,
            motionEnabled: false,
            moveUp: {},
            moveDown: {},
            toggleHidden: {}
        )
    }

    private struct RenderedRow {
        let pixels: [UInt8]
        let pixelWidth: Int
        let pixelHeight: Int
        let stride: Int
        let scale: CGFloat

        var height: CGFloat { CGFloat(pixelHeight) / scale }

        /// The bounding box, in points, of what is drawn between two x
        /// positions, or nil when nothing is. A disabled control is drawn
        /// faint, so the threshold is low.
        func ink(inColumns columns: ClosedRange<CGFloat>) -> CGRect? {
            let lower = max(0, Int((columns.lowerBound * scale).rounded()))
            let upper = min(pixelWidth, Int((columns.upperBound * scale).rounded()))
            var minX = Int.max, maxX = Int.min, minY = Int.max, maxY = Int.min
            for y in 0..<pixelHeight {
                for x in lower..<upper where pixels[y * stride + x * 4 + 3] >= 24 {
                    minX = min(minX, x)
                    maxX = max(maxX, x)
                    minY = min(minY, y)
                    maxY = max(maxY, y)
                }
            }
            guard minX <= maxX else { return nil }
            return CGRect(
                x: CGFloat(minX) / scale,
                y: CGFloat(minY) / scale,
                width: CGFloat(maxX - minX + 1) / scale,
                height: CGFloat(maxY - minY + 1) / scale
            )
        }
    }

    @MainActor
    private func render(_ row: ModelManagerRowView, width: CGFloat) throws -> RenderedRow {
        let scale: CGFloat = 4
        let renderer = ImageRenderer(content: row.frame(width: width))
        renderer.scale = scale
        let image = try XCTUnwrap(renderer.cgImage, "ImageRenderer produced no image")
        let context = try XCTUnwrap(CGContext(
            data: nil,
            width: image.width,
            height: image.height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        let stride = context.bytesPerRow
        let data = try XCTUnwrap(context.data)
        let buffer = UnsafeBufferPointer(
            start: data.bindMemory(to: UInt8.self, capacity: stride * image.height),
            count: stride * image.height
        )
        return RenderedRow(
            pixels: Array(buffer),
            pixelWidth: image.width,
            pixelHeight: image.height,
            stride: stride,
            scale: scale
        )
    }

    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-model-picker-tests-\(UUID().uuidString)", isDirectory: true)
    }

    func testPreparedOptionFlagsLocalCorruptOrPartialPackAsNeedsLocalRepair() throws {
        let root = temporaryDirectory()
        let library = ModelLibrary(primaryDirectory: root.path)
        let brokenDir = root.appendingPathComponent("Example--BrokenPack", isDirectory: true)
        try makeCompleteModelFolder(at: brokenDir)
        // Overwrite weights with truncated non-safetensors bytes so hasCompleteInstall
        // sees a non-empty file, while safetensors header verification catches it.
        try Data("<!DOCTYPE html>502".utf8).write(to: brokenDir.appendingPathComponent("model.safetensors"))

        let option = MTPLXModelOption(
            id: "custom-broken",
            displayName: "Broken Pack",
            shortName: "Broken",
            detail: "Custom pack",
            hfModelID: "Example/BrokenPack",
            localCandidates: [brokenDir.path],
            sizeBytes: 1_000,
            peakMemoryGiB: 1
        )
        let brokenRow = ModelPickerPreparedOption(
            option: option,
            currentModel: "Other/Model",
            customModels: [option],
            modelLibrary: library
        )
        XCTAssertTrue(brokenRow.needsLocalRepair)
        XCTAssertNotNil(brokenRow.localIntegrityReport)
        XCTAssertTrue(brokenRow.localIntegrityReport?.summary.contains("model.safetensors") ?? false)

        // Repair the file with a valid minimal safetensors header -> needsLocalRepair clears.
        try Data([2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d]).write(to: brokenDir.appendingPathComponent("model.safetensors"))
        let healthyRow = ModelPickerPreparedOption(
            option: option,
            currentModel: "Other/Model",
            customModels: [option],
            modelLibrary: library
        )
        XCTAssertFalse(healthyRow.needsLocalRepair)
        XCTAssertNil(healthyRow.localIntegrityReport)
        XCTAssertTrue(healthyRow.isInstalled)
    }

    func testPreparedOptionFlagsCorruptBlockDrafterInOfflinePickerScan() throws {
        let root = temporaryDirectory()
        let library = ModelLibrary(primaryDirectory: root.path)
        let packDir = root.appendingPathComponent("Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed", isDirectory: true)
        try makeCompleteModelFolder(at: packDir)

        let blockDrafter = packDir.appendingPathComponent("block_drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: blockDrafter, withIntermediateDirectories: true)
        try "{}".write(to: blockDrafter.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try Data("<html>corrupt-block-drafter</html>".utf8).write(to: blockDrafter.appendingPathComponent("model.safetensors"))

        let option = MTPLXModelOption(
            id: "custom-qwen4-drafter",
            displayName: "Qwen4 Block Drafter",
            shortName: "Qwen4",
            detail: "Custom pack",
            hfModelID: "Example/Qwen4Drafter",
            localCandidates: [packDir.path],
            sizeBytes: 1_000,
            peakMemoryGiB: 1
        )
        let corruptRow = ModelPickerPreparedOption(
            option: option,
            currentModel: "Other/Model",
            customModels: [option],
            modelLibrary: library
        )
        XCTAssertTrue(corruptRow.needsLocalRepair)
        XCTAssertTrue(corruptRow.localIntegrityReport?.summary.contains("block_drafter/model.safetensors") ?? false)

        // Replace with valid minimal safetensors header -> needsLocalRepair clears.
        try Data([2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d]).write(to: blockDrafter.appendingPathComponent("model.safetensors"))
        let healthyRow = ModelPickerPreparedOption(
            option: option,
            currentModel: "Other/Model",
            customModels: [option],
            modelLibrary: library
        )
        XCTAssertFalse(healthyRow.needsLocalRepair)
        XCTAssertNil(healthyRow.localIntegrityReport)
    }

    private func makeCompleteModelFolder(at folder: URL) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try "{}".write(to: folder.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: folder.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d]).write(to: folder.appendingPathComponent("model.safetensors"))
    }

    /// A model picked in the menu while another runs: the menu stays open for
    /// the whole switch, and its line under "Model" used to read "Wait for
    /// startup or shutdown to finish." It now says what the wait is.
    @MainActor
    func testTheMenuSaysWhatItsOwnSwitchIsWaitingFor() {
        let model = "/Volumes/Packs/Qwen4-35B-Bare-Speed"
        func hint(_ applying: Bool, _ state: DaemonStateKind) -> String? {
            ModelPickerOverlay.ownSwitchHint(applying: applying, daemonState: state, model: model)
        }
        XCTAssertEqual(hint(true, .stopping), "Saving your chats…")
        XCTAssertEqual(hint(true, .starting), "Loading \(MTPLXModelOption.displayName(for: model))…")
        XCTAssertEqual(hint(true, .warming), hint(true, .starting))
        XCTAssertNil(hint(true, .running), "before the old server is told to stop it still serves")
        XCTAssertNil(hint(false, .stopping), "a stop the menu did not ask for keeps the old line")
    }
}
