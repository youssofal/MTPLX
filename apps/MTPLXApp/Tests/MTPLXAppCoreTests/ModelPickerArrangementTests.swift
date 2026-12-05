import Foundation
import XCTest

@testable import MTPLXAppCore

/// The model menu's manage mode stores two lists in `settings.json`:
/// `model_order` (the user's order) and `hidden_models` (rows kept out of
/// the normal list). These pin how the lists are saved and read, and how
/// `ModelPickerArrangement` turns them into what the menu shows: the model
/// in use is always listed, a model neither list names follows in catalog
/// order, and an id with no row right now keeps its place.
final class ModelPickerArrangementTests: XCTestCase {
    private let catalog = ["alpha", "bravo", "charlie", "delta"]

    private func temporaryDirectory() -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-model-arrangement-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func decode(_ json: String) throws -> MTPLXAppConfiguration {
        try JSONDecoder().decode(MTPLXAppConfiguration.self, from: Data(json.utf8))
    }

    private func encodedObject(_ configuration: MTPLXAppConfiguration) throws -> [String: Any] {
        let data = try JSONEncoder().encode(configuration)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    // MARK: - settings.json: hidden_models and model_order

    func testListsDefaultToEmptyAndAreWrittenUnderTheirSnakeCaseKeys() throws {
        let defaults = MTPLXAppConfiguration()
        XCTAssertEqual(defaults.hiddenModels, [])
        XCTAssertEqual(defaults.modelOrder, [])

        let object = try encodedObject(defaults)
        XCTAssertEqual(object["hidden_models"] as? [String], [])
        XCTAssertEqual(object["model_order"] as? [String], [])
        XCTAssertNil(object["hiddenModels"], "the stored key is snake_case")
        XCTAssertNil(object["modelOrder"], "the stored key is snake_case")
    }

    func testListsRoundTripInTheUsersOrder() throws {
        var configuration = MTPLXAppConfiguration()
        configuration.hiddenModels = ["delta", "bravo"]
        configuration.modelOrder = ["charlie", "alpha", "delta", "bravo"]

        let object = try encodedObject(configuration)
        XCTAssertEqual(object["hidden_models"] as? [String], ["delta", "bravo"])
        XCTAssertEqual(object["model_order"] as? [String], ["charlie", "alpha", "delta", "bravo"])

        let decoded = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: JSONEncoder().encode(configuration)
        )
        XCTAssertEqual(decoded.hiddenModels, ["delta", "bravo"], "never sorted")
        XCTAssertEqual(decoded.modelOrder, ["charlie", "alpha", "delta", "bravo"])
        // Reading stamps the one-time migrations, so the file is compared
        // with itself read twice: a second read changes nothing.
        let again = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: JSONEncoder().encode(decoded)
        )
        XCTAssertEqual(again, decoded)
    }

    func testSettingsWrittenBeforeTheListsExistedReadAsEmpty() throws {
        let legacy = try decode(#"{"port": 8123, "fan_mode": "max"}"#)
        XCTAssertEqual(legacy.hiddenModels, [])
        XCTAssertEqual(legacy.modelOrder, [])
        XCTAssertEqual(legacy.port, 8123)
        XCTAssertEqual(legacy.fanMode, "max")
    }

    func testAWrongTypedListFallsBackToEmptyAndKeepsEveryOtherField() throws {
        let issues = SettingsDecodeIssues()
        let decoder = JSONDecoder()
        decoder.userInfo[SettingsDecodeIssues.userInfoKey] = issues
        let configuration = try decoder.decode(
            MTPLXAppConfiguration.self,
            from: Data(#"""
            {"port": 8123, "host": "0.0.0.0", "api_key": "sk-keep-me",
             "hidden_models": "alpha", "model_order": {"alpha": 1}}
            """#.utf8)
        )
        XCTAssertEqual(configuration.hiddenModels, [])
        XCTAssertEqual(configuration.modelOrder, [])
        XCTAssertEqual(configuration.port, 8123)
        XCTAssertEqual(configuration.host, "0.0.0.0")
        XCTAssertEqual(configuration.apiKey, "sk-keep-me")
        let degraded = issues.all.map(\.path)
        XCTAssertTrue(degraded.contains("hidden_models"), "\(degraded)")
        XCTAssertTrue(degraded.contains("model_order"), "\(degraded)")
    }

    func testAMalformedEntryIsSkippedWhileItsSiblingsLoad() throws {
        let issues = SettingsDecodeIssues()
        let decoder = JSONDecoder()
        decoder.userInfo[SettingsDecodeIssues.userInfoKey] = issues
        let configuration = try decoder.decode(
            MTPLXAppConfiguration.self,
            from: Data(#"""
            {"hidden_models": ["alpha", 7, null, "  bravo  ", "", "alpha"],
             "model_order": [["nested"], "charlie", "charlie", "delta"]}
            """#.utf8)
        )
        XCTAssertEqual(configuration.hiddenModels, ["alpha", "bravo"], "trimmed, no blanks, each id once")
        XCTAssertEqual(configuration.modelOrder, ["charlie", "delta"])
        let degraded = issues.all.map(\.path)
        XCTAssertTrue(degraded.contains("hidden_models[1]"), "\(degraded)")
        XCTAssertTrue(degraded.contains("model_order[0]"), "\(degraded)")
    }

    func testNormalizedIDListTrimsDropsBlanksAndKeepsTheFirstOfEachID() {
        XCTAssertEqual(
            MTPLXAppConfiguration.normalizedModelIDList([" b ", "a", "", "   ", "b", "a\n", "c"]),
            ["b", "a", "c"]
        )
        XCTAssertEqual(MTPLXAppConfiguration.normalizedModelIDList([]), [])
        let configuration = MTPLXAppConfiguration(hiddenModels: ["x", "x", " "], modelOrder: [" y", "y"])
        XCTAssertEqual(configuration.hiddenModels, ["x"])
        XCTAssertEqual(configuration.modelOrder, ["y"])
    }

    func testTheSettingsStoreSavesAndLoadsTheLists() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = MTPLXSettingsStore(settingsURL: directory.appendingPathComponent("settings.json"))

        var configuration = MTPLXAppConfiguration()
        configuration.hiddenModels = ["bravo"]
        configuration.modelOrder = ["delta", "alpha"]
        try store.save(configuration)

        let text = try String(contentsOf: store.settingsURL, encoding: .utf8)
        XCTAssertTrue(text.contains("\"hidden_models\""), text)
        XCTAssertTrue(text.contains("\"model_order\""), text)

        let loaded = try store.load()
        XCTAssertEqual(loaded.hiddenModels, ["bravo"])
        XCTAssertEqual(loaded.modelOrder, ["delta", "alpha"])
    }

    func testAMalformedListInTheFileIsReportedAndNeverSetsTheFileAside() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = MTPLXSettingsStore(settingsURL: directory.appendingPathComponent("settings.json"))
        try Data(#"""
        {"port": 8123, "hidden_models": 12, "model_order": ["alpha", false]}
        """#.utf8).write(to: store.settingsURL)

        let result = store.loadWithRecovery()
        XCTAssertNil(result.recovery, "one bad field is not an unreadable file")
        XCTAssertEqual(result.configuration.port, 8123)
        XCTAssertEqual(result.configuration.hiddenModels, [])
        XCTAssertEqual(result.configuration.modelOrder, ["alpha"])
        let degraded = result.degradedFields.map(\.path)
        XCTAssertTrue(degraded.contains("hidden_models"), "\(degraded)")
        XCTAssertTrue(degraded.contains("model_order[1]"), "\(degraded)")
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.settingsURL.path))
    }

    /// The menu saves hiding and ordering the moment they change. A pending
    /// edit elsewhere on the Settings page must not put the old lists back
    /// when it is saved.
    @MainActor
    func testAPendingSettingsEditNeverRevertsTheMenusLists() {
        var saved = MTPLXAppConfiguration()
        let drafts = SettingsDraftStore(configuration: saved)
        drafts.draft.port = 9100

        saved.hiddenModels = ["bravo"]
        saved.modelOrder = ["delta", "alpha"]

        let merged = drafts.mergedForSave(against: saved)
        XCTAssertEqual(merged.port, 9100, "the pending edit is kept")
        XCTAssertEqual(merged.hiddenModels, ["bravo"])
        XCTAssertEqual(merged.modelOrder, ["delta", "alpha"])

        drafts.syncNonDraftedFields(from: saved)
        XCTAssertEqual(drafts.draft.hiddenModels, ["bravo"])
        XCTAssertEqual(drafts.lastSynced.modelOrder, ["delta", "alpha"])
        XCTAssertTrue(drafts.hasUnsavedChanges, "only the port edit is pending")
    }

    // MARK: - Ordering

    func testWithNothingStoredTheMenuShowsTheCatalogAsItIs() {
        let arrangement = ModelPickerArrangement(catalog: catalog)
        XCTAssertEqual(arrangement.visible, catalog)
        XCTAssertEqual(arrangement.hidden, [])
    }

    func testStoredOrderComesFirstAndUnnamedModelsFollowInCatalogOrder() {
        let arrangement = ModelPickerArrangement(
            catalog: catalog,
            modelOrder: ["delta", "bravo"]
        )
        XCTAssertEqual(arrangement.visible, ["delta", "bravo", "alpha", "charlie"])

        // A model that joins the catalog later takes its catalog place
        // among the unnamed ones, after the ordered rows.
        let grown = ModelPickerArrangement(
            catalog: ["newcomer"] + catalog + ["echo"],
            modelOrder: ["delta", "bravo"]
        )
        XCTAssertEqual(grown.visible, ["delta", "bravo", "newcomer", "alpha", "charlie", "echo"])
    }

    func testStoredIDsWithNoRowAndRepeatedIDsNeverAddOrDuplicateARow() {
        let arrangement = ModelPickerArrangement(
            catalog: catalog + ["alpha"],
            modelOrder: ["gone", "charlie", "charlie", "alpha"],
            hiddenModels: ["also-gone"]
        )
        XCTAssertEqual(arrangement.visible, ["charlie", "alpha", "bravo", "delta"])
        XCTAssertEqual(arrangement.hidden, [])
    }

    // MARK: - Hiding

    func testHiddenModelsLeaveTheNormalListAndKeepTheirOrder() {
        let arrangement = ModelPickerArrangement(
            catalog: catalog,
            modelOrder: ["delta", "charlie", "bravo", "alpha"],
            hiddenModels: ["bravo", "delta"]
        )
        XCTAssertEqual(arrangement.visible, ["charlie", "alpha"])
        XCTAssertEqual(arrangement.hidden, ["delta", "bravo"], "in the menu's order, not the stored list's")
        XCTAssertTrue(arrangement.isHidden("bravo"))
        XCTAssertFalse(arrangement.isHidden("alpha"))
    }

    func testTheModelInUseIsNeverHidden() {
        let arrangement = ModelPickerArrangement(
            catalog: catalog,
            active: ["bravo"],
            hiddenModels: ["bravo", "charlie"]
        )
        XCTAssertEqual(arrangement.visible, ["alpha", "bravo", "delta"], "listed in spite of a stored entry")
        XCTAssertEqual(arrangement.hidden, ["charlie"])
        XCTAssertFalse(arrangement.isHidden("bravo"))
        XCTAssertTrue(arrangement.isActive("bravo"))
        XCTAssertTrue(arrangement.isFlaggedHidden("bravo"), "the stored entry is still known, so it can be cleared")

        // Once another model is in use, the stored entry applies again.
        let later = ModelPickerArrangement(
            catalog: catalog,
            active: ["alpha"],
            hiddenModels: ["bravo", "charlie"]
        )
        XCTAssertEqual(later.visible, ["alpha", "delta"])
        XCTAssertEqual(later.hidden, ["bravo", "charlie"])
    }

    func testHidingTheModelInUseIsRefused() {
        let arrangement = ModelPickerArrangement(catalog: catalog, active: ["alpha"])
        XCTAssertFalse(arrangement.canHide("alpha"))
        XCTAssertNil(arrangement.hiddenModels(hiding: "alpha", stored: []))
        XCTAssertTrue(arrangement.canHide("bravo"))
        XCTAssertEqual(arrangement.hiddenModels(hiding: "bravo", stored: []), ["bravo"])
    }

    func testHidingAnUnknownOrAlreadyHiddenModelIsRefused() {
        let arrangement = ModelPickerArrangement(catalog: catalog, hiddenModels: ["charlie"])
        XCTAssertNil(arrangement.hiddenModels(hiding: "nowhere", stored: ["charlie"]))
        XCTAssertNil(arrangement.hiddenModels(hiding: "charlie", stored: ["charlie"]))
    }

    func testEveryModelButTheOneInUseCanBeHidden() {
        var stored: [String] = []
        for id in catalog {
            let arrangement = ModelPickerArrangement(catalog: catalog, active: ["delta"], hiddenModels: stored)
            if let next = arrangement.hiddenModels(hiding: id, stored: stored) {
                stored = next
            }
        }
        let arrangement = ModelPickerArrangement(catalog: catalog, active: ["delta"], hiddenModels: stored)
        XCTAssertEqual(arrangement.visible, ["delta"], "the menu is never empty")
        XCTAssertEqual(arrangement.hidden, ["alpha", "bravo", "charlie"])
    }

    func testShowingAModelAgainPutsItBackWhereTheCatalogHasIt() {
        let stored = ["bravo", "charlie"]
        let before = ModelPickerArrangement(catalog: catalog, hiddenModels: stored)
        let shown = before.hiddenModels(showing: "bravo", stored: stored)
        XCTAssertEqual(shown, ["charlie"])
        let arrangement = ModelPickerArrangement(catalog: catalog, hiddenModels: shown)
        XCTAssertEqual(arrangement.visible, ["alpha", "bravo", "delta"], "back in its catalog place")
        // Showing a model that was never hidden changes nothing.
        XCTAssertEqual(before.hiddenModels(showing: "alpha", stored: stored), stored)
    }

    func testHidingAndShowingKeepStoredIDsThatHaveNoRowRightNow() {
        // "on-a-drive" is hidden and its drive is not connected: no row.
        let stored = ["on-a-drive"]
        let arrangement = ModelPickerArrangement(catalog: catalog, hiddenModels: stored)
        let hidden = arrangement.hiddenModels(hiding: "alpha", stored: stored)
        XCTAssertEqual(hidden, ["on-a-drive", "alpha"])
        XCTAssertEqual(
            arrangement.hiddenModels(showing: "alpha", stored: hidden ?? []),
            ["on-a-drive"]
        )
        // The drive comes back: the model is still hidden.
        let returned = ModelPickerArrangement(catalog: catalog + ["on-a-drive"], hiddenModels: stored)
        XCTAssertEqual(returned.hidden, ["on-a-drive"])
    }

    // MARK: - Reordering with the arrows

    func testArrowsMoveARowOnePlaceAndStopAtTheEnds() {
        let arrangement = ModelPickerArrangement(catalog: catalog)
        XCTAssertFalse(arrangement.canMove("alpha", by: -1))
        XCTAssertTrue(arrangement.canMove("alpha", by: 1))
        XCTAssertTrue(arrangement.canMove("delta", by: -1))
        XCTAssertFalse(arrangement.canMove("delta", by: 1))
        XCTAssertFalse(arrangement.canMove("alpha", by: 0))
        XCTAssertFalse(arrangement.canMove("nowhere", by: 1))

        XCTAssertNil(arrangement.modelOrder(moving: "alpha", by: -1, stored: []))
        XCTAssertNil(arrangement.modelOrder(moving: "delta", by: 1, stored: []))
        XCTAssertEqual(
            arrangement.modelOrder(moving: "alpha", by: 1, stored: []),
            ["bravo", "alpha", "charlie", "delta"]
        )
        XCTAssertEqual(
            arrangement.modelOrder(moving: "delta", by: -1, stored: []),
            ["alpha", "bravo", "delta", "charlie"]
        )
    }

    func testAMoveIsSavedAndReadBackAsTheNewOrder() throws {
        var stored: [String] = []
        var arrangement = ModelPickerArrangement(catalog: catalog, modelOrder: stored)
        // Walk "delta" to the top with three presses of the up arrow.
        for _ in 0..<3 {
            stored = try XCTUnwrap(arrangement.modelOrder(moving: "delta", by: -1, stored: stored))
            arrangement = ModelPickerArrangement(catalog: catalog, modelOrder: stored)
        }
        XCTAssertEqual(arrangement.visible, ["delta", "alpha", "bravo", "charlie"])
        XCTAssertFalse(arrangement.canMove("delta", by: -1))
    }

    func testArrowsStepOverHiddenRowsAndNeverMoveOne() {
        let arrangement = ModelPickerArrangement(catalog: catalog, hiddenModels: ["bravo"])
        XCTAssertEqual(arrangement.visible, ["alpha", "charlie", "delta"])
        // One press takes "charlie" above "alpha": the hidden row between
        // them in the catalog does not count as a place.
        XCTAssertEqual(
            arrangement.modelOrder(moving: "charlie", by: -1, stored: []),
            ["charlie", "alpha", "delta", "bravo"]
        )
        XCTAssertFalse(arrangement.canMove("bravo", by: 1), "a hidden row has no place to move in")
        XCTAssertNil(arrangement.modelOrder(moving: "bravo", by: 1, stored: []))
    }

    func testAfterAReorderAModelShownAgainJoinsTheEndOfTheList() throws {
        let hidden = ["bravo"]
        let arrangement = ModelPickerArrangement(catalog: catalog, hiddenModels: hidden)
        let order = try XCTUnwrap(arrangement.modelOrder(moving: "delta", by: -1, stored: []))
        XCTAssertEqual(order, ["alpha", "delta", "charlie", "bravo"])
        let shown = ModelPickerArrangement(
            catalog: catalog,
            modelOrder: order,
            hiddenModels: arrangement.hiddenModels(showing: "bravo", stored: hidden)
        )
        XCTAssertEqual(shown.visible, ["alpha", "delta", "charlie", "bravo"])
    }

    func testAReorderKeepsStoredIDsThatHaveNoRowRightNow() throws {
        let stored = ["on-a-drive", "charlie", "alpha"]
        let arrangement = ModelPickerArrangement(catalog: catalog, modelOrder: stored)
        XCTAssertEqual(arrangement.visible, ["charlie", "alpha", "bravo", "delta"])
        let order = try XCTUnwrap(arrangement.modelOrder(moving: "alpha", by: -1, stored: stored))
        XCTAssertEqual(order, ["alpha", "charlie", "bravo", "delta", "on-a-drive"])
        // Reconnected, it is a listed row again and keeps a place.
        let returned = ModelPickerArrangement(catalog: catalog + ["on-a-drive"], modelOrder: order)
        XCTAssertEqual(returned.visible, ["alpha", "charlie", "bravo", "delta", "on-a-drive"])
    }

    // MARK: - Reordering by drag and drop

    func testDroppingARowOnAnotherTakesThatRowsPlace() {
        let arrangement = ModelPickerArrangement(catalog: catalog)
        // Dragged down: it lands where the target was, the rows between
        // move up by one.
        XCTAssertEqual(
            arrangement.modelOrder(moving: "alpha", onto: "charlie", stored: []),
            ["bravo", "charlie", "alpha", "delta"]
        )
        // Dragged up: same rule, the rows between move down by one.
        XCTAssertEqual(
            arrangement.modelOrder(moving: "delta", onto: "bravo", stored: []),
            ["alpha", "delta", "bravo", "charlie"]
        )
        XCTAssertEqual(
            arrangement.modelOrder(moving: "alpha", onto: "delta", stored: []),
            ["bravo", "charlie", "delta", "alpha"]
        )
    }

    func testADropThatIsNotOneListedRowOnAnotherMovesNothing() {
        let arrangement = ModelPickerArrangement(catalog: catalog, hiddenModels: ["bravo"])
        XCTAssertNil(arrangement.modelOrder(moving: "alpha", onto: "alpha", stored: []), "dropped on itself")
        XCTAssertNil(arrangement.modelOrder(moving: "some text from another app", onto: "alpha", stored: []))
        XCTAssertNil(arrangement.modelOrder(moving: "alpha", onto: "nowhere", stored: []))
        XCTAssertNil(arrangement.modelOrder(moving: "bravo", onto: "alpha", stored: []), "a hidden row is not dragged")
        XCTAssertNil(arrangement.modelOrder(moving: "alpha", onto: "bravo", stored: []), "nor dropped on")
    }

    // MARK: - Entries written under a row's other names

    /// `mtplx models hide` shares the lists and writes the name it knows a
    /// model by: the catalog id, or the repo or folder name of a model that
    /// is not in the catalog. The menu must hide and order the same model.
    private let namedRows = [
        ModelPickerArrangement.Row(
            id: "qwen38-27b-optimized-speed",
            aliases: ["Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"]
        ),
        ModelPickerArrangement.Row(id: "custom-someone--my-model", aliases: ["Someone/My_Model"]),
        ModelPickerArrangement.Row(
            id: "local:/Volumes/Models/MiMo-9B-6bit",
            aliases: ["/Volumes/Models/MiMo-9B-6bit", "MiMo-9B-6bit"]
        ),
        ModelPickerArrangement.Row(id: "plain"),
    ]

    func testAnEntryMayNameARowByItsRepoOrFolder() {
        let arrangement = ModelPickerArrangement(
            rows: namedRows,
            modelOrder: ["MiMo-9B-6bit", "someone/my_model"],
            hiddenModels: ["Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"]
        )
        XCTAssertEqual(
            arrangement.visible,
            ["local:/Volumes/Models/MiMo-9B-6bit", "custom-someone--my-model", "plain"]
        )
        XCTAssertEqual(arrangement.hidden, ["qwen38-27b-optimized-speed"])
        XCTAssertTrue(arrangement.isFlaggedHidden("qwen38-27b-optimized-speed"))
    }

    func testNamesAreComparedWithoutCaseAndWithSeparatorsFolded() {
        let arrangement = ModelPickerArrangement(rows: namedRows)
        XCTAssertEqual(arrangement.rowID(for: "SOMEONE/MY_MODEL"), "custom-someone--my-model")
        XCTAssertEqual(arrangement.rowID(for: "Someone--My_Model"), "custom-someone--my-model", "the folder form")
        XCTAssertEqual(arrangement.rowID(for: "  plain  "), "plain")
        XCTAssertEqual(arrangement.rowID(for: "QWEN38-27B-OPTIMIZED-SPEED"), "qwen38-27b-optimized-speed")
        XCTAssertEqual(
            arrangement.rowID(for: "/Volumes/Models/MiMo-9B-6bit"),
            "local:/Volumes/Models/MiMo-9B-6bit"
        )
        XCTAssertNil(arrangement.rowID(for: "someone/another-model"))
        XCTAssertNil(arrangement.rowID(for: ""))
        XCTAssertNil(arrangement.rowID(for: "   "))
    }

    func testARowsOwnIDWinsOverAnotherRowsAlias() {
        let arrangement = ModelPickerArrangement(
            rows: [
                ModelPickerArrangement.Row(id: "first", aliases: ["second", "shared"]),
                ModelPickerArrangement.Row(id: "second", aliases: ["shared"]),
            ],
            hiddenModels: ["second"]
        )
        XCTAssertEqual(arrangement.hidden, ["second"])
        XCTAssertEqual(arrangement.visible, ["first"])
        XCTAssertEqual(arrangement.rowID(for: "shared"), "first", "the first row to claim an alias keeps it")
    }

    func testShowingARowClearsEveryEntryThatNamesIt() {
        let stored = ["Someone/My_Model", "custom-someone--my-model", "plain", "on-a-drive"]
        let arrangement = ModelPickerArrangement(rows: namedRows, hiddenModels: stored)
        XCTAssertEqual(arrangement.hidden, ["custom-someone--my-model", "plain"])
        XCTAssertEqual(
            arrangement.hiddenModels(showing: "custom-someone--my-model", stored: stored),
            ["plain", "on-a-drive"],
            "both names go, the other row and the absent model stay"
        )
    }

    func testTheModelInUseIsProtectedWhateverNameTheEntryUses() {
        let arrangement = ModelPickerArrangement(
            rows: namedRows,
            active: ["custom-someone--my-model"],
            hiddenModels: ["someone/my_model"]
        )
        XCTAssertTrue(arrangement.visible.contains("custom-someone--my-model"))
        XCTAssertEqual(arrangement.hidden, [])
        XCTAssertTrue(arrangement.isFlaggedHidden("custom-someone--my-model"))
        // The stale entry can still be cleared.
        XCTAssertEqual(
            arrangement.hiddenModels(showing: "custom-someone--my-model", stored: ["someone/my_model"]),
            []
        )
    }

    func testAReorderRewritesNamedEntriesAsRowIDsAndKeepsAbsentOnes() throws {
        let stored = ["MiMo-9B-6bit", "on-a-drive", "Someone/My_Model"]
        let arrangement = ModelPickerArrangement(rows: namedRows, modelOrder: stored)
        XCTAssertEqual(
            arrangement.visible,
            ["local:/Volumes/Models/MiMo-9B-6bit", "custom-someone--my-model", "qwen38-27b-optimized-speed", "plain"]
        )
        let order = try XCTUnwrap(
            arrangement.modelOrder(moving: "plain", by: -1, stored: stored)
        )
        XCTAssertEqual(
            order,
            ["local:/Volumes/Models/MiMo-9B-6bit", "custom-someone--my-model", "plain",
             "qwen38-27b-optimized-speed", "on-a-drive"]
        )
        // Read back, the new list gives the same rows in the new order.
        XCTAssertEqual(
            ModelPickerArrangement(rows: namedRows, modelOrder: order).visible,
            ["local:/Volumes/Models/MiMo-9B-6bit", "custom-someone--my-model", "plain", "qwen38-27b-optimized-speed"]
        )
    }

    /// A folder found in a model library has an id only the app knows
    /// (`local:<path>`). The app writes its path, which the command line
    /// knows too, and reads either back as the same row.
    func testARowIsWrittenByItsStoredNameAndReadBackByEitherName() throws {
        let rows = [
            ModelPickerArrangement.Row(id: "alpha"),
            ModelPickerArrangement.Row(
                id: "local:/Models/Folder-Build",
                aliases: ["Folder-Build"],
                storedName: "/Models/Folder-Build"
            ),
            ModelPickerArrangement.Row(id: "bravo", storedName: "   "),
        ]
        let arrangement = ModelPickerArrangement(rows: rows)
        XCTAssertEqual(arrangement.storedName(for: "local:/Models/Folder-Build"), "/Models/Folder-Build")
        XCTAssertEqual(arrangement.storedName(for: "alpha"), "alpha")
        XCTAssertEqual(arrangement.storedName(for: "bravo"), "bravo", "a blank stored name falls back to the id")

        // Hidden: the path is what is written.
        let hidden = try XCTUnwrap(arrangement.hiddenModels(hiding: "local:/Models/Folder-Build", stored: []))
        XCTAssertEqual(hidden, ["/Models/Folder-Build"])
        // Read back under any of its names, it is the same hidden row.
        for entry in ["/Models/Folder-Build", "local:/Models/Folder-Build", "Folder-Build"] {
            let read = ModelPickerArrangement(rows: rows, hiddenModels: [entry])
            XCTAssertEqual(read.hidden, ["local:/Models/Folder-Build"], entry)
            XCTAssertEqual(read.hiddenModels(showing: "local:/Models/Folder-Build", stored: [entry]), [], entry)
        }

        // Reordered: the same name is written in the order.
        let order = try XCTUnwrap(arrangement.modelOrder(moving: "local:/Models/Folder-Build", by: -1, stored: []))
        XCTAssertEqual(order, ["/Models/Folder-Build", "alpha", "bravo"])
        XCTAssertEqual(
            ModelPickerArrangement(rows: rows, modelOrder: order).visible,
            ["local:/Models/Folder-Build", "alpha", "bravo"]
        )
    }

    func testTheModelInUseCanBeReorderedLikeAnyOtherRow() {
        let arrangement = ModelPickerArrangement(catalog: catalog, active: ["charlie"])
        XCTAssertEqual(
            arrangement.modelOrder(moving: "charlie", by: -1, stored: []),
            ["alpha", "charlie", "bravo", "delta"]
        )
    }
}
