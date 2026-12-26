import Combine
import XCTest

@testable import MTPLXAppCore

/// The Settings draft lives above the tab. These tests drive the store the
/// way the tab does - `adoptIfUnedited` on every appearance and on every
/// persisted-configuration change, `reset` after a save or a revert - with
/// the tab itself modelled as a throwaway object that is destroyed and
/// recreated between appearances, exactly as the dashboard does.
@MainActor
final class SettingsDraftStoreTests: XCTestCase {
    /// Stand-in for the tab view: it has no state of its own any more,
    /// only a reference to the shared store, and it syncs on appearance.
    @MainActor
    private struct TabScoped {
        let drafts: SettingsDraftStore

        func appear(with persisted: MTPLXAppConfiguration) {
            drafts.adoptIfUnedited(persisted)
        }
    }

    private func persisted() -> MTPLXAppConfiguration {
        MTPLXAppConfiguration(model: "/models/qwen", profile: "sustained", host: "127.0.0.1", port: 8000)
    }

    func testEditedFieldSurvivesTheTabBeingDestroyedAndRecreated() {
        let drafts = SettingsDraftStore()
        let saved = persisted()
        var tab: TabScoped? = TabScoped(drafts: drafts)
        tab?.appear(with: saved)
        XCTAssertEqual(drafts.draft, saved, "first appearance seeds the draft from the saved configuration")
        XCTAssertFalse(drafts.hasUnsavedChanges)

        drafts.draft.port = 9001
        drafts.draft.host = "0.0.0.0"
        XCTAssertTrue(drafts.hasUnsavedChanges)

        // The user looks at another tab: the Settings tab is torn down...
        tab = nil
        // ...and rebuilt when they come back.
        tab = TabScoped(drafts: drafts)
        tab?.appear(with: saved)

        XCTAssertEqual(drafts.draft.port, 9001, "the pending edit is still on screen")
        XCTAssertEqual(drafts.draft.host, "0.0.0.0")
        XCTAssertTrue(drafts.hasUnsavedChanges, "and it still reads as unsaved")
        XCTAssertEqual(drafts.lastSynced, saved, "while the saved values are remembered for Revert")
    }

    /// A value set again announces a change all the same: the page was built
    /// twice at every opening.
    func testOpeningThePageAgainAnnouncesNoChange() {
        let drafts = SettingsDraftStore()
        TabScoped(drafts: drafts).appear(with: persisted())
        var announced = 0
        let watching = drafts.objectWillChange.sink { announced += 1 }
        defer { watching.cancel() }

        TabScoped(drafts: drafts).appear(with: persisted())
        drafts.syncNonDraftedFields(from: persisted())

        XCTAssertEqual(announced, 0)
        XCTAssertEqual(drafts.lastSynced, persisted())
    }

    func testUneditedDraftFollowsAConfigurationChangedElsewhere() {
        let drafts = SettingsDraftStore()
        let first = persisted()
        TabScoped(drafts: drafts).appear(with: first)

        var moved = first
        moved.port = 8001 // a port fallback persisted from the launch path
        drafts.adoptIfUnedited(moved)

        XCTAssertEqual(drafts.draft, moved)
        XCTAssertFalse(drafts.hasUnsavedChanges)
    }

    func testPendingEditsAreKeptOverAnExternalChangeUntilSavedOrReverted() {
        let drafts = SettingsDraftStore()
        let first = persisted()
        TabScoped(drafts: drafts).appear(with: first)
        drafts.draft.contextWindow = 32_768

        var moved = first
        moved.port = 8001
        drafts.adoptIfUnedited(moved)

        XCTAssertEqual(drafts.draft.contextWindow, 32_768, "the user's edit is not thrown away")
        XCTAssertEqual(drafts.draft.port, 8000, "the draft is left as the user sees it")
        XCTAssertTrue(drafts.hasUnsavedChanges)

        drafts.reset(to: moved)
        XCTAssertEqual(drafts.draft, moved)
        XCTAssertFalse(drafts.hasUnsavedChanges)
    }

    func testResetAfterSaveAlignsBothHalvesAndClearsUnsaved() {
        let drafts = SettingsDraftStore()
        TabScoped(drafts: drafts).appear(with: persisted())
        drafts.draft.memoryLimitGB = 64
        XCTAssertTrue(drafts.hasUnsavedChanges)

        let savedNow = drafts.draft
        drafts.reset(to: savedNow)

        XCTAssertEqual(drafts.draft, savedNow)
        XCTAssertEqual(drafts.lastSynced, savedNow)
        XCTAssertFalse(drafts.hasUnsavedChanges)
        // A later appearance with the same saved values changes nothing.
        TabScoped(drafts: drafts).appear(with: savedNow)
        XCTAssertEqual(drafts.draft.memoryLimitGB, 64)
        XCTAssertFalse(drafts.hasUnsavedChanges)
    }

    func testImmediateFanModeCommitNeverMarksDraftDirtyAndPreservesOtherEdits() {
        let drafts = SettingsDraftStore()
        let initial = persisted()
        TabScoped(drafts: drafts).appear(with: initial)

        drafts.commitImmediateFanMode(.max)
        XCTAssertEqual(drafts.draft.fanMode, "max")
        XCTAssertTrue(drafts.draft.pinFansAtMaxOnStart)
        XCTAssertEqual(drafts.lastSynced.fanMode, "max")
        XCTAssertTrue(drafts.lastSynced.pinFansAtMaxOnStart)
        XCTAssertFalse(drafts.hasUnsavedChanges)

        // An unrelated edit in Settings remains dirty when Fan Mode changes.
        drafts.draft.memoryLimitGB = 96
        XCTAssertTrue(drafts.hasUnsavedChanges)
        drafts.commitImmediateFanMode(.smart)
        XCTAssertEqual(drafts.draft.memoryLimitGB, 96)
        XCTAssertEqual(drafts.draft.fanMode, "smart")
        XCTAssertFalse(drafts.draft.pinFansAtMaxOnStart)
        XCTAssertTrue(drafts.hasUnsavedChanges)
    }

    func testMergedForSavePreservesExternalFanModeReasoningAndModelPickOverStaleDraft() {
        let drafts = SettingsDraftStore()
        let initial = persisted()
        TabScoped(drafts: drafts).appear(with: initial)

        // User edits a Settings-only field without saving yet.
        drafts.draft.port = 9002
        XCTAssertTrue(drafts.hasUnsavedChanges)

        // Elsewhere in the app, the user selects Max fans, switches to Inkling,
        // and sets reasoning/effort via Model Controls.
        var external = initial
        external.fanMode = "max"
        external.pinFansAtMaxOnStart = true
        external.model = "inkling2-mini-optimized-speed"
        external.liveSettingsModelFamily = "inkling2"
        external.reasoning = "off"
        external.reasoningEffort = "low"

        drafts.syncNonDraftedFields(from: external)
        XCTAssertEqual(drafts.draft.port, 9002, "pending Settings edit stays intact")
        XCTAssertEqual(drafts.draft.fanMode, "max")
        XCTAssertEqual(drafts.draft.reasoning, "off")
        XCTAssertEqual(drafts.draft.reasoningEffort, "low")

        let merged = drafts.mergedForSave(against: external)
        XCTAssertEqual(merged.port, 9002)
        XCTAssertEqual(merged.fanMode, "max")
        XCTAssertTrue(merged.pinFansAtMaxOnStart)
        XCTAssertEqual(merged.model, "inkling2-mini-optimized-speed")
        XCTAssertEqual(merged.liveSettingsModelFamily, "inkling2")
        XCTAssertEqual(merged.reasoning, "off")
        XCTAssertEqual(merged.reasoningEffort, "low")

        // Explicit edits to the Model field inside Settings still win over external.model.
        drafts.draft.model = "/models/custom-override"
        let mergedManualModel = drafts.mergedForSave(against: external)
        XCTAssertEqual(mergedManualModel.model, "/models/custom-override")
    }

    /// Adaptive depth is edited on the Settings page (Advanced Settings)
    /// and from the Model controls popover. An edit made on the page must
    /// reach Save; it was once overwritten with the saved value.
    func testAnAdaptiveDepthEditOnTheSettingsPageSurvivesSyncAndSave() {
        let drafts = SettingsDraftStore()
        let initial = persisted()
        TabScoped(drafts: drafts).appear(with: initial)
        XCTAssertNil(drafts.draft.adaptiveDepth)

        drafts.draft.setModelControlsMode(.advanced)
        drafts.draft.adaptiveDepth = true
        XCTAssertTrue(drafts.hasUnsavedChanges)

        // The persisted configuration is re-read while the edit is pending.
        drafts.syncNonDraftedFields(from: initial)
        XCTAssertEqual(drafts.draft.adaptiveDepth, true, "the pending edit is kept")
        XCTAssertEqual(drafts.draft.modelControlsMode, "advanced")
        XCTAssertTrue(drafts.hasUnsavedChanges)

        let merged = drafts.mergedForSave(against: initial)
        XCTAssertEqual(merged.adaptiveDepth, true)
        XCTAssertEqual(merged.modelControlsMode, "advanced")
        XCTAssertEqual(merged.effectiveAdaptiveDepth, true)
    }

    /// The popover's switch saves at once. A later Save of an unrelated
    /// pending edit must not put the switch back.
    func testAnAdaptiveDepthChangeFromThePopoverIsNotRevertedByALaterSave() {
        let drafts = SettingsDraftStore()
        let initial = persisted()
        TabScoped(drafts: drafts).appear(with: initial)
        drafts.draft.port = 9002

        var external = initial
        external.setAdaptiveDepthOverride(false)
        XCTAssertEqual(external.modelControlsMode, "advanced")

        // Settings was not on screen, so nothing synced before Save.
        let unsynced = drafts.mergedForSave(against: external)
        XCTAssertEqual(unsynced.adaptiveDepth, false)
        XCTAssertEqual(unsynced.modelControlsMode, "advanced")
        XCTAssertEqual(unsynced.port, 9002)

        // Settings on screen: the draft follows, and only the port stays pending.
        drafts.syncNonDraftedFields(from: external)
        XCTAssertEqual(drafts.draft.adaptiveDepth, false)
        XCTAssertEqual(drafts.draft.modelControlsMode, "advanced")
        XCTAssertEqual(drafts.lastSynced.adaptiveDepth, false)
        XCTAssertEqual(drafts.draft.port, 9002)
        var onlyPort = drafts.lastSynced
        onlyPort.port = 9002
        XCTAssertEqual(drafts.draft, onlyPort)
    }

    /// Thrown in Simple mode, the popover's switch puts the stored overrides
    /// back on the engine's choice. The draft follows: a stored KV width
    /// left in it came back, in force, at the next Save.
    func testOverridesTheDepthSwitchPutBackAreNotBroughtBackByALaterSave() {
        let drafts = SettingsDraftStore()
        var initial = persisted()
        initial.pagedKVQuantization = "q4"
        initial.draftDepth = 2
        initial.modelControlsMode = "simple"
        TabScoped(drafts: drafts).appear(with: initial)
        drafts.draft.port = 9002

        var external = initial
        external.setAdaptiveDepthOverride(true)
        XCTAssertEqual(external.pagedKVQuantization, "off")

        // Settings was not on screen, so nothing synced before Save.
        let unsynced = drafts.mergedForSave(against: external)
        XCTAssertEqual(unsynced.modelControlsMode, "advanced")
        XCTAssertEqual(unsynced.pagedKVQuantization, "off")
        XCTAssertNil(unsynced.draftDepth)
        XCTAssertEqual(unsynced.profile, "auto")
        XCTAssertEqual(unsynced.adaptiveDepth, true)
        XCTAssertEqual(unsynced.advancedOverrideCount, 1)
        XCTAssertEqual(unsynced.port, 9002)

        // Settings on screen: the draft follows, and only the port stays pending.
        drafts.syncNonDraftedFields(from: external)
        var onlyPort = drafts.lastSynced
        onlyPort.port = 9002
        XCTAssertEqual(drafts.draft, onlyPort)
        XCTAssertEqual(drafts.lastSynced.pagedKVQuantization, "off")
    }

    /// A width the user is editing on the page is theirs to save.
    func testAPendingOverrideEditWinsOverTheDepthSwitchPuttingItBack() {
        let drafts = SettingsDraftStore()
        var initial = persisted()
        initial.modelControlsMode = "simple"
        TabScoped(drafts: drafts).appear(with: initial)
        drafts.draft.pagedKVQuantization = "q8"

        var external = initial
        external.setAdaptiveDepthOverride(false)
        drafts.syncNonDraftedFields(from: external)

        XCTAssertEqual(drafts.draft.pagedKVQuantization, "q8")
        let merged = drafts.mergedForSave(against: external)
        XCTAssertEqual(merged.pagedKVQuantization, "q8")
        XCTAssertEqual(merged.adaptiveDepth, false)
        XCTAssertEqual(merged.modelControlsMode, "advanced")
    }

    /// A model switch across families puts drafting back on and takes a
    /// stored Speculation Off with it. The draft follows: the Off left in
    /// it was saved back under a page that read Auto.
    func testASpeculationOffClearedByAModelSwitchIsNotBroughtBackByALaterSave() {
        let drafts = SettingsDraftStore()
        var initial = persisted()
        initial.modelControlsMode = "advanced"
        initial.selectSpeculation(.off)
        TabScoped(drafts: drafts).appear(with: initial)
        drafts.draft.port = 9002

        // What the model picker saves when the family changes.
        var external = initial
        external.selectSpeculation(.auto)

        let merged = drafts.mergedForSave(against: external)
        XCTAssertEqual(merged.speculationMode, "auto")
        XCTAssertEqual(merged.effectiveSpeculationMode, .auto)
        XCTAssertEqual(merged.speculationSelection, .auto)
        XCTAssertEqual(merged.port, 9002)
    }

    /// Both changed: the edit the user has pending on the page wins.
    func testAPendingAdaptiveDepthEditWinsOverAChangeMadeElsewhere() {
        let drafts = SettingsDraftStore()
        let initial = persisted()
        TabScoped(drafts: drafts).appear(with: initial)
        drafts.draft.setModelControlsMode(.advanced)
        drafts.draft.adaptiveDepth = true

        var external = initial
        external.setAdaptiveDepthOverride(false)
        drafts.syncNonDraftedFields(from: external)
        XCTAssertEqual(drafts.draft.adaptiveDepth, true)
        XCTAssertEqual(drafts.mergedForSave(against: external).adaptiveDepth, true)
    }

    /// Switching model family saves per-family reasoning effort immediately.
    /// An unsaved edit on Settings must not overwrite `reasoningEffortByFamily`.
    func testUnsavedDraftDoesNotOverwriteReasoningEffortByFamilyAfterFamilySwitch() {
        let drafts = SettingsDraftStore()
        var initial = persisted()
        initial.liveSettingsModelFamily = "qwen4"
        initial.reasoningEffort = "xhigh"
        initial.reasoningEffortByFamily = ["qwen4": "xhigh"]
        TabScoped(drafts: drafts).appear(with: initial)

        // User edits an unrelated Settings field without saving yet.
        drafts.draft.port = 9003
        XCTAssertTrue(drafts.hasUnsavedChanges)

        // Top-bar picker switches Qwen 4 (xhigh) -> Qwen 3.6 (medium), updating per-family map.
        var external = initial
        external.liveSettingsModelFamily = "qwen36"
        external.reasoningEffort = "medium"
        external.reasoningEffortByFamily = ["qwen4": "xhigh", "qwen36": "medium"]

        // Even before syncNonDraftedFields runs, Save preserves external per-family effort.
        let unsyncedMerged = drafts.mergedForSave(against: external)
        XCTAssertEqual(unsyncedMerged.port, 9003)
        XCTAssertEqual(unsyncedMerged.liveSettingsModelFamily, "qwen36")
        XCTAssertEqual(unsyncedMerged.reasoningEffort, "medium")
        XCTAssertEqual(unsyncedMerged.reasoningEffortByFamily, ["qwen4": "xhigh", "qwen36": "medium"])

        // After syncNonDraftedFields, draft tracks external map while keeping pending port edit.
        drafts.syncNonDraftedFields(from: external)
        XCTAssertEqual(drafts.draft.reasoningEffortByFamily, ["qwen4": "xhigh", "qwen36": "medium"])
        XCTAssertEqual(drafts.lastSynced.reasoningEffortByFamily, ["qwen4": "xhigh", "qwen36": "medium"])
        XCTAssertEqual(drafts.draft.port, 9003)
        XCTAssertTrue(drafts.hasUnsavedChanges)

        // Also ensure a deleted/cleared family entry in external is not resurrected from stale draft.
        var cleared = external
        cleared.reasoningEffortByFamily = ["qwen36": "medium"]
        let clearedMerged = drafts.mergedForSave(against: cleared)
        XCTAssertEqual(clearedMerged.reasoningEffortByFamily, ["qwen36": "medium"])
    }
}
