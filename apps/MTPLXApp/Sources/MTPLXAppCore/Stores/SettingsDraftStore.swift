import Foundation

public extension DaemonState {
    /// Once Stop begins, edits belong to the next launch.
    var modelControlsRequireRestart: Bool {
        switch self {
        case .stopped, .stopping, .crashed: return false
        case .starting, .warming, .running, .degraded: return true
        }
    }
}

/// The Settings tab's editing session: the working copy of the persisted
/// configuration, the configuration it was last synced to, and the state
/// of a save in flight.
///
/// It lives above the tab (owned for the app's lifetime and handed down
/// through the environment) because the dashboard rebuilds the Settings
/// tab every time it is selected. When this was the tab's own `@State`,
/// switching to another tab and back silently threw away every pending
/// edit and showed the saved values again, which read as "the app failed
/// to save".
@MainActor
public final class SettingsDraftStore: ObservableObject {
    /// The values the controls edit. Committed by Save, discarded by Revert.
    @Published public var draft: MTPLXAppConfiguration
    /// The persisted configuration the draft was last aligned with. The
    /// difference between the two is exactly the user's pending edits.
    @Published public var lastSynced: MTPLXAppConfiguration
    /// A save/apply is running; the buttons show progress and stay
    /// disabled even if the user leaves and comes back mid-apply.
    @Published public var isApplying = false
    /// The last save's failure, shown until the next save attempt.
    @Published public var lastSaveError: String?

    public init(configuration: MTPLXAppConfiguration = MTPLXAppConfiguration()) {
        draft = configuration
        lastSynced = configuration
    }

    /// True while the draft carries edits the user has not saved.
    public var hasUnsavedChanges: Bool {
        draft != lastSynced
    }

    /// Align the draft with `configuration`, dropping any pending edits.
    /// Used after a successful save (with the saved values) and by Revert.
    public func reset(to configuration: MTPLXAppConfiguration) {
        draft = configuration
        lastSynced = configuration
    }

    /// Take a configuration that changed outside the tab (a port fallback,
    /// a model pick, another session's save) unless the user has pending
    /// edits, which are kept until they save or revert. Called whenever
    /// the tab appears and whenever the persisted configuration changes
    /// while it is visible.
    public func adoptIfUnedited(_ configuration: MTPLXAppConfiguration) {
        if draft == configuration {
            // Every opening of the page comes by here: a value set again would
            // announce a change and build the whole page a second time.
            if lastSynced != configuration { lastSynced = configuration }
        } else if draft == lastSynced {
            draft = configuration
            lastSynced = configuration
        }
    }

    /// Commit an immediate-apply Fan Mode selection into both halves of the
    /// draft store so choosing a fan mode never marks Settings dirty or
    /// conflicts with pending edits in other sections.
    public func commitImmediateFanMode(_ mode: MTPLXFanMode) {
        let canonical = mode.rawValue
        let pinned = mode == .max
        if draft.fanMode != canonical || draft.pinFansAtMaxOnStart != pinned {
            var nextDraft = draft
            nextDraft.fanMode = canonical
            nextDraft.pinFansAtMaxOnStart = pinned
            draft = nextDraft
        }
        if lastSynced.fanMode != canonical || lastSynced.pinFansAtMaxOnStart != pinned {
            var nextSynced = lastSynced
            nextSynced.fanMode = canonical
            nextSynced.pinFansAtMaxOnStart = pinned
            lastSynced = nextSynced
        }
    }

    /// Both dials must update the launch configuration before Play can run.
    /// Save only this field, leaving unrelated Settings edits in the draft.
    @discardableResult
    public func saveComputeModeIfStopped(_ mode: MTPLXComputeMode, backend: MTPLXBackendStore) -> Bool {
        guard !backend.daemonState.modelControlsRequireRestart else { return false }
        var next = backend.configuration
        next.computeMode = mode.rawValue
        do {
            try backend.saveSettings(next)
            commitImmediateComputeMode(mode)
        } catch {
            lastSaveError = tr("Apply failed: %@", String(describing: error))
        }
        return true
    }

    /// Commit a compute mode applied outside the Settings page (the Live
    /// tab's "Switch to Default") into both halves of the draft store, so
    /// Settings shows the live mode without a false unsaved state and
    /// without reverting unrelated pending edits.
    public func commitImmediateComputeMode(_ mode: MTPLXComputeMode) {
        let canonical = mode.rawValue
        if draft.computeMode != canonical {
            var nextDraft = draft
            nextDraft.computeMode = canonical
            draft = nextDraft
        }
        if lastSynced.computeMode != canonical {
            var nextSynced = lastSynced
            nextSynced.computeMode = canonical
            lastSynced = nextSynced
        }
    }

    /// Synchronize fields that are not edited via the Settings tab's draft/save
    /// bar (immediate-apply controls like Fan Mode & Scheduling Mode, live
    /// inference/reasoning settings from Model Controls, and app metadata) into
    /// both `draft` and `lastSynced`. That way a pending edit to e.g. memory
    /// limit or port never reverts a newer Fan Mode, reasoning choice, or
    /// custom-model list when Save is pressed.
    public func syncNonDraftedFields(from persisted: MTPLXAppConfiguration) {
        let nextDraft = Self.adoptingSharedFields(
            from: persisted,
            into: Self.copyingNonDraftedFields(from: persisted, into: draft),
            baseline: lastSynced
        )
        let nextSynced = Self.adoptingSharedFields(
            from: persisted,
            into: Self.copyingNonDraftedFields(from: persisted, into: lastSynced),
            baseline: lastSynced
        )
        if nextDraft != draft {
            draft = nextDraft
        }
        if nextSynced != lastSynced {
            lastSynced = nextSynced
        }
    }

    /// Produce the configuration to compare/save against `persisted`: starts
    /// from `draft`, refreshes all non-drafted/immediate fields from
    /// `persisted`, and keeps `persisted.model` if the user did not edit the
    /// Model text field in Settings (e.g. they switched models in the top-bar
    /// model picker while another Settings section had an unsaved edit).
    public func mergedForSave(against persisted: MTPLXAppConfiguration) -> MTPLXAppConfiguration {
        var merged = Self.adoptingSharedFields(
            from: persisted,
            into: Self.copyingNonDraftedFields(from: persisted, into: draft),
            baseline: lastSynced
        )
        if draft.model == lastSynced.model {
            merged.model = persisted.model
        }
        return merged
    }

    /// Fields that are edited on the Settings page and can also change
    /// outside it. The Model controls popover's adaptive depth switch sets
    /// the override and puts the page in Advanced mode; coming from Simple
    /// it also puts the other stored overrides back on the engine's
    /// choice. A model switch across families puts drafting back on, and
    /// a stored Speculation Off with it. A change made outside is taken
    /// unless the user has a pending edit to that same field, which wins.
    /// (When these were copied over the draft unconditionally, an edit made
    /// on the Settings page was dropped at Save. An override left out of
    /// this list comes back from the draft at the next Save.)
    private static func adoptingSharedFields(
        from persisted: MTPLXAppConfiguration,
        into target: MTPLXAppConfiguration,
        baseline: MTPLXAppConfiguration
    ) -> MTPLXAppConfiguration {
        var result = target
        func adopt<Value: Equatable>(_ field: WritableKeyPath<MTPLXAppConfiguration, Value>) {
            if target[keyPath: field] == baseline[keyPath: field] {
                result[keyPath: field] = persisted[keyPath: field]
            }
        }
        adopt(\.computeMode)
        adopt(\.modelControlsMode)
        adopt(\.generationMode)
        adopt(\.loadMTP)
        adopt(\.speculationMode)
        adopt(\.draftDepth)
        adopt(\.adaptiveDepth)
        adopt(\.attentionQuant)
        adopt(\.pagedKVQuantization)
        adopt(\.ngramPrewarm)
        adopt(\.profile)
        return result
    }

    private static func copyingNonDraftedFields(
        from source: MTPLXAppConfiguration,
        into target: MTPLXAppConfiguration
    ) -> MTPLXAppConfiguration {
        var result = target
        let fanMode = MTPLXFanMode.normalized(source.fanMode)
        result.fanMode = fanMode.rawValue
        result.pinFansAtMaxOnStart = fanMode == .max
        result.schedulingPreset = source.schedulingPreset
        result.schedulerMode = source.schedulerMode
        result.batchingPreset = source.batchingPreset
        result.temperature = source.temperature
        result.topP = source.topP
        result.topK = source.topK
        result.presencePenalty = source.presencePenalty
        result.reasoning = source.reasoning
        result.reasoningEffort = source.reasoningEffort
        result.reasoningEffortByFamily = source.reasoningEffortByFamily
        result.controlClientSettings = source.controlClientSettings
        result.liveSettingsModelFamily = source.liveSettingsModelFamily
        result.prefillChunkTokens = source.prefillChunkTokens
        result.performanceLock = source.performanceLock
        result.hermesAutoApprove = source.hermesAutoApprove
        result.lastLaunchTarget = source.lastLaunchTarget
        result.lastHermesProfile = source.lastHermesProfile
        result.lastHermesSessionID = source.lastHermesSessionID
        result.lastHermesSessionTitle = source.lastHermesSessionTitle
        result.onboardingCompletedAt = source.onboardingCompletedAt
        result.languagePromptCompletedAt = source.languagePromptCompletedAt
        result.successfulModelLoads = max(target.successfulModelLoads, source.successfulModelLoads)
        result.starPromptCompletedAt = target.starPromptCompletedAt ?? source.starPromptCompletedAt
        result.lastTunedDepth = source.lastTunedDepth
        result.lastTunedAt = source.lastTunedAt
        result.tunedControlRecord = source.tunedControlRecord
        result.tunedControlRecordsByModel = source.tunedControlRecordsByModel
        result.customModels = source.customModels
        // The model menu saves hiding and ordering the moment they change.
        result.hiddenModels = source.hiddenModels
        result.modelOrder = source.modelOrder
        result.huggingFaceHandle = source.huggingFaceHandle
        return result
    }
}
