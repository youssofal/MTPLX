import SwiftUI
import AppKit
import MTPLXAppCore

// MARK: - InferenceParamsOverlay
//
// Sibling to `LaunchOverlay` - same one-step reveal (border, header and
// rows together, `Motion.overlayEnter`), same outside-tap dismiss. Lets
// the user tune the inference knobs they care about most without leaving
// the dashboard:
//
//   - Compute mode Default|S-Mode  (the dial, first; restart required)
//   - Performance Mode             (re-opens SSE stream, no restart)
//   - Temperature                  (live mutable, no restart)
//   - Top P                        (live mutable, no restart)
//   - Top K                        (live mutable, no restart)
//   - Reasoning Auto|On|Off        (live mutable, no restart)
//   - Cooling tier                 (live mutable, no restart)
//   - MTP heads (depth)            (live mutable, no restart)
//   - Prefill batch step size      (live mutable, applies to next request)
//   - Context window               (restart required, applies on next launch)
//
// Sampling/depth/reasoning/prefill controls commit on release: live
// settings update for the current daemon, plus a single persisted
// settings write so the value sticks across relaunches. Each commit sends
// only the field its control owns. A full snapshot of the panel once rode
// every commit, so toggling Adaptive depth wrote the panel's displayed
// reasoning effort over the saved one. While a slider is
// dragged its row (`DraftSlider`) holds the value itself, so a step
// redraws that row only, and neither the engine nor a settings refresh
// can move the thumb under the cursor. The compute-mode dial and the
// context-window slider commit through the Apply bar because they need a
// daemon restart, so the user can stage both at once before paying the
// warm-up cost. Performance Mode toggles
// immediately. There is no max-response-tokens control: the store clears
// `max_response_tokens` on every live commit so the daemon never truncates
// a reply - generation only stops on EOS or when the context window is
// exhausted.
//
// What the panel says is what runs. While the block drafter owns
// drafting, the MTP depth slider and the Adaptive depth control give way
// to one read-only line, `Block Drafter · M=4`.
//
// Haptics: slider step crossings fire `NSHapticFeedbackManager` ticks.
// Temperature, Top P, Top K, and Prefill use `.alignment` (a micro click);
// MTP depth (only D1/D2/D3) uses `.levelChange` so the three positions
// feel like firm detents rather than continuous tuning.
//
// Hover: nothing in the popover paints a background highlight on
// hover. The only thing that animates is the *dial itself* - the
// `Slider` track + thumb, the segmented `Picker` pill, the `Toggle`
// switch - which floats up ~1.5pt with a soft shadow underneath.
// Label and value text never move. Adjacent dials lift independently
// because each owns its own hover state. No card. No fill. No scale.

struct InferenceParamsSnapshot: Equatable, Sendable {
    let configuration: MTPLXAppConfiguration
    let configuredModelFamily: String
    let settings: MutableSettings?
    let startupControls: ModelControls?
    let healthDepth: Int?
    let healthGenerationMode: String?
    let healthContextWindow: Int?
    let dashboardContextWindow: Int?
    let currentFanMode: String?
    let fanModeApplyNotice: String?
    /// The mode in force: the engine's while it runs, the saved one
    /// otherwise. The app's accent follows it.
    let activeComputeMode: MTPLXComputeMode
    /// Cached local drafter presence (`block_drafter/` or `drafter/`).
    let hasLocalDrafter: Bool
    /// Whether update check advertised an optional block drafter.
    let hasOptionalDrafter: Bool
    /// Daemon-reported S-Mode support flag when running.
    let healthSModeSupported: Bool?
    /// A stopped, stopping or crashed engine needs no restart to apply a pick.
    let engineUp: Bool
    let cooling: CoolingTierReadout
    /// Set while the block drafter owns drafting, in Default mode or S-Mode.
    let blockDrafter: BlockDrafterReadout?

    @MainActor
    init(backend: MTPLXBackendStore, configuredModelFamily: String) {
        configuration = backend.configuration
        self.configuredModelFamily = configuredModelFamily
        settings = backend.settings
        startupControls = backend.health?.startup?.modelControls
        healthDepth = backend.health?.depth
        healthGenerationMode = backend.health?.generationMode
        healthContextWindow = backend.health?.contextWindow
        dashboardContextWindow = backend.snapshot?.contextWindow
        currentFanMode = backend.currentFanMode
        fanModeApplyNotice = backend.fanModeApplyNotice
        activeComputeMode = backend.activeComputeMode
        hasLocalDrafter = backend.configuredModelHasLocalDrafter
        hasOptionalDrafter = backend.configuredModelHasOptionalDrafter
        healthSModeSupported = backend.health?.effectiveSModeRuntime?.smodeSupported
        let state = backend.daemonState.kind
        engineUp = backend.daemonState.modelControlsRequireRestart
        cooling = CoolingTierReadout(backend: backend)
        blockDrafter = state == .running || state == .warming
            ? BlockDrafterReadout(health: backend.health, settings: backend.settings, latest: backend.latestAtRest)
            : nil
    }
}

/// SwiftUI can revisit a sibling's body whenever the chat's AppKit bridge
/// requests a display pass. Keep that cheap outer pass from rebuilding the
/// entire settings control tree unless one of its actual inputs changed.
private struct EquatableViewBuilder<Key: Equatable & Sendable, Content: View>: View, Equatable {
    nonisolated let key: Key
    let content: () -> Content

    init(key: Key, @ViewBuilder content: @escaping () -> Content) {
        self.key = key
        self.content = content
    }

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.key == rhs.key
    }

    var body: some View { content() }
}

struct InferenceParamsOverlay: View, Equatable {
    let backend: MTPLXBackendStore
    let snapshot: InferenceParamsSnapshot
    @EnvironmentObject private var themeStore: ThemeStore
    @EnvironmentObject private var settingsDrafts: SettingsDraftStore

    @Binding var presented: Bool
    private let presentedValue: Bool
    /// Opens the full Settings page. Not part of `==`: it only ever does
    /// the same thing.
    private let openAllSettings: () -> Void

    init(
        backend: MTPLXBackendStore,
        snapshot: InferenceParamsSnapshot,
        presented: Binding<Bool>,
        openAllSettings: @escaping () -> Void = {}
    ) {
        self.backend = backend
        self.snapshot = snapshot
        _presented = presented
        presentedValue = presented.wrappedValue
        self.openAllSettings = openAllSettings
    }

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.presentedValue == rhs.presentedValue && lhs.snapshot == rhs.snapshot
    }

    @State private var borderProgress: CGFloat = 0
    @State private var headerVisible: Bool = false
    @State private var rowsVisibleCount: Int = 0
    /// The sections below the first screenful (reasoning, fans, depth,
    /// prefill, context window) are built once the reveal has come to
    /// rest, or the moment a scroll begins if that comes first. The click
    /// then waits only for what it can show; building all nine sections
    /// first was most of the delay before the menu appeared.
    @State private var lowerSectionsBuilt = false
    @State private var scrollWatch: Any?
    /// The lower sections' height when last built. It holds their place
    /// until they arrive, so the scroll bar does not change length.
    @State private var lowerSectionsHeight: CGFloat = 0

    // Sampling drafts - live-mutable, applied immediately on slider
    // release.
    @State private var temperature: Double = 0.6
    @State private var topP: Double = 0.95
    @State private var topK: Int = 20
    @State private var presencePenalty: Double = 0
    @State private var depth: Int = 3
    // Adaptive depth as picked here: nil is Auto (the engine's own policy).
    @State private var adaptiveChoice: Bool?
    // An On or Off picked while Settings > Model is in Simple mode. It is
    // live on the running engine only, so it is held here, not in the
    // saved settings, and dropped when that engine goes away.
    @State private var adaptiveSessionChoice: Bool?

    // Compute mode draft - restart required (daemon `--s-mode`). Staged by
    // the dial and committed through the Apply bar.
    @State private var computeMode: MTPLXComputeMode = .lossless
    @State private var confirmModeChange = false
    /// Highlight the quiet inline notice after the user taps S-Mode on an
    /// unsupported model.
    @State private var sModeUnavailableTapped: Bool = false

    // Reasoning draft - live-mutable. "auto" lets the daemon decide per
    // turn, "on" always reasons, "off" suppresses reasoning entirely.
    // Mirrors the wire field `MutableSettings.reasoning`.
    @State private var reasoningMode: String = "auto"
    @State private var reasoningEffort: String = "auto"
    @State private var controlClientSettings = true
    @State private var clientControlError: String?
    @State private var coolingTier: MTPLXFanMode = .smart
    @State private var coolingPending = false
    @State private var coolingSpinnerVisible = false

    // Prefill draft - live-mutable per request. Commits on slider
    // release (live settings + persisted config) like temperature, so
    // there is no apply-bar warning to make the user think prefill
    // requires a restart. It doesn't.
    @State private var prefillChunk: Int = 2048
    // False while the engine chooses the chunk (nothing pinned): the slider
    // then shows the engine's default and no push carries a chunk.
    @State private var prefillChunkPinned: Bool = false

    // Context window draft - restart required (daemon `--context-window`).
    // Slider runs 4 096 … model max, snaps to 1 024-token increments.
    @State private var contextWindow: Int = 16384
    @State private var contextWindowDirty: Bool = false

    @State private var applying: Bool = false

    private struct PopoverRenderKey: Equatable, Sendable {
        let snapshot: InferenceParamsSnapshot
        let borderProgress: CGFloat
        let headerVisible: Bool
        let rowsVisibleCount: Int
        let lowerSectionsBuilt: Bool
        let temperature: Double
        let topP: Double
        let topK: Int
        let presencePenalty: Double
        let depth: Int
        let adaptiveChoice: Bool?
        let computeMode: MTPLXComputeMode
        let sModeUnavailableTapped: Bool
        let reasoningMode: String
        let reasoningEffort: String
        let controlClientSettings: Bool
        let clientControlError: String?
        let coolingTier: MTPLXFanMode
        let coolingPending: Bool
        let coolingSpinnerVisible: Bool
        let prefillChunk: Int
        let prefillChunkPinned: Bool
        let contextWindow: Int
        let contextWindowDirty: Bool
        let applying: Bool
        let reduceMotion: Bool
    }

    private let popoverWidth: CGFloat = 340
    private let cornerRadius: CGFloat = 12
    // Strip layout right→left: [LaunchButton 32pt] · 8pt · [Params
    // 32pt] · 8pt · [Refresh 32pt] · 14pt right padding. Params
    // centre = right - 14 - 32 - 8 - 16 = right - 70. Notch sits
    // 8pt from popover's right edge, so rightOffset = 70 - 8 = 62.
    private let topOffset: CGFloat = 50
    private let rightOffset: CGFloat = 62

    var body: some View {
        ZStack(alignment: .topTrailing) {
            backdrop
            if presented {
                EquatableViewBuilder(key: popoverRenderKey) {
                    popoverColumn
                        .padding(.top, topOffset)
                        .padding(.trailing, rightOffset)
                        .transition(.identity)
                }
                .equatable()
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
        .allowsHitTesting(presented)
        .onChange(of: presented) { _, isOn in
            if isOn {
                runEnterChoreography()
                Task {
                    try? await backend.refreshLiveSettingsFromDaemon(persist: true)
                }
            } else {
                if computeModeDirty, !applying, backend.daemonState.modelControlsRequireRestart {
                    confirmModeChange = true
                }
                sModeUnavailableTapped = false
                lowerSectionsBuilt = false
                runExitChoreography()
            }
        }
        .onChange(of: presented && !lowerSectionsBuilt) { _, waiting in
            watchForScroll(waiting)
        }
        .alert(applyBarMessage, isPresented: $confirmModeChange) {
            Button(tr("Apply + Restart")) { applyPendingChanges() }
            Button(tr("Revert"), role: .cancel) { computeMode = configuredComputeMode }
        }
        .onChange(of: snapshot.settings) { _, _ in
            guard presented, !applying else { return }
            seedDraftsFromCurrentState(keepingMode: computeModeDirty)
        }
        .onChange(of: snapshot.startupControls) { _, _ in
            guard presented, !applying else { return }
            seedDraftsFromCurrentState(keepingMode: computeModeDirty)
        }
        .onChange(of: snapshot.cooling) { _, cooling in
            if !coolingPending { coolingTier = cooling.tier }
        }
        .onChange(of: snapshot.engineUp) { _, up in
            // A session-only adaptive pick lived on the engine that just
            // went away.
            if !up {
                adaptiveSessionChoice = nil
                if presented, !applying, computeModeDirty {
                    settingsDrafts.saveComputeModeIfStopped(computeMode, backend: backend)
                }
            }
        }
        .task(id: coolingPending) {
            guard coolingPending, snapshot.engineUp else {
                coolingSpinnerVisible = false
                return
            }
            try? await Task.sleep(for: .milliseconds(FanModeToggle.spinnerDelayMilliseconds))
            if !Task.isCancelled && coolingPending && snapshot.engineUp {
                coolingSpinnerVisible = true
            }
        }
        // This panel is always mounted and always knows the active mode,
        // so it is where the app's accent is kept in step with it.
        .syncsSModeAccent(active: snapshot.activeComputeMode.isSMode)
    }

    private var popoverRenderKey: PopoverRenderKey {
        PopoverRenderKey(
            snapshot: snapshot,
            borderProgress: borderProgress,
            headerVisible: headerVisible,
            rowsVisibleCount: rowsVisibleCount,
            lowerSectionsBuilt: lowerSectionsBuilt,
            temperature: temperature,
            topP: topP,
            topK: topK,
            presencePenalty: presencePenalty,
            depth: depth,
            adaptiveChoice: adaptiveChoice,
            computeMode: computeMode,
            sModeUnavailableTapped: sModeUnavailableTapped,
            reasoningMode: reasoningMode,
            reasoningEffort: reasoningEffort,
            controlClientSettings: controlClientSettings,
            clientControlError: clientControlError,
            coolingTier: coolingTier,
            coolingPending: coolingPending,
            coolingSpinnerVisible: coolingSpinnerVisible,
            prefillChunk: prefillChunk,
            prefillChunkPinned: prefillChunkPinned,
            contextWindow: contextWindow,
            contextWindowDirty: contextWindowDirty,
            applying: applying,
            reduceMotion: themeStore.reduceMotionPreference
        )
    }

    // MARK: - Layers

    @ViewBuilder
    private var backdrop: some View {
        Color.clear
            .contentShape(Rectangle())
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .onTapGesture { presented = false }
            .opacity(presented ? 1 : 0)
    }

    @ViewBuilder
    private var popoverColumn: some View {
        VStack(alignment: .trailing, spacing: 0) {
            notch
            popoverSurface
                .frame(width: popoverWidth)
        }
        .frame(width: popoverWidth, alignment: .trailing)
        .overlayReveal(borderProgress, anchor: .topTrailing)
    }

    @ViewBuilder
    private var notch: some View {
        UpNotch()
            .fill(Brand.raisedSurface)
            .frame(width: 12, height: 7)
            .padding(.trailing, 8)
            .padding(.bottom, -1)
            .opacity(borderProgress > 0.3 ? 1 : 0)
    }

    @ViewBuilder
    private var popoverSurface: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Header pinned at the top so the popover always identifies
            // itself; never scrolls away.
            header
                .padding(.top, 6)
            sectionDivider(precedesRow: 1)
            // Scrollable middle: every setting section lives here so the
            // popover can stay bounded vertically. macOS supplies the
            // hover-scrollbar automatically; we don't paint a fake one.
            ScrollView(.vertical, showsIndicators: true) {
                VStack(alignment: .leading, spacing: 0) {
                    sModeSection
                    sectionDivider(precedesRow: 1)
                    connectedAppsSection
                    performanceModeRow
                    sectionDivider(precedesRow: 2)
                    samplingSection
                    if lowerSectionsBuilt {
                        VStack(alignment: .leading, spacing: 0) {
                            sectionDivider(precedesRow: 3)
                            reasoningSection
                            sectionDivider(precedesRow: 4)
                            fanModeSection
                            sectionDivider(precedesRow: 5)
                            depthSection
                            sectionDivider(precedesRow: 6)
                            prefillSection
                            sectionDivider(precedesRow: 7)
                            contextWindowSection
                        }
                        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height in
                            lowerSectionsHeight = height
                        }
                    } else {
                        Color.clear.frame(height: lowerSectionsHeight)
                    }
                }
                .padding(.bottom, 6)
            }
            .frame(maxHeight: scrollAreaMaxHeight)
            .scrollIndicators(.automatic)
            // Apply bar pinned at the bottom for the two restart-required
            // settings here, the compute mode and the context window.
            // Live-mutable sliders (temperature/topP/topK/depth/prefill)
            // commit silently on release - surfacing a "click Apply"
            // call-to-action for them would be a lie about what's actually
            // pending.
            if Self.showsApplyBar(engineUp: snapshot.engineUp, restartChoicesDirty: restartChoicesDirty) {
                applyBar
            }
            allSettingsFooter
        }
        .overlaySurface(cornerRadius: cornerRadius, borderProgress: borderProgress)
    }

    /// Cap on the inner scroll area so the whole popover stays bounded
    /// - header + apply bar live outside it. Tuned to fit comfortably
    /// inside the default app window without ever clipping at the top
    /// or covering the bottom strip.
    private let scrollAreaMaxHeight: CGFloat = 440

    // MARK: - Sections

    /// The way from the quick controls to everything else: the full
    /// Settings page, which the gear in the top bar and Cmd-, also open.
    @ViewBuilder
    private var allSettingsFooter: some View {
        Divider().overlay(Brand.separator)
        Button {
            presented = false
            openAllSettings()
        } label: {
            HStack(spacing: 8) {
                Image(systemName: "gearshape")
                    .font(.system(size: 11, weight: .semibold))
                Text(tr("All settings…"))
                    .font(.system(.callout))
                Spacer(minLength: 8)
                Text(verbatim: "⌘,")
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(Brand.typeTertiary)
            }
            .foregroundStyle(Brand.typeBody)
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(tr("All settings…"))
    }

    static func resolvedHeaderSubtitle(
        blockDrafter: BlockDrafterReadout?,
        engineUp: Bool,
        computeMode: MTPLXComputeMode,
        sModeSupported: Bool,
        supportsBlockDrafter: Bool,
        displayName: String
    ) -> String {
        if let bd = blockDrafter {
            return bd.label
        }
        if !engineUp && computeMode.isSMode && sModeSupported && supportsBlockDrafter {
            return tr("Block Drafter")
        }
        return displayName
    }

    private var headerSubtitle: String {
        Self.resolvedHeaderSubtitle(
            blockDrafter: snapshot.blockDrafter,
            engineUp: snapshot.engineUp,
            computeMode: computeMode,
            sModeSupported: sModeSupported,
            supportsBlockDrafter: expectsBlockDrafterWhenStopped,
            displayName: modelControls?.displayName ?? fallbackDisplayName
        )
    }

    @ViewBuilder
    private var header: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(tr("Model controls"))
                .font(.system(.callout, design: .rounded).weight(.semibold))
                .foregroundStyle(Brand.typeBody)
            Text(headerSubtitle)
                .font(.caption2)
                .foregroundStyle(Brand.typeTertiary)
        }
        .padding(.horizontal, 14)
        .padding(.top, 10)
        .padding(.bottom, 8)
        .opacity(headerVisible ? 1 : 0)
        .offset(y: headerVisible ? 0 : -6)
    }

    /// The compute mode, first in the panel: the dial, the word for what
    /// the staged mode gives, and one sentence on what it does. Turning it
    /// stages the mode for the Apply bar while an engine is up (the mode is
    /// fixed for the life of a daemon); with nothing running it is saved
    /// as it is picked.
    @ViewBuilder
    private var sModeSection: some View {
        let supported = sModeSupported
        let displayedMode: MTPLXComputeMode = supported ? computeMode : .lossless
        let unavailableReason = supported ? nil : tr("S-Mode isn't available for this model.")
        InferenceSection(visible: rowsVisibleCount > 0) {
            HStack(alignment: .center, spacing: 8) {
                sectionHeader(
                    tr("Compute Mode").uppercased(),
                    hint: tr("restart"),
                    hintShown: snapshot.engineUp && computeModeDirty
                )
                ChromeTagSlot(
                    text: ModelControlWording.computeModeTag(displayedMode),
                    candidates: ModelControlWording.computeModeTags,
                    tint: SModeRedDialView.tint(for: displayedMode)
                )
            }
            SModeRedDialView(
                mode: Binding(
                    get: { displayedMode },
                    set: { next in
                        guard !applying else { return }
                        guard supported || !next.isSMode else { return }
                        computeMode = next
                        settingsDrafts.saveComputeModeIfStopped(next, backend: backend)
                    }
                ),
                identifier: Self.computeModeIdentifier,
                motionEnabled: motionEnabled,
                sModeUnavailableReason: unavailableReason,
                onUnavailableTap: { sModeUnavailableTapped = true },
                isInteractive: !applying
            )
            .frame(maxWidth: .infinity)
            if let unavailableReason {
                HStack(alignment: .firstTextBaseline, spacing: 5) {
                    if sModeUnavailableTapped {
                        Image(systemName: "info.circle")
                            .font(.caption2)
                    }
                    Text(unavailableReason)
                        .font(.caption2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .foregroundStyle(sModeUnavailableTapped ? Brand.typeBody : Brand.typeSecondary)
            } else {
                StableReadoutStack(choices: MTPLXComputeMode.allCases, selection: displayedMode) { choice in
                    Text(choice.explanation)
                        .font(.caption2)
                        .foregroundStyle(Brand.typeTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    /// UI automation addresses the dial by this name; its detents are
    /// `<name>.default` and `<name>.s-mode`.
    static let computeModeIdentifier = "model-controls.compute-mode"

    /// Refines a coarse server-reported `"qwen4"` family using the live model
    /// reference or configured family so `Qwen4-35B-A3B` resolves to
    /// `"qwen4_moe"` while true dense `qwen4` trunks stay `"qwen4"`.
    static func effectiveSModeFamily(
        reportedFamily: String,
        configuredFamily: String,
        liveModelRef: String? = nil
    ) -> String {
        let normalizedReported = reportedFamily
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
        guard normalizedReported == Qwen4Family.dense else {
            return reportedFamily
        }
        if let liveModelRef,
           let hinted = Qwen4Family.family(forHint: liveModelRef)
        {
            return hinted
        }
        if configuredFamily == Qwen4Family.moe || configuredFamily == Qwen4Family.flashNext {
            return configuredFamily
        }
        return reportedFamily
    }

    static func resolveSModeSupported(
        engineUp: Bool,
        healthSModeSupported: Bool?,
        reportedFamily: String,
        configuredFamily: String,
        liveModelRef: String? = nil,
        activeComputeMode: MTPLXComputeMode = .lossless,
        blockDrafterActive: Bool = false,
        hasLocalDrafter: Bool = false,
        hasOptionalDrafter: Bool = false
    ) -> Bool {
        if engineUp, healthSModeSupported == false {
            return false
        }
        if engineUp, activeComputeMode.isSMode || blockDrafterActive {
            return true
        }
        let family = effectiveSModeFamily(
            reportedFamily: reportedFamily,
            configuredFamily: configuredFamily,
            liveModelRef: liveModelRef
        )
        return MTPLXComputeMode.isSModeSupported(
            forFamily: family,
            hasLocalDrafter: hasLocalDrafter,
            hasOptionalDrafter: hasOptionalDrafter
        )
    }

    private var sModeSupported: Bool {
        Self.resolveSModeSupported(
            engineUp: snapshot.engineUp,
            healthSModeSupported: snapshot.healthSModeSupported,
            reportedFamily: selectedModelFamily,
            configuredFamily: configuredModelFamily,
            liveModelRef: modelControls?.modelRef,
            activeComputeMode: snapshot.activeComputeMode,
            blockDrafterActive: snapshot.blockDrafter != nil,
            hasLocalDrafter: snapshot.hasLocalDrafter,
            hasOptionalDrafter: snapshot.hasOptionalDrafter
        )
    }

    private var expectsBlockDrafterWhenStopped: Bool {
        let family = Self.effectiveSModeFamily(
            reportedFamily: selectedModelFamily,
            configuredFamily: configuredModelFamily,
            liveModelRef: modelControls?.modelRef
        )
        // Nano Auto depends on the Mac. Wait for the engine to report its choice.
        switch snapshot.configuration.effectiveSpeculationMode {
        case .mtp, .off: return false
        case .auto where family == "nemochonk": return false
        default: break
        }
        return MTPLXComputeMode.isBlockDrafterSupported(
            forFamily: family,
            hasLocalDrafter: snapshot.hasLocalDrafter,
            hasOptionalDrafter: snapshot.hasOptionalDrafter
        )
    }

    private var configuredComputeMode: MTPLXComputeMode {
        guard sModeSupported else { return .lossless }
        return MTPLXComputeMode.normalized(snapshot.configuration.computeMode)
    }

    private var computeModeDirty: Bool {
        sModeSupported && computeMode != configuredComputeMode
    }

    /// True while a choice that restarts the engine is staged.
    private var restartChoicesDirty: Bool {
        computeModeDirty || contextWindowDirty
    }

    /// Only show the Apply + Restart bar while an engine is actually running;
    /// stopped-daemon changes save immediately without popping the bar in/out.
    static func showsApplyBar(engineUp: Bool, restartChoicesDirty: Bool) -> Bool {
        engineUp && restartChoicesDirty
    }

    @ViewBuilder
    private var connectedAppsSection: some View {
        InferenceSection(visible: rowsVisibleCount > 0) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(tr("Use MTPLX settings for connected apps"))
                        .font(.system(.callout))
                        .foregroundStyle(Brand.typeBody)
                    Text(tr("On: connected apps follow MTPLX reasoning and sampling. Off: their own settings apply. Ordinary API requests keep their own settings."))
                        .font(.caption2)
                        .foregroundStyle(Brand.typeTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 12)
                Toggle(tr("Use MTPLX settings for connected apps"), isOn: Binding(
                    get: { controlClientSettings },
                    set: { newValue in
                        let previous = controlClientSettings
                        controlClientSettings = newValue
                        Task {
                            do {
                                try await backend.updateLiveSettings(MutableSettings(
                                    managedClientControls: newValue ? "app" : "client"
                                ))
                                clientControlError = nil
                            } catch {
                                controlClientSettings = previous
                                clientControlError = error.localizedDescription
                            }
                        }
                    }
                ))
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlHoverLift(motionEnabled: motionEnabled)
            }
            if let clientControlError {
                Text(clientControlError).font(.caption2).foregroundStyle(Brand.warning)
            }
        }
    }

    @ViewBuilder
    private var samplingSection: some View {
        InferenceSection(visible: rowsVisibleCount > 1) {
            sectionHeader(tr("SAMPLING"))
            paramSlider(
                title: tr("Temperature"),
                value: temperature,
                range: 0...Self.temperatureMax,
                step: 0.05,
                valueText: { v in
                    Text(v, format: .number.precision(.fractionLength(2)))
                },
                hapticPattern: .alignment,
                onChange: { temperature = $0 },
                onCommit: { commitLive(MutableSettings(temperature: temperature)) }
            )
            paramSlider(
                title: tr("Top P"),
                value: topP,
                range: Self.topPMin...Self.topPMax,
                step: 0.05,
                valueText: { v in
                    Text(v, format: .number.precision(.fractionLength(2)))
                },
                hapticPattern: .alignment,
                onChange: { topP = $0 },
                onCommit: { commitLive(MutableSettings(topP: topP)) }
            )
            // Top K uses 0…200 step 5 so the tick density on the
            // slider matches Temperature (40 ticks). With step 1 over
            // 0…1000 the filled portion fused into a solid white bar.
            // 200 covers every practical Top K value: 0 (off), the
            // 20–50 coding band, 100/200 for creative sampling.
            // Values above 200 are rare and clamped on slider entry.
            paramSlider(
                title: tr("Top K"),
                value: Double(topK),
                range: 0...Double(Self.topKMax),
                step: 5,
                valueText: { v in
                    Text(Int(v.rounded()), format: .number)
                },
                hapticPattern: .alignment,
                onChange: { topK = Int($0.rounded()) },
                onCommit: { commitLive(MutableSettings(topK: topK)) }
            )
            paramSlider(
                title: tr("Presence Penalty"),
                value: presencePenalty,
                range: 0...Self.presencePenaltyMax,
                step: 0.05,
                valueText: { v in
                    Text(v, format: .number.precision(.fractionLength(2)))
                },
                hapticPattern: .alignment,
                onChange: { presencePenalty = $0 },
                onCommit: { commitLive(MutableSettings(presencePenalty: presencePenalty)) }
            )
            Text(tr("Discourages reusing tokens the reply already contains. 0 is exact and best for coding; try 0.5–1.5 for creative or repetitive output."))
                .font(.caption2)
                .foregroundStyle(Brand.typeTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder
    private var reasoningSection: some View {
        InferenceSection(visible: rowsVisibleCount > 2) {
            sectionHeader(tr("REASONING"))
            Picker(tr("Reasoning"), selection: Binding(
                get: { reasoningMode },
                set: { mode in
                    guard reasoningSupported else { return }
                    reasoningMode = mode
                    commitReasoningMode()
                }
            )) {
                Text(tr("Auto")).tag("auto")
                Text(tr("On")).tag("on")
                Text(tr("Off")).tag("off")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .controlHoverLift(motionEnabled: motionEnabled)
            .disabled(!reasoningSupported)
            if reasoningEffortSupported && reasoningMode != "off" {
                Picker(tr("Reasoning effort"), selection: Binding(
                    get: { reasoningEffort },
                    set: { effort in
                        reasoningEffort = normalizedReasoningEffort(effort)
                        commitLive(MutableSettings(reasoningEffort: reasoningEffort))
                    }
                )) {
                    ForEach(reasoningEffortDisplayLevels, id: \.self) { effort in
                        Text(effort.capitalized).tag(effort)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlHoverLift(motionEnabled: motionEnabled)
            }
            Text(reasoningStatusCopy)
                .font(.caption2)
                .foregroundStyle(reasoningSupported ? Brand.typeTertiary : Brand.warning)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// The cooling tiers (`Default | Smart | Max`), the same control
    /// Settings > Cooling draws. All tiers change live.
    @ViewBuilder
    private var fanModeSection: some View {
        InferenceSection(visible: rowsVisibleCount > 3) {
            HStack(alignment: .center, spacing: 8) {
                sectionHeader(tr("FAN MODE"))
                ZStack {
                    if coolingSpinnerVisible {
                        ProgressView()
                            .controlSize(.small)
                            .scaleEffect(0.68)
                    }
                }
                .frame(width: 14, height: 14)
            }
            FanModeToggle(
                activeMode: coolingTier,
                pending: coolingPending,
                fillsWidth: true,
                onSelect: commitCoolingTier
            )
            StableReadoutStack(choices: FanModeToggle.offeredTiers, selection: coolingTier) { tier in
                Text(tier.help)
                    .font(.caption2)
                    .foregroundStyle(Brand.typeTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let note = FanModeToggle.fanlessNote {
                Text(note)
                    .font(.caption2)
                    .foregroundStyle(Brand.typeTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            // Saved but not applied live: say so instead of reading as verified.
            if let notice = snapshot.fanModeApplyNotice {
                Text(notice)
                    .font(.caption2)
                    .foregroundStyle(Brand.warning)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    /// Per-model speculative-depth descriptor reported by the daemon
    /// (`draft_control` / `depth_max`). Lets the slider adapt to the
    /// loaded model - Qwen/Step "MTP off + D1-D3", Gemma "Draft block"
    /// 2-8 - instead of being hardcoded to Qwen's D1-D3.
    private var configuredModelFamily: String {
        snapshot.configuredModelFamily
    }
    /// Python's `/v1/mtplx/settings` emits `"qwen4"` while Swift's catalog tags
    /// Qwen 4 35B-A3B as `"qwen4_moe"`. Both share the released Qwen 4 contract
    /// (sampler, reasoning effort levels, depth bounds).
    static func familiesCompatible(_ lhs: String?, _ rhs: String) -> Bool {
        guard let lhs else { return false }
        if lhs == rhs { return true }
        return Qwen4Family.isReleased(lhs) && Qwen4Family.isReleased(rhs)
    }

    private var compatibleSettings: MutableSettings? {
        guard let settings = snapshot.settings else { return nil }
        let settingsFamily = settings.modelControls?.modelFamily ?? settings.modelFamily
        guard let settingsFamily else {
            return MTPLXModelOption.supportsTune(family: configuredModelFamily) ? settings : nil
        }
        return Self.familiesCompatible(settingsFamily, configuredModelFamily) ? settings : nil
    }
    private var compatibleStartupControls: ModelControls? {
        guard let controls = snapshot.startupControls else { return nil }
        if let modelRef = controls.modelRef {
            return MTPLXModelOption.modelsMatch(modelRef, snapshot.configuration.model)
                ? controls
                : nil
        }
        return Self.familiesCompatible(controls.modelFamily, configuredModelFamily) ? controls : nil
    }
    private var modelControls: ModelControls? {
        compatibleSettings?.modelControls ?? compatibleStartupControls
    }
    private var draftControl: DraftControl? {
        modelControls?.draftControl ?? compatibleSettings?.draftControl ?? fallbackDraftControl
    }
    private var reasoningPolicy: ReasoningPolicy? {
        modelControls?.reasoning ?? compatibleSettings?.reasoningPolicy ?? fallbackReasoningPolicy
    }
    private var contextWindowPolicy: ContextWindowPolicy? {
        modelControls?.contextWindow
            ?? compatibleSettings?.contextWindowPolicy
            ?? fallbackContextWindowPolicy
    }
    private var samplingDefaults: SamplingDefaults? {
        modelControls?.sampling ?? compatibleSettings?.samplingDefaults ?? fallbackSamplingDefaults
    }
    private var selectedModelFamily: String {
        modelControls?.modelFamily
            ?? compatibleSettings?.modelFamily
            ?? configuredModelFamily
    }
    private var compatibleConfigurationReasoning: String? {
        let family = selectedModelFamily
        if let storedFamily = snapshot.configuration.liveSettingsModelFamily,
           !storedFamily.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            return Self.familiesCompatible(storedFamily, family) ? snapshot.configuration.reasoning : nil
        }
        return MTPLXModelOption.supportsTune(family: family) ? snapshot.configuration.reasoning : nil
    }
    /// The saved reasoning effort, unless it was saved for another model
    /// family. An effort saved with no family on record is kept: the level
    /// list below still drops one this model does not offer.
    private var compatibleConfigurationReasoningEffort: String? {
        if let storedFamily = snapshot.configuration.liveSettingsModelFamily?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !storedFamily.isEmpty, !Self.familiesCompatible(storedFamily, selectedModelFamily)
        {
            return nil
        }
        return snapshot.configuration.reasoningEffort
    }
    /// The effort the panel opens on: the first source that names a level.
    /// The running engine first, then the effort the user saved, and only
    /// then the family's default. "auto" and an empty value name no level:
    /// an engine started without `--reasoning-effort` reports "auto", and
    /// reading that as the family default is how a saved xhigh once became
    /// high on the next unrelated commit.
    static func seededReasoningEffort(live: String?, saved: String?, familyDefault: String?) -> String? {
        [live, saved, familyDefault].lazy
            .compactMap { $0?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
            .first { !$0.isEmpty && $0 != "auto" }
    }
    private var compatibleConfigurationGenerationMode: String? {
        let family = selectedModelFamily
        let mode = normalizedGenerationMode(snapshot.configuration.generationMode)
        if let storedFamily = snapshot.configuration.liveSettingsModelFamily,
           !storedFamily.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            return Self.familiesCompatible(storedFamily, family) ? mode : nil
        }
        // Legacy settings files came from the old Qwen-only era where
        // `mtp` was just the global default. Preserve a legacy explicit
        // AR/off choice, but don't let unversioned `mtp` force Qwen/Step
        // depth controls to open on D1.
        return MTPLXModelOption.supportsTune(family: family) && mode == "ar" ? mode : nil
    }
    // The configured model's family comes from the shell projection, which
    // resolves it once per model; asking the configuration to resolve it
    // again would read the model's metadata from disk on every render.
    private var compatibleConfigurationTunedDraftValue: Int? {
        guard let field = draftControl?.requestField else { return nil }
        if field == "depth" {
            return snapshot.configuration.compatibleTunedDepth(modelFamily: configuredModelFamily)
        }
        return snapshot.configuration.compatibleTunedControlValue(
            controlField: field,
            modelFamily: configuredModelFamily
        )
    }
    private var defaultGenerationModeForSelectedControl: String {
        depthControlSupportsMtpOff ? "ar" : "mtp"
    }
    private var selectedLaunchTarget: LaunchTarget {
        LaunchTarget(rawValue: snapshot.configuration.lastLaunchTarget) ?? .chat
    }
    private var launchDefaultReasoning: String? {
        MTPLXCommandBuilder.defaultReasoningMode(for: selectedLaunchTarget)
    }
    private var fallbackDisplayName: String {
        Self.fallbackDisplayName(forFamily: selectedModelFamily)
    }
    /// The four family fallbacks below are what the panel shows and saves
    /// while no daemon is there to publish `model_controls`. Static and keyed
    /// on the family alone so they can be checked against the engine's
    /// family contract without building the view.
    static func fallbackDisplayName(forFamily family: String) -> String {
        switch family {
        case "gemma4": return tr("Gemma assistant MTP")
        case "nemochonk": return "Mistral 5 Nano"
        case "inkling2": return tr("Inkling 2 Mini")
        case "step": return tr("Step experimental MTP")
        case "qwen3_5", "qwen3_6", "qwen3_8", "qwen4", "qwen4_moe", "qwen4_exp":
            return tr("Qwen native MTP")
        case "glm": return tr("GLM MTP")
        case "deepseek": return tr("DeepSeek MTP")
        default: return tr("Custom model")
        }
    }
    private var fallbackSamplingDefaults: SamplingDefaults {
        Self.fallbackSamplingDefaults(forFamily: selectedModelFamily)
    }
    static func fallbackSamplingDefaults(forFamily family: String) -> SamplingDefaults {
        switch family {
        case "gemma4":
            return SamplingDefaults(
                temperature: 1.0,
                topP: 0.95,
                topK: 64,
                familyDefaultReason: tr("Gemma sampler defaults")
            )
        case "nemochonk":
            // Min-p stays engine-owned. Match the launch sampler before the server connects.
            return SamplingDefaults(
                temperature: 1.0,
                topP: 1.0,
                topK: 0,
                familyDefaultReason: tr("Native MTP sampler")
            )
        case "inkling2":
            return SamplingDefaults(
                temperature: 1.0,
                topP: 1.0,
                topK: 0,
                familyDefaultReason: tr("Inkling native sampler")
            )
        case "step":
            return SamplingDefaults(
                temperature: 0.6,
                topP: 0.95,
                topK: 20,
                familyDefaultReason: tr("Step sampler defaults")
            )
        case "qwen3_8":
            return SamplingDefaults(
                temperature: 1.0,
                topP: 0.95,
                topK: 20,
                familyDefaultReason: tr("Qwen 3.8 native sampler")
            )
        case "qwen4", "qwen4_moe", "qwen4_exp":
            // The whole Qwen 4 generation (Qwen 4, Qwen4-35B-A3B, Flash-Next)
            // ships the official thinking-mode triple (engine
            // QWEN4_EXP_SAMPLER_DEFAULTS, 1.0/0.95/20); without this arm the
            // overlay fell to the 3.6-era 0.6 coding sampler whenever the
            // daemon was down and could persist 0.6 over the engine's 1.0.
            return SamplingDefaults(
                temperature: Qwen4Family.temperature,
                topP: Qwen4Family.topP,
                topK: Qwen4Family.topK,
                familyDefaultReason: tr("Native MTP sampler")
            )
        default:
            return SamplingDefaults(
                temperature: 0.6,
                topP: 0.95,
                topK: 20,
                familyDefaultReason: tr("Qwen coding sampler")
            )
        }
    }
    private var fallbackDraftControl: DraftControl {
        Self.fallbackDraftControl(forFamily: selectedModelFamily)
    }
    static func fallbackDraftControl(forFamily family: String) -> DraftControl {
        switch family {
        case "gemma4":
            return DraftControl(
                supported: true,
                requestField: "draft_block_size",
                displayLabel: "Draft block",
                defaultValue: 6,
                minimum: 2,
                maximum: 8,
                unit: "block",
                valueLabels: (2...8).map { tr("Block %lld", $0) }
            )
        case "unknown":
            return DraftControl(
                supported: false,
                requestField: nil,
                displayLabel: "Draft control",
                defaultValue: nil,
                minimum: 1,
                maximum: 1,
                unit: "depth"
            )
        case "step":
            return DraftControl(
                supported: true,
                requestField: "depth",
                displayLabel: "Draft depth",
                defaultValue: 1,
                minimum: 1,
                maximum: 3,
                unit: "depth",
                valueLabels: ["D1", "D2", "D3"]
            )
        case "inkling2":
            return DraftControl(
                supported: true,
                requestField: "depth",
                displayLabel: "Draft depth",
                defaultValue: 3,
                minimum: 1,
                maximum: 7,
                unit: "depth",
                valueLabels: (1...7).map { "D\($0)" }
            )
        case "qwen4_moe":
            // Engine QWEN4_MOE_DRAFT_SEMANTICS: depth 2 is the family
            // default (each extra verify row wakes more routed experts).
            // The ceiling stays at the D3 every Qwen fallback offers; the
            // daemon's own range replaces it once it is up.
            return DraftControl(
                supported: true,
                requestField: "depth",
                displayLabel: "Draft depth",
                defaultValue: Qwen4Family.moeDefaultDepth,
                minimum: 1,
                maximum: 3,
                unit: "depth",
                valueLabels: ["D1", "D2", "D3"]
            )
        default:
            return DraftControl(
                supported: true,
                requestField: "depth",
                displayLabel: "Draft depth",
                defaultValue: 3,
                minimum: 1,
                maximum: 3,
                unit: "depth",
                valueLabels: ["D1", "D2", "D3"]
            )
        }
    }
    private var fallbackReasoningPolicy: ReasoningPolicy {
        Self.fallbackReasoningPolicy(
            forFamily: selectedModelFamily,
            model: snapshot.configuration.model
        )
    }
    static func fallbackReasoningPolicy(forFamily family: String, model: String) -> ReasoningPolicy {
        switch family {
        case "gemma4":
            return ReasoningPolicy(
                supported: true,
                parser: "gemma4",
                defaultMode: "auto",
                historyPolicy: "preserve_when_enabled"
            )
        case "inkling2", "nemochonk":
            return ReasoningPolicy(
                supported: true,
                parser: family == "nemochonk" ? "mistral_think" : "qwen3",
                defaultMode: "auto",
                historyPolicy: "preserve_when_enabled",
                effortLevels: ["low", "medium", "high", "xhigh"],
                defaultEffort: "high"
            )
        case "qwen3_8":
            return ReasoningPolicy(
                supported: true,
                parser: "qwen3",
                defaultMode: "auto",
                historyPolicy: "preserve_when_enabled",
                effortLevels: OpenCodeIntegration.reasoningEffortLevels(forModelID: model) ?? [],
                // Engine QWEN3_8 and BONSAI2 codecs: both default to medium.
                defaultEffort: "medium"
            )
        case "qwen4", "qwen4_moe":
            // Released Qwen 4 (engine QWEN4_REASONING_CODEC): its own compact
            // think-tag codec and a ladder with no "medium" (xhigh / high /
            // low / off, default high). Flash-Next below keeps its own.
            return ReasoningPolicy(
                supported: true,
                parser: "qwen4",
                defaultMode: "auto",
                historyPolicy: "preserve_when_enabled",
                effortLevels: Qwen4Family.releasedEffortLevels,
                defaultEffort: Qwen4Family.releasedDefaultEffort
            )
        case "qwen4_exp":
            // Same think-tag codec as the 27B lane; the Flash-Next family
            // default is xhigh (engine QWEN4_EXP_REASONING_CODEC), not medium.
            return ReasoningPolicy(
                supported: true,
                parser: "qwen3",
                defaultMode: "auto",
                historyPolicy: "preserve_when_enabled",
                effortLevels: Qwen4Family.flashNextEffortLevels,
                defaultEffort: Qwen4Family.flashNextDefaultEffort
            )
        case "step", "unknown":
            if family == "step" {
                return ReasoningPolicy(
                    supported: true,
                    parser: "step3p5",
                    defaultMode: "auto",
                    historyPolicy: "preserve_when_enabled",
                    effortLevels: ["low", "medium", "high"],
                    defaultEffort: "low"
                )
            }
            return ReasoningPolicy(
                supported: false,
                parser: "none",
                modes: [],
                defaultMode: "off",
                historyPolicy: "visible_content_only"
            )
        default:
            return ReasoningPolicy(
                supported: true,
                parser: "qwen3",
                defaultMode: "auto",
                historyPolicy: "preserve_when_enabled"
            )
        }
    }
    private var fallbackContextWindowPolicy: ContextWindowPolicy {
        // The selected checkpoint's declared window when readable, the
        // family catalog otherwise: the same resolution the launch path
        // and Settings use, so a stopped-state slider never disagrees
        // with what the server will actually serve.
        let maximum = MTPLXModelOption.maxContextWindow(
            for: snapshot.configuration.model,
            family: selectedModelFamily
        )
        return ContextWindowPolicy(
            supported: true,
            minimum: Self.contextWindowMin,
            maximum: maximum,
            defaultValue: maximum,
            step: 1024,
            source: "app_catalog",
            unit: "tokens"
        )
    }
    private var reasoningSupported: Bool {
        reasoningPolicy?.supported ?? true
    }
    private var reasoningEffortLevels: [String] {
        let raw = reasoningPolicy?.effortLevels ?? []
        var seen = Set<String>()
        return raw.compactMap { rawLevel in
            let level = rawLevel.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard ["low", "medium", "high", "xhigh"].contains(level), !seen.contains(level) else {
                return nil
            }
            seen.insert(level)
            return level
        }
    }
    /// The effort picker's segments, left to right. Families declare their
    /// levels in their chat template's own order (Qwen 3.8, Flash-Next and
    /// Bonsai 2 list xhigh first; Inkling and Step list low first), so the
    /// picker read high-to-low on some models and low-to-high on others.
    /// Display only: the values, the family default and the fallback in
    /// `normalizedReasoningEffort` still come from `reasoningEffortLevels`.
    private var reasoningEffortDisplayLevels: [String] {
        Self.effortLevelsLowToHigh(reasoningEffortLevels)
    }
    static func effortLevelsLowToHigh(_ levels: [String]) -> [String] {
        let rank = ["low", "medium", "high", "xhigh"]
        return levels.sorted {
            (rank.firstIndex(of: $0) ?? rank.count) < (rank.firstIndex(of: $1) ?? rank.count)
        }
    }
    private var reasoningEffortSupported: Bool {
        reasoningSupported && !reasoningEffortLevels.isEmpty
    }
    private var reasoningStatusCopy: String {
        guard reasoningSupported else {
            return tr("Reasoning is not supported for %@.", contextWindowModelLabel)
        }
        if reasoningEffortSupported && reasoningMode != "off" {
            return tr("Reasoning effort: %@.", reasoningEffort.capitalized)
        }
        return Self.reasoningHint(for: reasoningMode)
    }
    private var draftControlSupported: Bool {
        draftControl?.supported ?? true
    }
    private var depthControlSupportsMtpOff: Bool {
        draftControlSupported
            && (draftControl?.unit ?? "depth") == "depth"
            && (draftControl?.requestField ?? "depth") == "depth"
    }
    private var depthMin: Int {
        depthControlSupportsMtpOff ? 0 : max(1, draftControl?.minimum ?? 1)
    }
    private var depthMax: Int {
        max(depthMin, compatibleSettings?.depthMax ?? draftControl?.maximum ?? 3)
    }
    /// A slider needs at least two distinct values; SwiftUI's
    /// `Normalizing` traps on a zero-width interval. Unsupported models
    /// and descriptors whose minimum equals maximum must not construct
    /// a `Slider` at all - `.disabled` is applied too late to help.
    private var depthSliderRange: ClosedRange<Int>? {
        guard draftControlSupported, depthMax > depthMin else { return nil }
        return depthMin...depthMax
    }
    private var depthDefault: Int {
        min(depthMax, max(depthMin, draftControl?.defaultValue ?? depthMax))
    }
    private var draftLabelBase: Int {
        max(1, draftControl?.minimum ?? 1)
    }
    private func draftValueLabel(for value: Int) -> String {
        if depthControlSupportsMtpOff && value <= 0 {
            return tr("MTP off")
        }
        if let labels = draftControl?.valueLabels {
            let index = value - draftLabelBase
            if labels.indices.contains(index) {
                return labels[index]
            }
        }
        return draftControl?.unit == "block" ? tr("Block %lld", value) : tr("D%lld", value)
    }

    @ViewBuilder
    private var depthSection: some View {
        if let blockDrafter = snapshot.blockDrafter {
            blockDrafterSection(blockDrafter)
        } else {
            mtpDepthSection
        }
    }

    /// What drafts while the block drafter owns it, beside the mode that is
    /// running. Read-only: the drafter picks its own block width, and the MTP
    /// depth and adaptive policy below it would be controls for a lane that
    /// is not running.
    @ViewBuilder
    private func blockDrafterSection(_ blockDrafter: BlockDrafterReadout) -> some View {
        InferenceSection(visible: rowsVisibleCount > 4) {
            sectionHeader(tr("Speculation").uppercased())
            HStack {
                Text(snapshot.activeComputeMode.title)
                    .font(.system(size: 12))
                    .foregroundStyle(Brand.typeBody)
                Spacer()
                Text(verbatim: blockDrafter.label)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(Brand.typeSecondary)
                    .monospacedDigit()
            }
            .accessibilityElement(children: .combine)
            Text(tr("The block drafter is drafting, so MTP depth is not in use."))
                .font(.caption2)
                .foregroundStyle(Brand.typeTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder
    private var mtpDepthSection: some View {
        InferenceSection(visible: rowsVisibleCount > 4) {
            sectionHeader(draftControl?.displayLabel?.uppercased() ?? tr("MTP HEADS"))
            // Range/label/unit come from the loaded backend's draft-control
            // descriptor, so a model with more MTP heads (e.g. Gemma's
            // draft blocks 2-8) is no longer clamped to Qwen's D1-D3. Each
            // detent is a real structural change to the speculative-decode
            // pipeline, so the haptic stays a firm `.levelChange`.
            if let sliderRange = depthSliderRange {
                paramSlider(
                    title: draftControl?.displayLabel ?? tr("Depth"),
                    value: Double(depth),
                    range: Double(sliderRange.lowerBound)...Double(sliderRange.upperBound),
                    step: 1,
                    valueText: { v in
                        Text(draftValueLabel(for: Int(v.rounded())))
                    },
                    hapticPattern: .levelChange,
                    onChange: {
                        guard draftControlSupported else { return }
                        depth = Int($0.rounded())
                    },
                    onCommit: { if draftControlSupported { commitLive(depthPatch()) } }
                )
            } else if draftControlSupported {
                // Supported but only one valid value - show it, don't
                // build a degenerate slider.
                HStack {
                    Text(draftControl?.displayLabel ?? tr("Depth"))
                        .font(.system(size: 12))
                        .foregroundStyle(Brand.typeBody)
                    Spacer()
                    Text(draftValueLabel(for: depthMin))
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(Brand.typeSecondary)
                        .monospacedDigit()
                }
            } else {
                Text(tr("Draft control is not available for this model."))
                    .font(.caption2)
                    .foregroundStyle(Brand.warning)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if adaptiveDepthSupported {
                adaptiveDepthRow
            }
        }
    }

    /// Hidden where there is no depth policy to choose: the block drafter
    /// owns drafting, the model drafts at one depth only, or the family
    /// owns its own draft policy (the daemon says so). Before the daemon
    /// answers, the depth-style control is the tell.
    private var adaptiveDepthSupported: Bool {
        guard snapshot.blockDrafter == nil, depthMax > 1 else { return false }
        return compatibleSettings?.adaptiveDepthSupported ?? (draftControl?.requestField == "depth")
    }

    /// The engine's depth policy right now, where it says: shown beside
    /// Auto, which otherwise names no policy.
    private var adaptiveLiveValue: String? {
        guard adaptiveChoice == nil, let policy = compatibleSettings?.adaptivePolicy else { return nil }
        return policy == "none" ? tr("Off") : tr("On")
    }

    /// True for an On or Off that lives only on the running engine.
    private var adaptiveChoiceIsSessionOnly: Bool {
        adaptiveChoice != nil && !snapshot.configuration.advancedControlsActive
    }

    /// Sits under the depth slider because it qualifies that slider: on,
    /// the engine may stop a draft short of the chosen depth when the next
    /// token is unlikely to be accepted; off, every cycle drafts to the
    /// full depth; Auto leaves the policy to the engine. Live like depth
    /// itself. It never changes another setting: with Settings > Model in
    /// Advanced mode the pick is that page's own override and is kept;
    /// in Simple mode it holds until the engine restarts, and says so.
    @ViewBuilder
    private var adaptiveDepthRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(tr("Adaptive depth"))
                    .font(.system(size: 12))
                    .foregroundStyle(Brand.typeBody)
                Spacer()
                if let live = adaptiveLiveValue {
                    Text(live)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(Brand.typeSecondary)
                }
            }
            Picker(tr("Adaptive depth"), selection: Binding(
                get: { adaptiveChoice },
                set: { choice in
                    guard choice != adaptiveChoice else { return }
                    Haptics.tick(.levelChange)
                    commitAdaptiveDepth(choice)
                }
            )) {
                Text(tr("Auto")).tag(Bool?.none)
                Text(tr("On")).tag(Bool?.some(true))
                Text(tr("Off")).tag(Bool?.some(false))
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .controlHoverLift(motionEnabled: motionEnabled)
            .disabled(!draftControlSupported || depth <= 0)
            Text(
                adaptiveChoiceIsSessionOnly
                    ? tr("Applies until MTPLX restarts. Turn on Advanced in Settings to keep it.")
                    : tr("Stops a draft early when the next token is unlikely to be accepted. Off drafts to the full depth every cycle.")
            )
            .font(.caption2)
            .foregroundStyle(adaptiveChoiceIsSessionOnly ? Brand.warning : Brand.typeTertiary)
            .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.top, 6)
    }

    @ViewBuilder
    private var prefillSection: some View {
        InferenceSection(visible: rowsVisibleCount > 5) {
            sectionHeader(tr("PREFILL"), hint: tr("next request"))
            paramSlider(
                title: tr("Batch step size"),
                value: Double(prefillChunk),
                range: 256...32768,
                step: 256,
                valueText: { v in
                    (prefillChunkPinned ? Text(verbatim: "") : Text(tr("Auto")) + Text(verbatim: " "))
                        + Text(Int(v.rounded()), format: .number) + Text(tr(" tok"))
                },
                hapticPattern: .alignment,
                onChange: { prefillChunk = Int($0.rounded()) },
                onCommit: { commitPrefill() }
            )
            prefillPresetChips
        }
    }

    @ViewBuilder
    private var contextWindowSection: some View {
        InferenceSection(visible: rowsVisibleCount > 6) {
            sectionHeader(tr("CONTEXT WINDOW"), hint: tr("restart"))
            if let sliderRange = contextWindowSliderRange {
                // Restart-required: the drag stages the window for the
                // Apply bar instead of committing it. The bar's dirty flag
                // follows the thumb (written only when it flips), so the
                // bar appears as soon as the value leaves the running one.
                let running = currentContextWindow
                DraftSlider(
                    title: tr("Window"),
                    value: Double(contextWindow),
                    range: Double(sliderRange.lowerBound)...Double(sliderRange.upperBound),
                    step: 1024,
                    valueText: { v in
                        Text(Self.formatTokensVerbose(clampContextWindow(Int(v.rounded()))))
                    },
                    hapticPattern: .alignment,
                    motionEnabled: motionEnabled,
                    onDragStep: { v in
                        let dirty = clampContextWindow(Int(v.rounded())) != running
                        if dirty != contextWindowDirty { contextWindowDirty = dirty }
                    },
                    onChange: { v in
                        let clamped = clampContextWindow(Int(v.rounded()))
                        contextWindow = clamped
                        contextWindowDirty = clamped != running
                    },
                    onCommit: {
                        if !snapshot.engineUp { applyPendingChanges() }
                    }
                )
            } else {
                HStack {
                    Text(tr("Window"))
                        .font(.system(size: 12))
                        .foregroundStyle(Brand.typeBody)
                    Spacer()
                    Text(Self.formatTokensVerbose(contextWindow))
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(Brand.typeSecondary)
                        .monospacedDigit()
                }
            }
            contextPresetChips
            Text(tr("Max for %@: %@.", contextWindowModelLabel, Self.formatTokensVerbose(modelMaxContext)))
                .font(.caption2)
                .foregroundStyle(Brand.typeTertiary)
                .fixedSize(horizontal: false, vertical: true)
            Text(tr("Responses run until the model stops or fills its context. No length cap."))
                .font(.caption2)
                .foregroundStyle(Brand.typeTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder
    private var contextPresetChips: some View {
        // Three well-spaced presets cover the meaningful jumps -
        // short chat, long doc, near-max - and `Max` adapts to whatever
        // the loaded model actually supports. The slider handles
        // everything in between, so we don't crowd the row with chips.
        let presets = Self.contextPresets.filter { $0 < modelMaxContext }
        HStack(spacing: 6) {
            ForEach(presets, id: \.self) { preset in
                contextChip(label: Self.formatTokensShort(preset), isOn: contextWindow == preset) {
                    contextWindow = preset
                    contextWindowDirty = preset != currentContextWindow
                    if !snapshot.engineUp { applyPendingChanges() }
                }
            }
            contextChip(label: tr("Max"), isOn: contextWindow == modelMaxContext) {
                contextWindow = modelMaxContext
                contextWindowDirty = modelMaxContext != currentContextWindow
                if !snapshot.engineUp { applyPendingChanges() }
            }
            Spacer(minLength: 0)
        }
        .padding(.top, 4)
    }

    @ViewBuilder
    private func contextChip(label: String, isOn: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(label)
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundStyle(isOn ? Brand.bgOuter : Brand.typeBody)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
                .background(
                    Capsule(style: .continuous)
                        .fill(isOn ? AnyShapeStyle(Brand.typeBody) : AnyShapeStyle(Color.clear))
                        .overlay(
                            Capsule(style: .continuous)
                                .stroke(Brand.separator, lineWidth: 0.5)
                        )
                )
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder
    private var prefillPresetChips: some View {
        HStack(spacing: 6) {
            contextChip(label: tr("Auto"), isOn: !prefillChunkPinned) {
                guard prefillChunkPinned else { return }
                Haptics.tick(.alignment)
                resetPrefillToAuto()
            }
            ForEach([2048, 4096, 8192, 16384], id: \.self) { preset in
                Button {
                    guard !prefillChunkPinned || prefillChunk != preset else { return }
                    prefillChunk = preset
                    Haptics.tick(.alignment)
                    commitPrefill()
                } label: {
                    Text("\(preset)")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(prefillChunkPinned && prefillChunk == preset ? Brand.bgOuter : Brand.typeBody)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(
                            Capsule(style: .continuous)
                                .fill(prefillChunkPinned && prefillChunk == preset
                                      ? AnyShapeStyle(Brand.typeBody)
                                      : AnyShapeStyle(Color.clear))
                                .overlay(
                                    Capsule(style: .continuous)
                                        .stroke(Brand.separator, lineWidth: 0.5)
                                )
                        )
                }
                .buttonStyle(.plain)
            }
            Spacer(minLength: 0)
        }
        .padding(.top, 4)
    }

    @ViewBuilder
    private var performanceModeRow: some View {
        InferenceSection(visible: rowsVisibleCount > 0) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(tr("Performance mode"))
                        .font(.system(.callout))
                        .foregroundStyle(Brand.typeBody)
                    Text(tr("Pauses animations so the model keeps the GPU. Use it for benchmarks."))
                        .font(.caption2)
                        .foregroundStyle(Brand.typeTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 12)
                Toggle("", isOn: performanceLockBinding)
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlHoverLift(motionEnabled: motionEnabled)
            }
        }
    }

    @ViewBuilder
    private var applyBar: some View {
        Divider().overlay(Brand.separator)
        HStack(spacing: 8) {
            Text(applyBarMessage)
                .font(.caption2)
                .foregroundStyle(Brand.warning)
            Spacer()
            Button(tr("Revert")) {
                computeMode = configuredComputeMode
                sModeUnavailableTapped = false
                contextWindow = currentContextWindow
                contextWindowDirty = false
            }
            .buttonStyle(.borderless)
            .disabled(applying)
            Button(snapshot.engineUp ? tr("Apply + Restart") : tr("Apply")) {
                applyPendingChanges()
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .tint(Brand.accentChrome)
            .disabled(applying)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    /// The apply bar only ever surfaces the compute mode and the context
    /// window, which bake into the daemon's launch. Prefill is live-mutable
    /// and commits silently on slider release, so we don't lie to the user
    /// about it needing an Apply step.
    private var applyBarMessage: String {
        let staged = [
            computeModeDirty ? computeMode.title : nil,
            contextWindowDirty ? tr("context window") : nil,
        ]
        return tr("Applying %@ restarts the engine.", staged.compactMap { $0 }.joined(separator: ", "))
    }

    // MARK: - Helpers

    /// A section title, with an optional hint after it. A hint that comes
    /// and goes (`hintShown`) is always laid out, so showing it moves
    /// nothing in the row.
    @ViewBuilder
    private func sectionHeader(_ title: String, hint: String? = nil, hintShown: Bool = true) -> some View {
        HStack {
            Text(title)
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .tracking(1.6)
                .foregroundStyle(Brand.typeSecondary)
            if let hint {
                Text("\u{00B7} \(hint)")
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(Brand.warning.opacity(0.85))
                    .opacity(hintShown ? 1 : 0)
                    .accessibilityHidden(!hintShown)
            }
            Spacer()
        }
        .padding(.bottom, 2)
    }

    /// Build a labelled live slider. `value` is the popover's draft;
    /// `onChange` writes a new one into it and `onCommit` pushes the
    /// drafts to the engine. While the user drags, the row keeps the value
    /// itself (`DraftSlider`): a step redraws the row, and the popover
    /// takes the value once, on release, then commits it. If
    /// `hapticPattern` is supplied, every step crossing fires that haptic
    /// on the trackpad - `.alignment` for micro tuning (temperature, top
    /// K, prefill), `.levelChange` for big detents (depth).
    ///
    /// The caller supplies the value formatter as a `(Double) -> Text`
    /// closure so each slider can route through swiftui-pro
    /// `Text(value, format: .number.precision(.fractionLength(N)))`
    /// instead of the C-style `String(format: "%.2f", value)` the V0
    /// helper used (per swiftui-pro swift.md).
    private func paramSlider(
        title: String,
        value: Double,
        range: ClosedRange<Double>,
        step: Double,
        valueText: @escaping (Double) -> Text,
        hapticPattern: NSHapticFeedbackManager.FeedbackPattern? = nil,
        onChange: @escaping (Double) -> Void,
        onCommit: (() -> Void)?
    ) -> some View {
        DraftSlider(
            title: title,
            value: value,
            range: range,
            step: step,
            valueText: valueText,
            hapticPattern: hapticPattern,
            motionEnabled: motionEnabled,
            onChange: onChange,
            onCommit: onCommit
        )
    }

    @ViewBuilder
    private func sectionDivider(precedesRow row: Int) -> some View {
        let visible = rowsVisibleCount > row
        Rectangle()
            .fill(Brand.separator)
            .frame(height: 0.5)
            .scaleEffect(x: visible ? 1 : 0, y: 1, anchor: .leading)
            .opacity(visible ? 1 : 0)
    }

    private var performanceLockBinding: Binding<Bool> {
        Binding(
            get: { snapshot.configuration.performanceLock },
            set: { newValue in
                var config = backend.configuration
                config.performanceLock = newValue
                try? backend.saveSettings(config)
                backend.startMetricsStream()
            }
        )
    }

    // MARK: - Commit

    /// Sends one control's change to the engine and saves it. `patch`
    /// carries only the fields that control owns, so a commit can never
    /// write another control's displayed value over a saved one.
    private func commitLive(_ patch: MutableSettings) {
        Task {
            try? await backend.updateLiveSettings(patch)
        }
    }

    /// Adaptive depth is live (the daemon builds its depth policy per
    /// request). In Advanced mode it is also that page's stored override,
    /// so the next launch passes the same policy; in Simple mode nothing
    /// is stored and no mode is switched, and the pick lasts as long as
    /// the engine it was sent to.
    private func commitAdaptiveDepth(_ choice: Bool?) {
        adaptiveChoice = choice
        var config = backend.configuration
        if config.advancedControlsActive {
            if config.adaptiveDepth != choice {
                config.adaptiveDepth = choice
                try? backend.saveSettings(config)
            }
        } else {
            adaptiveSessionChoice = choice
        }
        // Auto is the engine's own policy, which the next start restores.
        guard let choice else { return }
        // Turning it on restores the engine default unless the daemon
        // already runs another named policy (a CLI-launched daemon).
        let current = compatibleSettings?.adaptivePolicy ?? "expected_value"
        commitLive(MutableSettings(
            adaptivePolicy: choice ? (current == "none" ? "expected_value" : current) : "none"
        ))
    }

    /// The reasoning switch: its mode and what that mode means for
    /// thinking. The effort has its own control and is not sent here.
    private func commitReasoningMode() {
        commitLive(MutableSettings(
            enableThinking: ChatReasoningPolicy.enableThinking(
                explicitMode: reasoningMode,
                modelControls: modelControls,
                modelFamily: selectedModelFamily
            ),
            reasoning: reasoningMode
        ))
    }

    private func commitCoolingTier(_ tier: MTPLXFanMode) {
        guard !coolingPending else { return }
        coolingTier = tier
        coolingPending = true
        let drafts = settingsDrafts
        Task { @MainActor in
            let shown = await Self.applyFanMode(tier, backend: backend, drafts: drafts)
            // A newer pick owns the picker; an older answer must not move it.
            if coolingTier == tier { coolingTier = shown }
            coolingPending = false
        }
    }

    /// Sends the pick and returns the tier the picker should show: what the
    /// engine verified while it runs, otherwise the saved choice. A refused
    /// or failed call comes back as the tier still in force, never the pick.
    @MainActor
    static func applyFanMode(
        _ mode: MTPLXFanMode,
        backend: MTPLXBackendStore,
        drafts: SettingsDraftStore? = nil
    ) async -> MTPLXFanMode {
        try? await CoolingTierCommit.apply(mode, backend: backend, drafts: drafts)
        return CoolingTierReadout(backend: backend).tier
    }

    /// Prefill is live-mutable: the daemon picks up the new chunk size
    /// on the next request without a restart. The live update persists
    /// the pinned chunk into `configuration`, so the change sticks across
    /// relaunches with one disk write per drag (on slider release), not
    /// per step. Failure to push live silently no-ops; the next slider
    /// release retries.
    private func commitPrefill() {
        prefillChunkPinned = true
        commitLive(MutableSettings(prefillChunkTokens: prefillChunk))
    }

    /// The depth slider's change: the depth, and the generation mode its
    /// leftmost detent (MTP off) switches.
    private func depthPatch() -> MutableSettings {
        var patch = MutableSettings()
        if depthControlSupportsMtpOff {
            if depth <= 0 {
                patch.generationMode = "ar"
            } else {
                patch.generationMode = "mtp"
                patch.depth = min(depthMax, max(draftLabelBase, depth))
            }
        } else {
            patch.depth = min(depthMax, max(depthMin, depth))
        }
        return patch
    }

    private func applyPendingChanges() {
        guard restartChoicesDirty else { return }
        var config = backend.configuration
        let pickedMode = computeMode
        let commitMode = computeModeDirty && sModeSupported
        if commitMode {
            config.computeMode = pickedMode.rawValue
        }
        if contextWindowDirty {
            config.contextWindow = contextWindow > 0 ? contextWindow : nil
            config.contextWindowModelFamily = selectedModelFamily
        }
        let drafts = settingsDrafts
        // A queued context save could put an earlier mode back after a dial tap.
        guard backend.daemonState.modelControlsRequireRestart else {
            do {
                try backend.saveSettings(config)
                if commitMode { drafts.commitImmediateComputeMode(pickedMode) }
                contextWindowDirty = false
            } catch {
                drafts.lastSaveError = tr("Apply failed: %@", String(describing: error))
            }
            return
        }
        applying = true
        Task { @MainActor in
            defer { applying = false }
            do {
                try await backend.applyConfiguration(config, restartIfRunning: true)
                if commitMode { drafts.commitImmediateComputeMode(pickedMode) }
                contextWindowDirty = false
            } catch {
                // Keep the dirty state visible so the user can retry.
            }
        }
    }

    // MARK: - Choreography

    private var motionEnabled: Bool {
        !snapshot.configuration.performanceLock && !themeStore.reduceMotionPreference
    }

    private func runEnterChoreography() {
        seedDraftsFromCurrentState()

        // Eight: the sections' seven reveal steps (0 to 6) plus the divider
        // above the context window (`sectionDivider(precedesRow: 7)` shows
        // only past seven).
        OverlayChoreography.runEnter(
            motionEnabled: motionEnabled,
            rowCount: 8,
            borderProgress: $borderProgress,
            headerVisible: $headerVisible,
            rowsVisibleCount: $rowsVisibleCount,
            settled: {
                // The reveal has come to rest: build what is below the
                // fold now, where it cannot take a frame from it.
                if presented { lowerSectionsBuilt = true }
            }
        )
    }

    /// While the lower sections are still to come, a scroll that begins
    /// builds them before it moves the list, so it never lands on their
    /// empty place. The momentum of an earlier flick is not a new scroll.
    private func watchForScroll(_ waiting: Bool) {
        if let scrollWatch { NSEvent.removeMonitor(scrollWatch) }
        scrollWatch = waiting ? NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { event in
            if event.phase == .began || (event.phase.isEmpty && event.momentumPhase.isEmpty) {
                lowerSectionsBuilt = true
            }
            return event
        } : nil
    }

    private func seedDraftsFromCurrentState(keepingMode: Bool = false) {
        // Seed drafts from current state when the popover opens. Top K
        // is clamped into the slider's 0…200 visible range so a
        // historical value of e.g. 500 (set when the slider used the
        // 0…1000 range) snaps to the slider's max instead of falling
        // off-screen with an invisible thumb.
        let settings = compatibleSettings
        controlClientSettings = (settings?.managedClientControls).map { $0 == "app" }
            ?? snapshot.configuration.controlClientSettings
        temperature = clampTemperature(settings?.temperature ?? samplingDefaults?.temperature ?? 0.6)
        topP = clampTopP(settings?.topP ?? samplingDefaults?.topP ?? 0.95)
        topK = clampTopK(settings?.topK ?? samplingDefaults?.topK ?? 20)
        presencePenalty = clampPresencePenalty(settings?.presencePenalty ?? 0)
        let liveDepth = compatibleStartupControls == nil ? nil : snapshot.healthDepth
        let tunedDraftValue = compatibleConfigurationTunedDraftValue
        let generationMode = normalizedGenerationMode(
            settings?.generationMode
                ?? (compatibleStartupControls == nil ? nil : snapshot.healthGenerationMode)
                ?? compatibleConfigurationGenerationMode
                ?? (tunedDraftValue == nil ? nil : "mtp")
                ?? defaultGenerationModeForSelectedControl
        )
        if depthControlSupportsMtpOff && generationMode == "ar" {
            depth = 0
        } else {
            depth = min(depthMax, max(draftLabelBase, settings?.depth ?? liveDepth ?? tunedDraftValue ?? depthDefault))
        }
        // The override in force: the saved one in Advanced mode, otherwise
        // one picked for this engine's session. Neither is Auto.
        adaptiveChoice = snapshot.configuration.effectiveAdaptiveDepth ?? adaptiveSessionChoice
        if !keepingMode { computeMode = configuredComputeMode }
        sModeUnavailableTapped = false
        reasoningMode = normalizedReasoningMode(
            settings?.reasoning
                ?? compatibleConfigurationReasoning
                ?? reasoningPolicy?.defaultMode
                ?? launchDefaultReasoning
        )
        reasoningEffort = normalizedReasoningEffort(Self.seededReasoningEffort(
            live: settings?.reasoningEffort,
            saved: compatibleConfigurationReasoningEffort,
            familyDefault: reasoningPolicy?.defaultEffort
        ))
        if !coolingPending { coolingTier = snapshot.cooling.tier }
        prefillChunkPinned = pinnedPrefillChunk != nil
        prefillChunk = currentPrefillChunk
        contextWindow = currentContextWindow
        contextWindowDirty = false
    }

    private func clampTopK(_ value: Int) -> Int {
        max(0, min(Self.topKMax, value))
    }

    private func clampTopP(_ value: Double) -> Double {
        max(Self.topPMin, min(Self.topPMax, value))
    }

    private func clampTemperature(_ value: Double) -> Double {
        max(0, min(Self.temperatureMax, value))
    }

    private func clampPresencePenalty(_ value: Double) -> Double {
        max(0, min(Self.presencePenaltyMax, value))
    }

    private func runExitChoreography() {
        OverlayChoreography.runExit(
            motionEnabled: motionEnabled,
            borderProgress: $borderProgress,
            headerVisible: $headerVisible,
            rowsVisibleCount: $rowsVisibleCount
        )
    }

    /// The chunk the user pinned (live daemon first, then the saved
    /// configuration), or nil while the engine chooses.
    private var pinnedPrefillChunk: Int? {
        compatibleSettings?.prefillChunkTokens
            ?? snapshot.configuration.prefillChunkTokens
    }

    private var currentPrefillChunk: Int {
        pinnedPrefillChunk
            ?? compatibleSettings?.prefillChunkTokensDefault
            ?? 2048
    }

    /// Hand the chunk back to the engine: push 0, which a running daemon
    /// reads as "use your own choice" and the live update persists as no
    /// saved chunk (one settings write).
    private func resetPrefillToAuto() {
        prefillChunkPinned = false
        prefillChunk = compatibleSettings?.prefillChunkTokensDefault ?? 2048
        commitLive(MutableSettings(prefillChunkTokens: 0))
    }

    /// What the user thinks of as the "currently in-use" context window.
    /// Falls back through: compatible explicit persisted launch arg →
    /// compatible daemon value → the selected model's max. We never show
    /// stale context from a different model family.
    private var currentContextWindow: Int {
        if let explicit = compatibleConfigurationContextWindow {
            return clampContextWindow(explicit)
        }
        let resolved = compatibleHealthContextWindow ?? modelMaxContext
        return clampContextWindow(resolved)
    }

    /// Upper bound for the slider. Comes from `model_controls` when a
    /// daemon is live and falls back to the app catalog for stopped-state
    /// model switches.
    private var modelMaxContext: Int {
        let reported = contextWindowPolicy?.maximum
            ?? MTPLXModelOption.maxContextWindow(
                for: snapshot.configuration.model,
                family: selectedModelFamily
            )
        return max(Self.contextWindowMin, reported)
    }

    /// Same contract as `depthSliderRange`: a `Slider` needs two distinct
    /// detents, and SwiftUI's `Normalizing` traps on a zero-width interval.
    /// A model whose window is pinned at the floor keeps the value row and
    /// the `Max` chip; there is simply nothing to slide.
    private var contextWindowSliderRange: ClosedRange<Int>? {
        guard modelMaxContext > Self.contextWindowMin else { return nil }
        return Self.contextWindowMin...modelMaxContext
    }

    private var compatibleConfigurationContextWindow: Int? {
        snapshot.configuration.compatibleContextWindowOverride(modelFamily: configuredModelFamily)
    }

    private var compatibleHealthContextWindow: Int? {
        guard compatibleStartupControls != nil else { return nil }
        return snapshot.healthContextWindow ?? snapshot.dashboardContextWindow
    }

    private var contextWindowModelLabel: String {
        Self.contextWindowModelLabel(forFamily: selectedModelFamily)
    }

    static func contextWindowModelLabel(forFamily family: String) -> String {
        switch family {
        case "gemma4": return tr("Gemma")
        case "step": return tr("Step")
        case "qwen3_5", "qwen3_6", "qwen3_8", "qwen4", "qwen4_moe", "qwen4_exp": return tr("Qwen")
        case "glm": return tr("GLM")
        case "deepseek": return tr("DeepSeek")
        default: return tr("this model")
        }
    }

    private func clampContextWindow(_ value: Int) -> Int {
        let snapped = Int((Double(value) / 1024.0).rounded()) * 1024
        return max(Self.contextWindowMin, min(modelMaxContext, snapped))
    }

    private func normalizedReasoningMode(_ raw: String?) -> String {
        switch raw?.lowercased() {
        case "on": return "on"
        case "off": return "off"
        case "auto": return "auto"
        default: return "auto"
        }
    }

    private func normalizedGenerationMode(_ raw: String?) -> String {
        switch raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "ar": return "ar"
        default: return "mtp"
        }
    }

    private func normalizedReasoningEffort(_ raw: String?) -> String {
        let levels = reasoningEffortLevels
        let fallback = reasoningPolicy?.defaultEffort ?? levels.first ?? "auto"
        let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch value {
        case .some(let effort) where ["low", "medium", "high", "xhigh"].contains(effort):
            return levels.contains(effort) ? effort : fallback
        case "auto":
            return levels.contains(fallback) ? fallback : levels.first ?? "auto"
        default:
            return levels.contains(fallback) ? fallback : levels.first ?? "auto"
        }
    }

    // MARK: - Static utilities

    static let contextWindowMin: Int = 4096
    static let contextWindowFallbackMax: Int = 262_144
    /// Three meaningful jumps. `Max` is rendered separately and always
    /// snaps to the loaded model's real ceiling, so we don't list
    /// 256k explicitly here - it would just duplicate the Max chip.
    static let contextPresets: [Int] = [8192, 32768, 131072]

    /// Top K slider upper bound. Chosen so the filled portion of the
    /// track never blurs into a solid white bar the way it did with
    /// the previous 0…1000 range. Top K above 200 is rare; we clamp
    /// on overlay open so historical settings still land on the
    /// slider.
    static let topKMax: Int = 200

    /// Nucleus sampling must stay > 0 for the server sampler. The lower bound
    /// is low enough for focused runs, high enough that a drag cannot commit an
    /// invalid value.
    static let topPMin: Double = 0.05
    static let topPMax: Double = 1.0

    /// Temperature slider upper bound. Capped at 1.0 because nothing
    /// above 1.0 produces useful text from this class of model - past
    /// ~1.2 the distribution is essentially uniform and the output is
    /// noise. Historical settings above 1.0 are clamped on overlay
    /// open so the thumb never pins off-screen with a stale value
    /// label.
    static let temperatureMax: Double = 1.0

    /// OpenAI's documented presence_penalty range is [-2, 2]; the dial
    /// exposes the useful positive half (0 = off/exact, up to 2 = max
    /// anti-repetition). Negative values encourage repetition, which no
    /// product flow wants from a slider.
    static let presencePenaltyMax: Double = 2.0

    private static func reasoningHint(for mode: String) -> String {
        switch mode {
        case "on":
            return tr("Always reasons before answering. Best quality, more tokens.")
        case "off":
            return tr("Skips reasoning. Fastest replies, weaker on hard prompts.")
        default:
            return tr("Model decides per turn based on prompt difficulty.")
        }
    }

    private static func formatTokensVerbose(_ tokens: Int) -> String {
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        formatter.groupingSeparator = ","
        let formatted = formatter.string(from: NSNumber(value: tokens)) ?? "\(tokens)"
        return tr("%@ tok", formatted)
    }

    private static func formatTokensShort(_ tokens: Int) -> String {
        if tokens >= 1024 && tokens % 1024 == 0 {
            return "\(tokens / 1024)k"
        }
        return "\(tokens)"
    }
}

// MARK: - DraftSlider
//
// One labelled slider row that owns its value while it is dragged. The
// popover's drafts feed every control, so writing a draft on each step
// re-ran the whole popover body and re-applied every hosted AppKit control
// twenty times across a Temperature drag. Here a step writes only the
// row's `dragValue`: the row redraws its label and slider, and the popover
// gets the value once, when the drag ends, followed by its commit (one
// engine request, one settings write). The row ignores the popover's value
// while dragging, so a settings refresh from the engine cannot move the
// thumb under the cursor; between drags it follows the popover again.
//
// A change that arrives outside a drag (keyboard, VoiceOver) is written
// through to the popover at once, as before, without a commit.

private struct DraftSlider: View {
    let title: String
    /// The popover's draft for this control.
    let value: Double
    let range: ClosedRange<Double>
    let step: Double
    let valueText: (Double) -> Text
    let hapticPattern: NSHapticFeedbackManager.FeedbackPattern?
    let motionEnabled: Bool
    /// Runs on each step of a drag with the row's value. Write popover
    /// state from here only when it actually changes (the context window's
    /// dirty flag), or the drag redraws the whole popover again.
    var onDragStep: ((Double) -> Void)? = nil
    /// Writes a value into the popover's draft.
    let onChange: (Double) -> Void
    /// Runs once after a drag ends and its value is written.
    let onCommit: (() -> Void)?

    @State private var dragValue: Double?
    @State private var dragging = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title)
                    .font(.system(size: 12))
                    .foregroundStyle(Brand.typeBody)
                Spacer()
                valueText(dragValue ?? value)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(Brand.typeSecondary)
                    .monospacedDigit()
            }
            Slider(
                value: Binding(
                    get: { dragValue ?? value },
                    set: { newValue in
                        // The Slider snaps to its step grid, so a change
                        // after the snap is exactly one step crossing.
                        if let hapticPattern, newValue != (dragValue ?? value) {
                            Haptics.tick(hapticPattern)
                        }
                        dragValue = newValue
                        if dragging {
                            onDragStep?(newValue)
                        } else {
                            onChange(newValue)
                        }
                    }
                ),
                in: range,
                step: step,
                onEditingChanged: { editing in
                    if editing {
                        dragging = true
                        if dragValue == nil { dragValue = value }
                    } else {
                        dragging = false
                        let final = dragValue ?? value
                        dragValue = nil
                        onChange(final)
                        onCommit?()
                    }
                }
            )
            .tint(Brand.typeBody)
            .controlHoverLift(motionEnabled: motionEnabled)
        }
        .onChange(of: value) { _, _ in
            // The popover's draft moved (a write-through, a preset chip, a
            // re-seed): between drags the row shows it again.
            if !dragging { dragValue = nil }
        }
    }
}

// MARK: - InferenceSection
//
// Pure layout container for a single section in the inference popover.
// Holds the section header + the section's body. *Never* lifts and
// *never* paints a background highlight on hover - the section is
// structural, not interactive. Hover lift belongs to the widget the
// cursor is over (see `controlHoverLift`). The entrance (opacity + 8pt
// drop) rides at the section level; every section reveals in the same
// transaction (`OverlayChoreography.runEnter`).

private struct InferenceSection<Content: View>: View {
    let visible: Bool
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            content
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .opacity(visible ? 1 : 0)
        .offset(y: visible ? 0 : 8)
    }
}

// MARK: - controlHoverLift
//
// Modifier applied *directly to the dial itself* - the `Slider`, the
// `Picker`, the `Toggle`. Pure translation + shadow, no background
// fill, no scale, no card. The widget rises 1.5pt with a soft shadow
// underneath so it reads as "this control floated off the surface".
// Surrounding label text and value text aren't wrapped, so they don't
// move when the cursor enters/exits - exactly the mental model the
// user asked for ("only the dials themselves").

extension View {
    func controlHoverLift(motionEnabled: Bool) -> some View {
        modifier(ControlHoverLift(motionEnabled: motionEnabled))
    }
}

private struct ControlHoverLift: ViewModifier {
    let motionEnabled: Bool
    @State private var hovering = false

    func body(content: Content) -> some View {
        content
            .offset(y: hovering ? Motion.controlHoverOffsetY : 0)
            .shadow(
                color: Brand.shade.opacity(hovering ? Motion.controlHoverShadowOpacity : 0),
                radius: hovering ? Motion.controlHoverShadowRadius : 0,
                x: 0,
                y: hovering ? Motion.controlHoverShadowYOffset : 0
            )
            .animation(motionEnabled ? Motion.controlHoverSpring : nil, value: hovering)
            .onHover { hovering = $0 }
    }
}

// MARK: - UpNotch (12pt triangle pointing UP toward the trigger button)

private struct UpNotch: Shape {
    func path(in rect: CGRect) -> Path {
        var path = Path()
        path.move(to: CGPoint(x: rect.minX, y: rect.maxY))
        path.addLine(to: CGPoint(x: rect.midX, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
        path.closeSubpath()
        return path
    }
}
