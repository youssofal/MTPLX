import SwiftUI
import MTPLXAppCore

// MARK: - LiveTab
//
// V1 main page. Single hero gauge (morphs TPS ↔ Prefill) + 5 tiles +
// per-depth acceptance + 5-min decode chart. Replaces V0 OverviewTab
// and absorbs the V0 SpeculativeTab's acceptance bars.
//
// The page is deliberately quiet: the gauge, the tiles and the two charts.
// The runtime receipt lives on the System tab, and S-Mode shows here as one
// slim line only while it is on.
//
// Nothing on this page observes the backend store as a whole. The engine's
// stream writes the store many times a second, and a page that observed it
// rebuilt everything on every write. Each part (this scaffold, the hero,
// the tile row, the two charts, the waterfall) reads the store through a
// `BackendProjection` of exactly the values it shows, so it is redrawn
// when those change and at no other time.

struct LiveTab: View {
    @EnvironmentObject private var backend: MTPLXBackendStore

    var body: some View {
        LiveTabBridge(backend: backend).equatable()
    }

    static func nonRunningGaugeMode(
        for kind: DaemonStateKind,
        loadingPhase: () -> LoadingPhase
    ) -> GaugeMode? {
        switch kind {
        case .stopped: return .dim
        case .degraded, .crashed: return .degraded
        case .starting, .warming: return .loading(phase: loadingPhase())
        case .stopping: return .loading(phase: .stopping)
        case .running: return nil
        }
    }
}

/// Stops the store's writes at the door: the same store is the same page.
private struct LiveTabBridge: View, Equatable {
    let backend: MTPLXBackendStore

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.backend === rhs.backend
    }

    var body: some View {
        LiveTabContent(backend: backend)
    }
}

/// The notices above the gauge and the page's own frame: everything on the
/// Live tab that is not a live number.
private struct LiveTabScaffold: Equatable {
    let clientHandoffNotice: ClientHandoffNotice?
    let portFallbackNotice: String?
    let outsideServerNotice: String?
    let fanModeApplyNotice: String?
    let settingUpFanControl: Bool
    let attachedToOutsideServer: Bool
    let memoryPressureLevel: Int
    let memoryGuardRecentShed: Bool
    let memoryPressureSource: String?
    let memoryPlan: MemoryPlanStatus?
    let ssdLowDisk: SSDLowDiskNotice?
    let thermalPressure: ThermalPressureNotice?
    let engineFallback: NativeEngineFallbackNotice?
    let daemonRunning: Bool
    let daemonBusy: Bool
    let computeMode: MTPLXComputeMode

    @MainActor
    init(backend: MTPLXBackendStore) {
        let kind = backend.daemonState.kind
        clientHandoffNotice = backend.clientHandoffNotice
        portFallbackNotice = backend.portFallbackNotice
        outsideServerNotice = backend.outsideServerNotice
        fanModeApplyNotice = backend.fanModeApplyNotice
        settingUpFanControl = backend.settingUpFanControl
        attachedToOutsideServer = backend.attachedToOutsideServer
        memoryPressureLevel = backend.memoryPressureLevel
        memoryGuardRecentShed = backend.memoryGuardRecentShed
        memoryPressureSource = backend.memoryPressureSource
        memoryPlan = backend.memoryPlan
        ssdLowDisk = SSDLowDiskNotice.from(backend.health?.ssdSessionCache)
        daemonRunning = kind == .running
        daemonBusy = kind == .running || kind == .warming
        thermalPressure = kind == .running
            ? ThermalPressureNotice.from(backend.health?.thermalPressure)
            : nil
        engineFallback = daemonBusy ? NativeEngineFallbackNotice.from(backend.health) : nil
        computeMode = backend.activeComputeMode
    }
}

private struct LiveTabContent: View {
    private let backend: MTPLXBackendStore
    @StateObject private var scaffold: BackendProjection<LiveTabScaffold>
    @EnvironmentObject private var settingsDrafts: SettingsDraftStore

    /// The way back to Default was pressed and the restart is under way.

    @MainActor
    init(backend: MTPLXBackendStore) {
        self.backend = backend
        _scaffold = StateObject(
            wrappedValue: BackendProjection(backend: backend) { LiveTabScaffold(backend: $0) }
        )
    }

    var body: some View {
        let state = scaffold.value
        GeometryReader { geo in
            // Content width after the 20pt page padding. Handed to the
            // hero gauge and the tile row so they reflow (gauge shrinks,
            // tiles wrap) when the window is dragged narrow.
            let contentWidth = max(0, geo.size.width - 40)
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if let notice = state.clientHandoffNotice, notice.isWarning {
                        ClientHandoffWarningBanner(notice: notice)
                    }

                    if let portNotice = state.portFallbackNotice {
                        PortFallbackBanner(message: portNotice)
                    }

                    if let fanNotice = state.fanModeApplyNotice {
                        PortFallbackBanner(
                            title: tr("Fans are not on Max"),
                            message: fanNotice,
                            symbol: "fan",
                            action: {
                                FanControlSetupButton(running: state.settingUpFanControl) {
                                    Task { await backend.setUpFanControl() }
                                }
                            }
                        )
                    }

                    if let outsideNotice = state.outsideServerNotice {
                        PortFallbackBanner(
                            title: state.attachedToOutsideServer
                                ? tr("Using the MTPLX server already running")
                                : tr("MTPLX is still running"),
                            message: outsideNotice,
                            symbol: "link",
                            tint: Color.mtplxSuccess
                        )
                    }

                    if let notice = state.engineFallback {
                        NativeEngineFallbackBanner(notice: notice)
                    }

                    MemoryGuardBanner(
                        pressureLevel: state.memoryPressureLevel,
                        recentShed: state.memoryGuardRecentShed,
                        pressureSource: state.memoryPressureSource,
                        plan: state.memoryPlan
                    )

                    if let notice = state.ssdLowDisk {
                        SSDLowDiskBanner(notice: notice)
                    }

                    if let notice = state.thermalPressure {
                        ThermalPressureBanner(notice: notice)
                    }

                    LiveHero(backend: backend, availableWidth: contentWidth)
                    TileRow(backend: backend, availableWidth: contentWidth)
                    AcceptanceSection(backend: backend)
                    DecodeChart(backend: backend)
                    VerifyWaterfallExpander(backend: backend)
                }
                .padding(.top, 20)
                .padding(.horizontal, 20)
                .padding(
                    .bottom,
                    DashboardLayout.scrollBottomPadding(daemonRunning: state.daemonRunning)
                )
                .frame(width: geo.size.width, alignment: .topLeading)
            }
            .scrollIndicators(.hidden)
            .background(Brand.bgOuter)
        }
    }

}

// MARK: - LiveHero
//
// The gauge and its caption. It draws at the engine's own pace while a
// request runs, which is its job; between requests its projection is equal
// tick after tick and it is not redrawn at all.

private struct LiveHeroInputs: Equatable {
    let daemonState: DaemonState
    let startupPhase: DaemonStartupPhase
    let inFlight: [InFlightRequest]
    let prefillStatus: DynamicObject?
    let sessions: SessionsPayload?
    let headlineDecode: HeadlineDecodeReading
    let observedCompletionCount: Int
    let rolling: RollingMetrics?
    let fanBoostActive: Bool?
    let currentFanMode: String?
    let ssdSessionCache: SSDSessionCacheHealth?
    let performanceLock: Bool
    let lastLaunchTarget: String

    @MainActor
    init(backend: MTPLXBackendStore) {
        daemonState = backend.daemonState
        startupPhase = backend.startupPhase
        inFlight = backend.inFlight
        prefillStatus = backend.prefillStatus
        sessions = backend.sessions
        headlineDecode = backend.headlineDecode
        observedCompletionCount = backend.observedCompletionCount
        rolling = backend.rolling
        fanBoostActive = backend.health?.fanBoostActive
        currentFanMode = backend.currentFanMode
        ssdSessionCache = backend.health?.ssdSessionCache
        performanceLock = backend.configuration.performanceLock
        lastLaunchTarget = backend.configuration.lastLaunchTarget
    }
}

struct LiveHero: View {
    private let backend: MTPLXBackendStore
    let availableWidth: CGFloat
    @StateObject private var inputs: BackendProjection<LiveHeroInputs>
    @EnvironmentObject private var themeStore: ThemeStore
    /// The fastest live decode this hero has shown. A first response has
    /// no finished turn to take a peak from, and a reading that hovers at
    /// the top of a dial face would otherwise swap faces back and forth.
    @State private var liveDecodePeak: Double = 0

    @MainActor
    init(backend: MTPLXBackendStore, availableWidth: CGFloat) {
        self.backend = backend
        self.availableWidth = availableWidth
        _inputs = StateObject(
            wrappedValue: BackendProjection(backend: backend) { LiveHeroInputs(backend: $0) }
        )
    }

    var body: some View {
        heroSection(availableWidth: availableWidth)
    }

    // MARK: - Hero

    @ViewBuilder
    private func heroSection(availableWidth: CGFloat) -> some View {
        let heroInfo = HeroDecodeCaption(
            headlineDecode: backend.headlineDecode,
            isLiveDecode: backend.headlineDecode.isLive && backend.inFlight.contains { $0.hasDecodeProgress },
            hasRealRequest: backend.observedCompletionCount > 0,
            rolling: backend.rolling
        )
        let stickyMax = heroInfo.allTimeMax ?? 0
        // The fastest decode seen picks the dial face, so the face fits
        // this Mac and holds still while the needle moves.
        let mode = currentMode(decodePeak: max(stickyMax, liveDecodePeak))
        // Shrink the hero gauge on narrow windows so it never clips the
        // ring; the canonical 280pt hero holds on normal/wide layouts.
        let diameter = min(280, max(150, availableWidth - 16))

        VStack(spacing: 14) {
            GaugeView(
                mode: mode,
                stickyMax: stickyMax,
                motionEnabled: motionEnabled,
                borderTint: fanBoostVisible ? Brand.coolChrome : nil,
                diameter: diameter,
                onPowerTap: { quickStart() }
            )
            .padding(.top, 8)
            .onChange(of: mode) { _, mode in
                if case let .tps(decode?, _) = mode, decode > liveDecodePeak {
                    liveDecodePeak = decode
                }
            }

            if mode.showsTicks {
                heroCaption(mode: mode, info: heroInfo)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 8)
    }

    /// Speedtest-style "GO" - quick-starts the daemon with the user's
    /// most-recent launch target (or `.chat` if none has been chosen
    /// yet). The top-strip Play button is still available for explicit
    /// target selection.
    private func quickStart() {
        let target = LaunchTarget(rawValue: backend.configuration.lastLaunchTarget) ?? .chat
        Task { await backend.startDaemon(target: target) }
    }

    private var fanBoostVisible: Bool {
        if backend.health?.fanBoostActive == true {
            return true
        }
        return MTPLXFanMode.normalized(backend.currentFanMode) == .max
    }

    private func heroCaption(mode: GaugeMode, info: HeroDecodeCaption) -> some View {
        VStack(spacing: 4) {
            // The decode record keeps its own line across both dial modes.
            HStack(spacing: 6) {
                if let max = info.allTimeMax {
                    Image(systemName: "bolt.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(Brand.warning)
                    Text(tr("ALL-TIME MAX %@ TPS", Format.tps(max)))
                        .font(.system(size: 11, weight: .heavy, design: .monospaced))
                        .tracking(2)
                        .chromeText()
                        .lineLimit(1)
                        .minimumScaleFactor(0.75)
                }
            }
            .frame(height: 16)

            if case .prefill = mode, let prefill = currentPrefill() {
                ScrollView {
                    VStack(spacing: 4) {
                        PrefillTokenCaption(state: prefill)
                        if let reread = prefill.reread, reread.explainsAReread {
                            RereadExplanationText(
                                reread: reread,
                                ssd: SSDLowDiskNotice.from(backend.health?.ssdSessionCache)
                            )
                            .multilineTextAlignment(.center)
                        }
                    }
                    .frame(maxWidth: .infinity)
                }
                .scrollBounceBehavior(.basedOnSize)
            } else if let statusSubtitle = info.statusSubtitle {
                Text(statusSubtitle)
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .tracking(0.8)
                    .foregroundStyle(Brand.textHighlight.opacity(0.68))
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
            }
        }
        // Reserve 64 points for progress, cache details and the reason for a reread.
        .frame(height: 84, alignment: .top)
    }

    // MARK: - Mode computation

    private func currentMode(decodePeak: Double) -> GaugeMode {
        if let nonRunning = LiveTab.nonRunningGaugeMode(
            for: backend.daemonState.kind,
            loadingPhase: { loadingPhase() }
        ) {
            return nonRunning
        }

        if let prefill = currentPrefill(), prefill.isActive,
           HeroPrefillGate.showsPrefill(
               prefill: prefill,
               promptTokens: currentPrefillRequest?.promptTokens,
               sessionPrefixLen: currentPrefillSessionPrefixLen
           ) {
            return .prefill(
                progress: prefill.progress,
                // Sanity-filter the rate so the gauge never shows
                // "18000" from a sub-second cumulative chunk read on
                // a fresh OpenCode prompt. When the filter rejects
                // the value, the headline falls back to the percent
                // label and the caption still shows tokens + ETA.
                livePrefillTPS: prefill.sanePrefillTokS(),
                eta: prefill.etaSeconds,
                requestId: backend.inFlight.first?.requestId
            )
        }

        // Headline decode is owned by the backend's lifecycle state
        // machine. It survives snapshot updates that drop the decode
        // key (the value stays on the gauge after a request finishes),
        // it holds the final average between requests, and it resets
        // cleanly when the daemon stops/restarts. The gauge therefore
        // never falls to zero just because an SSE snapshot omitted
        // `decode_tok_s` for a frame.
        //
        // Warm-up gate: loading a model runs a warm-up decode whose
        // reading (~30 tok/s) lands in `headlineDecode` before the user
        // has run anything - so a fresh chat used to spawn the dial at
        // 30. Suppress the headline until a real user request is
        // actually decoding, or one has completed; then the dial starts
        // at 0 and rises with the first real response.
        let hasRealDecode = backend.observedCompletionCount > 0
            || backend.inFlight.contains { $0.hasDecodeProgress }
        let decode = hasRealDecode ? (backend.headlineDecode.value ?? 0) : 0
        return .tps(decode: decode, max: decodePeak)
    }

    /// The in-flight request that owns the active prefill, for the gate's
    /// prompt size and session identity.
    private var currentPrefillRequest: InFlightRequest? {
        backend.inFlight.first(where: { $0.prefillState?.isActive == true }) ?? backend.inFlight.first
    }

    /// What the resolved session already holds, so a tool turn's
    /// `started` frame (fired before the restore runs) is not read as a
    /// full re-prefill.
    private var currentPrefillSessionPrefixLen: Int? {
        guard let sessionId = currentPrefillRequest?.sessionId else { return nil }
        return backend.sessions?.sessions.first(where: { $0.sessionId == sessionId })?.prefixLen
    }

    private func loadingPhase() -> LoadingPhase {
        switch backend.startupPhase {
        case .updatingRuntime: return .updatingRuntime
        case .installingDrafter: return .installingDrafter
        case .launching: return .starting
        case .waitingForOwnedHealth: return .waitingForServer
        case .rampingFans: return .rampingFans
        case .warming: return .warming
        default: return .starting
        }
    }

    /// Builds a live `PrefillState` from the authoritative in-flight
    /// snapshot and the freshest current SSE prefill frame. Completed
    /// history is intentionally excluded from the hero gauge; a previous
    /// prefill should never make the running UI look stuck in prefill.
    private func currentPrefill() -> PrefillState? {
        let snapshotState = backend.inFlight.compactMap(\.prefillState).first(where: \.isActive)
        var eventState: PrefillState?
        if let values = currentPrefillPayloadValues(),
           let state = prefillState(from: values),
           state.isActive,
           prefillPayloadIsCurrent(values) {
            eventState = state
        }
        if let snapshotState, let eventState {
            return freshestPrefill(snapshotState, eventState)
        }
        if let eventState { return eventState }
        if let snapshotState { return snapshotState }
        return nil
    }

    private func freshestPrefill(_ left: PrefillState, _ right: PrefillState) -> PrefillState {
        let leftDone = left.tokensDone ?? -1
        let rightDone = right.tokensDone ?? -1
        if rightDone > leftDone { return right }
        if leftDone > rightDone { return left }
        if right.displayPrefillTokS != nil, left.displayPrefillTokS == nil {
            return right
        }
        return left
    }

    private func currentPrefillPayloadValues() -> [String: JSONValue]? {
        guard let status = backend.prefillStatus else { return nil }
        if let nested = status.object("prefill") {
            return nested
        }
        return status.values
    }

    private func prefillPayloadIsCurrent(_ values: [String: JSONValue]) -> Bool {
        guard !backend.inFlight.isEmpty else { return false }
        guard let requestId = values["request_id"]?.stringValue else { return false }
        guard let request = backend.inFlight.first(where: { $0.requestId == requestId }) else {
            return false
        }
        return !request.hasDecodeProgress
    }

    /// Map a raw prefill `DynamicObject` payload onto `PrefillState`
    /// using untyped accessors. Keeps us decoupled from the upstream
    /// schema - fields we don't understand are simply ignored.
    private func prefillState(from values: [String: JSONValue]) -> PrefillState? {
        let phase = values["phase"]?.stringValue ?? "unknown"
        let tokensTotal = (values["tokens_total"]?.doubleValue).map(Int.init) ?? 0
        return PrefillState(
            phase: phase,
            tokensDone: (values["tokens_done"]?.doubleValue).map(Int.init),
            tokensTotal: tokensTotal,
            cachedTokens: (values["cached_tokens"]?.doubleValue).map(Int.init),
            newPrefillTokens: (values["new_prefill_tokens"]?.doubleValue).map(Int.init),
            elapsedS: values["elapsed_s"]?.doubleValue,
            promptEvalTimeS: values["prompt_eval_time_s"]?.doubleValue,
            prefillTokS: values["prefill_tok_s"]?.doubleValue,
            prefillComputeTokS: values["prefill_compute_tok_s"]?.doubleValue,
            prefillWallTokS: values["prefill_wall_tok_s"]?.doubleValue,
            cumulativePrefillTokS: values["cumulative_prefill_tok_s"]?.doubleValue,
            livePrefillTokS: values["live_prefill_tok_s"]?.doubleValue,
            chunkSize: (values["chunk_size"]?.doubleValue).map(Int.init),
            chunkElapsedS: values["chunk_elapsed_s"]?.doubleValue,
            chunkPrefillTokS: values["chunk_prefill_tok_s"]?.doubleValue,
            cacheHit: values["cache_hit"]?.boolValue,
            cacheSource: values["cache_source"]?.stringValue,
            ssdCacheHit: values["ssd_cache_hit"]?.boolValue,
            ssdCachedTokens: (values["ssd_cached_tokens"]?.doubleValue).map(Int.init),
            ssdRestoreS: values["ssd_restore_s"]?.doubleValue,
            ssdSuffixTokens: (values["ssd_suffix_tokens"]?.doubleValue).map(Int.init),
            startedS: values["started_s"]?.doubleValue,
            reread: values["reread"]?.objectValue.map(PrefillReread.init(values:))
        )
    }

    private var motionEnabled: Bool {
        !backend.configuration.performanceLock && !themeStore.reduceMotionPreference
    }
}

/// A longer cache description must not change the size of the token counter.
struct PrefillTokenCaption: View {
    let state: PrefillState

    var progressText: String {
        let count = tr("%@/%@ tok", Format.integer(state.tokensDone ?? 0), Format.integer(state.tokensTotal))
        guard let eta = state.etaSeconds else { return count }
        return count + " · " + tr("ETA %@", L10n.prefillETA(eta))
    }

    private var cacheDetails: String {
        var parts: [String] = []
        if let cached = state.cachedTokens, cached > 0 {
            parts.append(tr("cached %@", Format.integer(cached)))
        }
        if let newPrefill = state.newPrefillTokens {
            parts.append(tr("new %@", Format.integer(newPrefill)))
        }
        if let restore = state.ssdRestoreS, restore > 0 {
            parts.append(tr("SSD %@", Format.duration(restore)))
        } else if let source = state.cacheSource, !source.isEmpty, source != "none" {
            parts.append(source.uppercased())
        }
        return parts.joined(separator: " · ")
    }

    private var cacheSymbol: String {
        if state.ssdCacheHit == true { return "externaldrive.fill" }
        if let source = state.cacheSource, source == "ram" { return "memorychip.fill" }
        return "gauge.with.dots.needle.bottom.50percent"
    }

    var body: some View {
        let details = cacheDetails
        VStack(spacing: 4) {
            HStack(spacing: 6) {
                Image(systemName: cacheSymbol)
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(Brand.warning)
                Text(progressText)
                    .font(.system(size: 11, weight: .heavy, design: .monospaced))
                    .tracking(1)
                    .foregroundStyle(Brand.textHighlight.opacity(0.75))
            }
            if !details.isEmpty {
                Text(details)
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(Brand.textHighlight.opacity(0.68))
            }
        }
        .multilineTextAlignment(.center)
        .fixedSize(horizontal: false, vertical: true)
    }
}

/// Where the engine the Live tab shows listens, when that is not simply the
/// configured port: a port fallback, or an MTPLX server started outside the
/// app that the app uses instead of loading the model again.
private struct PortFallbackBanner<Action: View>: View {
    var title: String = tr("Port changed")
    let message: String
    var symbol: String = "rectangle.connected.to.line.below"
    var tint: Color = Color.mtplxWarning
    /// The one button that helps, under the sentence. Most notices have none.
    @ViewBuilder var action: () -> Action

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: symbol)
                .font(.title3.weight(.semibold))
                .foregroundStyle(tint)
                .frame(width: 24)
            VStack(alignment: .leading, spacing: 4) {
                Text(title)
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Brand.typeHi)
                Text(message)
                    .font(.caption)
                    .foregroundStyle(Brand.typeSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                action()
            }
            Spacer(minLength: 0)
        }
        .padding(14)
        .background {
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(tint.opacity(0.10))
                .overlay {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(tint.opacity(0.28), lineWidth: Brand.hairline)
                }
        }
    }
}

extension PortFallbackBanner where Action == EmptyView {
    init(
        title: String = tr("Port changed"),
        message: String,
        symbol: String = "rectangle.connected.to.line.below",
        tint: Color = Color.mtplxWarning
    ) {
        self.init(title: title, message: message, symbol: symbol, tint: tint) { EmptyView() }
    }
}

private struct ClientHandoffWarningBanner: View {
    let notice: ClientHandoffNotice

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.title3.weight(.semibold))
                .foregroundStyle(Color.mtplxWarning)
                .frame(width: 24)
            VStack(alignment: .leading, spacing: 4) {
                Text(notice.status)
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Brand.typeHi)
                Text(notice.detail)
                    .font(.caption)
                    .foregroundStyle(Brand.typeSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            PillBadge(
                text: notice.target.title,
                systemImage: notice.target.systemImage,
                tint: .mtplxWarning,
                emphasized: true
            )
        }
        .padding(14)
        .background {
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Color.mtplxWarning.opacity(0.10))
                .overlay {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Color.mtplxWarning.opacity(0.28), lineWidth: Brand.hairline)
                }
        }
    }
}
