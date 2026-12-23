import SwiftUI
import MTPLXAppCore

// MARK: - AcceptanceSection
//
// Per-depth acceptance bars (D1/D2/D3…) - folded out of the old V0
// SpeculativeTab and onto the LiveTab so the metric MTPLX competes on
// (acceptance probability) shares a screen with the rate the user feels
// (TPS). Reads smoothed acceptance values from the store so the bars
// glide rather than strobe between integers per progress frame.
//
// While the block drafter owns drafting there are no MTP heads:
// the header names the drafter and its block width, and the bars are the
// block's draft positions (B1, B2, …), never D1/D2/D3.

struct AcceptanceSection: View {
    /// Read when the section draws, never observed (`changes` says when).
    private let backend: MTPLXBackendStore
    @StateObject private var changes: BackendProjection<Shown>
    @EnvironmentObject private var themeStore: ThemeStore
    @Environment(\.displayScale) private var displayScale

    /// Everything the section reads from the store.
    private struct Shown: Equatable {
        let performanceLock: Bool
        let daemonState: DaemonState
        let healthGenerationMode: String?
        let latest: MetricsLatest?
        let lastCompleted: MetricsLatest?
        let observedCompletionCount: Int
        let settingsGenerationMode: String?
        let smoothedMetrics: SmoothedMetrics
        let drafterLane: DrafterLaneReadout?
        let blockDrafterActive: Bool
        /// Why the block drafter is not drafting, in the engine's words.
        let drafterNote: String?
        let hasInFlight: Bool
    }

    @MainActor
    init(backend: MTPLXBackendStore) {
        self.backend = backend
        _changes = StateObject(wrappedValue: BackendProjection(backend: backend) { backend in
            return Shown(
                performanceLock: backend.configuration.performanceLock,
                daemonState: backend.daemonState,
                healthGenerationMode: backend.health?.generationMode,
                latest: backend.latest,
                lastCompleted: backend.lastCompleted,
                observedCompletionCount: backend.observedCompletionCount,
                settingsGenerationMode: backend.settings?.generationMode,
                smoothedMetrics: backend.smoothedMetrics,
                drafterLane: DrafterLaneReadout.forLive(
                    inFlight: backend.inFlight,
                    snapshot: backend.snapshot,
                    health: backend.health,
                    settings: backend.settings,
                    lastCompleted: backend.lastCompleted,
                    observedCompletionCount: backend.observedCompletionCount,
                    now: Date().timeIntervalSince1970,
                    maxAge: backend.snapshotFreshnessMaxAge
                ),
                blockDrafterActive: BlockDrafterReadout.blockDrafterIsDrafting(
                    health: backend.health, settings: backend.settings, latest: nil
                ),
                drafterNote: backend.health?.drafter?.note,
                hasInFlight: !backend.inFlight.isEmpty
            )
        })
    }

    /// Last non-empty acceptance rows for the current lane. Retaining them on
    /// same-lane empty frames prevents flicker without ever displaying stale
    /// rows from a different drafter lane (e.g. Block Drafter bars under MTP
    /// or Baseline). Cleared on lane change or daemon stop.
    @State private var held = HeldAcceptance()

    /// Tail of the row-lift stagger. The five `TileRow` tiles consume
    /// indices 0…4, so the Acceptance panel picks up at index 5 and
    /// the chain continues through `DecodeChart` and the verify
    /// waterfall - keeping the powering-on read on a single visual
    /// beat rather than three independent reveals.
    static let liftStaggerIndex: Int = 5

    // Keep the page height constant as counters disappear or change depth.
    private static let rowHeight: CGFloat = 47
    private static let rowSpacing: CGFloat = 10
    private static let visibleRows = 3
    private static let chartHeight = CGFloat(visibleRows) * rowHeight + CGFloat(visibleRows - 1) * rowSpacing

    private var motionEnabled: Bool {
        !backend.configuration.performanceLock && !themeStore.reduceMotionPreference
    }

    var body: some View {
        let smoothed = backend.smoothedMetrics
        let sample = backend.inFlight.isEmpty ? (backend.lastCompleted ?? backend.latest) : backend.latest
        let resolved = Self.resolveRows(
            latest: sample,
            inFlight: backend.inFlight,
            drafterLane: changes.value.drafterLane,
            smoothed: smoothed,
            held: held
        )
        let rows = resolved.rows
        let isRunning = backend.daemonState.kind == .running
        let liftAnimation: Animation? = themeStore.reduceMotionPreference
            ? nil
            : Motion.surfaceLiftSpring
        let liftDelay: TimeInterval = themeStore.reduceMotionPreference
            ? 0
            : Double(Self.liftStaggerIndex) * Motion.surfaceLiftStaggerStep

        VStack(alignment: .leading, spacing: 12) {
            header(meanAcceptance: resolved.meanAcceptance, hasRows: !rows.isEmpty)
                .lineLimit(1)
            if isRunning, let note = changes.value.drafterNote {
                Text(verbatim: note)
                    .font(.system(size: 12))
                    .foregroundStyle(Brand.textHighlight.opacity(0.75))
                    .fixedSize(horizontal: false, vertical: true)
            }

            if backend.observedCompletionCount > 0, !rows.isEmpty {
                if rows.count > Self.visibleRows {
                    ScrollView { bars(rows) }
                        .frame(height: Self.chartHeight)
                } else {
                    bars(rows)
                        .frame(height: Self.chartHeight, alignment: .top)
                }
            } else {
                let hint = Self.emptyStateText(
                    blockDrafter: changes.value.drafterLane?.isBlockDrafter ?? changes.value.blockDrafterActive,
                    arMode: isARMode,
                    awaitingFirstResponse: backend.observedCompletionCount == 0
                )
                emptyState(hint ?? "--")
                    .frame(height: Self.chartHeight)
            }
        }
        .padding(Brand.Spacing.s4)
        .background {
            LiftedSurface(
                lifted: isRunning,
                cornerRadius: Brand.Radii.l,
                animation: liftAnimation,
                delay: liftDelay
            )
        }
        .onChange(of: resolved.held) { _, nextHeld in
            if held != nextHeld { held = nextHeld }
        }
        .onChange(of: backend.daemonState.kind) { _, kind in
            if kind == .stopped || kind == .crashed { held = HeldAcceptance() }
        }
    }

    @ViewBuilder
    private func header(meanAcceptance: Double?, hasRows: Bool) -> some View {
        HStack(spacing: 8) {
            Text(tr("ACCEPTANCE"))
                .font(.system(size: 11, weight: .heavy, design: .monospaced))
                .tracking(3)
                .foregroundStyle(Brand.textHighlight)
                .accessibilityHidden(true)
            if let drafterLane = changes.value.drafterLane {
                Text(verbatim: drafterLane.label.uppercased())
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .tracking(1)
                    .foregroundStyle(Brand.textHighlight.opacity(0.55))
                    .lineLimit(1)
            }
            Spacer()
            if backend.observedCompletionCount > 0,
               hasRows,
               let meanAcceptance {
                Text(tr("mean P=%@", Format.percent(meanAcceptance)))
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(Brand.textHighlight.opacity(0.65))
                    .contentTransition(.numericText())
            }
        }
    }

    private func bars(_ rows: [AcceptanceRow]) -> some View {
        VStack(spacing: Self.rowSpacing) {
            ForEach(rows) { row in
                bar(label: row.label, rate: row.rate, accepted: row.accepted,
                    drafted: row.drafted, meanProbability: row.meanProbability)
            }
        }
    }

    @ViewBuilder
    private func bar(label: String, rate: Double, accepted: Int, drafted: Int, meanProbability: Double?) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(label)
                    .font(.system(size: 12, weight: .heavy, design: .rounded))
                    .foregroundStyle(Brand.textHighlight)
                Spacer()
                Text(verbatim: "\(Format.percent(rate)) (\(accepted)/\(drafted))")
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(Brand.textHighlight.opacity(0.85))
                    .frame(minWidth: 96, alignment: .trailing)
                    .contentTransition(.numericText())
            }
            GeometryReader { proxy in
                let fill = Self.barFill(rate: rate, track: proxy.size.width, scale: displayScale)
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Brand.separator)
                    Capsule()
                        .fill(barGradient(rate: rate))
                        .frame(width: fill.width)
                        // Gated like the Live tab's other motion: under
                        // Performance mode or Reduce Motion the bar moves
                        // without the 0.3 s glide restarted on every update.
                        .animation(motionEnabled ? Motion.metricBar : nil, value: fill)
                }
            }
            .frame(height: 10)
            Text(meanProbability.map { tr("mean P=%@", Format.percent($0)) } ?? " ")
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(Brand.textHighlight.opacity(0.45))
                .lineLimit(1)
                .frame(height: 11, alignment: .leading)
                .contentTransition(.numericText())
        }
        .frame(minHeight: Self.rowHeight, alignment: .top)
    }

    /// Where a bar's fill ends and which tone it wears: what the glide is
    /// keyed on. The rate moves in its third decimal with every progress
    /// frame, five times a second, and keyed on the rate the 0.3 s glide
    /// was restarted for each of those, for moves no pixel showed. The
    /// fill ends on a whole device pixel, so the bar glides when that pixel
    /// moves (or the tone changes) and rests otherwise.
    struct BarFill: Equatable {
        let width: CGFloat
        let tone: Int
    }

    static func barFill(rate: Double, track: CGFloat, scale: CGFloat) -> BarFill {
        let pixels = max(1, scale)
        let width = (track * max(0, min(1, rate)) * pixels).rounded() / pixels
        return BarFill(width: width, tone: rate >= 0.9 ? 3 : rate >= 0.7 ? 2 : rate >= 0.5 ? 1 : 0)
    }

    /// Acceptance bar palette - tonal chrome instead of the V0 "blue
    /// vs warm" split. The high band reads as polished chrome, the
    /// upper-mid as warm steel, then the warning amber + danger red
    /// for the failing bands. Distinguished by warmth, not hue.
    private func barGradient(rate: Double) -> LinearGradient {
        if rate >= 0.9 {
            return Brand.chromeAccent
        }
        if rate >= 0.7 {
            return LinearGradient(
                colors: [Brand.accentWarm, Brand.accentWarm.opacity(0.65)],
                startPoint: .leading,
                endPoint: .trailing
            )
        }
        let amber = LinearGradient(
            colors: [Brand.warning.opacity(0.95), Brand.warning.opacity(0.6)],
            startPoint: .leading,
            endPoint: .trailing
        )
        return rate >= 0.5 ? amber : LinearGradient(
            colors: [Brand.danger.opacity(0.85), Brand.danger.opacity(0.55)],
            startPoint: .leading,
            endPoint: .trailing
        )
    }

    private func emptyState(_ hint: String) -> some View {
        Text(hint)
            .font(.callout)
            .foregroundStyle(Brand.textHighlight.opacity(0.6))
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// The line shown in place of the bars, or nil for none. The two
    /// "after your first response" lines stand only until that response:
    /// past it they would sit beside the live mean P and contradict it.
    /// S-Mode can run native MTP. Only name a reported block drafter.
    static func emptyStateText(
        blockDrafter: Bool,
        arMode: Bool,
        awaitingFirstResponse: Bool
    ) -> String? {
        if blockDrafter {
            return awaitingFirstResponse
                ? tr("Block drafter acceptance appears after your first response.")
                : nil
        }
        if arMode {
            return tr("MTP acceptance appears when draft depth is on.")
        }
        return awaitingFirstResponse
            ? tr("Counters appear after your first MTP response.")
            : nil
    }

    private var isARMode: Bool {
        if let drafterLane = changes.value.drafterLane {
            return drafterLane == .baseline
        }
        let candidates = [
            backend.latest?.values["generation_mode"]?.stringValue,
            backend.settings?.generationMode,
            backend.health?.generationMode,
        ]
        return candidates.contains { value in
            value?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "ar"
        }
    }

    struct AcceptanceRow: Identifiable, Equatable {
        let label: String
        let accepted: Int
        let drafted: Int
        let rate: Double
        let meanProbability: Double?

        var id: String { label }
    }

    struct HeldAcceptance: Equatable {
        var rows: [AcceptanceRow] = []
        var lane: DrafterLaneReadout.LaneKind? = nil
        var meanAcceptance: Double? = nil
    }

    private static func matchesInFlight(_ latest: MetricsLatest, inFlight: [InFlightRequest]) -> Bool {
        if let rid = latest.values["request_id"]?.stringValue, !rid.isEmpty {
            return inFlight.contains { $0.requestId == rid }
        }
        return latest.values["dashboard_progress_published"]?.boolValue == true
    }

    /// Build rendered rows and updated same-lane hold state. Clears held rows
    /// on Baseline or any cross-lane switch, suppresses stale means when the
    /// sample supplies none, and keeps same-lane anti-flicker on empty frames.
    static func resolveRows(
        latest: MetricsLatest?,
        inFlight: [InFlightRequest],
        drafterLane: DrafterLaneReadout?,
        smoothed: SmoothedMetrics,
        held: HeldAcceptance
    ) -> (rows: [AcceptanceRow], meanAcceptance: Double?, held: HeldAcceptance) {
        let activeLane = drafterLane?.laneKind
        if activeLane == .baseline {
            return ([], nil, HeldAcceptance())
        }
        let latestLane = DrafterLaneReadout.fromTurn(latest)?.laneKind
        var liveRows: [AcceptanceRow] = []
        var liveMean: Double? = nil
        if let latest {
            let matchesActive = !inFlight.isEmpty && matchesInFlight(latest, inFlight: inFlight)
            let laneConflicts = (activeLane != nil && latestLane != nil && latestLane != activeLane)
                || (!inFlight.isEmpty && !matchesActive && (activeLane == nil || latestLane != activeLane))
            let counters = laneConflicts ? [] : latest.acceptanceCounterRows()
            if !counters.isEmpty {
                let smoothedRates = smoothed.acceptanceRateByDepth
                let sampleMeans = latest.meanAcceptByDepth ?? []
                let smoothedMeans = smoothed.meanAcceptByDepth
                let useSmoothedMeans = !sampleMeans.isEmpty && smoothedMeans.count == sampleMeans.count
                // Per-position counters are renamed; the one-row total keeps "ALL".
                let isBlock = (latestLane ?? activeLane) == .blockDrafter
                let total = tr("ALL")
                liveRows = counters.enumerated().map { idx, counter in
                    let smoothedRate = smoothedRates.count == counters.count
                        ? smoothedRates[idx]
                        : counter.rate
                    let mean: Double?
                    if counter.label == total || sampleMeans.isEmpty {
                        mean = nil
                    } else if useSmoothedMeans {
                        mean = smoothedMeans[idx]
                    } else {
                        mean = sampleMeans.indices.contains(idx) ? sampleMeans[idx] : nil
                    }
                    return AcceptanceRow(
                        label: isBlock && counter.label != total
                            ? BlockDrafterReadout.positionLabel(idx)
                            : counter.label,
                        accepted: counter.accepted,
                        drafted: counter.drafted,
                        rate: smoothedRate,
                        meanProbability: mean
                    )
                }
                if !sampleMeans.isEmpty {
                    liveMean = useSmoothedMeans
                        ? smoothed.meanAcceptance
                        : sampleMeans.reduce(0.0, +) / Double(sampleMeans.count)
                }
            }
        }
        if !liveRows.isEmpty {
            let rowLane = activeLane ?? latestLane
            return (liveRows, liveMean, HeldAcceptance(rows: liveRows, lane: rowLane, meanAcceptance: liveMean))
        }
        if !held.rows.isEmpty, let heldLane = held.lane, let activeLane, heldLane == activeLane {
            return (held.rows, held.meanAcceptance, held)
        }
        return ([], nil, HeldAcceptance())
    }
}
