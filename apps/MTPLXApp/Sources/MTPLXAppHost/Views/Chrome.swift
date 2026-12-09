import SwiftUI
import MTPLXAppCore

// MARK: - DaemonStatePill

/// Compact status chip showing what the daemon is currently doing. Lives
/// in the top chrome strip.
struct DaemonStatePill: View {
    let state: DaemonState

    var body: some View {
        let kind = state.kind
        let detail = state.detail
        return HStack(spacing: 6) {
            stateDot
                .frame(width: 8, height: 8)
            Text(kind.label.uppercased())
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .tracking(1.5)
            if let detail {
                Text(verbatim: "·")
                    .foregroundStyle(Brand.textHighlight.opacity(0.4))
                Text(detail)
                    .font(.caption2)
                    .foregroundStyle(Brand.textHighlight.opacity(0.65))
                    .lineLimit(1)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(
            Capsule(style: .continuous)
                .fill(tint.opacity(0.18))
                .overlay(
                    Capsule(style: .continuous)
                        .strokeBorder(tint.opacity(0.45), lineWidth: 0.75)
                )
        )
        .foregroundStyle(tint)
        .help(helpText)
    }

    private var tint: Color {
        switch state.kind {
        case .running: Brand.success
        case .starting, .warming, .stopping: Brand.warning
        case .degraded, .crashed: Brand.danger
        case .stopped: Brand.textHighlight.opacity(0.7)
        }
    }

    @ViewBuilder
    private var stateDot: some View {
        switch state.kind {
        case .starting, .warming, .stopping:
            ProgressView()
                .controlSize(.mini)
                .scaleEffect(0.55)
                .tint(tint)
        case .running:
            Circle()
                .fill(tint)
                .shadow(color: tint.opacity(0.55), radius: 3)
        default:
            Circle().fill(tint)
        }
    }

    private var helpText: String {
        switch state {
        case .stopped: tr("MTPLX is not running.")
        case .starting: tr("Spawning the hidden mtplx serve process.")
        case .warming: tr("MTPLX is up, checking health.")
        case .running: tr("MTPLX healthy.")
        case .degraded(let msg): tr("Degraded: %@", msg)
        case .stopping: tr("Shutting down.")
        case .crashed(let status?): tr("Crashed with status %@.", String(status))
        case .crashed: tr("Crashed.")
        }
    }
}

// MARK: - RunningIndicator
//
// The engine's state in the top strip, drawn in the strip's own ink: one
// small ring and the state's name. No traffic-light colours. The ring's
// shape carries the state, so it reads the same in Dark, in Light and
// without colour vision:
//
//   stopped                      an empty hairline ring, quiet type
//   starting, warming, stopping  an arc travelling that ring
//   running                      the ring with a solid core, bright type
//   degraded, crashed            a warning triangle in the danger tone
//
// The mark keeps one fixed slot, so the name beside it never moves when
// the mark changes. The words come from `DaemonStatusBadge` (issue #528):
// a running engine whose live stats dropped keeps the running mark and
// reads "Running · reconnecting live stats", never "Offline" or
// "Degraded".
struct RunningIndicator: View {
    let daemonState: DaemonState
    let connectionState: MetricsConnectionState

    /// The app's motion gate: off under Reduce Motion (the system's or
    /// the app's) and in Performance mode. The arc then rests and a state
    /// change cuts.
    @SModeMotion private var motionAllowed

    /// What the ring draws. The engine's own state decides it: live stats
    /// that dropped change the words, never the mark.
    enum Mark: Equatable {
        case idle, working, live, fault

        init(_ state: DaemonState) {
            switch state {
            case .stopped: self = .idle
            case .starting, .warming, .stopping: self = .working
            case .running: self = .live
            case .degraded, .crashed: self = .fault
            }
        }

        /// The name's ink: bright while the engine serves or needs the
        /// user, quiet while it rests or is on its way.
        var ink: Color {
            switch self {
            case .idle, .working: Brand.typeSecondary
            case .live, .fault: Brand.typeHi
            }
        }
    }

    var body: some View {
        let badge = DaemonStatusBadge(
            daemonState: daemonState,
            connectionState: connectionState
        )
        let mark = Mark(daemonState)
        HStack(spacing: 6) {
            RunningIndicatorMark(mark: mark, spins: motionAllowed)
                .accessibilityHidden(true)
            Self.label(badge.label, ink: mark.ink)
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .tracking(0.5)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .animation(motionAllowed ? .smooth(duration: 0.25) : nil, value: mark)
        .help(badge.help)
    }

    /// The state's name in `ink`. A note after the interpunct ("Running ·
    /// reconnecting live stats") steps down a tone, so the engine's state
    /// stays the first thing read. One `Text`, so assistive tools still
    /// read the whole label.
    static func label(_ text: String, ink: Color) -> Text {
        guard let note = text.range(of: " \u{00B7} ") else {
            return Text(text).foregroundStyle(ink)
        }
        return Text(text[..<note.lowerBound]).foregroundStyle(ink)
            + Text(text[note.lowerBound...]).foregroundStyle(Brand.typeSecondary)
    }
}

/// The ring itself, centred in a fixed slot.
private struct RunningIndicatorMark: View {
    let mark: RunningIndicator.Mark
    let spins: Bool

    private static let slot: CGFloat = 12
    private static let diameter: CGFloat = 9
    private static let secondsPerTurn = 1.1

    var body: some View {
        ZStack {
            switch mark {
            case .idle:
                ring(Brand.typeTertiary)
            case .working:
                ring(Brand.separatorStrong)
                if spins {
                    // The angle comes from the clock, so a re-render
                    // never restarts the turn.
                    TimelineView(.animation(minimumInterval: 1.0 / 60)) { context in
                        arc.rotationEffect(Self.angle(at: context.date))
                    }
                } else {
                    arc.rotationEffect(.degrees(-90))
                }
            case .live:
                ring(Brand.typeHi)
                Circle()
                    .fill(Brand.typeHi)
                    .frame(width: 4, height: 4)
                    .transition(.scale(scale: 0.2).combined(with: .opacity))
            case .fault:
                Image(systemName: "exclamationmark.triangle")
                    .font(.system(size: 10, weight: .semibold))
                    .symbolRenderingMode(.monochrome)
                    .foregroundStyle(Brand.danger)
            }
        }
        .frame(width: Self.slot, height: Self.slot)
    }

    private func ring(_ ink: Color) -> some View {
        Circle()
            .strokeBorder(ink, lineWidth: Brand.hairlineHeavy)
            .frame(width: Self.diameter, height: Self.diameter)
    }

    /// Three tenths of the ring, on the ring's own centre line.
    private var arc: some View {
        Circle()
            .inset(by: Brand.hairlineHeavy / 2)
            .trim(from: 0, to: 0.3)
            .stroke(Brand.typeSecondary, style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
            .frame(width: Self.diameter, height: Self.diameter)
    }

    private static func angle(at date: Date) -> Angle {
        let turn = date.timeIntervalSinceReferenceDate
            .truncatingRemainder(dividingBy: secondsPerTurn) / secondsPerTurn
        return .degrees(turn * 360 - 90)
    }
}

// MARK: - ProfilePill

struct ProfilePill: View {
    let profile: DynamicObject?
    let model: String?

    var body: some View {
        let name = profile?.profileName ?? "--"
        let family = profile?.profileFamily
        return HStack(spacing: 6) {
            Image(systemName: "speedometer")
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(name.capitalized)
                .font(.caption.weight(.medium))
            if let family, family != name {
                Text(verbatim: "·")
                    .foregroundStyle(.tertiary)
                Text(family)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(
            Capsule(style: .continuous)
                .fill(.thinMaterial)
                .overlay(
                    Capsule(style: .continuous)
                        .strokeBorder(Color.mtplxSeparator, lineWidth: 0.5)
                )
        )
        .help(model ?? tr("Active profile"))
    }
}

// MARK: - PerformanceLockToggle

/// Toggle that flips Performance Lock at the configuration level. When
/// on: SSE cadence drops to 1000 ms and the UI suppresses every animation.
/// Critical for the thermal-rule compliance story.
///
/// V1 fix: stream-cadence-only change ⇒ no daemon restart. Just save the
/// new configuration locally and reopen the metrics stream with the
/// updated interval.
struct PerformanceLockToggle: View {
    @EnvironmentObject private var backend: MTPLXBackendStore
    @State private var isUpdating = false

    var body: some View {
        let active = backend.configuration.performanceLock
        Button {
            apply(!active)
        } label: {
            HStack(spacing: 6) {
                Image(systemName: active ? "lock.fill" : "lock.open")
                    .symbolRenderingMode(.hierarchical)
                    .font(.system(size: 11, weight: .medium))
                Text(active ? tr("Locked") : tr("Lock"))
                    .font(.system(size: 11, weight: .heavy, design: .monospaced))
                    .tracking(1)
                if isUpdating {
                    ProgressView().controlSize(.mini)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(
                Capsule(style: .continuous)
                    .fill(active ? Brand.warning.opacity(0.18) : Color.clear)
                    .overlay(
                        Capsule(style: .continuous)
                            .strokeBorder(
                                active ? Brand.warning.opacity(0.55) : Brand.separator,
                                lineWidth: 0.75
                            )
                    )
            )
            .foregroundStyle(active ? Brand.warning : Brand.textHighlight)
        }
        .buttonStyle(.plain)
        .disabled(isUpdating)
        .help(
            active
                ? tr("Performance Lock is on: 1 Hz polling, animations paused.")
                : tr("Pauses animations and slows live stats so the model keeps the GPU.")
        )
    }

    private func apply(_ next: Bool) {
        isUpdating = true
        var config = backend.configuration
        config.performanceLock = next
        do {
            try backend.saveSettings(config)
            backend.startMetricsStream()
        } catch {
            // The save is best-effort; the SSE restart still picks up the
            // new in-memory configuration.
            backend.startMetricsStream()
        }
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(200))
            isUpdating = false
        }
    }
}

// MARK: - DaemonControls

/// Start / stop / restart trio for the top chrome strip. Buttons enable
/// or disable based on daemon state so users can't double-start or stop
/// an idle daemon.
struct DaemonControls: View {
    @EnvironmentObject private var backend: MTPLXBackendStore
    @EnvironmentObject private var stopCoordinator: AppStopCoordinator

    var body: some View {
        HStack(spacing: 6) {
            LaunchButton(
                backend: backend,
                daemonState: backend.daemonState
            )
            ControlButton(
                systemImage: "arrow.clockwise",
                tint: Brand.accent,
                enabled: canStop,
                help: tr("Restart MTPLX with the last target.")
            ) {
                Task {
                    await stopCoordinator.stopAll(reason: "top_chrome_restart")
                    await backend.startDaemon()
                }
            }
        }
    }

    private var canStop: Bool {
        switch backend.daemonState {
        case .running, .warming, .degraded: true
        default: false
        }
    }
}

// MARK: - ControlButton

/// Compact icon-only button used by DaemonControls. Chrome-bezeled, tint
/// matches semantic action (Start = success, Stop = warning, Restart =
/// chrome). Disabled state fades to a muted gray.
struct ControlButton: View {
    let systemImage: String
    let tint: Color
    let enabled: Bool
    let help: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(enabled ? tint : Brand.textHighlight.opacity(0.35))
                .frame(width: 26, height: 22)
                .background(
                    Capsule(style: .continuous)
                        .stroke(
                            enabled ? tint.opacity(0.45) : Brand.separator,
                            lineWidth: 0.75
                        )
                )
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
        .help(help)
        .accessibilityLabel(help)
    }
}

// MARK: - MemoryGuardBanner

/// Memory governor banner (issue #305). The pressure LEVEL alone only says
/// the allocator ran close to its limit for a tick - the guard is
/// edge-triggered, defers while busy, and protects the active session, so
/// warning ticks during prefill spikes usually shed nothing. The banner
/// claims shedding only when the guard's event ring shows a recent shed
/// (2026-08-28: the shedding copy showed on every prefill-boundary tick
/// with an empty ring, teaching the user that the banner CAUSES the
/// acceptance-register dips it merely coincides with). Critical always
/// acts, so its copy is unconditional.
struct MemoryGuardBanner: View {
    let pressureLevel: Int
    let recentShed: Bool
    /// "macos" = system-wide pressure (often another process allocating);
    /// "allocator" = this engine's Metal footprint near its limit; nil on
    /// pre-2.10 daemons. Lets the warning copy name the actual culprit
    /// (2026-08-28 A/B receipt: an external 26 GB allocation storm dropped
    /// decode 65→22 tok/s with the engine's guard doing nothing at all -
    /// the old copy blamed the engine for weather it didn't make).
    let pressureSource: String?
    let plan: MemoryPlanStatus?

    var body: some View {
        if pressureLevel >= 2 {
            let critical = pressureLevel >= 4
            let tint = critical ? Brand.danger : Brand.warning
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "memorychip")
                    .font(.title3)
                    .foregroundStyle(tint)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title(critical: critical))
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(tint)
                    Text(message(critical: critical))
                        .font(.caption)
                        .foregroundStyle(Brand.textHighlight.opacity(0.75))
                }
                Spacer()
            }
            .padding(12)
            .background {
                RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                    .fill(tint.opacity(0.12))
                    .overlay {
                        RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                            .strokeBorder(tint.opacity(0.45), lineWidth: Brand.hairlineStrong)
                    }
            }
        }
    }

    private var externalSource: Bool { pressureSource == "macos" }
    /// Daemon could not attribute the pressure (allocator probe bailed):
    /// neither "another process" nor "the allocator" can be claimed.
    private var unknownSource: Bool { pressureSource == "unknown" }

    private func title(critical: Bool) -> String {
        if critical { return tr("Critical memory pressure") }
        if recentShed { return tr("Memory pressure: engine shedding caches") }
        return externalSource ? tr("System memory pressure") : tr("Memory running high")
    }

    private func message(critical: Bool) -> String {
        var text: String
        if critical {
            text = tr("Caches were cleared to avoid swap. The next turn reloads from SSD.")
        } else if recentShed {
            text = tr("Memory is tight. Saved chats moved to SSD and take a few seconds to resume.")
        } else if externalSource {
            text = tr("Another app is using a lot of memory. Speed may dip until it settles.")
        } else if unknownSource {
            text = tr("Memory is tight. Caches move to SSD before the Mac swaps.")
        } else {
            text = tr("Memory peaked briefly while reading the prompt. Nothing was lost.")
        }
        if let plan,
           plan.contextOvercommitted == true,
           let resolved = plan.contextWindowResolved,
           let fit = plan.contextWindowFit
        {
            text += tr(" Context window %@ exceeds this Mac's fit of %@ tokens. Lower it to stop this recurring.", resolved.formatted(), fit.formatted())
        }
        return text
    }
}

// MARK: - SSDLowDiskBanner

/// The SSD cache is short of disk: it may skip saves (low) or has stopped
/// saving (full). Driven by the SSD tier's `/health` stats; saved copies
/// stay, so a warm restore still works, but new progress may be read again.
struct SSDLowDiskBanner: View {
    let notice: SSDLowDiskNotice

    var body: some View {
        let tint = notice.severity == .full ? Brand.danger : Brand.warning
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "externaldrive.badge.exclamationmark")
                .font(.title3)
                .foregroundStyle(tint)
            VStack(alignment: .leading, spacing: 2) {
                Text(notice.title)
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(tint)
                Text(notice.message)
                    .font(.caption)
                    .foregroundStyle(Brand.textHighlight.opacity(0.75))
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
        }
        .padding(12)
        .background {
            RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                .fill(tint.opacity(0.12))
                .overlay {
                    RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                        .strokeBorder(tint.opacity(0.45), lineWidth: Brand.hairlineStrong)
                }
        }
    }
}

// MARK: - ThermalPressureBanner

/// macOS holds the Mac at heavy thermal pressure or worse and slows the GPU:
/// one plain line, so a decode speed that falls while the engine does the
/// same work has its cause on screen. Driven by `/health`
/// `thermal_pressure` (`ThermalPressureNotice`).
struct ThermalPressureBanner: View {
    let notice: ThermalPressureNotice

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: "thermometer.high")
                .font(.callout)
                .foregroundStyle(Brand.warning)
            Text(notice.message)
                .font(.caption)
                .foregroundStyle(Brand.textHighlight.opacity(0.75))
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background {
            RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                .fill(Brand.warning.opacity(0.08))
                .overlay {
                    RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                        .strokeBorder(Brand.warning.opacity(0.35), lineWidth: Brand.hairlineStrong)
                }
        }
        .accessibilityElement(children: .combine)
    }
}

// MARK: - RereadExplanationText

/// Why a prompt is read again, in plain sentences, while the prefill runs
/// (the server's `reread`; `CacheExplanation.rereadSentences`).
struct RereadExplanationText: View {
    let reread: PrefillReread
    let ssd: SSDLowDiskNotice?

    var body: some View {
        Text(CacheExplanation.rereadLine(reread, ssd: ssd))
            .font(.caption)
            .foregroundStyle(Brand.warning)
            .fixedSize(horizontal: false, vertical: true)
            .lineLimit(3)
    }
}

// MARK: - ConnectionIssueBanner

/// Top-of-window banner when the SSE connection is reconnecting or failed.
struct ConnectionIssueBanner: View {
    let state: MetricsConnectionState

    var body: some View {
        if let message {
            HStack(spacing: 10) {
                Image(systemName: "antenna.radiowaves.left.and.right.slash")
                    .font(.callout)
                    .foregroundStyle(Brand.danger)
                Text(message)
                    .font(.system(.callout, design: .monospaced))
                    .foregroundStyle(Brand.textHighlight)
                Spacer()
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(Brand.danger.opacity(0.14))
            .overlay(
                Rectangle()
                    .fill(Brand.danger.opacity(0.35))
                    .frame(height: 0.5),
                alignment: .bottom
            )
        }
    }

    private var message: String? {
        switch state {
        case .reconnecting(let n): tr("Stream reconnecting (attempt #%lld)…", n)
        case .failed(let m): tr("Stream offline: %@", m)
        default: nil
        }
    }
}
