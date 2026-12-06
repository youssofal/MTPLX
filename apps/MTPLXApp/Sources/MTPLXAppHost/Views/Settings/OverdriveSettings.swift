import Combine
import SwiftUI
import MTPLXAppCore

// MARK: - Overdrive telemetry (Settings > Model)
//
// The live half of the Overdrive setting. The control itself is a row in
// `SettingsTab`; this file holds what the daemon reports back on `/health`
// `overdrive`: the GPU clock as macOS runs it, read against the clock
// states this Mac has, the die temperature, the fans, and what the thermal
// guard is doing. Overdrive manages fans and power; the clock is macOS's
// own and is shown as a reading, never as something Overdrive sets.
// Nothing is shown until a daemon reports it, so a daemon without the
// governor leaves the page exactly as it was.

/// What the card shows, worked out from the daemon's report. Kept apart
/// from the view so the wording and the numbers can be checked without
/// drawing anything.
struct OverdriveReadout: Equatable {
    struct RungReadout: Equatable, Identifiable {
        let rung: OverdriveHealth.Rung
        /// The rung's clock, grouped: "1,610".
        let value: String
        /// The clock state the sampled clock is in now.
        let active: Bool

        var id: String { rung.rawValue }

        var label: String {
            switch rung {
            case .floor: return tr("Floor")
            case .mid: return tr("Mid")
            case .max: return tr("Max")
            }
        }
    }

    /// The sampled GPU clock in MHz, grouped: "1,480". Nil without a sample.
    let clock: String?
    /// Where the sample sits between the floor and the top rung, 0...1.
    let clockFraction: Double?
    /// The detected ladder, lowest rung first.
    let rungs: [RungReadout]
    /// Die temperature in whole degrees Celsius: "71".
    let dieTemperature: String?
    /// Fan speed, grouped: "3,200".
    let fanRPM: String?
    /// The thermal guard's state in plain words: "Nominal", "Stepped down
    /// to Mid". A state the app has no wording for is shown as the daemon
    /// wrote it.
    let guardState: String?
    let guardLevel: OverdriveHealth.GuardLevel
    /// A desktop Mac, where the guard rarely has to act.
    let showsDesktopNote: Bool
    /// The daemon cannot manage cooling on this Mac.
    let unsupported: Bool
    /// The daemon's own reason, shown as written.
    let reason: String?

    /// Nil when the daemon reports nothing, so no row is drawn.
    init?(_ health: OverdriveHealth?) {
        guard let health, health.hasTelemetry else { return nil }
        // Lit from the sample, not from the governor's step: macOS picks
        // the clock, and the card reports where it is.
        let activeRung = health.sampledRung
        clock = health.gpuFreqMHz.map { Format.integer($0.rounded()) }
        clockFraction = health.clockFraction
        rungs = health.ladder.map { step in
            RungReadout(
                rung: step.rung,
                value: Format.integer(step.mhz.rounded()),
                active: step.rung == activeRung
            )
        }
        dieTemperature = health.dieTempC.map {
            String(format: "%.0f", locale: L10n.language.locale, $0)
        }
        fanRPM = health.fanRPM.map { Format.integer($0) }
        guardState = Self.guardWording(health)
        guardLevel = health.guardLevel
        unsupported = !health.isSupported
        // The note is about a governor that is running; an unsupported Mac
        // gets the plain reason instead.
        showsDesktopNote = health.isDesktopChassis && health.isSupported
        reason = health.reason
    }

    /// The guard's five states in the app's own words.
    private static func guardWording(_ health: OverdriveHealth) -> String? {
        switch health.thermalGuardState?.lowercased() {
        case "inactive": return tr("Inactive")
        case "normal": return tr("Nominal")
        case "step_down_mid": return tr("Stepped down to %@", tr("Mid"))
        case "step_down_floor": return tr("Stepped down to %@", tr("Floor"))
        case "emergency_released": return tr("Back on Apple's defaults")
        default: return health.thermalGuardDisplay
        }
    }

    /// One line for a Mac the daemon cannot drive: the plain statement,
    /// then the daemon's reason when it gave one.
    var unsupportedMessage: String {
        let base = tr("Overdrive is not available on this Mac.")
        guard let reason, !reason.isEmpty else { return base }
        return base + " " + reason
    }
}

/// The monospaced telemetry card: the sampled clock as the headline number
/// with its place among this Mac's clock states, the state it is in lit,
/// the die temperature and fans beside them, and the guard's state as a pill.
struct OverdriveTelemetryCard: View {
    let readout: OverdriveReadout
    var motionEnabled: Bool = true

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            // A Mac the daemon cannot manage has no clock and no guard to
            // head: it gets the plain line below and nothing else.
            if readout.clock != nil || readout.guardState != nil || !readout.rungs.isEmpty {
                HStack(alignment: .center, spacing: 8) {
                    microLabel(tr("GPU clock"))
                    Spacer(minLength: 8)
                    guardPill
                }
            }
            if let clock = readout.clock {
                HStack(alignment: .firstTextBaseline, spacing: 5) {
                    Text(verbatim: clock)
                        .font(.system(size: 20, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(Brand.typeHi)
                    Text(verbatim: "MHz")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Brand.typeTertiary)
                }
                .accessibilityElement(children: .combine)
            }
            if let fraction = readout.clockFraction {
                clockBar(fraction)
            }
            if !readout.rungs.isEmpty || readout.dieTemperature != nil || readout.fanRPM != nil {
                FlowLayout(spacing: 16) {
                    ForEach(readout.rungs) { rung in
                        stat(label: rung.label, value: rung.value, unit: "MHz", lit: rung.active)
                    }
                    if let dieTemperature = readout.dieTemperature {
                        stat(label: tr("Die temperature"), value: dieTemperature, unit: "°C")
                    }
                    if let fanRPM = readout.fanRPM {
                        stat(label: tr("Fans"), value: fanRPM, unit: tr("rpm"))
                    }
                }
            }
            if readout.unsupported {
                note(readout.unsupportedMessage)
            } else if readout.showsDesktopNote {
                note(tr("Desktop Macs such as Mac Studio have more cooling headroom, so the thermal guard rarely needs to step in."))
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background {
            RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                .fill(Brand.wash.opacity(0.03))
                .overlay {
                    RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                        .strokeBorder(Brand.separator, lineWidth: Brand.hairline)
                }
        }
    }

    private func microLabel(_ text: String) -> some View {
        Text(text.uppercased())
            .font(.system(size: 9.5, weight: .heavy, design: .monospaced))
            .tracking(1.2)
            .foregroundStyle(Brand.typeTertiary)
    }

    private func note(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 11))
            .foregroundStyle(Brand.typeTertiary)
            .fixedSize(horizontal: false, vertical: true)
    }

    /// One reading: a small label over its value and unit. The clock state
    /// the sample is in is drawn at full strength with a dot before its label.
    private func stat(label: String, value: String, unit: String, lit: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                if lit {
                    Circle()
                        .fill(Brand.accentChrome)
                        .frame(width: 5, height: 5)
                }
                microLabel(label)
            }
            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(verbatim: value)
                    .font(.system(size: 12, weight: lit ? .semibold : .medium, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(lit ? Brand.typeHi : Brand.typeBody)
                Text(verbatim: unit)
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(Brand.typeTertiary)
            }
        }
        .accessibilityElement(children: .combine)
    }

    /// The clock's place between the floor and the top rung.
    private func clockBar(_ fraction: Double) -> some View {
        GeometryReader { proxy in
            ZStack(alignment: .leading) {
                Capsule(style: .continuous)
                    .fill(Brand.wash.opacity(0.08))
                Capsule(style: .continuous)
                    .fill(Brand.accentChrome)
                    .frame(width: max(4, proxy.size.width * fraction))
            }
        }
        .frame(height: 4)
        .animation(motionEnabled ? Motion.metricBar : nil, value: fraction)
        .accessibilityHidden(true)
    }

    private var guardTint: Color {
        switch readout.guardLevel {
        case .nominal: return Brand.success
        case .steppedDown: return Brand.warning
        case .tripped: return Brand.danger
        case .inactive, .unknown: return Brand.typeSecondary
        }
    }

    @ViewBuilder
    private var guardPill: some View {
        if let state = readout.guardState {
            HStack(spacing: 5) {
                Circle()
                    .fill(guardTint)
                    .frame(width: 5, height: 5)
                Text(tr("Thermal guard"))
                    .foregroundStyle(Brand.typeTertiary)
                Text(verbatim: state)
                    .foregroundStyle(guardTint)
            }
            .font(.system(size: 10, weight: .semibold, design: .monospaced))
            .lineLimit(1)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background {
                Capsule(style: .continuous)
                    .strokeBorder(guardTint.opacity(0.35), lineWidth: Brand.hairline)
            }
            .accessibilityElement(children: .combine)
        }
    }
}

// MARK: - Isolated live row
//
// Subscribes to one Equatable slice of the backend, like the other live
// rows on the Settings page, so a health poll redraws this row only when
// what it shows changed and never the page around it.

@MainActor
private final class SettingsOverdriveProjection: ObservableObject {
    @Published private(set) var readout: OverdriveReadout?

    private weak var backend: MTPLXBackendStore?
    private var cancellable: AnyCancellable?
    private var refreshPending = false

    init(backend: MTPLXBackendStore) {
        self.backend = backend
        readout = OverdriveReadout(backend.health?.overdrive)
        cancellable = backend.objectWillChange.sink { [weak self] _ in
            self?.scheduleRefresh()
        }
    }

    private func scheduleRefresh() {
        guard !refreshPending else { return }
        refreshPending = true
        Task { @MainActor [weak self] in
            await Task.yield()
            guard let self else { return }
            refreshPending = false
            guard let backend else { return }
            let next = OverdriveReadout(backend.health?.overdrive)
            if next != readout {
                readout = next
            }
        }
    }
}

struct SettingsOverdriveTelemetryRow: View {
    @StateObject private var projection: SettingsOverdriveProjection
    @EnvironmentObject private var themeStore: ThemeStore

    @MainActor
    init(backend: MTPLXBackendStore) {
        _projection = StateObject(
            wrappedValue: SettingsOverdriveProjection(backend: backend)
        )
    }

    var body: some View {
        if let readout = projection.readout {
            SettingsInfoRow(item: .overdriveMode) {
                OverdriveTelemetryCard(
                    readout: readout,
                    motionEnabled: !themeStore.reduceMotionPreference
                )
            }
        }
    }
}
