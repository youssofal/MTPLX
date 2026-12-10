import Combine
import SwiftUI
import MTPLXAppCore

// MARK: - Overdrive telemetry (Settings > Cooling)
//
// The live half of the cooling tiers. The control itself is the
// `Default | Smart | Max | Overdrive` row in `SettingsTab`; this file holds
// what the daemon reports back on `/health` `overdrive`: the GPU clock as
// macOS runs it, read against the clock states this Mac has, the die
// temperature and the sensor it came from, the fans against their top
// speed, GPU power, macOS thermal pressure, and what the thermal guard is
// doing. Every figure is a reading. Overdrive manages fans and power; the
// clock is macOS's own and the card says so, never that Overdrive sets or
// holds it. Nothing is shown until a daemon reports it, so a daemon
// without the governor leaves the page exactly as it was.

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
            case .floor: return tr("Low")
            case .mid: return tr("Mid")
            case .max: return tr("Max")
            }
        }
    }

    /// The sampled GPU clock in MHz, grouped: "1,480". Nil without a sample.
    let clock: String?
    /// The top clock state in MHz, grouped: "1,610". What `clock` is read
    /// against.
    let clockCeiling: String?
    /// The sample as a share of the top clock state: "92%".
    let clockShare: String?
    /// Where the sample sits between the floor and the top rung, 0...1.
    let clockFraction: Double?
    /// The detected ladder, lowest rung first.
    let rungs: [RungReadout]
    /// Legacy single peak die temperature in whole degrees Celsius: "86".
    let dieTemperature: String?
    /// The sensor `dieTemperature` was read from, as macOS names it: "TCMb".
    let temperatureSensor: String?
    /// Mean live GPU die temperature (`Tg**` avg) in whole degrees Celsius: "73".
    let gpuDieTemperature: String?
    /// Peak SoC/board hotspot temperature (`TCMb`) in whole degrees Celsius: "86".
    let hotspotTemperature: String?
    /// Sensor label for `hotspotTemperature`, e.g. "TCMb".
    let hotspotSensor: String?
    /// Fan speed, grouped: "3,200".
    let fanRPM: String?
    /// The fans' top speed, grouped: "7,826".
    let fanCeiling: String?
    /// GPU power in watts to one decimal: "11.9".
    let gpuPower: String?
    /// macOS thermal pressure in plain words: "Nominal", "Heavy (throttling)".
    let thermalPressure: String?
    /// macOS is slowing the GPU for heat right now.
    let thermalThrottling: Bool
    /// Apple CLTM (`thermalmonitord`) is clamping clocks while High Power Mode
    /// was NOT stepped back by MTPLX's thermal guard.
    let appleCltmActive: Bool
    /// Active CLTM clamp P-state label when reported, e.g. "P3 · 636 MHz".
    let cltmPState: String?
    /// The guard actually stepped `pmset` High Power Mode down (`_mutated == true`)
    /// and still holds the fans at max.
    let highPowerPaused: Bool
    /// When the guard resumes after an over-temperature release.
    let recovery: String?
    /// Shown only on battery at 10% or less, where macOS limits power.
    let lowBatteryNotice: String?
    /// Shown when Overdrive requested High Power Mode but live `pmset`
    /// telemetry confirms it is still off (e.g. passwordless `pmset` unavailable).
    let highPowerModeManualHint: String?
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
    ///
    /// - Parameters:
    ///   - thermalPressureLevel: `/health` `thermal_pressure.level`.
    ///   - fanMaxRPM: the fans' top speed as the app reads it, used when
    ///     the daemon's report does not carry one.
    init?(_ health: OverdriveHealth?, thermalPressureLevel: String? = nil, fanMaxRPM: Int? = nil) {
        guard let health, health.hasTelemetry else { return nil }
        let fanTop = health.fanMaxRPM ?? fanMaxRPM
        // Lit from the sample, not from the governor's step: macOS picks
        // the clock, and the card reports where it is.
        let activeRung = health.sampledRung
        clock = health.gpuFreqMHz.map { Format.integer($0.rounded()) }
        clockCeiling = health.maxFreqMHz.map { Format.integer($0.rounded()) }
        if let sample = health.gpuFreqMHz, let top = health.maxFreqMHz, top > 0 {
            clockShare = Format.percent(min(1, sample / top), fractionDigits: 0)
        } else {
            clockShare = nil
        }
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
        temperatureSensor = health.tempSensor
        gpuDieTemperature = health.gpuTempAvgC.map {
            String(format: "%.0f", locale: L10n.language.locale, $0)
        }
        let rawHotspot = health.socHotspotTempC ?? (health.gpuTempAvgC != nil ? health.dieTempC : nil)
        hotspotTemperature = rawHotspot.map {
            String(format: "%.0f", locale: L10n.language.locale, $0)
        }
        hotspotSensor = health.socHotspotSensor ?? health.tempSensor
        fanRPM = health.fanRPM.map { Format.integer($0) }
        fanCeiling = fanTop.map { Format.integer($0) }
        gpuPower = health.gpuPowerW.map {
            String(format: "%.1f", locale: L10n.language.locale, $0)
        }
        thermalPressure = ThermalPressureWording.label(thermalPressureLevel)
        thermalThrottling = ThermalPressureNotice.isThrottling(thermalPressureLevel)
        cltmPState = health.gpuCltmPState
        let pausedByGuard = health.isHighPowerPausedByGuard
        let fansHeld = pausedByGuard && Self.fansHeldAfterRelease(health, fanMaxRPM: fanTop)
        let cltmActive = health.isAppleCLTMClamped(thermalPressureLevel: thermalPressureLevel)
        highPowerPaused = fansHeld
        appleCltmActive = cltmActive
        if pausedByGuard {
            guardState = fansHeld
                ? tr("High Power paused, fans holding Max")
                : tr("Back on Apple's defaults")
        } else if cltmActive {
            guardState = Self.cltmWording(health)
        } else {
            guardState = Self.guardWording(health)
        }
        if fansHeld, let remaining = health.recoveryRemainingS, remaining > 0 {
            recovery = tr("High Power returns in about %lld s", Int(remaining.rounded(.up)))
        } else {
            recovery = nil
        }
        lowBatteryNotice = health.isOnLowBattery
            ? tr(
                "Battery at %lld%%. macOS limits power until it charges.",
                Int((health.batteryPct ?? 0).rounded())
            )
            : nil
        highPowerModeManualHint = health.needsManualHighPowerMode
            ? tr("High Power Mode is off: turn it on in System Settings > Battery.")
            : nil
        if cltmActive {
            guardLevel = .steppedDown
        } else if pausedByGuard {
            guardLevel = .tripped
        } else if health.thermalGuardState?.lowercased() == "emergency_released",
                  health.powermodePausedByGuard == false,
                  health.emergencyCause?.lowercased() != "sensor_failure"
        {
            guardLevel = .nominal
        } else {
            guardLevel = health.guardLevel
        }
        // On Default cooling the daemon manages nothing and does not look
        // for the fan helper, so its "telemetry only, no fan controller" is
        // not a finding: the card said fan control was missing on a Mac
        // where Setup had just installed it. A Mac without fans is
        // unsupported on every tier, and any other reason is shown as given.
        let helperNotLookedFor = !health.effectiveMode.isEnabled
            && health.controlMode?.lowercased() == "telemetry_only"
            && !health.isFanlessChassis
        unsupported = !health.isSupported && !helperNotLookedFor
        // The note is about a governor that is running; an unsupported Mac
        // gets the plain reason instead.
        showsDesktopNote = health.isDesktopChassis && health.isSupported
        reason = health.reason
    }

    private static func cltmWording(_ health: OverdriveHealth) -> String {
        health.isHighPowerActiveDuringCLTM
            ? tr("Apple thermal throttling (High Power still ON)")
            : tr("macOS thermal throttling active")
    }

    /// The guard's states in plain words when `powermode_paused_by_guard` is
    /// not true. Never emits "High Power paused" unless the daemon actually
    /// stepped `pmset` powermode down (`_mutated == true`).
    private static func guardWording(_ health: OverdriveHealth) -> String? {
        switch health.thermalGuardState?.lowercased() {
        case "inactive", "off": return tr("Inactive")
        case "active": return tr("Active")
        case "normal": return tr("Nominal")
        case "cltm_clamped": return cltmWording(health)
        case "step_down_mid": return tr("Stepped down to %@", tr("Mid"))
        case "step_down_floor": return tr("Stepped down to %@", tr("Low"))
        case "emergency_released":
            if health.powermodePausedByGuard == false,
               health.emergencyCause?.lowercased() != "sensor_failure"
            {
                return tr("Active")
            }
            return tr("Back on Apple's defaults")
        default: return health.thermalGuardDisplay
        }
    }

    /// Whether the fans are still pinned after the guard released. An
    /// over-temperature release gives up High Power Mode and keeps the fans
    /// at full speed to shed the heat; a sensor failure hands both back.
    /// The daemon's stated cause decides. Without one the fans themselves
    /// do: their speed against their top speed, then the fan mode in force,
    /// then the tier the daemon was started with.
    static func fansHeldAfterRelease(_ health: OverdriveHealth, fanMaxRPM: Int?) -> Bool {
        switch health.emergencyCause?.lowercased() {
        case "sensor_failure": return false
        case "overtemp_emergency": return true
        default: break
        }
        if let rpm = health.fanRPM, let top = fanMaxRPM, top > 0 {
            return Double(rpm) >= Double(top) * 0.9
        }
        if let fanMode = health.fanMode {
            return MTPLXFanMode.normalized(fanMode).pinsFansAtMax
        }
        return health.effectiveMode == .max
    }

    /// True when there is at least one reading for the row of small stats.
    var hasStats: Bool {
        !rungs.isEmpty || gpuDieTemperature != nil || hotspotTemperature != nil
            || dieTemperature != nil || fanRPM != nil
            || gpuPower != nil || thermalPressure != nil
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
/// the die temperature, fans, GPU power and thermal pressure beside them,
/// and the guard's state as a pill. Read-only throughout.
struct OverdriveTelemetryCard: View {
    let readout: OverdriveReadout
    var motionEnabled: Bool = true

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            // A Mac the daemon cannot manage has no clock and no guard to
            // head: it gets the plain line below and nothing else.
            if readout.clock != nil || readout.guardState != nil || !readout.rungs.isEmpty {
                HStack(alignment: .center, spacing: 8) {
                    // macOS owns the clock. The card reads it and says so.
                    microLabel(tr("GPU clock") + " \u{00B7} " + tr("set by macOS"))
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
                    Text(verbatim: readout.clockCeiling.map { "/ \($0) MHz" } ?? "MHz")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Brand.typeTertiary)
                    if let share = readout.clockShare {
                        Spacer(minLength: 8)
                        Text(verbatim: share)
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(Brand.typeSecondary)
                    }
                }
                .accessibilityElement(children: .combine)
            } else if readout.guardState != nil || !readout.rungs.isEmpty {
                // The heading is drawn for the guard's state too. Without
                // a sample it says so, never an empty line under "GPU clock".
                Text(tr("Unavailable"))
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundStyle(Brand.typeTertiary)
                    .accessibilityLabel(tr("GPU clock") + ": " + tr("Unavailable"))
            }
            if let fraction = readout.clockFraction {
                clockBar(fraction)
            }
            if readout.hasStats {
                FlowLayout(spacing: 16) {
                    ForEach(readout.rungs) { rung in
                        stat(label: rung.label, value: rung.value, unit: "MHz", lit: rung.active)
                    }
                    if readout.gpuDieTemperature != nil || readout.hotspotTemperature != nil {
                        if let gpuDie = readout.gpuDieTemperature {
                            stat(label: tr("GPU Die"), value: gpuDie, unit: "°C")
                        }
                        if let hotspot = readout.hotspotTemperature {
                            let label = readout.hotspotSensor.map {
                                tr("Peak Board (%@)", $0)
                            } ?? tr("Peak Board")
                            stat(label: label, value: hotspot, unit: "°C")
                        }
                    } else if let dieTemperature = readout.dieTemperature {
                        stat(
                            label: [tr("Die temperature"), readout.temperatureSensor]
                                .compactMap { $0 }
                                .joined(separator: " \u{00B7} "),
                            value: dieTemperature,
                            unit: "°C"
                        )
                    }
                    if let fanRPM = readout.fanRPM {
                        stat(
                            label: tr("Fans"),
                            value: fanRPM,
                            unit: readout.fanCeiling.map { "/ \($0) " + tr("rpm") } ?? tr("rpm")
                        )
                    }
                    if let gpuPower = readout.gpuPower {
                        stat(label: tr("GPU power"), value: gpuPower, unit: "W")
                    }
                    if let thermalPressure = readout.thermalPressure {
                        stat(
                            label: tr("Thermal pressure"),
                            value: thermalPressure,
                            unit: readout.appleCltmActive ? (readout.cltmPState ?? "") : "",
                            tint: readout.thermalThrottling ? Brand.warning : nil
                        )
                    }
                }
            }
            if let recovery = readout.recovery {
                note(recovery)
            }
            if let lowBattery = readout.lowBatteryNotice {
                Label(lowBattery, systemImage: "battery.25percent")
                    .font(.system(size: 11))
                    .foregroundStyle(Brand.typeTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let highPowerHint = readout.highPowerModeManualHint {
                Label(highPowerHint, systemImage: "bolt.circle")
                    .font(.system(size: 11))
                    .foregroundStyle(Brand.warning)
                    .fixedSize(horizontal: false, vertical: true)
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
    private func stat(
        label: String,
        value: String,
        unit: String,
        lit: Bool = false,
        tint: Color? = nil
    ) -> some View {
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
                    .foregroundStyle(tint ?? (lit ? Brand.typeHi : Brand.typeBody))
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
        case .tripped: return readout.highPowerPaused ? Brand.warning : Brand.danger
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
                if !readout.appleCltmActive {
                    Text(tr("Thermal guard"))
                        .foregroundStyle(Brand.typeTertiary)
                }
                Text(verbatim: state)
                    .foregroundStyle(guardTint)
            }
            .font(.system(size: 10, weight: .semibold, design: .monospaced))
            .lineLimit(1)
            .minimumScaleFactor(0.78)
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
        readout = Self.read(backend)
        cancellable = backend.objectWillChange.sink { [weak self] _ in
            self?.scheduleRefresh()
        }
    }

    private static func read(_ backend: MTPLXBackendStore) -> OverdriveReadout? {
        OverdriveReadout(
            backend.health?.overdrive,
            thermalPressureLevel: backend.health?.thermalPressure?.level,
            fanMaxRPM: backend.thermal?.maxRpm
        )
    }

    private func scheduleRefresh() {
        guard !refreshPending else { return }
        refreshPending = true
        Task { @MainActor [weak self] in
            await Task.yield()
            guard let self else { return }
            refreshPending = false
            guard let backend else { return }
            let next = Self.read(backend)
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
