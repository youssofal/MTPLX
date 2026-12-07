import Foundation

/// Overdrive: the cooling and power the daemon runs with
/// (`mtplx serve --overdrive balanced|max`).
///
/// It starts the fans early and, on Max, turns on macOS High Power Mode on
/// AC power, so the Mac stays cooler and holds its speed longer. It changes
/// no output and works the same on Default and S-Mode. It does not set the
/// GPU's clock: macOS owns that.
///
/// Strictly Off by default. Off sends no flag, so a runtime that predates
/// `--overdrive` still starts. With the flag missing the daemon reads
/// settings.json and then `MTPLX_OVERDRIVE_MODE`, so an Off launch removes
/// that variable from the daemon's environment: an inherited `max` cannot run
/// under a switch that reads Off.
/// A thermal guard steps the daemon back as the Mac warms and returns the
/// fans and power mode to Apple's defaults when it runs hot or stops.
public enum MTPLXOverdriveMode: String, CaseIterable, Codable, Equatable, Sendable {
    case off
    case balanced
    case max

    /// The shipped default (Off: Apple's own cooling and power).
    public static let defaultMode: MTPLXOverdriveMode = .off

    /// True for an opt-in tier; false for Off.
    public var isEnabled: Bool { self != .off }

    public var title: String {
        switch self {
        case .off: return tr("Off")
        case .balanced: return tr("Balanced")
        case .max: return tr("Max")
        }
    }

    public var help: String {
        switch self {
        case .off:
            return tr("Apple's own cooling and power. Nothing is changed.")
        case .balanced:
            return tr("Starts the fans early, at about 80%, so speed holds steadier on long runs.")
        case .max:
            return tr("Runs the fans at full speed and turns on High Power Mode on AC power. Steps back on its own if the Mac runs hot.")
        }
    }

    /// The variable the daemon reads when no `--overdrive` flag is passed.
    public static let environmentKey = "MTPLX_OVERDRIVE_MODE"

    /// Arguments appended to `mtplx serve`: `--overdrive <mode>` for an
    /// opt-in tier, nothing for Off. A 2.12.0 runtime rejects the flag
    /// (`unrecognized arguments: --overdrive`), and Off is its only mode, so
    /// Off must not name it. Off is enforced through the environment instead
    /// (`MTPLXCommandBuilder.buildServeCommand` unsets `environmentKey`).
    public var cliArguments: [String] {
        isEnabled ? ["--overdrive", rawValue] : []
    }

    /// Any stored or wire string as a mode. A missing, empty or unknown
    /// value fails closed to Off: Overdrive is never switched on by a typo
    /// or by a tier name a newer build wrote.
    public static func normalized(_ raw: String?) -> MTPLXOverdriveMode {
        let key = (raw ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return MTPLXOverdriveMode(rawValue: key) ?? .off
    }
}

/// `/health` `overdrive`: what the daemon's thermal governor is doing right
/// now, with the GPU clock it reads back from macOS. Older daemons send nothing, and every field is
/// optional. Each field is read on its own, so a field of an unexpected type
/// (or an `overdrive` value that is not an object at all) drops only itself
/// and never makes `/health` undecodable: the liveness watchdog would count
/// a live daemon as gone.
public struct OverdriveHealth: Codable, Equatable, Sendable {
    /// The tier the daemon was started with ("off", "balanced", "max").
    public var mode: String?
    /// The step the governor is on now ("max", "mid", "floor"), or "stock"
    /// while cooling and power are Apple's own.
    public var activeTier: String?
    /// The GPU clock as last sampled.
    public var gpuFreqMHz: Double?
    /// The clock states macOS reports for this Mac's GPU.
    public var maxFreqMHz: Double?
    public var midFreqMHz: Double?
    public var floorFreqMHz: Double?
    public var dieTempC: Double?
    public var fanRPM: Int?
    /// The thermal guard's own word for its state: "inactive", "normal",
    /// "step_down_mid", "step_down_floor" or "emergency_released".
    public var thermalGuardState: String?
    /// "thermal_headroom" when the daemon manages fans and power,
    /// "telemetry_only" when it only reports.
    public var controlMode: String?
    /// "macbook_pro", "macbook_air", "desktop_studio_mini" or "unknown".
    public var chassisClass: String?
    /// False where the daemon cannot manage cooling on this Mac (a fanless
    /// MacBook Air).
    public var supported: Bool?
    /// The daemon's reason when Overdrive is unsupported or held back.
    public var reason: String?
    /// The fans' top speed, to read `fanRPM` against.
    public var fanMaxRPM: Int?
    /// The fan mode in force ("default", "smart", "max", "overdrive").
    public var fanMode: String?
    /// The sensor `dieTempC` was read from, as macOS names it ("TCMb").
    public var tempSensor: String?
    /// GPU power draw in watts, where the daemon measures it.
    public var gpuPowerW: Double?
    /// Why the guard released: "overtemp_emergency" or "sensor_failure".
    public var emergencyCause: String?
    /// Seconds until the guard resumes after an over-temperature release.
    public var recoveryRemainingS: Double?
    /// "ac" or "battery".
    public var powerSource: String?
    /// Battery charge, 0...100.
    public var batteryPct: Double?

    public init(
        mode: String? = nil,
        activeTier: String? = nil,
        gpuFreqMHz: Double? = nil,
        maxFreqMHz: Double? = nil,
        midFreqMHz: Double? = nil,
        floorFreqMHz: Double? = nil,
        dieTempC: Double? = nil,
        fanRPM: Int? = nil,
        thermalGuardState: String? = nil,
        controlMode: String? = nil,
        chassisClass: String? = nil,
        supported: Bool? = nil,
        reason: String? = nil,
        fanMaxRPM: Int? = nil,
        fanMode: String? = nil,
        tempSensor: String? = nil,
        gpuPowerW: Double? = nil,
        emergencyCause: String? = nil,
        recoveryRemainingS: Double? = nil,
        powerSource: String? = nil,
        batteryPct: Double? = nil
    ) {
        self.mode = mode
        self.activeTier = activeTier
        self.gpuFreqMHz = gpuFreqMHz
        self.maxFreqMHz = maxFreqMHz
        self.midFreqMHz = midFreqMHz
        self.floorFreqMHz = floorFreqMHz
        self.dieTempC = dieTempC
        self.fanRPM = fanRPM
        self.thermalGuardState = thermalGuardState
        self.controlMode = controlMode
        self.chassisClass = chassisClass
        self.supported = supported
        self.reason = reason
        self.fanMaxRPM = fanMaxRPM
        self.fanMode = fanMode
        self.tempSensor = tempSensor
        self.gpuPowerW = gpuPowerW
        self.emergencyCause = emergencyCause
        self.recoveryRemainingS = recoveryRemainingS
        self.powerSource = powerSource
        self.batteryPct = batteryPct
    }

    enum CodingKeys: String, CodingKey {
        case mode
        case activeTier = "active_tier"
        case gpuFreqMHz = "gpu_freq_mhz"
        case maxFreqMHz = "max_freq_mhz"
        case midFreqMHz = "mid_freq_mhz"
        case floorFreqMHz = "floor_freq_mhz"
        case dieTempC = "die_temp_c"
        case fanRPM = "fan_rpm"
        case thermalGuardState = "thermal_guard_state"
        case controlMode = "control_mode"
        case chassisClass = "chassis_class"
        case supported
        case reason
        case fanMaxRPM = "fan_max_rpm"
        case fanMode = "fan_mode"
        case tempSensor = "temp_sensor"
        case gpuPowerW = "gpu_power_w"
        case emergencyCause = "emergency_cause"
        case recoveryRemainingS = "recovery_remaining_s"
        case powerSource = "power_source"
        case batteryPct = "battery_pct"
    }

    /// Never throws. A value that is not an object decodes as an empty
    /// payload (`hasTelemetry` false), which the app treats like no payload.
    public init(from decoder: Decoder) {
        self.init()
        guard let container = try? decoder.container(keyedBy: CodingKeys.self) else { return }
        func text(_ key: CodingKeys) -> String? {
            guard let raw = try? container.decodeIfPresent(String.self, forKey: key) else { return nil }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        func number(_ key: CodingKeys) -> Double? {
            guard let value = try? container.decodeIfPresent(Double.self, forKey: key),
                  value.isFinite
            else { return nil }
            return value
        }
        mode = text(.mode)
        activeTier = text(.activeTier)
        gpuFreqMHz = number(.gpuFreqMHz)
        maxFreqMHz = number(.maxFreqMHz)
        midFreqMHz = number(.midFreqMHz)
        floorFreqMHz = number(.floorFreqMHz)
        dieTempC = number(.dieTempC)
        // A fan speed arrives as a whole number or as a sampled average.
        fanRPM = number(.fanRPM).flatMap { Int(exactly: $0.rounded()) }
        thermalGuardState = text(.thermalGuardState)
        controlMode = text(.controlMode)
        chassisClass = text(.chassisClass)
        supported = try? container.decodeIfPresent(Bool.self, forKey: .supported)
        reason = text(.reason)
        fanMaxRPM = number(.fanMaxRPM).flatMap { Int(exactly: $0.rounded()) }
        fanMode = text(.fanMode)
        tempSensor = text(.tempSensor)
        gpuPowerW = number(.gpuPowerW)
        emergencyCause = text(.emergencyCause)
        recoveryRemainingS = number(.recoveryRemainingS)
        powerSource = text(.powerSource)
        batteryPct = number(.batteryPct)
    }

    // MARK: Derived

    /// True when the daemon sent anything at all worth showing.
    public var hasTelemetry: Bool {
        self != OverdriveHealth()
    }

    /// The tier the daemon reports it was started with. Off when unreported.
    public var effectiveMode: MTPLXOverdriveMode {
        MTPLXOverdriveMode.normalized(mode)
    }

    /// False only when the daemon says outright that it cannot manage
    /// cooling on this Mac.
    public var isSupported: Bool {
        supported != false
    }

    /// A Mac Studio, Mac mini, Mac Pro or iMac: a chassis with cooling to
    /// spare, where the guard rarely has to step in.
    public var isDesktopChassis: Bool {
        guard let chassisClass else { return false }
        let key = chassisClass
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
            .replacingOccurrences(of: " ", with: "_")
        return key.contains("desktop")
            || ["mac_studio", "studio", "mac_mini", "mini", "mac_pro", "imac"].contains(key)
    }

    /// True when the report says the fans are still held at full speed: the
    /// fan mode in force is a pinned one, or the fans turn at their top
    /// speed. The guard releasing High Power Mode does not release them.
    public var fansHeldAtMax: Bool {
        if MTPLXFanMode.normalized(fanMode ?? "default").pinsFansAtMax { return true }
        guard let fanRPM, let fanMaxRPM, fanMaxRPM > 0 else { return false }
        return Double(fanRPM) >= Double(fanMaxRPM) * 0.9
    }

    /// True on battery power at 10% charge or less, where macOS limits
    /// power whatever MTPLX asks for.
    public var isOnLowBattery: Bool {
        guard powerSource?.lowercased() == "battery", let batteryPct else { return false }
        return batteryPct <= 10
    }

    /// One of the GPU clock states macOS reports.
    public enum Rung: String, CaseIterable, Sendable {
        case floor, mid, max
    }

    /// The reported clock states, lowest first, leaving out the ones the
    /// daemon did not report.
    public var ladder: [(rung: Rung, mhz: Double)] {
        var rungs: [(rung: Rung, mhz: Double)] = []
        if let floorFreqMHz { rungs.append((rung: .floor, mhz: floorFreqMHz)) }
        if let midFreqMHz { rungs.append((rung: .mid, mhz: midFreqMHz)) }
        if let maxFreqMHz { rungs.append((rung: .max, mhz: maxFreqMHz)) }
        return rungs
    }

    /// The step the governor is on now, when the daemon names one of the
    /// three.
    public var activeRung: Rung? {
        guard let activeTier else { return nil }
        switch activeTier.lowercased() {
        case "max", "maximum", "high": return .max
        case "mid", "middle", "balanced", "medium": return .mid
        case "floor", "low", "min", "minimum": return .floor
        default: return nil
        }
    }

    /// The clock state the sampled clock is in: the reported state nearest
    /// the sample. Nil without a sample or a state to compare it with.
    /// This is a reading of what macOS is doing; Overdrive does not set it.
    public var sampledRung: Rung? {
        guard let gpuFreqMHz else { return nil }
        return ladder.min { abs($0.mhz - gpuFreqMHz) < abs($1.mhz - gpuFreqMHz) }?.rung
    }

    /// Where the sampled clock sits between the floor and the top of the
    /// ladder, 0...1, for the clock bar. Nil without a sample or a ladder
    /// to place it on.
    public var clockFraction: Double? {
        guard let gpuFreqMHz,
              let low = floorFreqMHz ?? midFreqMHz,
              let high = maxFreqMHz ?? midFreqMHz,
              high > low
        else { return nil }
        return Swift.min(1, Swift.max(0, (gpuFreqMHz - low) / (high - low)))
    }

    /// How the thermal guard's state reads at a glance.
    public enum GuardLevel: Equatable, Sendable {
        /// Not running: Overdrive is off, or the daemon only reports.
        case inactive
        /// Holding the tier; nothing to do.
        case nominal
        /// Stepped back to shed heat.
        case steppedDown
        /// Handed cooling and power back to Apple's defaults.
        case tripped
        /// A state this build has no reading for; shown as the daemon wrote it.
        case unknown
    }

    /// Reads the guard's state by its wording, so a state name this build
    /// has not seen still lands on the cautious side.
    public var guardLevel: GuardLevel {
        guard let state = thermalGuardState?.lowercased() else { return .unknown }
        if ["inactive", "off", "disabled", "idle"].contains(state) {
            return .inactive
        }
        if ["trip", "critical", "emergency", "fault", "halt", "default", "restor", "abort"]
            .contains(where: state.contains) {
            return .tripped
        }
        if ["step", "throttl", "reduc", "cool", "back", "warm", "hot", "limit", "derat"]
            .contains(where: state.contains) {
            return .steppedDown
        }
        if ["ok", "nominal", "normal", "clear", "stable", "armed", "holding", "steady"]
            .contains(state) {
            return .nominal
        }
        return .unknown
    }

    /// The guard's state as the daemon wrote it, with underscores opened up
    /// ("step_down_mid" reads "step down mid"). The fallback for a state
    /// the app has no wording of its own for.
    public var thermalGuardDisplay: String? {
        thermalGuardState?
            .replacingOccurrences(of: "_", with: " ")
            .replacingOccurrences(of: "-", with: " ")
    }
}
