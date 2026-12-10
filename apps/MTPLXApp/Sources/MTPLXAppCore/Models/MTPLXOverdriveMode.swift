import Foundation

/// Overdrive: the cooling and power the daemon runs with
/// (`mtplx serve --overdrive balanced|max`).
///
/// It starts the fans early and, on Max, turns on macOS High Power Mode on
/// AC and battery power, so the Mac stays cooler and holds its speed longer.
/// It changes no output and works the same on Default and S-Mode. It does not
/// set the GPU's clock: macOS owns that.
///
/// Strictly Off by default. Off sends no flag, so a runtime that predates
/// `--overdrive` still starts. With the flag missing the daemon reads
/// settings.json and then `MTPLX_OVERDRIVE_MODE`, so an Off launch removes
/// that variable from the daemon's environment: an inherited `max` cannot run
/// under a switch that reads Off.
/// Apple's thermal controller manages silicon thermal limits independently;
/// Overdrive holds fans and High Power Mode unless a safety fault occurs or
/// the daemon stops.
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
            return tr("Pins fans at full speed and requests High Power Mode on AC and battery. macOS still manages GPU clocks and thermal limits.")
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
    /// Default hardware P3 CLTM clamp floor (MHz) when an older daemon only
    /// reports a legacy 50% P-state floor (such as 796 MHz) instead of a real
    /// hardware floor.
    public static let defaultClockBarFloorMHz: Double = 636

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
    /// True hardware CLTM P3 clamp floor reported from `pmgr` (e.g. 636 MHz).
    public var cltmFloorFreqMHz: Double?
    /// True hardware minimum GPU P-state (`P1`) reported from `pmgr`.
    public var minFreqMHz: Double?
    /// Legacy single peak die/board temperature in Celsius.
    public var dieTempC: Double?
    /// Mean live GPU die temperature (`Tg**` average, excluding battery/cal).
    public var gpuTempAvgC: Double?
    /// Peak SoC/board hotspot temperature (`TCMb`).
    public var socHotspotTempC: Double?
    /// Sensor name for `socHotspotTempC` (e.g. `"TCMb"`).
    public var socHotspotSensor: String?
    public var fanRPM: Int?
    /// The thermal guard's own word for its state: "active", "cltm_clamped",
    /// "emergency_released", "off" (or legacy "inactive", "normal",
    /// "step_down_mid", "step_down_floor").
    public var thermalGuardState: String?
    /// Live `pmset` powermode value (`0` Auto, `1` Low, `2` High Power).
    public var livePowermode: Int?
    /// True ONLY when the daemon itself mutated and stepped `pmset` powermode
    /// down. False when macOS CLTM clamps while High Power stays enabled.
    public var powermodePausedByGuard: Bool?
    /// True when the daemon reports active Apple CLTM throttling.
    public var appleCltm: Bool?
    /// Who is throttling clocks when active (e.g. `"apple_cltm"`).
    public var thermalThrottlingSource: String?
    /// True when the host Mac advertises macOS High Power Mode (`pmset -g cap`).
    public var highPowerModeSupported: Bool?
    /// Live High Power Mode active flag reported by the daemon.
    public var highPowerModeActive: Bool?
    /// Share of the sample window clamped by Apple CLTM (`0...100`).
    public var gpuCltmClampedPct: Double?
    /// Active CLTM clamp P-state label (e.g. `"P3 · 636 MHz"`).
    public var gpuCltmPState: String?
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
        cltmFloorFreqMHz: Double? = nil,
        minFreqMHz: Double? = nil,
        dieTempC: Double? = nil,
        gpuTempAvgC: Double? = nil,
        socHotspotTempC: Double? = nil,
        socHotspotSensor: String? = nil,
        fanRPM: Int? = nil,
        thermalGuardState: String? = nil,
        livePowermode: Int? = nil,
        powermodePausedByGuard: Bool? = nil,
        appleCltm: Bool? = nil,
        thermalThrottlingSource: String? = nil,
        highPowerModeSupported: Bool? = nil,
        highPowerModeActive: Bool? = nil,
        gpuCltmClampedPct: Double? = nil,
        gpuCltmPState: String? = nil,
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
        self.cltmFloorFreqMHz = cltmFloorFreqMHz
        self.minFreqMHz = minFreqMHz
        self.dieTempC = dieTempC
        self.gpuTempAvgC = gpuTempAvgC
        self.socHotspotTempC = socHotspotTempC
        self.socHotspotSensor = socHotspotSensor
        self.fanRPM = fanRPM
        self.thermalGuardState = thermalGuardState
        self.livePowermode = livePowermode
        self.powermodePausedByGuard = powermodePausedByGuard
        self.appleCltm = appleCltm
        self.thermalThrottlingSource = thermalThrottlingSource
        self.highPowerModeSupported = highPowerModeSupported
        self.highPowerModeActive = highPowerModeActive
        self.gpuCltmClampedPct = gpuCltmClampedPct
        self.gpuCltmPState = gpuCltmPState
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
        case cltmFloorFreqMHz = "cltm_floor_freq_mhz"
        case minFreqMHz = "min_freq_mhz"
        case dieTempC = "die_temp_c"
        case gpuTempAvgC = "gpu_temp_avg_c"
        case socHotspotTempC = "soc_hotspot_temp_c"
        case socHotspotSensor = "soc_hotspot_sensor"
        case fanRPM = "fan_rpm"
        case thermalGuardState = "thermal_guard_state"
        case livePowermode = "live_powermode"
        case powermodePausedByGuard = "powermode_paused_by_guard"
        case appleCltm = "apple_cltm"
        case thermalThrottlingSource = "thermal_throttling_source"
        case highPowerModeSupported = "high_power_mode_supported"
        case highPowerModeActive = "high_power_mode_active"
        case gpuCltmClampedPct = "gpu_cltm_clamped_pct"
        case gpuCltmPState = "gpu_cltm_pstate"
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

    private enum AliasCodingKeys: String, CodingKey {
        case minMHz = "min_mhz"
        case recoveryCountdownS = "recovery_countdown_s"
    }

    /// Never throws. A value that is not an object decodes as an empty
    /// payload (`hasTelemetry` false), which the app treats like no payload.
    public init(from decoder: Decoder) {
        self.init()
        guard let container = try? decoder.container(keyedBy: CodingKeys.self) else { return }
        let aliases = try? decoder.container(keyedBy: AliasCodingKeys.self)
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
        func aliasNumber(_ key: AliasCodingKeys) -> Double? {
            guard let value = try? aliases?.decodeIfPresent(Double.self, forKey: key),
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
        cltmFloorFreqMHz = number(.cltmFloorFreqMHz)
        minFreqMHz = number(.minFreqMHz) ?? aliasNumber(.minMHz)
        dieTempC = number(.dieTempC)
        gpuTempAvgC = number(.gpuTempAvgC)
        socHotspotTempC = number(.socHotspotTempC)
        socHotspotSensor = text(.socHotspotSensor)
        // A fan speed arrives as a whole number or as a sampled average.
        fanRPM = number(.fanRPM).flatMap { Int(exactly: $0.rounded()) }
        thermalGuardState = text(.thermalGuardState)
        livePowermode = try? container.decodeIfPresent(Int.self, forKey: .livePowermode)
        powermodePausedByGuard = try? container.decodeIfPresent(Bool.self, forKey: .powermodePausedByGuard)
        appleCltm = try? container.decodeIfPresent(Bool.self, forKey: .appleCltm)
        thermalThrottlingSource = text(.thermalThrottlingSource)
        highPowerModeSupported = try? container.decodeIfPresent(Bool.self, forKey: .highPowerModeSupported)
        highPowerModeActive = try? container.decodeIfPresent(Bool.self, forKey: .highPowerModeActive)
        gpuCltmClampedPct = number(.gpuCltmClampedPct)
        gpuCltmPState = text(.gpuCltmPState)
        controlMode = text(.controlMode)
        chassisClass = text(.chassisClass)
        supported = try? container.decodeIfPresent(Bool.self, forKey: .supported)
        reason = text(.reason)
        fanMaxRPM = number(.fanMaxRPM).flatMap { Int(exactly: $0.rounded()) }
        fanMode = text(.fanMode)
        tempSensor = text(.tempSensor)
        gpuPowerW = number(.gpuPowerW)
        emergencyCause = text(.emergencyCause)
        recoveryRemainingS = number(.recoveryRemainingS) ?? aliasNumber(.recoveryCountdownS)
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

    /// A MacBook Air: no fans, so no cooling tier can change anything.
    public var isFanlessChassis: Bool {
        chassisClass?.lowercased().replacingOccurrences(of: "-", with: "_") == "macbook_air"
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

    /// True only when the daemon actually stepped `pmset` powermode down
    /// (`powermode_paused_by_guard == true`).
    public var isHighPowerPausedByGuard: Bool {
        powermodePausedByGuard == true
    }

    /// True when macOS CLTM (`thermalmonitord`) is clamping clocks while the
    /// daemon itself has not stepped High Power Mode down. Also catches
    /// passive `Max` fan sessions reporting live `powermode 2` under macOS
    /// thermal pressure.
    public func isAppleCLTMClamped(thermalPressureLevel: String? = nil) -> Bool {
        if isHighPowerPausedByGuard { return false }
        if emergencyCause?.lowercased() == "sensor_failure" { return false }
        if appleCltm == true { return true }
        if thermalThrottlingSource?.lowercased() == "apple_cltm" { return true }
        if thermalGuardState?.lowercased() == "cltm_clamped" { return true }
        if let pct = gpuCltmClampedPct, pct > 0 { return true }
        if (effectiveMode.isEnabled || fansHeldAtMax || livePowermode == 2),
           ThermalPressureNotice.isThrottling(thermalPressureLevel) {
            return true
        }
        return false
    }

    /// True when High Power Mode (`powermode 2`) remains active under CLTM.
    public var isHighPowerActiveDuringCLTM: Bool {
        guard !isHighPowerPausedByGuard else { return false }
        if let livePowermode { return livePowermode == 2 }
        if let highPowerModeActive { return highPowerModeActive }
        return effectiveMode == .max
    }

    /// True when Overdrive requested High Power Mode (`mode == "max"`) on a
    /// Mac confirmed to support High Power Mode (`high_power_mode_supported == true`),
    /// the guard has not paused it, and live telemetry for the active power source
    /// confirms High Power Mode is still off.
    public var needsManualHighPowerMode: Bool {
        guard effectiveMode == .max,
              isSupported,
              highPowerModeSupported == true,
              !isFanlessChassis,
              !isHighPowerPausedByGuard,
              !isOnLowBattery
        else { return false }
        if let livePowermode {
            return livePowermode != 2
        }
        return highPowerModeActive == false
    }

    /// The reported clock states, lowest first, leaving out the ones the
    /// daemon did not report. Prefers the true hardware CLTM P3 floor when
    /// reported.
    public var ladder: [(rung: Rung, mhz: Double)] {
        var rungs: [(rung: Rung, mhz: Double)] = []
        if let floor = cltmFloorFreqMHz ?? floorFreqMHz {
            rungs.append((rung: .floor, mhz: floor))
        }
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

    /// Minimum MHz anchor for the GPU clock bar. Prefers the daemon's true
    /// hardware CLTM P3 floor (`cltm_floor_freq_mhz`), then `min_freq_mhz`
    /// (`min_mhz`), and falls back to `636 MHz` whenever only a higher legacy
    /// 50% P-state floor (e.g. `796 MHz`) is present so clocks like `658 MHz`
    /// render honestly inside the bar.
    public var effectiveClockBarFloorMHz: Double? {
        if let cltmFloorFreqMHz, cltmFloorFreqMHz > 0 { return cltmFloorFreqMHz }
        if let minFreqMHz, minFreqMHz > 0 { return minFreqMHz }
        if let floorFreqMHz {
            if let maxFreqMHz, maxFreqMHz > Self.defaultClockBarFloorMHz {
                return Swift.min(floorFreqMHz, Self.defaultClockBarFloorMHz)
            }
            return floorFreqMHz
        }
        if let maxFreqMHz, maxFreqMHz > Self.defaultClockBarFloorMHz {
            return Self.defaultClockBarFloorMHz
        }
        return midFreqMHz
    }

    /// Where the sampled clock sits between the hardware clock floor and the
    /// top of the ladder, 0...1, for the clock bar. Nil without a sample or a
    /// span to place it on.
    public var clockFraction: Double? {
        guard let gpuFreqMHz,
              let high = maxFreqMHz ?? midFreqMHz,
              let low = effectiveClockBarFloorMHz,
              high > low
        else { return nil }
        if cltmFloorFreqMHz == nil, minFreqMHz == nil, let floorFreqMHz, floorFreqMHz >= high {
            return nil
        }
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
        if ["step", "throttl", "reduc", "cool", "back", "warm", "hot", "limit", "derat", "cltm", "clamp"]
            .contains(where: state.contains) {
            return .steppedDown
        }
        if ["ok", "nominal", "normal", "clear", "stable", "armed", "holding", "steady", "active"]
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
