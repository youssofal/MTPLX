import Foundation
import XCTest

@testable import MTPLXAppCore

/// Overdrive (early fans, High Power Mode on AC power, and the thermal
/// guard that steps it back). It never sets the GPU's clock. Off is the
/// shipped default and must change nothing: no flag on the daemon's command
/// line, and a `/health` without an `overdrive` report reads exactly as it
/// did. These pin the setting's storage, the launch flag, and the lenient
/// read of the daemon's report.
final class OverdriveModeTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    private func decodeConfiguration(_ json: String) throws -> MTPLXAppConfiguration {
        try JSONDecoder().decode(MTPLXAppConfiguration.self, from: Data(json.utf8))
    }

    private func health(overdrive: String?) throws -> HealthPayload {
        let field = overdrive.map { #", "overdrive": \#($0)"# } ?? ""
        let json = """
        {"ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
         "load_mtp": true, "mtp_enabled": true, "depth": 3, "profile": {},
         "context_window": 262144, "active_requests": 1, "reasoning_parser": "qwen3"\(field)}
        """
        return try JSONDecoder().decode(HealthPayload.self, from: Data(json.utf8))
    }

    // MARK: - The mode

    func testThreeModesWithOffAsTheDefault() {
        XCTAssertEqual(MTPLXOverdriveMode.allCases, [.off, .balanced, .max])
        XCTAssertEqual(MTPLXOverdriveMode.allCases.map(\.rawValue), ["off", "balanced", "max"])
        XCTAssertEqual(MTPLXOverdriveMode.defaultMode, .off)
        XCTAssertFalse(MTPLXOverdriveMode.off.isEnabled)
        XCTAssertTrue(MTPLXOverdriveMode.balanced.isEnabled)
        XCTAssertTrue(MTPLXOverdriveMode.max.isEnabled)
    }

    func testTitlesAndHelpArePlainEnglish() {
        XCTAssertEqual(MTPLXOverdriveMode.allCases.map(\.title), ["Off", "Balanced", "Max"])
        XCTAssertEqual(MTPLXOverdriveMode.off.help, "Apple's own cooling and power. Nothing is changed.")
        XCTAssertEqual(
            MTPLXOverdriveMode.balanced.help,
            "Starts the fans early, at about 80%, so speed holds steadier on long runs."
        )
        XCTAssertEqual(
            MTPLXOverdriveMode.max.help,
            "Pins fans at full speed and requests High Power Mode on AC and battery. macOS still manages GPU clocks and thermal limits."
        )
        // Fans and power only: Overdrive explicitly notes macOS still manages
        // GPU clocks and never claims to set, lock, or overclock them.
        for mode in MTPLXOverdriveMode.allCases {
            let help = mode.help.lowercased()
            for claim in ["mhz", "tier", "overclock", "sets the clock", "holds the clock", "locks the", "locked"] {
                XCTAssertFalse(help.contains(claim), "\(mode.rawValue): \(claim)")
            }
        }
        XCTAssertTrue(MTPLXOverdriveMode.max.help.contains("macOS still manages GPU clocks"))
    }

    func testAnUnknownOrMissingValueFailsClosedToOff() {
        XCTAssertEqual(MTPLXOverdriveMode.normalized(nil), .off)
        XCTAssertEqual(MTPLXOverdriveMode.normalized(""), .off)
        XCTAssertEqual(MTPLXOverdriveMode.normalized("turbo"), .off)
        XCTAssertEqual(MTPLXOverdriveMode.normalized("maximum"), .off, "only the three stored names are modes")
        XCTAssertEqual(MTPLXOverdriveMode.normalized("off"), .off)
        XCTAssertEqual(MTPLXOverdriveMode.normalized("balanced"), .balanced)
        XCTAssertEqual(MTPLXOverdriveMode.normalized(" Balanced\n"), .balanced)
        XCTAssertEqual(MTPLXOverdriveMode.normalized("MAX"), .max)
    }

    // MARK: - settings.json: overdrive_mode

    func testTheSettingDefaultsToOffAndIsWrittenUnderItsSnakeCaseKey() throws {
        let defaults = MTPLXAppConfiguration()
        XCTAssertEqual(defaults.overdriveMode, .off)

        let data = try JSONEncoder().encode(defaults)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(object["overdrive_mode"] as? String, "off")
        XCTAssertNil(object["overdriveMode"], "the stored key is snake_case")
    }

    func testLegacyOverdriveSettingsMigrateCleanlyToMaxFansAndOverdriveOff() throws {
        let cases: [(name: String, json: String)] = [
            ("fan_mode overdrive only", #"{"port": 8123, "fan_mode": "overdrive"}"#),
            ("fan_mode overdrive + overdrive_mode max", #"{"port": 8123, "fan_mode": "overdrive", "overdrive_mode": "max"}"#),
            ("fan_mode smart + overdrive_mode max", #"{"port": 8123, "fan_mode": "smart", "overdrive_mode": "max"}"#),
            ("overdrive_mode balanced", #"{"port": 8123, "overdrive_mode": "balanced"}"#),
            ("overdrive_mode MAX uppercase", #"{"port": 8123, "overdrive_mode": " MAX "}"#),
        ]
        for entry in cases {
            let issues = SettingsDecodeIssues()
            let decoder = JSONDecoder()
            decoder.userInfo[SettingsDecodeIssues.userInfoKey] = issues
            let decoded = try decoder.decode(MTPLXAppConfiguration.self, from: Data(entry.json.utf8))
            XCTAssertEqual(decoded.port, 8123, entry.name)
            XCTAssertEqual(decoded.fanMode, "max", entry.name)
            XCTAssertTrue(decoded.pinFansAtMaxOnStart, entry.name)
            XCTAssertEqual(decoded.overdriveMode, .off, entry.name)
            XCTAssertFalse(issues.allNotes.isEmpty, "migration note triggers disk rewrite: \(entry.name)")

            let reencoded = try JSONEncoder().encode(decoded)
            let object = try XCTUnwrap(JSONSerialization.jsonObject(with: reencoded) as? [String: Any])
            XCTAssertEqual(object["fan_mode"] as? String, "max", entry.name)
            XCTAssertEqual(object["overdrive_mode"] as? String, "off", entry.name)

            let again = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: reencoded)
            XCTAssertEqual(again, decoded, entry.name)

            // Launching with the migrated configuration pins Max Fans and never passes --overdrive.
            var launchConfig = decoded
            launchConfig.executablePath = "/usr/bin/env"
            launchConfig.model = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
            let command = try MTPLXCommandBuilder(environment: ["MTPLX_OVERDRIVE_MODE": "max"])
                .buildServeCommand(configuration: launchConfig, launchID: "t")
            XCTAssertFalse(command.arguments.contains("--overdrive"), "\(entry.name): \(command.arguments)")
            XCTAssertEqual(command.unsetEnvironmentKeys, [MTPLXOverdriveMode.environmentKey], entry.name)
            let fanIdx = try XCTUnwrap(command.arguments.firstIndex(of: "--fan-mode"), entry.name)
            XCTAssertEqual(command.arguments[fanIdx + 1], "max", entry.name)
            XCTAssertFalse(command.arguments.contains("--require-max-fans"), entry.name)
        }
    }

    @MainActor
    func testLoadPersistedSettingsRewritesLegacyOverdriveFileOnDiskToMaxFansAndOverdriveOff() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-overdrive-migrate-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let settingsURL = root.appendingPathComponent("settings.json")
        let legacyJSON = #"{"port": 8123, "fan_mode": "overdrive", "overdrive_mode": "max"}"#
        try Data(legacyJSON.utf8).write(to: settingsURL)

        let store = MTPLXSettingsStore(settingsURL: settingsURL)
        let backend = MTPLXBackendStore(settingsStore: store)
        backend.loadPersistedSettings()

        XCTAssertEqual(backend.configuration.port, 8123)
        XCTAssertEqual(backend.configuration.fanMode, "max")
        XCTAssertTrue(backend.configuration.pinFansAtMaxOnStart)
        XCTAssertEqual(backend.configuration.overdriveMode, .off)

        let rewrittenData = try Data(contentsOf: settingsURL)
        let rewritten = try XCTUnwrap(JSONSerialization.jsonObject(with: rewrittenData) as? [String: Any])
        XCTAssertEqual(rewritten["fan_mode"] as? String, "max")
        XCTAssertEqual(rewritten["overdrive_mode"] as? String, "off")
    }

    func testSettingsWrittenBeforeOverdriveExistedReadAsOff() throws {
        let legacy = try decodeConfiguration(#"{"port": 8123, "fan_mode": "max"}"#)
        XCTAssertEqual(legacy.overdriveMode, .off)
        XCTAssertEqual(legacy.port, 8123)
        XCTAssertEqual(legacy.fanMode, "max")
    }

    func testAMalformedValueReadsAsOffAndKeepsEveryOtherField() throws {
        for malformed in [#"7"#, #"true"#, #"["max"]"#, #"{"mode": "max"}"#, #"null"#, #""turbo""#, #""""#] {
            let issues = SettingsDecodeIssues()
            let decoder = JSONDecoder()
            decoder.userInfo[SettingsDecodeIssues.userInfoKey] = issues
            let configuration = try decoder.decode(
                MTPLXAppConfiguration.self,
                from: Data(#"{"port": 8123, "api_key": "sk-keep-me", "overdrive_mode": \#(malformed)}"#.utf8)
            )
            XCTAssertEqual(configuration.overdriveMode, .off, malformed)
            XCTAssertEqual(configuration.port, 8123, malformed)
            XCTAssertEqual(configuration.apiKey, "sk-keep-me", malformed)
        }

        // A value of the wrong type is reported for the log, like any
        // other degraded field.
        let issues = SettingsDecodeIssues()
        let decoder = JSONDecoder()
        decoder.userInfo[SettingsDecodeIssues.userInfoKey] = issues
        _ = try decoder.decode(MTPLXAppConfiguration.self, from: Data(#"{"overdrive_mode": 7}"#.utf8))
        XCTAssertTrue(issues.all.map(\.path).contains("overdrive_mode"), "\(issues.all)")
    }

    func testAStoredOverdriveModeMigratesRegardlessOfCase() throws {
        let balanced = try decodeConfiguration(#"{"overdrive_mode": "balanced"}"#)
        XCTAssertEqual(balanced.overdriveMode, .off)
        XCTAssertEqual(balanced.fanMode, "max")
        XCTAssertTrue(balanced.pinFansAtMaxOnStart)

        let maxUpper = try decodeConfiguration(#"{"overdrive_mode": " MAX "}"#)
        XCTAssertEqual(maxUpper.overdriveMode, .off)
        XCTAssertEqual(maxUpper.fanMode, "max")
        XCTAssertTrue(maxUpper.pinFansAtMaxOnStart)
    }

    /// Overdrive is saved with the Settings page (it needs a restart), so a
    /// pending pick is the draft's and survives a sync of the fields other
    /// controls save on their own.
    @MainActor
    func testThePendingPickSurvivesUntilThePageIsSaved() {
        let saved = MTPLXAppConfiguration()
        let drafts = SettingsDraftStore(configuration: saved)
        drafts.draft.overdriveMode = .max
        XCTAssertTrue(drafts.hasUnsavedChanges)

        drafts.syncNonDraftedFields(from: saved)
        XCTAssertEqual(drafts.draft.overdriveMode, .max)
        XCTAssertEqual(drafts.mergedForSave(against: saved).overdriveMode, .max)
        XCTAssertEqual(drafts.lastSynced.overdriveMode, .off)
    }

    // MARK: - Daemon launch arguments

    /// Off names no flag: a 2.12.0 runtime exits on `unrecognized arguments:
    /// --overdrive`, and that would break ordinary Chat on an older custom
    /// executable. Off is held by unsetting MTPLX_OVERDRIVE_MODE instead.
    func testOffSendsNoFlagSoAnOlderRuntimeStillStarts() throws {
        XCTAssertEqual(MTPLXOverdriveMode.off.cliArguments, [])

        let builder = MTPLXCommandBuilder()
        let untouched = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
        )
        var explicitOff = untouched
        explicitOff.overdriveMode = .off

        let untouchedCommand = try builder.buildServeCommand(configuration: untouched)
        let offCommand = try builder.buildServeCommand(configuration: explicitOff)
        XCTAssertFalse(untouchedCommand.arguments.contains("--overdrive"), "\(untouchedCommand.arguments)")
        XCTAssertFalse(untouchedCommand.arguments.contains("off"), "\(untouchedCommand.arguments)")
        XCTAssertEqual(offCommand.arguments, untouchedCommand.arguments)
        XCTAssertEqual(offCommand.environment, untouchedCommand.environment)
        XCTAssertEqual(offCommand.unsetEnvironmentKeys, untouchedCommand.unsetEnvironmentKeys)
    }

    /// Off sends no flag, so the daemon reads its settings file. An app
    /// started on another file names that file, or the default file's tier
    /// (Max, say) would run under a switch that reads Off.
    func testAnAlternateSettingsFileIsNamedToTheDaemon() throws {
        let configuration = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        )
        for arguments in [
            ["MTPLX", "--mtplx-app-settings", "/tmp/alt/settings.json"],
            ["MTPLX", "--mtplx-app-settings=/tmp/alt/settings.json"],
        ] {
            let command = try MTPLXCommandBuilder(environment: [:], arguments: arguments)
                .buildServeCommand(configuration: configuration, launchID: "t")
            XCTAssertEqual(command.environment["MTPLX_APP_SETTINGS_PATH"], "/tmp/alt/settings.json")
            XCTAssertEqual(
                command.childEnvironment(inheriting: [:])["MTPLX_APP_SETTINGS_PATH"],
                "/tmp/alt/settings.json"
            )
        }
        // The default file needs no name.
        let plain = try MTPLXCommandBuilder(environment: [:], arguments: ["MTPLX"])
            .buildServeCommand(configuration: configuration, launchID: "t")
        XCTAssertNil(plain.environment["MTPLX_APP_SETTINGS_PATH"])
    }

    /// With no flag the daemon would read MTPLX_OVERDRIVE_MODE, so an Off
    /// launch removes it from the child: an operator's exported `max` (the
    /// app's own process environment at spawn) never reaches the daemon.
    func testAnInheritedOverdriveTierInTheEnvironmentDoesNotReachTheDaemonAsOn() throws {
        let inherited = ["MTPLX_OVERDRIVE_MODE": "max", "KEEP_ME": "1"]
        let builder = MTPLXCommandBuilder(environment: inherited)
        let configuration = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        )
        for target in LaunchTarget.allCases {
            let command = try builder.buildServeCommand(
                configuration: configuration,
                target: target,
                launchID: "t"
            )
            XCTAssertFalse(command.arguments.contains("--overdrive"), "\(target)")
            XCTAssertNil(command.environment["MTPLX_OVERDRIVE_MODE"], "\(target)")
            XCTAssertEqual(command.unsetEnvironmentKeys, ["MTPLX_OVERDRIVE_MODE"], "\(target)")
            // What DaemonSupervisor hands the process: the inherited tier is gone.
            let child = command.childEnvironment(inheriting: inherited)
            XCTAssertNil(child["MTPLX_OVERDRIVE_MODE"], "\(target)")
            XCTAssertEqual(child["KEEP_ME"], "1", "\(target)")
            XCTAssertEqual(child["MTPLX_APP_LAUNCH_ID"], "t", "\(target)")
        }
    }

    /// Even if an in-memory configuration holds a legacy Overdrive mode,
    /// the app never emits `--overdrive`, unsets `MTPLX_OVERDRIVE_MODE`,
    /// and promotes fans to `--fan-mode max`, which it asks for and never requires.
    func testAppNeverLaunchesOverdriveAndAlwaysUnsetsInheritedEnv() throws {
        var configuration = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
        )
        for mode in [MTPLXOverdriveMode.balanced, .max] {
            configuration.overdriveMode = mode
            let command = try MTPLXCommandBuilder(environment: [:]).buildServeCommand(configuration: configuration)
            XCTAssertFalse(command.arguments.contains("--overdrive"), "\(mode): \(command.arguments)")
            let fanIdx = try XCTUnwrap(command.arguments.firstIndex(of: "--fan-mode"), "\(mode)")
            XCTAssertEqual(command.arguments[fanIdx + 1], "max", "\(mode)")
            XCTAssertFalse(command.arguments.contains("--require-max-fans"), "\(mode)")
            XCTAssertEqual(command.unsetEnvironmentKeys, [MTPLXOverdriveMode.environmentKey], "\(mode)")
            XCTAssertNil(
                command.childEnvironment(inheriting: ["MTPLX_OVERDRIVE_MODE": "max"])["MTPLX_OVERDRIVE_MODE"],
                "\(mode)"
            )
        }
    }

    func testOverdriveFlagIsNeverForwardedForAnyLaunchTarget() throws {
        let builder = MTPLXCommandBuilder()
        var configuration = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
        )
        for target in [LaunchTarget.chat, .pi, .openCode, .hermes] {
            configuration.overdriveMode = .off
            let off = try builder.buildServeCommand(configuration: configuration, target: target, launchID: "t")
            XCTAssertFalse(off.arguments.contains("--overdrive"), "\(target)")
            XCTAssertEqual(off.unsetEnvironmentKeys, [MTPLXOverdriveMode.environmentKey], "\(target)")

            configuration.overdriveMode = .max
            let legacy = try builder.buildServeCommand(configuration: configuration, target: target, launchID: "t")
            XCTAssertFalse(legacy.arguments.contains("--overdrive"), "\(target)")
            XCTAssertEqual(legacy.unsetEnvironmentKeys, [MTPLXOverdriveMode.environmentKey], "\(target)")
            let fanIdx = try XCTUnwrap(legacy.arguments.firstIndex(of: "--fan-mode"), "\(target)")
            XCTAssertEqual(legacy.arguments[fanIdx + 1], "max", "\(target)")
            XCTAssertFalse(legacy.arguments.contains("--require-max-fans"), "\(target)")
        }
    }

    // MARK: - /health overdrive

    func testAFullReportDecodes() throws {
        let payload = try health(overdrive: #"""
        {"mode": "max", "active_tier": "mid", "gpu_freq_mhz": 1070.5, "max_freq_mhz": 1610,
         "mid_freq_mhz": 1070, "floor_freq_mhz": 880, "die_temp_c": 86.4, "fan_rpm": 3200,
         "thermal_guard_state": "step_down_mid", "control_mode": "thermal_headroom",
         "chassis_class": "macbook_pro", "supported": true, "reason": "die temperature above 85 C"}
        """#)
        let overdrive = try XCTUnwrap(payload.overdrive)
        XCTAssertEqual(overdrive.mode, "max")
        XCTAssertEqual(overdrive.activeTier, "mid")
        XCTAssertEqual(overdrive.gpuFreqMHz, 1070.5)
        XCTAssertEqual(overdrive.maxFreqMHz, 1610)
        XCTAssertEqual(overdrive.midFreqMHz, 1070)
        XCTAssertEqual(overdrive.floorFreqMHz, 880)
        XCTAssertEqual(overdrive.dieTempC, 86.4)
        XCTAssertEqual(overdrive.fanRPM, 3200)
        XCTAssertEqual(overdrive.thermalGuardState, "step_down_mid")
        XCTAssertEqual(overdrive.controlMode, "thermal_headroom")
        XCTAssertEqual(overdrive.chassisClass, "macbook_pro")
        XCTAssertEqual(overdrive.supported, true)
        XCTAssertEqual(overdrive.reason, "die temperature above 85 C")

        XCTAssertTrue(overdrive.hasTelemetry)
        XCTAssertTrue(overdrive.isSupported)
        XCTAssertEqual(overdrive.effectiveMode, .max)
        XCTAssertEqual(overdrive.activeRung, .mid)
        XCTAssertEqual(overdrive.ladder.map(\.rung), [.floor, .mid, .max])
        XCTAssertEqual(overdrive.ladder.map(\.mhz), [880, 1070, 1610])
        XCTAssertEqual(overdrive.guardLevel, .steppedDown)
        XCTAssertEqual(overdrive.thermalGuardDisplay, "step down mid")
        XCTAssertFalse(overdrive.isDesktopChassis)
        let fraction = try XCTUnwrap(overdrive.clockFraction)
        XCTAssertEqual(fraction, (1070.5 - 636) / (1610 - 636), accuracy: 1e-9)
    }

    func testAPartialReportLeavesTheRestNil() throws {
        let payload = try health(overdrive: #"{"mode": "balanced", "gpu_freq_mhz": 1480}"#)
        let overdrive = try XCTUnwrap(payload.overdrive)
        XCTAssertEqual(overdrive.mode, "balanced")
        XCTAssertEqual(overdrive.gpuFreqMHz, 1480)
        XCTAssertNil(overdrive.activeTier)
        XCTAssertNil(overdrive.maxFreqMHz)
        XCTAssertNil(overdrive.midFreqMHz)
        XCTAssertNil(overdrive.floorFreqMHz)
        XCTAssertNil(overdrive.dieTempC)
        XCTAssertNil(overdrive.fanRPM)
        XCTAssertNil(overdrive.thermalGuardState)
        XCTAssertNil(overdrive.controlMode)
        XCTAssertNil(overdrive.chassisClass)
        XCTAssertNil(overdrive.supported)
        XCTAssertNil(overdrive.reason)

        XCTAssertTrue(overdrive.hasTelemetry)
        XCTAssertTrue(overdrive.isSupported, "unsupported only when the daemon says so")
        XCTAssertEqual(overdrive.effectiveMode, .balanced)
        XCTAssertTrue(overdrive.ladder.isEmpty)
        XCTAssertNil(overdrive.activeRung)
        XCTAssertNil(overdrive.clockFraction, "no ladder to place the clock on")
        XCTAssertEqual(overdrive.guardLevel, .unknown)
        XCTAssertNil(overdrive.thermalGuardDisplay)
    }

    /// What a daemon sends while Overdrive is off: the clock and the ladder
    /// are still reported, the tier is Apple's own and the guard is idle.
    func testAReportWithOverdriveOffStillCarriesTheClock() throws {
        let overdrive = try XCTUnwrap(try health(overdrive: #"""
        {"mode": "off", "active_tier": "stock", "gpu_freq_mhz": 1398, "max_freq_mhz": 1610,
         "mid_freq_mhz": 1256, "floor_freq_mhz": 805, "die_temp_c": 62.1, "fan_rpm": 1400,
         "thermal_guard_state": "inactive", "control_mode": "thermal_headroom",
         "chassis_class": "desktop_studio_mini", "supported": true, "reason": null}
        """#).overdrive)
        XCTAssertEqual(overdrive.effectiveMode, .off)
        XCTAssertNil(overdrive.activeRung, "no rung is in force on Apple's own clock")
        XCTAssertEqual(overdrive.guardLevel, .inactive)
        XCTAssertTrue(overdrive.isDesktopChassis)
        XCTAssertTrue(overdrive.isSupported)
        XCTAssertNil(overdrive.reason)
        XCTAssertEqual(overdrive.gpuFreqMHz, 1398)
        XCTAssertEqual(overdrive.ladder.map(\.mhz), [805, 1256, 1610])
    }

    /// A fanless Mac: the daemon reports what it can and says it cannot
    /// drive the clock.
    func testATelemetryOnlyReportIsUnsupportedWithItsReason() throws {
        let overdrive = try XCTUnwrap(try health(overdrive: #"""
        {"mode": "max", "active_tier": "stock", "gpu_freq_mhz": null, "max_freq_mhz": 1398,
         "mid_freq_mhz": 1090, "floor_freq_mhz": 700, "die_temp_c": 48.0, "fan_rpm": 0,
         "thermal_guard_state": "inactive", "control_mode": "telemetry_only",
         "chassis_class": "macbook_air", "supported": false,
         "reason": "Fanless chassis detected (MacBook Air); active thermal headroom control is unavailable (telemetry only)."}
        """#).overdrive)
        XCTAssertFalse(overdrive.isSupported)
        XCTAssertEqual(overdrive.controlMode, "telemetry_only")
        XCTAssertFalse(overdrive.isDesktopChassis)
        XCTAssertNil(overdrive.gpuFreqMHz)
        XCTAssertNil(overdrive.clockFraction)
        XCTAssertEqual(overdrive.fanRPM, 0)
        XCTAssertEqual(overdrive.guardLevel, .inactive)
        XCTAssertTrue(try XCTUnwrap(overdrive.reason).hasPrefix("Fanless chassis detected"))
    }

    func testAnAbsentOrNullReportIsNil() throws {
        XCTAssertNil(try health(overdrive: nil).overdrive)
        XCTAssertNil(try health(overdrive: "null").overdrive)
        XCTAssertTrue(try health(overdrive: nil).ok)
    }

    func testAnUnexpectedShapeNeverBreaksHealthDecoding() throws {
        // A report that is not an object reads as an empty one.
        for odd in [#""max""#, "[1, 2]", "7", "true", "{}"] {
            let payload = try health(overdrive: odd)
            XCTAssertTrue(payload.ok, odd)
            XCTAssertEqual(payload.model, "m", odd)
            XCTAssertEqual(payload.overdrive?.hasTelemetry ?? false, false, odd)
        }
        // A field of the wrong type drops only itself.
        let payload = try health(overdrive: #"""
        {"mode": 3, "active_tier": ["max"], "gpu_freq_mhz": "fast", "max_freq_mhz": 1610,
         "die_temp_c": null, "fan_rpm": "loud", "thermal_guard_state": {"state": "ok"},
         "supported": "yes", "reason": 12, "chassis_class": "desktop"}
        """#)
        XCTAssertTrue(payload.ok)
        let overdrive = try XCTUnwrap(payload.overdrive)
        XCTAssertNil(overdrive.mode)
        XCTAssertNil(overdrive.activeTier)
        XCTAssertNil(overdrive.gpuFreqMHz)
        XCTAssertEqual(overdrive.maxFreqMHz, 1610)
        XCTAssertNil(overdrive.dieTempC)
        XCTAssertNil(overdrive.fanRPM)
        XCTAssertNil(overdrive.thermalGuardState)
        XCTAssertNil(overdrive.supported)
        XCTAssertNil(overdrive.reason)
        XCTAssertEqual(overdrive.chassisClass, "desktop")
        XCTAssertEqual(overdrive.effectiveMode, .off)
        XCTAssertTrue(overdrive.hasTelemetry)
    }

    func testNumbersArriveAsWholeOrFractional() throws {
        let overdrive = try XCTUnwrap(try health(overdrive: #"""
        {"gpu_freq_mhz": 1610, "fan_rpm": 3199.6, "die_temp_c": 64}
        """#).overdrive)
        XCTAssertEqual(overdrive.gpuFreqMHz, 1610)
        XCTAssertEqual(overdrive.fanRPM, 3200, "a sampled average is rounded")
        XCTAssertEqual(overdrive.dieTempC, 64)
    }

    func testBlankStringsReadAsMissing() throws {
        let overdrive = try XCTUnwrap(try health(overdrive: #"""
        {"mode": "  ", "reason": "", "thermal_guard_state": " nominal "}
        """#).overdrive)
        XCTAssertNil(overdrive.mode)
        XCTAssertNil(overdrive.reason)
        XCTAssertEqual(overdrive.thermalGuardState, "nominal")
    }

    func testTheReportRoundTripsThroughItsSnakeCaseKeys() throws {
        let report = OverdriveHealth(
            mode: "max", activeTier: "max", gpuFreqMHz: 1610, maxFreqMHz: 1610, midFreqMHz: 1070,
            floorFreqMHz: 880, dieTempC: 58, fanRPM: 2400, thermalGuardState: "nominal",
            controlMode: "governor", chassisClass: "desktop", supported: true, reason: nil
        )
        let data = try JSONEncoder().encode(report)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(
            Set(object.keys),
            ["mode", "active_tier", "gpu_freq_mhz", "max_freq_mhz", "mid_freq_mhz", "floor_freq_mhz",
             "die_temp_c", "fan_rpm", "thermal_guard_state", "control_mode", "chassis_class", "supported"]
        )
        XCTAssertEqual(try JSONDecoder().decode(OverdriveHealth.self, from: data), report)
    }

    // MARK: - Reading the report

    func testUnsupportedIsOnlyWhatTheDaemonSaysOutright() throws {
        let unsupported = try XCTUnwrap(try health(overdrive: #"""
        {"supported": false, "reason": "This Mac has no clock control."}
        """#).overdrive)
        XCTAssertFalse(unsupported.isSupported)
        XCTAssertEqual(unsupported.reason, "This Mac has no clock control.")
        XCTAssertTrue(OverdriveHealth(supported: true).isSupported)
        XCTAssertTrue(OverdriveHealth().isSupported)
        XCTAssertFalse(OverdriveHealth().hasTelemetry)
    }

    func testDesktopChassisIsRecognisedByItsNames() {
        for name in ["desktop_studio_mini", "desktop", "Desktop", "mac_studio", "Mac Studio", "mac-mini",
                     "mac_pro", "iMac", "studio"] {
            XCTAssertTrue(OverdriveHealth(chassisClass: name).isDesktopChassis, name)
        }
        for name in ["macbook_pro", "macbook_air", "unknown", "laptop", "MacBook Air", "notebook"] {
            XCTAssertFalse(OverdriveHealth(chassisClass: name).isDesktopChassis, name)
        }
        XCTAssertFalse(OverdriveHealth().isDesktopChassis)
    }

    func testTheActiveRungIsReadFromTheDaemonsTierName() {
        XCTAssertEqual(OverdriveHealth(activeTier: "max").activeRung, .max)
        XCTAssertEqual(OverdriveHealth(activeTier: "Mid").activeRung, .mid)
        XCTAssertEqual(OverdriveHealth(activeTier: "balanced").activeRung, .mid)
        XCTAssertEqual(OverdriveHealth(activeTier: "floor").activeRung, .floor)
        XCTAssertNil(OverdriveHealth(activeTier: "stock").activeRung, "Apple's own clock is no rung")
        XCTAssertNil(OverdriveHealth(activeTier: "apple_default").activeRung)
        XCTAssertNil(OverdriveHealth().activeRung)
    }

    /// The clock state shown as current comes from the sampled clock, a
    /// reading of what macOS is doing, never from the governor's own step.
    func testTheCurrentClockStateIsReadFromTheSample() {
        func rung(_ mhz: Double?) -> OverdriveHealth.Rung? {
            OverdriveHealth(
                activeTier: "max", gpuFreqMHz: mhz, maxFreqMHz: 1610, midFreqMHz: 1070, floorFreqMHz: 880
            ).sampledRung
        }
        XCTAssertEqual(rung(1608), .max)
        XCTAssertEqual(rung(1070.4), .mid, "the governor's step does not light a clock state")
        XCTAssertEqual(rung(900), .floor)
        XCTAssertEqual(rung(400), .floor)
        XCTAssertNil(rung(nil), "no sample, nothing lit")
        XCTAssertNil(OverdriveHealth(activeTier: "max", gpuFreqMHz: 1400).sampledRung, "no states to compare with")
    }

    func testTheClockIsPlacedOnTheLadderAndClamped() throws {
        // Explicit hardware floor (cltm_floor_freq_mhz) anchors the bar.
        func hwFraction(_ mhz: Double) -> Double? {
            OverdriveHealth(
                gpuFreqMHz: mhz, maxFreqMHz: 1620, midFreqMHz: 1278, floorFreqMHz: 796, cltmFloorFreqMHz: 636
            ).clockFraction
        }
        XCTAssertEqual(try XCTUnwrap(hwFraction(636)), 0, accuracy: 1e-9)
        XCTAssertEqual(try XCTUnwrap(hwFraction(658)), (658 - 636) / (1620 - 636), accuracy: 1e-9)
        XCTAssertEqual(try XCTUnwrap(hwFraction(1620)), 1, accuracy: 1e-9)
        XCTAssertEqual(try XCTUnwrap(hwFraction(400)), 0, accuracy: 1e-9, "below the P3 floor")
        XCTAssertEqual(try XCTUnwrap(hwFraction(2000)), 1, accuracy: 1e-9, "above the top rung")

        // Legacy 50% P-state floor (796 / 880 MHz) falls back to 636 MHz so 658 MHz renders inside the bar.
        let legacy658 = try XCTUnwrap(
            OverdriveHealth(gpuFreqMHz: 658, maxFreqMHz: 1620, floorFreqMHz: 796).clockFraction
        )
        XCTAssertEqual(legacy658, (658 - 636) / (1620 - 636), accuracy: 1e-9)
        XCTAssertGreaterThan(legacy658, 0)

        // No span to place it on.
        XCTAssertNil(OverdriveHealth(gpuFreqMHz: 1000, maxFreqMHz: 1000, floorFreqMHz: 1000).clockFraction)
        XCTAssertNil(OverdriveHealth(maxFreqMHz: 1610, floorFreqMHz: 880).clockFraction)
        XCTAssertNil(OverdriveHealth(gpuFreqMHz: 1000).clockFraction)
    }

    func testTheGuardsStateIsReadByItsWording() {
        func level(_ state: String?) -> OverdriveHealth.GuardLevel {
            OverdriveHealth(thermalGuardState: state).guardLevel
        }
        // The five states the daemon sends.
        XCTAssertEqual(level("inactive"), .inactive)
        XCTAssertEqual(level("normal"), .nominal)
        XCTAssertEqual(level("step_down_mid"), .steppedDown)
        XCTAssertEqual(level("step_down_floor"), .steppedDown)
        XCTAssertEqual(level("emergency_released"), .tripped)
        // Other wordings land on the same side.
        for state in ["off", "disabled", "idle", "Inactive"] {
            XCTAssertEqual(level(state), .inactive, state)
        }
        for state in ["nominal", "ok", "stable", "armed", "holding"] {
            XCTAssertEqual(level(state), .nominal, state)
        }
        for state in ["stepped_down", "step-down", "throttled", "cooling", "backoff", "warm", "rate_limited"] {
            XCTAssertEqual(level(state), .steppedDown, state)
        }
        for state in ["tripped", "critical", "emergency", "fault", "apple_default", "restored"] {
            XCTAssertEqual(level(state), .tripped, state)
        }
        // A state this build has not seen is not passed off as fine.
        XCTAssertEqual(level("calibrating"), .unknown)
        XCTAssertEqual(level(nil), .unknown)
        XCTAssertEqual(OverdriveHealth(thermalGuardState: "step-down").thermalGuardDisplay, "step down")
    }

    // MARK: - Translations

    func testTheNewStringsAreTranslatedInEveryLanguage() {
        let keys = [
            "Apple's own cooling and power. Nothing is changed.",
            "Starts the fans early, at about 80%, so speed holds steadier on long runs.",
            "Pins fans at full speed and requests High Power Mode on AC and battery. macOS still manages GPU clocks and thermal limits.",
            "High Power Mode is off: turn it on in System Settings > Battery.",
            "SoC Energy",
            "Manage models",
            "Drag a row onto another to reorder, or use the arrows. Hidden models stay on disk.",
            "Show hidden models",
            "Hidden",
            "Couldn't save the model list. Try again.",
            "The model in use always stays in the list.",
            "Move %@ up",
            "Move %@ down",
            "Show %@ in the list",
            "Hide %@ from the list",
            "Pins fans at full speed and requests High Power Mode on AC and battery. Works the same on Default and S-Mode. macOS still manages GPU clocks. Applies when MTPLX restarts.",
            "Overdrive is not available on this Mac.",
            "GPU clock",
            "Die temperature",
            "Desktop Macs such as Mac Studio have more cooling headroom, so the thermal guard rarely needs to step in.",
            "Thermal guard",
            "Stepped down to %@",
            "Back on Apple's defaults",
        ]
        L10n.resetBundleCache()
        for language in AppLanguage.allCases where language != .english {
            for key in keys {
                let value = L10n.string(key, language: language)
                XCTAssertFalse(value.isEmpty, "\(language.code): empty \(key)")
                XCTAssertNotEqual(value, key, "\(language.code): \(key) is still English")
            }
        }
        XCTAssertEqual(
            L10n.string("Move %@ up", language: .german, arguments: ["Flash-Next"]),
            "Flash-Next nach oben bewegen"
        )
        XCTAssertEqual(L10n.string("Hidden", language: .japanese), "非表示")
    }
}
