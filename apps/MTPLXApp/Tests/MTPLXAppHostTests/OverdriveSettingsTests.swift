import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// Settings › Cooling shows the daemon's `overdrive` report as one card:
/// the GPU clock against the ladder detected for this Mac, the die
/// temperature, the fans and the thermal guard. These pin what the card
/// says for a full report, a partial one, a desktop Mac and a Mac the
/// daemon cannot drive, and that nothing is drawn without a report.
final class OverdriveSettingsTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    private let laptopStepDown = OverdriveHealth(
        mode: "max", activeTier: "mid", gpuFreqMHz: 1070.4, maxFreqMHz: 1610, midFreqMHz: 1070,
        floorFreqMHz: 880, dieTempC: 86.4, fanRPM: 3200, thermalGuardState: "step_down_mid",
        controlMode: "thermal_headroom", chassisClass: "macbook_pro", supported: true
    )

    func testNothingIsShownWithoutAReport() {
        XCTAssertNil(OverdriveReadout(nil))
        XCTAssertNil(OverdriveReadout(OverdriveHealth()), "an empty report is no report")
    }

    func testAFullReportShowsTheClockTheLadderAndTheGuard() throws {
        let readout = try XCTUnwrap(OverdriveReadout(laptopStepDown))
        XCTAssertEqual(readout.clock, Format.integer(1070))
        XCTAssertEqual(try XCTUnwrap(readout.clockFraction), (1070.4 - 636) / (1610 - 636), accuracy: 1e-9)

        XCTAssertEqual(readout.rungs.map(\.rung), [.floor, .mid, .max], "lowest rung first")
        XCTAssertEqual(readout.rungs.map(\.label), ["Low", "Mid", "Max"])
        XCTAssertEqual(readout.rungs.map(\.value), [Format.integer(880), Format.integer(1070), Format.integer(1610)])
        XCTAssertEqual(readout.rungs.map(\.active), [false, true, false], "the clock state the sample is in is lit")

        XCTAssertEqual(readout.dieTemperature, "86")
        XCTAssertEqual(readout.fanRPM, Format.integer(3200))
        XCTAssertEqual(readout.guardState, "Stepped down to Mid")
        XCTAssertEqual(readout.guardLevel, .steppedDown)
        XCTAssertFalse(readout.unsupported)
        XCTAssertFalse(readout.showsDesktopNote, "a laptop gets no desktop note")
    }

    func testAPartialReportShowsOnlyWhatItHas() throws {
        let readout = try XCTUnwrap(OverdriveReadout(OverdriveHealth(mode: "balanced", gpuFreqMHz: 1480)))
        XCTAssertEqual(readout.clock, Format.integer(1480))
        XCTAssertNil(readout.clockFraction)
        XCTAssertTrue(readout.rungs.isEmpty)
        XCTAssertNil(readout.dieTemperature)
        XCTAssertNil(readout.fanRPM)
        XCTAssertNil(readout.guardState)
        XCTAssertEqual(readout.guardLevel, .unknown)
        XCTAssertFalse(readout.unsupported)
        XCTAssertFalse(readout.showsDesktopNote)
    }

    func testADesktopMacGetsTheCalmNote() throws {
        var studio = laptopStepDown
        studio.chassisClass = "desktop_studio_mini"
        studio.thermalGuardState = "normal"
        studio.activeTier = "max"
        studio.gpuFreqMHz = 1608
        let readout = try XCTUnwrap(OverdriveReadout(studio))
        XCTAssertTrue(readout.showsDesktopNote)
        XCTAssertEqual(readout.guardLevel, .nominal)
        XCTAssertEqual(readout.guardState, "Nominal")
        XCTAssertEqual(readout.rungs.map(\.active), [false, false, true])
    }

    func testTheGuardsFiveStatesReadInPlainWords() throws {
        func guardState(_ state: String) throws -> String? {
            try XCTUnwrap(OverdriveReadout(OverdriveHealth(thermalGuardState: state))).guardState
        }
        XCTAssertEqual(try guardState("inactive"), "Inactive")
        XCTAssertEqual(try guardState("normal"), "Nominal")
        XCTAssertEqual(try guardState("step_down_mid"), "Stepped down to Mid")
        XCTAssertEqual(try guardState("step_down_floor"), "Stepped down to Low")
        XCTAssertEqual(try guardState("emergency_released"), "Back on Apple's defaults")
        XCTAssertEqual(try guardState("Step_Down_Floor"), "Stepped down to Low", "whatever the case")
        // A state from a newer daemon is shown as written, never dropped.
        XCTAssertEqual(try guardState("sensor_fault_hold"), "sensor fault hold")
    }

    /// With Overdrive off the daemon still reports: the card shows the
    /// clock macOS is running and the state it is in, with the guard idle.
    /// The lit state follows the sample, never the governor's step.
    func testWithOverdriveOffTheCardShowsTheClockAndAnIdleGuard() throws {
        let readout = try XCTUnwrap(OverdriveReadout(OverdriveHealth(
            mode: "off", activeTier: "stock", gpuFreqMHz: 1398, maxFreqMHz: 1610, midFreqMHz: 1256,
            floorFreqMHz: 805, dieTempC: 62.1, fanRPM: 1400, thermalGuardState: "inactive",
            controlMode: "thermal_headroom", chassisClass: "macbook_pro", supported: true
        )))
        XCTAssertEqual(readout.clock, Format.integer(1398))
        XCTAssertEqual(readout.rungs.map(\.active), [false, true, false])
        XCTAssertEqual(readout.guardState, "Inactive")
        XCTAssertEqual(readout.guardLevel, .inactive)
        XCTAssertFalse(readout.unsupported)
    }

    func testAMacTheDaemonCannotDriveSaysSoWithTheDaemonsReason() throws {
        let readout = try XCTUnwrap(OverdriveReadout(OverdriveHealth(
            chassisClass: "desktop_studio_mini",
            supported: false,
            reason: "This Mac has no clock control."
        )))
        XCTAssertTrue(readout.unsupported)
        XCTAssertEqual(
            readout.unsupportedMessage,
            "Overdrive is not available on this Mac. This Mac has no clock control."
        )
        XCTAssertFalse(readout.showsDesktopNote, "the note is about a governor that is running")
        XCTAssertNil(readout.clock)

        // A fanless Mac still reports its clock ladder and temperature, so
        // the card keeps them and adds the reason.
        let fanless = try XCTUnwrap(OverdriveReadout(OverdriveHealth(
            mode: "max", activeTier: "stock", maxFreqMHz: 1398, midFreqMHz: 1090, floorFreqMHz: 700,
            dieTempC: 48, fanRPM: 0, thermalGuardState: "inactive", controlMode: "telemetry_only",
            chassisClass: "macbook_air", supported: false,
            reason: "Fanless chassis detected (MacBook Air); active thermal headroom control is unavailable (telemetry only)."
        )))
        XCTAssertTrue(fanless.unsupported)
        XCTAssertEqual(fanless.rungs.count, 3)
        XCTAssertEqual(fanless.dieTemperature, "48")
        XCTAssertEqual(fanless.fanRPM, Format.integer(0))
        XCTAssertTrue(fanless.unsupportedMessage.hasPrefix("Overdrive is not available on this Mac. Fanless chassis"))

        let noReason = try XCTUnwrap(OverdriveReadout(OverdriveHealth(supported: false)))
        XCTAssertEqual(noReason.unsupportedMessage, "Overdrive is not available on this Mac.")
    }

    /// Live QA, 9 Dec 2026: Setup said "Fan control ready", then Cooling on
    /// the Default tier said the fan controller was missing. On that tier
    /// the daemon does not look for the helper, so the card does not repeat
    /// its guess; with a tier that manages cooling it reports what it found.
    func testDefaultCoolingDoesNotClaimTheFanHelperIsMissing() throws {
        let reason = "Fan controller (ThermalForge) is not available; running in telemetry-only mode."
        let onDefault = try XCTUnwrap(OverdriveReadout(OverdriveHealth(
            mode: "off", dieTempC: 52, fanRPM: 1400, thermalGuardState: "off",
            controlMode: "telemetry_only", chassisClass: "macbook_pro", supported: false, reason: reason
        )))
        XCTAssertFalse(onDefault.unsupported)
        XCTAssertNil(onDefault.clock, "no sample: the card draws its placeholder, not an empty line")
        XCTAssertNotNil(onDefault.guardState)

        let onOverdrive = try XCTUnwrap(OverdriveReadout(OverdriveHealth(
            mode: "max", controlMode: "telemetry_only", chassisClass: "macbook_pro",
            supported: false, reason: reason
        )))
        XCTAssertTrue(onOverdrive.unsupported)
        XCTAssertTrue(onOverdrive.unsupportedMessage.hasSuffix(reason))

        let fanlessOnDefault = try XCTUnwrap(OverdriveReadout(OverdriveHealth(
            mode: "off", controlMode: "telemetry_only", chassisClass: "macbook_air", supported: false
        )))
        XCTAssertTrue(fanlessOnDefault.unsupported, "a Mac without fans is unsupported on every tier")
    }

    func testTheCardReadsInTheActiveLanguage() throws {
        L10n.activate(.german)
        let readout = try XCTUnwrap(OverdriveReadout(laptopStepDown))
        XCTAssertEqual(readout.rungs.map(\.label), ["Niedrig", "Mitte", "Max"])
        XCTAssertEqual(readout.guardState, "Auf Mitte zurückgeschaltet")
        let unsupported = try XCTUnwrap(OverdriveReadout(OverdriveHealth(supported: false)))
        XCTAssertEqual(unsupported.unsupportedMessage, "Overdrive ist auf diesem Mac nicht verfügbar.")
    }

    /// The card draws for every shape of report, at the width a Settings
    /// row gives it and at the narrowest the page gets.
    @MainActor
    func testTheCardDrawsForEveryShapeOfReport() throws {
        var studio = laptopStepDown
        studio.chassisClass = "desktop_studio_mini"
        let reports: [(name: String, health: OverdriveHealth)] = [
            ("full", laptopStepDown),
            ("desktop", studio),
            ("partial", OverdriveHealth(mode: "balanced", gpuFreqMHz: 1480)),
            ("unsupported", OverdriveHealth(supported: false, reason: "This Mac has no clock control.")),
            ("no clock sample", OverdriveHealth(mode: "off", dieTempC: 52, fanRPM: 1400, thermalGuardState: "off")),
        ]
        for report in reports {
            let readout = try XCTUnwrap(OverdriveReadout(report.health), report.name)
            for width in [CGFloat(700), 360] {
                let renderer = ImageRenderer(
                    content: OverdriveTelemetryCard(readout: readout, motionEnabled: false)
                        .frame(width: width)
                )
                renderer.scale = 2
                let image = try XCTUnwrap(renderer.cgImage, "\(report.name) at \(width): nothing drawn")
                XCTAssertEqual(CGFloat(image.width) / 2, width, accuracy: 1, report.name)
                XCTAssertGreaterThan(CGFloat(image.height) / 2, 30, "\(report.name) at \(width)")
                XCTAssertLessThan(CGFloat(image.height) / 2, 260, "\(report.name) at \(width): the card stays compact")
            }
        }
    }

    /// The badge beside the label is drawn in capitals, whatever the case
    /// of the catalog's word.
    @MainActor
    func testTheExperimentalBadgeDraws() throws {
        let renderer = ImageRenderer(content: SettingsRowBadge(text: tr("Experimental")))
        renderer.scale = 2
        let image = try XCTUnwrap(renderer.cgImage)
        XCTAssertGreaterThan(image.width, 40)
        XCTAssertLessThan(CGFloat(image.height) / 2, 24, "a tag, not a banner")
    }
}
