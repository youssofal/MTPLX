import XCTest
@testable import MTPLXAppCore

final class WebDashboardTests: XCTestCase {
    private let decoder = JSONDecoder()

    func testOptInSurvivesSettingsRoundTrip() throws {
        var settings = try decoder.decode(MTPLXAppConfiguration.self, from: Data("{}".utf8))
        XCTAssertFalse(settings.keepWebDashboardRunning)
        XCTAssertEqual(settings.port, 8000)
        XCTAssertEqual(settings.webDashboardPort, MTPLXAppConfiguration.defaultWebDashboardPort)
        XCTAssertFalse(settings.webDashboardLan)
        settings.keepWebDashboardRunning = true
        settings.webDashboardPort = 8100
        settings.webDashboardLan = true
        let saved = try JSONEncoder().encode(settings)
        let loaded = try decoder.decode(MTPLXAppConfiguration.self, from: saved)
        XCTAssertTrue(loaded.keepWebDashboardRunning)
        XCTAssertEqual(loaded.webDashboardPort, 8100)
        XCTAssertTrue(loaded.webDashboardLan)
    }

    /// A settings file from before the 2026-12-28 port split carries no
    /// `web_dashboard_port` and a `port` of 8001 (the old dashboard bump).
    /// Decoding moves the engine back to 8000 and parks the panel on 8001.
    func testLegacyBumpMigratesEngineBackTo8000() throws {
        let legacy = """
        {"port": 8001, "keep_web_dashboard_running": true}
        """
        let loaded = try decoder.decode(MTPLXAppConfiguration.self, from: Data(legacy.utf8))
        XCTAssertEqual(loaded.port, 8000)
        XCTAssertEqual(loaded.webDashboardPort, MTPLXAppConfiguration.defaultWebDashboardPort)
        XCTAssertTrue(loaded.keepWebDashboardRunning)
        XCTAssertTrue(loaded.webDashboardPortMigrated)
    }

    /// A file that already states the web port is left alone even when the
    /// engine sits on 8001: the user chose that deliberately.
    func testStatedWebPortIsNotMigrated() throws {
        let explicit = """
        {"port": 8001, "keep_web_dashboard_running": true, "web_dashboard_port": 9000}
        """
        let loaded = try decoder.decode(MTPLXAppConfiguration.self, from: Data(explicit.utf8))
        XCTAssertEqual(loaded.port, 8001)
        XCTAssertEqual(loaded.webDashboardPort, 9000)
    }

    /// An absent or out-of-range web port falls back to the default.
    func testWebDashboardPortNormalization() {
        XCTAssertEqual(MTPLXAppConfiguration.normalizedWebDashboardPort(nil), 8001)
        XCTAssertEqual(MTPLXAppConfiguration.normalizedWebDashboardPort(0), 8001)
        XCTAssertEqual(MTPLXAppConfiguration.normalizedWebDashboardPort(-5), 8001)
        XCTAssertEqual(MTPLXAppConfiguration.normalizedWebDashboardPort(70000), 8001)
        XCTAssertEqual(MTPLXAppConfiguration.normalizedWebDashboardPort(8080), 8080)
    }
}