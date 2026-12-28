import XCTest
@testable import MTPLXAppCore

final class WebDashboardTests: XCTestCase {
    func testOptInSurvivesSettingsRoundTrip() throws {
        let decoder = JSONDecoder()
        var settings = try decoder.decode(MTPLXAppConfiguration.self, from: Data("{}".utf8))
        XCTAssertFalse(settings.keepWebDashboardRunning)
        XCTAssertEqual(settings.port, 8000)
        settings.keepWebDashboardRunning = true
        settings.port = 8001
        let saved = try JSONEncoder().encode(settings)
        let loaded = try decoder.decode(MTPLXAppConfiguration.self, from: saved)
        XCTAssertTrue(loaded.keepWebDashboardRunning)
        XCTAssertEqual(loaded.port, 8001)
    }
}
