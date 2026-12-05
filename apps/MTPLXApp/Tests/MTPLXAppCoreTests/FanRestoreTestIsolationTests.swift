import XCTest
@testable import MTPLXAppCore

/// A test run must never drive the Mac's real fans. A store built without
/// a `localFanRestorer` falls back to the local thermalforge restore, which
/// has to refuse to run any helper inside XCTest.
final class FanRestoreTestIsolationTests: XCTestCase {
    private var directory: URL!
    private var helper: URL!
    private var callLog: URL!
    private var marker: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-fan-isolation-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        helper = directory.appendingPathComponent("thermalforge")
        callLog = directory.appendingPathComponent("calls.log")
        marker = directory.appendingPathComponent("max-active.json")
        // A stand-in helper: records each call and reports fans on auto.
        let script = """
        #!/bin/sh
        echo "$1" >> "\(callLog.path)"
        if [ "$1" = "status" ]; then
          echo '{"fans":[{"mode":"auto","target_rpm":0}]}'
        fi
        exit 0
        """
        try script.write(to: helper, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: helper.path)
        try "{}".write(to: marker, atomically: true, encoding: .utf8)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    func testXCTestIsDetected() {
        XCTAssertTrue(MTPLXBackendStore.isRunningUnderXCTest)
    }

    func testDefaultFanRestoreRunsNoHelperUnderXCTest() async {
        let restored = await MTPLXBackendStore.restoreFanModeWithLocalThermalforge(
            candidates: [helper.path],
            marker: marker
        )

        XCTAssertFalse(restored)
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: callLog.path),
            "the fan helper ran inside XCTest"
        )
        XCTAssertTrue(FileManager.default.fileExists(atPath: marker.path))
    }

    func testFanRestoreStillRunsTheHelperOutsideXCTest() async throws {
        let restored = await MTPLXBackendStore.restoreFanModeWithLocalThermalforge(
            candidates: [helper.path],
            marker: marker,
            hardwareAllowed: true
        )

        XCTAssertTrue(restored)
        let calls = try String(contentsOf: callLog, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        XCTAssertEqual(calls, ["auto", "status"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }
}
