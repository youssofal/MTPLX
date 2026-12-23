import Foundation
import XCTest
import os

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// Model Controls › Fan Mode: when the engine refuses a live change because
/// Overdrive owns the fans, the picker goes back to the mode still in force
/// and the panel carries the same "applies on restart" line Settings shows.
@MainActor
final class ModelControlsFanModeTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    func testAFanModeRefusedUnderOverdriveReturnsThePickerToTheLiveModeAndShowsTheNotice() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-model-controls-fan-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let sleeper = root.appendingPathComponent("sleep-daemon")
        try "#!/bin/sh\nsleep 30\n".write(to: sleeper, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: sleeper.path)

        let settingsStore = MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        let supervisor = DaemonSupervisor()
        _ = try await supervisor.start(
            command: DaemonCommand(executableURL: sleeper, arguments: []),
            healthBaseURL: URL(string: "http://127.0.0.1:9")!,
            probeHealth: false
        )
        var initial = MTPLXAppConfiguration(
            model: "inkling2-mini-optimized-speed",
            port: 19_915,
            fanMode: "smart"
        )
        initial.overdriveMode = .balanced
        try settingsStore.save(initial)
        let fenced = OSAllocatedUnfairLock(initialState: true)
        let backend = MTPLXBackendStore(
            configuration: initial,
            settingsStore: settingsStore,
            supervisor: supervisor,
            fanModeSetter: { _, mode, _, _ in
                fenced.withLock { $0 }
                    ? FanModeResponse(verified: false, currentMode: "smart")
                    : FanModeResponse(verified: true, currentMode: mode)
            }
        )
        let snap = supervisor.supervisionSnapshot()
        backend.applySupervisorSnapshot(
            DaemonSupervisionSnapshot(
                revision: snap.revision,
                state: .running,
                restartStatus: .runningAfterRestart(attempt: 1),
                restartCount: 0,
                lifecycleEpoch: snap.lifecycleEpoch,
                recoveryGeneration: 0
            )
        )

        // Refused: the picker shows Smart again, the choice is still saved,
        // legacy overdrive_mode is normalized to .off, and one sentence says
        // the fans are not held, with the button that sets the helper up.
        let refused = await InferenceParamsOverlay.applyFanMode(.max, backend: backend)
        XCTAssertEqual(refused, .smart)
        XCTAssertEqual(try settingsStore.load().fanMode, "max")
        XCTAssertEqual(try settingsStore.load().overdriveMode, .off)
        let shown = InferenceParamsSnapshot(backend: backend, configuredModelFamily: "inkling2")
        XCTAssertEqual(shown.fanModeApplyNotice?.hasPrefix("Max is saved, but MTPLX cannot hold the fans"), true)
        XCTAssertEqual(shown.currentFanMode, "smart")

        // Applied live: the picker keeps the pick and the line goes away.
        fenced.withLock { $0 = false }
        let applied = await InferenceParamsOverlay.applyFanMode(.max, backend: backend)
        XCTAssertEqual(applied, .max)
        XCTAssertNil(
            InferenceParamsSnapshot(backend: backend, configuredModelFamily: "inkling2").fanModeApplyNotice
        )
        await supervisor.stop(graceSeconds: 0)
    }
}
