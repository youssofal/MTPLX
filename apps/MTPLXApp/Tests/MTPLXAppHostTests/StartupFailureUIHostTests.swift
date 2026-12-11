import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

final class StartupFailureUIHostTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    func testLiveTabMapsCrashedToDegradedInsteadOfIdleDim() {
        XCTAssertEqual(
            LiveTab.nonRunningGaugeMode(for: .crashed, loadingPhase: { .starting }),
            .degraded
        )
        XCTAssertEqual(
            LiveTab.nonRunningGaugeMode(for: .degraded, loadingPhase: { .starting }),
            .degraded
        )
        XCTAssertEqual(
            LiveTab.nonRunningGaugeMode(for: .stopped, loadingPhase: { .starting }),
            .dim
        )
        XCTAssertNil(
            LiveTab.nonRunningGaugeMode(for: .running, loadingPhase: { .starting })
        )
    }

    func testChatEmptyStateSurfacesDegradedAndCrashedErrorsInline() throws {
        let degraded = try XCTUnwrap(
            ChatConversationEmptyStateView.resolveStartupState(
                daemonState: .degraded("ModelCompatibilityError: Unsupported checkpoint"),
                startupPhase: .failed("ModelCompatibilityError: Unsupported checkpoint"),
                selectedModel: "/models/qwen4-ft"
            )
        )
        XCTAssertTrue(degraded.isFailure)
        XCTAssertEqual(degraded.title, "Startup failed")
        XCTAssertEqual(degraded.detail, "ModelCompatibilityError: Unsupported checkpoint")

        let crashed = try XCTUnwrap(
            ChatConversationEmptyStateView.resolveStartupState(
                daemonState: .crashed(1),
                startupPhase: .idle,
                selectedModel: "/models/qwen4-ft"
            )
        )
        XCTAssertTrue(crashed.isFailure)
        XCTAssertEqual(crashed.title, "Startup failed")
        XCTAssertEqual(crashed.detail, "Crashed (exit code 1).")

        XCTAssertNil(
            ChatConversationEmptyStateView.resolveStartupState(
                daemonState: .running,
                startupPhase: .ready,
                selectedModel: "/models/qwen4-ft"
            )
        )
        XCTAssertNil(
            ChatConversationEmptyStateView.resolveStartupState(
                daemonState: .stopped,
                startupPhase: .idle,
                selectedModel: "/models/qwen4-ft"
            )
        )
    }

    func testModelPickerSurfacesActualSwitchFailureReason() {
        let fromSwitch = ModelPickerOverlay.userFacingSwitchError(
            ModelSwitchError.startupFailed("ModelCompatibilityError: Missing lut4_lm metadata"),
            port: 8000
        )
        XCTAssertEqual(fromSwitch, "ModelCompatibilityError: Missing lut4_lm metadata")

        let fromLaunch = ModelPickerOverlay.userFacingSwitchError(
            DaemonSupervisorError.launchFailed(
                "daemon exited before /health became ready: Traceback (most recent call last): | ValueError: Weight shape mismatch"
            ),
            port: 8000
        )
        XCTAssertEqual(fromLaunch, "ValueError: Weight shape mismatch")
    }
}
