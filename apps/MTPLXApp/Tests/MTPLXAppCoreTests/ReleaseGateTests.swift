import XCTest

@testable import MTPLXAppCore

/// The founder, 22 November 2026: MTPLX 2.13's Start button offered what 2.12.3 offered and nothing new; Claude
/// Code, Codex and DeepSeek Harness arrive in MTPLX 3 behind one switch (`LaunchTarget.v3AgentClients`, with the
/// CLI's `V3_AGENT_CLIENTS` in mtplx/release_gates.py). MTPLX 3 turns it on. Their launch code keeps its own tests
/// (the lane parity, the client plans and the command builder enumerate every case); these say what a user can pick.
final class ReleaseGateTests: XCTestCase {
    private let v3Clients: [LaunchTarget] = [.claudeCode, .codex, .deepseekHarness]

    func testMTPLX3OffersClaudeCodeCodexAndDeepSeekHarness() {
        XCTAssertTrue(LaunchTarget.v3AgentClients)
        for target in v3Clients {
            XCTAssertTrue(target.isOffered(), target.rawValue)
            XCTAssertTrue(LaunchTarget.offered().contains(target), target.rawValue)
        }
    }

    func testTheStartListIsEveryTargetInItsOrder() {
        XCTAssertEqual(LaunchTarget.offered(), LaunchTarget.allCases)
        XCTAssertEqual(
            LaunchTarget.offered(),
            [.chat, .openWebUI, .pi, .openCode, .hermes, .claudeCode, .codex, .deepseekHarness, .benchmark, .other]
        )
    }

    /// The switch still gates exactly the three, in both states: nothing else appears or disappears with it.
    func testTheSwitchGatesOnlyTheThreeV3Clients() {
        XCTAssertEqual(LaunchTarget.offered(v3AgentClients: true), LaunchTarget.allCases)
        XCTAssertEqual(
            LaunchTarget.offered(v3AgentClients: false),
            [.chat, .openWebUI, .pi, .openCode, .hermes, .benchmark, .other]
        )
        for target in LaunchTarget.allCases {
            XCTAssertTrue(target.isOffered(v3AgentClients: true), target.rawValue)
            XCTAssertEqual(
                target.isOffered(v3AgentClients: false),
                !v3Clients.contains(target),
                target.rawValue
            )
        }
    }

    /// Each of the three opens a daemon like every other client target and names itself in the picker.
    func testEachV3ClientIsACompleteStartTarget() {
        for target in v3Clients {
            XCTAssertTrue(target.spawnsDaemon, target.rawValue)
            XCTAssertFalse(target.hasInlineForm, target.rawValue)
            XCTAssertFalse(target.title.isEmpty, target.rawValue)
            XCTAssertFalse(target.tagline.isEmpty, target.rawValue)
            XCTAssertFalse(target.systemImage.isEmpty, target.rawValue)
        }
    }
}
