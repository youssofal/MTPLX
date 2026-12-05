import XCTest

@testable import MTPLXAppCore

/// Claude Code (`ENABLE_TOOL_SEARCH`) and MTPLX's copy of the Claude app
/// (`toolSearchEnabled`) follow what the running daemon says it can serve:
/// `/health` `anthropic_tool_search`. The CLI reads the same field
/// (`health.get("anthropic_tool_search") is not False`, mtplx/commands/public.py),
/// and writes the same bytes (mtplx/agent_clients.py `claude_code_env`,
/// `build_claude_desktop_plan`).
final class AnthropicToolSearchTests: XCTestCase {
    private func health(toolSearch: String?) throws -> HealthPayload {
        let field = toolSearch.map { #", "anthropic_tool_search": \#($0)"# } ?? ""
        let json = """
        {"ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
         "load_mtp": true, "mtp_enabled": true, "depth": 3, "profile": {},
         "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen3"\(field)}
        """
        return try JSONDecoder().decode(HealthPayload.self, from: Data(json.utf8))
    }

    private func integration() -> AgentCLIIntegration {
        AgentCLIIntegration(
            clientsDirectory: URL(fileURLWithPath: "/tmp/c"),
            handoffDirectory: URL(fileURLWithPath: "/tmp/h")
        )
    }

    // MARK: - /health

    func testTheDaemonsAnswerIsRead() throws {
        let on = try health(toolSearch: "true")
        XCTAssertEqual(on.anthropicToolSearch?.supported, true)
        XCTAssertTrue(on.servesAnthropicToolSearch)

        let off = try health(toolSearch: "false")
        XCTAssertEqual(off.anthropicToolSearch?.supported, false)
        XCTAssertFalse(off.servesAnthropicToolSearch)
    }

    /// An older daemon does not send the field: its clients always asked for
    /// tool search, and still do.
    func testADaemonThatDoesNotSayKeepsToolSearchOn() throws {
        let silent = try health(toolSearch: nil)
        XCTAssertNil(silent.anthropicToolSearch)
        XCTAssertTrue(silent.servesAnthropicToolSearch)
        XCTAssertTrue(try health(toolSearch: "null").servesAnthropicToolSearch)
    }

    /// Only an outright false turns it off, and a value of another type never
    /// makes `/health` undecodable (the liveness watchdog reads the same payload).
    func testAnUnexpectedValueNeitherBreaksHealthNorTurnsToolSearchOff() throws {
        for raw in [#""false""#, "0", "1", #"{"enabled": false}"#, "[]"] {
            let payload = try health(toolSearch: raw)
            XCTAssertNil(payload.anthropicToolSearch?.supported, raw)
            XCTAssertTrue(payload.servesAnthropicToolSearch, raw)
            XCTAssertTrue(payload.ok, raw)
            XCTAssertEqual(payload.contextWindow, 262_144, raw)
        }
    }

    func testTheFieldRoundTrips() throws {
        for value in [true, false] {
            let data = try JSONEncoder().encode(AnthropicToolSearchHealth(supported: value))
            XCTAssertEqual(String(decoding: data, as: UTF8.self), value ? "true" : "false")
            XCTAssertEqual(
                try JSONDecoder().decode(AnthropicToolSearchHealth.self, from: data).supported,
                value
            )
        }
    }

    // MARK: - Claude Code

    func testClaudeCodeIsToldWhatTheServerServes() {
        func plan(toolSearch: Bool?) -> AgentCLIPlan {
            let settings = "/tmp/c/claude-code/settings.json"
            if let toolSearch {
                return AgentCLIIntegration.plan(
                    client: .claudeCode,
                    baseURL: "http://127.0.0.1:8000",
                    modelID: "mtplx-qwen4-35b-a3b-optimized-speed",
                    contextWindow: 262_144,
                    apiKey: nil,
                    settingsPath: settings,
                    toolSearch: toolSearch
                )
            }
            return AgentCLIIntegration.plan(
                client: .claudeCode,
                baseURL: "http://127.0.0.1:8000",
                modelID: "mtplx-qwen4-35b-a3b-optimized-speed",
                contextWindow: 262_144,
                apiKey: nil,
                settingsPath: settings
            )
        }
        XCTAssertEqual(plan(toolSearch: nil).env["ENABLE_TOOL_SEARCH"], "true")
        XCTAssertEqual(plan(toolSearch: true).env["ENABLE_TOOL_SEARCH"], "true")
        XCTAssertEqual(plan(toolSearch: true), plan(toolSearch: nil))

        let off = plan(toolSearch: false)
        XCTAssertEqual(off.env["ENABLE_TOOL_SEARCH"], "false")
        // The 0600 settings file Claude Code reads says the same thing.
        let settings = off.files["/tmp/c/claude-code/settings.json"] ?? ""
        XCTAssertTrue(settings.contains(#""ENABLE_TOOL_SEARCH": "false""#), settings)
        XCTAssertFalse(settings.contains(#""ENABLE_TOOL_SEARCH": "true""#), settings)
        // Nothing else moves with it.
        var offEnv = off.env
        offEnv["ENABLE_TOOL_SEARCH"] = "true"
        XCTAssertEqual(offEnv, plan(toolSearch: true).env)
        XCTAssertEqual(off.argv, plan(toolSearch: true).argv)
    }

    func testTheDaemonPlanCarriesTheHealthAnswer() throws {
        let integration = integration()
        func env(_ payload: HealthPayload?) -> [String: String] {
            integration.plan(
                client: .claudeCode,
                configuration: MTPLXAppConfiguration(model: "/models/Qwen3.8-27B-MTPLX-Optimized-Speed"),
                baseURL: URL(string: "http://127.0.0.1:8000")!,
                apiKey: nil,
                servedWindow: ServedExecutionWindow(tokens: 65_536),
                toolSearch: payload?.servesAnthropicToolSearch ?? true
            ).env
        }
        XCTAssertEqual(env(nil)["ENABLE_TOOL_SEARCH"], "true")
        XCTAssertEqual(env(try health(toolSearch: nil))["ENABLE_TOOL_SEARCH"], "true")
        XCTAssertEqual(env(try health(toolSearch: "true"))["ENABLE_TOOL_SEARCH"], "true")
        XCTAssertEqual(env(try health(toolSearch: "false"))["ENABLE_TOOL_SEARCH"], "false")
    }

    func testCodexHasNoToolSearchSwitchToFlip() {
        let on = AgentCLIIntegration.plan(
            client: .codex, baseURL: "http://127.0.0.1:8000", modelID: "m", contextWindow: nil,
            apiKey: nil, settingsPath: "/tmp/s", toolSearch: true
        )
        let off = AgentCLIIntegration.plan(
            client: .codex, baseURL: "http://127.0.0.1:8000", modelID: "m", contextWindow: nil,
            apiKey: nil, settingsPath: "/tmp/s", toolSearch: false
        )
        XCTAssertEqual(on, off)
        XCTAssertNil(off.env["ENABLE_TOOL_SEARCH"])
    }

    // MARK: - The Claude app

    func testTheClaudeAppIsToldWhatTheServerServes() throws {
        func entry(toolSearch: Bool?) throws -> [String: Any] {
            let plan = toolSearch.map {
                ClaudeDesktopIntegration.plan(
                    appPath: "/Applications/Claude.app",
                    baseURL: "http://127.0.0.1:8000/",
                    apiKey: nil,
                    userData: "/tmp/u",
                    toolSearch: $0
                )
            } ?? ClaudeDesktopIntegration.plan(
                appPath: "/Applications/Claude.app",
                baseURL: "http://127.0.0.1:8000/",
                apiKey: nil,
                userData: "/tmp/u"
            )
            let text = try XCTUnwrap(
                plan.files["/tmp/u-3p/configLibrary/\(ClaudeDesktopIntegration.configID).json"]
            )
            return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
        }
        XCTAssertEqual(try entry(toolSearch: nil)["toolSearchEnabled"] as? Bool, true)
        XCTAssertEqual(try entry(toolSearch: true)["toolSearchEnabled"] as? Bool, true)
        let off = try entry(toolSearch: false)
        XCTAssertEqual(off["toolSearchEnabled"] as? Bool, false)
        // The gateway it points at is untouched.
        XCTAssertEqual(off["inferenceGatewayBaseUrl"] as? String, "http://127.0.0.1:8000")
        XCTAssertEqual(off["inferenceProvider"] as? String, "gateway")
    }
}
