import Foundation

/// The Claude desktop app opened as MTPLX's own instance, for Claude Code
/// when the user picks "MTPLX's Claude app" (`claude_code_opens_in =
/// "mtplx-app"`). EXPERIMENTAL, NOT LIVE-TESTED: never the default.
///
/// Swift twin of the Claude desktop part of `mtplx/agent_clients.py`
/// (`build_claude_desktop_plan`, `mtplx connect claude-code --desktop`).
/// `open -n` with an MTPLX-owned `--user-data-dir` and an MTPLX-owned config
/// library (`<userData>-3p/configLibrary`, which names MTPLX as the app's
/// gateway) should give a separate Claude window on MTPLX beside the user's
/// own. The user's Claude app, its data folder and `~/.claude` are never read
/// or written. Two limits are known: the app lists only Anthropic model ids,
/// so MTPLX's model shows under an Anthropic name (MTPLX answers any chat
/// model id with the served model), and whether a signed build honours
/// `--user-data-dir` is proven only by its first launch.
public struct ClaudeDesktopApp: Equatable, Sendable {
    public let path: String
    public let version: String
}

public struct ClaudeDesktopPlan: Equatable, Sendable {
    public let argv: [String]
    /// Path to text (written 0600).
    public let files: [String: String]
    public let folders: [String]
}

public enum ClaudeDesktopIntegration {
    public static let bundleIdentifier = "com.anthropic.claudefordesktop"
    // Code budgets context from the alias even when the picker shows a local model.
    static func modelAlias(contextWindow: Int?) -> String {
        (contextWindow ?? 0) >= 1_000_000 ? "claude-opus-5-5" : "claude-sonnet-4-5"
    }
    /// MTPLX's one entry in its own config library.
    static let configID = "6d9f1a2c-0b7e-4c1f-9a51-6d7c3f2e8b10"

    public static func findApp(
        searchDirectories: [URL] = [
            URL(fileURLWithPath: "/Applications", isDirectory: true),
            URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
                .appendingPathComponent("Applications", isDirectory: true),
        ]
    ) -> ClaudeDesktopApp? {
        for root in searchDirectories {
            let bundle = root.appendingPathComponent("Claude.app", isDirectory: true)
            guard let data = try? Data(contentsOf: bundle.appendingPathComponent("Contents/Info.plist")),
                  let info = try? PropertyListSerialization.propertyList(from: data, format: nil)
                    as? [String: Any],
                  info["CFBundleIdentifier"] as? String == bundleIdentifier
            else { continue }
            return ClaudeDesktopApp(
                path: bundle.path,
                version: info["CFBundleShortVersionString"] as? String ?? ""
            )
        }
        return nil
    }

    /// `build_claude_desktop_plan`, byte for byte. `toolSearch` turns on the
    /// app's own `toolSearchEnabled`: without it the app sends every MCP tool
    /// up front at a gateway (17 Nov, the founder's config: 901 tools and
    /// 307,363 prompt tokens on Flash-Next, past its window; with it 34 tools
    /// and 41,582 tokens). It is the server's `/health`
    /// `anthropic_tool_search`: a server that says it cannot serve tool
    /// search gets `false`, and one that does not say (an older server)
    /// gets `true`, as its clients always did.
    ///
    /// `modelDisplayName` sets `labelOverride` on the gateway model entry
    /// (alongside `anthropicFamilyTier` and `isFamilyDefault`) so the Claude
    /// app picker shows MTPLX's real model name while keeping the
    /// gateway-accepted Anthropic model alias.
    public static func plan(
        appPath: String,
        baseURL: String,
        apiKey: String?,
        userData: String,
        toolSearch: Bool = true,
        modelDisplayName: String? = nil,
        contextWindow: Int? = nil
    ) -> ClaudeDesktopPlan {
        let library = userData + "-3p/configLibrary"
        var base = baseURL
        while base.hasSuffix("/") { base.removeLast() }
        let q = AgentCLIIntegration.jsonString
        let meta = "{\n  \"appliedId\": \(q(configID))\n}\n"
        var modelLines = [
            "    {",
            "      \"anthropicFamilyTier\": \"opus\",",
            "      \"isFamilyDefault\": true,",
        ]
        if let label = modelDisplayName?.trimmingCharacters(in: .whitespacesAndNewlines),
           !label.isEmpty
        {
            modelLines.append("      \"labelOverride\": \(q(label)),")
        }
        modelLines.append("      \"name\": \(q(modelAlias(contextWindow: contextWindow)))")
        modelLines.append("    }")
        // json.dumps(entry, indent=2, sort_keys=True)
        let entry = ([
            "{",
            "  \"deploymentMode\": \"3p\",",
            "  \"inferenceGatewayApiKey\": \(q(apiKey ?? AgentCLIIntegration.localAPIKey)),",
            "  \"inferenceGatewayBaseUrl\": \(q(base)),",
            "  \"inferenceModels\": [",
        ] + modelLines + [
            "  ],",
            "  \"inferenceProvider\": \"gateway\",",
            "  \"toolSearchEnabled\": \(toolSearch ? "true" : "false")",
            "}",
        ]).joined(separator: "\n") + "\n"
        return ClaudeDesktopPlan(
            argv: ["/usr/bin/open", "-n", appPath, "--args", "--user-data-dir=\(userData)"],
            files: [
                "\(library)/_meta.json": meta,
                "\(library)/\(configID).json": entry,
            ],
            folders: [userData, userData + "-3p"]
        )
    }
}

extension AgentCLIIntegration {
    public var claudeDesktopUserData: URL {
        clientsDirectory
            .appendingPathComponent("claude-desktop", isDirectory: true)
            .appendingPathComponent("user-data", isDirectory: true)
    }

    /// Opens the Claude app as MTPLX's own instance on the running daemon.
    /// Experimental: the copy is not tracked, so Stop does not close it.
    @MainActor
    public func launchClaudeDesktop(
        app: ClaudeDesktopApp,
        baseURL: URL,
        apiKey: String?,
        toolSearch: Bool = true,
        modelDisplayName: String? = nil,
        contextWindow: Int? = nil
    ) async -> AgentCLILaunchResult {
        let plan = ClaudeDesktopIntegration.plan(
            appPath: app.path,
            baseURL: baseURL.absoluteString,
            apiKey: apiKey,
            userData: claudeDesktopUserData.path,
            toolSearch: toolSearch,
            modelDisplayName: modelDisplayName,
            contextWindow: contextWindow
        )
        let command = plan.argv.map(Self.shellQuote).joined(separator: " ")
        func result(_ action: AgentCLILaunchAction, _ detail: String) -> AgentCLILaunchResult {
            AgentCLILaunchResult(
                client: .claudeCode,
                action: action,
                command: command,
                detail: detail,
                terminalHandoffLease: nil
            )
        }
        do {
            for folder in plan.folders {
                try MTPLXTerminalHandoffLease.prepareArtifactDirectory(URL(fileURLWithPath: folder))
            }
            for (path, text) in plan.files {
                let url = URL(fileURLWithPath: path)
                try MTPLXTerminalHandoffLease.prepareArtifactDirectory(url.deletingLastPathComponent())
                try Data(text.utf8).write(to: url, options: [.atomic])
                try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: path)
            }
        } catch {
            return result(.unavailable, String(describing: error))
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: plan.argv[0])
        process.arguments = Array(plan.argv.dropFirst())
        let stderr = Pipe()
        process.standardError = stderr
        let stderrTail = SubprocessTailBuffer(capacity: 4096)
        stderr.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if !chunk.isEmpty { stderrTail.append(chunk) }
        }
        defer { stderr.fileHandleForReading.readabilityHandler = nil }
        let watchdog = SubprocessWatchdog(process)
        do {
            try process.run()
        } catch {
            return result(.unavailable, String(describing: error))
        }
        guard watchdog.wait(for: process, timeout: 30), process.terminationStatus == 0 else {
            let message = stderrTail.snapshot().trimmingCharacters(in: .whitespacesAndNewlines)
            return result(.unavailable, message.isEmpty ? "open exited \(process.terminationStatus)" : message)
        }
        let folder = (claudeDesktopUserData.deletingLastPathComponent().path as NSString)
            .abbreviatingWithTildeInPath
        return result(
            .launched,
            "opened the Claude app \(app.version) as MTPLX's own instance (\(folder)); experimental, quit it yourself"
        )
    }
}
