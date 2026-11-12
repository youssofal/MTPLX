import Foundation

/// The Codex desktop app (bundle `com.openai.codex`, shipped as ChatGPT.app)
/// opened as MTPLX's own instance.
///
/// Swift twin of the Codex desktop part of `mtplx/agent_clients.py`
/// (`mtplx connect codex --desktop`). The app has its own isolated-launch
/// path: started with `open -n`, `CODEX_HOME`, `CODEX_ELECTRON_USER_DATA_PATH`
/// and a matching `--user-data-dir`, it runs as a separate instance on those
/// folders beside the user's own instance and leaves `~/.codex` and its normal
/// data folder alone. MTPLX owns both folders (`~/.mtplx/clients/codex-desktop`).
/// Proven on 26.1106.51428 on 12 Nov 2026: both folders honoured, two
/// instances side by side, no sign-in screen with the mtplx provider, the
/// user's folders unchanged. An older build may not know the user-data
/// variable, so it gets the Codex CLI in Terminal instead.
public struct CodexDesktopApp: Equatable, Sendable {
    public let path: String
    public let version: String
    public let supported: Bool
}

public struct CodexDesktopPlan: Equatable, Sendable {
    public let argv: [String]
    /// Path to text of the instance's config.toml (written 0600).
    public let files: [String: String]
    public let folders: [String]
}

public enum CodexDesktopIntegration {
    public static let bundleIdentifier = "com.openai.codex"
    public static let minimumVersion = [26, 1106]
    static let appNames = ["ChatGPT.app", "Codex.app"]
    static let ownedKeys: Set<String> = ["model", "model_provider", "web_search", "model_context_window"]
    static let providerTable = "model_providers.\(AgentCLIIntegration.codexProviderID)"
    static let configHeader =
        "# MTPLX sets model, model_provider, web_search, model_context_window and "
        + "[model_providers.mtplx] on each launch; everything else here is kept."

    // MARK: - Finding the app

    static func versionTuple(_ text: String) -> [Int] {
        var parts: [Int] = []
        for piece in text.split(separator: ".", omittingEmptySubsequences: false) {
            let digits = piece.filter(\.isNumber)
            guard !digits.isEmpty, let value = Int(digits) else { break }
            parts.append(value)
        }
        return parts
    }

    /// Python's tuple `>=`.
    static func isAtLeast(_ version: [Int], _ minimum: [Int]) -> Bool {
        for (left, right) in zip(version, minimum) where left != right {
            return left > right
        }
        return version.count >= minimum.count
    }

    public static func findApp(
        searchDirectories: [URL] = [
            URL(fileURLWithPath: "/Applications", isDirectory: true),
            URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
                .appendingPathComponent("Applications", isDirectory: true),
        ]
    ) -> CodexDesktopApp? {
        for root in searchDirectories {
            for name in appNames {
                let bundle = root.appendingPathComponent(name, isDirectory: true)
                let plistURL = bundle.appendingPathComponent("Contents/Info.plist")
                guard let data = try? Data(contentsOf: plistURL),
                      let info = try? PropertyListSerialization.propertyList(from: data, format: nil)
                        as? [String: Any],
                      info["CFBundleIdentifier"] as? String == bundleIdentifier
                else { continue }
                let version = info["CFBundleShortVersionString"] as? String ?? ""
                return CodexDesktopApp(
                    path: bundle.path,
                    version: version,
                    supported: isAtLeast(versionTuple(version), minimumVersion)
                )
            }
        }
        return nil
    }

    // MARK: - The instance's config.toml (mirrors codex_desktop_config_text)

    static func isOwnedTable(_ table: String) -> Bool {
        table == providerTable || table.hasPrefix(providerTable + ".")
    }

    public static func configText(
        existing: String?,
        baseURL: String,
        modelID: String,
        contextWindow: Int?,
        apiKey: String?
    ) -> String {
        let root = baseURL.hasSuffix("/") ? String(baseURL.dropLast()) : baseURL
        var owned = [
            "model = \(AgentCLIIntegration.jsonString(modelID))",
            "model_provider = \"\(AgentCLIIntegration.codexProviderID)\"",
            "web_search = \"\(AgentCLIIntegration.codexWebSearch)\"",
        ]
        if let contextWindow, contextWindow > 0 {
            owned.append("model_context_window = \(contextWindow)")
        }
        var provider = [
            "[\(providerTable)]",
            "name = \"MTPLX\"",
            "base_url = \(AgentCLIIntegration.jsonString(root + "/v1"))",
            "wire_api = \"responses\"",
            "requires_openai_auth = false",
            "http_headers = { \"x-mtplx-client\" = \"codex\" }",
        ]
        if let apiKey, !apiKey.isEmpty {
            provider.append("experimental_bearer_token = \(AgentCLIIntegration.jsonString(apiKey))")
        }
        var top: [String] = []
        var tables: [String] = []
        for statement in TOMLLines.statements(existing ?? "") {
            if statement.table.isEmpty {
                if let key = statement.key, ownedKeys.contains(key) { continue }
                if statement.lines == [configHeader] { continue }
                top.append(contentsOf: statement.lines)
            } else if !isOwnedTable(statement.table) {
                tables.append(contentsOf: statement.lines)
            }
        }
        while let first = top.first, TOMLLines.pyStrip(first).isEmpty { top.removeFirst() }
        while let last = top.last, TOMLLines.pyStrip(last).isEmpty { top.removeLast() }
        while let last = tables.last, TOMLLines.pyStrip(last).isEmpty { tables.removeLast() }
        var out = [configHeader] + owned + top + [""]
        if !tables.isEmpty { out += tables + [""] }
        out += provider
        return out.joined(separator: "\n") + "\n"
    }

    public static func plan(
        appPath: String,
        baseURL: String,
        modelID: String,
        contextWindow: Int?,
        apiKey: String?,
        existingConfig: String?,
        home: String,
        userData: String
    ) -> CodexDesktopPlan {
        let configPath = (home as NSString).appendingPathComponent("config.toml")
        return CodexDesktopPlan(
            argv: [
                "/usr/bin/open",
                "-n",
                "--env",
                "CODEX_HOME=\(home)",
                "--env",
                "CODEX_ELECTRON_USER_DATA_PATH=\(userData)",
                appPath,
                "--args",
                "--user-data-dir=\(userData)",
            ],
            files: [
                configPath: configText(
                    existing: existingConfig,
                    baseURL: baseURL,
                    modelID: modelID,
                    contextWindow: contextWindow,
                    apiKey: apiKey
                ),
            ],
            folders: [home, userData]
        )
    }
}

extension AgentCLIIntegration {
    public var codexDesktopHome: URL {
        clientsDirectory
            .appendingPathComponent("codex-desktop", isDirectory: true)
            .appendingPathComponent("home", isDirectory: true)
    }

    public var codexDesktopUserData: URL {
        clientsDirectory
            .appendingPathComponent("codex-desktop", isDirectory: true)
            .appendingPathComponent("user-data", isDirectory: true)
    }

    /// Opens the Codex desktop app as MTPLX's own instance on the running
    /// daemon. Never `~/.codex`; the previous instance config is kept beside
    /// the new one as `config.toml.mtplx-previous`.
    @MainActor
    public func launchCodexDesktop(
        app: CodexDesktopApp,
        configuration: MTPLXAppConfiguration,
        baseURL: URL,
        apiKey: String?,
        servedWindow: ServedExecutionWindow?
    ) async -> AgentCLILaunchResult {
        let configURL = codexDesktopHome.appendingPathComponent("config.toml")
        let existing: String?
        do {
            existing = try String(contentsOf: configURL, encoding: .utf8)
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            existing = nil
        } catch {
            return codexDesktopResult(.unavailable, String(describing: error), command: "")
        }
        let plan = CodexDesktopIntegration.plan(
            appPath: app.path,
            baseURL: baseURL.absoluteString,
            modelID: OpenCodeIntegration.modelID(for: configuration.model),
            contextWindow: servedWindow.flatMap { $0.tokens > 0 ? $0.tokens : nil },
            apiKey: apiKey,
            existingConfig: existing,
            home: codexDesktopHome.path,
            userData: codexDesktopUserData.path
        )
        let command = plan.argv.map(Self.shellQuote).joined(separator: " ")
        do {
            for folder in plan.folders {
                try MTPLXTerminalHandoffLease.prepareArtifactDirectory(URL(fileURLWithPath: folder))
            }
            if let existing {
                let backup = configURL.deletingLastPathComponent()
                    .appendingPathComponent("config.toml.mtplx-previous")
                try Data(existing.utf8).write(to: backup, options: [.atomic])
                try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: backup.path)
            }
            for (path, text) in plan.files {
                try Data(text.utf8).write(to: URL(fileURLWithPath: path), options: [.atomic])
                try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: path)
            }
        } catch {
            return codexDesktopResult(.unavailable, String(describing: error), command: command)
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
            return codexDesktopResult(.unavailable, String(describing: error), command: command)
        }
        guard watchdog.wait(for: process, timeout: 30), process.terminationStatus == 0 else {
            let message = stderrTail.snapshot().trimmingCharacters(in: .whitespacesAndNewlines)
            return codexDesktopResult(
                .unavailable,
                message.isEmpty ? "open exited \(process.terminationStatus)" : message,
                command: command
            )
        }
        return codexDesktopResult(
            .launched,
            "opened the Codex app \(app.version) as MTPLX's own instance (\(codexDesktopHome.path))",
            command: command
        )
    }

    private func codexDesktopResult(
        _ action: AgentCLILaunchAction,
        _ detail: String,
        command: String
    ) -> AgentCLILaunchResult {
        AgentCLILaunchResult(
            client: .codex,
            action: action,
            command: command,
            detail: detail,
            terminalHandoffLease: nil
        )
    }
}
