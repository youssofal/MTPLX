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

    /// Bracket depth after `text`, outside strings and comments; `quote` is a
    /// multi-line string delimiter carried over from the line before.
    static func valueDepth(_ text: String, depth start: Int, quote open: String?) -> (Int, String?) {
        let chars = Array(text.unicodeScalars)
        var depth = start
        var quote = open
        var i = 0
        func startsWith(_ token: String, at index: Int) -> Bool {
            let pattern = Array(token.unicodeScalars)
            guard index + pattern.count <= chars.count else { return false }
            return Array(chars[index..<(index + pattern.count)]) == pattern
        }
        while i < chars.count {
            if let open = quote {
                var found: Int?
                var j = i
                while j < chars.count {
                    if startsWith(open, at: j) { found = j; break }
                    j += 1
                }
                guard let end = found else { return (depth, quote) }
                i = end + open.unicodeScalars.count
                quote = nil
                continue
            }
            let ch = chars[i]
            if startsWith("\"\"\"", at: i) || startsWith("'''", at: i) {
                quote = String(String.UnicodeScalarView(chars[i..<(i + 3)]))
                i += 3
                continue
            }
            if ch == "\"" {
                i += 1
                while i < chars.count, chars[i] != "\"" {
                    i += chars[i] == "\\" ? 2 : 1
                }
                i += 1
                continue
            }
            if ch == "'" {
                var j = i + 1
                while j < chars.count, chars[j] != "'" { j += 1 }
                i = j < chars.count ? j + 1 : chars.count
                continue
            }
            if ch == "#" { break }
            if ch == "[" || ch == "{" { depth += 1 }
            if ch == "]" || ch == "}" { depth -= 1 }
            i += 1
        }
        return (depth, quote)
    }

    struct Statement: Equatable {
        let table: String
        let key: String?
        let lines: [String]
    }

    private static func pyStrip(_ value: String) -> String {
        value.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func statements(_ text: String) -> [Statement] {
        var lines = text.components(separatedBy: "\n")
        if lines.last == "" { lines.removeLast() }
        var result: [Statement] = []
        var table = ""
        var i = 0
        while i < lines.count {
            let line = lines[i]
            let stripped = pyStrip(line)
            if stripped.hasPrefix("[") {
                var header = pyStrip(String(stripped.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false).first ?? ""))
                if header.hasPrefix("[[") {
                    header = String(header.dropFirst(2).dropLast(2))
                } else {
                    header = String(header.dropFirst().dropLast())
                }
                table = pyStrip(header)
                result.append(Statement(table: table, key: nil, lines: [line]))
                i += 1
                continue
            }
            if stripped.isEmpty || stripped.hasPrefix("#") || !stripped.contains("=") {
                result.append(Statement(table: table, key: nil, lines: [line]))
                i += 1
                continue
            }
            let halves = stripped.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            let key = pyStrip(String(halves[0]))
                .trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                .trimmingCharacters(in: CharacterSet(charactersIn: "'"))
            var block = [line]
            var (depth, quote) = valueDepth(String(halves[1]), depth: 0, quote: nil)
            while depth > 0 || quote != nil, i + 1 < lines.count {
                i += 1
                block.append(lines[i])
                (depth, quote) = valueDepth(lines[i], depth: depth, quote: quote)
            }
            result.append(Statement(table: table, key: key, lines: block))
            i += 1
        }
        return result
    }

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
        for statement in statements(existing ?? "") {
            if statement.table.isEmpty {
                if let key = statement.key, ownedKeys.contains(key) { continue }
                if statement.lines == [configHeader] { continue }
                top.append(contentsOf: statement.lines)
            } else if !isOwnedTable(statement.table) {
                tables.append(contentsOf: statement.lines)
            }
        }
        while let first = top.first, pyStrip(first).isEmpty { top.removeFirst() }
        while let last = top.last, pyStrip(last).isEmpty { top.removeLast() }
        while let last = tables.last, pyStrip(last).isEmpty { tables.removeLast() }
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
