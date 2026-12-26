import XCTest

@testable import MTPLXAppCore

/// Where each client opens: the app resolves the setting exactly as
/// `mtplx start` does. `mtplx/client_opening.py` writes
/// `Tests/Fixtures/client_opening_cases.json`
/// (scripts/write_client_opening_cases.py); every row must match.
final class ClientOpeningTests: XCTestCase {
    private struct Fixture: Decodable {
        struct Terminal: Decodable, Equatable {
            let bundleID: String
            let name: String
            let path: String

            enum CodingKeys: String, CodingKey {
                case name, path
                case bundleID = "bundle_id"
            }

            var app: ClientOpenings.TerminalApp {
                ClientOpenings.TerminalApp(bundleID: bundleID, name: name, path: path)
            }
        }

        struct Opening: Decodable {
            let client: String
            let surface: String
            let terminal: Terminal?
            let note: String?
        }

        struct Client: Decodable {
            let id: String
            let name: String
            let configKey: String
            let appSurfaces: [String]
            let defaultChoice: String
            let appName: String?

            enum CodingKeys: String, CodingKey {
                case id, name
                case configKey = "config_key"
                case appSurfaces = "app_surfaces"
                case defaultChoice = "default"
                case appName = "app_name"
            }
        }

        struct Case: Decodable {
            let client: String
            let choice: String?
            let opening: Opening
            let terminalFor: Opening

            enum CodingKeys: String, CodingKey {
                case client, choice, opening
                case terminalFor = "terminal_for"
            }
        }

        struct InfoCase: Decodable {
            let info: [String: PlistValue]
            let terminal: Terminal?
        }

        struct Environment: Decodable {
            let agentShell: [String: String]
            let openedApp: [String: String]
            let withoutAgentSession: [String: String]

            enum CodingKeys: String, CodingKey {
                case agentShell = "agent_shell"
                case openedApp = "opened_app"
                case withoutAgentSession = "without_agent_session"
            }
        }

        let clients: [Client]
        let terminals: [Terminal]
        let resolve: [Case]
        let infos: [InfoCase]
        let environment: Environment
    }

    /// The Info.plist subset the fixture carries: strings, and arrays of
    /// document-type dictionaries.
    private enum PlistValue: Decodable {
        case string(String)
        case documentTypes([[String: PlistValue]])
        case strings([String])

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let text = try? container.decode(String.self) {
                self = .string(text)
            } else if let list = try? container.decode([String].self) {
                self = .strings(list)
            } else {
                self = .documentTypes(try container.decode([[String: PlistValue]].self))
            }
        }

        var plist: Any {
            switch self {
            case .string(let text): return text
            case .strings(let list): return list
            case .documentTypes(let kinds): return kinds.map { $0.mapValues(\.plist) }
            }
        }
    }

    private func loadFixture() throws -> Fixture {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/client_opening_cases.json")
        return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    }

    private func assertSame(
        _ swift: ClientOpenings.Opening,
        _ python: Fixture.Opening,
        _ label: String
    ) {
        XCTAssertEqual(swift.client, python.client, label)
        XCTAssertEqual(swift.surface, python.surface, label)
        XCTAssertEqual(swift.terminal, python.terminal?.app, label)
        XCTAssertEqual(swift.note, python.note, label)
    }

    private var sourcesURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources")
    }

    /// 25 Dec: opened from a shell inside another coding agent, the app handed
    /// that agent's CLAUDE_CONFIG_DIR and compaction window on to the Claude
    /// app. The fixture's shell carries the variable names of that day.
    func testAClientIsOpenedWithoutTheShellTheAppWasStartedFrom() throws {
        let environment = try loadFixture().environment
        XCTAssertEqual(
            Set(environment.openedApp.keys),
            ["HOME", "LANG", "LC_CTYPE", "LOGNAME", "SHELL", "TMPDIR", "USER"]
        )
        XCTAssertEqual(ClientOpenings.openedAppEnvironment(environment.agentShell), environment.openedApp)
        XCTAssertEqual(
            ClientOpenings.withoutAgentSession(environment.agentShell),
            environment.withoutAgentSession
        )
        let process = ClientOpenings.openProcess(
            arguments: ["-a", "Terminal", "/x.command"],
            environment: environment.agentShell
        )
        XCTAssertEqual(process.executableURL?.path, "/usr/bin/open")
        XCTAssertEqual(process.environment, environment.openedApp)
    }

    /// `open` hands on the environment it is run with, and NSWorkspace the
    /// app's own whatever it is told, so a client is opened in one place only.
    func testNothingElseInTheAppOpensAClient() throws {
        var builders: [String] = []
        let files = FileManager.default.enumerator(at: sourcesURL, includingPropertiesForKeys: nil)
        while let url = files?.nextObject() as? URL {
            guard url.pathExtension == "swift" else { continue }
            let text = try String(contentsOf: url, encoding: .utf8)
            if text.contains("fileURLWithPath: \"/usr/bin/open\"")
                || text.contains("fileURLWithPath: plan.argv[0]")
                || text.contains("NSWorkspace.shared.openApplication(")
                || text.contains("NSWorkspace.OpenConfiguration(") {
                builders.append(url.lastPathComponent)
            }
        }
        XCTAssertEqual(builders, ["ClientOpening.swift"])
    }

    /// The engine, the tools the app runs and the pages it opens in the
    /// browser all start in the app's own environment.
    func testTheAppLeavesTheAgentSessionItWasStartedInBeforeItStartsAnything() throws {
        let shell = try loadFixture().environment.agentShell
        let before = ProcessInfo.processInfo.environment.filter { ClientOpenings.isAgentSessionVariable($0.key) }
        defer { for (name, value) in before { setenv(name, value, 1) } }
        for (name, value) in shell where ClientOpenings.isAgentSessionVariable(name) {
            setenv(name, value, 1)
        }
        XCTAssertEqual(ProcessInfo.processInfo.environment["CLAUDE_CONFIG_DIR"], shell["CLAUDE_CONFIG_DIR"])

        ClientOpenings.leaveAgentSession()

        let child = Process()
        child.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        let output = Pipe()
        child.standardOutput = output
        try child.run()
        let listing = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        child.waitUntilExit()
        let handedOn = Set(listing.split(separator: "\n").compactMap { $0.split(separator: "=").first.map(String.init) })
        XCTAssertEqual(handedOn.filter(ClientOpenings.isAgentSessionVariable), [])
        XCTAssertTrue(handedOn.isSuperset(of: ["HOME", "PATH"]))
        let engine = MTPLXCommandBuilder.appSubprocessEnvironment()
        XCTAssertEqual(engine.keys.filter(ClientOpenings.isAgentSessionVariable), [])

        let app = try String(
            contentsOf: sourcesURL.appendingPathComponent("MTPLXAppHost/App/MTPLXApp.swift"),
            encoding: .utf8
        )
        let start = try XCTUnwrap(app.range(of: "    init() {\n"))
        let firstStatement = app[start.upperBound...]
            .split(separator: "\n")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .first { !$0.hasPrefix("//") }
        XCTAssertEqual(firstStatement, "ClientOpenings.leaveAgentSession()")
    }

    func testTheClientsMatchTheCLI() throws {
        let fixture = try loadFixture()
        XCTAssertEqual(fixture.clients.map(\.id), ClientOpenings.clients.map(\.id))
        for (python, swift) in zip(fixture.clients, ClientOpenings.clients) {
            XCTAssertEqual(python.name, swift.name)
            XCTAssertEqual(python.configKey, swift.configKey)
            XCTAssertEqual(python.appSurfaces, swift.appSurfaces)
            XCTAssertEqual(python.defaultChoice, swift.defaultChoice)
            XCTAssertEqual(python.appName, swift.appName)
        }
    }

    func testEveryChoiceResolvesAsTheCLIResolvesIt() throws {
        let fixture = try loadFixture()
        let terminals = fixture.terminals.map(\.app)
        XCTAssertGreaterThanOrEqual(fixture.resolve.count, 50)
        for row in fixture.resolve {
            let label = "\(row.client) \(row.choice ?? "nil")"
            assertSame(
                ClientOpenings.resolve(client: row.client, choice: row.choice, terminals: terminals),
                row.opening,
                label
            )
            assertSame(
                ClientOpenings.terminalFor(client: row.client, choice: row.choice, terminals: terminals),
                row.terminalFor,
                "terminal for \(label)"
            )
        }
    }

    func testTerminalsAreReadFromWhatEachAppDeclares() throws {
        let fixture = try loadFixture()
        for row in fixture.infos {
            let info = row.info.mapValues(\.plist)
            XCTAssertEqual(
                ClientOpenings.terminal(fromInfo: info, path: "/Applications/X.app"),
                row.terminal?.app,
                "\(info["CFBundleIdentifier"] ?? "no id")"
            )
        }
    }

    func testInstalledTerminalsListTerminalFirstAndOncePerApp() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("client-opening-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        func bundle(_ folder: String, _ name: String, _ bundleID: String, role: String = "Shell") throws {
            let contents = root.appendingPathComponent("\(folder)/\(name).app/Contents", isDirectory: true)
            try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
            let info: [String: Any] = [
                "CFBundleIdentifier": bundleID,
                "CFBundleName": name,
                "CFBundleDocumentTypes": [
                    ["CFBundleTypeRole": role, "LSItemContentTypes": [ClientOpenings.shellScriptType]],
                ],
            ]
            let data = try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
            try data.write(to: contents.appendingPathComponent("Info.plist"))
        }
        try bundle("a", "Warp", "dev.warp.Warp-Stable")
        try bundle("a", "Terminal", "com.apple.Terminal")
        try bundle("a", "Editor", "com.example.editor", role: "Editor")
        try bundle("b", "Warp", "dev.warp.Warp-Stable")
        let found = ClientOpenings.installedTerminals(
            in: [root.appendingPathComponent("a"), root.appendingPathComponent("b"), root.appendingPathComponent("none")]
        )
        XCTAssertEqual(found.map(\.name), ["Terminal", "Warp"])
        // The first folder's copy wins (the temporary folder is reached
        // through /var -> /private/var, so compare resolved paths).
        XCTAssertEqual(
            found.last.map { URL(fileURLWithPath: $0.path).resolvingSymlinksInPath().path },
            root.appendingPathComponent("a/Warp.app").resolvingSymlinksInPath().path
        )
    }

    func testAChoiceIsSavedBesideTheUsersOtherSettings() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("client-opening-\(UUID().uuidString).toml")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("# mine\ncontext_window = 65536\n".utf8).write(to: url)
        try ClientOpenings.save(choice: "Ghostty", for: "pi", configURL: url)
        try ClientOpenings.save(choice: ClientOpenings.terminalChoice, for: "codex", configURL: url)
        XCTAssertEqual(ClientOpenings.savedChoices(configURL: url), ["pi": "Ghostty", "codex": "terminal"])
        XCTAssertEqual(ClientOpenings.currentSurface(.codex, configURL: url), ClientOpenings.terminalChoice)
        XCTAssertEqual(ClientOpenings.currentSurface(.openCode, configURL: url), ClientOpenings.ownApp)
        try ClientOpenings.save(choice: nil, for: "pi", configURL: url)
        XCTAssertEqual(
            try String(contentsOf: url, encoding: .utf8),
            "# mine\ncontext_window = 65536\ncodex_opens_in = \"terminal\"\n"
        )
    }

    func testGhostty14InfoPlistIsDetectedWithoutFalsePositives() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("client-opening-ghostty-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }

        func writeBundle(_ name: String, info: [String: Any]) throws {
            let contents = root.appendingPathComponent("\(name).app/Contents", isDirectory: true)
            try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
            let data = try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
            try data.write(to: contents.appendingPathComponent("Info.plist"))
        }

        // Real Ghostty 1.4.0 CFBundleDocumentTypes: Shell on public.unix-executable,
        // Editor on .command extensions, Editor on public.directory.
        try writeBundle("Ghostty", info: [
            "CFBundleIdentifier": "com.mitchellh.ghostty",
            "CFBundleDisplayName": "Ghostty",
            "CFBundleName": "Ghostty",
            "CFBundleDocumentTypes": [
                [
                    "CFBundleTypeExtensions": ["command", "tool", "sh", "zsh", "csh", "pl"],
                    "CFBundleTypeIconFile": "AppIcon.icns",
                    "CFBundleTypeName": "Terminal scripts",
                    "CFBundleTypeRole": "Editor",
                ],
                [
                    "CFBundleTypeName": "Folders",
                    "CFBundleTypeRole": "Editor",
                    "LSHandlerRank": "Alternate",
                    "LSItemContentTypes": ["public.directory"],
                ],
                [
                    "CFBundleTypeRole": "Shell",
                    "LSItemContentTypes": ["public.unix-executable"],
                ],
            ],
        ])
        // Non-terminal app opening unix executables as Editor must not match.
        try writeBundle("HexEditor", info: [
            "CFBundleIdentifier": "com.example.hexeditor",
            "CFBundleName": "HexEditor",
            "CFBundleDocumentTypes": [
                [
                    "CFBundleTypeRole": "Editor",
                    "LSItemContentTypes": ["public.unix-executable"],
                ],
            ],
        ])

        let found = ClientOpenings.installedTerminals(in: [root])
        XCTAssertEqual(found.map(\.bundleID), ["com.mitchellh.ghostty"])
        XCTAssertEqual(found.map(\.name), ["Ghostty"])
    }

    func testMalformedInfoPlistIsSkippedWithoutBreakingGhosttyOrTerminalDiscovery() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("client-opening-malformed-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }

        func writeRawPlist(_ name: String, data: Data) throws {
            let contents = root.appendingPathComponent("\(name).app/Contents", isDirectory: true)
            try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
            try data.write(to: contents.appendingPathComponent("Info.plist"))
        }

        // Corrupted XML, binary garbage, and non-dictionary plist root (#718).
        try writeRawPlist("BrokenXML", data: Data("<plist><dict><key>CFBundleIdentifier</key>".utf8))
        try writeRawPlist("BinaryGarbage", data: Data([0x00, 0xFF, 0xFE, 0x01, 0x02, 0x03]))
        try writeRawPlist(
            "ArrayRoot",
            data: try PropertyListSerialization.data(fromPropertyList: ["not", "a", "dict"], format: .xml, options: 0)
        )

        // Valid Terminal and Ghostty alongside broken bundles must still be discovered.
        try writeRawPlist(
            "Terminal",
            data: try PropertyListSerialization.data(
                fromPropertyList: [
                    "CFBundleIdentifier": "com.apple.Terminal",
                    "CFBundleName": "Terminal",
                    "CFBundleDocumentTypes": [
                        ["CFBundleTypeRole": "Shell", "LSItemContentTypes": [ClientOpenings.shellScriptType]],
                    ],
                ],
                format: .xml,
                options: 0
            )
        )
        try writeRawPlist(
            "Ghostty",
            data: try PropertyListSerialization.data(
                fromPropertyList: [
                    "CFBundleIdentifier": "com.mitchellh.ghostty",
                    "CFBundleDisplayName": "Ghostty",
                    "CFBundleDocumentTypes": [
                        ["CFBundleTypeRole": "Shell", "LSItemContentTypes": [ClientOpenings.unixExecutableType]],
                    ],
                ],
                format: .xml,
                options: 0
            )
        )

        let found = ClientOpenings.installedTerminals(in: [root])
        XCTAssertEqual(found.map(\.bundleID), ["com.apple.Terminal", "com.mitchellh.ghostty"])
    }
}
