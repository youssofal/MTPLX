import XCTest

@testable import MTPLXAppCore

private extension JSONValue {
    var objectValue: [String: JSONValue]? {
        if case .object(let value) = self { return value }
        return nil
    }
    var arrayValue: [JSONValue]? {
        if case .array(let value) = self { return value }
        return nil
    }
}

/// The app's Pi writer and `mtplx start pi` write the same two files
/// (SYNC PAIR: mtplx/pi.py). Three places where the app had fallen behind:
/// the output ceiling the request extension strips, who owns `compat`, and
/// the session-entry header.
final class PiIntegrationSyncPairTests: XCTestCase {
    private var directory: URL!
    private var configURL: URL { directory.appendingPathComponent("agent/models.json") }
    private var extensionURL: URL {
        directory.appendingPathComponent("agent/extensions", isDirectory: true)
            .appendingPathComponent(PiIntegration.requestPolicyExtensionName)
    }

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("pi-sync-pair-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: configURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private func configuration(contextWindow: Int? = nil) -> MTPLXAppConfiguration {
        MTPLXAppConfiguration(
            model: "/models/Qwen3.8-27B-MTPLX-Optimized-Speed",
            host: "127.0.0.1",
            port: 8000,
            contextWindow: contextWindow
        )
    }

    private func writtenProvider() throws -> [String: JSONValue] {
        let root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: configURL))
        return try XCTUnwrap(root["providers"]?.objectValue?["mtplx"]?.objectValue)
    }

    private func writtenModel() throws -> [String: JSONValue] {
        try XCTUnwrap(try writtenProvider()["models"]?.arrayValue?.first?.objectValue)
    }

    // MARK: - The output ceiling

    func testTheExtensionIsBuiltWithTheCeilingItIsGiven() {
        let source = PiIntegration.requestPolicyExtensionSource(
            modelID: "mtplx-qwen38-27b-optimized-speed",
            injectedMaxTokens: 262_144
        )
        XCTAssertTrue(source.contains("const mtplxPiInjectedDefaultMaxTokens = 262144;"))
        XCTAssertFalse(source.contains("16384"))
        XCTAssertTrue(source.contains("request.max_tokens === mtplxPiInjectedDefaultMaxTokens"))
        XCTAssertTrue(source.contains("request.max_completion_tokens === mtplxPiInjectedDefaultMaxTokens"))
        // Left out, the value is Pi's own legacy fallback (PI_INJECTED_DEFAULT_MAX_TOKENS).
        XCTAssertTrue(
            PiIntegration.requestPolicyExtensionSource(modelID: "m")
                .contains("const mtplxPiInjectedDefaultMaxTokens = 16384;")
        )
    }

    /// Pi serializes the model's advertised `maxTokens` on every request, so
    /// that is the number the extension has to strip. With 16,384 baked in,
    /// nothing was ever stripped and each request arrived capped at the window.
    func testSyncStripsTheMaxTokensItAdvertises() throws {
        let integration = PiIntegration(configURL: configURL)
        try integration.sync(configuration: configuration())

        let advertised = try XCTUnwrap(try writtenModel()["maxTokens"]?.intValue)
        XCTAssertEqual(advertised, 131_072)
        XCTAssertEqual(try writtenModel()["contextWindow"]?.intValue, advertised)
        let source = try String(contentsOf: extensionURL, encoding: .utf8)
        XCTAssertTrue(source.contains("const mtplxPiInjectedDefaultMaxTokens = \(advertised);"), source)
        XCTAssertFalse(source.contains("= 16384;"))
    }

    func testTheCeilingFollowsTheWindowTheDaemonServes() throws {
        let integration = PiIntegration(configURL: configURL)
        try integration.sync(configuration: configuration())
        try integration.sync(
            configuration: configuration(),
            servedWindow: ServedExecutionWindow(tokens: 98_304)
        )

        XCTAssertEqual(try writtenModel()["maxTokens"]?.intValue, 98_304)
        XCTAssertEqual(try writtenModel()["contextWindow"]?.intValue, 98_304)
        let source = try String(contentsOf: extensionURL, encoding: .utf8)
        XCTAssertTrue(source.contains("const mtplxPiInjectedDefaultMaxTokens = 98304;"), source)

        // Unchanged a third time: nothing is rewritten.
        let repeated = try integration.sync(
            configuration: configuration(),
            servedWindow: ServedExecutionWindow(tokens: 98_304)
        )
        XCTAssertFalse(repeated.didChange)
    }

    /// The write before the next daemon starts keeps the window pair MTPLX
    /// wrote last time. Pi will send that kept `maxTokens`, so that is what
    /// the extension strips, and the file is not rewritten back and forth.
    func testAKeptPairKeepsItsCeilingOnTheNextLaunchsFirstWrite() throws {
        let integration = PiIntegration(configURL: configURL)
        try integration.sync(configuration: configuration(contextWindow: 131_072))
        try integration.sync(
            configuration: configuration(contextWindow: 131_072),
            servedWindow: ServedExecutionWindow(tokens: 98_304)
        )

        let nextLaunch = try integration.sync(configuration: configuration(contextWindow: 131_072))
        XCTAssertFalse(nextLaunch.didChange)
        XCTAssertEqual(try writtenModel()["maxTokens"]?.intValue, 98_304)
        let source = try String(contentsOf: extensionURL, encoding: .utf8)
        XCTAssertTrue(source.contains("const mtplxPiInjectedDefaultMaxTokens = 98304;"), source)
    }

    /// A `maxTokens` the user set is their cap: Pi sends it and the server
    /// honours it, so it is never the number the extension removes.
    func testAUsersOwnCapIsNeverTheValueStripped() throws {
        let existing = """
        {
          "providers": {
            "mtplx": {
              "models": [
                {"id": "mtplx-qwen38-27b-optimized-speed", "contextWindow": 65536, "maxTokens": 20000}
              ]
            }
          }
        }
        """
        try Data(existing.utf8).write(to: configURL)

        try PiIntegration(configURL: configURL).sync(configuration: configuration(contextWindow: 65_536))

        XCTAssertEqual(try writtenModel()["maxTokens"]?.intValue, 20_000)
        let source = try String(contentsOf: extensionURL, encoding: .utf8)
        XCTAssertTrue(source.contains("const mtplxPiInjectedDefaultMaxTokens = 65536;"), source)
        XCTAssertFalse(source.contains("20000"))
    }

    func testGeneratedMaxTokensIsWhatPiWillReadForAnMTPLXPair() {
        func provider(_ window: Int, _ maxTokens: Int, id: String = "m") -> [String: JSONValue] {
            ["models": .array([.object([
                "id": .string(id),
                "contextWindow": .number(Double(window)),
                "maxTokens": .number(Double(maxTokens)),
            ])])]
        }
        let fresh = provider(131_072, 131_072)
        // MTPLX's own pair, kept from an earlier launch.
        XCTAssertEqual(
            PiIntegration.generatedMaxTokens(modelID: "m", written: provider(98_304, 98_304), fresh: fresh),
            98_304
        )
        // The user's pair: the fresh value, never theirs.
        XCTAssertEqual(
            PiIntegration.generatedMaxTokens(modelID: "m", written: provider(65_536, 20_000), fresh: fresh),
            131_072
        )
        // Another model's entry says nothing about this one.
        XCTAssertEqual(
            PiIntegration.generatedMaxTokens(
                modelID: "m", written: provider(98_304, 98_304, id: "other"), fresh: fresh
            ),
            131_072
        )
        XCTAssertNil(PiIntegration.generatedMaxTokens(modelID: "m", written: [:], fresh: [:]))
    }

    func testAdvertisedMaxTokensReadsTheFreshProviderBlock() {
        XCTAssertEqual(
            PiIntegration.advertisedMaxTokens([
                "models": .array([.object(["id": .string("m"), "maxTokens": .number(65_536)])]),
            ]),
            65_536
        )
        XCTAssertNil(PiIntegration.advertisedMaxTokens(["models": .array([])]))
        XCTAssertNil(PiIntegration.advertisedMaxTokens([:]))
    }

    // MARK: - The session-entry header

    func testTheExtensionSendsTheSessionAndItsCurrentEntry() {
        let source = PiIntegration.requestPolicyExtensionSource(modelID: "m", injectedMaxTokens: 1)
        XCTAssertTrue(source.contains(#"event.headers["x-mtplx-session-id"] = String("#))
        XCTAssertTrue(source.contains("const leaf = ctx.sessionManager.getLeafId();"))
        XCTAssertTrue(source.contains(#"if (leaf) event.headers["x-mtplx-client-entry-id"] = String(leaf);"#))
        // Both headers ride only on requests Pi marks as MTPLX's.
        let guardIndex = try? XCTUnwrap(source.range(of: #"if (client !== "pi") return;"#)?.lowerBound)
        let entryIndex = try? XCTUnwrap(source.range(of: "x-mtplx-client-entry-id")?.lowerBound)
        if let guardIndex, let entryIndex {
            XCTAssertLessThan(guardIndex, entryIndex)
        } else {
            XCTFail("missing the client guard or the entry header")
        }
        XCTAssertTrue(source.contains("MTPLX-managed"))
    }

    // MARK: - compat

    private static let freshCompat: [String: JSONValue] = [
        "supportsDeveloperRole": .bool(false),
        "supportsReasoningEffort": .bool(true),
        "thinkingFormat": .string("qwen"),
        "maxTokensField": .string("max_tokens"),
    ]

    private static func fresh() -> [String: JSONValue] {
        [
            "baseUrl": .string("http://127.0.0.1:8000/v1"),
            "api": .string("openai-completions"),
            "apiKey": .string("mtplx-local"),
            "authHeader": .bool(true),
            "headers": .object(["x-mtplx-client": .string("pi")]),
            "compat": .object(freshCompat),
            "models": .array([]),
        ]
    }

    /// A block an older MTPLX wrote said `supportsReasoningEffort: false`.
    /// Kept as a "user value", it switched Pi's effort dial off after every
    /// upgrade.
    func testMTPLXsCompatKeysReplaceAStaleBlock() throws {
        let merged = PiIntegration.mergedProviderConfig(
            existing: .object([
                "baseUrl": .string("http://127.0.0.1:18119/v1"),
                "compat": .object([
                    "supportsReasoningEffort": .bool(false),
                    "supportsDeveloperRole": .bool(true),
                    "thinkingFormat": .string("openai"),
                    "maxTokensField": .string("max_completion_tokens"),
                ]),
            ]),
            fresh: Self.fresh()
        )
        XCTAssertEqual(merged["compat"]?.objectValue, Self.freshCompat)
    }

    func testCompatKeysTheUserAddedStay() throws {
        let merged = PiIntegration.mergedProviderConfig(
            existing: .object([
                "compat": .object([
                    "supportsReasoningEffort": .bool(false),
                    "supportsStore": .bool(false),
                    "requiresToolResultName": .bool(true),
                ]),
                "timeoutMs": .number(900_000),
            ]),
            fresh: Self.fresh()
        )
        let compat = try XCTUnwrap(merged["compat"]?.objectValue)
        XCTAssertEqual(compat["supportsReasoningEffort"]?.boolValue, true)
        XCTAssertEqual(compat["thinkingFormat"]?.stringValue, "qwen")
        XCTAssertEqual(compat["supportsStore"]?.boolValue, false)
        XCTAssertEqual(compat["requiresToolResultName"]?.boolValue, true)
        XCTAssertEqual(compat.count, Self.freshCompat.count + 2)
        // Everything else the user set is still theirs.
        XCTAssertEqual(merged["timeoutMs"]?.intValue, 900_000)
    }

    func testAProviderWithNoCompatOrABrokenOneGetsMTPLXs() {
        let missing = PiIntegration.mergedProviderConfig(
            existing: .object(["baseUrl": .string("http://127.0.0.1:1/v1")]),
            fresh: Self.fresh()
        )
        XCTAssertEqual(missing["compat"]?.objectValue, Self.freshCompat)

        let broken = PiIntegration.mergedProviderConfig(
            existing: .object(["compat": .string("qwen")]),
            fresh: Self.fresh()
        )
        XCTAssertEqual(broken["compat"]?.objectValue, Self.freshCompat)
    }

    func testSyncRepairsAStaleCompatBlockOnDisk() throws {
        let existing = """
        {
          "providers": {
            "mtplx": {
              "baseUrl": "http://127.0.0.1:18119/v1",
              "compat": {"supportsReasoningEffort": false, "supportsStore": false},
              "models": []
            }
          }
        }
        """
        try Data(existing.utf8).write(to: configURL)

        try PiIntegration(configURL: configURL).sync(configuration: configuration())

        let compat = try XCTUnwrap(try writtenProvider()["compat"]?.objectValue)
        XCTAssertEqual(compat["supportsReasoningEffort"]?.boolValue, true)
        XCTAssertEqual(compat["supportsDeveloperRole"]?.boolValue, false)
        XCTAssertEqual(compat["thinkingFormat"]?.stringValue, "qwen")
        XCTAssertEqual(compat["maxTokensField"]?.stringValue, "max_tokens")
        XCTAssertEqual(compat["supportsStore"]?.boolValue, false)
    }
}
