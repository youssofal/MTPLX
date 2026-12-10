import Foundation
import SQLite3
import XCTest
@testable import MTPLXAppCore

final class OpenCodeDesktopModelReconcileTests: XCTestCase {
    private var temporaryDirectories: [URL] = []

    override func tearDown() {
        for directory in temporaryDirectories {
            try? FileManager.default.removeItem(at: directory)
        }
        temporaryDirectories.removeAll()
        super.tearDown()
    }

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-oc-reconcile-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        temporaryDirectories.append(dir)
        return dir
    }

    private func executeSQL(_ dbURL: URL, statements: [String]) throws {
        var db: OpaquePointer?
        XCTAssertEqual(
            sqlite3_open_v2(
                dbURL.path,
                &db,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE,
                nil
            ),
            SQLITE_OK
        )
        defer { if let db { sqlite3_close_v2(db) } }
        guard let db else {
            XCTFail("Failed to open SQLite DB at \(dbURL.path)")
            return
        }
        for sql in statements {
            var errMsg: UnsafeMutablePointer<CChar>?
            let rc = sqlite3_exec(db, sql, nil, nil, &errMsg)
            if rc != SQLITE_OK {
                let text = errMsg.map { String(cString: $0) } ?? "unknown error"
                if let errMsg { sqlite3_free(errMsg) }
                XCTFail("SQL failed (\(rc)): \(text) :: \(sql)")
            }
        }
    }

    private func querySingleString(_ dbURL: URL, sql: String) throws -> String? {
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(dbURL.path, &db, SQLITE_OPEN_READONLY, nil), SQLITE_OK)
        defer { if let db { sqlite3_close_v2(db) } }
        guard let db else { return nil }
        var stmt: OpaquePointer?
        XCTAssertEqual(sqlite3_prepare_v2(db, sql, -1, &stmt, nil), SQLITE_OK)
        defer { if let stmt { sqlite3_finalize(stmt) } }
        guard let stmt, sqlite3_step(stmt) == SQLITE_ROW,
              let cStr = sqlite3_column_text(stmt, 0)
        else { return nil }
        return String(cString: cStr)
    }

    func testReconcilesOpenCodeDesktop251DraftsSQLiteSessionDBModelJSONAndLegacyDat() throws {
        let root = try makeTempDir()
        let appSupport = root.appendingPathComponent("ai.opencode.desktop", isDirectory: true)
        let dataDir = root.appendingPathComponent("share-opencode", isDirectory: true)
        let cliStateDir = root.appendingPathComponent("state-opencode", isDirectory: true)
        try FileManager.default.createDirectory(at: appSupport, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: cliStateDir, withIntermediateDirectories: true)

        let staleID = "mtplx-qwen4-35b-a3b-b4-lm4-g32"
        let servedID = "mtplx-qwen4-35b-a3b-bare-speed"

        // 1. OpenCode Desktop 2.5.1 drafts.sqlite (WAL mode, state + document tables)
        let draftsURL = appSupport.appendingPathComponent("drafts.sqlite")
        let wsSelection = """
        {"session":{"ses_active":{"agent":"build","choice":{"providerID":"mtplx","modelID":"\(staleID)","variant":{"type":"default"}},"choices":{"plan":{"providerID":"mtplx","modelID":"mtplx-qwen38-27b-bare-speed","variant":{"type":"named","value":"medium"}},"review":{"providerID":"anthropic","modelID":"claude-sonnet-4","variant":{"type":"named","value":"high"}}}},"ses_legacy":{"agent":"build","model":{"providerID":"mtplx","modelID":"\(staleID)"},"variant":"xhigh"},"ses_other":{"agent":"build","choice":{"providerID":"openai","modelID":"gpt-5.4","variant":{"type":"default"}},"choices":{}}}}
        """
        let globalModel = """
        {"user":[{"providerID":"mtplx","modelID":"\(staleID)","visibility":"show"},{"providerID":"mtplx","modelID":"mtplx-qwen38-27b-bare-speed","visibility":"show"},{"providerID":"qa","modelID":"mtplx-flash-next-optimized-speed","visibility":"show"}],"recent":[{"providerID":"mtplx","modelID":"\(staleID)"},{"providerID":"anthropic","modelID":"claude-sonnet-4"},{"providerID":"mtplx","modelID":"mtplx-qwen36-27b-optimized-speed"}],"favorite":[{"providerID":"anthropic","modelID":"claude-opus-4"},{"providerID":"mtplx","modelID":"\(staleID)"}],"variant":{"mtplx/\(staleID)":"xhigh","anthropic/claude-opus-4":"high"}}
        """
        let presets = """
        {"items":[{"providerID":"mtplx","modelID":"\(staleID)","variant":"xhigh"},{"providerID":"openai","modelID":"gpt-5.4","variant":"medium"}]}
        """
        let activePrompt = """
        {"prompt":[{"type":"text","content":"Write first_even(xs)","start":0,"end":20}],"cursor":20,"model":{"providerID":"mtplx","modelID":"\(staleID)"},"context":{"items":[]}}
        """
        let foreignPrompt = """
        {"prompt":[{"type":"text","content":"Keep foreign","start":0,"end":12}],"cursor":12,"model":{"providerID":"anthropic","modelID":"claude-opus-4"},"context":{"items":[]}}
        """
        let statePrompt = """
        {"prompt":[{"type":"text","content":"","start":0,"end":0}],"cursor":0,"model":{"providerID":"mtplx","modelID":"\(staleID)","variant":"xhigh"}}
        """

        try executeSQL(draftsURL, statements: [
            "PRAGMA journal_mode=WAL;",
            "CREATE TABLE document (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
            "CREATE TABLE state (name TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, updated_at INTEGER NOT NULL, PRIMARY KEY(name, key));",
            "INSERT INTO state (name, key, value, updated_at) VALUES ('opencode.workspace.demo.dat', 'workspace:model-selection', '\(wsSelection.replacingOccurrences(of: "'", with: "''"))', 1000);",
            "INSERT INTO state (name, key, value, updated_at) VALUES ('opencode.global.dat', 'model', '\(globalModel.replacingOccurrences(of: "'", with: "''"))', 1000);",
            "INSERT INTO state (name, key, value, updated_at) VALUES ('opencode.global.dat', 'model.presets', '\(presets.replacingOccurrences(of: "'", with: "''"))', 1000);",
            "INSERT INTO state (name, key, value, updated_at) VALUES ('opencode.workspace.old.dat', 'session:ses_old:prompt', '\(statePrompt.replacingOccurrences(of: "'", with: "''"))', 1000);",
            "INSERT INTO document (key, value) VALUES ('opencode.workspace.demo.dat:session:ses_active:prompt', '\(activePrompt.replacingOccurrences(of: "'", with: "''"))');",
            "INSERT INTO document (key, value) VALUES ('opencode.draft.foreign.dat:draft:prompt', '\(foreignPrompt.replacingOccurrences(of: "'", with: "''"))');",
        ])

        // 2. OpenCode durable session DB (opencode.db with session_v2 + session + session_message)
        let openCodeDBURL = dataDir.appendingPathComponent("opencode.db")
        try executeSQL(openCodeDBURL, statements: [
            "PRAGMA journal_mode=WAL;",
            "CREATE TABLE session_v2 (id TEXT PRIMARY KEY, agent TEXT, model TEXT);",
            "CREATE TABLE session (id TEXT PRIMARY KEY, agent TEXT, model TEXT);",
            "CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, data TEXT);",
            "INSERT INTO session_v2 VALUES ('ses_active', 'build', '{\"id\":\"\(staleID)\",\"providerID\":\"mtplx\"}');",
            "INSERT INTO session_v2 VALUES ('ses_qa', 'build', '{\"id\":\"mtplx-flash-next-optimized-speed\",\"providerID\":\"qa\"}');",
            "INSERT INTO session_v2 VALUES ('ses_anthropic', 'build', '{\"id\":\"claude-opus-4\",\"providerID\":\"anthropic\"}');",
            "INSERT INTO session VALUES ('ses_v1', 'build', '{\"id\":\"\(staleID)\",\"providerID\":\"mtplx\",\"variant\":\"xhigh\"}');",
            "INSERT INTO session_message VALUES ('msg_1', 'ses_active', '{\"model\":{\"id\":\"\(staleID)\",\"providerID\":\"mtplx\"}}');",
        ])

        // 3. OpenCode CLI state model.json
        let modelJSONURL = cliStateDir.appendingPathComponent("model.json")
        try """
        {
          "recent": [
            {"providerID": "mtplx", "modelID": "\(staleID)"},
            {"providerID": "openai", "modelID": "gpt-5.4"}
          ],
          "favorite": [
            {"providerID": "anthropic", "modelID": "claude-opus-4"}
          ],
          "variant": {
            "mtplx/\(staleID)": "default",
            "openai/gpt-5.4": "high"
          }
        }
        """.write(to: modelJSONURL, atomically: true, encoding: .utf8)

        // 4. Legacy 1.x opencode.global.dat alongside drafts.sqlite
        let legacyGlobalURL = appSupport.appendingPathComponent("opencode.global.dat")
        let legacyGlobalPayload: [String: String] = [
            "model": "{\"recent\":[{\"providerID\":\"mtplx\",\"modelID\":\"\(staleID)\"},{\"providerID\":\"openai\",\"modelID\":\"gpt-5.4\"}],\"favorite\":[]}",
        ]
        try JSONSerialization.data(withJSONObject: legacyGlobalPayload, options: [.prettyPrinted])
            .write(to: legacyGlobalURL)

        let result = OpenCodeIntegration.reconcileModelSelection(
            servedModelID: servedID,
            appSupportDirectory: appSupport,
            dataDirectory: dataDir,
            cliStateDirectory: cliStateDir
        )

        XCTAssertTrue(result.didChange)
        XCTAssertEqual(result.status, "reconciled")
        XCTAssertEqual(result.servedModelID, servedID)
        XCTAssertGreaterThanOrEqual(result.updatedEntries, 10)
        XCTAssertEqual(result.touchedStores.count, 4)

        // Verify drafts.sqlite workspace:model-selection
        let nextWS = try XCTUnwrap(querySingleString(
            draftsURL,
            sql: "SELECT value FROM state WHERE name='opencode.workspace.demo.dat' AND key='workspace:model-selection'"
        ))
        let wsObj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(nextWS.utf8)) as? [String: Any])
        let sessions = try XCTUnwrap(wsObj["session"] as? [String: [String: Any]])
        let sesActive = try XCTUnwrap(sessions["ses_active"])
        let activeChoice = try XCTUnwrap(sesActive["choice"] as? [String: Any])
        XCTAssertEqual(activeChoice["modelID"] as? String, servedID)
        XCTAssertEqual((activeChoice["variant"] as? [String: Any])?["type"] as? String, "default")
        let activeChoices = try XCTUnwrap(sesActive["choices"] as? [String: [String: Any]])
        XCTAssertEqual(activeChoices["plan"]?["modelID"] as? String, servedID)
        XCTAssertEqual((activeChoices["plan"]?["variant"] as? [String: Any])?["type"] as? String, "inherit")
        // Non-MTPLX choice preserved untouched
        XCTAssertEqual(activeChoices["review"]?["modelID"] as? String, "claude-sonnet-4")
        XCTAssertEqual((activeChoices["review"]?["variant"] as? [String: Any])?["value"] as? String, "high")
        // Legacy shape reconciled
        let sesLegacy = try XCTUnwrap(sessions["ses_legacy"])
        XCTAssertEqual((sesLegacy["model"] as? [String: Any])?["modelID"] as? String, servedID)
        XCTAssertNil(sesLegacy["variant"])
        // Non-MTPLX session untouched
        let sesOther = try XCTUnwrap(sessions["ses_other"])
        XCTAssertEqual((sesOther["choice"] as? [String: Any])?["modelID"] as? String, "gpt-5.4")

        // Verify drafts.sqlite document prompt preserved text & cursor while updating modelID
        let nextDocPrompt = try XCTUnwrap(querySingleString(
            draftsURL,
            sql: "SELECT value FROM document WHERE key='opencode.workspace.demo.dat:session:ses_active:prompt'"
        ))
        let docObj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(nextDocPrompt.utf8)) as? [String: Any])
        XCTAssertEqual((docObj["model"] as? [String: Any])?["modelID"] as? String, servedID)
        XCTAssertEqual(docObj["cursor"] as? Int, 20)
        XCTAssertTrue(nextDocPrompt.contains("Write first_even(xs)"))
        let nextForeignPrompt = try XCTUnwrap(querySingleString(
            draftsURL,
            sql: "SELECT value FROM document WHERE key='opencode.draft.foreign.dat:draft:prompt'"
        ))
        XCTAssertTrue(nextForeignPrompt.contains("claude-opus-4"))

        // Verify drafts.sqlite opencode.global.dat model & presets
        let nextGlobal = try XCTUnwrap(querySingleString(
            draftsURL,
            sql: "SELECT value FROM state WHERE name='opencode.global.dat' AND key='model'"
        ))
        let globalObj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(nextGlobal.utf8)) as? [String: Any])
        let recent = try XCTUnwrap(globalObj["recent"] as? [[String: Any]])
        XCTAssertEqual(recent.map { $0["modelID"] as? String }, [servedID, "claude-sonnet-4"])
        let favorites = try XCTUnwrap(globalObj["favorite"] as? [[String: Any]])
        XCTAssertEqual(favorites.map { $0["modelID"] as? String }, ["claude-opus-4", servedID])
        let variants = try XCTUnwrap(globalObj["variant"] as? [String: String])
        XCTAssertNil(variants["mtplx/\(staleID)"])
        XCTAssertEqual(variants["anthropic/claude-opus-4"], "high")
        let nextPresets = try XCTUnwrap(querySingleString(
            draftsURL,
            sql: "SELECT value FROM state WHERE name='opencode.global.dat' AND key='model.presets'"
        ))
        XCTAssertTrue(nextPresets.contains(servedID))
        XCTAssertTrue(nextPresets.contains("gpt-5.4"))
        XCTAssertFalse(nextPresets.contains(staleID))

        // Verify opencode.db session_v2 + session reconciled, non-MTPLX + message history untouched
        let v2Active = try XCTUnwrap(querySingleString(
            openCodeDBURL,
            sql: "SELECT model FROM session_v2 WHERE id='ses_active'"
        ))
        XCTAssertTrue(v2Active.contains(servedID))
        XCTAssertFalse(v2Active.contains(staleID))
        let v2QA = try XCTUnwrap(querySingleString(
            openCodeDBURL,
            sql: "SELECT model FROM session_v2 WHERE id='ses_qa'"
        ))
        XCTAssertTrue(v2QA.contains("mtplx-flash-next-optimized-speed"))
        let v2Anthropic = try XCTUnwrap(querySingleString(
            openCodeDBURL,
            sql: "SELECT model FROM session_v2 WHERE id='ses_anthropic'"
        ))
        XCTAssertTrue(v2Anthropic.contains("claude-opus-4"))
        let v1Model = try XCTUnwrap(querySingleString(
            openCodeDBURL,
            sql: "SELECT model FROM session WHERE id='ses_v1'"
        ))
        XCTAssertTrue(v1Model.contains(servedID))
        XCTAssertFalse(v1Model.contains("xhigh"))
        let msgHistory = try XCTUnwrap(querySingleString(
            openCodeDBURL,
            sql: "SELECT data FROM session_message WHERE id='msg_1'"
        ))
        XCTAssertTrue(msgHistory.contains(staleID))

        // Verify CLI model.json
        let cliText = try String(contentsOf: modelJSONURL, encoding: .utf8)
        XCTAssertTrue(cliText.contains(servedID))
        XCTAssertFalse(cliText.contains(staleID))
        XCTAssertTrue(cliText.contains("gpt-5.4"))
        XCTAssertTrue(cliText.contains("claude-opus-4"))

        // Verify legacy opencode.global.dat
        let legacyText = try String(contentsOf: legacyGlobalURL, encoding: .utf8)
        XCTAssertTrue(legacyText.contains(servedID))
        XCTAssertFalse(legacyText.contains(staleID))
        XCTAssertTrue(legacyText.contains("gpt-5.4"))

        // Idempotency: second run does zero work
        let second = OpenCodeIntegration.reconcileModelSelection(
            servedModelID: servedID,
            appSupportDirectory: appSupport,
            dataDirectory: dataDir,
            cliStateDirectory: cliStateDir
        )
        XCTAssertFalse(second.didChange)
        XCTAssertEqual(second.updatedEntries, 0)
        XCTAssertEqual(second.status, "clean")
    }

    func testReconcileDoesNotCreateMissingSQLiteFiles() throws {
        let root = try makeTempDir()
        let appSupport = root.appendingPathComponent("empty-support", isDirectory: true)
        let dataDir = root.appendingPathComponent("empty-data", isDirectory: true)
        let cliStateDir = root.appendingPathComponent("empty-state", isDirectory: true)

        let result = OpenCodeIntegration.reconcileModelSelection(
            servedModelID: "mtplx-qwen4-35b-a3b-bare-speed",
            appSupportDirectory: appSupport,
            dataDirectory: dataDir,
            cliStateDirectory: cliStateDir
        )

        XCTAssertFalse(result.didChange)
        XCTAssertEqual(result.status, "clean")
        XCTAssertFalse(FileManager.default.fileExists(atPath: appSupport.appendingPathComponent("drafts.sqlite").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: dataDir.appendingPathComponent("opencode.db").path))
    }

    func testHermesSyncReconcilesStaleMTPLXSessionModelsAndPreservesForeignSessions() throws {
        let root = try makeTempDir()
        let hermesHome = root.appendingPathComponent("hermes-home", isDirectory: true)
        let profileDir = hermesHome
            .appendingPathComponent("profiles", isDirectory: true)
            .appendingPathComponent(HermesIntegration.profileName, isDirectory: true)
        try FileManager.default.createDirectory(at: profileDir, withIntermediateDirectories: true)

        let staleID = "mtplx-qwen4-35b-a3b-b4-lm4-g32"
        let servedID = "mtplx-qwen4-35b-a3b-bare-speed"
        let stateDB = profileDir.appendingPathComponent("state.db")

        try executeSQL(stateDB, statements: [
            "PRAGMA journal_mode=WAL;",
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, model TEXT, billing_provider TEXT, model_config TEXT);",
            "INSERT INTO sessions VALUES ('20261209_215118_a11781', '\(staleID)', 'custom', '{\"reasoning_config\":{\"enabled\":true,\"effort\":\"xhigh\"}}');",
            "INSERT INTO sessions VALUES ('20261209_nested_cfg', 'mtplx-flash-next-optimized-speed', 'custom', '{\"model\":\"mtplx-flash-next-optimized-speed\",\"provider\":\"custom\",\"service_tier\":\"normal\"}');",
            "INSERT INTO sessions VALUES ('20261117_gpt55', 'gpt-5.5', NULL, '{\"model\":\"gpt-5.5\",\"provider\":\"openai-api\"}');",
            "INSERT INTO sessions VALUES ('20261015_o3', 'o3', 'openai-api', '{\"model\":\"o3\",\"provider\":\"openai-api\"}');",
            "INSERT INTO sessions VALUES ('20261015_foreign_mtplx_name', 'mtplx-custom-remote', 'openai-api', '{\"model\":\"mtplx-custom-remote\",\"provider\":\"openai-api\"}');",
        ])

        let integration = HermesIntegration(
            hermesHome: hermesHome,
            environment: ["HOME": root.path]
        )
        let config = MTPLXAppConfiguration(
            model: "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
            port: 8000
        )

        let syncResult = try integration.sync(configuration: config)
        XCTAssertEqual(syncResult.modelReference, servedID)
        XCTAssertTrue(syncResult.didChange)

        XCTAssertEqual(
            try querySingleString(stateDB, sql: "SELECT model FROM sessions WHERE id='20261209_215118_a11781'"),
            servedID
        )
        let preservedReasoning = try XCTUnwrap(querySingleString(
            stateDB,
            sql: "SELECT model_config FROM sessions WHERE id='20261209_215118_a11781'"
        ))
        XCTAssertTrue(preservedReasoning.contains("\"effort\":\"xhigh\""))

        XCTAssertEqual(
            try querySingleString(stateDB, sql: "SELECT model FROM sessions WHERE id='20261209_nested_cfg'"),
            servedID
        )
        let nestedCfg = try XCTUnwrap(querySingleString(
            stateDB,
            sql: "SELECT model_config FROM sessions WHERE id='20261209_nested_cfg'"
        ))
        XCTAssertTrue(nestedCfg.contains(servedID))
        XCTAssertTrue(nestedCfg.contains("\"service_tier\":\"normal\""))

        // Non-MTPLX & foreign-provider sessions untouched
        XCTAssertEqual(
            try querySingleString(stateDB, sql: "SELECT model FROM sessions WHERE id='20261117_gpt55'"),
            "gpt-5.5"
        )
        XCTAssertEqual(
            try querySingleString(stateDB, sql: "SELECT model FROM sessions WHERE id='20261015_o3'"),
            "o3"
        )
        XCTAssertEqual(
            try querySingleString(stateDB, sql: "SELECT model FROM sessions WHERE id='20261015_foreign_mtplx_name'"),
            "mtplx-custom-remote"
        )

        // Second sync is idempotent
        let second = try integration.sync(configuration: config)
        XCTAssertFalse(second.didChange)
    }
}
