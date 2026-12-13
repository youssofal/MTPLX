import Foundation
import XCTest
@testable import MTPLXAppCore

final class BoundedLogStorePersistenceTests: XCTestCase {
    private var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-log-persist-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: scratch)
    }

    private func runFailingStart(_ supervisor: DaemonSupervisor, script: String) async throws -> Error {
        do {
            _ = try await supervisor.start(
                command: DaemonCommand(executableURL: URL(fileURLWithPath: "/bin/sh"), arguments: ["-c", script]),
                healthBaseURL: URL(string: "http://127.0.0.1:9")!
            )
            XCTFail("Expected launch to fail")
            throw CancellationError()
        } catch { return error }
    }

    func testPersistencePathOver500LinesPartialLinePermissionsAndClear() async throws {
        let fakeHome = scratch.appendingPathComponent("home", isDirectory: true)
        let root = fakeHome.appendingPathComponent("Library/Logs/MTPLX/")
        XCTAssertEqual(BoundedLogStore.defaultPersistenceURL(home: fakeHome, bundleIdentifier: "com.youssofal.mtplx").path, root.appendingPathComponent("com.youssofal.mtplx/app.jsonl").path)
        XCTAssertEqual(BoundedLogStore.defaultPersistenceURL(home: fakeHome, bundleIdentifier: nil).path, root.appendingPathComponent("unbundled/app.jsonl").path)
        let traversal = BoundedLogStore.defaultPersistenceURL(home: fakeHome, bundleIdentifier: "../../etc/passwd")
        XCTAssertTrue(traversal.standardizedFileURL.path.hasPrefix(root.path) && !traversal.path.contains(".."))

        let logURL = scratch.appendingPathComponent("tail/\(BoundedLogStore.logFileName)")
        let ts = Date(timeIntervalSince1970: 1_790_000_001.125)
        let run1 = BoundedLogStore(capacity: 500, persistenceURL: logURL)
        await run1.append(contentsOf: (0..<549).map { "line-\($0)" }, stream: .stdout, date: ts)
        await run1.append("multi\nline \"q\"\\ok", stream: .stderr, date: ts)

        let dirPerm = (try FileManager.default.attributesOfItem(atPath: logURL.deletingLastPathComponent().path)[.posixPermissions] as? NSNumber)?.intValue
        let filePerm = (try FileManager.default.attributesOfItem(atPath: logURL.path)[.posixPermissions] as? NSNumber)?.intValue
        XCTAssertEqual(dirPerm, 0o700)
        XCTAssertEqual(filePerm, 0o600)

        let torn = "{\"message\":\"partial\",\"stream\":\"stderr\",\"ts\":\"2026-12-13"
        let fh = try FileHandle(forWritingTo: logURL)
        try fh.seekToEnd(); try fh.write(contentsOf: Data(torn.utf8)); try fh.close()

        let run2 = BoundedLogStore(capacity: 500, persistenceURL: logURL)
        let restored = await run2.snapshot()
        XCTAssertEqual(restored.count, 500)
        XCTAssertEqual(restored.first?.message, "line-50")
        XCTAssertEqual(restored.last?.message, "multi\nline \"q\"\\ok")
        XCTAssertEqual(restored.last?.stream, .stderr)
        XCTAssertEqual(try XCTUnwrap(restored.last).date.timeIntervalSince1970, ts.timeIntervalSince1970, accuracy: 0.001)
        XCTAssertTrue(await run2.currentSessionSnapshot().isEmpty)

        await run2.append("after-recovery", stream: .system)
        let raw = try String(contentsOf: logURL, encoding: .utf8)
        XCTAssertTrue(raw.contains("line-0") && raw.contains(torn) && raw.contains("after-recovery"))

        let run3 = BoundedLogStore(capacity: 500, persistenceURL: logURL)
        await run3.clear()
        XCTAssertTrue(await run3.snapshot().isEmpty)
        XCTAssertTrue(try String(contentsOf: logURL, encoding: .utf8).contains("after-recovery"))
    }

    func testRedactionAndSymlinkProtection() async throws {
        let logURL = scratch.appendingPathComponent("redact/\(BoundedLogStore.logFileName)")
        let store = BoundedLogStore(capacity: 20, persistenceURL: logURL)
        await store.append("launched mtplx --api-key sk-live-999 --api-key-file /tmp/daemon-api-key", stream: .system)
        await store.append("--api-key=sk-inline-888 Authorization: Bearer eyJsecretToken hf_AbCdEfGh12345678", stream: .stderr)
        await store.append("X-API-Key: hdr-secret MTPLX_API_KEY=env-secret https://alice:pass@example.com/w?sig=p123", stream: .stderr)
        await store.append("  File \"/pkg/server.py\", line 42", stream: .stderr)

        let entries = await store.snapshot()
        XCTAssertTrue(entries[0].message.contains("--api-key \(DaemonCommand.redactedValue)"))
        XCTAssertTrue(entries[0].message.contains("--api-key-file /tmp/daemon-api-key"))
        XCTAssertEqual(entries[3].message, "  File \"/pkg/server.py\", line 42")

        let disk = try String(contentsOf: logURL, encoding: .utf8)
        for secret in ["sk-live-999", "sk-inline-888", "eyJsecretToken", "hf_AbCdEfGh12345678", "hdr-secret", "env-secret", "alice:pass", "sig=p123"] {
            XCTAssertFalse(disk.contains(secret), "leaked \(secret)")
        }

        let sentinel = scratch.appendingPathComponent("sentinel.txt")
        try Data("keep".utf8).write(to: sentinel)
        let link = scratch.appendingPathComponent("link.jsonl")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: sentinel)
        let symlinkStore = BoundedLogStore(capacity: 10, persistenceURL: link)
        await symlinkStore.append("memory-only", stream: .system)
        XCTAssertEqual(await symlinkStore.snapshot().map(\.message), ["memory-only"])
        XCTAssertEqual(try String(contentsOf: sentinel, encoding: .utf8), "keep")
    }

    func testLaunchFailureSeparationAndShutdownExitPersistence() async throws {
        let logURL = scratch.appendingPathComponent("launch/\(BoundedLogStore.logFileName)")
        let reportURL = scratch.appendingPathComponent(StartFailureReport.fileName)
        let armed2 = scratch.appendingPathComponent("armed-2")
        let release2 = scratch.appendingPathComponent("release-2")

        let prior = BoundedLogStore(capacity: 50, persistenceURL: logURL)
        await prior.append(contentsOf: ["OSError: [Errno 48] Address already in use", "ModuleNotFoundError: No module named 'mlx'"], stream: .stderr)

        let logs = BoundedLogStore(capacity: 100, persistenceURL: logURL)
        let supervisor = DaemonSupervisor(
            logStore: logs, startFailureReportURL: reportURL, initialHealthProbe: { _, _ in nil },
            healthWaitProbe: { _, _ in
                guard FileManager.default.fileExists(atPath: armed2.path), !FileManager.default.fileExists(atPath: release2.path) else { return nil }
                let deadline = Date().addingTimeInterval(2)
                while Date() < deadline {
                    if await logs.currentSessionSnapshot().contains(where: { $0.message.contains("ModuleNotFoundError") }) {
                        _ = FileManager.default.createFile(atPath: release2.path, contents: Data()); break
                    }
                    try? await Task.sleep(nanoseconds: 10_000_000)
                }
                return nil
            }
        )

        let err1 = try await runFailingStart(supervisor, script: "exit 17")
        XCTAssertFalse(MTPLXBackendStore.failureIndicatesPortConflict(err1) || MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(err1))
        XCTAssertFalse(try String(contentsOf: reportURL, encoding: .utf8).contains("Errno 48"))
        XCTAssertTrue(await logs.snapshot().contains { $0.message.contains("Errno 48") })

        _ = FileManager.default.createFile(atPath: armed2.path, contents: Data())
        let q = "'\(release2.path.replacingOccurrences(of: "'", with: "'\"'\"'"))'"
        let err2 = try await runFailingStart(supervisor, script: "echo \"ModuleNotFoundError: No module named 'mlx'\" >&2; while [ ! -e \(q) ]; do sleep 0.01; done; exit 19")
        XCTAssertTrue(MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(err2))

        let err3 = try await runFailingStart(supervisor, script: "exit 23")
        XCTAssertFalse(MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(err3))
        XCTAssertFalse(try String(contentsOf: reportURL, encoding: .utf8).contains("ModuleNotFoundError"))

        _ = try await supervisor.start(command: DaemonCommand(executableURL: URL(fileURLWithPath: "/bin/sleep"), arguments: ["30"]), healthBaseURL: URL(string: "http://127.0.0.1:9")!, probeHealth: false)
        for _ in 0..<25 { Task { _ = await logs.snapshot() } }
        await supervisor.stop(graceSeconds: 0.2)

        let persisted = await BoundedLogStore(capacity: 100, persistenceURL: logURL).snapshot().map(\.message)
        XCTAssertTrue(persisted.contains { $0.contains("daemon exited with status 17") } && persisted.contains { $0.contains("daemon exited with status 23") })
        XCTAssertTrue(persisted.contains { $0.contains("ModuleNotFoundError: No module named 'mlx'") })
        XCTAssertEqual(persisted.filter { $0.hasPrefix("daemon exited with status ") }.count, 4)
    }
}
