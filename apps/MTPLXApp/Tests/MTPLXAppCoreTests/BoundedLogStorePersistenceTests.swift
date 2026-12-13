import Darwin
import Foundation
import XCTest
@testable import MTPLXAppCore

private actor PersistentLogCrashGate {
    private var latestCrashedEpoch = 0
    private var waiters: [UUID: (minEpoch: Int, continuation: CheckedContinuation<Bool, Never>)] = [:]

    func record(_ snapshot: DaemonSupervisionSnapshot) {
        guard case .crashed = snapshot.state else { return }
        if snapshot.lifecycleEpoch > latestCrashedEpoch {
            latestCrashedEpoch = snapshot.lifecycleEpoch
        }
        let readyIDs = waiters.compactMap { id, waiter in
            latestCrashedEpoch >= waiter.minEpoch ? id : nil
        }
        for id in readyIDs {
            if let waiter = waiters.removeValue(forKey: id) {
                waiter.continuation.resume(returning: true)
            }
        }
    }

    func waitForCrash(minLifecycleEpoch: Int = 1, timeoutNanoseconds: UInt64 = 5_000_000_000) async -> Bool {
        if latestCrashedEpoch >= minLifecycleEpoch { return true }
        let id = UUID()
        return await withCheckedContinuation { continuation in
            if latestCrashedEpoch >= minLifecycleEpoch {
                continuation.resume(returning: true)
                return
            }
            waiters[id] = (minLifecycleEpoch, continuation)
            Task { [weak self] in
                try? await Task.sleep(nanoseconds: timeoutNanoseconds)
                await self?.timeout(id)
            }
        }
    }

    private func timeout(_ id: UUID) {
        if let waiter = waiters.removeValue(forKey: id) {
            waiter.continuation.resume(returning: false)
        }
    }
}

final class BoundedLogStorePersistenceTests: XCTestCase {
    private var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-log-persistence-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: scratch)
    }

    private func shellQuoted(_ value: String) -> String {
        "'\(value.replacingOccurrences(of: "'", with: "'\"'\"'"))'"
    }

    func testColdRelaunchRetainsTailStreamTimestampAndPrivatePermissions() async throws {
        let logURL = scratch
            .appendingPathComponent("variant-a", isDirectory: true)
            .appendingPathComponent(BoundedLogStore.logFileName)
        let t1 = Date(timeIntervalSince1970: 1_790_000_001.125)
        let t2 = Date(timeIntervalSince1970: 1_790_000_002.250)
        let t3 = Date(timeIntervalSince1970: 1_790_000_003.375)

        let firstRun = BoundedLogStore(capacity: 50, persistenceURL: logURL)
        await firstRun.append("launched engine", stream: .system, date: t1)
        await firstRun.append("loading \"weights\"\\ok\nsecond line", stream: .stdout, date: t2)
        await firstRun.append("stderr failure detail", stream: .stderr, date: t3)

        let dirAttrs = try FileManager.default.attributesOfItem(atPath: logURL.deletingLastPathComponent().path)
        let fileAttrs = try FileManager.default.attributesOfItem(atPath: logURL.path)
        XCTAssertEqual((dirAttrs[.posixPermissions] as? NSNumber)?.intValue, 0o700)
        XCTAssertEqual((fileAttrs[.posixPermissions] as? NSNumber)?.intValue, 0o600)

        let secondRun = BoundedLogStore(capacity: 50, persistenceURL: logURL)
        let restored = await secondRun.snapshot()
        XCTAssertEqual(restored.count, 3)
        XCTAssertEqual(restored.map(\.stream), [.system, .stdout, .stderr])
        XCTAssertEqual(
            restored.map(\.message),
            [
                "launched engine",
                "loading \"weights\"\\ok\nsecond line",
                "stderr failure detail",
            ]
        )
        XCTAssertEqual(restored[0].date.timeIntervalSince1970, t1.timeIntervalSince1970, accuracy: 0.001)
        XCTAssertEqual(restored[1].date.timeIntervalSince1970, t2.timeIntervalSince1970, accuracy: 0.001)
        XCTAssertEqual(restored[2].date.timeIntervalSince1970, t3.timeIntervalSince1970, accuracy: 0.001)

        // Prior-run entries belong to Logs history, not the new session's failure attribution.
        let currentOnly = await secondRun.currentSessionSnapshot()
        XCTAssertTrue(currentOnly.isEmpty)
    }

    func testDurableHistoryRetainsBeyondCapacityAndNeverTruncatesAcrossRestarts() async throws {
        let logURL = scratch
            .appendingPathComponent("beyond-capacity", isDirectory: true)
            .appendingPathComponent(BoundedLogStore.logFileName)

        let run1 = BoundedLogStore(capacity: 500, persistenceURL: logURL)
        let firstBatch = (0..<650).map { "run1-line-\($0)" }
        await run1.append(contentsOf: firstBatch, stream: .stdout)

        let run1Snapshot = await run1.snapshot()
        XCTAssertEqual(run1Snapshot.count, 500)
        XCTAssertEqual(run1Snapshot.first?.message, "run1-line-150")
        XCTAssertEqual(run1Snapshot.last?.message, "run1-line-649")

        // Cold relaunch loads the recent 500-entry tail while keeping all 650 lines on disk.
        let run2 = BoundedLogStore(capacity: 500, persistenceURL: logURL)
        let restoredTail = await run2.snapshot()
        XCTAssertEqual(restoredTail.count, 500)
        XCTAssertEqual(restoredTail.first?.message, "run1-line-150")
        XCTAssertEqual(restoredTail.last?.message, "run1-line-649")

        let secondBatch = (0..<25).map { "run2-line-\($0)" }
        await run2.append(contentsOf: secondBatch, stream: .stderr)

        let updatedSnapshot = await run2.snapshot()
        XCTAssertEqual(updatedSnapshot.count, 500)
        XCTAssertEqual(updatedSnapshot.first?.message, "run1-line-175")
        XCTAssertEqual(updatedSnapshot.last?.message, "run2-line-24")

        let rawLines = try String(contentsOf: logURL, encoding: .utf8)
            .split(separator: "\n", omittingEmptySubsequences: true)
        XCTAssertEqual(rawLines.count, 675)
        XCTAssertTrue(rawLines.first?.contains("run1-line-0") == true)
        XCTAssertTrue(rawLines.last?.contains("run2-line-24") == true)
    }

    func testCrashMidWriteRecoversValidTailAndAppendsCleanlyWithoutTruncation() async throws {
        let logURL = scratch
            .appendingPathComponent("crash-recovery", isDirectory: true)
            .appendingPathComponent(BoundedLogStore.logFileName)

        let run1 = BoundedLogStore(capacity: 20, persistenceURL: logURL)
        await run1.append("before-crash-1", stream: .system)
        await run1.append("before-crash-2", stream: .stderr)

        // Simulate a hard crash mid-write leaving a partial JSON line with no trailing newline.
        let tornFragment = "{\"message\":\"partial-crash\",\"stream\":\"stderr\",\"ts\":\"2026-12-13"
        let handle = try FileHandle(forWritingTo: logURL)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data(tornFragment.utf8))
        try handle.close()

        let run2 = BoundedLogStore(capacity: 20, persistenceURL: logURL)
        let recovered = await run2.snapshot()
        XCTAssertEqual(recovered.map(\.message), ["before-crash-1", "before-crash-2"])

        await run2.append("after-crash-recovery", stream: .system)

        let run3 = BoundedLogStore(capacity: 20, persistenceURL: logURL)
        let finalSnapshot = await run3.snapshot()
        XCTAssertEqual(
            finalSnapshot.map(\.message),
            ["before-crash-1", "before-crash-2", "after-crash-recovery"]
        )

        // The original torn bytes were preserved rather than silently truncated.
        let rawText = try String(contentsOf: logURL, encoding: .utf8)
        XCTAssertTrue(rawText.contains(tornFragment))
    }

    func testExplicitClearEmptiesInMemoryViewWithoutDeletingDurableHistory() async throws {
        let logURL = scratch
            .appendingPathComponent("explicit-clear", isDirectory: true)
            .appendingPathComponent(BoundedLogStore.logFileName)

        let run1 = BoundedLogStore(capacity: 20, persistenceURL: logURL)
        await run1.append("before-clear-1", stream: .stdout)
        await run1.append("before-clear-2", stream: .stderr)

        // Calling clear() before any snapshot() must suppress the deferred startup reload.
        let run2 = BoundedLogStore(capacity: 20, persistenceURL: logURL)
        await run2.clear()
        let emptyAfterClear = await run2.snapshot()
        let emptyCurrent = await run2.currentSessionSnapshot()
        XCTAssertTrue(emptyAfterClear.isEmpty)
        XCTAssertTrue(emptyCurrent.isEmpty)

        await run2.append("after-clear", stream: .system)
        let afterAppend = await run2.snapshot()
        XCTAssertEqual(afterAppend.map(\.message), ["after-clear"])

        // Durable append-only history on disk still holds all entries.
        let rawText = try String(contentsOf: logURL, encoding: .utf8)
        XCTAssertTrue(rawText.contains("before-clear-1"))
        XCTAssertTrue(rawText.contains("before-clear-2"))
        XCTAssertTrue(rawText.contains("after-clear"))
    }

    func testVariantPersistencePathsAreIsolatedAndUserControlled() {
        let fakeHome = URL(fileURLWithPath: "/Users/someone", isDirectory: true)

        let production = BoundedLogStore.defaultPersistenceURL(
            home: fakeHome,
            bundleIdentifier: "com.youssofal.mtplx",
            bundleName: "MTPLX"
        )
        let nightly = BoundedLogStore.defaultPersistenceURL(
            home: fakeHome,
            bundleIdentifier: "com.youssofal.mtplx.localdec12",
            bundleName: "MTPLX Nightly"
        )
        let nightlyDefaultBundleID = BoundedLogStore.defaultPersistenceURL(
            home: fakeHome,
            bundleIdentifier: "com.youssofal.mtplx",
            bundleName: "MTPLX Nightly"
        )
        let isolatedQA = BoundedLogStore.defaultPersistenceURL(
            home: fakeHome,
            bundleIdentifier: "com.youssofal.mtplx.qa-branch",
            bundleName: "MTPLX QA"
        )
        let unbundled = BoundedLogStore.defaultPersistenceURL(
            home: fakeHome,
            bundleIdentifier: nil,
            bundleName: nil
        )
        let traversal = BoundedLogStore.defaultPersistenceURL(
            home: fakeHome,
            bundleIdentifier: "../../etc/passwd",
            bundleName: nil
        )

        XCTAssertEqual(
            production.path,
            "/Users/someone/Library/Logs/MTPLX/com.youssofal.mtplx/app.jsonl"
        )
        XCTAssertEqual(
            nightly.path,
            "/Users/someone/Library/Logs/MTPLX/com.youssofal.mtplx.localdec12/app.jsonl"
        )
        XCTAssertEqual(
            unbundled.path,
            "/Users/someone/Library/Logs/MTPLX/unbundled/app.jsonl"
        )
        XCTAssertTrue(traversal.standardizedFileURL.path.hasPrefix("/Users/someone/Library/Logs/MTPLX/"))
        XCTAssertFalse(traversal.path.contains(".."))

        let allPaths = Set([
            production.path,
            nightly.path,
            nightlyDefaultBundleID.path,
            isolatedQA.path,
            unbundled.path,
        ])
        XCTAssertEqual(allPaths.count, 5)
    }

    func testPersistedLogsReuseExistingSanitizersForSecretsAndCredentials() async throws {
        let logURL = scratch
            .appendingPathComponent("sanitized", isDirectory: true)
            .appendingPathComponent(BoundedLogStore.logFileName)

        let store = BoundedLogStore(capacity: 20, persistenceURL: logURL)
        await store.append(
            "launched /usr/bin/mtplx --port 8000 --api-key sk-live-secret-999 --api-key-file /Users/someone/Library/Application Support/MTPLX/daemon-api-key",
            stream: .system
        )
        await store.append(
            "retry --api-key=sk-inline-secret-888 Authorization: Bearer eyJsecretTokenValue token=hf_AbCdEfGh12345678",
            stream: .stderr
        )
        await store.append(
            "GET https://alice:topsecret@example.com/weights.bin?sig=private123#frag",
            stream: .stderr
        )
        await store.append(
            "  File \"/pkg/mtplx/server.py\", line 42, in run",
            stream: .stderr
        )

        let entries = await store.snapshot()
        XCTAssertEqual(entries.count, 4)
        XCTAssertTrue(entries[0].message.contains("--api-key \(DaemonCommand.redactedValue)"))
        XCTAssertTrue(entries[0].message.contains("--api-key-file /Users/someone/Library/Application Support/MTPLX/daemon-api-key"))
        XCTAssertTrue(entries[1].message.contains("--api-key=\(DaemonCommand.redactedValue)"))
        XCTAssertTrue(entries[1].message.contains("Bearer <redacted>"))
        XCTAssertTrue(entries[1].message.contains("hf_<redacted>"))
        XCTAssertTrue(entries[2].message.contains("https://<redacted>@example.com/weights.bin"))
        XCTAssertEqual(entries[3].message, "  File \"/pkg/mtplx/server.py\", line 42, in run")

        let rawDisk = try String(contentsOf: logURL, encoding: .utf8)
        for secret in [
            "sk-live-secret-999",
            "sk-inline-secret-888",
            "eyJsecretTokenValue",
            "hf_AbCdEfGh12345678",
            "alice:topsecret",
            "sig=private123",
        ] {
            XCTAssertFalse(rawDisk.contains(secret), "secret leaked to durable log: \(secret)")
        }
    }

    func testSymlinkAndUnwritableLocationDegradeSafelyToInMemory() async throws {
        let sentinel = scratch.appendingPathComponent("sentinel.txt")
        try Data("do-not-touch".utf8).write(to: sentinel)
        let symlinkLog = scratch.appendingPathComponent("symlink.jsonl")
        try FileManager.default.createSymbolicLink(at: symlinkLog, withDestinationURL: sentinel)

        let symlinkStore = BoundedLogStore(capacity: 10, persistenceURL: symlinkLog)
        await symlinkStore.append("memory-only-when-symlink", stream: .system)
        let symlinkEntries = await symlinkStore.snapshot()
        XCTAssertEqual(symlinkEntries.map(\.message), ["memory-only-when-symlink"])
        XCTAssertEqual(try String(contentsOf: sentinel, encoding: .utf8), "do-not-touch")

        let blocker = scratch.appendingPathComponent("blocker")
        try Data().write(to: blocker)
        let unwritableStore = BoundedLogStore(
            capacity: 10,
            persistenceURL: blocker.appendingPathComponent("logs/app.jsonl")
        )
        await unwritableStore.append("memory-only-when-unwritable", stream: .stderr)
        let unwritableEntries = await unwritableStore.snapshot()
        XCTAssertEqual(unwritableEntries.map(\.message), ["memory-only-when-unwritable"])
    }

    func testPersistedLogStoreDoesNotRewriteFileOnRepeatedSnapshots() async throws {
        let logURL = scratch
            .appendingPathComponent("no-rewrite", isDirectory: true)
            .appendingPathComponent(BoundedLogStore.logFileName)

        let store = BoundedLogStore(capacity: 10, persistenceURL: logURL)
        await store.append("stable line", stream: .stdout)

        let beforeAttrs = try FileManager.default.attributesOfItem(atPath: logURL.path)
        let beforeSize = beforeAttrs[.size] as? NSNumber
        let beforeInode = beforeAttrs[.systemFileNumber] as? NSNumber

        for _ in 0..<5 {
            let entries = await store.snapshot()
            XCTAssertEqual(entries.map(\.message), ["stable line"])
        }

        let afterAttrs = try FileManager.default.attributesOfItem(atPath: logURL.path)
        XCTAssertEqual(afterAttrs[.size] as? NSNumber, beforeSize)
        XCTAssertEqual(afterAttrs[.systemFileNumber] as? NSNumber, beforeInode)
    }

    func testPriorRunFailureLogsDoNotPoisonNewLaunchFailureAttributionOrReport() async throws {
        let logURL = scratch
            .appendingPathComponent("prior-run", isDirectory: true)
            .appendingPathComponent(BoundedLogStore.logFileName)
        let reportURL = scratch.appendingPathComponent(StartFailureReport.fileName)
        let release = scratch.appendingPathComponent("release-exit")

        // Prior app run recorded port-conflict and runtime-import failures.
        let priorRun = BoundedLogStore(capacity: 50, persistenceURL: logURL)
        await priorRun.append("OSError: [Errno 48] Address already in use", stream: .stderr)
        await priorRun.append("ModuleNotFoundError: No module named 'mlx'", stream: .stderr)
        await priorRun.append("ValueError: stale error from prior run", stream: .stderr)

        // Cold relaunch in a new app process loads prior history into Logs,
        // then runs a silent failing launch.
        let currentRunLogs = BoundedLogStore(capacity: 50, persistenceURL: logURL)
        let gate = PersistentLogCrashGate()
        let supervisor = DaemonSupervisor(
            logStore: currentRunLogs,
            startFailureReportURL: reportURL,
            initialHealthProbe: { _, _ in nil },
            healthWaitProbe: { _, _ in
                _ = FileManager.default.createFile(atPath: release.path, contents: Data())
                _ = await gate.waitForCrash()
                return nil
            }
        )
        supervisor.setStatusObserver { snapshot in
            Task { await gate.record(snapshot) }
        }

        let script = "while [ ! -e \(shellQuoted(release.path)) ]; do sleep 0.01; done; exit 17"
        var capturedError: Error?
        do {
            _ = try await supervisor.start(
                command: DaemonCommand(executableURL: URL(fileURLWithPath: "/bin/sh"), arguments: ["-c", script]),
                healthBaseURL: URL(string: "http://127.0.0.1:9")!
            )
            XCTFail("Expected failing launch")
        } catch {
            capturedError = error
        }

        let error = try XCTUnwrap(capturedError)
        XCTAssertFalse(MTPLXBackendStore.failureIndicatesPortConflict(error))
        XCTAssertFalse(MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(error))
        if case DaemonSupervisorError.launchFailed(let detail) = error {
            XCTAssertFalse(detail.contains("Errno 48"), detail)
            XCTAssertFalse(detail.contains("ModuleNotFoundError"), detail)
            XCTAssertFalse(detail.contains("stale error from prior run"), detail)
        } else {
            XCTFail("Expected launchFailed, got \(error)")
        }

        let report = try String(contentsOf: reportURL, encoding: .utf8)
        XCTAssertFalse(report.contains("Errno 48"))
        XCTAssertFalse(report.contains("ModuleNotFoundError"))
        XCTAssertFalse(report.contains("stale error from prior run"))

        // Prior-run logs are still visible in Logs and were never auto-cleared.
        let visibleLogs = await currentRunLogs.snapshot().map(\.message)
        XCTAssertTrue(visibleLogs.contains("ValueError: stale error from prior run"))
        XCTAssertTrue(visibleLogs.contains { $0.hasPrefix("launched ") })
    }

    func testEngineFailureAndRelaunchRetainLogsAndIsolateSubsequentFailureAttribution() async throws {
        let logURL = scratch
            .appendingPathComponent("relaunch-isolation", isDirectory: true)
            .appendingPathComponent(BoundedLogStore.logFileName)
        let reportURL = scratch.appendingPathComponent(StartFailureReport.fileName)
        let release1 = scratch.appendingPathComponent("release-1")
        let release2 = scratch.appendingPathComponent("release-2")

        let logs = BoundedLogStore(capacity: 100, persistenceURL: logURL)
        let gate = PersistentLogCrashGate()

        let supervisor = DaemonSupervisor(
            logStore: logs,
            startFailureReportURL: reportURL,
            initialHealthProbe: { _, _ in nil },
            healthWaitProbe: { _, _ in
                if !FileManager.default.fileExists(atPath: release1.path) {
                    let deadline = Date().addingTimeInterval(2)
                    while Date() < deadline {
                        let current = await logs.currentSessionSnapshot()
                        if current.contains(where: { $0.message.contains("ModuleNotFoundError") }) {
                            break
                        }
                        try? await Task.sleep(nanoseconds: 10_000_000)
                    }
                    _ = FileManager.default.createFile(atPath: release1.path, contents: Data())
                    _ = await gate.waitForCrash(minLifecycleEpoch: 1)
                    return nil
                }
                _ = FileManager.default.createFile(atPath: release2.path, contents: Data())
                _ = await gate.waitForCrash(minLifecycleEpoch: 2)
                return nil
            }
        )
        supervisor.setStatusObserver { snapshot in
            Task { await gate.record(snapshot) }
        }

        // Launch 1 emits a runtime import error on stderr and exits.
        let script1 = "echo \"ModuleNotFoundError: No module named 'mlx'\" >&2; while [ ! -e \(shellQuoted(release1.path)) ]; do sleep 0.01; done; exit 17"
        do {
            _ = try await supervisor.start(
                command: DaemonCommand(executableURL: URL(fileURLWithPath: "/bin/sh"), arguments: ["-c", script1]),
                healthBaseURL: URL(string: "http://127.0.0.1:9")!
            )
            XCTFail("Expected launch 1 to fail")
        } catch {
            XCTAssertTrue(MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(error))
        }

        // Launch 2 relaunches on the same supervisor and exits without stderr.
        let script2 = "while [ ! -e \(shellQuoted(release2.path)) ]; do sleep 0.01; done; exit 23"
        var launch2Error: Error?
        do {
            _ = try await supervisor.start(
                command: DaemonCommand(executableURL: URL(fileURLWithPath: "/bin/sh"), arguments: ["-c", script2]),
                healthBaseURL: URL(string: "http://127.0.0.1:9")!
            )
            XCTFail("Expected launch 2 to fail")
        } catch {
            launch2Error = error
        }

        let secondError = try XCTUnwrap(launch2Error)
        XCTAssertFalse(MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(secondError))
        let report2 = try String(contentsOf: reportURL, encoding: .utf8)
        XCTAssertFalse(report2.contains("ModuleNotFoundError"))

        // Both the live store and a fresh cold-relaunched store retain launch 1's crash log.
        let liveMessages = await logs.snapshot().map(\.message)
        XCTAssertTrue(liveMessages.contains { $0.contains("ModuleNotFoundError: No module named 'mlx'") })

        let coldRelaunched = BoundedLogStore(capacity: 100, persistenceURL: logURL)
        let persistedMessages = await coldRelaunched.snapshot().map(\.message)
        XCTAssertTrue(persistedMessages.contains { $0.contains("ModuleNotFoundError: No module named 'mlx'") })
        XCTAssertGreaterThanOrEqual(
            persistedMessages.filter { $0.hasPrefix("launched ") }.count,
            2
        )
    }
}
