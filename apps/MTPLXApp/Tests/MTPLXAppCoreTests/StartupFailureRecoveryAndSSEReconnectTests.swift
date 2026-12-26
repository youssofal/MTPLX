import Darwin
import Foundation
import XCTest

@testable import MTPLXAppCore

/// Regression tests for:
/// 1. Failed incompatible model load staying visible as `.degraded(reason)` without
///    queued `.stopped`/`.crashed` snapshot clobber, without spurious late health
///    recovery or runtime-import-recheck, and without wedging subsequent model picks.
/// 2. Issue #753 SSE reconnect-storm hardening in `MetricsStreamClient` and tolerant
///    `PrefillState` decoding for partial/older daemon payloads.
final class StartupFailureRecoveryAndSSEReconnectTests: XCTestCase {
    private actor StateRecorder {
        private var states: [MetricsConnectionState] = []
        private var events: [MetricsStreamEvent] = []

        func record(state: MetricsConnectionState) {
            states.append(state)
        }

        func record(event: MetricsStreamEvent) {
            events.append(event)
        }

        var stateSnapshot: [MetricsConnectionState] { states }
        var eventSnapshot: [MetricsStreamEvent] { events }
    }

    private actor SnapshotRecorder {
        private var snapshots: [DaemonSupervisionSnapshot] = []

        func record(_ snapshot: DaemonSupervisionSnapshot) {
            snapshots.append(snapshot)
        }

        var snapshotList: [DaemonSupervisionSnapshot] { snapshots }
    }

    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    private func temporaryDirectory(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock {
            try? FileManager.default.removeItem(at: dir)
        }
        return dir
    }

    private func freeTCPPort() throws -> Int {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .ENOTSUP)
        }
        defer { Darwin.close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(0).bigEndian
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bound == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .ENOTSUP)
        }
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        var actual = sockaddr_in()
        let ok = withUnsafeMutablePointer(to: &actual) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(fd, $0, &len)
            }
        }
        guard ok == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .ENOTSUP)
        }
        return Int(UInt16(bigEndian: actual.sin_port))
    }

    private func makeCompleteModelDir(at root: URL, name: String) throws -> URL {
        let dir = root.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "mtplx_runtime.json"] {
            try Data("{}".utf8).write(to: dir.appendingPathComponent(file))
        }
        try Data([0]).write(to: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    private func writeExecutable(_ source: String, to url: URL) throws {
        try Data(source.utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    }

    /// Creates a fake `mtplx` binary that fails with a real Python traceback +
    /// `ModelCompatibilityError` for any model whose path contains `bad-qwen4`,
    /// fails with `ValueError` for `bad-weights`, and serves `/health` cleanly
    /// for every other model.
    private func makeModelSwitchFixture() throws -> (
        root: URL,
        port: Int,
        environment: [String: String],
        executable: URL,
        goodModelA: URL,
        goodModelB: URL,
        badModelA: URL,
        badModelB: URL
    ) {
        let root = try temporaryDirectory("mtplx-model-switch")
        let bin = root.appendingPathComponent("bin", isDirectory: true)
        let runtime = root.appendingPathComponent("runtime", isDirectory: true)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: runtime, withIntermediateDirectories: true)

        let goodModelA = try makeCompleteModelDir(at: root, name: "good-model-a")
        let goodModelB = try makeCompleteModelDir(at: root, name: "good-model-b")
        let badModelA = try makeCompleteModelDir(at: root, name: "bad-qwen4-finetune")
        let badModelB = try makeCompleteModelDir(at: root, name: "bad-weights-model")

        let serverPy = bin.appendingPathComponent("fake_serve.py")
        try Data("""
        import json
        import os
        import signal
        import sys
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        if "--version" in sys.argv:
            print("mtplx 3.0.1 (3.0.1)")
            sys.exit(0)

        def arg(name, default=None):
            if name in sys.argv:
                idx = sys.argv.index(name)
                if idx + 1 < len(sys.argv):
                    return sys.argv[idx + 1]
            return default

        PORT = int(arg("--port", "0"))
        MODEL = arg("--model", "")
        LAUNCH_ID = arg("--app-launch-id") or os.environ.get("MTPLX_APP_LAUNCH_ID")
        PID = os.getpid()
        PARENT = os.getppid()

        if "bad-qwen4" in MODEL:
            time.sleep(0.08)
            sys.stderr.write("Traceback (most recent call last):\\n")
            sys.stderr.write("  File \\"/pkg/mtplx/backends/registry.py\\", line 1680, in gate\\n")
            sys.stderr.write("    raise ModelCompatibilityError(msg)\\n")
            sys.stderr.write("mtplx.backends.registry.ModelCompatibilityError: Fine-tuned Qwen 4 checkpoint is missing lut4_lm quantization metadata\\n")
            sys.stderr.flush()
            sys.exit(1)

        if "bad-weights" in MODEL:
            time.sleep(0.08)
            sys.stderr.write("Traceback (most recent call last):\\n")
            sys.stderr.write("  File \\"/pkg/mtplx/models/qwen4_exp.py\\", line 5373, in sanitize\\n")
            sys.stderr.write("ValueError: Received 4 LoRA parameters not in model\\n")
            sys.stderr.flush()
            sys.exit(1)

        def guard():
            deadline = time.time() + 120
            while True:
                if os.getppid() != PARENT or time.time() > deadline:
                    os._exit(0)
                time.sleep(0.25)

        threading.Thread(target=guard, daemon=True).start()
        signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
        signal.signal(signal.SIGINT, lambda *_: os._exit(0))

        HEALTH = {
            "ok": True,
            "model": os.path.basename(MODEL),
            "model_path": MODEL,
            "generation_mode": "mtp",
            "load_mtp": True,
            "mtp_enabled": True,
            "depth": 3,
            "profile": {"name": "sustained"},
            "context_window": 4096,
            "max_response_tokens": 1024,
            "active_requests": 0,
            "reasoning_parser": "qwen3",
            "chip": "Apple M5 Max",
            "machine_model": "Mac16,1",
            "unified_memory_bytes": 137438953472,
            "startup": {"launch_id": LAUNCH_ID, "pid": PID, "started_at": 1.0},
            "thermal": {"actual_ramp_verified": True, "profile": "auto"},
        }

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def _json(self, payload):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    return self._json(HEALTH)
                if path == "/v1/mtplx/metrics/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    time.sleep(2)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
        """.utf8).write(to: serverPy)

        let executable = bin.appendingPathComponent("mtplx")
        try writeExecutable(
            "#!/bin/sh\nexec python3 -u '\(serverPy.path)' \"$@\"\n",
            to: executable
        )
        try writeExecutable(
            "#!/bin/sh\necho 'mtplx 3.0.1 (3.0.1)'\n",
            to: runtime.appendingPathComponent("mtplx")
        )
        let environment = [
            "PATH": runtime.path + ":/usr/bin:/bin",
            "HOME": root.path,
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
        ]
        return (
            root,
            try freeTCPPort(),
            environment,
            executable,
            goodModelA,
            goodModelB,
            badModelA,
            badModelB
        )
    }

    @MainActor
    private func makeStore(
        root: URL,
        environment: [String: String],
        configuration: MTPLXAppConfiguration,
        supervisor: DaemonSupervisor = DaemonSupervisor()
    ) -> MTPLXBackendStore {
        let store = MTPLXBackendStore(
            configuration: configuration,
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            commandBuilder: MTPLXCommandBuilder(environment: environment),
            supervisor: supervisor,
            openCodeIntegration: OpenCodeIntegration(
                configURL: root.appendingPathComponent("opencode/opencode.json"),
                desktopSettingsStoreURL: root.appendingPathComponent("opencode/desktop-settings.json")
            ),
            runtimeUpdateService: MTPLXRuntimeUpdateService(
                manifestURL: URL(string: "http://127.0.0.1:1/releases/latest.json")!,
                environment: environment
            ),
            localFanRestorer: { false },
            fanModeSetter: { _, mode, _, _ in
                FanModeResponse(verified: true, currentMode: mode)
            }
        )
        store.runningServerProbePortsOverride = []
        return store
    }

    // MARK: - Task 1: Failed model load visibility & recovery

    func testFailureClassifierDistinguishesRuntimeDeathFromModelErrors() {
        XCTAssertFalse(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed(
                    "daemon exited before /health became ready: ModelCompatibilityError: Fine-tuned Qwen 4 checkpoint is incompatible"
                )
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed(
                    "daemon exited before /health became ready: ValueError: Missing weight keys in state_dict"
                )
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed(
                    "daemon exited before /health became ready: FileNotFoundError: ngram-table.safetensors"
                )
            )
        )
        XCTAssertTrue(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed(
                    "daemon exited before /health became ready: ImportError: dlopen(core.so): Symbol not found"
                )
            )
        )
        XCTAssertTrue(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed(
                    "daemon exited before /health became ready: ModuleNotFoundError: No module named 'mlx'"
                )
            )
        )
        XCTAssertTrue(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed(
                    "daemon exited before /health became ready: dyld[412]: Library not loaded: @rpath/libmlx.dylib"
                )
            )
        )
        XCTAssertTrue(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed(
                    "daemon exited before /health became ready: ImportError: cannot import name 'fast' from 'mlx.core'"
                )
            )
        )
    }

    func testHumanizedStartFailureExtractsConciseErrorFromTracebackTail() {
        let tracebackDetail = """
        daemon exited before /health became ready: launched /bin/mtplx serve | Traceback (most recent call last): |   File "/pkg/mtplx/backends/registry.py", line 1680, in gate | mtplx.backends.registry.ModelCompatibilityError: Unsupported fine-tune quant format | daemon exited with status 1
        """
        XCTAssertEqual(
            MTPLXBackendStore.humanizedStartFailure(
                DaemonSupervisorError.launchFailed(tracebackDetail),
                port: 8000
            ),
            "ModelCompatibilityError: Unsupported fine-tune quant format"
        )

        let errorLineDetail = "daemon exited before /health became ready: launched /bin/mtplx | error: Model '/tmp/qwen4' is incompatible with this engine | daemon exited with status 1"
        XCTAssertEqual(
            MTPLXBackendStore.humanizedStartFailure(
                DaemonSupervisorError.launchFailed(errorLineDetail),
                port: 8000
            ),
            "Model '/tmp/qwen4' is incompatible with this engine"
        )

        XCTAssertEqual(
            MTPLXBackendStore.humanizedStartFailure(
                ModelSwitchError.startupFailed("ValueError: Unexpected LoRA adapter keys"),
                port: 8000
            ),
            "ValueError: Unexpected LoRA adapter keys"
        )
    }

    func testShouldScheduleLateHealthRecoveryRequiresLiveProcessAndTimeout() {
        XCTAssertFalse(
            MTPLXBackendStore.shouldScheduleLateHealthRecovery(
                for: DaemonSupervisorError.launchFailed("daemon exited before /health became ready"),
                isProcessRunning: false
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.shouldScheduleLateHealthRecovery(
                for: DaemonSupervisorError.launchFailed("daemon exited before /health became ready"),
                isProcessRunning: true
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.shouldScheduleLateHealthRecovery(
                for: DaemonSupervisorError.healthTimeout,
                isProcessRunning: false
            )
        )
        XCTAssertTrue(
            MTPLXBackendStore.shouldScheduleLateHealthRecovery(
                for: DaemonSupervisorError.healthTimeout,
                isProcessRunning: true
            )
        )
        XCTAssertTrue(
            MTPLXBackendStore.shouldScheduleLateHealthRecovery(
                for: DaemonSupervisorError.fanRampTimeout,
                isProcessRunning: true
            )
        )
    }

    func testSupervisorPreservesCrashedStateInsteadOfEmittingStoppedOnStartupExit() async throws {
        let fixture = try makeModelSwitchFixture()
        let supervisor = DaemonSupervisor()
        let recorder = SnapshotRecorder()
        supervisor.setStatusObserver { snapshot in
            Task { await recorder.record(snapshot) }
        }

        do {
            _ = try await supervisor.start(
                command: DaemonCommand(
                    executableURL: fixture.executable,
                    arguments: ["serve", "--port", String(fixture.port), "--model", fixture.badModelA.path]
                ),
                healthBaseURL: URL(string: "http://127.0.0.1:\(fixture.port)")!,
                probeHealth: true,
                timeoutSeconds: 5
            )
            XCTFail("Expected incompatible model launch to fail")
        } catch DaemonSupervisorError.launchFailed(let detail) {
            XCTAssertTrue(detail.contains("ModelCompatibilityError"), detail)
        }

        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(supervisor.supervisionSnapshot().state, .crashed(1))
        let launchStates = await recorder.snapshotList
            .filter { $0.lifecycleEpoch > 0 }
            .map(\.state)
        XCTAssertEqual(launchStates.last, .crashed(1), "\(launchStates)")
        XCTAssertFalse(
            launchStates.contains(.stopped),
            "Non-zero startup exit must not broadcast a misleading .stopped snapshot: \(launchStates)"
        )
        XCTAssertFalse(
            launchStates.contains(.stopping),
            "Non-zero startup exit must not broadcast .stopping after the child already crashed: \(launchStates)"
        )
    }

    /// The engine's last line, the reason it gives up, can come out of the pipe
    /// after the process is gone. Here a child of the engine writes it 0.4 s later.
    func testTheReasonOfAFailedStartIsKeptWhenItArrivesAfterTheExit() async throws {
        let fixture = try makeModelSwitchFixture()
        let engine = fixture.root.appendingPathComponent("late-words")
        try """
        #!/bin/sh
        sleep 0.3
        (sleep 0.4; echo "ValueError: the reason comes last" >&2) &
        exit 1
        """.write(to: engine, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: engine.path)

        do {
            _ = try await DaemonSupervisor().start(
                command: DaemonCommand(executableURL: engine, arguments: ["serve"]),
                healthBaseURL: URL(string: "http://127.0.0.1:\(fixture.port)")!,
                probeHealth: true,
                timeoutSeconds: 5
            )
            XCTFail("an engine that exits cannot start")
        } catch DaemonSupervisorError.launchFailed(let detail) {
            XCTAssertTrue(detail.contains("the reason comes last"), detail)
            XCTAssertTrue(detail.hasSuffix("daemon exited with status 1"), detail)
        }
    }

    @MainActor
    func testIncompatibleModelLoadStaysDegradedAndNextValidModelRecoversWithoutRestart() async throws {
        let fixture = try makeModelSwitchFixture()
        let baseConfig = MTPLXAppConfiguration(
            executablePath: fixture.executable.path,
            model: fixture.goodModelA.path,
            port: fixture.port,
            fanMode: MTPLXFanMode.default.rawValue,
            lastLaunchTarget: LaunchTarget.chat.rawValue,
            onboardingCompletedAt: Date()
        )
        let store = makeStore(
            root: fixture.root,
            environment: fixture.environment,
            configuration: baseConfig
        )
        addTeardownBlock { @MainActor in await store.stopDaemon() }

        // 1. Start with a valid model.
        await store.startDaemon(target: .chat)
        XCTAssertEqual(store.daemonState, .running)
        XCTAssertNil(store.visibleStartupFailureMessage)

        // 2. Switch to an incompatible fine-tuned Qwen 4 checkpoint.
        var badConfigA = store.configuration
        badConfigA.model = fixture.badModelA.path
        do {
            try await store.applyConfiguration(badConfigA, restartIfRunning: true)
            XCTFail("Switching to an incompatible checkpoint must throw")
        } catch {
            let formatted = MTPLXBackendStore.humanizedStartFailure(error, port: fixture.port)
            XCTAssertEqual(
                formatted,
                "ModelCompatibilityError: Fine-tuned Qwen 4 checkpoint is missing lut4_lm quantization metadata"
            )
        }

        // Let every queued MainActor observer Task drain to prove no async snapshot clobbers state.
        try await Task.sleep(nanoseconds: 200_000_000)

        let expectedFailureA = "ModelCompatibilityError: Fine-tuned Qwen 4 checkpoint is missing lut4_lm quantization metadata"
        XCTAssertEqual(store.daemonState, .degraded(expectedFailureA))
        XCTAssertEqual(store.startupPhase, .failed(expectedFailureA))
        XCTAssertEqual(store.lastStartupFailureMessage, expectedFailureA)
        XCTAssertEqual(store.visibleStartupFailureMessage, expectedFailureA)
        XCTAssertEqual(store.failureBannerText, "Model failed to start: \(expectedFailureA)")
        XCTAssertFalse(
            store.hasActiveLateHealthRecoveryForTesting,
            "Dead process must never schedule late health recovery"
        )
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: MTPLXRuntimeBootstrapper.importRecheckRequestURL(environment: fixture.environment).path
            ),
            "Incompatible model exit must not trigger a runtime-import-recheck rebuild marker"
        )

        // Dismissing the banner hides the banner without losing failure recovery tracking.
        store.dismissStartupFailureBanner()
        XCTAssertNil(store.visibleStartupFailureMessage)
        XCTAssertEqual(store.lastStartupFailureMessage, expectedFailureA)

        // 3. Picking a SECOND incompatible model must run startDaemon AND throw typed ModelSwitchError
        // carrying the exact new failure reason instead of returning silently.
        var badConfigB = store.configuration
        badConfigB.model = fixture.badModelB.path
        do {
            try await store.applyConfiguration(badConfigB, restartIfRunning: true)
            XCTFail("Second failing model pick on recovery branch must throw ModelSwitchError")
        } catch let switchError as ModelSwitchError {
            XCTAssertEqual(
                switchError,
                .startupFailed("ValueError: Received 4 LoRA parameters not in model")
            )
        }
        try await Task.sleep(nanoseconds: 200_000_000)
        XCTAssertEqual(
            store.visibleStartupFailureMessage,
            "ValueError: Received 4 LoRA parameters not in model",
            "New failure must un-dismiss and update the startup failure banner"
        )

        // 4. Picking a valid model now recovers cleanly and starts the daemon (not a silent no-op).
        var goodConfigB = store.configuration
        goodConfigB.model = fixture.goodModelB.path
        try await store.applyConfiguration(goodConfigB, restartIfRunning: true)

        XCTAssertEqual(store.daemonState, .running)
        XCTAssertEqual(store.startupPhase, .ready)
        XCTAssertNil(store.lastStartupFailureMessage)
        XCTAssertNil(store.visibleStartupFailureMessage)
        XCTAssertEqual(store.health?.modelPath, fixture.goodModelB.path)

        // 5. This one did start: when it is gone later, the banner says that and nothing about a start.
        store.setDaemonStateForTesting(.degraded("MTPLX crashed and is no longer running."))
        XCTAssertEqual(store.failureBannerText, "MTPLX crashed and is no longer running.")
    }

    @MainActor
    func testApplyConfigurationRecoversEvenFromCrashedState() async throws {
        let fixture = try makeModelSwitchFixture()
        let config = MTPLXAppConfiguration(
            executablePath: fixture.executable.path,
            model: fixture.goodModelA.path,
            port: fixture.port,
            fanMode: MTPLXFanMode.default.rawValue,
            lastLaunchTarget: LaunchTarget.chat.rawValue,
            onboardingCompletedAt: Date()
        )
        let store = makeStore(
            root: fixture.root,
            environment: fixture.environment,
            configuration: config
        )
        addTeardownBlock { @MainActor in await store.stopDaemon() }

        store.setDaemonStateForTesting(.crashed(1))

        var next = store.configuration
        next.model = fixture.goodModelB.path
        try await store.applyConfiguration(next, restartIfRunning: true)

        XCTAssertEqual(store.daemonState, .running)
        XCTAssertEqual(store.health?.modelPath, fixture.goodModelB.path)
    }

    // MARK: - Task 2: Issue #753 SSE reconnect-storm hardening & PrefillState tolerance

    func testMetricsStreamExponentialBackoffSchedule() {
        XCTAssertEqual(MetricsStreamClient.reconnectDelaySeconds(forAttempt: 1), 2)
        XCTAssertEqual(MetricsStreamClient.reconnectDelaySeconds(forAttempt: 2), 4)
        XCTAssertEqual(MetricsStreamClient.reconnectDelaySeconds(forAttempt: 3), 8)
        XCTAssertEqual(MetricsStreamClient.reconnectDelaySeconds(forAttempt: 4), 16)
        XCTAssertEqual(MetricsStreamClient.reconnectDelaySeconds(forAttempt: 5), 30)
        XCTAssertEqual(MetricsStreamClient.reconnectDelaySeconds(forAttempt: 9), 30)
    }

    func testMetricsStreamDecodeFailureKeepsBackoffAndNeverEmitsOpenBeforeFirstValidFrame() async throws {
        let root = try temporaryDirectory("mtplx-sse-backoff")
        let port = try freeTCPPort()
        let serverPy = root.appendingPathComponent("sse_server.py")
        // First 3 connections return HTTP 200 with undecodable snapshot JSON;
        // the 4th returns a valid progress SSE frame and stays open briefly.
        try Data("""
        import json
        import os
        import sys
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        PORT = \(port)
        PARENT = os.getppid()
        LOCK = threading.Lock()
        HITS = 0

        def guard():
            deadline = time.time() + 30
            while True:
                if os.getppid() != PARENT or time.time() > deadline:
                    os._exit(0)
                time.sleep(0.2)

        threading.Thread(target=guard, daemon=True).start()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_GET(self):
                global HITS
                with LOCK:
                    HITS += 1
                    hit = HITS
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if hit <= 3:
                    # HTTP 200 followed by malformed snapshot JSON triggers decode error.
                    self.wfile.write(b"event: snapshot\\ndata: {\\"broken\\": true}\\n\\n")
                    self.wfile.flush()
                    return
                payload = json.dumps({"kind": "progress", "request_id": "req-ok"})
                self.wfile.write(("event: progress\\ndata: " + payload + "\\n\\n").encode("utf-8"))
                self.wfile.flush()
                time.sleep(2)

        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
        """.utf8).write(to: serverPy)

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = ["-u", serverPy.path]
        try process.run()
        addTeardownBlock {
            if process.isRunning { process.terminate() }
        }

        // Wait until the local server is listening.
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let listenDeadline = Date().addingTimeInterval(5)
        while Date() < listenDeadline {
            let sock = socket(AF_INET, SOCK_STREAM, 0)
            if sock >= 0 {
                var addr = sockaddr_in()
                addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
                addr.sin_family = sa_family_t(AF_INET)
                addr.sin_port = in_port_t(port).bigEndian
                addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
                let connected = withUnsafePointer(to: &addr) {
                    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                        Darwin.connect(sock, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                    }
                }
                Darwin.close(sock)
                if connected == 0 { break }
            }
            try await Task.sleep(nanoseconds: 25_000_000)
        }

        let recorder = StateRecorder()
        let firstValidEvent = expectation(description: "first valid SSE event decoded")
        let client = MetricsStreamClient(
            apiClient: MTPLXAPIClient(baseURL: baseURL),
            reconnectDelayNanoseconds: { _ in 30_000_000 }
        )
        let streamTask = Task {
            await client.connect(
                snapshotIntervalMs: 500,
                onState: { state in
                    await recorder.record(state: state)
                },
                onEvent: { event in
                    await recorder.record(event: event)
                    if case .progress(let payload) = event,
                       payload.values["request_id"]?.stringValue == "req-ok"
                    {
                        firstValidEvent.fulfill()
                    }
                }
            )
        }
        defer { streamTask.cancel() }

        await fulfillment(of: [firstValidEvent], timeout: 5)
        streamTask.cancel()

        let states = await recorder.stateSnapshot
        // The first 3 failed decodes must climb monotonically (1, 2, 3) with NO `.open` before them.
        guard let firstOpenIndex = states.firstIndex(of: .open) else {
            return XCTFail("Expected .open after valid frame decoded: \(states)")
        }
        let statesBeforeOpen = Array(states[..<firstOpenIndex])
        XCTAssertEqual(
            statesBeforeOpen,
            [.connecting, .reconnecting(1), .reconnecting(2), .reconnecting(3)],
            "HTTP 200 with undecodable SSE payload must never emit .open or reset attempt to 0"
        )
    }

    func testPrefillStateDecodesGracefullyWhenPhaseOrTokensTotalAreOmitted() throws {
        let empty = try JSONDecoder().decode(PrefillState.self, from: Data("{}".utf8))
        XCTAssertEqual(empty.phase, "running")
        XCTAssertEqual(empty.tokensTotal, 0)
        XCTAssertNil(empty.tokensDone)

        let partial = try JSONDecoder().decode(
            PrefillState.self,
            from: Data(#"{"tokens_done": 512, "live_prefill_tok_s": 420.5}"#.utf8)
        )
        XCTAssertEqual(partial.phase, "running")
        XCTAssertEqual(partial.tokensTotal, 0)
        XCTAssertEqual(partial.tokensDone, 512)
        XCTAssertEqual(partial.livePrefillTokS, 420.5)

        let nulls = try JSONDecoder().decode(
            PrefillState.self,
            from: Data(#"{"phase": null, "tokens_total": null, "tokens_done": 128}"#.utf8)
        )
        XCTAssertEqual(nulls.phase, "running")
        XCTAssertEqual(nulls.tokensTotal, 0)
        XCTAssertEqual(nulls.tokensDone, 128)

        let snapshotJSON = """
        {
          "ts": 100.0,
          "model_id": "test-model",
          "profile": {"name": "sustained"},
          "context_window": 4096,
          "active_requests": 1,
          "lifetime": {
            "started_at_s": 1.0,
            "uptime_s": 10.0,
            "prompt_tokens_total": 10,
            "completion_tokens_total": 20,
            "cached_tokens_total": 5,
            "tokens_total": 30,
            "requests_total": 1,
            "cancelled_total": 0
          },
          "rolling": {
            "window_s": 300.0,
            "count": 1,
            "min": 55.0,
            "max": 55.0,
            "mean": 55.0,
            "p50": 55.0,
            "p95": 55.0,
            "history": [],
            "live_history": [],
            "sticky_all_time_max": 55.0
          },
          "recent": [],
          "in_flight": [
            {
              "request_id": "req-partial-prefill",
              "started_s": 99.0,
              "age_s": 1.0,
              "prompt_preview": "hello",
              "last_progress": {},
              "prefill_state": {"tokens_done": 2048},
              "cancelled": false
            }
          ],
          "sessions": {"sessions": [], "count": 0},
          "session_bank": {"prefixes": []},
          "mem": {"ok": true},
          "settings": {},
          "machine": {"chip": "Apple M5 Max", "machine_model": "Mac16,1", "unified_memory_bytes": 137438953472},
          "uptime_s": 10.0
        }
        """
        let snapshot = try JSONDecoder().decode(DashboardSnapshot.self, from: Data(snapshotJSON.utf8))
        let prefill = try XCTUnwrap(snapshot.inFlight.first?.prefillState)
        XCTAssertEqual(prefill.phase, "running")
        XCTAssertEqual(prefill.tokensTotal, 0)
        XCTAssertEqual(prefill.tokensDone, 2048)
    }

    func testHumanizedStartFailurePrefersSpecificCompatibilityReasonOverGenericHeading() {
        let customCodeDetail = """
        daemon exited before /health became ready: error: model cannot run with MTPLX | \
        reason: This model requires custom model code (auto_map) that MTPLX cannot load safely. | \
        try: mtplx inspect MODEL | daemon exited with status 1
        """
        XCTAssertEqual(
            MTPLXBackendStore.humanizedStartFailure(
                DaemonSupervisorError.launchFailed(customCodeDetail),
                port: 8399
            ),
            "This model requires custom model code (auto_map) that MTPLX cannot load safely."
        )

        let missingMTPDetail = """
        daemon exited before /health became ready: error: model cannot run with MTPLX | \
        reason: This model's config advertises MTP, but MTPLX did not find runnable MTP weights in the folder. | \
        mtp: exists=false, tensors=0, gate=false | daemon exited with status 1
        """
        XCTAssertEqual(
            MTPLXBackendStore.humanizedStartFailure(
                DaemonSupervisorError.launchFailed(missingMTPDetail),
                port: 8399
            ),
            "This model's config advertises MTP, but MTPLX did not find runnable MTP weights in the folder."
        )
    }
}
