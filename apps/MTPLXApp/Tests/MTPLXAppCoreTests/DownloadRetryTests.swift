import XCTest

@testable import MTPLXAppCore

/// A dropped connection is the CLI's to retry, not the user's. `mtplx pull
/// --progress-json` now announces each automatic retry (`"event":
/// "retrying"`) and only reports a failure once its retries are spent. The
/// app must show the wait as a status of a download that is still running,
/// and keep the failure state for the real end. Before this, one read
/// timeout ended the transfer and the user pressed Resume every few minutes.
final class DownloadRetryTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    private func temporaryDirectory() -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-download-retry-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeCLI(body: String) throws -> URL {
        let url = temporaryDirectory().appendingPathComponent("mtplx")
        try "#!/bin/sh\n\(body)\n".write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }

    private func downloader(cli: URL, home: URL) -> ModelDownloader {
        ModelDownloader(
            processEnvironment: [
                "HOME": home.path,
                "PATH": cli.deletingLastPathComponent().path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            ],
            executableOverride: cli
        )
    }

    private func events(_ line: String, state: DownloadProgressJSONState, now: Date = Date()) -> [DownloadEvent] {
        ModelDownloader.events(
            fromProgressJSONLine: line,
            destination: URL(fileURLWithPath: "/nonexistent/model"),
            fallbackTotalBytes: 1000,
            state: state,
            now: now
        )
    }

    // MARK: NDJSON

    func testRetryingEventIsAStatusNotAnEnd() throws {
        let state = DownloadProgressJSONState(displayBaseBytes: 0)
        let now = Date(timeIntervalSince1970: 1_000)
        // The exact shape `mtplx/hf_loader.py` emits.
        let line = #"""
        {"event": "retrying", "repo_id": "Org/Repo", "path": "/m/Org--Repo", "phase": "download", "file": "model-00003-of-00012.safetensors", "attempt": 2, "max_attempts": 8, "byte_offset": 1048576, "http_status": 503, "reason": "HTTP 503", "next_delay_s": 4.25, "stalled_s": 61.2, "elapsed_s": 300.0}
        """#

        let parsed = events(line, state: state, now: now)

        XCTAssertEqual(parsed.count, 1)
        guard case .retrying(let retry)? = parsed.first else {
            return XCTFail("expected a retrying event, got \(parsed)")
        }
        XCTAssertEqual(retry.attempt, 2)
        XCTAssertEqual(retry.maxAttempts, 8)
        XCTAssertEqual(retry.resumesAt, now.addingTimeInterval(4.25))
        XCTAssertFalse(state.sawTerminalEvent, "a retry must never end the stream")
        XCTAssertEqual(state.retriesSeen, 2)
    }

    func testRetryStatusCountsDownThenReconnects() {
        let start = Date(timeIntervalSince1970: 0)
        let retry = DownloadRetry(attempt: 3, maxAttempts: 8, resumesAt: start.addingTimeInterval(4.25))

        XCTAssertEqual(retry.secondsRemaining(at: start), 5)
        XCTAssertEqual(
            retry.statusLine(at: start),
            "Connection dropped. Trying again in 5s (retry 3 of 8)."
        )
        XCTAssertEqual(retry.secondsRemaining(at: start.addingTimeInterval(4)), 1)
        // Once the wait is over the CLI is reconnecting; never a negative count.
        XCTAssertEqual(retry.secondsRemaining(at: start.addingTimeInterval(60)), 0)
        XCTAssertEqual(retry.statusLine(at: start.addingTimeInterval(60)), "Reconnecting (retry 3 of 8)…")
        XCTAssertEqual(retry.reconnectingLine, "Reconnecting (retry 3 of 8)…")
        // A CLI that under-reports the budget never prints "retry 9 of 8".
        XCTAssertEqual(DownloadRetry(attempt: 9, maxAttempts: 8, resumesAt: start).maxAttempts, 9)
    }

    func testFailureAfterRetriesSaysTheRetriesWereSpent() {
        let state = DownloadProgressJSONState(displayBaseBytes: 0)
        for attempt in 1...8 {
            _ = events(#"{"event":"retrying","attempt":\#(attempt),"max_attempts":8,"next_delay_s":1}"#, state: state)
        }

        let parsed = events(
            #"{"event":"failed","error":"pull_failed","message":"Read timed out while downloading model-00003-of-00012.safetensors"}"#,
            state: state
        )

        guard case .failed(_, let text)? = parsed.first else {
            return XCTFail("expected a failure, got \(parsed)")
        }
        XCTAssertEqual(
            text,
            "Read timed out while downloading model-00003-of-00012.safetensors (automatic retries used: 8)"
        )
        XCTAssertTrue(state.sawTerminalEvent)
    }

    func testFailureWithNoRetriesIsLeftAsTheCLIWroteIt() {
        // A permanent error (a gated repo, a full disk) is never retried.
        let state = DownloadProgressJSONState(displayBaseBytes: 0)
        let parsed = events(#"{"event":"failed","message":"This repo is gated."}"#, state: state)
        guard case .failed(_, let text)? = parsed.first else {
            return XCTFail("expected a failure, got \(parsed)")
        }
        XCTAssertEqual(text, "This repo is gated.")
    }

    func testFailureTextIsScrubbedOfSignedAddressesAndCredentials() {
        // Joined at run time so the repository secret sweep never meets a token-shaped literal.
        let bearerToken = "hf_" + "abcdefghijklmnopqrstuvwxyz012345"
        let queryToken = "hf_" + "ZYXWVUTSRQPONMLKJIHGFEDCBA987654"
        let raw = """
        Traceback (most recent call last):
        httpx.ReadTimeout: GET https://cdn-lfs.example.co/repos/ab/cd/model.safetensors?X-Amz-Signature=deadbeef&X-Amz-Credential=AKIA123 timed out
        Authorization: Bearer \(bearerToken)
        token=\(queryToken) https://user:secret@mirror.example/x
        """

        let scrubbed = ModelDownloader.scrubbedFailureText(raw)

        XCTAssertTrue(scrubbed.contains("https://cdn-lfs.example.co/repos/ab/cd/model.safetensors timed out"), scrubbed)
        for secret in ["X-Amz-Signature", "deadbeef", "AKIA123", "hf_abcdefghij", "hf_ZYXWVUTS", "user:secret"] {
            XCTAssertFalse(scrubbed.contains(secret), "\(secret) survived: \(scrubbed)")
        }
        XCTAssertTrue(scrubbed.contains("Bearer <redacted>"), scrubbed)
        XCTAssertTrue(scrubbed.contains("https://<redacted>@mirror.example/x"), scrubbed)
        // Plain text is left alone.
        XCTAssertEqual(ModelDownloader.scrubbedFailureText("  Not enough free disk space.\n"), "Not enough free disk space.")
    }

    // MARK: Stream, end to end

    func testStreamYieldsRetriesAndStillCompletes() async throws {
        let home = temporaryDirectory()
        let cli = try makeCLI(body: """
        echo '{"event":"resolving","repo_id":"Org/Repo"}'
        echo '{"event":"start","total_bytes":1000}'
        echo '{"event":"progress","downloaded_bytes":300,"total_bytes":1000,"rate_bps":250000}'
        echo '{"event":"retrying","attempt":1,"max_attempts":8,"next_delay_s":0.05,"reason":"ReadTimeout","phase":"download","file":"model.safetensors","byte_offset":300,"http_status":null}'
        echo '{"event":"retrying","attempt":2,"max_attempts":8,"next_delay_s":0.05,"reason":"HTTP 503","phase":"download","file":"model.safetensors","byte_offset":300,"http_status":503}'
        echo '{"event":"resume","total_bytes":1000}'
        echo '{"event":"progress","downloaded_bytes":1000,"total_bytes":1000,"rate_bps":250000}'
        echo '{"event":"complete","size_bytes":1000,"total_bytes":1000}'
        exit 0
        """)

        var retries: [DownloadRetry] = []
        var failures: [String] = []
        var completed = 0
        for await event in downloader(cli: cli, home: home).stream(
            repo: "Org/Repo",
            totalBytes: 1000,
            cacheRoot: home.appendingPathComponent("models")
        ) {
            switch event {
            case .retrying(let retry): retries.append(retry)
            case .failed(_, let text): failures.append(text)
            case .complete: completed += 1
            default: break
            }
        }

        XCTAssertEqual(retries.map(\.attempt), [1, 2])
        XCTAssertEqual(retries.map(\.maxAttempts), [8, 8])
        XCTAssertEqual(failures, [], "a retried transfer that finishes never reports a failure")
        XCTAssertEqual(completed, 1)
    }

    func testAPastedLinkAndItsRepoIDShareOneFolder() {
        // The CLI folds a Hugging Face link to `org/name` and downloads into
        // that folder; the folder the app watches must be the same one.
        let root = URL(fileURLWithPath: "/models")
        let downloader = ModelDownloader(modelCacheRoot: root)
        XCTAssertEqual(
            downloader.cachedModelPath(for: "https://huggingface.co/Foo/Bar-7B/tree/main").path,
            "/models/Foo--Bar-7B"
        )
        XCTAssertEqual(downloader.cachedModelPath(for: "Foo/Bar-7B").path, "/models/Foo--Bar-7B")
        XCTAssertEqual(
            OnboardingFeatureState(pick: .other(hfRepo: " https://huggingface.co/Foo/Bar-7B ")).resolvedRepoID,
            "Foo/Bar-7B"
        )
    }

    // MARK: Consumers

    @MainActor
    func testAppDownloadStaysRunningThroughARetry() async throws {
        let root = temporaryDirectory()
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/NewModel"),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: ModelDownloader(modelCacheRoot: root)
        )
        let request = PendingModelDownload(
            repoID: "Example/NewModel",
            displayName: "New Model",
            shortName: "New Model",
            target: .chat,
            launchAction: .start,
            totalBytes: 1000,
            destinationPath: root.appendingPathComponent("Example--NewModel").path
        )
        await backend.handleModelDownloadEvent(
            .progress(bytesOnDisk: 300, totalBytes: 1000, smoothedBytesPerSecond: 250_000, etaSeconds: 3),
            request: request
        )
        let retry = DownloadRetry(attempt: 1, maxAttempts: 8, resumesAt: Date().addingTimeInterval(4))

        await backend.handleModelDownloadEvent(.retrying(retry), request: request)

        XCTAssertNil(backend.modelDownloadFailure, "a retry is not a failure: no Resume to press")
        let waiting = try XCTUnwrap(backend.modelDownloadProgress)
        XCTAssertEqual(waiting.retry, retry)
        XCTAssertEqual(waiting.bytesOnDisk, 300, "the bytes already fetched stay on the bar")
        XCTAssertEqual(waiting.bytesPerSecond, 0)
        XCTAssertNil(waiting.etaSeconds)
        XCTAssertEqual(waiting.stalledSeconds, 0, "a scheduled wait is not a stall warning")
        XCTAssertFalse(waiting.isComplete)

        // The transfer picks up again: the wait is gone.
        await backend.handleModelDownloadEvent(
            .progress(bytesOnDisk: 600, totalBytes: 1000, smoothedBytesPerSecond: 250_000, etaSeconds: 2),
            request: request
        )
        XCTAssertNil(backend.modelDownloadProgress?.retry)
        XCTAssertNil(backend.modelDownloadFailure)

        // A retry that arrives before any progress still has a bar to sit on.
        let fresh = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/NewModel"),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings-2.json")),
            modelDownloader: ModelDownloader(modelCacheRoot: root)
        )
        await fresh.handleModelDownloadEvent(.retrying(retry), request: request)
        XCTAssertEqual(fresh.modelDownloadProgress?.retry, retry)
        XCTAssertEqual(fresh.modelDownloadProgress?.totalBytes, 1000)
    }

    @MainActor
    func testOnboardingDownloadStaysRunningThroughARetry() async throws {
        let home = temporaryDirectory()
        // The CLI announces a retry and is then still at work.
        let cli = try makeCLI(body: """
        echo '{"event":"start","total_bytes":1000}'
        echo '{"event":"progress","downloaded_bytes":300,"total_bytes":1000,"rate_bps":250000}'
        echo '{"event":"retrying","attempt":1,"max_attempts":8,"next_delay_s":30,"reason":"ReadTimeout"}'
        exec /bin/sleep 30
        """)
        let orchestrator = OnboardingOrchestrator(
            modelDownloader: downloader(cli: cli, home: home),
            modelLibrary: ModelLibrary(primaryDirectory: home.appendingPathComponent("models").path),
            initialState: OnboardingFeatureState(step: .download, pick: .other(hfRepo: "Org/Repo"))
        )

        orchestrator.startDownload()
        let deadline = ContinuousClock.now + .seconds(20)
        while orchestrator.downloadProgress?.retry == nil, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }

        let waiting = try XCTUnwrap(orchestrator.downloadProgress)
        XCTAssertEqual(waiting.retry?.attempt, 1)
        XCTAssertEqual(waiting.retry?.maxAttempts, 8)
        XCTAssertTrue(orchestrator.isDownloading, "the step keeps its Stop button, not Retry")
        XCTAssertNil(orchestrator.downloadFailure)
        XCTAssertEqual(orchestrator.state.step, .download)

        orchestrator.cancelDownload()
    }
}
