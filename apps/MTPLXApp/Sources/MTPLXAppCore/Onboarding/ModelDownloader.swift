import Foundation

// MARK: - DownloadEvent
//
// One frame of progress emitted to the consumer (orchestrator → view).
// `progress` events fire every 500 ms while the subprocess is alive
// and the destination directory has changed size; `complete` /
// `failed` / `cancelled` are terminal.

public enum DownloadEvent: Sendable {
    /// The first event - emitted as soon as the subprocess is alive.
    /// Carries the on-disk destination path so the view can show
    /// "Downloading into ~/.mtplx/models/Foo--Bar".
    case started(path: String)
    case status(message: String, bytesOnDisk: Int64?, totalBytes: Int64?, path: String?)
    /// Periodic progress sample. `smoothedBytesPerSecond` is a 3-sample
    /// EMA so the displayed MB/s isn't jittery; `etaSeconds` is `nil`
    /// when either the total is unknown or smoothing is still cold.
    case progress(
        bytesOnDisk: Int64,
        totalBytes: Int64?,
        smoothedBytesPerSecond: Double,
        etaSeconds: Double?
    )
    /// No bytes have landed for the past `seconds` while the process
    /// is still alive - likely Hugging Face rate-limiting or network
    /// glitch. The view shows an amber warning but does NOT cancel.
    case stalled(seconds: Int)
    /// A transient failure (a dropped connection, a busy server) that the
    /// CLI is already retrying on its own. Never terminal: the transfer is
    /// still running and resumes from the bytes it has.
    case retrying(DownloadRetry)
    /// Subprocess exited cleanly. Final byte count from one last
    /// directory scan.
    case complete(bytesOnDisk: Int64, path: String)
    /// Subprocess exited non-zero or the process couldn't be launched.
    /// `stderrTail` is the last ~2 KB of stderr for the inline banner.
    case failed(exitCode: Int32?, stderrTail: String)
    /// Consumer explicitly cancelled the stream. Partial bytes remain
    /// on disk for resume.
    case cancelled
}

/// One automatic retry of a transfer, as the CLI announced it
/// (`"event": "retrying"`).
public struct DownloadRetry: Equatable, Sendable {
    /// Which automatic retry this is, counted from 1.
    public let attempt: Int
    /// How many the CLI makes before it reports a failure.
    public let maxAttempts: Int
    /// When the CLI tries again, so a view can count down between events.
    public let resumesAt: Date

    public init(attempt: Int, maxAttempts: Int, resumesAt: Date) {
        self.attempt = attempt
        self.maxAttempts = max(maxAttempts, attempt)
        self.resumesAt = resumesAt
    }

    /// Whole seconds left before the retry, never negative.
    public func secondsRemaining(at now: Date = Date()) -> Int {
        max(0, Int(resumesAt.timeIntervalSince(now).rounded(.up)))
    }

    /// The one line a view shows while the CLI waits and tries again: a
    /// countdown while the wait lasts, then the reconnect.
    public func statusLine(at now: Date = Date()) -> String {
        let seconds = secondsRemaining(at: now)
        if seconds > 0 {
            return tr("Connection dropped. Trying again in %llds (retry %lld of %lld).", seconds, attempt, maxAttempts)
        }
        return reconnectingLine
    }

    /// The same fact without a countdown, for a line that is not redrawn
    /// every second.
    public var reconnectingLine: String {
        tr("Reconnecting (retry %lld of %lld)…", attempt, maxAttempts)
    }
}

public struct CachedModelRemovalResult: Codable, Equatable, Sendable {
    public let repoID: String
    public let path: String
    public let removed: Bool
    public let sizeBytesRemoved: Int64

    enum CodingKeys: String, CodingKey {
        case repoID = "repo_id"
        case path
        case removed
        case sizeBytesRemoved = "size_bytes_removed"
    }
}

// MARK: - ModelDownloader
//
// Shells out to `mtplx pull <repo> --progress-json` and consumes the
// structured NDJSON stream. Directory polling remains as a fallback so
// older launchers still show honest movement, including hidden HF
// staging files.

public struct ModelDownloader: Sendable {
    private static let structuredStalledThresholdSeconds = 30

    public init(
        processEnvironment: [String: String] = ProcessInfo.processInfo.environment,
        modelCacheRoot: URL? = nil,
        pollInterval: TimeInterval = 0.5,
        stalledThreshold: TimeInterval = 30,
        executableOverride: URL? = nil
    ) {
        self.processEnvironment = processEnvironment
        self.modelCacheRoot = modelCacheRoot
        self.pollInterval = pollInterval
        self.stalledThreshold = stalledThreshold
        self.executableOverride = executableOverride
    }

    private let processEnvironment: [String: String]
    private let modelCacheRoot: URL?
    private let pollInterval: TimeInterval
    private let stalledThreshold: TimeInterval
    private let executableOverride: URL?
    /// Test seam invoked at the top of `stream`'s build closure, on the
    /// thread that builds the stream. The closure runs synchronously and
    /// does blocking work (runtime resolution, directory walks, spawning
    /// the CLI), so callers must build the stream off the main actor;
    /// this lets a test prove they do. Production leaves it nil.
    var streamBuildObserver: (@Sendable () -> Void)?

    // MARK: Public surface

    /// Streams a download of `repo` and yields `DownloadEvent`s.
    /// Cancelling the consumer task tears down the subprocess and
    /// fires a `.cancelled` event. Partial bytes survive on disk so
    /// a subsequent run resumes via `huggingface_hub`'s native Range
    /// support.
    /// Build the CLI invocation for a stream. Updates go through
    /// `models --update`, which pins to the published revision and handles
    /// legacy cache layouts; a plain `pull` reuses "fresh-looking" caches
    /// and silently no-ops on exactly the packs an update targets.
    static func normalizedRepairFiles(_ repairFiles: [String]) -> [String] {
        var unique = Set<String>()
        for raw in repairFiles {
            var trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            while trimmed.hasPrefix("./") {
                trimmed.removeFirst(2)
            }
            guard !trimmed.isEmpty, !trimmed.hasPrefix("/") else { continue }
            let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false)
            guard !parts.contains(".."), !parts.contains("") else { continue }
            if let last = parts.last?.lowercased(),
               last.hasPrefix(".mtplx-") || last.hasSuffix(".incomplete")
            {
                continue
            }
            unique.insert(trimmed)
        }
        return unique.sorted()
    }

    static func streamArguments(
        repo: String,
        update: Bool,
        destinationPath: String? = nil,
        cacheRoot: URL? = nil,
        repairFiles: [String] = []
    ) -> [String] {
        var arguments: [String]
        if update {
            arguments = ["models", "--update", repo, "--progress-json"]
        } else {
            arguments = ["pull", repo, "--progress-json"]
        }
        if update, let destinationPath, !destinationPath.isEmpty {
            arguments += ["--installed-path", destinationPath]
        }
        if let cacheRoot {
            arguments += ["--cache-dir", cacheRoot.path]
        }
        for file in normalizedRepairFiles(repairFiles) {
            arguments += ["--repair-file", file]
        }
        return arguments
    }

    /// `mtplx models --install-drafter <pack> --progress-json`: fetches the
    /// optional faster drafter into the pack's own folder and nothing else.
    /// The CLI never touches the model's weights on this path.
    static func drafterInstallArguments(target: String, cacheRoot: URL? = nil) -> [String] {
        var arguments = ["models", "--install-drafter", target, "--progress-json"]
        if let cacheRoot {
            arguments += ["--cache-dir", cacheRoot.path]
        }
        return arguments
    }

    public func stream(
        repo: String,
        totalBytes: Int64?,
        extraEnvironment: [String: String] = [:],
        update: Bool = false,
        sizeProbePath: String? = nil,
        cacheRoot: URL? = nil,
        repairFiles: [String] = [],
        exit: ProcessExitSignal? = nil
    ) -> AsyncStream<DownloadEvent> {
        let operationCacheRoot = modelCacheRoot
            ?? cacheRoot
            ?? Self.defaultCacheRoot(env: processEnvironment)
        return progressStream(
            arguments: Self.streamArguments(
                repo: repo,
                update: update,
                destinationPath: sizeProbePath,
                cacheRoot: operationCacheRoot,
                repairFiles: repairFiles
            ),
            destination: sizeProbePath.map { URL(fileURLWithPath: $0) }
                ?? cachedModelPath(for: repo, cacheRoot: operationCacheRoot),
            totalBytes: totalBytes,
            extraEnvironment: extraEnvironment,
            // Make the destination dir up-front so the first poll returns 0
            // rather than spuriously matching "exists". Never for updates:
            // an empty canonical dir would shadow a populated legacy-layout
            // pack and turn the delta into a full re-download.
            createsDestination: !update,
            exit: exit
        )
    }

    /// Streams the install of a pack's optional faster drafter. `target` is
    /// the installed pack's folder (or its repo id); `drafterDirectory` is
    /// where the drafter lands, read only to show progress. Events are the
    /// ones a model download yields, retries included.
    public func installDrafterStream(
        target: String,
        drafterDirectory: URL,
        totalBytes: Int64?,
        extraEnvironment: [String: String] = [:],
        cacheRoot: URL? = nil,
        exit: ProcessExitSignal? = nil
    ) -> AsyncStream<DownloadEvent> {
        progressStream(
            arguments: Self.drafterInstallArguments(
                target: target,
                cacheRoot: modelCacheRoot ?? cacheRoot
            ),
            destination: drafterDirectory,
            totalBytes: totalBytes,
            extraEnvironment: extraEnvironment,
            createsDestination: false,
            exit: exit
        )
    }

    /// Runs one `--progress-json` CLI command and turns its NDJSON into
    /// `DownloadEvent`s. `destination` is the folder the bytes land in.
    ///
    /// A consumer that stops reading closes the stream at once, and the
    /// CLI, interrupted then, exits a moment later. `exit` is signalled
    /// when the CLI is gone (or was never started), for a caller that must
    /// not start another writer into the same folder before that.
    private func progressStream(
        arguments: [String],
        destination: URL,
        totalBytes: Int64?,
        extraEnvironment: [String: String],
        createsDestination: Bool,
        exit: ProcessExitSignal?
    ) -> AsyncStream<DownloadEvent> {
        AsyncStream<DownloadEvent> { continuation in
            self.streamBuildObserver?()
            if createsDestination {
                try? FileManager.default.createDirectory(
                    at: destination,
                    withIntermediateDirectories: true
                )
            }
            let executable: URL
            do {
                executable = try self.resolveMtplxExecutable { message in
                    continuation.yield(.status(
                        message: message,
                        bytesOnDisk: Self.recursiveSize(of: destination),
                        totalBytes: totalBytes,
                        path: destination.path
                    ))
                }
                continuation.yield(.status(
                    message: tr("MTPLX runtime ready"),
                    bytesOnDisk: Self.recursiveSize(of: destination),
                    totalBytes: totalBytes,
                    path: destination.path
                ))
            } catch {
                let message = (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription
                continuation.yield(.failed(exitCode: nil, stderrTail: message))
                continuation.finish()
                exit?.signal()
                return
            }

            let process = Process()
            process.executableURL = executable
            process.arguments = arguments
            // Inherit a sensible PATH so Homebrew installs and wrappers can
            // find their helpers. Apply caller-owned download knobs first,
            // then pin Python's cache location so an override cannot send
            // bytecode back into the signed app bundle.
            var env = self.processEnvironment
            env["PATH"] = MTPLXCommandBuilder.expandedPATH(environment: self.processEnvironment)
            env.merge(extraEnvironment) { _, new in new }
            process.environment = MTPLXCommandBuilder.pythonBytecodeSafeEnvironment(
                environment: env
            )

            let errPipe = Pipe()
            let outPipe = Pipe()
            process.standardError = errPipe
            process.standardOutput = outPipe

            // Buffer the tail of stderr for failure messages without
            // pumping it back to the UI live (the user doesn't need
            // raw Python progress on a Swift bar).
            let stderrBuffer = StderrTailBuffer(capacity: 2048)
            let progressState = DownloadProgressJSONState(
                displayBaseBytes: Self.recursiveSize(of: destination)
            )
            let stdoutLines = LineBuffer()
            // Signalled once the CLI's output has been read to its end.
            let stdoutRead = DispatchSemaphore(value: 0)
            errPipe.fileHandleForReading.readabilityHandler = { handle in
                let chunk = handle.availableData
                if !chunk.isEmpty {
                    stderrBuffer.append(chunk)
                }
            }
            outPipe.fileHandleForReading.readabilityHandler = { handle in
                let chunk = handle.availableData
                guard !chunk.isEmpty else {
                    handle.readabilityHandler = nil
                    stdoutRead.signal()
                    return
                }
                for line in stdoutLines.append(chunk) {
                    for event in Self.events(
                        fromProgressJSONLine: line,
                        destination: destination,
                        fallbackTotalBytes: totalBytes,
                        state: progressState
                    ) {
                        continuation.yield(event)
                    }
                }
            }

            do {
                try process.run()
                AppQuitChildren.shared.track(process)
            } catch {
                continuation.yield(.failed(exitCode: nil, stderrTail: error.localizedDescription))
                continuation.finish()
                exit?.signal()
                return
            }
            continuation.yield(.status(
                message: tr("Resolving files"),
                bytesOnDisk: Self.recursiveSize(of: destination),
                totalBytes: totalBytes,
                path: destination.path
            ))

            // Spawn the polling task. Lives until the process exits or
            // the consumer cancels.
            let pollTask = Task.detached(priority: .userInitiated) { [pollInterval = self.pollInterval, stalledThreshold = self.stalledThreshold] in
                let smoother = ProgressSmoother(windowSize: 3)
                var lastSize: Int64 = 0
                var lastChangeAt = Date()
                while !Task.isCancelled, process.isRunning {
                    try? await Task.sleep(nanoseconds: UInt64(pollInterval * 1_000_000_000))
                    if progressState.sawStructuredEvents {
                        continue
                    }
                    let bytes = Self.recursiveSize(of: destination)
                    if bytes != lastSize {
                        let now = Date()
                        let delta = bytes - lastSize
                        let dt = max(pollInterval, now.timeIntervalSince(lastChangeAt))
                        let smoothed = smoother.observe(bytesPerSecond: Double(delta) / dt)
                        let eta: Double?
                        if let total = totalBytes, total > 0, smoothed > 1024 {
                            eta = max(0, (Double(total) - Double(bytes)) / smoothed)
                        } else {
                            eta = nil
                        }
                        continuation.yield(.progress(
                            bytesOnDisk: bytes,
                            totalBytes: totalBytes,
                            smoothedBytesPerSecond: smoothed,
                            etaSeconds: eta
                        ))
                        lastSize = bytes
                        lastChangeAt = now
                    } else {
                        let stalledFor = Int(Date().timeIntervalSince(lastChangeAt))
                        if Double(stalledFor) >= stalledThreshold {
                            continuation.yield(.progress(
                                bytesOnDisk: bytes,
                                totalBytes: totalBytes,
                                smoothedBytesPerSecond: 0,
                                etaSeconds: nil
                            ))
                            continuation.yield(.stalled(seconds: stalledFor))
                        }
                    }
                }
            }

            let finishGate = OneShotGate()
            let finishProcess: @Sendable (Process) -> Void = { completedProcess in
                guard finishGate.claim() else { return }
                defer { exit?.signal() }
                completedProcess.terminationHandler = nil
                // The CLI's last line is its verdict, and it can still be
                // in the pipe, or half read, when the exit is reported:
                // the stream then closed without it and a failure read as
                // a stop. The output is read out first. A child of the CLI
                // that keeps the pipe open is not waited for past 2 s.
                _ = stdoutRead.wait(timeout: .now() + 2)
                errPipe.fileHandleForReading.readabilityHandler = nil
                outPipe.fileHandleForReading.readabilityHandler = nil
                for line in stdoutLines.flush() {
                    for event in Self.events(
                        fromProgressJSONLine: line,
                        destination: destination,
                        fallbackTotalBytes: totalBytes,
                        state: progressState
                    ) {
                        continuation.yield(event)
                    }
                }
                pollTask.cancel()
                let finalBytes = Self.recursiveSize(of: destination)
                if progressState.sawTerminalEvent {
                    continuation.finish()
                    return
                }
                if let pack = progressState.heldCompletion {
                    // The pack is whole; only its optional drafter was cut
                    // short, and that is never a failed download.
                    continuation.yield(.complete(bytesOnDisk: pack.bytes, path: pack.path))
                } else if process.terminationStatus == 0 {
                    continuation.yield(.complete(
                        bytesOnDisk: finalBytes,
                        path: destination.path
                    ))
                } else if process.terminationReason == .uncaughtSignal {
                    // SIGINT / SIGTERM - usually a cancel.
                    continuation.yield(.cancelled)
                } else {
                    continuation.yield(.failed(
                        exitCode: process.terminationStatus,
                        stderrTail: Self.failureText(
                            stderrBuffer.snapshot(),
                            retries: progressState.retriesSeen
                        )
                    ))
                }
                continuation.finish()
            }
            process.terminationHandler = finishProcess
            // A CLI that exited before the handler was in place never
            // calls it. Its exit is still said, so nobody waits for it
            // forever.
            if !process.isRunning {
                exit?.signal()
            }

            continuation.onTermination = { @Sendable _ in
                if process.isRunning {
                    process.interrupt()
                }
                pollTask.cancel()
            }
        }
    }

    /// What a failed transfer tells the user: the CLI's reason with secrets
    /// removed, and how many automatic retries were spent before it gave
    /// up, so a failure is never mistaken for a first hiccup.
    static func failureText(_ raw: String, retries: Int) -> String {
        let reason = scrubbedFailureText(raw)
        guard retries > 0 else { return reason }
        return tr("%@ (automatic retries used: %lld)", reason.isEmpty ? tr("Download failed.") : reason, retries)
    }

    /// Failure text is shown on screen and ends up in screenshots. The CLI
    /// scrubs its own events; this covers the raw stderr tail of a crash:
    /// signed download addresses lose their query, and credentials go.
    static func scrubbedFailureText(_ text: String) -> String {
        failureScrubRules.reduce(text) { cleaned, rule in
            cleaned.replacingOccurrences(of: rule.pattern, with: rule.template, options: .regularExpression)
        }
        .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static let failureScrubRules: [(pattern: String, template: String)] = [
        (#"(https?://[^\s?#"'<>]+)[?#][^\s"'<>]*"#, "$1"),
        (#"(https?://)[^/\s@]+@"#, "$1<redacted>@"),
        (#"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"#, "$1<redacted>"),
        (#"hf_[A-Za-z0-9]{8,}"#, "hf_<redacted>"),
    ]

    static func events(
        fromProgressJSONLine line: String,
        destination: URL,
        fallbackTotalBytes: Int64?,
        state: DownloadProgressJSONState,
        now: Date = Date()
    ) -> [DownloadEvent] {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let data = trimmed.data(using: .utf8),
              let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawEvent = payload["event"] as? String
        else { return [] }

        state.markStructured()
        let event = rawEvent.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let path = (payload["path"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? destination.path
        let bytes = state.displayBytes(
            downloadedBytes: int64(payload["downloaded_bytes"]),
            fallback: int64(payload["size_bytes"])
                ?? int64(payload["bytes_on_disk"])
                ?? int64(payload["bytes"])
        )
        let total = int64(payload["total_bytes"]) ?? fallbackTotalBytes

        // The pack's own `complete` is not the CLI's last word. `mtplx pull`
        // goes on to fetch the pack's block drafter into a folder inside it
        // (best effort, never a failure), then prints `result`. Until then
        // the drafter's lines count on top of the finished pack, so the bar
        // keeps moving and the caller hears `complete` once, when the pack
        // and its drafter are both in place.
        if let pack = state.heldCompletion {
            switch event {
            case "progress":
                let rate = double(payload["rate_bps"]) ?? 0
                let drafterTotal = max(0, int64(payload["total_bytes"]) ?? 0)
                let rawDrafterBytes = int64(payload["downloaded_bytes"])
                    ?? int64(payload["size_bytes"])
                    ?? int64(payload["bytes_on_disk"])
                    ?? int64(payload["bytes"])
                    ?? 0
                let drafterBytes = min(max(0, rawDrafterBytes), drafterTotal)
                return [.progress(
                    bytesOnDisk: pack.bytes + drafterBytes,
                    totalBytes: pack.bytes + drafterTotal,
                    smoothedBytesPerSecond: rate,
                    etaSeconds: rate > 1024 ? Double(drafterTotal - drafterBytes) / rate : nil
                )]
            case "result":
                // A stated failure is still a failure; anything else ends it.
                if payload["ok"] as? Bool == false { break }
                state.markTerminal()
                return [.complete(bytesOnDisk: pack.bytes, path: pack.path)]
            case "retrying", "failed", "error", "cancelled", "interrupted":
                break
            default:
                return []
            }
        }

        switch event {
        case "resolving":
            return [.status(message: tr("Resolving files"), bytesOnDisk: bytes, totalBytes: total, path: path)]
        case "start", "resume":
            return [
                .status(message: tr("Downloading"), bytesOnDisk: bytes ?? 0, totalBytes: total, path: path),
            ]
        case "progress":
            let rate = double(payload["rate_bps"]) ?? 0
            let eta: Double?
            if let total, let bytes, total > 0, rate > 1024 {
                eta = max(0, (Double(total) - Double(bytes)) / rate)
            } else {
                eta = nil
            }
            var events: [DownloadEvent] = [
                .progress(
                    bytesOnDisk: bytes ?? state.lastBytes ?? 0,
                    totalBytes: total,
                    smoothedBytesPerSecond: rate,
                    etaSeconds: eta
                ),
            ]
            state.observe(bytes: bytes, total: total)
            let stalled = Int(double(payload["stalled_s"]) ?? 0)
            if stalled >= structuredStalledThresholdSeconds {
                events.append(.stalled(seconds: stalled))
            }
            return events
        case "retrying":
            // The CLI waits `next_delay_s` and tries the same file again
            // from the bytes it has. Nothing here ends the transfer.
            let attempt = Int(int64(payload["attempt"]) ?? 1)
            state.noteRetry(attempt)
            return [.retrying(DownloadRetry(
                attempt: attempt,
                maxAttempts: Int(int64(payload["max_attempts"]) ?? Int64(attempt)),
                resumesAt: now.addingTimeInterval(max(0, double(payload["next_delay_s"]) ?? 0))
            ))]
        case "verifying":
            return [.status(message: tr("Verifying model files"), bytesOnDisk: bytes, totalBytes: total, path: path)]
        case "complete":
            state.holdCompletion(bytes: bytes ?? Self.recursiveSize(of: destination), path: path)
            return []
        case "result":
            guard let ok = payload["ok"] as? Bool else { return [] }
            state.markTerminal()
            if ok {
                return [.complete(bytesOnDisk: bytes ?? Self.recursiveSize(of: destination), path: path)]
            }
            return [.failed(exitCode: nil, stderrTail: failureText(failureReason(payload), retries: state.retriesSeen))]
        case "failed", "error":
            state.markTerminal()
            return [.failed(exitCode: nil, stderrTail: failureText(failureReason(payload), retries: state.retriesSeen))]
        case "cancelled", "interrupted":
            state.markTerminal()
            return [.cancelled]
        default:
            return []
        }
    }

    private static func failureReason(_ payload: [String: Any]) -> String {
        (payload["message"] as? String)
            ?? (payload["detail"] as? String)
            ?? (payload["error"] as? String)
            ?? tr("Download failed.")
    }

    private static func int64(_ value: Any?) -> Int64? {
        switch value {
        case let value as Int:
            return Int64(value)
        case let value as Int64:
            return value
        case let value as Double:
            return Int64(value)
        case let value as String:
            return Int64(value)
        default:
            return nil
        }
    }

    private static func double(_ value: Any?) -> Double? {
        switch value {
        case let value as Double:
            return value
        case let value as Int:
            return Double(value)
        case let value as Int64:
            return Double(value)
        case let value as String:
            return Double(value)
        default:
            return nil
        }
    }

    // MARK: - Path helpers

    /// Mirrors `mtplx/hf_loader.py:cached_model_path` exactly so the
    /// directory we poll matches the directory `mtplx pull` writes to.
    public func cachedModelPath(for repo: String) -> URL {
        cachedModelPath(for: repo, cacheRoot: nil)
    }

    public func cachedModelPath(for repo: String, cacheRoot: URL?) -> URL {
        let root = modelCacheRoot ?? cacheRoot ?? Self.defaultCacheRoot(env: processEnvironment)
        // A pasted Hugging Face link names the same repo as `org/name`, and
        // the CLI downloads into the folder of that name. Fold the link
        // first, or its slashes become a folder nothing is written to.
        let repo = MTPLXModelOption.normalizedHuggingFaceRepoID(repo) ?? repo
        let safeName = repo.replacingOccurrences(of: "/", with: "--")
        return root.appendingPathComponent(safeName, isDirectory: true)
    }

    /// The root the app downloads into, resolved the same way `download`
    /// and `checkModelUpdates` resolve it: the injected root, then the
    /// caller's primary model folder, then the default cache. Removal is
    /// fenced against this root only. The additional model folders are
    /// read-only by contract and never receive the removal action.
    func managedCacheRoot(_ cacheRoot: URL?) -> URL {
        (modelCacheRoot ?? cacheRoot ?? Self.defaultCacheRoot(env: processEnvironment))
            .standardizedFileURL
    }

    /// The cache entry (folder name) behind an installed path, or nil when
    /// the path is not a plain direct child of the configured MTPLX cache.
    /// Paths outside that cache are user-managed local models, and a
    /// symlinked entry points at storage the app does not own; neither may
    /// receive the app's destructive removal affordance.
    public func cachedEntryName(
        forInstalledPath path: String,
        cacheRoot: URL? = nil
    ) -> String? {
        let root = managedCacheRoot(cacheRoot)
        let candidate = URL(fileURLWithPath: path).standardizedFileURL
        guard candidate.deletingLastPathComponent().path == root.path else { return nil }
        let safeName = candidate.lastPathComponent
        guard !safeName.isEmpty, !safeName.hasPrefix(".") else { return nil }
        if let attributes = try? FileManager.default.attributesOfItem(atPath: candidate.path),
           attributes[.type] as? FileAttributeType == .typeSymbolicLink {
            return nil
        }
        return safeName
    }

    /// The Hugging Face style reference (`org/name`) of a cache entry, for
    /// matching against selections and pack-update records. The CLI is
    /// handed the entry name itself, never this form.
    public func cachedModelReference(
        forInstalledPath path: String,
        cacheRoot: URL? = nil
    ) -> String? {
        cachedEntryName(forInstalledPath: path, cacheRoot: cacheRoot)?
            .replacingOccurrences(of: "--", with: "/")
    }

    public static func defaultCacheRoot(env: [String: String]) -> URL {
        if let override = env["MTPLX_MODEL_DIR"], !override.isEmpty {
            return URL(fileURLWithPath: (override as NSString).expandingTildeInPath)
        }
        // The download folder the app and `mtplx folders downloads` share
        // (`model_dir` in ~/.mtplx/config.toml). Without it, a wizard that
        // measured free space here read the home volume while downloads went
        // to an external drive (#466, through the shared setting). Read only
        // from the environment the caller passes, so a test's scratch HOME
        // never reaches the real file.
        if env["HOME"] != nil || env["MTPLX_CONFIG"] != nil,
           let shared = try? SharedModelFolders.read(
               from: SharedModelFolders.configURL(environment: env)
           ),
           let modelDir = shared.modelDir,
           !modelDir.isEmpty {
            return URL(fileURLWithPath: (modelDir as NSString).expandingTildeInPath)
        }
        let home = env["HOME"] ?? NSHomeDirectory()
        return URL(fileURLWithPath: home)
            .appendingPathComponent(".mtplx", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
    }

    /// Recursive sum of the regular file sizes under `url`, used only as
    /// the display fallback when the CLI emits no structured progress.
    /// Returns 0 if the directory doesn't exist yet (first poll, before
    /// anything is written). The hub cache's `.cache` staging tree is
    /// skipped: older pulls left multi-GB `*.incomplete` partials there
    /// that no download consumes. The structured path counts the
    /// download manifest instead.
    public static func recursiveSize(of url: URL) -> Int64 {
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey, .isDirectoryKey],
            options: []
        ) else { return 0 }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            let values = try? fileURL.resourceValues(
                forKeys: [.fileSizeKey, .isRegularFileKey, .isDirectoryKey]
            )
            if values?.isDirectory == true, fileURL.lastPathComponent == ".cache" {
                enumerator.skipDescendants()
                continue
            }
            if values?.isRegularFile == true {
                total += Int64(values?.fileSize ?? 0)
            }
        }
        return total
    }

    /// Runs fast post-download integrity verification (required files, recorded
    /// manifest sizes, dangling partials, JSON syntax, optional drafter health,
    /// and O(1) safetensors header + tensor-offset validation).
    public nonisolated func verifyDownloadedPack(
        at directory: String,
        expectedRepoID: String? = nil,
        verifySafetensorsHeaders: Bool = true
    ) -> ModelPackIntegrityReport {
        MTPLXModelOption.verifyPackIntegrity(
            at: directory,
            expectedRepoID: expectedRepoID,
            verifySafetensorsHeaders: verifySafetensorsHeaders
        )
    }

    // MARK: - Executable resolution

    /// Runs `mtplx models --check --json` and decodes the per-pack update
    /// states. The model-pack counterpart of the Sparkle appcast fetch:
    /// network access and freshness logic live entirely in the CLI, this
    /// just shells and decodes. Safe to run while a daemon is serving.
    public func checkModelUpdates(
        cacheRoot: URL? = nil,
        searchRoots: [URL] = [],
        timeoutSeconds: TimeInterval = 120
    ) async throws -> [ModelUpdateInfo] {
        let operationCacheRoot = modelCacheRoot
            ?? cacheRoot
            ?? Self.defaultCacheRoot(env: processEnvironment)
        let executable = try resolveMtplxExecutable { _ in }
        let process = Process()
        process.executableURL = executable
        var arguments = [
            "models", "--check", "--json",
            "--cache-dir", operationCacheRoot.path,
        ]
        for root in searchRoots {
            arguments += ["--model-search-dir", root.path]
        }
        process.arguments = arguments
        var env = processEnvironment
        env["PATH"] = MTPLXCommandBuilder.expandedPATH(environment: processEnvironment)
        process.environment = MTPLXCommandBuilder.pythonBytecodeSafeEnvironment(
            environment: env
        )
        let outPipe = Pipe()
        let errPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe
        let exited = ProcessExitSignal()
        process.terminationHandler = { _ in exited.signal() }
        try process.run()
        let watchdog = Task.detached(priority: .utility) {
            try? await Task.sleep(nanoseconds: UInt64(timeoutSeconds * 1_000_000_000))
            if process.isRunning {
                process.terminate()
            }
        }
        defer { watchdog.cancel() }
        let stdout = await Task.detached(priority: .utility) { () -> Data in
            outPipe.fileHandleForReading.readDataToEndOfFile()
        }.value
        await exited.wait()
        guard process.terminationStatus == 0 else {
            let stderr = errPipe.fileHandleForReading.readDataToEndOfFile()
            let tail = String(decoding: stderr.suffix(512), as: UTF8.self)
            throw NSError(
                domain: "ModelDownloader",
                code: Int(process.terminationStatus),
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "model update check exited \(process.terminationStatus): \(tail)"
                ]
            )
        }
        return try JSONDecoder().decode(ModelUpdateCheckPayload.self, from: stdout).models
    }

    /// `--yes` because the app already confirmed with the user: `mtplx
    /// remove` refuses a non-interactive delete without it (a GUI app's
    /// stdin is never a terminal) and would otherwise sit on its prompt
    /// until the watchdog kills it. `--cache-dir` is always explicit so the
    /// CLI deletes inside the root the entry was fenced against, never a
    /// root it infers from its own environment. The entry's folder name is
    /// the reference: the CLI takes it verbatim, so the folder removed is
    /// the folder the user pointed at.
    static func removalArguments(directoryName: String, cacheRoot: URL) -> [String] {
        [
            "remove", directoryName, "--yes", "--missing-ok", "--json",
            "--cache-dir", cacheRoot.path,
        ]
    }

    /// Why the CLI refused. Under `--json` the CLI writes its refusal to
    /// stdout as `{"error": ..., "detail": ...}` and leaves stderr empty
    /// (exit 2: a ref it will not resolve, two copies under one name, a
    /// failed delete). Without `--yes` semantics it writes a plain line to
    /// stderr (exit 1). Read both, so the user sees the reason and not a
    /// bare exit code.
    static func removalRefusalReason(stdout: Data, stderrTail: String) -> String? {
        struct Refusal: Decodable { let detail: String? }
        if let refusal = try? JSONDecoder().decode(Refusal.self, from: stdout),
           let detail = refusal.detail?.trimmingCharacters(in: .whitespacesAndNewlines),
           !detail.isEmpty
        {
            return detail
        }
        return stderrTail.isEmpty ? nil : stderrTail
    }

    /// Delete one direct child of the MTPLX model cache through the public
    /// CLI contract. The caller owns confirmation and the selected- and
    /// serving-model guards.
    public func removeCachedModel(
        directoryName: String,
        cacheRoot: URL? = nil,
        timeoutSeconds: TimeInterval = 120
    ) async throws -> CachedModelRemovalResult {
        let executable = try resolveMtplxExecutable { _ in }
        let cacheRoot = managedCacheRoot(cacheRoot)
        let process = Process()
        process.executableURL = executable
        process.arguments = Self.removalArguments(directoryName: directoryName, cacheRoot: cacheRoot)
        var env = processEnvironment
        env["PATH"] = MTPLXCommandBuilder.expandedPATH(environment: processEnvironment)
        process.environment = MTPLXCommandBuilder.pythonBytecodeSafeEnvironment(
            environment: env
        )
        let outPipe = Pipe()
        let errPipe = Pipe()
        // Never hand the CLI a terminal: a delete must not be able to wait
        // on a prompt the user cannot see.
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = outPipe
        process.standardError = errPipe
        let exited = ProcessExitSignal()
        process.terminationHandler = { _ in exited.signal() }
        try process.run()
        let watchdog = Task.detached(priority: .utility) {
            try? await Task.sleep(nanoseconds: UInt64(timeoutSeconds * 1_000_000_000))
            if process.isRunning {
                process.terminate()
            }
        }
        defer { watchdog.cancel() }
        let stdout = await Task.detached(priority: .utility) { () -> Data in
            outPipe.fileHandleForReading.readDataToEndOfFile()
        }.value
        await exited.wait()
        guard process.terminationStatus == 0 else {
            let stderr = errPipe.fileHandleForReading.readDataToEndOfFile()
            let tail = String(decoding: stderr.suffix(1024), as: UTF8.self)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            throw NSError(
                domain: "ModelDownloader",
                code: Int(process.terminationStatus),
                userInfo: [
                    NSLocalizedDescriptionKey:
                        Self.removalRefusalReason(stdout: stdout, stderrTail: tail)
                            ?? "model removal exited \(process.terminationStatus)"
                ]
            )
        }
        let result: CachedModelRemovalResult
        do {
            result = try JSONDecoder().decode(CachedModelRemovalResult.self, from: stdout)
        } catch {
            throw NSError(
                domain: "ModelDownloader",
                code: 2,
                userInfo: [
                    NSLocalizedDescriptionKey: "MTPLX returned an invalid model-removal response"
                ]
            )
        }
        // Contract check, not a guard: the CLI reports the folder it acted
        // on, and that must be the entry named above. Anything else is a
        // contract drift that has to be loud, not a state to recover from.
        guard URL(fileURLWithPath: result.path).lastPathComponent == directoryName else {
            throw NSError(
                domain: "ModelDownloader",
                code: 3,
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "MTPLX reported acting on \(result.path) instead of \(directoryName)"
                ]
            )
        }
        return result
    }

    private func resolveMtplxExecutable(
        status: @escaping @Sendable (String) -> Void
    ) throws -> URL {
        if let executableOverride,
           FileManager.default.isExecutableFile(atPath: executableOverride.path)
        {
            return executableOverride
        }
        return try MTPLXRuntimeBootstrapper(environment: processEnvironment).installOrUpdate { key in status(tr(key)) }
    }
}

// MARK: - ProgressSmoother
//
// Tiny moving-average smoother for the bytes-per-second display.
// Operates as a class so it can survive across the polling closure
// without being copied; isolated to its owning Task so concurrency
// is implicitly safe.

private final class ProgressSmoother: @unchecked Sendable {
    private let windowSize: Int
    private var samples: [Double] = []

    init(windowSize: Int) {
        self.windowSize = windowSize
    }

    func observe(bytesPerSecond: Double) -> Double {
        samples.append(max(0, bytesPerSecond))
        if samples.count > windowSize {
            samples.removeFirst(samples.count - windowSize)
        }
        return samples.reduce(0, +) / Double(samples.count)
    }
}

final class DownloadProgressJSONState: @unchecked Sendable {
    private let displayBaseBytes: Int64
    private let lock = NSLock()
    private var structured = false
    private var terminal = false
    private var observedBytes: Int64?
    private var observedTotal: Int64?
    private var retries = 0
    private var completion: (bytes: Int64, path: String)?

    /// The pack's own `complete`, held until the CLI's `result` or its exit.
    var heldCompletion: (bytes: Int64, path: String)? {
        lock.lock()
        defer { lock.unlock() }
        return completion
    }

    func holdCompletion(bytes: Int64, path: String) {
        lock.lock()
        completion = (bytes, path)
        lock.unlock()
    }

    /// The highest automatic retry the CLI announced on this stream.
    var retriesSeen: Int {
        lock.lock()
        defer { lock.unlock() }
        return retries
    }

    func noteRetry(_ attempt: Int) {
        lock.lock()
        retries = max(retries, attempt)
        lock.unlock()
    }

    init(displayBaseBytes: Int64) {
        self.displayBaseBytes = displayBaseBytes
    }

    func displayBytes(downloadedBytes: Int64?, fallback: Int64?) -> Int64? {
        downloadedBytes.map { displayBaseBytes + max(0, $0) } ?? fallback
    }

    var sawStructuredEvents: Bool {
        lock.lock()
        defer { lock.unlock() }
        return structured
    }

    var sawTerminalEvent: Bool {
        lock.lock()
        defer { lock.unlock() }
        return terminal
    }

    var lastBytes: Int64? {
        lock.lock()
        defer { lock.unlock() }
        return observedBytes
    }

    func markStructured() {
        lock.lock()
        structured = true
        lock.unlock()
    }

    func markTerminal() {
        lock.lock()
        terminal = true
        lock.unlock()
    }

    func observe(bytes: Int64?, total: Int64?) {
        lock.lock()
        if let bytes { observedBytes = bytes }
        if let total { observedTotal = total }
        lock.unlock()
    }
}

/// One-shot exit signal for a child process.
///
/// `Process.waitUntilExit()` spins the calling thread's run loop. Called from
/// a Swift concurrency pool thread, the termination wake-up can be missed:
/// the child is gone and the wait never returns. Seen on 2026-09-18 in
/// `ModelRemovalServiceTests`: a stand-in CLI that exited within
/// milliseconds, and the waiter parked in `__CFRunLoopServiceMachPort` for
/// ten minutes. For the app that is a Remove that spins forever, because the
/// watchdog only terminates a child that is still running. The termination
/// handler is installed before `run()`, so the exit cannot be missed, and
/// the waiter suspends instead of holding a thread.
public final class ProcessExitSignal: @unchecked Sendable {
    private let lock = NSLock()
    private var exited = false
    private var waiter: CheckedContinuation<Void, Never>?

    func signal() {
        lock.lock()
        exited = true
        let resumed = waiter
        waiter = nil
        lock.unlock()
        resumed?.resume()
    }

    func wait() async {
        await withCheckedContinuation { continuation in
            lock.lock()
            if exited {
                lock.unlock()
                continuation.resume()
            } else {
                waiter = continuation
                lock.unlock()
            }
        }
    }
}

private final class OneShotGate: @unchecked Sendable {
    private let lock = NSLock()
    private var claimed = false

    func claim() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !claimed else { return false }
        claimed = true
        return true
    }
}

private final class LineBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var data = Data()

    func append(_ chunk: Data) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        data.append(chunk)
        return drainCompleteLines()
    }

    func flush() -> [String] {
        lock.lock()
        defer { lock.unlock() }
        guard !data.isEmpty else { return [] }
        let line = String(data: data, encoding: .utf8) ?? ""
        data.removeAll(keepingCapacity: false)
        return line.isEmpty ? [] : [line]
    }

    private func drainCompleteLines() -> [String] {
        var lines: [String] = []
        while let index = data.firstIndex(of: 0x0A) {
            let lineData = data[..<index]
            if let line = String(data: lineData, encoding: .utf8), !line.isEmpty {
                lines.append(line)
            }
            data.removeSubrange(...index)
        }
        return lines
    }
}

// MARK: - StderrTailBuffer
//
// Keeps the last N bytes of stderr around for the failure banner.
// Class-bound + locked so the readability handler (background thread)
// and the exit-Task snapshot can mutate / read safely.

private final class StderrTailBuffer: @unchecked Sendable {
    private let capacity: Int
    private var buffer = Data()
    private let lock = NSLock()

    init(capacity: Int) {
        self.capacity = capacity
    }

    func append(_ chunk: Data) {
        lock.lock()
        defer { lock.unlock() }
        buffer.append(chunk)
        if buffer.count > capacity {
            buffer.removeFirst(buffer.count - capacity)
        }
    }

    func snapshot() -> String {
        lock.lock()
        defer { lock.unlock() }
        return String(data: buffer, encoding: .utf8) ?? ""
    }
}
