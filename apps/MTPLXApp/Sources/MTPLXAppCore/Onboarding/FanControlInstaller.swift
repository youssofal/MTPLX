import Darwin
import Foundation

// MARK: - FanControlSetupResult

public struct FanControlSetupResult: Equatable, Sendable {
    public var ok: Bool
    public var exitCode: Int32?
    public var message: String

    public init(ok: Bool, exitCode: Int32?, message: String) {
        self.ok = ok
        self.exitCode = exitCode
        self.message = message
    }
}

private struct FanControlCommandResult: Sendable {
    var ok: Bool
    var exitCode: Int32?
    var stdout: String
    var stderr: String
    var message: String
}

// MARK: - SubprocessInterruptBox
//
// Tracks the currently running child process so a cancellation from
// the consumer (stream termination, onboarding step retry) can
// interrupt it. Previously AutoTuner's private `TuneSubprocessBox`;
// shared so the runtime-setup step can cancel fan-control installs
// the same way the tuner does.

final class SubprocessInterruptBox: @unchecked Sendable {
    private let lock = NSLock()
    private var process: Process?

    func set(_ process: Process) {
        lock.lock()
        self.process = process
        lock.unlock()
    }

    func clear(_ process: Process) {
        lock.lock()
        if self.process === process {
            self.process = nil
        }
        lock.unlock()
    }

    func interrupt() {
        lock.lock()
        let current = process
        lock.unlock()
        guard let current, current.isRunning else { return }
        // Escalating cancel (#158 sweep): SIGINT first so the child
        // can clean up, then terminate → SIGKILL if it ignores both -
        // a cancelled tune or fan install must never linger as an
        // invisible worker.
        SubprocessWatchdog.escalateCancel(current)
    }
}

// MARK: - FanControlInstaller
//
// `mtplx tune` requires a CLI-visible fan-pinning helper for honest
// measurements: `~/.mtplx/bin/thermalforge` or a thermalforge/tgpro
// binary on PATH. The app bundles ThermalForge as a resource and
// `mtplx max --install --json` copies it into place. This is shared
// by the onboarding runtime-setup step (installs it up front) and the
// auto-tuner (verifies/repairs right before measuring).

struct FanControlInstaller: Sendable {
    enum DetectedDaemonSocket: Equatable, Sendable {
        /// ThermalForge v0.2+ (`/var/run/thermalforge.sock`): framed JSON protocol
        /// supporting full unsupervised `max` holds as well as `set` / `auto`.
        case v2(path: String)
        /// Legacy ThermalForge v0.1 (`/tmp/thermalforge.sock`): newline protocol;
        /// supports `oneshot` / `set` / `auto`, NOT plain `max` holds.
        case legacyV1(path: String)

        var path: String {
            switch self {
            case .v2(let path), .legacyV1(let path):
                return path
            }
        }

        var supportsMaxHold: Bool {
            if case .v2 = self { return true }
            return false
        }
    }

    static let v2DaemonSocketPath = "/var/run/thermalforge.sock"
    static let legacyDaemonSocketPath = "/tmp/thermalforge.sock"
    static let defaultDaemonSocketPaths = [
        v2DaemonSocketPath,
        legacyDaemonSocketPath,
    ]
    static let framedProtocolVersion = 1
    static let maxFramedRequestBytes = 4 * 1024
    static let maxFramedResponseBytes = 64 * 1024
    static let defaultSocketProbeTimeoutSeconds: TimeInterval = 1.0

    let processEnvironment: [String: String]
    let v2DaemonSocketPaths: [String]?
    let legacyDaemonSocketPaths: [String]?
    /// Production checks require the daemon socket to be owned by root (`st_uid == 0`)
    /// so a non-root file in `/tmp` can never spoof ThermalForge. Unit tests running
    /// unprivileged may opt out when probing an injected temporary Unix socket.
    let requireRootOwnedSocket: Bool
    /// Bounded timeout for the v0.2 framed protocol handshake (`version`/`status`)
    /// and legacy connect check so a wedged listen-only daemon fails quickly.
    let socketProbeTimeoutSeconds: TimeInterval

    init(
        processEnvironment: [String: String] = ProcessInfo.processInfo.environment,
        daemonSocketPaths: [String]? = nil,
        legacyDaemonSocketPaths: [String]? = nil,
        requireRootOwnedSocket: Bool = true,
        socketProbeTimeoutSeconds: TimeInterval = FanControlInstaller.defaultSocketProbeTimeoutSeconds
    ) {
        self.processEnvironment = processEnvironment
        if let daemonSocketPaths, legacyDaemonSocketPaths == nil {
            self.v2DaemonSocketPaths = daemonSocketPaths.filter { $0 != Self.legacyDaemonSocketPath }
            self.legacyDaemonSocketPaths = daemonSocketPaths.filter { $0 == Self.legacyDaemonSocketPath }
        } else {
            self.v2DaemonSocketPaths = daemonSocketPaths
            self.legacyDaemonSocketPaths = legacyDaemonSocketPaths
        }
        self.requireRootOwnedSocket = requireRootOwnedSocket
        self.socketProbeTimeoutSeconds = max(0.05, socketProbeTimeoutSeconds)
    }

    private var standardPathsDisabled: Bool {
        let raw = processEnvironment["MTPLX_APP_DISABLE_STANDARD_PATHS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return raw == "1" || raw == "true" || raw == "yes"
    }

    private var effectiveV2DaemonSocketPaths: [String] {
        if let v2DaemonSocketPaths { return v2DaemonSocketPaths }
        return standardPathsDisabled ? [] : [Self.v2DaemonSocketPath]
    }

    private var effectiveLegacyDaemonSocketPaths: [String] {
        if let legacyDaemonSocketPaths { return legacyDaemonSocketPaths }
        return standardPathsDisabled ? [] : [Self.legacyDaemonSocketPath]
    }

    /// Probe for a live ThermalForge daemon Unix socket using `lstat` (`S_ISSOCK`,
    /// non-symlink, root-owned in production). For v0.2+ (`/var/run/thermalforge.sock`),
    /// performs a bounded framed_v1 `version` / `status` request-reply handshake
    /// matching `mtplx/thermal.py`'s `_detect_v2_daemon_socket` so a wedged
    /// listen-only daemon never passes readiness. Prefers v0.2+ over legacy v0.1.
    func detectedDaemonSocket() -> DetectedDaemonSocket? {
        for path in effectiveV2DaemonSocketPaths where isLiveV2FramedDaemonSocket(at: path) {
            return .v2(path: path)
        }
        for path in effectiveLegacyDaemonSocketPaths where isLiveLegacyDaemonSocket(at: path) {
            return .legacyV1(path: path)
        }
        return nil
    }

    /// True when a live ThermalForge v0.2+ daemon socket (`/var/run/thermalforge.sock`,
    /// root-owned in production) is present and responsive. Used consistently by
    /// `helperPresent(requireMaxHold: true)`, `ensureReady`, and `install` so a
    /// socket-only v0.2 install is treated as ready without kicking off a redundant
    /// reinstall or failing setup solely because no CLI binary is on PATH.
    var hasLiveV2DaemonSocket: Bool {
        detectedDaemonSocket()?.supportsMaxHold == true
    }

    /// The CLI can use a running ThermalForge v0.2+ (`/var/run/thermalforge.sock`)
    /// or v0.1 (`/tmp/thermalforge.sock`) daemon socket, `~/.mtplx/bin/thermalforge`,
    /// or an executable on the (expanded) PATH; the ThermalForge app bundle alone is
    /// not enough. When `requireMaxHold` is true (e.g. `mtplx max` / `mtplx tune`),
    /// legacy v0.1 sockets are not sufficient on their own because `thermal.py` refuses
    /// plain `max` holds on `/tmp/thermalforge.sock`.
    func helperPresent(requireMaxHold: Bool = false) -> Bool {
        if let socket = detectedDaemonSocket(),
           !requireMaxHold || socket.supportsMaxHold
        {
            return true
        }
        let home = processEnvironment["HOME"] ?? NSHomeDirectory()
        let privateThermalForge = URL(fileURLWithPath: home)
            .appendingPathComponent(".mtplx")
            .appendingPathComponent("bin")
            .appendingPathComponent("thermalforge")
            .path
        if FileManager.default.isExecutableFile(atPath: privateThermalForge) {
            return true
        }
        return executableOnExpandedPath("thermalforge")
            || executableOnExpandedPath("tgpro")
            || executableOnExpandedPath("tgpro-cli")
    }

    private enum FramedHandshakeOutcome {
        case ok
        case rejected
        case failed
    }

    private enum SocketReadOutcome {
        case data(Data)
        case eof
        case failed
    }

    private func isValidSocketInode(at path: String) -> Bool {
        var st = stat()
        guard Darwin.lstat(path, &st) == 0 else { return false }
        // `lstat` does not follow symlinks; require an actual Unix socket inode.
        guard (st.st_mode & S_IFMT) == S_IFSOCK else { return false }
        if requireRootOwnedSocket && st.st_uid != 0 {
            return false
        }
        return true
    }

    private func isLiveLegacyDaemonSocket(at path: String) -> Bool {
        guard isValidSocketInode(at: path) else { return false }
        let deadline = ProcessInfo.processInfo.systemUptime + min(socketProbeTimeoutSeconds, 0.2)
        guard let fd = connectUnixSocket(at: path, deadline: deadline) else {
            return false
        }
        Darwin.close(fd)
        return true
    }

    private func isLiveV2FramedDaemonSocket(at path: String) -> Bool {
        switch probeFramedV2Daemon(at: path, verb: "version") {
        case .ok:
            return true
        case .rejected:
            return probeFramedV2Daemon(at: path, verb: "status") == .ok
        case .failed:
            return false
        }
    }

    private func probeFramedV2Daemon(at path: String, verb: String) -> FramedHandshakeOutcome {
        guard isValidSocketInode(at: path) else { return .failed }

        let requestObject: [String: Any] = [
            "v": Self.framedProtocolVersion,
            "verb": verb,
            "oneshot": false,
        ]
        guard let body = try? JSONSerialization.data(withJSONObject: requestObject, options: []),
              !body.isEmpty,
              body.count <= Self.maxFramedRequestBytes
        else {
            return .failed
        }

        var frame = Data(capacity: 4 + body.count)
        var bigEndianLength = UInt32(body.count).bigEndian
        withUnsafeBytes(of: &bigEndianLength) { frame.append(contentsOf: $0) }
        frame.append(body)

        let deadline = ProcessInfo.processInfo.systemUptime + socketProbeTimeoutSeconds
        guard let fd = connectUnixSocket(at: path, deadline: deadline) else {
            return .failed
        }
        defer { Darwin.close(fd) }

        guard writeAll(frame, to: fd, deadline: deadline) else {
            return .failed
        }

        let header: Data
        switch readExact(4, from: fd, deadline: deadline) {
        case .data(let bytes):
            header = bytes
        case .eof:
            return .rejected
        case .failed:
            return .failed
        }

        let b0 = UInt32(header[0]) << 24
        let b1 = UInt32(header[1]) << 16
        let b2 = UInt32(header[2]) << 8
        let b3 = UInt32(header[3])
        let responseLength: UInt32 = b0 | b1 | b2 | b3
        guard responseLength > 0, Int(responseLength) <= Self.maxFramedResponseBytes else {
            return .failed
        }

        let rawBody: Data
        switch readExact(Int(responseLength), from: fd, deadline: deadline) {
        case .data(let bytes):
            rawBody = bytes
        case .eof, .failed:
            return .failed
        }

        guard let payload = (try? JSONSerialization.jsonObject(with: rawBody)) as? [String: Any] else {
            return .failed
        }
        return (payload["ok"] as? Bool) == true ? .ok : .rejected
    }

    private func remainingMilliseconds(until deadline: TimeInterval) -> Int32 {
        let remaining = deadline - ProcessInfo.processInfo.systemUptime
        guard remaining > 0 else { return 0 }
        return Int32(min(ceil(remaining * 1000.0), Double(Int32.max)))
    }

    private func connectUnixSocket(at path: String, deadline: TimeInterval) -> Int32? {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }

        var noSigPipe: Int32 = 1
        _ = Darwin.setsockopt(
            fd,
            SOL_SOCKET,
            SO_NOSIGPIPE,
            &noSigPipe,
            socklen_t(MemoryLayout<Int32>.size)
        )

        let currentFlags = Darwin.fcntl(fd, F_GETFL, 0)
        if currentFlags >= 0 {
            _ = Darwin.fcntl(fd, F_SETFL, currentFlags | O_NONBLOCK)
        }

        var addr = sockaddr_un()
        addr.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = Array(path.utf8CString)
        guard pathBytes.count <= MemoryLayout.size(ofValue: addr.sun_path) else {
            Darwin.close(fd)
            return nil
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { rawBuffer in
            pathBytes.withUnsafeBytes { src in
                rawBuffer.copyMemory(from: src)
            }
        }

        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        if rc == 0 {
            return fd
        }
        if errno == EINPROGRESS {
            while true {
                let waitMs = remainingMilliseconds(until: deadline)
                guard waitMs > 0 else { break }
                var pfd = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                let polled = Darwin.poll(&pfd, 1, waitMs)
                if polled < 0 && errno == EINTR {
                    continue
                }
                if polled > 0 {
                    var soError: Int32 = 0
                    var soLen = socklen_t(MemoryLayout<Int32>.size)
                    if Darwin.getsockopt(fd, SOL_SOCKET, SO_ERROR, &soError, &soLen) == 0,
                       soError == 0
                    {
                        return fd
                    }
                }
                break
            }
        }
        Darwin.close(fd)
        return nil
    }

    private func writeAll(_ data: Data, to fd: Int32, deadline: TimeInterval) -> Bool {
        var offset = 0
        let total = data.count
        return data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress else { return total == 0 }
            while offset < total {
                let written = Darwin.send(fd, base.advanced(by: offset), total - offset, 0)
                if written > 0 {
                    offset += written
                    continue
                }
                if written == -1 && errno == EINTR {
                    continue
                }
                if written == -1 && (errno == EAGAIN || errno == EWOULDBLOCK) {
                    let waitMs = remainingMilliseconds(until: deadline)
                    guard waitMs > 0 else { return false }
                    var pfd = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                    let polled = Darwin.poll(&pfd, 1, waitMs)
                    if polled < 0 && errno == EINTR {
                        continue
                    }
                    guard polled > 0, (pfd.revents & Int16(POLLERR | POLLHUP | POLLNVAL)) == 0 else {
                        return false
                    }
                    continue
                }
                return false
            }
            return true
        }
    }

    private func readExact(_ count: Int, from fd: Int32, deadline: TimeInterval) -> SocketReadOutcome {
        var buffer = Data(count: count)
        var offset = 0
        let outcome: SocketReadOutcome = buffer.withUnsafeMutableBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress else { return .failed }
            while offset < count {
                let received = Darwin.recv(fd, base.advanced(by: offset), count - offset, 0)
                if received > 0 {
                    offset += received
                    continue
                }
                if received == 0 {
                    return .eof
                }
                if received == -1 && errno == EINTR {
                    continue
                }
                if received == -1 && (errno == EAGAIN || errno == EWOULDBLOCK) {
                    let waitMs = remainingMilliseconds(until: deadline)
                    guard waitMs > 0 else { return .failed }
                    var pfd = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                    let polled = Darwin.poll(&pfd, 1, waitMs)
                    if polled < 0 && errno == EINTR {
                        continue
                    }
                    guard polled > 0 else { return .failed }
                    if (pfd.revents & Int16(POLLERR | POLLNVAL)) != 0 {
                        return .failed
                    }
                    continue
                }
                return .failed
            }
            return .data(Data())
        }
        switch outcome {
        case .data:
            return .data(buffer)
        case .eof:
            return .eof
        case .failed:
            return .failed
        }
    }

    /// Check for a detected fan tool and install one when missing.
    /// Never throws - callers decide whether a failure blocks (tune)
    /// or degrades to a warning (runtime setup).
    /// `status` receives localization keys; render only at the consuming view.
    func ensureReady(
        executable: URL,
        subprocess: SubprocessInterruptBox,
        status: (String) -> Void
    ) -> FanControlSetupResult {
        status("Checking fan control")

        // Consistent max-hold readiness: if a live root-owned v0.2+ daemon
        // socket is already present and responsive, fan control is ready
        // without requiring a CLI binary on PATH or kicking off a redundant
        // `max --install` (matches `mtplx/thermal.py`'s daemon socket path).
        if hasLiveV2DaemonSocket {
            status("Fan control ready")
            return FanControlSetupResult(ok: true, exitCode: 0, message: tr("Fan control ready"))
        }

        let statusCheck = runCommand(
            executable: executable,
            arguments: ["max", "--status", "--json"],
            subprocess: subprocess
        )
        let hasDetectedTool = statusCheck.ok && Self.payloadBool(
            statusCheck.stdout,
            path: ["detection", "available"]
        ) == true

        if !hasDetectedTool {
            status("Installing fan control")
            let install = install(executable: executable, subprocess: subprocess)
            guard install.ok else { return install }
        }

        status("Fan control ready")
        return FanControlSetupResult(ok: true, exitCode: 0, message: tr("Fan control ready"))
    }

    /// `mtplx max --install`: puts the helper and its permission back,
    /// whichever of the two is gone.
    func install(
        executable: URL,
        subprocess: SubprocessInterruptBox
    ) -> FanControlSetupResult {
        let result = runCommand(
            executable: executable,
            arguments: ["max", "--install", "--json"],
            subprocess: subprocess
        )
        if result.exitCode == nil {
            return FanControlSetupResult(ok: false, exitCode: nil, message: result.message)
        }
        if result.exitCode == 0, helperPresent(requireMaxHold: true) {
            return FanControlSetupResult(ok: true, exitCode: 0, message: tr("Fan control ready"))
        }
        return FanControlSetupResult(
            ok: false,
            exitCode: result.exitCode,
            message: Self.installFailureMessage(stdout: result.stdout, stderr: result.stderr)
        )
    }

    private func runCommand(
        executable: URL,
        arguments: [String],
        subprocess: SubprocessInterruptBox
    ) -> FanControlCommandResult {
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.environment = MTPLXCommandBuilder.appSubprocessEnvironment(
            environment: processEnvironment
        )

        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr

        let watchdog = SubprocessWatchdog(process)
        do {
            subprocess.set(process)
            try process.run()
        } catch {
            subprocess.clear(process)
            return FanControlCommandResult(
                ok: false,
                exitCode: nil,
                stdout: "",
                stderr: "",
                message: error.localizedDescription
            )
        }
        // `mtplx max --status/--install` answers with a JSON payload
        // on stdout that gets parsed, so both pipes use the lossless
        // drain, and the wait is bounded (#158): a wedged CLI must
        // fail the fan step after one timeout window, not park
        // onboarding or a tune forever. 120s covers a cold first exec
        // (Gatekeeper scan + Python start) plus the helper copy.
        let stdoutDrain = SubprocessPipeDrain(stdout)
        let stderrDrain = SubprocessPipeDrain(stderr)
        let timeout: TimeInterval = 120
        guard watchdog.wait(for: process, timeout: timeout) else {
            subprocess.clear(process)
            stdoutDrain.join(timeout: 1)
            stderrDrain.join(timeout: 1)
            let commandLine = "\(executable.lastPathComponent) \(arguments.joined(separator: " "))"
            return FanControlCommandResult(
                ok: false,
                exitCode: -2,
                stdout: stdoutDrain.snapshot(),
                // The timeout note rides on stderr so
                // installFailureMessage() surfaces it too.
                stderr: stderrDrain.snapshot()
                    + "\n[\(commandLine) timed out after \(Int(timeout))s and was terminated]",
                message: tr("%@ timed out after %llds and was terminated", commandLine, Int(timeout))
            )
        }
        subprocess.clear(process)
        stdoutDrain.join()
        stderrDrain.join()

        let stdoutText = stdoutDrain.snapshot()
        let stderrText = stderrDrain.snapshot()
        let payloadOK = Self.payloadBool(stdoutText, path: ["ok"])
        let ok = process.terminationStatus == 0 && payloadOK != false
        return FanControlCommandResult(
            ok: ok,
            exitCode: process.terminationStatus,
            stdout: stdoutText,
            stderr: stderrText,
            message: Self.commandMessage(
                stdout: stdoutText,
                stderr: stderrText,
                fallback: "\(executable.lastPathComponent) \(arguments.joined(separator: " ")) failed"
            )
        )
    }

    private func executableOnExpandedPath(_ name: String) -> Bool {
        MTPLXCommandBuilder.expandedPATH(environment: processEnvironment)
            .split(separator: ":")
            .map(String.init)
            .contains { directory in
                FileManager.default.isExecutableFile(
                    atPath: URL(fileURLWithPath: directory)
                        .appendingPathComponent(name)
                        .path
                )
            }
    }

    // MARK: Message extraction

    private static func installFailureMessage(stdout: String, stderr: String) -> String {
        let trimmedStdout = stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        if let data = trimmedStdout.data(using: .utf8),
           let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let message = root["message"] as? String,
           !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            return message
        }
        let trimmedStderr = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedStderr.isEmpty { return trimmedStderr }
        if !trimmedStdout.isEmpty { return trimmedStdout }
        return tr("Fan-control install failed.")
    }

    private static func commandMessage(
        stdout: String,
        stderr: String,
        fallback: String
    ) -> String {
        let trimmedStdout = stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        if let data = trimmedStdout.data(using: .utf8),
           let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        {
            for key in ["message", "error", "actionable"] {
                if let message = root[key] as? String,
                   !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                {
                    return message
                }
            }
            if let attempts = root["attempts"] as? [[String: Any]],
               let last = attempts.last,
               let stderr = last["stderr"] as? String,
               !stderr.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            {
                return stderr
            }
        }
        let trimmedStderr = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedStderr.isEmpty { return trimmedStderr }
        if !trimmedStdout.isEmpty { return trimmedStdout }
        return fallback
    }

    private static func payloadBool(_ stdout: String, path: [String]) -> Bool? {
        let trimmed = stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let data = trimmed.data(using: .utf8),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        var cursor: Any = root
        for key in path {
            guard let dict = cursor as? [String: Any],
                  let next = dict[key]
            else { return nil }
            cursor = next
        }
        return cursor as? Bool
    }
}

// The private FanControlTailBuffer that lived here moved to the shared
// SubprocessPipeDrain (SubprocessSupport.swift) when runCommand gained
// its deadline watchdog - the parsed JSON payload needs the drain's
// lossless EOF join, not a racy readabilityHandler tail.
