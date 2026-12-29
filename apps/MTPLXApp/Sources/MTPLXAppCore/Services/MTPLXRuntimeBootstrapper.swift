import CryptoKit
import Foundation
import OSLog

public enum MTPLXRuntimeBootstrapperError: Error, LocalizedError, Sendable {
    case homebrewNotFound
    case pythonNotFound
    case commandFailed(command: String, exitCode: Int32, output: String)
    case runtimeStillMissing(output: String)
    /// The runtime shipped inside the app installed but cannot be used.
    /// `detail` is the whole sentence shown to the user.
    case bundledRuntimeUnusable(detail: String)

    public var errorDescription: String? {
        switch self {
        case .homebrewNotFound:
            return tr("Homebrew was not found, so MTPLX could not install its command-line runtime automatically. Install Homebrew from brew.sh, then press Retry.")
        case .pythonNotFound:
            return tr("Python 3.11 or newer was not found, so MTPLX could not prepare its command-line runtime. Install Homebrew from brew.sh, then press Retry.")
        case .commandFailed(let command, let exitCode, let output):
            if Self.lacksTheInternet(output) {
                return tr("MTPLX needs the internet once, for about 110 MB. Check your connection, then press Retry.")
            }
            let detail = output.trimmingCharacters(in: .whitespacesAndNewlines)
            if detail.isEmpty {
                return tr("%@ failed with exit code %@.", command, String(exitCode))
            }
            return tr("%@ failed with exit code %@: %@", command, String(exitCode), detail)
        case .runtimeStillMissing(let output):
            let detail = output.trimmingCharacters(in: .whitespacesAndNewlines)
            if detail.isEmpty {
                return tr("Homebrew finished, but MTPLX still was not available on PATH.")
            }
            return tr("Homebrew finished, but MTPLX still was not available on PATH: %@", detail)
        case .bundledRuntimeUnusable(let detail):
            return detail
        }
    }

    /// Without a network pip tries again and again, then says that it found no
    /// such package. A network that came back does not excuse a later error.
    private static func lacksTheInternet(_ output: String) -> Bool {
        func unreachable(_ text: some StringProtocol) -> Bool {
            ["Failed to resolve", "Failed to establish a new connection", "timed out. ("]
                .contains { text.contains($0) }
        }
        guard let last = output.split(separator: "\n").last(where: { $0.hasPrefix("ERROR: ") }) else {
            return unreachable(output)
        }
        return unreachable(last) || (last.contains("No matching distribution") && unreachable(output))
    }
}

public struct MTPLXRuntimeBootstrapper: Sendable {
    public static let formula = "youssofal/mtplx/mtplx"
    private static let logger = Logger(subsystem: "com.mtplx.app", category: "RuntimeBootstrapper")

    public init(environment: [String: String] = ProcessInfo.processInfo.environment) {
        self.environment = environment
    }

    private let environment: [String: String]

    /// One install at a time in this process. Play, the model update check,
    /// a pack download and the tuner all call `installOrUpdate`, and on the
    /// first launch after an app update every one of them finds the same
    /// stale venv: two `pip install` runs in one `site-packages` tear it.
    private static let installGate = NSLock()

    /// The lock file two copies of the app share, beside the venv it guards.
    static func installLockURL(environment: [String: String]) -> URL {
        URL(fileURLWithPath: MTPLXCommandBuilder.appRuntimeDirectory(environment: environment))
            .deletingLastPathComponent()
            .appendingPathComponent("runtime-install.lock")
    }

    /// Status callbacks carry English localization keys, never rendered text.
    ///
    /// Serialized: a second caller waits for the first and then finds the
    /// venv it installed, so it returns without installing anything.
    public func installOrUpdate(status: (@Sendable (String) -> Void)? = nil) throws -> URL {
        if !Self.installGate.try() {
            status?("Waiting for the MTPLX runtime install to finish")
            Self.installGate.lock()
        }
        defer { Self.installGate.unlock() }
        // The advisory lock covers a second copy of the app on the same
        // venv. Close-on-exec keeps it out of every child, so a daemon can
        // never hold it. A lock file that cannot be opened is not a reason
        // to refuse an install: the process gate above still holds.
        let lockURL = Self.installLockURL(environment: environment)
        try? FileManager.default.createDirectory(
            at: lockURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let lockFile = open(lockURL.path, O_CREAT | O_RDWR | O_CLOEXEC, 0o644)
        if lockFile >= 0, flock(lockFile, LOCK_EX | LOCK_NB) != 0 {
            status?("Waiting for the MTPLX runtime install to finish")
            flock(lockFile, LOCK_EX)
        }
        defer {
            if lockFile >= 0 {
                flock(lockFile, LOCK_UN)
                close(lockFile)
            }
        }
        return try installOrUpdateLocked(status: status)
    }

    private func installOrUpdateLocked(status: (@Sendable (String) -> Void)?) throws -> URL {
        status?("Checking MTPLX runtime")
        let minimumVersion = minimumRuntimeVersion()
        let bundledWheel = MTPLXCommandBuilder.bundledRuntimeWheelPath(environment: environment)
        // When this bundle ships a wheel, the engine is always the
        // app-owned venv. A user-managed mtplx on PATH (pip user-site,
        // old source install) that happens to satisfy the version
        // floor must never be adopted as the engine: its Python and
        // dependency state are unknown, and on first run - before the
        // app venv exists - it would otherwise win the PATH walk and
        // every later model load runs in an environment we never
        // installed. PATH installs remain the user's; onboarding's
        // CLI row reports them separately.
        if let existing = try? MTPLXCommandBuilder.resolveInstalledExecutable(environment: environment),
           runtime(existing, satisfies: minimumVersion),
           bundledWheel == nil || isAppManagedRuntime(existing),
           installedRuntimeMatchesBundledWheel(installedExecutable: existing) {
            // The version floor and wheel fingerprint prove which bytes are
            // installed, not that they can run: a torn dependency upgrade or
            // a foreign pip session can leave mlx's native extension unable
            // to dlopen its own dylib ("Symbol not found: ..._scaled_dot_
            // product_attention..."), and the daemon then dies before
            // /health on every launch. `mtplx --version` never imports mlx,
            // so both checks above stay green, and reinstalling the app
            // cannot heal it because the venv lives in Application Support
            // with a still-matching fingerprint. Prove the imports once per
            // wheel (marker), re-prove after any daemon death (breadcrumb),
            // and rebuild the venv from scratch when the probe fails.
            if runtimeImportHealthAccepted(installedExecutable: existing) {
                return existing
            }
            if let wheel = bundledWheel {
                status?("Repairing MTPLX runtime")
                return try installBundledRuntime(
                    wheel: URL(fileURLWithPath: wheel),
                    rebuildFromScratch: true
                )
            }
        }
        if let wheel = bundledWheel {
            // A venv whose last install then failed its import check never
            // got a fingerprint, so the reuse gate above (and its rebuild)
            // is skipped for it. Installing into it again changes nothing:
            // pip reads the damaged dependency as satisfied and the same
            // import fails. Retry starts that venv over instead.
            let rebuild = Self.runtimeImportRebuildRequested(environment: environment)
            status?(rebuild ? "Repairing MTPLX runtime" : "Installing MTPLX runtime")
            return try installBundledRuntime(
                wheel: URL(fileURLWithPath: wheel),
                rebuildFromScratch: rebuild
            )
        }
        if let existing = try? MTPLXCommandBuilder.resolveInstalledExecutable(environment: environment),
           minimumVersion == nil {
            return existing
        }
        status?("Installing MTPLX runtime")
        return try installHomebrewRuntime()
    }

    /// Whether `installedExecutable` can be reused as-is for this app
    /// bundle.
    ///
    /// The version floor alone cannot see same-version rebuilds:
    /// 1.0.0 build N and build N+1 ship different wheels under one
    /// semantic version, so after an auto-update the app-managed venv
    /// would silently keep serving the old code forever. For the venv
    /// the app installed itself, the install-time fingerprint marker
    /// must match the wheel this bundle ships; runtimes the app does
    /// not manage (Homebrew/system installs) keep the version-floor
    /// contract unchanged.
    func installedRuntimeMatchesBundledWheel(installedExecutable: URL) -> Bool {
        guard let wheelPath = MTPLXCommandBuilder.bundledRuntimeWheelPath(
            environment: environment
        ) else {
            return true
        }
        let runtimeDir = URL(
            fileURLWithPath: MTPLXCommandBuilder.appRuntimeDirectory(environment: environment)
        )
        guard isAppManagedRuntime(installedExecutable) else {
            return true
        }
        guard let selected = try? selectedBundledRuntimeWheel(
            fallback: URL(fileURLWithPath: wheelPath),
            python: runtimeDir.appendingPathComponent("bin/python")
        ), let bundled = try? Self.wheelFingerprint(of: selected) else {
            return false
        }
        return bundled == Self.recordedWheelFingerprint(runtimeDir: runtimeDir)
    }

    /// Whether `executable` resolves into the app-owned runtime venv.
    func isAppManagedRuntime(_ executable: URL) -> Bool {
        let managed = URL(
            fileURLWithPath: MTPLXCommandBuilder.appRuntimeDirectory(environment: environment)
        )
        .appendingPathComponent("bin")
        .appendingPathComponent("mtplx")
        .resolvingSymlinksInPath()
        return executable.resolvingSymlinksInPath().path == managed.path
    }

    /// Beside the bundled wheel: one exact version for each dependency.
    static let testedVersionsName = "tested-versions.txt"

    /// SHA-256 of the wheel file, hex-encoded.
    static func wheelFingerprint(of wheel: URL) throws -> String {
        let data = try Data(contentsOf: wheel, options: .mappedIfSafe)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Marker recording which bundled wheel the app-managed venv was
    /// installed from. It lives inside the venv so it travels and dies
    /// with the install it describes.
    static func wheelFingerprintMarkerURL(runtimeDir: URL) -> URL {
        runtimeDir.appendingPathComponent("bundled-wheel.sha256")
    }

    static func recordedWheelFingerprint(runtimeDir: URL) -> String? {
        guard let raw = try? String(
            contentsOf: wheelFingerprintMarkerURL(runtimeDir: runtimeDir),
            encoding: .utf8
        ) else {
            return nil
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// Best-effort: a missing marker only costs one redundant
    /// reinstall on the next launch, while failing the install over it
    /// would cost a working runtime.
    static func recordWheelFingerprint(for wheel: URL, runtimeDir: URL) {
        guard let fingerprint = try? wheelFingerprint(of: wheel) else { return }
        try? fingerprint.write(
            to: wheelFingerprintMarkerURL(runtimeDir: runtimeDir),
            atomically: true,
            encoding: .utf8
        )
    }

    // MARK: - Runtime import health (self-healing venv)

    /// What a daemon launch needs to run at full speed. `mlx.core` is the
    /// native-extension pair (core.cpython-*.so ↔ libmlx dylib) that a torn
    /// upgrade or a foreign pip session leaves mismatched; `mtplx` catches a
    /// gutted package install. The last statement loads the compiled engine
    /// and runs its start check, the one the server runs before it serves:
    /// an engine built for another MLX, one that fails its self check, or
    /// one whose file is gone leaves the imports green and the server on
    /// the slower MLX path.
    ///
    /// The start check is safe beside a running model: it takes MLX's Metal
    /// device from one 64-byte buffer, frees it, and opens a command queue.
    /// It loads no weights and submits no GPU work.
    static let importHealthProbeSource =
        "import sys, mlx.core, mtplx; from mtplx.engine import runtime; "
        + "sys.exit(0 if runtime.available() else '\(engineUnavailableMarker)' + runtime.unavailable())"

    /// What the probe's last line starts with when the imports work and the
    /// compiled engine does not load.
    static let engineUnavailableMarker = "native engine unavailable: "

    /// What the probe found.
    enum ProbeResult: Equatable {
        case healthy
        /// The imports fail: the daemon would die before `/health`.
        case importFailed(output: String)
        /// The imports work and the compiled engine does not load: the
        /// server would run, on the slower MLX path.
        case engineUnavailable(reason: String)
    }

    /// Whether `wheel` is built to carry the compiled engine. Every wheel a
    /// release bundle ships is a platform wheel and does. A pure-Python
    /// wheel (`py3-none-any`: a development or rehearsal build) has none,
    /// so the engine reporting itself missing there is the wheel as built.
    static func wheelShipsEngine(_ wheel: URL) -> Bool {
        !wheel.lastPathComponent.hasSuffix("-none-any.whl")
    }

    static func probeResult(failureOutput output: String) -> ProbeResult {
        let last = output
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .last { !$0.isEmpty }
        guard let last, last.hasPrefix(engineUnavailableMarker) else {
            return .importFailed(output: output)
        }
        return .engineUnavailable(reason: String(last.dropFirst(engineUnavailableMarker.count)))
    }

    /// Marker recording the wheel whose compiled engine still would not load
    /// after a reinstall, and why. With it the venv is reused as it is: the
    /// same wheel on the same Mac fails the same way, so rebuilding again
    /// would cost minutes and a download on every launch. It lives inside
    /// the venv, so a new wheel or a rebuild starts without it.
    static func engineUnavailableMarkerURL(runtimeDir: URL) -> URL {
        runtimeDir.appendingPathComponent("native-engine-unavailable.txt")
    }

    /// The reason recorded for `fingerprint`, nil when its engine loads (or
    /// has not been tried).
    static func recordedEngineUnavailable(fingerprint: String, runtimeDir: URL) -> String? {
        guard let raw = try? String(
            contentsOf: engineUnavailableMarkerURL(runtimeDir: runtimeDir),
            encoding: .utf8
        ) else {
            return nil
        }
        let lines = raw.split(whereSeparator: \.isNewline).map(String.init)
        guard lines.first == fingerprint else { return nil }
        return lines.dropFirst().first ?? ""
    }

    static func recordEngineUnavailable(reason: String, fingerprint: String, runtimeDir: URL) {
        try? "\(fingerprint)\n\(reason)\n".write(
            to: engineUnavailableMarkerURL(runtimeDir: runtimeDir),
            atomically: true,
            encoding: .utf8
        )
    }

    /// Marker recording the wheel fingerprint whose venv passed the
    /// import probe. Lives inside the venv so it dies with the install
    /// it vouches for (a `--clear` rebuild wipes it).
    static func importHealthMarkerURL(runtimeDir: URL) -> URL {
        runtimeDir.appendingPathComponent("runtime-import-health.sha256")
    }

    static func recordedImportHealth(runtimeDir: URL) -> String? {
        guard let raw = try? String(
            contentsOf: importHealthMarkerURL(runtimeDir: runtimeDir),
            encoding: .utf8
        ) else {
            return nil
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    static func recordImportHealth(fingerprint: String, runtimeDir: URL) {
        try? fingerprint.write(
            to: importHealthMarkerURL(runtimeDir: runtimeDir),
            atomically: true,
            encoding: .utf8
        )
    }

    /// Breadcrumb requesting a full import re-probe on the next launch.
    /// Written when a daemon dies before /health became ready; lives
    /// beside the venv (not inside it) so a rebuild starts from a clean
    /// slate and clearing is always an explicit act after the probe ran.
    static func importRecheckRequestURL(environment: [String: String]) -> URL {
        URL(fileURLWithPath: MTPLXCommandBuilder.appRuntimeDirectory(environment: environment))
            .deletingLastPathComponent()
            .appendingPathComponent("runtime-import-recheck")
    }

    /// Called by the launch failure path: a daemon that exits before
    /// /health may be sitting on a venv that can no longer import mlx.
    /// The next `installOrUpdate` re-probes and rebuilds if broken.
    public static func requestRuntimeImportRecheck(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        let url = importRecheckRequestURL(environment: environment)
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try? Data("a daemon launch died before /health; verify runtime imports before the next launch\n".utf8)
            .write(to: url, options: .atomic)
    }

    static func clearRuntimeImportRecheck(environment: [String: String]) {
        try? FileManager.default.removeItem(
            at: importRecheckRequestURL(environment: environment)
        )
    }

    /// Breadcrumb left when a venv was installed and then failed its import
    /// check: the next install must start that venv over. Beside the venv,
    /// like the recheck request, so the rebuild itself cannot erase it
    /// before the rebuilt venv has passed the check.
    static func importRebuildRequestURL(environment: [String: String]) -> URL {
        URL(fileURLWithPath: MTPLXCommandBuilder.appRuntimeDirectory(environment: environment))
            .deletingLastPathComponent()
            .appendingPathComponent("runtime-import-rebuild")
    }

    static func runtimeImportRebuildRequested(environment: [String: String]) -> Bool {
        FileManager.default.fileExists(atPath: importRebuildRequestURL(environment: environment).path)
    }

    static func requestRuntimeImportRebuild(environment: [String: String]) {
        let url = importRebuildRequestURL(environment: environment)
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try? Data("the runtime installed and then failed its import check; rebuild the venv from scratch\n".utf8)
            .write(to: url, options: .atomic)
    }

    static func clearRuntimeImportRebuild(environment: [String: String]) {
        try? FileManager.default.removeItem(at: importRebuildRequestURL(environment: environment))
    }

    /// MLX's macOS 26 wheels need 26.2 or later, so on 26.0 and 26.1 the
    /// import fails however the venv was built.
    static func importFailsOnThisMacOS(_ os: OperatingSystemVersion) -> Bool {
        os.majorVersion == 26 && os.minorVersion < 2
    }

    /// What a failed import check tells the user: the macOS update where
    /// that is the cause, else what the interpreter said and that Retry
    /// rebuilds the runtime. A rebuild downloads its libraries again, so
    /// the network is named as the one thing it needs.
    static func importCheckFailureDetail(
        os: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion,
        importError: String? = nil
    ) -> String {
        if importFailsOnThisMacOS(os) {
            return tr(
                "The engine needs macOS 26.2 or later; its MLX libraries do not load on macOS 26.%lld. Update macOS, then press Retry.",
                os.minorVersion
            )
        }
        guard let importError, !importError.isEmpty else {
            return tr("The engine installed, but its MLX libraries failed to load. Press Retry to rebuild the runtime from scratch; that needs network access to PyPI.")
        }
        return tr(
            "The engine installed, but its MLX libraries failed to load (%@). Press Retry to rebuild the runtime from scratch; that needs network access to PyPI.",
            importError
        )
    }

    /// The interpreter's own last line of a failed import, with the home
    /// folder shortened and the length bounded, so the setup row can show
    /// the real cause instead of a guess.
    static func importErrorSummary(_ output: String, home: String = NSHomeDirectory()) -> String? {
        let last = output
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .last { !$0.isEmpty && !$0.hasPrefix("[timed out") }
        guard var line = last else { return nil }
        if !home.isEmpty, home != "/" {
            line = line.replacingOccurrences(of: home, with: "~")
        }
        return line.count > 240 ? String(line.prefix(240)) + "…" : line
    }

    /// How the app starts Python for a check of its own. `-I` (isolated
    /// mode) ignores PYTHONPATH and user site-packages, so a check sees
    /// exactly what the daemon's hermetic launch sees. It ignores
    /// PYTHONPYCACHEPREFIX too, and this venv's standard library is the one
    /// inside the signed app, so the bytecode folder is named here: outside
    /// the app, whose signature a file of ours would break, and kept, so an
    /// engine start does not compile that library again for each check.
    static func isolatedPythonOptions(environment: [String: String]) -> [String] {
        let safe = MTPLXCommandBuilder.pythonBytecodeSafeEnvironment(environment: environment)
        return ["-I", "-X", "pycache_prefix=\(safe["PYTHONPYCACHEPREFIX"]!)"]
    }

    /// Probes the venv installed from `wheel`.
    func runtimeImportProbe(runtimeDir: URL, wheel: URL) -> ProbeResult {
        let venvPython = runtimeDir
            .appendingPathComponent("bin")
            .appendingPathComponent("python")
        do {
            _ = try run(
                executable: venvPython,
                arguments: Self.isolatedPythonOptions(environment: environment)
                    + ["-c", Self.importHealthProbeSource],
                displayCommand: "runtime python import and engine check",
                timeout: 120
            )
            return .healthy
        } catch MTPLXRuntimeBootstrapperError.commandFailed(_, _, let output) {
            let result = Self.probeResult(failureOutput: output)
            if result == .engineUnavailable(reason: "module_missing"), !Self.wheelShipsEngine(wheel) {
                return .healthy
            }
            return result
        } catch {
            return .importFailed(output: error.localizedDescription)
        }
    }

    /// Whether everything the server imports loads. The probe above, made to
    /// be quick, stops at MLX, MTPLX and the compiled engine.
    private func serverLoads(runtimeDir: URL) -> Bool {
        (try? run(
            executable: runtimeDir.appendingPathComponent("bin").appendingPathComponent("python"),
            arguments: Self.isolatedPythonOptions(environment: environment)
                + ["-c", "import uvicorn, mtplx.server.openai"],
            displayCommand: "runtime python server check",
            timeout: 300
        )) != nil
    }

    /// Reuse gate for an already-installed app-managed venv: fast-path on
    /// the recorded health marker (one stat per launch), probe on first
    /// adoption of a wheel or when a daemon death requested a recheck.
    func runtimeImportHealthAccepted(installedExecutable: URL) -> Bool {
        guard let wheelPath = MTPLXCommandBuilder.bundledRuntimeWheelPath(
            environment: environment
        ) else {
            // No wheel to rebuild from: Homebrew/system runtimes keep
            // their existing contract (doctor guides those users).
            return true
        }
        guard isAppManagedRuntime(installedExecutable) else { return true }
        let runtimeDir = URL(
            fileURLWithPath: MTPLXCommandBuilder.appRuntimeDirectory(environment: environment)
        )
        guard let selected = try? selectedBundledRuntimeWheel(
            fallback: URL(fileURLWithPath: wheelPath),
            python: runtimeDir.appendingPathComponent("bin/python")
        ) else { return false }
        let fingerprint = try? Self.wheelFingerprint(of: selected)
        let recheckRequested = FileManager.default.fileExists(
            atPath: Self.importRecheckRequestURL(environment: environment).path
        )
        if !recheckRequested,
           let fingerprint,
           Self.recordedImportHealth(runtimeDir: runtimeDir) == fingerprint {
            return true
        }
        switch runtimeImportProbe(runtimeDir: runtimeDir, wheel: selected) {
        case .healthy:
            break
        case .importFailed:
            return false
        case .engineUnavailable:
            // Rebuild once per wheel. A venv this wheel was already
            // reinstalled into, with the engine still refusing to load, is
            // kept: it serves, and the app says it is on the MLX path.
            guard let fingerprint,
                  Self.recordedEngineUnavailable(fingerprint: fingerprint, runtimeDir: runtimeDir) != nil
            else { return false }
        }
        // The last engine died before it was ready, and MLX is not why: one
        // of the server's own packages may be broken.
        if recheckRequested, !serverLoads(runtimeDir: runtimeDir) { return false }
        if let fingerprint {
            Self.recordImportHealth(fingerprint: fingerprint, runtimeDir: runtimeDir)
        }
        Self.clearRuntimeImportRecheck(environment: environment)
        return true
    }

    public func upgradeHomebrewRuntime() throws -> URL {
        guard MTPLXCommandBuilder.resolveHomebrewExecutable(environment: environment) != nil else {
            throw MTPLXRuntimeBootstrapperError.homebrewNotFound
        }
        return try runHomebrewInstallSequence(allowExistingRuntime: true)
    }

    private func installHomebrewRuntime() throws -> URL {
        guard let brew = MTPLXCommandBuilder.resolveHomebrewExecutable(environment: environment) else {
            throw MTPLXRuntimeBootstrapperError.homebrewNotFound
        }
        _ = brew
        return try runHomebrewInstallSequence(allowExistingRuntime: false)
    }

    private func runHomebrewInstallSequence(allowExistingRuntime: Bool) throws -> URL {
        guard let brew = MTPLXCommandBuilder.resolveHomebrewExecutable(environment: environment) else {
            throw MTPLXRuntimeBootstrapperError.homebrewNotFound
        }

        var lastOutput = ""
        lastOutput = try run(brew: brew, arguments: ["update"])
        if allowExistingRuntime {
            if let upgradeOutput = try? run(brew: brew, arguments: ["upgrade", Self.formula]) {
                lastOutput = upgradeOutput
            } else {
                lastOutput = try run(brew: brew, arguments: ["install", Self.formula])
            }
        } else {
            lastOutput = try run(brew: brew, arguments: ["install", Self.formula])
        }
        if let upgradeOutput = try? run(brew: brew, arguments: ["upgrade", Self.formula]) {
            lastOutput = upgradeOutput
        }
        if let linkOutput = try? run(brew: brew, arguments: ["link", "--overwrite", "mtplx"]) {
            lastOutput = linkOutput
        }

        let minimumVersion = minimumRuntimeVersion()
        if let resolved = try? resolvedInstalledRuntime(minimumVersion: minimumVersion, output: lastOutput) {
            return resolved
        }

        if let unlinkOutput = try? run(brew: brew, arguments: ["unlink", "mtplx"]) {
            lastOutput = unlinkOutput
        }
        lastOutput = try run(brew: brew, arguments: ["link", "--overwrite", "mtplx"])
        if let resolved = try? resolvedInstalledRuntime(minimumVersion: minimumVersion, output: lastOutput) {
            return resolved
        }
        throw MTPLXRuntimeBootstrapperError.runtimeStillMissing(output: lastOutput)
    }

    private func run(brew: URL, arguments: [String]) throws -> String {
        try run(
            executable: brew,
            arguments: arguments,
            displayCommand: brewCommand(arguments),
            // Formula installs legitimately take a while on cold caches;
            // still bounded so a wedged brew cannot hold the app (#158).
            timeout: 1800
        )
    }

    private func run(
        executable: URL,
        arguments: [String],
        displayCommand: String,
        timeout: TimeInterval = 900
    ) throws -> String {
        // The command a quit stops looks like one that failed. The next one,
        // the repair with `venv --clear` most of all, would run after the app
        // is gone.
        guard !AppQuitChildren.shared.isQuitting else {
            throw MTPLXRuntimeBootstrapperError.commandFailed(
                command: displayCommand,
                exitCode: -3,
                output: "MTPLX was quit"
            )
        }
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.environment = Self.hermeticSubprocessEnvironment(from: environment)

        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr

        // Deadline watchdog instead of a bare waitUntilExit: a wedged child
        // (pip stuck on an unreachable index, brew waiting on a lock) held
        // the app forever with no error surface (#158). The handler is
        // installed before run() so a fast exit cannot be missed.
        let finished = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in finished.signal() }

        do {
            try process.run()
        } catch {
            throw MTPLXRuntimeBootstrapperError.commandFailed(
                command: displayCommand,
                exitCode: -1,
                output: error.localizedDescription
            )
        }
        // Read to the end: the last line decides. An engine that refuses says
        // so there (`probeResult`), and taken for a failed import it would
        // have the whole runtime rebuilt from the network.
        let drains = [stdout, stderr].map { SubprocessPipeDrain($0, capacity: 4096) }
        func output() -> String { drains.map { $0.snapshot() }.joined() }
        // Quit stops an install in flight too. The lock above dies with the
        // app, so a `pip` left running by the quit an app update asks for
        // would install the old wheel under the new app's install.
        AppQuitChildren.shared.track(process)
        if finished.wait(timeout: .now() + timeout) == .timedOut {
            process.terminate()
            if finished.wait(timeout: .now() + 10) == .timedOut {
                kill(process.processIdentifier, SIGKILL)
                _ = finished.wait(timeout: .now() + 5)
            }
            throw MTPLXRuntimeBootstrapperError.commandFailed(
                command: displayCommand,
                exitCode: -2,
                output: output()
                    + "\n[timed out after \(Int(timeout))s and was terminated]"
            )
        }
        drains.forEach { $0.join() }
        let tail = output()
        guard process.terminationStatus == 0 else {
            throw MTPLXRuntimeBootstrapperError.commandFailed(
                command: displayCommand,
                exitCode: process.terminationStatus,
                output: tail
            )
        }
        return tail
    }

    private func brewCommand(_ arguments: [String]) -> String {
        ("brew " + arguments.joined(separator: " "))
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Environment for every bootstrap subprocess. Beyond the standard
    /// app filtering, pip must not see the user's pip configuration at
    /// all: pip reads ~/.config/pip/pip.conf (and friends) from disk,
    /// which no env blocklist can reach, and a common `user = true`
    /// there aborts every venv install with "Can not perform a
    /// '--user' install. User site-packages are not visible in this
    /// virtualenv." Pointing PIP_CONFIG_FILE at /dev/null disables
    /// config-file loading - the same technique CPython's own
    /// ensurepip uses - and PIP_USER=0 pins user installs off at the
    /// env layer, which outranks any config file pip might still find.
    static func hermeticSubprocessEnvironment(
        from environment: [String: String]
    ) -> [String: String] {
        var env = MTPLXCommandBuilder.appSubprocessEnvironment(environment: environment)
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        env["PIP_CONFIG_FILE"] = "/dev/null"
        env["PIP_USER"] = "0"
        return env
    }

    func selectedBundledRuntimeWheel(fallback: URL, python: URL) throws -> URL {
        var isDirectory: ObjCBool = false
        guard fallback.pathExtension == "whl",
              FileManager.default.fileExists(atPath: fallback.path, isDirectory: &isDirectory),
              !isDirectory.boolValue else {
            throw MTPLXRuntimeBootstrapperError.bundledRuntimeUnusable(
                detail: "Bundled fallback runtime wheel was not found: \(fallback.path)"
            )
        }
        let resources = fallback.deletingLastPathComponent()
        let native = resources.appendingPathComponent("Native", isDirectory: true)
        guard FileManager.default.fileExists(atPath: native.path) else { return fallback }
        do {
            let contents = try FileManager.default.contentsOfDirectory(
                at: native, includingPropertiesForKeys: nil
            )
            guard contents.contains(where: { $0.pathExtension == "whl" }) else {
                return fallback
            }
            // Run against the actual venv, so pip's tags cover its Python ABI,
            // CPU and macOS version. Unsupported cells retain the pure wheel.
            let output = try run(
                executable: python,
                arguments: Self.isolatedPythonOptions(environment: environment)
                    + [resources.appendingPathComponent("select_runtime_wheel.py").path, fallback.path, native.path],
                displayCommand: "Selecting compatible bundled MTPLX runtime"
            )
            let selected = URL(fileURLWithPath: output.trimmingCharacters(in: .whitespacesAndNewlines))
            guard selected.pathExtension == "whl",
                  FileManager.default.fileExists(atPath: selected.path, isDirectory: &isDirectory),
                  !isDirectory.boolValue else {
                throw MTPLXRuntimeBootstrapperError.runtimeStillMissing(
                    output: "Compatible bundled runtime was not found: \(output)"
                )
            }
            return selected
        } catch {
            // Native selection is optional. Keep the known bundled runtime
            // usable while recording the failure; installation/import errors
            // still propagate, and fingerprinting uses this exact fallback.
            Self.logger.error("Native wheel selection failed; using bundled pure wheel: \(error.localizedDescription, privacy: .public)")
            return fallback
        }
    }

    private func installBundledRuntime(wheel fallback: URL, rebuildFromScratch: Bool = false) throws -> URL {
        let runtimeDir = URL(fileURLWithPath: MTPLXCommandBuilder.appRuntimeDirectory(environment: environment))
        try FileManager.default.createDirectory(
            at: runtimeDir.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let python = try resolvePythonExecutable()
        try createRuntimeVenv(python: python, runtimeDir: runtimeDir, forceClear: rebuildFromScratch)
        let venvPython = runtimeDir.appendingPathComponent("bin").appendingPathComponent("python")
        // Best effort: the venv's ensurepip pip is already new enough
        // to install the bundled wheel, so a PyPI hiccup or blocked
        // network here must not fail first-run setup - the wheel
        // install below is the step that actually gates readiness.
        //
        // `--no-compile`, here and below: compiling 6,000 files was most of
        // the wait. The first start compiles the quarter it loads, and keeps
        // that.
        _ = try? run(
            executable: venvPython,
            arguments: ["-m", "pip", "install", "--no-compile", "--retries", "1", "-U", "pip"],
            displayCommand: "runtime python -m pip install -U pip"
        )
        let wheel = try selectedBundledRuntimeWheel(fallback: fallback, python: venvPython)
        // The versions this release was tested with (uv.lock). Left to itself,
        // pip renews nothing an owner already has, and gives a new one what
        // PyPI got this morning: one such day broke every new install (#136).
        let testedVersions = fallback.deletingLastPathComponent().appendingPathComponent(Self.testedVersionsName)
        let pins = FileManager.default.fileExists(atPath: testedVersions.path) ? ["-c", testedVersions.path] : []
        var failure: Error?
        for versions in pins.isEmpty ? [[]] : [pins, []] {
            do {
                _ = try run(
                    executable: venvPython,
                    arguments: ["-m", "pip", "install", "--no-compile", "-U", "\(wheel.path)[server]"] + versions,
                    displayCommand: "runtime python -m pip install -U bundled MTPLX"
                )
                failure = nil
                break
            } catch {
                Self.logger.error("Dependencies not installed: \(error.localizedDescription, privacy: .private)")
                failure = error
            }
        }
        // pip skips a wheel whose version matches the installed one,
        // so -U alone is a no-op for same-version rebuilds - exactly
        // the case the fingerprint marker exists to catch. Force the
        // package itself back to this bundle's bytes; this step needs
        // no network and unpacks one wheel.
        _ = try run(
            executable: venvPython,
            arguments: ["-m", "pip", "install", "--no-compile", "--force-reinstall", "--no-deps", wheel.path],
            displayCommand: "runtime python -m pip install --force-reinstall bundled MTPLX"
        )
        if let failure {
            // An app updated at home may start for the first time on a train.
            // The packages an owner has stay in use when engine and server
            // load with them; the next update renews them.
            guard runtimeImportProbe(runtimeDir: runtimeDir, wheel: wheel) == .healthy,
                  serverLoads(runtimeDir: runtimeDir)
            else { throw failure }
        }

        let executable = runtimeDir.appendingPathComponent("bin").appendingPathComponent("mtplx")
        guard FileManager.default.isExecutableFile(atPath: executable.path) else {
            throw MTPLXRuntimeBootstrapperError.bundledRuntimeUnusable(
                detail: "Bundled runtime install finished, but \(executable.path) was not created."
            )
        }
        let minimumVersion = minimumRuntimeVersion()
        guard runtime(executable, satisfies: minimumVersion) else {
            let observed = MTPLXRuntimeUpdateService.runtimeVersion(
                executableURL: executable,
                environment: environment
            ) ?? "unknown"
            throw MTPLXRuntimeBootstrapperError.bundledRuntimeUnusable(
                detail: "Bundled runtime installed \(observed), but \(minimumVersion?.description ?? "the required version") is required."
            )
        }
        // A fresh install must also prove the native stack imports before
        // being trusted: pip can resolve an mlx whose extension and dylib
        // disagree, and surfacing that here (with a retryable error) beats
        // a daemon that dies before /health with no explanation.
        let fingerprint = try? Self.wheelFingerprint(of: wheel)
        switch runtimeImportProbe(runtimeDir: runtimeDir, wheel: wheel) {
        case .healthy:
            try? FileManager.default.removeItem(
                at: Self.engineUnavailableMarkerURL(runtimeDir: runtimeDir)
            )
        case .engineUnavailable(let reason):
            // The package was just reinstalled from this bundle and its
            // engine still does not load, so another install changes
            // nothing. The runtime works, slower: keep it and say so
            // loudly here; the running server reports the same reason and
            // the app shows it as a notice. Refusing the runtime would
            // leave a Mac whose GPU fails the engine's self check with no
            // engine at all.
            Self.logger.error("Native engine unavailable after install; serving on the MLX path: \(reason, privacy: .public)")
            if let fingerprint {
                Self.recordEngineUnavailable(reason: reason, fingerprint: fingerprint, runtimeDir: runtimeDir)
            }
        case .importFailed(let failure):
            let os = ProcessInfo.processInfo.operatingSystemVersion
            if !Self.importFailsOnThisMacOS(os), !AppQuitChildren.shared.isQuitting {
                // No rebuild fixes a macOS that cannot load MLX, and a check
                // the quit stopped says nothing; everywhere else the next
                // Retry must not reuse this venv.
                Self.requestRuntimeImportRebuild(environment: environment)
            }
            throw MTPLXRuntimeBootstrapperError.bundledRuntimeUnusable(
                detail: Self.importCheckFailureDetail(
                    os: os,
                    importError: Self.importErrorSummary(
                        failure,
                        home: environment["HOME"] ?? NSHomeDirectory()
                    )
                )
            )
        }
        Self.recordWheelFingerprint(for: wheel, runtimeDir: runtimeDir)
        if let fingerprint {
            Self.recordImportHealth(fingerprint: fingerprint, runtimeDir: runtimeDir)
        }
        Self.clearRuntimeImportRecheck(environment: environment)
        Self.clearRuntimeImportRebuild(environment: environment)
        return executable
    }

    /// Create (or repair) the app-owned runtime venv.
    ///
    /// The venv's `bin/python3` is a symlink chain into the interpreter
    /// it was built from - usually the one shipped inside the app
    /// bundle. After an app update replaces the bundle, that chain can
    /// dangle, and a plain `python -m venv` over the corpse exits 1
    /// with "[Errno 2] No such file or directory: …/bin/python3"
    /// (issue #139). Reinstalling the app cannot fix it because the
    /// venv lives in Application Support, outside the bundle. So:
    /// rebuild with `--clear` when the existing venv python is broken,
    /// and retry once with `--clear` on any other creation failure.
    /// A healthy venv keeps the plain no-clear path so same-venv
    /// updates reuse installed dependencies (fast and offline-safe).
    func createRuntimeVenv(python: URL, runtimeDir: URL, forceClear: Bool = false) throws {
        let fileManager = FileManager.default
        // Probe bin/python - the executable the install steps below
        // actually invoke. isExecutableFile resolves symlinks, so a
        // dangling chain reads as not-executable - exactly the broken
        // state. `forceClear` is the import-health repair path: the venv
        // python runs but its site-packages are poisoned, so nothing in
        // it can be reused.
        let venvPython = runtimeDir
            .appendingPathComponent("bin")
            .appendingPathComponent("python")
        let venvBroken = fileManager.fileExists(atPath: runtimeDir.path)
            && !fileManager.isExecutableFile(atPath: venvPython.path)
        if forceClear || venvBroken {
            _ = try run(
                executable: python,
                arguments: ["-m", "venv", "--clear", runtimeDir.path],
                displayCommand: "python -m venv --clear \(runtimeDir.path)"
            )
            return
        }
        do {
            _ = try run(
                executable: python,
                arguments: ["-m", "venv", runtimeDir.path],
                displayCommand: "python -m venv \(runtimeDir.path)"
            )
        } catch {
            // `--clear` costs every package and needs a network, so an
            // environment whose own pip works is kept: the next steps renew
            // it, and the import check at the end catches one beyond repair.
            // Its own, `-v` names the folder: without `pyvenv.cfg` the venv
            // runs the app's pip, which would install into the signed bundle.
            if (try? run(
                executable: venvPython,
                arguments: ["-m", "pip", "install", "-v", "--no-index", "pip"],
                displayCommand: "runtime python -m pip install --no-index pip",
                timeout: 120
            ))?.contains(runtimeDir.path + "/lib/") == true { return }
            _ = try run(
                executable: python,
                arguments: ["-m", "venv", "--clear", runtimeDir.path],
                displayCommand: "python -m venv --clear \(runtimeDir.path)"
            )
        }
    }

    private func resolvedInstalledRuntime(
        minimumVersion: MTPLXSemanticVersion?,
        output: String
    ) throws -> URL {
        guard let resolved = try? MTPLXCommandBuilder.resolveInstalledExecutable(environment: environment) else {
            throw MTPLXRuntimeBootstrapperError.runtimeStillMissing(output: output)
        }
        guard runtime(resolved, satisfies: minimumVersion) else {
            let observed = MTPLXRuntimeUpdateService.runtimeVersion(
                executableURL: resolved,
                environment: environment
            ) ?? "unknown"
            throw MTPLXRuntimeBootstrapperError.runtimeStillMissing(
                output: "\(resolved.path) is \(observed), but \(minimumVersion?.description ?? "the required version") is required.\n\(output)"
            )
        }
        return resolved
    }

    private func minimumRuntimeVersion() -> MTPLXSemanticVersion? {
        if let raw = environment["MTPLX_APP_REQUIRED_RUNTIME_VERSION"],
           let version = MTPLXSemanticVersion(raw) {
            return version
        }
        if Bundle.main.bundleURL.pathExtension == "app",
           let raw = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String,
           let version = MTPLXSemanticVersion(raw) {
            return version
        }
        return nil
    }

    private func runtime(_ executable: URL, satisfies minimumVersion: MTPLXSemanticVersion?) -> Bool {
        guard let minimumVersion else { return true }
        guard let raw = MTPLXRuntimeUpdateService.runtimeVersion(
            executableURL: executable,
            environment: environment
        ),
            let current = MTPLXSemanticVersion(raw)
        else { return false }
        return current >= minimumVersion
    }

    func resolvePythonExecutable() throws -> URL {
        if let explicit = environment["MTPLX_APP_PYTHON_PATH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty,
           FileManager.default.isExecutableFile(atPath: explicit),
           pythonVersionOK(URL(fileURLWithPath: explicit)) {
            return URL(fileURLWithPath: explicit)
        }

        // The interpreter shipped in Contents/Resources/PythonRuntime wins
        // over anything on the system: it is version-pinned, signed with
        // the app, and exists on Macs with no Homebrew or Xcode at all. A
        // venv built from it self-heals after app moves/updates via the
        // existing version-floor reinstall.
        if let bundled = MTPLXCommandBuilder.bundledPythonExecutablePath(
            environment: environment
        ) {
            let url = URL(fileURLWithPath: bundled)
            if pythonVersionOK(url) {
                return url
            }
        }

        let names = ["python3.14", "python3.13", "python3.12", "python3.11", "python3"]
        let fixedPaths = [
            "/opt/homebrew/bin/python3.14",
            "/opt/homebrew/bin/python3.13",
            "/opt/homebrew/bin/python3.12",
            "/opt/homebrew/bin/python3.11",
            "/usr/local/bin/python3.14",
            "/usr/local/bin/python3.13",
            "/usr/local/bin/python3.12",
            "/usr/local/bin/python3.11",
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
        ]
        for path in fixedPaths {
            let url = URL(fileURLWithPath: path)
            if FileManager.default.isExecutableFile(atPath: path), pythonVersionOK(url) {
                return url
            }
        }
        for name in names {
            for directory in MTPLXCommandBuilder.expandedPATH(environment: environment).split(separator: ":").map(String.init) {
                let url = URL(fileURLWithPath: directory).appendingPathComponent(name)
                if FileManager.default.isExecutableFile(atPath: url.path), pythonVersionOK(url) {
                    return url
                }
            }
        }
        throw MTPLXRuntimeBootstrapperError.pythonNotFound
    }

    private func pythonVersionOK(_ executable: URL) -> Bool {
        let process = Process()
        process.executableURL = executable
        process.arguments = ["--version"]
        process.environment = MTPLXCommandBuilder.appSubprocessEnvironment(environment: environment)
        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr
        let finished = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in finished.signal() }
        do {
            try process.run()
        } catch {
            return false
        }
        // A version probe must never wedge the install path (#158): a
        // hung interpreter (Gatekeeper stall, dead NFS home) is treated
        // as "not usable", not waited on forever.
        if finished.wait(timeout: .now() + 15) == .timedOut {
            process.terminate()
            _ = finished.wait(timeout: .now() + 5)
            return false
        }
        var data = stdout.fileHandleForReading.readDataToEndOfFile()
        data.append(stderr.fileHandleForReading.readDataToEndOfFile())
        let output = String(data: data, encoding: .utf8) ?? ""
        guard let version = MTPLXSemanticVersion(output) else { return false }
        return version >= MTPLXSemanticVersion("3.11")!
    }
}

// SubprocessTailBuffer moved to SubprocessSupport.swift, the shared
// home of the app's watchdogged-subprocess plumbing (tail buffer,
// deadline watchdog, lossless pipe drain).
