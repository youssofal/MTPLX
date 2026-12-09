import Foundation

public struct MTPLXSemanticVersion: Comparable, Codable, Equatable, Sendable, CustomStringConvertible {
    public let components: [Int]

    public init?(_ raw: String) {
        guard let token = Self.firstVersionToken(in: raw) else { return nil }
        let parts = token.split(separator: ".").compactMap { Int($0) }
        guard parts.count >= 2 else { return nil }
        self.components = parts
    }

    public var description: String {
        components.map(String.init).joined(separator: ".")
    }

    public static func < (lhs: Self, rhs: Self) -> Bool {
        let count = max(lhs.components.count, rhs.components.count)
        for index in 0..<count {
            let left = index < lhs.components.count ? lhs.components[index] : 0
            let right = index < rhs.components.count ? rhs.components[index] : 0
            if left != right { return left < right }
        }
        return false
    }

    public static func == (lhs: Self, rhs: Self) -> Bool {
        !(lhs < rhs) && !(rhs < lhs)
    }

    private static func firstVersionToken(in raw: String) -> String? {
        let separators = CharacterSet.alphanumerics
            .union(CharacterSet(charactersIn: ".-+"))
            .inverted
        for token in raw.components(separatedBy: separators) {
            var candidate = token.trimmingCharacters(in: CharacterSet(charactersIn: "vV"))
            if let suffixIndex = candidate.firstIndex(where: { !($0.isNumber || $0 == ".") }) {
                candidate = String(candidate[..<suffixIndex])
            }
            let dotCount = candidate.filter { $0 == "." }.count
            if dotCount >= 1,
               candidate.split(separator: ".").allSatisfy({ Int($0) != nil }) {
                return candidate
            }
        }
        return nil
    }
}

public struct MTPLXReleaseManifest: Decodable, Equatable, Sendable {
    public var appVersion: String
    public var appBuild: String
    public var minimumCLIVersion: String
    public var recommendedCLIVersion: String
    public var dmgURL: URL
    public var dmgSHA256: String
    public var pypiVersion: String
    public var homebrewFormulaVersion: String
    public var releaseNotesURL: URL
    public var publishedAt: Date?

    enum CodingKeys: String, CodingKey {
        case appVersion = "app_version"
        case appBuild = "app_build"
        case minimumCLIVersion = "minimum_cli_version"
        case recommendedCLIVersion = "recommended_cli_version"
        case dmgURL = "dmg_url"
        case dmgSHA256 = "dmg_sha256"
        case pypiVersion = "pypi_version"
        case homebrewFormulaVersion = "homebrew_formula_version"
        case releaseNotesURL = "release_notes_url"
        case publishedAt = "published_at"
    }

    public static func decode(_ data: Data) throws -> Self {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(Self.self, from: data)
    }
}

public enum MTPLXRuntimeInstallKind: String, Equatable, Sendable {
    case appOwned
    case homebrew
    case sourceCheckout
    case pipLike
    case custom
    case missing

    public var displayName: String {
        switch self {
        case .appOwned: return tr("App-managed")
        case .homebrew: return tr("Homebrew")
        case .sourceCheckout: return tr("Source checkout")
        case .pipLike: return tr("Python")
        case .custom: return tr("Custom")
        case .missing: return tr("Missing")
        }
    }
}

public enum MTPLXRuntimeUpdateAction: Equatable, Sendable {
    case useExisting
    case installHomebrew
    case updateBundledRequired
    case updateHomebrewRequired
    case updateHomebrewRecommended
    case manualUpdateRequired(command: String)
    case homebrewRequired
}

public struct MTPLXRuntimeUpdateSnapshot: Equatable, Sendable {
    public var appVersion: String
    public var appBuild: String
    public var cliVersion: String?
    public var cliPath: String?
    public var cliInstallKind: MTPLXRuntimeInstallKind
    public var latestAppVersion: String?
    public var minimumCLIVersion: String?
    public var recommendedCLIVersion: String?
    public var action: MTPLXRuntimeUpdateAction
    public var title: String
    public var detail: String

    public var canUpdateRuntime: Bool {
        switch action {
        case .installHomebrew, .updateBundledRequired, .updateHomebrewRequired, .updateHomebrewRecommended:
            return true
        default:
            return false
        }
    }
}

public enum MTPLXRuntimeUpdateError: Error, LocalizedError, Equatable, Sendable {
    case manualUpdateRequired(command: String)
    case homebrewRequired

    public var errorDescription: String? {
        switch self {
        case .manualUpdateRequired(let command):
            return tr("This MTPLX runtime is too old, but it is not managed by Homebrew. Update it manually, then press Retry: %@", command)
        case .homebrewRequired:
            return tr("MTPLX runtime is missing and Homebrew was not found. Install Homebrew from brew.sh, then press Retry.")
        }
    }
}

public struct MTPLXRuntimeUpdateService: Sendable {
    public static let defaultManifestURL = URL(string: "https://mtplx.com/releases/latest.json")!

    /// The published manifest is advisory (it feeds the runtime status
    /// card), so its fetch is allowed a few seconds and no more. A Mac
    /// behind a captive portal or firewall must see the card say
    /// "couldn't check", not sit on a request for a minute.
    public static let manifestRequestTimeout: TimeInterval = 3

    /// Ephemeral session for the manifest: no cache, no cookies, and both
    /// the per-request and whole-resource timeouts bounded to
    /// `manifestRequestTimeout` so a silent or unroutable host gives up
    /// on time. Shared across service values; a session is meant to be
    /// reused, and every fetch is a one-shot GET of one small file.
    public static let manifestSession: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = manifestRequestTimeout
        configuration.timeoutIntervalForResource = manifestRequestTimeout
        configuration.waitsForConnectivity = false
        return URLSession(configuration: configuration)
    }()

    public var manifestURL: URL
    public var environment: [String: String]
    public var session: URLSession

    public init(
        manifestURL: URL = Self.defaultManifestURL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        session: URLSession = Self.manifestSession
    ) {
        self.manifestURL = manifestURL
        self.environment = environment
        self.session = session
    }

    public func fetchManifest() async throws -> MTPLXReleaseManifest {
        let (data, response) = try await session.data(from: manifestURL)
        if let http = response as? HTTPURLResponse,
           !(200..<300).contains(http.statusCode) {
            throw URLError(.badServerResponse)
        }
        return try MTPLXReleaseManifest.decode(data)
    }

    public func snapshot(manifest: MTPLXReleaseManifest? = nil) -> MTPLXRuntimeUpdateSnapshot {
        Self.snapshot(manifest: manifest, environment: environment)
    }

    public func refreshSnapshot() async -> MTPLXRuntimeUpdateSnapshot {
        let manifest = try? await fetchManifest()
        return snapshot(manifest: manifest)
    }

    /// The runtime a daemon launch runs on, decided from local state only:
    /// the wheel this bundle ships and the app-owned venv installed from
    /// it (a fast no-op when they already match, a reinstall when the app
    /// moved ahead of the venv, and the version-floor check for a
    /// user-managed CLI when the bundle ships no wheel). The published
    /// manifest is never consulted here - Play, Restart and first launch
    /// must not wait on the network, and the runtime card refreshes from
    /// the manifest in the background instead. Blocking work (version
    /// probe, pip install) runs on the caller's non-main executor because
    /// this is a nonisolated async function.
    ///
    /// `status` receives the installer's localization keys, so a launch
    /// that waits on an install can say so.
    public func prepareRuntimeForLaunch(
        status: (@Sendable (String) -> Void)? = nil
    ) async throws -> URL {
        try MTPLXRuntimeBootstrapper(environment: environment).installOrUpdate(status: status)
    }

    public static func snapshot(
        manifest: MTPLXReleaseManifest?,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> MTPLXRuntimeUpdateSnapshot {
        let appVersion = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "unknown"
        let appBuild = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "unknown"
        let brewAvailable = MTPLXCommandBuilder.resolveHomebrewExecutable(environment: environment) != nil

        guard let executable = try? MTPLXCommandBuilder.resolveInstalledExecutable(environment: environment) else {
            let wheelAvailable = MTPLXCommandBuilder.bundledRuntimeWheelPath(environment: environment) != nil
            let action: MTPLXRuntimeUpdateAction = wheelAvailable
                ? .updateBundledRequired
                : (brewAvailable ? .installHomebrew : .homebrewRequired)
            return MTPLXRuntimeUpdateSnapshot(
                appVersion: appVersion,
                appBuild: appBuild,
                cliVersion: nil,
                cliPath: nil,
                cliInstallKind: .missing,
                latestAppVersion: manifest?.appVersion,
                minimumCLIVersion: manifest?.minimumCLIVersion,
                recommendedCLIVersion: manifest?.recommendedCLIVersion,
                action: action,
                title: tr("Runtime missing"),
                detail: wheelAvailable
                    ? "MTPLX can install its bundled runtime automatically."
                    : (brewAvailable
                        ? "MTPLX can install the command-line runtime with Homebrew."
                        : "Install Homebrew from brew.sh, then press Retry.")
            )
        }

        let version = runtimeVersion(executableURL: executable, environment: environment)
        let kind = installKind(for: executable, environment: environment)
        let action = manifest.map {
            Self.action(
                version: version,
                installKind: kind,
                manifest: $0,
                hasHomebrew: brewAvailable
            )
        } ?? .useExisting

        return MTPLXRuntimeUpdateSnapshot(
            appVersion: appVersion,
            appBuild: appBuild,
            cliVersion: version,
            cliPath: executable.path,
            cliInstallKind: kind,
            latestAppVersion: manifest?.appVersion,
            minimumCLIVersion: manifest?.minimumCLIVersion,
            recommendedCLIVersion: manifest?.recommendedCLIVersion,
            action: action,
            title: title(for: action),
            detail: detail(for: action, kind: kind, manifest: manifest)
        )
    }

    public static func action(
        version: String?,
        installKind: MTPLXRuntimeInstallKind,
        manifest: MTPLXReleaseManifest,
        hasHomebrew: Bool
    ) -> MTPLXRuntimeUpdateAction {
        guard let current = version.flatMap(MTPLXSemanticVersion.init) else {
            return updateAction(for: installKind)
        }
        let minimum = MTPLXSemanticVersion(manifest.minimumCLIVersion)
        let recommended = MTPLXSemanticVersion(manifest.recommendedCLIVersion)
        if let minimum, current < minimum {
            return updateAction(for: installKind)
        }
        if let recommended, current < recommended, installKind == .homebrew, hasHomebrew {
            return .updateHomebrewRecommended
        }
        return .useExisting
    }

    /// The action that brings a runtime of `installKind` back above the
    /// compatibility floor. App-owned venvs reinstall from the bundled
    /// wheel, Homebrew installs upgrade through brew, and everything else
    /// is the user's own to update.
    private static func updateAction(for installKind: MTPLXRuntimeInstallKind) -> MTPLXRuntimeUpdateAction {
        switch installKind {
        case .appOwned:
            return .updateBundledRequired
        case .homebrew:
            return .updateHomebrewRequired
        case .sourceCheckout, .pipLike, .custom, .missing:
            return .manualUpdateRequired(command: manualUpdateCommand(for: installKind))
        }
    }

    public static func installKind(
        for executableURL: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> MTPLXRuntimeInstallKind {
        if let override = environment["MTPLX_APP_FAKE_INSTALL_KIND"],
           let kind = MTPLXRuntimeInstallKind(rawValue: override) {
            return kind
        }
        let resolved = executableURL.resolvingSymlinksInPath().path
        let appRuntimeBin = MTPLXCommandBuilder.appRuntimeBinDirectory(environment: environment)
        let appRuntimePrefixes = Set([
            appRuntimeBin,
            URL(fileURLWithPath: appRuntimeBin).resolvingSymlinksInPath().path,
        ])
        if appRuntimePrefixes.contains(where: { prefix in
            executableURL.path.hasPrefix(prefix + "/") || resolved.hasPrefix(prefix + "/")
        }) {
            return .appOwned
        }
        if MTPLXCommandBuilder.isDevelopmentWrapperPath(resolved) {
            return .sourceCheckout
        }
        if resolved.contains("/opt/homebrew/") || resolved.contains("/usr/local/Homebrew/")
            || resolved.contains("/usr/local/Cellar/mtplx/")
            || resolved == "/usr/local/bin/mtplx"
            || resolved == "/opt/homebrew/bin/mtplx" {
            return .homebrew
        }
        if resolved.contains("/.local/bin/") || resolved.contains("/site-packages/") {
            return .pipLike
        }
        return .custom
    }

    public static func runtimeVersion(
        executableURL: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String? {
        let process = Process()
        process.executableURL = executableURL
        process.arguments = ["--version"]
        var env = environment
        env["PATH"] = MTPLXCommandBuilder.expandedPATH(environment: environment)
        process.environment = MTPLXCommandBuilder.pythonBytecodeSafeEnvironment(
            environment: env
        )
        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr
        let watchdog = SubprocessWatchdog(process)
        do {
            try process.run()
        } catch {
            return nil
        }
        // A version probe must never wedge its caller (#158): a hung
        // CLI (Gatekeeper stall, dead NFS home) reads as "version
        // unknown", not an infinite wait - RuntimeSetupService calls
        // this during onboarding. 30s covers a cold first exec of the
        // Python entry point.
        let stdoutDrain = SubprocessPipeDrain(stdout)
        let stderrDrain = SubprocessPipeDrain(stderr)
        guard watchdog.wait(for: process, timeout: 30) else {
            return nil
        }
        stdoutDrain.join()
        stderrDrain.join()
        var data = stdoutDrain.snapshotData()
        data.append(stderrDrain.snapshotData())
        let output = String(data: data, encoding: .utf8) ?? ""
        return MTPLXSemanticVersion(output)?.description
    }

    private static func title(for action: MTPLXRuntimeUpdateAction) -> String {
        switch action {
        case .useExisting: return tr("Runtime ready")
        case .installHomebrew: return tr("Install runtime")
        case .updateBundledRequired: return tr("Runtime update required")
        case .updateHomebrewRequired: return tr("Runtime update required")
        case .updateHomebrewRecommended: return tr("Runtime update available")
        case .manualUpdateRequired: return tr("Manual runtime update required")
        case .homebrewRequired: return tr("Homebrew required")
        }
    }

    private static func detail(
        for action: MTPLXRuntimeUpdateAction,
        kind: MTPLXRuntimeInstallKind,
        manifest: MTPLXReleaseManifest?
    ) -> String {
        switch action {
        case .useExisting:
            if manifest == nil {
                return tr("Couldn't check the latest release, but the installed runtime is usable.")
            }
            return tr("App and runtime are compatible.")
        case .installHomebrew:
            return tr("MTPLX can install the command-line runtime with Homebrew.")
        case .updateBundledRequired:
            return tr("MTPLX reinstalls its app-managed runtime from the bundled wheel automatically.")
        case .updateHomebrewRequired:
            return tr("The installed Homebrew runtime is below the compatibility floor.")
        case .updateHomebrewRecommended:
            return tr("A newer Homebrew runtime is available.")
        case .manualUpdateRequired(let command):
            return tr("%@ runtime needs a manual update: %@", kind.displayName, command)
        case .homebrewRequired:
            return tr("Install Homebrew from brew.sh, then press Retry.")
        }
    }

    private static func manualUpdateCommand(for kind: MTPLXRuntimeInstallKind) -> String {
        switch kind {
        // MTPLX is distributed through the Homebrew tap and GitHub
        // releases only - never suggest pip, even to users whose old
        // CLI arrived through pip: the PyPI name is not where updates
        // ship, so that command would install a stale or wrong build.
        case .pipLike, .sourceCheckout, .custom:
            return "brew install youssofal/mtplx/mtplx"
        case .appOwned, .homebrew, .missing:
            return "brew upgrade youssofal/mtplx/mtplx"
        }
    }
}
