import Foundation

public enum MTPLXCommandBuilderError: Error, Equatable {
    case executableNotFound(String)
}

public struct MTPLXCommandBuilder: Sendable {
    public var environment: [String: String]
    /// The app's own argv, read for `--mtplx-app-settings`.
    public var arguments: [String]

    public static let homebrewInstallCommand = "brew install youssofal/mtplx/mtplx"
    private static let localRuntimeInfoKey = "MTPLXLocalRuntimeWrapperPath"
    private static let allowLocalRuntimeInfoKey = "MTPLXAllowLocalRuntimeWrapper"
    private static let bundledRuntimeWheelEnvKey = "MTPLX_BUNDLED_RUNTIME_WHEEL"
    private static let bundledThermalForgeEnvKey = "MTPLX_BUNDLED_THERMALFORGE"
    private static let bundledPythonEnvKey = "MTPLX_APP_BUNDLED_PYTHON"
    private static let blockedAppSubprocessEnvironmentKeys: Set<String> = [
        "CONDA_DEFAULT_ENV",
        "CONDA_PREFIX",
        "MTPLX_APP_ALLOW_SOURCE_WRAPPER",
        "MTPLX_APP_DISABLE_STANDARD_PATHS",
        "MTPLX_APP_HOMEBREW_PATH",
        "MTPLX_APP_SOURCE_WRAPPER_PATH",
        "MTPLX_FAST_MLX_SOURCE_PATH_ACTIVE",
        "PYENV_VERSION",
        "PYTHONBREAKPOINT",
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONSAFEPATH",
        "PYTHONSTARTUP",
        "PYTHONUSERBASE",
        "UV_PROJECT_ENVIRONMENT",
        "UV_PYTHON",
        "UV_PYTHON_INSTALL_DIR",
        "VIRTUAL_ENV",
    ]
    private static let blockedAppSubprocessEnvironmentPrefixes = [
        "DYLD_",
        // PIP_* vars silently rewrite pip behavior (--user, index,
        // target dirs) for the app-owned venv; the bootstrapper sets
        // the ones it actually wants after this filter.
        "PIP_",
    ]

    public init(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        arguments: [String] = CommandLine.arguments
    ) {
        self.environment = environment
        self.arguments = arguments
    }

    public static func missingRuntimeMessage() -> String {
        tr("MTPLX command-line runtime was not found. Install it with Homebrew: %@. Then relaunch MTPLX.", homebrewInstallCommand)
    }

    public static func expandedPATH(environment: [String: String] = ProcessInfo.processInfo.environment) -> String {
        searchPaths(environment: environment).joined(separator: ":")
    }

    public static func appSubprocessEnvironment(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [String: String] {
        var env = environment.filter { key, _ in
            guard !blockedAppSubprocessEnvironmentKeys.contains(key) else {
                return false
            }
            return !blockedAppSubprocessEnvironmentPrefixes.contains { key.hasPrefix($0) }
        }
        env["PATH"] = expandedPATH(environment: environment)
        env["MTPLX_DISABLE_FAST_MLX_AUTODISCOVERY"] = "1"
        if let bundledRuntimeWheel = Self.bundledRuntimeWheelPath(environment: environment) {
            env[bundledRuntimeWheelEnvKey] = bundledRuntimeWheel
        }
        if let bundledThermalForge = Self.bundledThermalForgePath() {
            env[bundledThermalForgeEnvKey] = bundledThermalForge
        }
        return pythonBytecodeSafeEnvironment(environment: env)
    }

    /// Preserve a subprocess's caller-owned environment while ensuring an
    /// app-owned Python interpreter cannot mutate the signed application.
    /// Call sites that intentionally need broader developer, Forge, or
    /// publishing variables use this narrower helper instead of the full app
    /// subprocess sanitizer above.
    static func pythonBytecodeSafeEnvironment(
        environment: [String: String]
    ) -> [String: String] {
        var env = environment
        // The bundled interpreter lives inside the signed app. CPython would
        // otherwise create or refresh stdlib __pycache__ files there during
        // first-run venv setup, invalidating the app's code signature. Keep
        // bytecode caching enabled for fast launches, but route every app-
        // spawned Python process to the user's disposable cache directory.
        let home = environment["HOME"].flatMap { $0.isEmpty ? nil : $0 }
            ?? NSHomeDirectory()
        env["PYTHONPYCACHEPREFIX"] = URL(fileURLWithPath: home)
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("Caches", isDirectory: true)
            .appendingPathComponent("MTPLX", isDirectory: true)
            .appendingPathComponent("PythonBytecode", isDirectory: true)
            .path
        return env
    }

    /// The concrete profile a fresh user should measure and then run for a
    /// model. Keeping onboarding tune on this resolver prevents its benchmark
    /// from selecting a depth under the legacy Burst lane and then launching
    /// the finished daemon under a different profile. Families without a
    /// measured preset fall back to "sustained" - the same default the
    /// engine resolves for non-flagship models when no --profile is given.
    public static func recommendedProfile(
        for model: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String {
        let preset = TargetPreset.preset(
            for: nil,
            processEnvironment: environment
        ).applyingModelDefaults(
            for: model,
            processEnvironment: environment
        )
        return preset.profile.flatMap(MTPLXAppConfiguration.launchableProfile) ?? "sustained"
    }

    public static func resolveHomebrewExecutable(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL? {
        if let explicit = environment["MTPLX_APP_HOMEBREW_PATH"] {
            let trimmed = explicit.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            return FileManager.default.isExecutableFile(atPath: trimmed)
                ? URL(fileURLWithPath: trimmed)
                : nil
        }
        for path in searchPaths(environment: environment) {
            let candidate = URL(fileURLWithPath: path).appendingPathComponent("brew").path
            if FileManager.default.isExecutableFile(atPath: candidate) {
                return URL(fileURLWithPath: candidate)
            }
        }
        return nil
    }

    public static func resolveInstalledExecutable(
        explicitPath: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        allowDevelopmentWrapper: Bool = false
    ) throws -> URL {
        let sourceWrapperAllowed = Self.developmentWrapperAllowed(
            environment: environment,
            explicitAllow: allowDevelopmentWrapper
        )
        if let explicitPath, !explicitPath.isEmpty {
            if sourceWrapperAllowed || !isDevelopmentWrapper(explicitPath) {
                return URL(fileURLWithPath: explicitPath)
            }
        }
        // A bundle that explicitly opts into a local wrapper is a QA/dev
        // artifact whose whole purpose is to exercise those exact source
        // bytes. Let that deliberate contract outrank app-owned and Homebrew
        // runtimes left by the public app. Release bundles never set the
        // allow key, so their app-managed-runtime precedence is unchanged.
        if sourceWrapperAllowed,
           let devWrapper = Self.developmentWrapper(environment: environment),
           FileManager.default.isExecutableFile(atPath: devWrapper.path)
        {
            return devWrapper
        }
        for name in ["mtplx", "MTPLX"] {
            if let path = findOnPath(
                name,
                environment: environment,
                allowDevelopmentWrapper: sourceWrapperAllowed
            ) {
                return URL(fileURLWithPath: path)
            }
        }
        throw MTPLXCommandBuilderError.executableNotFound("mtplx")
    }

    /// These local recipes have engine preflight checks even before catalog
    /// registration. The manifest selects strict checks, never grants trust.
    private static func declaresStrictPreflight(_ model: String) -> Bool {
        guard let folder = MTPLXModelOption.canonicalFolderPath(model) else { return false }
        if let pair = MTPLXModelOption.readJSONObject(at: "\(folder)/mtplx_pair.json"),
           (pair["target"] as? [String: Any])?["model_type"] as? String == "gemma4",
           (pair["assistant"] as? [String: Any])?["model_type"] as? String == "gemma4_assistant" {
            return true
        }
        if let pack = MTPLXModelOption.readJSONObject(at: "\(folder)/mtplx-pack.json"),
           pack["source"] as? String == "thinkingmachines/Inkling-2-Mini",
           let recipe = pack["recipe"] as? String,
           ["bare-speed-v2", "speed-v2"].contains(recipe),
           pack["mtplx_inkling_calibration"] is [String: Any],
           pack["mtplx_inkling_rotation"] is [String: Any] {
            return true
        }
        guard let runtime = MTPLXRuntimeMetadata.read(at: "\(folder)/mtplx_runtime.json") else { return false }
        guard runtime.archId == "qwen3-next-mtp", runtime.baseTrunk == "Qwen/Qwen3.5-4B",
              runtime.artifactRole == "forge-local" else { return false }
        if let id = runtime.publicModelID {
            return id == "Qwen3.5-4B-MTPLX-Optimized-Speed-V2-6bit"
        }
        // The original 4B downloads recorded their recipe name only in verified_on.
        let verification = runtime.rawJSON["verified_on"] as? [String: Any]
        let modelID = verification?["model"] as? String
        return modelID == "Qwen3.5-4B-MTPLX-Optimized-Speed-R2"
            || modelID == "Qwen3.5-4B-MTPLX-Optimized-Quality"
    }

    /// Build the `mtplx serve …` arg list. When `target` is provided,
    /// its preset overrides the target-owned knobs for scheduler,
    /// batching, and SSD enablement so the picker semantically matches
    /// what `mtplx start <target>` would have done. Concrete cache
    /// limits that the user sees in Settings are always passed through
    /// as-is, so the launched daemon matches the visible cap.
    ///
    /// `hasOptionalDrafter`: the pack publishes an optional block drafter
    /// (the engine's check row, `ModelUpdateInfo.offersOptionalDrafter`).
    /// The engine finds an installed one in the pack or in the shared model
    /// cache, where this builder's own look at the pack folder cannot see it.
    public func buildServeCommand(
        configuration: MTPLXAppConfiguration,
        target: LaunchTarget? = nil,
        launchID: String? = nil,
        hasOptionalDrafter: Bool = false
    ) throws -> DaemonCommand {
        let executableURL = try resolveExecutable(configuration.executablePath)
        let resolved = ResolvedDaemonArgs(
            configuration: configuration,
            target: target,
            processEnvironment: environment,
            hasOptionalDrafter: hasOptionalDrafter
        )

        // Final allowlist before argv: no config string, however it got
        // persisted, may produce a serve command argparse refuses.
        var arguments = [
            "serve",
            "--host", configuration.host,
            "--port", String(configuration.port),
            "--model", configuration.model,
        ]
        // Only an engine-launchable profile is emitted. "auto" (and any
        // unknown string) emits NO --profile: the engine is the single
        // owner of default-profile resolution - it resolves identity from
        // the artifact (#268), promotes the flagships to turbo itself,
        // and reports the resolved profile on /health. Writing
        // "--profile sustained" here read as an explicit user choice and
        // blocked that promotion for legacy hybrids and renamed model
        // dirs (F20).
        if let profile = MTPLXAppConfiguration.launchableProfile(resolved.profile) {
            arguments.append(contentsOf: ["--profile", profile])
        }
        let launchGenerationMode = MTPLXAppConfiguration.launchableGenerationMode(
            configuration.generationMode
        )
        if launchGenerationMode != "mtp" {
            arguments.append(contentsOf: ["--generation-mode", launchGenerationMode])
        }
        if !configuration.loadMTP {
            arguments.append("--no-load-mtp")
        }
        // Target-only AR models (Laguna): the engine hard-rejects MTP loads,
        // and a persisted/tuned depth or adaptive policy would fail launch.
        // Resolved once in ResolvedDaemonArgs so every app launch path agrees.
        if resolved.arOnlyModel {
            arguments.append("--no-mtp")
        }
        // Advanced override. Auto sends nothing: the engine picks, as
        // `mtplx serve` does (DFlash2 on Default where it is the default,
        // else the model's own MTP head). Native MTP sends `--speculation mtp`.
        if !resolved.arOnlyModel {
            arguments.append(contentsOf: resolved.speculationMode.cliArguments)
        }
        arguments.append(contentsOf: ["--scheduler-mode", resolved.schedulerMode])
        arguments.append(contentsOf: ["--batching-preset", resolved.batchingPreset])
        if let maxActiveRequests = resolved.maxActiveRequests, maxActiveRequests > 0 {
            arguments.append(contentsOf: ["--max-active-requests", String(maxActiveRequests)])
        }
        if let decodeBatchMax = resolved.decodeBatchMax, decodeBatchMax > 0 {
            arguments.append(contentsOf: ["--decode-batch-max", String(decodeBatchMax)])
        }
        if let batchWaitMs = resolved.batchWaitMs, batchWaitMs >= 0 {
            arguments.append(contentsOf: ["--batch-wait-ms", String(batchWaitMs)])
        }
        if let prefillChunkTokens = resolved.prefillChunkTokens, prefillChunkTokens > 0 {
            arguments.append(contentsOf: ["--prefill-chunk-tokens", String(prefillChunkTokens)])
        }
        // First-launch auto-tune writes a measured depth into
        // `lastTunedDepth`; backend launch defaults may override it
        // when the public control is not a Qwen-style depth knob. Gemma
        // assistant bundles expose the measured block size through the
        // same daemon flag, so the app must not clamp them to Qwen D3.
        if let depth = resolved.depth, !resolved.arOnlyModel {
            arguments.append(contentsOf: ["--depth", String(depth)])
        }
        if let verifyStrategy = resolved.verifyStrategy {
            arguments.append(contentsOf: ["--verify-strategy", verifyStrategy])
        }
        if let verifyCore = resolved.verifyCore {
            arguments.append(contentsOf: ["--verify-core", verifyCore])
        }
        if let mtpAdapterPath = resolved.mtpAdapterPath {
            arguments.append(contentsOf: ["--mtp-adapter", mtpAdapterPath])
        }
        if resolved.mergeMTPAdapter {
            arguments.append("--merge-mtp-adapter")
        }
        if let mtpQuantBits = resolved.mtpQuantBits {
            arguments.append(contentsOf: ["--mtp-quant-bits", String(mtpQuantBits)])
            arguments.append(contentsOf: ["--mtp-quant-group-size", String(resolved.mtpQuantGroupSize)])
            arguments.append(contentsOf: ["--mtp-quant-mode", resolved.mtpQuantMode])
        }
        // Retrieval models are additive: no flag means the endpoints answer 404
        // and the chat runtime behaves exactly as before.
        for reference in configuration.embeddingModels where !reference.trimmingCharacters(in: .whitespaces).isEmpty {
            arguments.append(contentsOf: ["--embedding-model", reference])
        }
        for reference in configuration.rerankerModels where !reference.trimmingCharacters(in: .whitespaces).isEmpty {
            arguments.append(contentsOf: ["--reranker-model", reference])
        }
        if !configuration.embeddingModels.isEmpty || !configuration.rerankerModels.isEmpty {
            arguments.append(contentsOf: [
                "--retrieval-max-resident", String(max(1, configuration.retrievalMaxResident)),
            ])
            if configuration.retrievalIdleTimeout > 0 {
                arguments.append(contentsOf: [
                    "--retrieval-idle-timeout", String(configuration.retrievalIdleTimeout),
                ])
            }
        }
        // Always pass the resolved SSD mode, including "off". Omitting
        // the flag delegates the decision to the serve CLI default,
        // which flipped from off to on in 2.0.0 (kvcache-v2) - turning
        // a user's explicit Settings "Off" into a silently-on cache
        // with default limits (issue #140). The app-daemon contract
        // must be explicit so it can never drift with CLI defaults.
        arguments.append(contentsOf: ["--ssd-session-cache", resolved.ssdSessionCache])
        // The folder with "off" too: a chat that is deleted then may still have a copy in it (#802).
        if let ssdSessionCacheDir = configuration.ssdSessionCacheDir, !ssdSessionCacheDir.isEmpty {
            arguments.append(contentsOf: ["--ssd-session-cache-dir", ssdSessionCacheDir])
        }
        if resolved.ssdSessionCache != "off" {
            let ssdMaxSize = resolved.ssdSessionCacheMaxSize
                .trimmingCharacters(in: .whitespacesAndNewlines)
            arguments.append(contentsOf: [
                "--ssd-session-cache-max-size",
                ssdMaxSize.isEmpty ? "auto" : ssdMaxSize,
            ])
            arguments.append(contentsOf: [
                "--ssd-session-cache-min-prefix-tokens",
                String(resolved.ssdSessionCacheMinPrefixTokens),
            ])
        }
        if let contextWindow = resolved.contextWindow, contextWindow > 0 {
            arguments.append(contentsOf: ["--context-window", String(contextWindow)])
        }
        if let memoryLimitFlag = MTPLXAppConfiguration.memoryLimitCLIValue(
            memoryLimitGB: configuration.memoryLimitGB,
            memoryLimitMax: configuration.memoryLimitMax
        ) {
            arguments.append(contentsOf: ["--memory-limit", memoryLimitFlag])
        }
        // Default (and models without S-Mode support) sends nothing; supported S-Mode sends `--s-mode`.
        arguments.append(contentsOf: resolved.computeMode.cliArguments)
        // The model controls, each as its own flag so the app's launch
        // reads the way `mtplx serve` would be typed. Every one is absent
        // at its default: a Simple launch adds no flag here.
        arguments.append(contentsOf: resolved.attentionQuant.cliArguments)
        // The exception is the KV cache width in Advanced mode, which is
        // stated even at Off. With the flag left out the engine reads
        // `paged_kv_quantization` from the user's own config file, and a
        // q4 there would run under a page that says Off.
        if let kvQuant = resolved.pagedKVQuantization {
            arguments.append(contentsOf: ["--kv-quant", kvQuant])
        }
        arguments.append(contentsOf: resolved.ngramTableMode.cliArguments)
        arguments.append(contentsOf: resolved.ngramPrewarm.cliArguments)
        // Issue #448: the stall watchdog deadline is a setting, not a shell
        // export the GUI-launched daemon can never see. Only a changed value
        // rides on argv so the daemon's own default stays authoritative.
        if configuration.streamStallDeadlineSeconds
            != MTPLXAppConfiguration.defaultStreamStallDeadlineSeconds {
            arguments.append(contentsOf: [
                "--stream-stall-deadline-s",
                Self.formatSeconds(configuration.streamStallDeadlineSeconds),
            ])
        }
        // The key never rides on argv: every local process can read a
        // process's arguments through `ps`, and the supervisor writes the
        // launched command line into the Logs pane that users paste into
        // bug reports. The daemon reads the key from a 0600 file instead.
        // The file is (re)written on every build so the daemon always
        // starts with the key the app currently holds; a missing file
        // would make `mtplx serve` mint its own key and lock the app out.
        if let apiKey = configuration.apiKey, !apiKey.isEmpty {
            let apiKeyFileURL = Self.daemonAPIKeyFileURL(environment: environment)
            try Self.writeDaemonAPIKeyFile(apiKey, to: apiKeyFileURL)
            arguments.append(contentsOf: ["--api-key-file", apiKeyFileURL.path])
        }
        if configuration.enableThermalPolling {
            arguments.append("--enable-thermal-poll")
        }
        // A saved Max (or legacy Overdrive) on a Mac without fans starts as Default.
        // The app never sends `--require-max-fans`: with the fan helper
        // missing or out of permission the engine would refuse to load the
        // model. Without the flag it loads, leaves the fans to macOS and
        // reports Default, which the store says in plain words
        // (`fanModeApplyNotice`). The flag stays for people who type it.
        let resolvedFanMode = (MTPLXFanMode.namesRetiredOverdriveTier(configuration.fanMode)
            || configuration.overdriveMode.isEnabled)
            ? MTPLXFanMode.max
            : MTPLXFanMode.normalized(configuration.fanMode)
        let fanMode = resolvedFanMode
            .launchable(fanless: MTPLXFanHardware.isFanless(environment: self.environment))
        arguments.append(contentsOf: ["--fan-mode", fanMode.rawValue])
        if let launchID, !launchID.isEmpty {
            arguments.append(contentsOf: ["--app-launch-id", launchID])
        }
        // Keep the custom-model opt-in only for models outside strict preflight.
        if !MTPLXModelOption.representsOfficialCatalogPack(configuration.model),
           !Self.declaresStrictPreflight(configuration.model) {
            arguments.append("--unsafe-force-unverified")
        }
        arguments.append("--yes")
        if let reasoning = resolved.reasoning {
            arguments.append(contentsOf: ["--reasoning", reasoning])
        }
        if let preserveThinking = resolved.preserveThinking {
            arguments.append(contentsOf: ["--preserve-thinking", preserveThinking])
        }
        if let temperature = resolved.temperature {
            arguments.append(contentsOf: ["--temperature", String(temperature)])
        }
        if let topP = resolved.topP {
            arguments.append(contentsOf: ["--top-p", String(topP)])
        }
        if let topK = resolved.topK {
            arguments.append(contentsOf: ["--top-k", String(topK)])
        }
        if let draftTemperature = resolved.draftTemperature {
            arguments.append(contentsOf: ["--draft-temperature", String(draftTemperature)])
        }
        if let draftTopP = resolved.draftTopP {
            arguments.append(contentsOf: ["--draft-top-p", String(draftTopP)])
        }
        if let draftTopK = resolved.draftTopK {
            arguments.append(contentsOf: ["--draft-top-k", String(draftTopK)])
        }
        if let toolPromptMode = resolved.toolPromptMode {
            arguments.append(contentsOf: ["--tool-prompt-mode", toolPromptMode])
        }
        if let chatTemplateProfile = resolved.chatTemplateProfile {
            arguments.append(contentsOf: ["--chat-template-profile", chatTemplateProfile])
        }
        if let reasoningParser = resolved.reasoningParser {
            arguments.append(contentsOf: ["--reasoning-parser", reasoningParser])
        }
        if let reasoningEffort = resolved.reasoningEffort {
            arguments.append(contentsOf: ["--reasoning-effort", reasoningEffort])
        }
        if resolved.adaptiveDepth == false && !resolved.arOnlyModel {
            // The daemon's own default is no policy. Off is still said
            // explicitly so a launch preset cannot re-enable it.
            arguments.append(contentsOf: ["--adaptive-policy", "none"])
        }
        if !resolved.arOnlyModel, let adaptivePolicy = resolved.adaptivePolicy, adaptivePolicy != "none" {
            arguments.append(contentsOf: ["--adaptive-policy", adaptivePolicy])
            if let adaptiveMinDepth = resolved.adaptiveMinDepth {
                arguments.append(contentsOf: ["--adaptive-min-depth", String(adaptiveMinDepth)])
            }
            if adaptivePolicy == "expected_value" {
                if let baseDepth = resolved.adaptiveEVBaseDepth {
                    arguments.append(contentsOf: ["--adaptive-ev-base-depth", String(baseDepth)])
                }
                if let warmup = resolved.adaptiveEVWarmupFullDepthCycles {
                    arguments.append(contentsOf: ["--adaptive-ev-warmup-full-depth-cycles", String(warmup)])
                }
                if let interval = resolved.adaptiveEVExplorationInterval {
                    arguments.append(contentsOf: ["--adaptive-ev-exploration-interval", String(interval)])
                }
            }
        }
        // Native-app-owned daemons serve real clients: OpenCode, Open WebUI,
        // the future app chat, and custom OpenAI-compatible tools. Visible
        // TPS footers belong in the CLI/dashboard surfaces, not inside model
        // text returned to coding agents.
        arguments.append("--no-stats-footer")
        var environment = resolved.environment
        environment.merge(resolved.ramSessionCacheEnvironment) { _, new in new }
        environment = Self.appSubprocessEnvironment(environment: environment)
        environment["MTPLX_APP_PARENT_PID"] = String(ProcessInfo.processInfo.processIdentifier)
        if resolved.ssdSessionCache != "off" {
            environment["MTPLX_LAST_WAY_OUT_SSD_MAX_S"] = String(configuration.ssdWriteTimeoutSeconds)
        }
        // Older engines consume the ordinary preset argv. Current engines can
        // resolve defaults for the loaded model while honoring Settings pins.
        environment["MTPLX_APP_PRESET_FLAGS"] = nil
        if target != .benchmark && SchedulingOverridePreset(configuration.schedulingPreset) == .targetDefault {
            var flags = ["scheduler-mode", "batching-preset"]
            if resolved.adaptiveDepth == nil { flags.append("adaptive-policy") }
            if configuration.batchWaitMs == nil { flags.append("batch-wait-ms") }
            environment["MTPLX_APP_PRESET_FLAGS"] = flags.joined(separator: ",")
        }
        environment["MTPLX_MANAGED_CLIENT_CONTROLS"] = configuration.controlClientSettings ? "app" : "client"
        // The app never launches Overdrive; omit `--overdrive` (so runtimes
        // predating the flag still start) and always unset MTPLX_OVERDRIVE_MODE
        // from the child environment so an inherited env value never activates it.
        var unsetEnvironmentKeys: Set<String> = []
        environment.removeValue(forKey: MTPLXOverdriveMode.environmentKey)
        unsetEnvironmentKeys.insert(MTPLXOverdriveMode.environmentKey)
        // An app started on another settings file (`--mtplx-app-settings`)
        // names it to the daemon, which otherwise reads the default file:
        // with Off sending no flag, that file's Overdrive tier would win.
        // Every runtime since 2.12 reads this variable.
        if let settingsURL = MTPLXSettingsStore.settingsURLOverride(
            environment: self.environment,
            arguments: self.arguments
        ) {
            environment["MTPLX_APP_SETTINGS_PATH"] = settingsURL.path
        }
        if let launchID, !launchID.isEmpty {
            environment["MTPLX_APP_LAUNCH_ID"] = launchID
        }
        if let mirror = MTPLXAppConfiguration.hfMirrorEnvironment(configuration.hfEndpoint) {
            environment.merge(mirror) { _, new in new }
        }
        // Settings memory card (#431 asks for a higher cap on a 128 GB Mac,
        // #427 for an "I know what I'm doing" swap opt-in). Both are
        // forwarded through the engine's env override channel, and the user's
        // explicit number outranks whatever the surrounding app process
        // happened to inherit.
        environment.merge(
            MTPLXAppConfiguration.memoryOverrideEnvironment(
                memoryLimitGB: configuration.memoryLimitGB,
                memoryLimitMax: configuration.memoryLimitMax,
                allowSwap: configuration.allowSwap
            )
        ) { _, new in new }
        return DaemonCommand(
            executableURL: executableURL,
            arguments: arguments,
            environment: environment,
            unsetEnvironmentKeys: unsetEnvironmentKeys
        )
    }

    /// What "Target default" means for the SSD session cache of `target`: the
    /// settings page names it and shows the folder, the size and the use with it.
    public static func defaultSSDSessionCache(for target: LaunchTarget?) -> String {
        TargetPreset.preset(for: target, processEnvironment: [:]).ssdSessionCache
    }

    /// Value that follows `flag` in a built argv, or nil when the flag was
    /// not emitted. Reading the launch record back out of the arguments the
    /// daemon actually received is what makes the launch diagnostic honest:
    /// it reports what ran, not what the resolver intended to run (#398).
    public static func flagValue(_ flag: String, in arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: flag) else { return nil }
        let next = arguments.index(after: index)
        guard arguments.indices.contains(next) else { return nil }
        let value = arguments[next]
        return value.hasPrefix("--") ? nil : value
    }

    private func resolveExecutable(_ explicitPath: String?) throws -> URL {
        try Self.resolveInstalledExecutable(
            explicitPath: explicitPath,
            environment: environment
        )
    }

    private static func developmentWrapper(environment: [String: String]) -> URL? {
        if let explicit = environment["MTPLX_APP_SOURCE_WRAPPER_PATH"],
           !explicit.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            let candidate = URL(fileURLWithPath: explicit)
            return FileManager.default.fileExists(atPath: candidate.path) ? candidate : nil
        }
        if let explicit = Bundle.main.object(forInfoDictionaryKey: localRuntimeInfoKey) as? String,
           !explicit.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            let candidate = URL(fileURLWithPath: explicit)
            return FileManager.default.fileExists(atPath: candidate.path) ? candidate : nil
        }
        #if DEBUG
        var cursor = URL(fileURLWithPath: #filePath)
        for _ in 0..<6 {
            cursor.deleteLastPathComponent()
        }
        let candidate = cursor.appendingPathComponent("bin").appendingPathComponent("mtplx")
        return FileManager.default.fileExists(atPath: candidate.path) ? candidate : nil
        #else
        return nil
        #endif
    }

    private static func developmentWrapperAllowed(
        environment: [String: String],
        explicitAllow: Bool
    ) -> Bool {
        guard !explicitAllow else { return true }
        let raw = environment["MTPLX_APP_ALLOW_SOURCE_WRAPPER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if raw == "1" || raw == "true" || raw == "yes" {
            return true
        }
        return (Bundle.main.object(forInfoDictionaryKey: allowLocalRuntimeInfoKey) as? Bool) == true
    }

    /// Build the search path. When the app is launched from `dist/` via
    /// `open`, macOS hands us the launchd-derived PATH (`/usr/bin:/bin:
    /// /usr/sbin:/sbin`) which doesn't include `~/.local/bin`,
    /// `/opt/homebrew/bin`, or `/usr/local/bin` - where `mtplx` actually
    /// lives. Augment the PATH with the well-known macOS bin
    /// directories before searching, so the daemon launches from a
    /// Homebrew install without the user having to set anything.
    private static func searchPaths(environment: [String: String]) -> [String] {
        let disableStandardPaths = environment["MTPLX_APP_DISABLE_STANDARD_PATHS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let standardPathsDisabled =
            disableStandardPaths == "1"
            || disableStandardPaths == "true"
            || disableStandardPaths == "yes"
        var paths: [String] = []
        if !standardPathsDisabled {
            // The app-managed venv is a standard location too: tests pin
            // PATH to fakes and must not leak the machine's real runtime.
            paths.append(appRuntimeBinDirectory(environment: environment))
        }
        if let envPath = environment["PATH"], !envPath.isEmpty {
            for path in envPath.split(separator: ":").map(String.init) where !paths.contains(path) {
                paths.append(path)
            }
        }
        if standardPathsDisabled {
            return paths
        }
        let home = environment["HOME"] ?? NSHomeDirectory()
        let extras = [
            "\(home)/.local/bin",
            "\(home)/.cargo/bin",
            "/opt/homebrew/bin",
            "/opt/homebrew/sbin",
            "/usr/local/bin",
            "/usr/local/sbin",
            "/usr/bin",
            "/bin",
            // `sysctl`, `ioreg`, `diskutil`: the engine's own search path is
            // built from this list, not from the one the app was started with.
            "/usr/sbin",
            "/sbin",
        ]
        for extra in extras where !paths.contains(extra) {
            paths.append(extra)
        }
        return paths
    }

    private static func findOnPath(
        _ name: String,
        environment: [String: String],
        allowDevelopmentWrapper: Bool
    ) -> String? {
        for path in searchPaths(environment: environment) {
            let candidate = URL(fileURLWithPath: path).appendingPathComponent(name).path
            if FileManager.default.isExecutableFile(atPath: candidate) {
                if !allowDevelopmentWrapper, isDevelopmentWrapper(candidate) {
                    continue
                }
                return candidate
            }
        }
        return nil
    }

    /// Locate a user-managed `mtplx` on the search path, ignoring the
    /// app-owned runtime venv and the repo development wrapper. Used
    /// by onboarding's runtime-setup step to report (and, for
    /// Homebrew installs, upgrade) a pre-existing global CLI without
    /// ever confusing it with the app's own runtime.
    public static func detectGlobalCLIExecutable(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL? {
        let appRuntimeBin = appRuntimeBinDirectory(environment: environment)
        let appRuntimeBinResolved = URL(fileURLWithPath: appRuntimeBin)
            .resolvingSymlinksInPath()
            .path
        let excludedDirectories = Set([appRuntimeBin, appRuntimeBinResolved])
        for path in searchPaths(environment: environment) {
            if excludedDirectories.contains(path) { continue }
            for name in ["mtplx", "MTPLX"] {
                let candidate = URL(fileURLWithPath: path).appendingPathComponent(name)
                guard FileManager.default.isExecutableFile(atPath: candidate.path) else { continue }
                if isDevelopmentWrapper(candidate.path) { continue }
                let resolved = candidate.resolvingSymlinksInPath().path
                if resolved.hasPrefix(appRuntimeBin + "/")
                    || resolved.hasPrefix(appRuntimeBinResolved + "/")
                {
                    continue
                }
                return candidate
            }
        }
        return nil
    }

    /// The executable a real terminal resolves for `mtplx`/`MTPLX`, probed
    /// through the user's login shell. The app's own process PATH is the
    /// wrong oracle: a Finder-launched app never inherits the shell rc's
    /// /opt/homebrew/bin ordering, so setup certified "up to date (2.10)"
    /// off a launcher the user's terminal never wins with while
    /// `command -v MTPLX` served Homebrew 2.9.x (issue receipt 2026-08-28).
    /// Returns nil when the probe fails or only resolves the app-owned
    /// runtime; callers then fall back to the in-process PATH scan.
    public static func detectShellWinningCLIExecutable(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL? {
        // Hermetic-test escape hatch, same contract as searchPaths: a caller
        // that disabled standard paths is describing a fabricated seat, and
        // probing the real login shell would leak this machine's PATH into
        // it (19 suite failures when this probe first landed unguarded).
        if environment["MTPLX_APP_DISABLE_STANDARD_PATHS"]?.isEmpty == false {
            return nil
        }
        let shell = (environment["SHELL"]?.isEmpty == false ? environment["SHELL"]! : "/bin/zsh")
        guard let text = loginShellOutput(
            shell: shell,
            script: "command -v mtplx; command -v MTPLX"
        ) else { return nil }
        let appRuntimeBin = appRuntimeBinDirectory(environment: environment)
        let appRuntimeBinResolved = URL(fileURLWithPath: appRuntimeBin)
            .resolvingSymlinksInPath()
            .path
        for line in text.split(separator: "\n") {
            let path = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard path.hasPrefix("/"),
                  FileManager.default.isExecutableFile(atPath: path)
            else { continue }
            if isDevelopmentWrapper(path) { continue }
            let resolved = URL(fileURLWithPath: path).resolvingSymlinksInPath().path
            if resolved.hasPrefix(appRuntimeBin + "/")
                || resolved.hasPrefix(appRuntimeBinResolved + "/")
                || path.hasPrefix(appRuntimeBin + "/")
            {
                // The app-owned launcher winning the user's PATH is the
                // healthy state, not a foreign CLI to grade.
                continue
            }
            return URL(fileURLWithPath: path)
        }
        return nil
    }

    /// How long the login-shell probe may run. A login rc that waits (a
    /// version manager fetching, a prompt framework, a rc that reads the
    /// terminal) used to hold Runtime Setup forever; past this the probe is
    /// ended and the caller scans PATH itself.
    static let loginShellProbeTimeout: TimeInterval = 5

    /// Standard output of `script` run in the user's login shell, or nil
    /// when the shell cannot start or does not finish within `timeout`.
    /// Standard input is /dev/null so a rc that prompts reads end-of-file
    /// instead of waiting on a terminal that is not there.
    static func loginShellOutput(
        shell: String,
        script: String,
        timeout: TimeInterval = loginShellProbeTimeout
    ) -> String? {
        let probe = Process()
        probe.executableURL = URL(fileURLWithPath: shell)
        // -l loads the user's login rc (where PATH order actually comes
        // from); command -v prints one resolution per name.
        probe.arguments = ["-l", "-c", script]
        probe.standardInput = FileHandle.nullDevice
        let out = Pipe()
        probe.standardOutput = out
        probe.standardError = FileHandle.nullDevice
        let watchdog = SubprocessWatchdog(probe)
        do {
            try probe.run()
        } catch {
            return nil
        }
        let drain = SubprocessPipeDrain(out)
        guard watchdog.wait(for: probe, timeout: timeout, terminateGrace: 1, killGrace: 1) else {
            return nil
        }
        drain.join(timeout: 1)
        return drain.snapshot()
    }

    public static func isDevelopmentWrapperPath(_ candidatePath: String) -> Bool {
        let candidate = URL(fileURLWithPath: candidatePath).resolvingSymlinksInPath()
        guard candidate.lastPathComponent.lowercased() == "mtplx" else { return false }
        let binDir = candidate.deletingLastPathComponent()
        guard binDir.lastPathComponent == "bin" else { return false }
        let root = binDir.deletingLastPathComponent()
        return FileManager.default.fileExists(atPath: root.appendingPathComponent("pyproject.toml").path)
            && FileManager.default.fileExists(
                atPath: root.appendingPathComponent("mtplx").appendingPathComponent("cli.py").path
            )
    }

    private static func isDevelopmentWrapper(_ candidatePath: String) -> Bool {
        isDevelopmentWrapperPath(candidatePath)
    }

    /// The app's own folder under the user's Application Support directory
    /// (`~/Library/Application Support/MTPLX`), resolved from the same HOME
    /// the rest of the builder uses so hermetic tests stay hermetic. The
    /// settings file, the chat store, and the app-owned runtime venv all
    /// live under this directory.
    public static func appSupportDirectory(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String {
        let home = environment["HOME"] ?? NSHomeDirectory()
        return URL(fileURLWithPath: home)
            .appendingPathComponent("Library")
            .appendingPathComponent("Application Support")
            .appendingPathComponent("MTPLX")
            .path
    }

    public static func appRuntimeDirectory(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String {
        URL(fileURLWithPath: appSupportDirectory(environment: environment))
            .appendingPathComponent("runtime-venv")
            .path
    }

    /// Where the daemon reads its API key from (`--api-key-file`). Kept
    /// beside `settings.json`, which is the durable copy of the key; this
    /// file is a 0600 hand-off to the daemon process only.
    /// Render a seconds value for argv without a trailing ".0" (0 reads as
    /// the documented off switch, 120 as 120).
    static func formatSeconds(_ value: Double) -> String {
        if value == value.rounded(), abs(value) < 1e15 {
            return String(Int(value))
        }
        return String(value)
    }

    public static func daemonAPIKeyFileURL(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        URL(fileURLWithPath: appSupportDirectory(environment: environment), isDirectory: true)
            .appendingPathComponent("daemon-api-key")
    }

    /// Write `key` to `url` readable by the current user only. The file is
    /// created 0600 before any byte is written, and an existing file is
    /// tightened to 0600 before it is truncated, so the key is never
    /// readable by another local user even for an instant. The daemon
    /// strips surrounding whitespace when it reads the file.
    public static func writeDaemonAPIKeyFile(_ key: String, to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let descriptor = open(url.path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0o600)
        guard descriptor >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        guard fchmod(descriptor, 0o600) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EPERM)
        }
        try handle.write(contentsOf: Data(key.utf8))
        try handle.close()
    }

    public static func appRuntimeBinDirectory(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String {
        URL(fileURLWithPath: appRuntimeDirectory(environment: environment))
            .appendingPathComponent("bin")
            .path
    }

    public static func bundledRuntimeWheelPath(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String? {
        if let override = environment[bundledRuntimeWheelEnvKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty,
           FileManager.default.fileExists(atPath: override)
        {
            return override
        }

        guard let resources = Bundle.main.resourceURL else { return nil }
        let runtimeDir = resources.appendingPathComponent("Runtime", isDirectory: true)
        guard let contents = try? FileManager.default.contentsOfDirectory(
            at: runtimeDir,
            includingPropertiesForKeys: nil
        ) else { return nil }
        return contents
            .filter { $0.pathExtension == "whl" && $0.lastPathComponent.hasPrefix("mtplx-") }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
            .first?
            .path
    }

    /// `environment` with the fan helper shipped inside the app named in it,
    /// under the key `appSubprocessEnvironment` sets. For a child that keeps
    /// its caller's environment (Forge) and still has to find the helper.
    /// A helper the caller already named is left as it is.
    static func namingBundledThermalForge(
        in environment: [String: String],
        bundled: String? = bundledThermalForgePath()
    ) -> [String: String] {
        guard environment[bundledThermalForgeEnvKey] == nil, let bundled else { return environment }
        var named = environment
        named[bundledThermalForgeEnvKey] = bundled
        return named
    }

    public static func bundledThermalForgePath() -> String? {
        guard let url = Bundle.main.url(
            forResource: "thermalforge",
            withExtension: nil,
            subdirectory: "ThermalForge"
        ) else {
            return nil
        }
        return FileManager.default.isExecutableFile(atPath: url.path) ? url.path : nil
    }

    /// The python-build-standalone interpreter shipped inside the bundle
    /// (`Contents/Resources/PythonRuntime`). This is what kills the
    /// "Install Homebrew" wall: the app-owned venv can always be built from
    /// this interpreter on a pristine Mac. `MTPLX_APP_BUNDLED_PYTHON`
    /// overrides for tests and development builds.
    public static func bundledPythonExecutablePath(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String? {
        if let override = environment[bundledPythonEnvKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty
        {
            return FileManager.default.isExecutableFile(atPath: override)
                ? override
                : nil
        }
        guard let resources = Bundle.main.resourceURL else { return nil }
        let python = resources
            .appendingPathComponent("PythonRuntime", isDirectory: true)
            .appendingPathComponent("bin", isDirectory: true)
            .appendingPathComponent("python3")
        return FileManager.default.isExecutableFile(atPath: python.path)
            ? python.path
            : nil
    }

    public static func defaultReasoningMode(for target: LaunchTarget?) -> String? {
        let normalized = TargetPreset
            .preset(for: target)
            .reasoning?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        switch normalized {
        case "auto", "on", "off":
            return normalized
        default:
            return nil
        }
    }
}

// MARK: - ResolvedDaemonArgs
//
// Combines the user's persisted `MTPLXAppConfiguration` knobs with the
// LaunchTarget preset (chat / openCode / dashboard / ...). The rule is
// simple: if the user has explicitly tuned a knob in Settings (the
// value differs from the framework default), keep their value. Else
// take the target's preset. This means a Sustained user who clicked
// OpenCode gets the D3 MTP path the launch card advertises plus SSD cache, but
// they can still force batching modes from Settings when they want a throughput
// experiment.

// MARK: - Launch rules the store shares

extension MTPLXCommandBuilder {
    /// Whether a launch for `target` takes the sampler set in Settings. The
    /// chat lanes do; a coding agent keeps its preset's, or the family's
    /// own. The store asks the same question before it posts live settings
    /// to a daemon it has just started (`MTPLXBackendStore`), so the argv
    /// and the first live update can never disagree about who owns the
    /// sampler.
    static func targetCarriesSettingsSampler(_ target: LaunchTarget?) -> Bool {
        switch target {
        case nil, .chat, .benchmark, .openWebUI:
            return true
        case .pi, .openCode, .hermes, .claudeCode, .codex, .deepseekHarness, .other:
            return false
        }
    }

    /// Whether a fan mode holds the fans at verified max: the start then
    /// waits for the ramp and Stop has fans to hand back. One predicate
    /// for the launch and the store's fan state.
    static func fanModePinsMaxFans(_ mode: MTPLXFanMode) -> Bool {
        mode == .max || mode == .overdrive
    }
}

struct ResolvedDaemonArgs {
    let arOnlyModel: Bool
    let schedulerMode: String
    let batchingPreset: String
    let profile: String
    let maxActiveRequests: Int?
    let decodeBatchMax: Int?
    let batchWaitMs: Double?
    let prefillChunkTokens: Int?
    let depth: Int?
    let verifyStrategy: String?
    let verifyCore: String?
    let mtpAdapterPath: String?
    let mergeMTPAdapter: Bool
    let mtpQuantBits: Int?
    let mtpQuantGroupSize: Int
    let mtpQuantMode: String
    let ssdSessionCache: String
    let ssdSessionCacheMaxSize: String
    let ssdSessionCacheMinPrefixTokens: Int
    let temperature: Double?
    let topP: Double?
    let topK: Int?
    let draftTemperature: Double?
    let draftTopP: Double?
    let draftTopK: Int?
    let toolPromptMode: String?
    let chatTemplateProfile: String?
    let adaptivePolicy: String?
    let adaptiveMinDepth: Int?
    let adaptiveEVBaseDepth: Int?
    let adaptiveEVWarmupFullDepthCycles: Int?
    let adaptiveEVExplorationInterval: Int?
    /// The adaptive depth switch as this launch reads it (nil in Simple
    /// mode: the target's own preset).
    let adaptiveDepth: Bool?
    /// The KV cache width this launch states, Off included; nil when it
    /// says nothing (Simple mode, or a model without the lane).
    let pagedKVQuantization: String?
    let computeMode: MTPLXComputeMode
    let speculationMode: MTPLXSpeculationMode
    let attentionQuant: MTPLXAttentionQuant
    let ngramTableMode: MTPLXNgramTableMode
    let ngramPrewarm: MTPLXNgramPrewarm
    let contextWindow: Int?
    /// App-native launch targets can carry durable Settings sampler choices.
    /// External coding-agent targets keep their measured sampler presets, but
    /// reasoning remains app-owned for every app-launched daemon.
    let reasoning: String?
    let preserveThinking: String?
    let reasoningParser: String?
    let reasoningEffort: String?
    let environment: [String: String]
    let ramSessionCacheEnvironment: [String: String]

    init(
        configuration: MTPLXAppConfiguration,
        target: LaunchTarget?,
        processEnvironment: [String: String] = ProcessInfo.processInfo.environment,
        hasOptionalDrafter: Bool = false
    ) {
        let launchFamily = ModelLaunchFamily.detect(configuration.model)
        let isAROnly = launchFamily == .laguna || MTPLXModelOption.isAROnlyReference(configuration.model)
        arOnlyModel = isAROnly
        let modelFamily = MTPLXModelOption.modelFamily(for: configuration.model)

        var preset = TargetPreset.preset(
            for: target,
            processEnvironment: processEnvironment
        ).applyingModelDefaults(
            for: launchFamily,
            processEnvironment: processEnvironment
        )
        // Inkling 2 Mini keeps its SSD session cache on every serving target
        // but the benchmark, as `mtplx start` does: its first turn after a
        // restart resumes from the bank instead of reading the conversation
        // again (Hermes on a restart: 14 of 5,229 tokens in 0.44 s against
        // 1,206 in 3.07 s). Engine twin: launch_lane.FAMILY_SSD_SESSION_CACHE.
        if launchFamily == .inkling2, target != .benchmark {
            preset.ssdSessionCache = "on"
        }

        // Issue #325: Settings' Performance mode promises "use it
        // everywhere", so every serving target honors an EXPLICIT
        // scheduling choice (schedulingPreset != "target-default", or an
        // overridden numeric knob). The per-target preset only fills the
        // Auto case - Auto launches are byte-identical to before.
        // Benchmark is the one deliberate exception: the AIME overlay
        // spawns a measurement daemon whose serial single-stream lane
        // keeps scores comparable across users, and a leftover
        // throughput experiment in Settings must not contaminate
        // benchmark numbers. The Settings caption names that exception
        // so nothing is silently discarded.
        let targetOwnsScheduling = target == .benchmark
        let scheduling = targetOwnsScheduling
            ? .targetDefault
            : SchedulingOverridePreset(configuration.schedulingPreset)
        let schedulingDefaults = scheduling.daemonDefaults

        schedulerMode = scheduling == .targetDefault
            ? preset.schedulerMode
            : schedulingDefaults.schedulerMode

        batchingPreset = scheduling == .targetDefault
            ? preset.batchingPreset
            : schedulingDefaults.batchingPreset

        // "auto" flows through unresolved: buildServeCommand emits no
        // --profile for it, handing default-profile resolution to the
        // engine (per-artifact; turbo for the flagships). The old
        // app-side resolution - preset.profile with a "sustained"
        // fallback - was the Swift twin of the engine's #268 path bug:
        // any model the path-substring table missed (legacy hybrids,
        // renamed dirs) launched with an explicit sustained pin. An
        // explicit user pick still wins - the Settings picker must
        // never lie (2026-07-03 turbo release). The pick is an Advanced
        // override, so a Simple launch is always "auto".
        profile = configuration.effectiveProfile

        maxActiveRequests = targetOwnsScheduling
            ? preset.maxActiveRequests
            : configuration.maxActiveRequests
                ?? (scheduling == .targetDefault ? preset.maxActiveRequests : schedulingDefaults.maxActiveRequests)

        decodeBatchMax = targetOwnsScheduling
            ? preset.decodeBatchMax
            : configuration.decodeBatchMax
                ?? (scheduling == .targetDefault ? preset.decodeBatchMax : schedulingDefaults.decodeBatchMax)

        batchWaitMs = targetOwnsScheduling
            ? preset.batchWaitMs
            : configuration.batchWaitMs
                ?? (scheduling == .targetDefault ? preset.batchWaitMs : schedulingDefaults.batchWaitMs)

        prefillChunkTokens = configuration.prefillChunkTokens
            ?? (scheduling == .targetDefault ? preset.prefillChunkTokens : schedulingDefaults.prefillChunkTokens)

        // A depth pinned under Advanced Settings is the user's own launch
        // choice and outranks the target's preset and the tuned record.
        depth = isAROnly
            ? nil
            : configuration.effectiveDraftDepth(modelFamily: modelFamily)
                ?? Self.resolvedDraftControlValue(
                    configuration,
                    presetDepth: preset.depth,
                    target: target
                )

        verifyStrategy = preset.verifyStrategy
        verifyCore = preset.verifyCore
        mtpAdapterPath = preset.mtpAdapterPath
        mergeMTPAdapter = preset.mergeMTPAdapter
        mtpQuantBits = preset.mtpQuantBits
        mtpQuantGroupSize = preset.mtpQuantGroupSize
        mtpQuantMode = preset.mtpQuantMode

        ssdSessionCache = Self.resolvedSSDSessionCache(
            configuration.ssdSessionCache,
            preset: preset.ssdSessionCache
        )

        ssdSessionCacheMaxSize = configuration.ssdSessionCacheMaxSize
        ssdSessionCacheMinPrefixTokens = configuration.ssdSessionCacheMinPrefixTokens

        let carriesSettingsSampler = MTPLXCommandBuilder.targetCarriesSettingsSampler(target)
            && Self.configurationSamplerCompatible(configuration)
        let carriesCompatibleLiveSettings = Self.configurationLiveSettingsCompatible(configuration)
        let carriesSettingsReasoning = preset.acceptsSettingsReasoning
            && Self.targetCarriesSettingsReasoning(
                target,
                configuration: configuration
            )
            && carriesCompatibleLiveSettings
        temperature = carriesSettingsSampler
            ? (configuration.temperature ?? preset.temperature)
            : preset.temperature
        topP = carriesSettingsSampler
            ? (configuration.topP ?? preset.topP)
            : preset.topP
        topK = carriesSettingsSampler
            ? (configuration.topK ?? preset.topK)
            : preset.topK

        draftTemperature = carriesSettingsSampler
            ? (configuration.temperature ?? preset.draftTemperature)
            : preset.draftTemperature
        draftTopP = carriesSettingsSampler
            ? (configuration.topP ?? preset.draftTopP)
            : preset.draftTopP
        draftTopK = carriesSettingsSampler
            ? (configuration.topK ?? preset.draftTopK)
            : preset.draftTopK
        toolPromptMode = preset.toolPromptMode
        // Mirror mtplx/commands/public.py (_apply_backend_serve_defaults):
        // local_qwen36 only applies to Qwen 3.5 / Qwen 3.6. Emitting it on
        // argv for Qwen 4 (or other families) pins the flag and bypasses the
        // engine's tokenizer rewrite used by mtplx start and mtplx serve.
        let usesLocalQwen36Template = modelFamily == "qwen3_5" || modelFamily == "qwen3_6"
        if preset.chatTemplateProfile == "local_qwen36", !usesLocalQwen36Template {
            chatTemplateProfile = nil
        } else {
            chatTemplateProfile = preset.chatTemplateProfile
        }
        // The daemon starts with no depth policy unless told otherwise, so
        // "on" has to name the policy at launch to survive a relaunch. Unset
        // keeps the target's preset: Pi and Hermes name expected_value, the
        // other targets pass nothing. The Qwen 4 generation (qwen4_exp,
        // qwen4, qwen4_moe: Qwen4-35B-A3B) is the exception on every target:
        // its default is no policy, the engine's own default for these
        // families, so an untouched launch drafts on the native round lane
        // and never on the policy's eager path. Flash-Next measured the
        // policy 7 to 8 percent slower than a fixed depth 3 (2026-09-06,
        // ABBA pairs at 2k and 19k tokens). Nano drafts, checks and accepts
        // in one GPU submission, which a policy would have to split, and the
        // Qwen 3.6 35B-A3B measured fastest at a fixed depth 3 (public.py,
        // _apply_qwen36_35b_optimized_speed_defaults). The switch under
        // Advanced Settings still names the policy explicitly.
        let familyKeepsPresetPolicy =
            !Qwen4Family.isQwen4Generation(modelFamily)
            && modelFamily != "inkling2"
            && modelFamily != "nemochonk"
            && !ModelLaunchFamily.runsQwen36MoELane(configuration.model)
        let adaptiveDepthSwitch = configuration.effectiveAdaptiveDepth
        adaptiveDepth = adaptiveDepthSwitch
        if isAROnly {
            adaptivePolicy = nil
            adaptiveMinDepth = nil
            adaptiveEVBaseDepth = nil
            adaptiveEVWarmupFullDepthCycles = nil
            adaptiveEVExplorationInterval = nil
        } else {
            switch adaptiveDepthSwitch {
            case .some(false):
                adaptivePolicy = "none"
            case .some(true):
                adaptivePolicy = preset.adaptivePolicy ?? "expected_value"
            case .none:
                adaptivePolicy = familyKeepsPresetPolicy ? preset.adaptivePolicy : nil
            }
            // A launch that names expected_value states its four tuning
            // values on every target. Pi and Hermes carry them in their
            // presets; the other targets left them out, so the same Adaptive
            // depth switch produced two argv shapes, and the second matched
            // the first only for as long as the engine's defaults did. The
            // values are the ones `mtplx start` passes with the policy.
            let namesExpectedValue = adaptivePolicy == "expected_value"
            adaptiveMinDepth = preset.adaptiveMinDepth
                ?? (namesExpectedValue ? TargetPreset.expectedValueMinDepth : nil)
            adaptiveEVBaseDepth = preset.adaptiveEVBaseDepth
                ?? (namesExpectedValue ? TargetPreset.expectedValueBaseDepth : nil)
            adaptiveEVWarmupFullDepthCycles = preset.adaptiveEVWarmupFullDepthCycles
                ?? (namesExpectedValue ? TargetPreset.expectedValueWarmupFullDepthCycles : nil)
            adaptiveEVExplorationInterval = preset.adaptiveEVExplorationInterval
                ?? (namesExpectedValue ? TargetPreset.expectedValueExplorationInterval : nil)
        }
        let hasLocalDrafter = MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: configuration.model)
        // The same three answers Settings shows the mode by. Without the
        // third, S-Mode saved on a pack whose drafter sits in the shared
        // cache (Qwen 3.8 27B) launched without `--s-mode`.
        computeMode = configuration.effectiveComputeMode(
            modelFamily: modelFamily,
            hasLocalDrafter: hasLocalDrafter,
            hasOptionalDrafter: hasOptionalDrafter
        )
        pagedKVQuantization = configuration.effectiveKVQuant(modelFamily: modelFamily)
        speculationMode = isAROnly
            ? .auto
            : configuration.effectiveSpeculationMode(
                modelFamily: modelFamily,
                hasLocalDrafter: hasLocalDrafter,
                hasOptionalDrafter: hasOptionalDrafter
            )
        attentionQuant = configuration.effectiveAttentionQuant(modelFamily: modelFamily)
        ngramTableMode = configuration.effectiveNgramTableMode(
            modelFamily: modelFamily,
            macBytes: Int64(clamping: TargetPreset.physicalMemoryBytes(
                processEnvironment: processEnvironment
            ))
        )
        ngramPrewarm = configuration.effectiveNgramPrewarm(modelFamily: modelFamily)
        contextWindow = configuration.compatibleContextWindowOverride(modelFamily: modelFamily)

        let resolvedReasoning = carriesSettingsReasoning
            ? (Self.normalizedReasoning(configuration.reasoning) ?? preset.reasoning)
            : preset.reasoning
        let resolvedReasoningEffort = carriesSettingsReasoning
            ? (Self.normalizedReasoningEffort(configuration.reasoningEffort) ?? preset.reasoningEffort)
            : preset.reasoningEffort
        reasoning = resolvedReasoning
        preserveThinking = resolvedReasoning == "off"
            ? (preset.preserveThinking == nil ? nil : "off")
            : preset.preserveThinking
        reasoningParser = preset.reasoningParser
        reasoningEffort = resolvedReasoning == "off" ? nil : resolvedReasoningEffort

        environment = preset.environment
        ramSessionCacheEnvironment = Self.ramSessionCacheEnvironment(
            from: configuration
        )
    }

    private static func compatibleTunedDraftControlValue(_ configuration: MTPLXAppConfiguration) -> Int? {
        let family = MTPLXModelOption.modelFamily(for: configuration.model)
        if MTPLXModelOption.supportsTune(family: family) {
            return configuration.compatibleTunedDepth()
        }
        if family == "gemma4" {
            return configuration.compatibleTunedControlValue(controlField: "draft_block_size")
        }
        return nil
    }

    private static func resolvedDraftControlValue(
        _ configuration: MTPLXAppConfiguration,
        presetDepth: Int?,
        target: LaunchTarget?
    ) -> Int? {
        let family = MTPLXModelOption.modelFamily(for: configuration.model)
        let tuned = compatibleTunedDraftControlValue(configuration)
        if family == "gemma4", let tuned {
            return tuned
        }
        // Lane split mirrors targetCarriesSettingsSampler: user-facing
        // lanes honor a compatible per-model tune over the model's
        // catalog launch default (the tune measured this exact model on
        // this exact Mac); coding-agent lanes keep their literal preset
        // depth (OpenCode stays D3 by decision).
        if MTPLXCommandBuilder.targetCarriesSettingsSampler(target), let tuned {
            return tuned
        }
        return presetDepth ?? tuned
    }

    private static func normalizedReasoning(_ raw: String?) -> String? {
        guard let raw else { return nil }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "auto", "on", "off":
            return raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        default:
            return nil
        }
    }

    private static func normalizedReasoningEffort(_ raw: String?) -> String? {
        guard let raw else { return nil }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "auto", "low", "medium", "high", "xhigh":
            return raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        default:
            return nil
        }
    }

    private static func targetCarriesSettingsReasoning(
        _ target: LaunchTarget?,
        configuration: MTPLXAppConfiguration
    ) -> Bool {
        _ = target
        _ = configuration
        return true
    }

    private static func configurationSamplerCompatible(_ configuration: MTPLXAppConfiguration) -> Bool {
        configurationLiveSettingsCompatible(configuration)
    }

    private static func configurationLiveSettingsCompatible(_ configuration: MTPLXAppConfiguration) -> Bool {
        let family = MTPLXModelOption.modelFamily(for: configuration.model)
        if let storedFamily = configuration.liveSettingsModelFamily,
           !storedFamily.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            return MTPLXModelOption.settingsFamiliesCompatible(
                stored: storedFamily,
                current: family
            )
        }
        return MTPLXModelOption.supportsTune(family: family)
    }

    private static func resolvedSSDSessionCache(_ raw: String, preset: String) -> String {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch normalized {
        case "target-default", "default", "":
            return preset
        case "off", "on", "write-only":
            return normalized
        default:
            return preset
        }
    }

    private static func ramSessionCacheEnvironment(
        from configuration: MTPLXAppConfiguration
    ) -> [String: String] {
        guard configuration.ramSessionCachePolicy != "target-default" else {
            // #229: "target-default" means "let the preset/engine decide the
            // policy" - but a user-entered explicit size in Settings was
            // silently dropped here, which reads as the setting working
            // while the bank runs at auto size. Pass explicit sizes through;
            // "auto"/empty still defer entirely.
            var explicit: [String: String] = [:]
            let maxSize = configuration.ramSessionCacheMaxSize
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !maxSize.isEmpty, maxSize.lowercased() != "auto" {
                explicit["MTPLX_SESSION_BANK_MAX_BYTES"] = maxSize
            }
            let perSession = configuration.ramSessionCachePerSessionMaxSize
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !perSession.isEmpty, perSession.lowercased() != "auto" {
                explicit["MTPLX_SESSION_BANK_PER_SESSION_BYTES"] = perSession
            }
            return explicit
        }
        let entries = max(1, configuration.ramSessionCacheMaxEntries)
        var environment = [
            "MTPLX_SESSION_BLOCK_PREFIX_RESTORE": configuration.ramSessionBlockPrefixRestore ? "1" : "0",
            "MTPLX_SESSION_BANK_MAX_ENTRIES": String(entries),
            "MTPLX_SESSION_BANK_MAX_BYTES": configuration.ramSessionCacheMaxSize,
            "MTPLX_SESSION_BANK_PER_SESSION_BYTES": configuration.ramSessionCachePerSessionMaxSize,
        ]
        if configuration.ramSessionCachePolicy == "minimal" {
            environment["MTPLX_SESSION_BLOCK_PREFIX_RESTORE"] = "0"
            environment["MTPLX_SESSION_BANK_MAX_ENTRIES"] = "1"
            environment["MTPLX_SESSION_BANK_MAX_BYTES"] = "1G"
            environment["MTPLX_SESSION_BANK_PER_SESSION_BYTES"] = "1G"
        }
        return environment
    }
}

private enum SchedulingOverridePreset: String {
    case targetDefault = "target-default"
    case latency
    case throughput
    case agent

    init(_ raw: String) {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        {
        case "latency", "serial-latency":
            self = .latency
        case "throughput", "ar-batch-throughput":
            self = .throughput
        case "agent", "ar-batch-agent":
            self = .agent
        default:
            self = .targetDefault
        }
    }

    var daemonDefaults: TargetPreset {
        switch self {
        case .targetDefault:
            return TargetPreset()
        case .latency:
            return TargetPreset(
                schedulerMode: "serial",
                batchingPreset: "latency"
            )
        case .throughput:
            return TargetPreset(
                schedulerMode: "ar_batch",
                batchingPreset: "throughput",
                maxActiveRequests: 8,
                decodeBatchMax: 8,
                batchWaitMs: 20
            )
        case .agent:
            return TargetPreset(
                schedulerMode: "ar_batch",
                batchingPreset: "agent",
                maxActiveRequests: 4,
                decodeBatchMax: 4,
                batchWaitMs: 50
            )
        }
    }

}

private enum ModelLaunchFamily {
    case qwen36_35BOptimizedSpeed
    case qwen36_27BOptimizedSpeed
    case qwen36_27BOptimizedQuality
    case qwen35_9BOptimizedSpeed
    case qwen38_27B
    case bonsai
    case flashNext
    case qwen4Released
    case qwen4MoEReleased
    case gemma4
    case step
    case hy3
    case inkling2
    case nemochonk
    case laguna
    case genericAROrCustom
    case qwenDefault

    static func detect(_ model: String) -> ModelLaunchFamily {
        let normalized = model
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        let family = MTPLXModelOption.modelFamily(for: model)
        // Inkling 2 Mini first: no Qwen launch contract applies to it (engine twin:
        // descriptors.INKLING_DESCRIPTOR, family "inkling2").
        if normalized.contains("inkling-2-mini")
            || normalized.contains("inkling2-mini")
            || family == "inkling2"
        {
            return .inkling2
        }
        if family == "nemochonk" {
            return .nemochonk
        }
        if normalized.contains("laguna") || family == "laguna" {
            return .laguna
        }
        if normalized.contains("qwen3.6-35b-a3b-mtplx-official4-cyankiwi")
            || normalized.contains("qwen3.6-35b-a3b-mtplx-optimized-speed")
            || normalized.contains("qwen3.6-35b-a3b-mtplx-flat4-cyankiwimtp")
            || normalized.contains("qwen36-35b-a3b-optimized-speed")
            || normalized.contains("mtplx-qwen36-35b-a3b-optimized-speed")
        {
            return .qwen36_35BOptimizedSpeed
        }
        // 9B (6-bit) family, incl. the -FP16 sibling. Promoted to turbo
        // 2026-07-07 with the 6-bit hexpack split-K kernels (live ABBA:
        // MTP D3 110/102 vs sustained 90/69 tok/s, AR flat). MiMo V2.6 Qwen
        // 9B shares the 6-bit geometry but falls through to .qwenDefault:
        // like the CLI's turbo allowlist, it waits for a turbo measurement
        // on its own weights, and the engine's qwen3_5 contract already
        // serves it the 0.6/0.95/20 sampler.
        if normalized.contains("qwen3.5-9b-mtplx-optimized-speed")
            || normalized.contains("qwen35-9b-optimized-speed")
        {
            return .qwen35_9BOptimizedSpeed
        }
        // Flash-Next (qwen4_exp) BEFORE the 3.8 family test: the pack
        // names carry "Qwen3.8-Flash-Next" and must not be claimed by the
        // dense-27B launch contract (engine twin:
        // descriptors._QWEN4_PREVIEW_MARKER routes flash-next away first).
        if normalized.contains("flash-next")
            || normalized.contains("flashnext")
            || family == "qwen4_exp"
        {
            return .flashNext
        }
        // Released Qwen 4 (qwen4, qwen4_moe: Qwen4-35B-A3B), by family, so a
        // renamed or symlinked pack is still claimed. Before every Qwen 3.x
        // test and before the generic fall-through: "35b-a3b" in the name
        // must never route a Qwen 4 pack to the 3.6-era 35B contract, and an
        // unrecognised name must not land on the custom-model lane, which
        // strips the coding-agent tool and template defaults.
        if Qwen4Family.isReleased(family) {
            return family == Qwen4Family.moe ? .qwen4MoEReleased : .qwen4Released
        }
        // Bonsai shares qwen3_8 behavior, but its ternary pack has not earned
        // the dense affine pack's hardcoded Turbo promotion. Like the CLI,
        // leave profile and sampler selection to the artifact/engine.
        if MTPLXModelOption.isBonsaiFamilyHint(normalized) {
            return .bonsai
        }
        // Qwen3.8 27B MTPLX family (Bare Speed / Optimized Speed /
        // Optimized Quality). Trunk geometry is identical to the Qwen3.6
        // 27B flagships, so the verify kernels and their quant-bits gates
        // carry over; the launch contract (turbo + the official 1.0
        // thinking sampler) is the model card's, not the 3.6 coding one.
        if normalized.contains("qwen3.8-27b-mtplx")
            || normalized.contains("qwen38-27b")
            || family == "qwen3_8"
        {
            return .qwen38_27B
        }
        // 27B Speed family (4-bit affine, incl. the -FP16 sibling).
        if normalized.contains("qwen3.6-27b-mtplx-optimized-speed")
            || normalized.contains("qwen36-27b-optimized-speed")
        {
            return .qwen36_27BOptimizedSpeed
        }
        // 27B Quality family (8-bit affine). The substring also matches the
        // -FP16 sibling (M1/M2 quality routing target, added 2026-07-07),
        // which shares the q8 packs the ULP-exact vk kernels cover.
        if normalized.contains("qwen3.6-27b-mtplx-optimized-quality")
            || normalized.contains("qwen36-27b-optimized-quality")
        {
            return .qwen36_27BOptimizedQuality
        }
        // Tencent Hy3 295B MoE (hy_v3): dynamic 2-bit MTPLX artifact.
        if normalized.contains("hy3-295b") || normalized.contains("hunyuan-3") {
            return .hy3
        }
        if normalized.contains("step3.7")
            || normalized.contains("step-3.7")
            || normalized.contains("step3p5")
            || normalized.contains("step-3.5")
            || normalized.contains("stepfun")
        {
            return .step
        }
        if normalized.contains("gemma4")
            || normalized.contains("gemma-4")
            || normalized.contains("gemma-4-")
            || family == "gemma4"
        {
            return .gemma4
        }
        let marker = URL(fileURLWithPath: NSString(string: model).expandingTildeInPath)
            .appendingPathComponent("mtplx_pair.json")
            .path
        if FileManager.default.fileExists(atPath: marker) {
            return .gemma4
        }
        if family == "glm" || family == "deepseek" || family == "unknown" {
            return .genericAROrCustom
        }
        return .qwenDefault
    }

    /// The Qwen 3.6 35B-A3B packs the engine serves on its MoE lane
    /// (public.py QWEN36_35B_LANE_MODEL_IDS): Speed, Balance and their FP16
    /// siblings.
    static func runsQwen36MoELane(_ model: String) -> Bool {
        let normalized = model.lowercased().replacingOccurrences(of: "_", with: "-")
        return detect(model) == .qwen36_35BOptimizedSpeed
            || normalized.contains("qwen3.6-35b-a3b-mtplx-optimized-balance")
            || normalized.contains("qwen36-35b-a3b-optimized-balance")
    }

    /// A "-FP16" precision sibling of a base artifact - the variant the
    /// legacy (M1/M2) tier routes to. Same INT4 packs; BF16 floats
    /// downcast to FP16.
    static func isFP16PrecisionVariant(_ model: String) -> Bool {
        let normalized = model
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        return normalized.contains("-fp16")
    }
}

private struct TargetPreset {
    private static let step37AdapterResourceName = "c4-mtp-adapter-20260603-134243-r4"

    var schedulerMode: String = "serial"
    var batchingPreset: String = "latency"
    var profile: String? = nil
    var maxActiveRequests: Int? = nil
    var decodeBatchMax: Int? = nil
    var batchWaitMs: Double? = nil
    // Never set by a target or performance preset (PX.0): the prefill chunk
    // is a model-tuned value the served family owns in the engine
    // (mtplx/backends/family_settings.py), and a launch flag beats that
    // block on every request. Only the user's own Settings value is passed.
    var prefillChunkTokens: Int? = nil
    var depth: Int? = nil
    var verifyStrategy: String? = nil
    var verifyCore: String? = nil
    var mtpAdapterPath: String? = nil
    var mergeMTPAdapter: Bool = false
    var mtpQuantBits: Int? = nil
    var mtpQuantGroupSize: Int = 64
    var mtpQuantMode: String = "affine"
    var ssdSessionCache: String = "on"
    var temperature: Double? = nil
    var topP: Double? = nil
    var topK: Int? = nil
    var draftTemperature: Double? = nil
    var draftTopP: Double? = nil
    var draftTopK: Int? = nil
    var toolPromptMode: String? = nil
    var chatTemplateProfile: String? = nil
    var adaptivePolicy: String? = nil
    var adaptiveMinDepth: Int? = nil
    var adaptiveEVBaseDepth: Int? = nil
    var adaptiveEVWarmupFullDepthCycles: Int? = nil
    var adaptiveEVExplorationInterval: Int? = nil
    var reasoning: String? = nil
    var preserveThinking: String? = nil
    var reasoningParser: String? = nil
    var reasoningEffort: String? = nil
    var acceptsSettingsReasoning: Bool = true
    var environment: [String: String] = [:]

    /// Mirrors mtplx/launch_lane.py PI_SCHEDULER_MODE / PI_BATCHING_PRESET.
    static let piSchedulerMode = "serial"
    static let piBatchingPreset = "latency"

    /// The expected_value policy's tuning values, the engine's own defaults
    /// (`--adaptive-min-depth`, `--adaptive-ev-base-depth`,
    /// `--adaptive-ev-warmup-full-depth-cycles`,
    /// `--adaptive-ev-exploration-interval`). Every launch that names the
    /// policy states these four.
    static let expectedValueMinDepth = 1
    static let expectedValueBaseDepth = 2
    static let expectedValueWarmupFullDepthCycles = 4
    static let expectedValueExplorationInterval = 32

    static func physicalMemoryBytes(
        processEnvironment: [String: String]
    ) -> UInt64 {
        HardwareInspector.testMemoryBytes(processEnvironment) ?? ProcessInfo.processInfo.physicalMemory
    }

    private static func codingAgentRuntimeEnvironment(
        processEnvironment: [String: String]
    ) -> [String: String] {
        _ = processEnvironment
        var environment = [
            // Route only - the MIN_CONTEXT/MIN_Q/MAX_Q overrides (32768/3/5,
            // unmeasured 1.0.0 launch values) are gone so the engine defaults
            // (65536/4/5) govern. Issue #228: async_per_head below 64k
            // measured 4-7x SLOWER decode at 43k ctx; restoring the engine
            // threshold recovered 4-6.8x on the reporter's table.
            "MTPLX_VLLM_METAL_PAGED_GQA_SDPA_ROUTE": "async_per_head",
            "MTPLX_SESSION_BLOCK_PREFIX_RESTORE": "1",
            // MTPLX_SESSION_BANK_MAX_ENTRIES is deliberately left to the engine's
            // automatic policy (aligned across app, `mtplx start`, and `mtplx serve`)
            // so coding-agent presets never hard-cap concurrent sessions at 6 or 32;
            // explicit bounded/minimal policies and user overrides still set it.
            "MTPLX_POSTCOMMIT_WAIT_TIMEOUT_S": "30.0",
            "MTPLX_DYNAMIC_PAGED_KV_MAX_INITIAL_NEW_TOKENS": "4096",
            // Model/profile defaults own distribution evaluation and verify
            // width, as in the CLI. Generic lazy pins mask Flash-Next's
            // batched fixed-M4 lane; lazy bonus alone also removes its fourth row.
            "MTPLX_OPENCODE_TOOL_HISTORY_LIVE_FRONTIER": "1",
            "MTPLX_SESSION_LIVE_FRONTIER_REFERENCE_RESTORE": "1",
            // The read-inspection compactor and force-answer contract are no
            // longer launched here: an explicit env re-arms them even under
            // the engine's passthrough default (MTPLX_AGENT_REWRITES), so the
            // app exporting them silently rewrote agent transcripts. Users
            // who want them set the MTPLX_* limits themselves.
            "MTPLX_TOOL_PROMPT_MODE": "hybrid",
            "MTPLX_CHAT_TEMPLATE_PROFILE": "local_qwen36",
        ]
        // "auto": the engine budgets half of the RAM left after the model
        // weights (floor 1 GiB, cap 48 GiB). Replaces the flat 24G/8G tier
        // that ignored the loaded model's size - safe on 32 GB Macs, roomy
        // on 128 GB ones. Explicit user limits from Settings override this
        // after the base environment merge.
        environment["MTPLX_SESSION_BANK_MAX_BYTES"] = "auto"
        environment["MTPLX_SESSION_BANK_PER_SESSION_BYTES"] = "auto"
        return environment
    }

    func applyingModelDefaults(
        for model: String,
        processEnvironment: [String: String] = ProcessInfo.processInfo.environment
    ) -> TargetPreset {
        applyingModelDefaults(
            for: ModelLaunchFamily.detect(model),
            processEnvironment: processEnvironment
        )
    }

    func applyingModelDefaults(
        for launchFamily: ModelLaunchFamily,
        processEnvironment: [String: String] = ProcessInfo.processInfo.environment
    ) -> TargetPreset {
        switch launchFamily {
        case .qwen36_35BOptimizedSpeed:
            return applyingQwen36_35BOptimizedSpeedDefaults()
        case .qwen36_27BOptimizedSpeed:
            return applyingQwen36_27BOptimizedSpeedDefaults()
        case .qwen36_27BOptimizedQuality:
            return applyingQwen36_27BOptimizedQualityDefaults()
        case .qwen35_9BOptimizedSpeed:
            return applyingQwen35_9BOptimizedSpeedDefaults()
        case .qwen38_27B:
            return applyingQwen38_27BDefaults()
        case .bonsai:
            // A qwen3_8 family pack: its sampler is the family's 1.0 / 0.95 /
            // 20, resolved by the engine from the pack. The coding targets'
            // 3.6-era temperature 0.6 must not ride along as an explicit
            // flag and replace it. Nor must OpenCode's depth 3: the pack
            // stamps its own measured depth, 1.
            var preset = applyingEngineOwnedSampler()
            preset.depth = nil
            return preset
        case .flashNext:
            return applyingFlashNextDefaults()
        case .qwen4Released:
            return applyingQwen4ReleasedDefaults()
        case .qwen4MoEReleased:
            // Engine QWEN4_MOE_DRAFT_SEMANTICS: depth 2 is the family's
            // measured default (each extra verify row wakes more routed
            // experts). OpenCode's literal depth 3 is a dense-Qwen decision;
            // inherited here it would reach `mtplx serve` as an explicit
            // `--depth 3` and replace the pack default the offline controls
            // show. Cleared, the engine picks the depth, as on every other
            // target. A compatible per-model tune still applies.
            var preset = applyingQwen4ReleasedDefaults()
            preset.depth = nil
            return preset
        case .qwenDefault:
            return self
        case .gemma4:
            return applyingGemma4Defaults()
        case .step:
            return applyingStepDefaults(processEnvironment: processEnvironment)
        case .hy3:
            return applyingHy3Defaults()
        case .inkling2:
            return applyingInklingDefaults()
        case .nemochonk:
            var preset = applyingEngineOwnedDefaults()
            // Drop OpenCode's depth 3 so the engine can pick Nano's depth for this Mac.
            preset.depth = nil
            return preset
        case .laguna:
            return applyingLagunaDefaults()
        case .genericAROrCustom:
            return applyingEngineOwnedDefaults()
        }
    }

    /// Engine-owned non-Qwen / third-party `mlx_lm_ar` defaults: sampler, tool-call format,
    /// and chat template belong to the backend descriptor and model contract rather than a
    /// coding-target preset's Qwen pins (`--tool-prompt-mode hybrid`, `--chat-template-profile
    /// local_qwen36`, or 0.6/0.95/20). Clearing both the CLI fields and the coding-agent
    /// environment vars prevents `mlx_lm_ar` daemons from inheriting stale Qwen hybrid
    /// defaults via `MTPLX_TOOL_PROMPT_MODE` / `MTPLX_CHAT_TEMPLATE_PROFILE`.
    private func applyingEngineOwnedDefaults(
        clearCodingAgentToolAndTemplateEnv: Bool = true
    ) -> TargetPreset {
        var preset = self
        preset.temperature = nil
        preset.topP = nil
        preset.topK = nil
        preset.draftTemperature = nil
        preset.draftTopP = nil
        preset.draftTopK = nil
        preset.toolPromptMode = nil
        preset.chatTemplateProfile = nil
        if clearCodingAgentToolAndTemplateEnv {
            preset.environment.removeValue(forKey: "MTPLX_TOOL_PROMPT_MODE")
            preset.environment.removeValue(forKey: "MTPLX_CHAT_TEMPLATE_PROFILE")
        }
        return preset
    }

    /// Inkling 2 Mini's sampler, tool-call format and chat template belong to the engine's
    /// family law (INKLING_DESCRIPTOR: temperature 1.0 over the whole distribution, its native
    /// tool calls, the tokenizer's own template), the values bare `mtplx serve` and
    /// `mtplx start <client>` resolve. The coding-agent presets' Qwen values do not apply:
    /// an explicit `--tool-prompt-mode hybrid` or `--chat-template-profile local_qwen36` makes
    /// `mtplx serve` refuse to start Inkling, and an explicit 0.6/0.95/20 replaces the model's
    /// own sampler. So an Inkling launch passes none of them and leaves them to the engine.
    /// The coding-agent environment stays as it is, the same block `mtplx start` exports: the
    /// engine forwards the descriptor's tool format and template to the daemon as flags, so
    /// the environment's Qwen defaults never reach an Inkling daemon.
    private func applyingInklingDefaults() -> TargetPreset {
        var preset = applyingEngineOwnedDefaults(clearCodingAgentToolAndTemplateEnv: false)
        preset.adaptivePolicy = nil
        preset.adaptiveMinDepth = nil
        preset.adaptiveEVBaseDepth = nil
        preset.adaptiveEVWarmupFullDepthCycles = nil
        preset.adaptiveEVExplorationInterval = nil
        return preset
    }

    /// Laguna S-2.1 runs target-only AR (`LAGUNA_AR_DESCRIPTOR`): leave sampler, tool prompt
    /// mode, and chat template to the descriptor, and strip speculative adaptive-depth pins.
    private func applyingLagunaDefaults() -> TargetPreset {
        var preset = applyingEngineOwnedDefaults()
        preset.adaptivePolicy = nil
        preset.adaptiveMinDepth = nil
        preset.adaptiveEVBaseDepth = nil
        preset.adaptiveEVWarmupFullDepthCycles = nil
        preset.adaptiveEVExplorationInterval = nil
        return preset
    }

    private func applyingQwen36_27BOptimizedSpeedDefaults() -> TargetPreset {
        var preset = self
        // Turbo = sustained plus the clean-room NAX verify kernels
        // (engine TURBO_PROFILE carries the env). Chat lane measured
        // 2026-07-02: 44.7 -> 58-60 tok/s on the app launch flags.
        // The FP16 sibling (what the M1/M2 tier routes to) was promoted
        // per-artifact on 2026-07-07 after its first e2e measurement:
        // same INT4/g64 weight packs the vk kernels cover, turbo measured
        // 1.98-2.08x over true AR (55-60 tok/s D3 vs 27-29 AR, acceptance
        // 86/66/51, peak 18.6 GB) vs 1.34x on sustained, whose fp16
        // verify-hidden-eval tax eats ~84% of decode wall. Same
        // measurement-first discipline that admitted Quality q8.
        preset.profile = "turbo"
        preset.applyQwen36ThinkingSampler()
        return preset
    }

    private func applyingQwen36_27BOptimizedQualityDefaults() -> TargetPreset {
        var preset = self
        // 8-bit Quality also gets turbo: the q8 verify_kernels branch is
        // ULP-exact and measured +22-40% on the chat lane 2026-07-03
        // (31-36 -> 43-44 tok/s; verify 81-93 -> 61-64 ms/call). The old
        // "Quality stays sustained" ruling was about compiled verify
        // (-15/-18%), which turbo does not use. The Quality-FP16 sibling
        // (M1/M2 tier, built 2026-07-07) measured 2.5x over true AR under
        // turbo on its own artifact (43.8/42.1 vs 17.4 tok/s D3).
        preset.profile = "turbo"
        preset.applyQwen36ThinkingSampler()
        return preset
    }

    private func applyingQwen35_9BOptimizedSpeedDefaults() -> TargetPreset {
        var preset = self
        // 6-bit 9B earned turbo on 2026-07-07 when the 6-bit hexpack
        // split-K verify kernels landed: live ABBA on the artifact
        // measured MTP D3 110/102 tok/s under turbo vs 90/69 sustained
        // (true AR 62-65 flat both profiles). Exactness gated vs stock
        // across {bf16, fp16} x gs{32, 64, 128}; the load-time selfcheck
        // re-proves it on every user's silicon.
        preset.profile = "turbo"
        preset.applyQwen36ThinkingSampler()
        return preset
    }

    private func applyingQwen38_27BDefaults() -> TargetPreset {
        var preset = self
        // Qwen3.8 27B rides the same 4/8-bit affine packs the vk/NAX verify
        // kernels cover (trunk geometry identical to the 3.6 27B flagships),
        // so it launches turbo like them; the day-one A/B on the real
        // artifacts owns the final ruling before release. Sampler is the
        // model card's official thinking-mode triple (1.0/0.95/20), NOT the
        // 3.6-era 0.6 coding sampler. reasoning_effort and preserve_thinking
        // are deliberately not pinned here: the server's qwen3_8 family
        // policy resolves them (measured coding default medium, preserve) and
        // stays the single owner.
        preset.profile = "turbo"
        preset.temperature = 1.0
        preset.topP = 0.95
        preset.topK = 20
        // The draft sampler is deliberately NOT pinned for this family. Each
        // 3.8 artifact stamps its measured `recommended_draft_sampler` in
        // mtplx_runtime.json and the server resolves it from the stamp - the
        // same path `mtplx serve` takes with zero flags. (Which number is
        // right belongs to the artifact: the drop-day strict max-fan A/B
        // measured draft 1.0 over the earlier uncontrolled 0.6 for Bare
        // Speed - the stamp is the restamp surface, never this file.) One
        // owner, so the app and the CLI serve the
        // same draft sampler for the same artifact (incl. the FP16 siblings)
        // and a stamp change never needs an app release. A user-set sampler
        // in Settings still carries to the draft, as for every family.
        return preset
    }

    private func applyingFlashNextDefaults() -> TargetPreset {
        var preset = self
        // Flash-Next (qwen4_exp) shares the 27B's Qwen think-tag codec but
        // its family default effort is xhigh (engine
        // QWEN4_EXP_REASONING_CODEC, founder call 2026-08-28); pinning it
        // here keeps the app launch on the family default the way the Step
        // preset does. A user-set effort in Settings still overrides.
        // Profile, sampler, and draft sampler are deliberately NOT pinned:
        // the engine's qwen4_exp contract (QWEN4_EXP_SAMPLER_DEFAULTS, the
        // turbo allowlist, the artifact draft-sampler stamp) owns them, so
        // the app and the CLI launch identically.
        preset.reasoningParser = "qwen3"
        preset.reasoningEffort = "xhigh"
        // "NOT pinned" must also hold on targets whose preset pre-fills the
        // 3.6-era coding sampler (openCode/hermes 0.6, pi's top-p/top-k):
        // an inherited value reaches `mtplx serve` as an explicit flag, which
        // suppresses the boot-time pack-stamp injection and served OpenCode
        // Flash-Next at target 0.6 against the family's 1.0 - with the draft
        // still at the stamp's 1.0, a mismatched verify pair (request-log
        // receipt 2026-08-28, port 8000). Clearing the slots restores the
        // zero-flag boot path on those targets (they never carry the
        // Settings sampler - targetCarriesSettingsSampler); chat-lane
        // targets still carry a user-set Settings sampler unchanged.
        preset.temperature = nil
        preset.topP = nil
        preset.topK = nil
        preset.draftTemperature = nil
        preset.draftTopP = nil
        preset.draftTopK = nil
        return preset
    }

    /// Released Qwen 4 (qwen4, qwen4_moe: Qwen4-35B-A3B). The engine's family
    /// contract owns everything a launch could pin: the official sampler
    /// (QWEN4_EXP_SAMPLER_DEFAULTS, 1.0/0.95/20) and the pack's stamped draft
    /// sampler, the Qwen 4 reasoning codec (QWEN4_REASONING_CODEC, which the
    /// daemon selects by family; it is not a `--reasoning-parser` choice) and
    /// its default effort (high). So the app passes none of them, as
    /// `mtplx serve` with no flags does (launch_lane.SAMPLER_OWNING_FAMILIES).
    ///
    /// The slots are cleared, not just left alone: the OpenCode and Hermes
    /// presets pre-fill the 3.6-era coding sampler (0.6) and Pi its
    /// top-p/top-k, and an inherited value reaches `mtplx serve` as an
    /// explicit flag that replaces the family's 1.0. The coding-agent
    /// environment and tool prompt mode stay as the target set them, while
    /// ResolvedDaemonArgs omits the Qwen 3.6 chat template profile flag outside
    /// Qwen 3.5 / Qwen 3.6 so the engine applies its tokenizer rewrite (matching
    /// `mtplx start <client>` and `mtplx serve`). A sampler the user set in
    /// Settings still rides on the chat-lane targets.
    private func applyingQwen4ReleasedDefaults() -> TargetPreset {
        applyingEngineOwnedSampler()
    }

    /// Clears every sampler slot a target pre-filled, so the engine's own
    /// family sampler and the pack's stamped draft sampler apply, as they
    /// do for `mtplx serve` with no flags. Everything else the target set
    /// (tool prompt mode, chat template, environment) stays.
    private func applyingEngineOwnedSampler() -> TargetPreset {
        var preset = self
        preset.temperature = nil
        preset.topP = nil
        preset.topK = nil
        preset.draftTemperature = nil
        preset.draftTopP = nil
        preset.draftTopK = nil
        return preset
    }

    // Qwen3.6 thinking-mode recommended sampling (0.6/0.95/20) - the
    // same triple the 35B and Step presets already pin. The 27B models
    // had no launch family until 2026-07-02 and silently fell through
    // to the CLI default of 1.0.
    private mutating func applyQwen36ThinkingSampler() {
        temperature = 0.6
        topP = 0.95
        topK = 20
        draftTemperature = 0.6
        draftTopP = 0.95
        draftTopK = 20
    }

    private func applyingQwen36_35BOptimizedSpeedDefaults() -> TargetPreset {
        var preset = self
        preset.temperature = 0.6
        preset.topP = 0.95
        preset.topK = 20
        preset.draftTemperature = 0.6
        preset.draftTopP = 0.95
        preset.draftTopK = 20
        preset.chatTemplateProfile = "local_qwen36"
        preset.reasoningParser = "qwen3"
        return preset
    }

    private func applyingHy3Defaults() -> TargetPreset {
        var preset = self
        // Tencent Hy3 official inference settings (generation_config.json):
        // temperature 0.9, top_p 1.0, top_k off - NOT the Qwen 0.6/0.95/20
        // coding triple. Depth 1: the model ships a single NextN head and
        // deeper reuse drafts carry ~20% positional acceptance (pure tax).
        // Profile stays nil so the runtime contract's recommended profile
        // (sustained) and the hy_v3 descriptor own the launch defaults.
        preset.profile = nil
        preset.depth = 1
        preset.temperature = 0.9
        preset.topP = 1.0
        preset.topK = 0
        preset.draftTemperature = 0.9
        preset.draftTopP = 1.0
        preset.draftTopK = 0
        preset.toolPromptMode = nil
        preset.chatTemplateProfile = "tokenizer"
        preset.environment.removeValue(forKey: "MTPLX_TOOL_PROMPT_MODE")
        preset.environment["MTPLX_CHAT_TEMPLATE_PROFILE"] = "tokenizer"
        return preset
    }

    private func applyingGemma4Defaults() -> TargetPreset {
        var preset = self
        // Gemma assistant bundles have their own runtime contract. Benchmark's
        // Qwen burst profile must not leak into that path.
        preset.profile = nil
        // Assistant-pair acceptance collapses by draft position
        // ([68.5, 45, 31, 21, 16]% measured 2026-07-03), making blocks
        // past 2 EV-negative: depth 6 decoded 23-24.5 tok/s in-app vs
        // 30.9 at depth 2 (+27%). Matches the engine's default cap; a
        // measured per-model tune still overrides via
        // resolvedDraftControlValue.
        preset.depth = 2
        preset.temperature = 1.0
        preset.topP = 0.95
        preset.topK = 64
        preset.draftTemperature = 1.0
        preset.draftTopP = 0.95
        preset.draftTopK = 64
        preset.toolPromptMode = nil
        preset.chatTemplateProfile = "tokenizer"
        preset.reasoningParser = "gemma4"
        preset.adaptivePolicy = nil
        preset.adaptiveMinDepth = nil
        preset.adaptiveEVBaseDepth = nil
        preset.adaptiveEVWarmupFullDepthCycles = nil
        preset.adaptiveEVExplorationInterval = nil
        if preset.reasoning == nil {
            preset.reasoning = "auto"
        }
        preset.environment.removeValue(forKey: "MTPLX_TOOL_PROMPT_MODE")
        preset.environment["MTPLX_CHAT_TEMPLATE_PROFILE"] = "tokenizer"
        return preset
    }

    private func applyingStepDefaults(
        processEnvironment: [String: String]
    ) -> TargetPreset {
        var preset = self
        // The Step product lane is the measured q4-aware D1 path from
        // the Step 3.7 work: D2/D3, adapter merge, and target-prefix
        // verifier all lost the broad gate and stay out of app defaults.
        preset.profile = nil
        preset.depth = 1
        preset.verifyStrategy = "trim_commit"
        preset.verifyCore = "stock"
        preset.mtpAdapterPath = Self.step37AdapterPath(
            processEnvironment: processEnvironment
        )
        preset.mergeMTPAdapter = false
        preset.mtpQuantBits = 4
        preset.mtpQuantGroupSize = 64
        preset.mtpQuantMode = "affine"
        preset.temperature = 0.6
        preset.topP = 0.95
        preset.topK = 20
        preset.draftTemperature = 0.6
        preset.draftTopP = 0.95
        preset.draftTopK = 20
        preset.toolPromptMode = nil
        preset.chatTemplateProfile = "tokenizer"
        preset.reasoning = "auto"
        preset.preserveThinking = "auto"
        preset.reasoningParser = "step3p5"
        preset.reasoningEffort = "low"
        preset.acceptsSettingsReasoning = true
        preset.adaptivePolicy = nil
        preset.adaptiveMinDepth = nil
        preset.adaptiveEVBaseDepth = nil
        preset.adaptiveEVWarmupFullDepthCycles = nil
        preset.adaptiveEVExplorationInterval = nil
        preset.environment.removeValue(forKey: "MTPLX_TOOL_PROMPT_MODE")
        preset.environment["MTPLX_CHAT_TEMPLATE_PROFILE"] = "tokenizer"
        preset.environment.removeValue(forKey: "MTPLX_VLLM_METAL_PAGED_GQA_SDPA_ROUTE")
        preset.environment.removeValue(forKey: "MTPLX_VLLM_METAL_PAGED_GQA_SDPA_MIN_CONTEXT")
        preset.environment.removeValue(forKey: "MTPLX_VLLM_METAL_PAGED_GQA_SDPA_MIN_Q")
        preset.environment.removeValue(forKey: "MTPLX_VLLM_METAL_PAGED_GQA_SDPA_MAX_Q")
        return preset
    }

    private static func step37AdapterPath(
        processEnvironment: [String: String]
    ) -> String? {
        if let override = processEnvironment["MTPLX_STEP_MTP_ADAPTER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty
        {
            return override
        }

        if let bundled = bundledStep37AdapterPath() {
            return bundled
        }

        var packageRoot = URL(fileURLWithPath: #filePath)
        for _ in 0..<4 {
            packageRoot.deleteLastPathComponent()
        }
        let sourceResourceCandidate = packageRoot
            .appendingPathComponent("Sources")
            .appendingPathComponent("MTPLXAppCore")
            .appendingPathComponent("Resources")
            .appendingPathComponent("StepAdapters")
            .appendingPathComponent("\(step37AdapterResourceName).npz")
        if FileManager.default.fileExists(atPath: sourceResourceCandidate.path) {
            return sourceResourceCandidate.path
        }

        var cursor = URL(fileURLWithPath: #filePath)
        for _ in 0..<6 {
            cursor.deleteLastPathComponent()
        }
        let candidate = cursor
            .appendingPathComponent("outputs")
            .appendingPathComponent("adapters")
            .appendingPathComponent("\(step37AdapterResourceName).npz")
        return FileManager.default.fileExists(atPath: candidate.path)
            ? candidate.path
            : nil
    }

    private static func bundledStep37AdapterPath() -> String? {
        guard let url = Bundle.main.url(
            forResource: step37AdapterResourceName,
            withExtension: "npz",
            subdirectory: "StepAdapters"
        ) else {
            return nil
        }
        return FileManager.default.fileExists(atPath: url.path) ? url.path : nil
    }

    /// Per-target defaults, mirroring `mtplx start <target>` from the
    /// release CLI. Verified against `mtplx start opencode --dry-run
    /// --json` in the V1 release LOG.
    static func preset(
        for target: LaunchTarget?,
        processEnvironment: [String: String] = ProcessInfo.processInfo.environment
    ) -> TargetPreset {
        guard let target else { return TargetPreset(reasoning: "auto") }
        switch target {
        case .chat:
            // In-app chat is one foreground stream. Keep its daemon launch
            // aligned with the old browser WebUI path; coding-agent runtime
            // extras belong to Pi/OpenCode/custom-client targets, not plain
            // chat. Auto-mode default only: an explicit Settings
            // Performance mode overrides this preset (#325).
            return TargetPreset(
                schedulerMode: "serial",
                batchingPreset: "solo",
                ssdSessionCache: "on",
                reasoning: "auto"
            )
        case .pi:
            // Pi is still a coding-agent surface: its own prompt is
            // shorter than OpenCode's, but tool-history turns can still
            // cross the long-context verify-cost cliff. Give it the
            // coding-agent batch lane without OpenCode's four-slot
            // sidecar posture, enable SSD session cache parity with
            // `mtplx start pi`, and use the same measured sampler as
            // OpenCode. Reasoning is app-owned; the
            // preset must not silently enable thinking behind the UI.
            // Draft sampler stays model/stamp-owned - never target-pinned
            // (see the openCode case).
            // Leave long-context depth policy to the sustained runtime profile.
            // The launch-readiness Pi runs showed D2 is the current failing lane
            // above 20k, so the app must not silently cap Pi below its configured
            // depth before the runtime can measure the actual request.
            //
            // The May-era Pi compaction battery (tool-result 1200-char
            // threshold + read-inspection line caps) is gone: explicit envs
            // re-arm those compactors past the engine's passthrough default,
            // and they were rewriting Pi transcripts behind the user's back
            // (#282). Pi now gets the same clean lane as every other client.
            let piEnv = codingAgentRuntimeEnvironment(
                processEnvironment: processEnvironment
            )
            // Scheduler lane (PX.1, 2026-09-18): Pi used to launch on the
            // ar_batch agent lane here (2 slots, 50 ms batch wait) and on
            // serial from `mtplx start pi`: same client, two engine paths.
            // Both are serial now, the lane the OpenCode preset measured
            // faster for single-stream coding turns (51.4 against 36.8
            // decode tok/s at 8K). The owner is one constant in the engine,
            // mtplx/launch_lane.py PI_SCHEDULER_MODE, and
            // LaunchLaneParityTests fails if this preset parts from it. An
            // explicit Settings Performance mode still overrides it (#325).
            return TargetPreset(
                schedulerMode: TargetPreset.piSchedulerMode,
                batchingPreset: TargetPreset.piBatchingPreset,
                ssdSessionCache: "on",
                topP: 0.95,
                topK: 20,
                toolPromptMode: "hybrid",
                chatTemplateProfile: "local_qwen36",
                adaptivePolicy: "expected_value",
                adaptiveMinDepth: expectedValueMinDepth,
                adaptiveEVBaseDepth: expectedValueBaseDepth,
                adaptiveEVWarmupFullDepthCycles: expectedValueWarmupFullDepthCycles,
                adaptiveEVExplorationInterval: expectedValueExplorationInterval,
                reasoning: "auto",
                preserveThinking: "auto",
                environment: piEnv
            )
        case .openWebUI:
            // Solo serving; batching off so a single chat request keeps
            // full MTP throughput. Response length is owned by the
            // request/client or explicit live settings, never hidden
            // launch presets.
            return TargetPreset(
                schedulerMode: "serial",
                batchingPreset: "solo",
                ssdSessionCache: "on",
                reasoning: "auto"
            )
        case .openCode:
            // OpenCode's launch card promises D3 MTP. Keep that as the default
            // product path: the fair AR batch lane is useful for explicit
            // throughput experiments, but it is slower than solo MTP on current
            // coding-agent turns and should not silently replace the path users
            // chose. Keep depth 3 literal here: adaptive EV measured well on
            // some long contexts, but it starves short OpenCode turns of real
            // depth-3 drafts and drops the Desktop greeting path back into the
            // 30 tok/s band.
            //
            // Draft sampler deliberately absent: model-family presets or the
            // artifact's stamped recommended_draft_sampler own it (the CLI's
            // zero-flag path injects family/stamp values, provenance-tracked
            // so they never pin). The 3.6-era 0.7 pinned here used to fill
            // the 3.8 family's deliberately-nil draft slot and silently
            // override the stamp's measured 1.0/0.95/20 on every app serve
            // (founder-session receipt 2026-08-21).
            return TargetPreset(
                schedulerMode: "serial",
                batchingPreset: "latency",
                depth: 3,
                ssdSessionCache: "on",
                temperature: 0.6,
                topP: 0.95,
                topK: 20,
                toolPromptMode: "hybrid",
                chatTemplateProfile: "local_qwen36",
                reasoning: "auto",
                environment: codingAgentRuntimeEnvironment(
                    processEnvironment: processEnvironment
                )
            )
        case .hermes:
            // Hermes is a foreground coding agent, not a generic batch client.
            // Auto keeps it on the measured OpenCode latency lane so target
            // drift cannot silently slow the agent chat path; an explicit
            // Settings Performance mode overrides it like every serving
            // target (#325). Draft sampler stays model/stamp-owned - never
            // target-pinned (see the openCode case).
            var env = codingAgentRuntimeEnvironment(
                processEnvironment: processEnvironment
            )
            env["MTPLX_CLIENT"] = "hermes"
            return TargetPreset(
                schedulerMode: "serial",
                batchingPreset: "latency",
                ssdSessionCache: "on",
                temperature: 0.6,
                topP: 0.95,
                topK: 20,
                toolPromptMode: "hybrid",
                chatTemplateProfile: "local_qwen36",
                adaptivePolicy: "expected_value",
                adaptiveMinDepth: expectedValueMinDepth,
                adaptiveEVBaseDepth: expectedValueBaseDepth,
                adaptiveEVWarmupFullDepthCycles: expectedValueWarmupFullDepthCycles,
                adaptiveEVExplorationInterval: expectedValueExplorationInterval,
                reasoning: "auto",
                // As `mtplx start hermes` (mtplx/launch_lane.py
                // _CLIENT_LANES["hermes"]): without it the app's Hermes
                // dropped earlier turns' thinking that the CLI's kept.
                preserveThinking: "auto",
                environment: env
            )
        case .claudeCode, .codex, .deepseekHarness:
            // Single-stream coding agents with long tool histories: the
            // serial lane the OpenCode preset measured faster than the agent
            // batch lane (51.4 against 36.8 decode tok/s at 8K), SSD session
            // cache on like OpenCode and Hermes. Sampler, depth and reasoning
            // effort stay with the model family and the client's request.
            // Owner: mtplx/launch_lane.py _CLIENT_LANES["claude-code"/"codex"/
            // "deepseek-harness"]; LaunchLaneParityTests fails if this preset
            // parts from it.
            //
            // Tool prompt mode and chat template profile ride in the
            // environment only, never on argv, exactly as `mtplx start`
            // launches these clients (launch_lane.agent_env_block exports
            // the block to every agent client; these lanes name no flag).
            // The difference is real: the engine honors a typed
            // `--chat-template-profile` but lets the family replace one
            // that only the environment set. Stating the flag here would
            // serve the app's Claude Code and Codex on another template
            // than the CLI's, so the argv stays silent on both until the
            // engine's lane table says otherwise.
            return TargetPreset(
                schedulerMode: "serial",
                batchingPreset: "latency",
                ssdSessionCache: "on",
                reasoning: "auto",
                environment: codingAgentRuntimeEnvironment(
                    processEnvironment: processEnvironment
                )
            )
        case .other:
            // Custom OpenAI/Anthropic-compatible client. The user picks
            // their own port + API key in the LaunchOverlay inline
            // form; pick a balanced preset that works for both single
            // and 2-3 client agents (Cursor, Cline, several at once).
            return TargetPreset(
                schedulerMode: "ar_batch",
                batchingPreset: "agent",
                maxActiveRequests: 4,
                decodeBatchMax: 4,
                batchWaitMs: 50,
                ssdSessionCache: "on"
            )
        case .benchmark:
            // Native AIME runner: one long math stream at a time.
            // AIME is a sustained 30-question benchmark. Do not force the
            // Qwen cold-burst profile here; the configured runtime profile
            // must remain the source of truth so Settings and first-run
            // defaults actually apply. Draft sampler stays model/stamp-owned
            // - never target-pinned (see the openCode case).
            return TargetPreset(
                schedulerMode: "serial",
                batchingPreset: "latency",
                ssdSessionCache: "off",
                topP: 0.95,
                topK: 20,
                reasoning: "auto"
            )
        }
    }
}
