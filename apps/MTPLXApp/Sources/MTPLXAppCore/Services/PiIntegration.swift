import Darwin
import Foundation

public struct PiConfigResult: Equatable, Sendable {
    public let configPath: String
    public let baseURL: String
    public let modelReference: String
    public let launchCommand: String
    public let didChange: Bool
    public let backupPath: String?
}

public enum PiLaunchAction: String, Equatable, Sendable {
    case launched
    case unavailable
}

public struct PiLaunchResult: Equatable, Sendable {
    public let action: PiLaunchAction
    public let command: String
    public let detail: String
    public let launchedProcessIDs: [Int]
    /// Exact ownership of the Terminal-launched Pi process when it reports
    /// its UUID receipt. Callers must use this lease, not process discovery,
    /// for stale cleanup.
    public let terminalHandoffLease: MTPLXTerminalHandoffLease?

    public init(
        action: PiLaunchAction,
        command: String,
        detail: String,
        launchedProcessIDs: [Int] = [],
        terminalHandoffLease: MTPLXTerminalHandoffLease? = nil
    ) {
        self.action = action
        self.command = command
        self.detail = detail
        self.launchedProcessIDs = launchedProcessIDs
        self.terminalHandoffLease = terminalHandoffLease
    }
}

public struct PiIntegration: Sendable {
    public static let providerID = "mtplx"
    public static let localAPIKey = "mtplx-local"
    public static let codingTools = "read,bash,edit,write,grep,find,ls"
    public static let requestPolicyExtensionName = "mtplx-request-policy.ts"
    public static let agentOperatingHintsFilename = "pi-agent-operating-hints.md"
    public static let agentOperatingHints = """
    MTPLX agent operating hints:
    - Treat tool calls and long context as expensive user-visible latency. Prefer grep/find/ls first, then read only the exact line ranges needed for the next decision.
    - Do not re-read a file or expand adjacent ranges just to be complete. If you have enough evidence, choose the safest useful change and implement it.
    - For broad project tasks, converge after roughly 10 to 14 tool calls: name the best candidate, edit one focused area, then run the relevant build, typecheck, or smoke check.
    - Keep final answers concise and evidence-based. Mention the files changed and checks run; avoid long inventory summaries.
    - If a shell command appears stuck, stop waiting, explain the command, and choose a narrower verification path.
    """

    public let configURL: URL
    /// Per-invocation scripts, receipts, and cancellation markers live here.
    /// Keeping the directory injectable makes ownership deterministic in
    /// service tests without reusing a fixed command filename.
    public let handoffDirectory: URL

    public init(
        configURL: URL = PiIntegration.defaultConfigURL(),
        handoffDirectory: URL = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".mtplx", isDirectory: true)
            .appendingPathComponent("handoffs", isDirectory: true)
    ) {
        self.configURL = configURL
        self.handoffDirectory = handoffDirectory
    }

    public static func defaultConfigURL() -> URL {
        URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".pi")
            .appendingPathComponent("agent")
            .appendingPathComponent("models.json")
    }

    public static func modelID(for model: String) -> String {
        OpenCodeIntegration.modelID(for: model)
    }

    public static func modelReference(for model: String) -> String {
        "\(providerID)/\(modelID(for: model))"
    }

    public static func launchCommand(for model: String) -> String {
        "pi --model \(modelReference(for: model)) --tools \(codingTools) "
            + "--append-system-prompt \(shellQuote(agentOperatingHintsURL().path))"
    }

    public static func agentOperatingHintsURL(
        homeDirectory: String = NSHomeDirectory()
    ) -> URL {
        URL(fileURLWithPath: homeDirectory)
            .appendingPathComponent(".mtplx")
            .appendingPathComponent(agentOperatingHintsFilename)
    }

    @MainActor
    public func launchInTerminal(
        configuration: MTPLXAppConfiguration,
        isCurrent: (() -> Bool)? = nil
    ) async -> PiLaunchResult {
        let command = Self.terminalLaunchCommand(for: configuration.model)
        guard isCurrent?() ?? true else {
            return staleHandoffResult(command: command)
        }
        #if os(macOS)
        let handoff = makeTerminalHandoffFiles()
        do {
            guard isCurrent?() ?? true else { return staleHandoffResult(command: command) }
            try writeTerminalCommandFile(
                command: command,
                configuration: configuration,
                handoff: handoff
            )
        } catch {
            return PiLaunchResult(
                action: .unavailable,
                command: command,
                detail: tr("could not prepare Pi terminal command: %@", String(describing: error))
            )
        }
        guard isCurrent?() ?? true else {
            await cancelPendingTerminalHandoff(handoff)
            return staleHandoffResult(command: command)
        }

        // The terminal the user picked for Pi (Settings, or `pi_opens_in`).
        let opening = ClientOpenings.currentTerminal(.pi)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        process.arguments = ["-a", opening.openApplication, handoff.commandURL.path]
        let stderr = Pipe()
        process.standardError = stderr
        // The backend store calls this from the main actor, so a wedged
        // LaunchServices `open` must cost one bounded window, never
        // beachball the app (#158 pattern).
        let stderrTail = SubprocessTailBuffer(capacity: 4096)
        stderr.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if !chunk.isEmpty { stderrTail.append(chunk) }
        }
        defer { stderr.fileHandleForReading.readabilityHandler = nil }
        let watchdog = SubprocessWatchdog(process)
        do {
            guard isCurrent?() ?? true else {
                await cancelPendingTerminalHandoff(handoff)
                return staleHandoffResult(command: command)
            }
            try process.run()
            guard watchdog.wait(for: process, timeout: 30) else {
                await cancelPendingTerminalHandoff(handoff)
                return PiLaunchResult(
                    action: .unavailable,
                    command: command,
                    detail: tr("could not open Pi automatically: open timed out after 30s and was terminated")
                )
            }
            guard process.terminationStatus == 0 else {
                await cancelPendingTerminalHandoff(handoff)
                let message = stderrTail.snapshot()
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                return PiLaunchResult(
                    action: .unavailable,
                    command: command,
                    detail: message.isEmpty
                        ? tr("could not open Pi automatically: open exited %@", String(process.terminationStatus))
                        : tr("could not open Pi automatically: %@", message)
                )
            }
            let receipt = await MTPLXTerminalHandoffLease.awaitReceipt(
                handoffID: handoff.handoffID,
                receiptURL: handoff.receiptURL,
                cancellationMarkerURL: handoff.cancellationMarkerURL,
                commandURL: handoff.commandURL,
                isCurrent: isCurrent
            )
            if receipt.cancellationRequested {
                if let lease = receipt.lease {
                    _ = cancelTerminalHandoff(lease)
                }
                let stale = !(isCurrent?() ?? true)
                return PiLaunchResult(
                    action: .unavailable,
                    command: command,
                    detail: stale
                        ? "Pi handoff cancelled because the daemon lifecycle changed."
                        : "Pi Terminal did not report its launch receipt."
                )
            }
            guard let lease = receipt.lease else {
                return PiLaunchResult(
                    action: .unavailable,
                    command: command,
                    detail: tr("Pi Terminal did not report its launch receipt.")
                )
            }
            guard isCurrent?() ?? true else {
                _ = cancelTerminalHandoff(lease)
                return PiLaunchResult(
                    action: .unavailable,
                    command: command,
                    detail: tr("Pi handoff cancelled because the daemon lifecycle changed."),
                    launchedProcessIDs: [lease.processID],
                    terminalHandoffLease: lease
                )
            }
            return PiLaunchResult(
                action: .launched,
                command: command,
                detail: tr("opened Pi in %@", opening.terminalName),
                launchedProcessIDs: [lease.processID],
                terminalHandoffLease: lease
            )
        } catch {
            await cancelPendingTerminalHandoff(handoff)
            return PiLaunchResult(
                action: .unavailable,
                command: command,
                detail: tr("could not open Pi automatically: %@", String(describing: error))
            )
        }
        #else
        return PiLaunchResult(
            action: .unavailable,
            command: command,
            detail: tr("automatic Pi launch currently requires macOS Terminal")
        )
        #endif
    }

    private func staleHandoffResult(command: String) -> PiLaunchResult {
        PiLaunchResult(
            action: .unavailable,
            command: command,
            detail: tr("Pi handoff cancelled because the daemon lifecycle changed.")
        )
    }

    /// Covers every failure after the script is durable. A late Terminal
    /// launch sees the marker; a receipt from the final-check race is reaped
    /// only after proving the exact UUID environment token.
    @MainActor
    private func cancelPendingTerminalHandoff(_ handoff: TerminalHandoffFiles) async {
        let receipt = await MTPLXTerminalHandoffLease.awaitReceipt(
            handoffID: handoff.handoffID,
            receiptURL: handoff.receiptURL,
            cancellationMarkerURL: handoff.cancellationMarkerURL,
            commandURL: handoff.commandURL,
            isCurrent: { false },
            timeoutSeconds: 0,
            delayedCancellationSeconds: 1
        )
        if let lease = receipt.lease {
            _ = cancelTerminalHandoff(lease)
        }
    }

    /// Cancels one exact lease. A stale Store callback must use this method
    /// rather than process discovery or a raw PID list.
    @MainActor
    @discardableResult
    public func cancelTerminalHandoff(_ lease: MTPLXTerminalHandoffLease) -> Bool {
        let cancellationMarked = MTPLXTerminalHandoffLease.writeCancellationMarker(
            at: lease.cancellationMarkerURL
        )
        let commandRemoved = lease.commandURL.map {
            MTPLXTerminalHandoffLease.removeDurableCommandScript(at: $0)
        } ?? true
        let receiptRemoved = lease.receiptURL.map {
            MTPLXTerminalHandoffLease.removeDurableCommandScript(at: $0)
        } ?? true
        let pid = pid_t(lease.processID)
        guard pid > 1,
              MTPLXTerminalHandoffLease.process(pid: pid, hasExactHandoffID: lease.handoffID)
        else { return false }
        Self.terminate(pid: pid)
        return cancellationMarked && commandRemoved && receiptRemoved
    }

    /// `servedWindow` is the window the running daemon published
    /// (`/health` `execution_window`). With it, the window fields MTPLX wrote
    /// earlier are brought to what the engine executes; without it (the write
    /// before the daemon starts) existing window fields are left alone, so a
    /// launch never rewrites them twice.
    ///
    /// `liveVision` is that daemon's `/health` `vision.enabled`: with it, image
    /// input follows what the engine loaded, not what the pack's files say.
    @discardableResult
    public func sync(
        configuration: MTPLXAppConfiguration,
        servedWindow: ServedExecutionWindow? = nil,
        liveVision: Bool? = nil
    ) throws -> PiConfigResult {
        let modelID = Self.modelID(for: configuration.model)
        let modelReference = "\(Self.providerID)/\(modelID)"
        let baseURL = OpenCodeIntegration.baseURLString(
            host: configuration.host,
            port: configuration.port
        )
        let apiKey = configuration.apiKey?.isEmpty == false
            ? configuration.apiKey!
            : Self.localAPIKey
        let contextWindow = ClientContextBudget.window(
            configuration: configuration,
            served: servedWindow,
            defaultWindow: 131_072
        )
        var backupURL: URL?

        // A file Pi accepts (comments, trailing commas) is merged; one that
        // does not parse throws before anything is written (#282).
        let existingRoot = try loadRoot()
        var root = existingRoot ?? [:]
        var providers = root["providers"]?.objectValue ?? [:]
        let freshProvider = Self.providerConfig(
            modelID: modelID,
            baseURL: baseURL,
            apiKey: apiKey,
            contextWindow: contextWindow,
            vision: MTPLXModelOption.supportsVision(model: configuration.model, liveVision: liveVision),
            reasoningEnabled: OpenCodeIntegration.reasoningEnabled(forModelID: modelID)
        )
        let mergedProvider = Self.mergedProviderConfig(
            existing: providers[Self.providerID],
            fresh: freshProvider,
            refreshManagedWindow: servedWindow != nil,
            liveTextOnly: liveVision == false
        )
        providers[Self.providerID] = .object(mergedProvider)
        root["providers"] = .object(providers)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let nextData = try encoder.encode(root)

        let fileManager = FileManager.default
        try fileManager.createDirectory(
            at: configURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let extensionURL = configURL.deletingLastPathComponent()
            .appendingPathComponent("extensions", isDirectory: true)
            .appendingPathComponent(Self.requestPolicyExtensionName)
        let extensionDidChange = try Self.installManagedExtensionFile(
            at: extensionURL,
            source: Self.requestPolicyExtensionSource(
                modelID: modelID,
                injectedMaxTokens: Self.generatedMaxTokens(
                    modelID: modelID,
                    written: mergedProvider,
                    fresh: freshProvider
                ) ?? contextWindow
            )
        )
        let mirrorDidChange = try Self.installManagedExtensionFile(
            at: extensionURL.deletingLastPathComponent().appendingPathComponent("mtplx-settings-sync.ts"),
            source: Self.settingsExtensionSource()
        )

        // A file that already says this is left exactly as the user wrote
        // it, comments and formatting included.
        if let existingRoot, existingRoot == root {
            try? fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: configURL.path)
            return PiConfigResult(
                configPath: configURL.path,
                baseURL: baseURL,
                modelReference: modelReference,
                launchCommand: Self.launchCommand(for: configuration.model),
                didChange: extensionDidChange || mirrorDidChange,
                backupPath: nil
            )
        }

        if fileManager.fileExists(atPath: configURL.path) {
            let backup = uniqueBackupURL(reason: "bak")
            try fileManager.copyItem(at: configURL, to: backup)
            backupURL = backup
        }
        try nextData.write(to: configURL, options: [.atomic])
        try fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: configURL.path)

        return PiConfigResult(
            configPath: configURL.path,
            baseURL: baseURL,
            modelReference: modelReference,
            launchCommand: Self.launchCommand(for: configuration.model),
            didChange: true,
            backupPath: backupURL?.path
        )
    }

    /// The MTPLX-owned Pi extension both writers install (byte-identical to
    /// `mtplx.pi.build_pi_request_policy_extension_source` with
    /// `uncapped=True`; both compare content before rewriting, so the lanes
    /// never fight). It gives MTPLX Pi's real session id and the id of the
    /// session's current entry, and strips exactly the output ceiling Pi
    /// generates for the configured model (the `maxTokens` MTPLX advertises
    /// for it) while leaving explicit user caps alone. Regenerated with the
    /// current model id and window on every sync - a stale pin here silently
    /// disarms both hooks.
    static func settingsExtensionSource() -> String {
        """
        // MTPLX-managed settings mirror. Remove this marker to take ownership.
        export default function (pi: any) {
          let timer: any;
          let syncInFlight: any;
          let clientThinking: any;
          let sessionKey: any;

          const readSettings = async (ctx: any) => {
            const model = ctx.model;
            if (model?.provider !== "mtplx") {
              ctx.ui.setStatus("mtplx-controls", undefined);
              return;
            }
            try {
              const key = String(ctx.sessionManager.getSessionId()) + ":" + model.id;
              if (sessionKey !== key) {
                sessionKey = key;
                clientThinking = undefined;
              }
              const registry = ctx.modelRegistry;
              const auth = registry.getApiKeyAndHeaders
                ? await registry.getApiKeyAndHeaders(model)
                : { ok: true, apiKey: await registry.getApiKey(model) };
              if (!auth.ok) throw new Error(auth.error);
              const headers: any = {};
              for (const [name, value] of Object.entries({ ...model.headers, ...auth.headers })) {
                if (typeof value === "string") headers[name] = value;
              }
              if (auth.apiKey) headers.Authorization = "Bearer " + auth.apiKey;
              // Pi installs a global HTTP dispatcher whose idle connection reuse can
              // delay these small polls. Keep control-plane reads off pooled sockets.
              headers.Connection = "close";
              const base = String(auth.baseUrl || model.baseUrl).replace(/[/]+$/, "");
              const response = await fetch(base + "/mtplx/settings", {
                headers, signal: AbortSignal.timeout(5000),
              });
              if (!response.ok) throw new Error("settings HTTP " + response.status);
              const settings = await response.json();
              if (settings.managed_client_controls === "app") {
                const effort = settings.enable_thinking === false ? "off" : settings.reasoning_effort;
                if (!["off", "low", "medium", "high", "xhigh"].includes(effort)) {
                  throw new Error("unsupported MTPLX reasoning effort: " + effort);
                }
                clientThinking ??= pi.getThinkingLevel();
                if (pi.getThinkingLevel() !== effort) pi.setThinkingLevel(effort);
                ctx.ui.setStatus("mtplx-controls", "MTPLX controls reasoning: " + effort);
              } else {
                if (clientThinking !== undefined) pi.setThinkingLevel(clientThinking);
                clientThinking = undefined;
                ctx.ui.setStatus("mtplx-controls", undefined);
              }
            } catch (error) {
              ctx.ui.setStatus("mtplx-controls", "MTPLX settings sync failed: " + String(error));
            }
          };
          const syncThinking = (ctx: any) => {
            syncInFlight ??= readSettings(ctx).finally(() => { syncInFlight = undefined; });
            return syncInFlight;
          };
          const startSync = async (_event: any, ctx: any) => {
            if (timer) clearInterval(timer);
            await syncThinking(ctx);
            timer = setInterval(() => { if (ctx.isIdle()) void syncThinking(ctx); }, 3000);
            timer.unref?.();
          };
          pi.on("session_start", startSync);
          pi.on("session_switch", startSync);
          pi.on("model_select", startSync);
          pi.on("before_agent_start", async (_event: any, ctx: any) => { await syncThinking(ctx); });
          pi.on("session_shutdown", () => { if (timer) clearInterval(timer); });

        }

        """
    }

    /// Pi's fallback output ceiling for a model whose metadata omits
    /// `maxTokens` (mtplx/pi.py PI_INJECTED_DEFAULT_MAX_TOKENS). MTPLX's
    /// model entry always carries `maxTokens`, so the extension is built
    /// with that advertised value instead.
    static let piLegacyInjectedMaxTokens = 16_384

    /// The `maxTokens` MTPLX advertises in a fresh provider block
    /// (mtplx/pi.py `provider_config["models"][0]["maxTokens"]`).
    static func advertisedMaxTokens(_ provider: [String: JSONValue]) -> Int? {
        provider["models"]?.arrayValue?.first?.objectValue?["maxTokens"]?.intValue
    }

    /// The output ceiling Pi generates for this model: the `maxTokens` it
    /// reads from the provider block being written, which it serializes as
    /// `max_tokens` on every request. That is the fresh value, except on the
    /// write before the daemon starts, which keeps the window pair MTPLX
    /// wrote on an earlier launch: the extension then has to strip that kept
    /// value, the one Pi will send, or nothing is stripped until the daemon
    /// publishes its window. A pair the user edited is their cap and is never
    /// the value stripped.
    static func generatedMaxTokens(
        modelID: String,
        written: [String: JSONValue],
        fresh: [String: JSONValue]
    ) -> Int? {
        let entry = written["models"]?.arrayValue?
            .compactMap(\.objectValue)
            .first { $0["id"]?.stringValue == modelID }
        if let entry, windowFieldsWereWrittenByMTPLX(entry),
           let maxTokens = entry["maxTokens"]?.intValue {
            return maxTokens
        }
        return advertisedMaxTokens(fresh)
    }

    /// `injectedMaxTokens` is the ceiling to strip: the model's advertised
    /// `maxTokens`. With the legacy 16,384 baked in, Pi's serialized
    /// `max_tokens` (the whole context window) was never removed, and every
    /// request reached the server capped at the window instead of uncapped.
    static func requestPolicyExtensionSource(
        modelID: String,
        injectedMaxTokens: Int = piLegacyInjectedMaxTokens
    ) -> String {
        """
        // MTPLX-managed Pi extension. MTPLX keeps this file up to
        // date on every sync. To take ownership (or disable it), edit it and delete
        // this marker line: MTPLX never touches the file again once the marker and
        // the mtplx identifiers below are gone from it.
        const mtplxModelID = "\(modelID)";
        const mtplxUncapped = true;
        const mtplxPiInjectedDefaultMaxTokens = \(injectedMaxTokens);

        export default function (pi: any) {
          pi.on("before_provider_headers", (event: any, ctx: any) => {
            const headers = event?.headers;
            if (!headers || typeof headers !== "object") return;
            const client = Object.entries(headers).find(
              ([key]) => key.toLowerCase() === "x-mtplx-client",
            )?.[1];
            if (client !== "pi") return;
            if (!ctx?.sessionManager) return;
            const existingSession = Object.entries(headers).find(
              ([key]) => key.toLowerCase() === "x-mtplx-session-id",
            )?.[1];
            const sessionId = ctx.sessionManager.getSessionId();
            if (
              (!existingSession || !String(existingSession).trim()) &&
              sessionId !== undefined &&
              sessionId !== null &&
              String(sessionId).trim() !== ""
            ) {
              event.headers["x-mtplx-session-id"] = String(
                sessionId,
              );
            }
            const leaf = ctx.sessionManager.getLeafId();
            if (leaf) event.headers["x-mtplx-client-entry-id"] = String(leaf);
          });

          pi.on("before_provider_request", (event: any) => {
            const payload = event?.payload;
            if (!mtplxUncapped || !payload || typeof payload !== "object") return;
            if (payload.model !== mtplxModelID) return;
            // Strip only Pi's serialized default ceiling; an explicit user cap (any
            // other value) is honored end to end.
            const request = { ...payload };
            let changed = false;
            if (request.max_tokens === mtplxPiInjectedDefaultMaxTokens) {
              delete request.max_tokens;
              changed = true;
            }
            if (request.max_completion_tokens === mtplxPiInjectedDefaultMaxTokens) {
              delete request.max_completion_tokens;
              changed = true;
            }
            if (!changed) return;
            return request;
          });
        }

        """
    }

    /// Write the managed extension into Pi's extensions directory next to
    /// `models.json`. Content-compared before writing so repeat launches
    /// (and the Python `mtplx start pi` writer, which installs the identical
    /// bytes) never churn the file.
    private static func installManagedExtensionFile(
        at url: URL,
        source: String
    ) throws -> Bool {
        let data = Data(source.utf8)
        if let existing = try? Data(contentsOf: url) {
            if existing == data {
                return false
            }
            // A user who replaced the extension with their own content owns
            // the file: MTPLX never overwrites it again (#282). Managed
            // copies are recognized by the marker or the mtplx identifiers.
            let existingText = String(decoding: existing, as: UTF8.self)
            let managed = existingText.contains("MTPLX-managed")
                || existingText.contains("mtplxPiInjectedDefaultMaxTokens")
            if !managed {
                return false
            }
        }
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: url, options: [.atomic])
        try? FileManager.default.setAttributes(
            [.posixPermissions: 0o600],
            ofItemAtPath: url.path
        )
        return true
    }

    /// Existing user values win; MTPLX defaults only fill gaps, recursively.
    private static func fillMissingDeep(
        existing: [String: JSONValue],
        defaults: [String: JSONValue]
    ) -> [String: JSONValue] {
        var merged = existing
        for (key, defaultValue) in defaults {
            if let current = merged[key] {
                if let currentObject = current.objectValue,
                   let defaultObject = defaultValue.objectValue {
                    merged[key] = .object(
                        fillMissingDeep(existing: currentObject, defaults: defaultObject)
                    )
                }
            } else {
                merged[key] = defaultValue
            }
        }
        return merged
    }

    /// User-preserving merge of the MTPLX provider block (#282 clobber fix,
    /// mirrors `mtplx.pi.merge_pi_provider_config`). MTPLX owns the
    /// connection identity - baseUrl/api/apiKey/authHeader and the
    /// x-mtplx-client header - because ports move between launches, and the
    /// `compat` keys it writes, its transport contract with Pi. Every
    /// other key the user edited wins; model entries merge by id, and
    /// user-added models or fields (vision input, custom thinkingLevelMap,
    /// explicit maxTokens) survive a sync untouched. With
    /// `refreshManagedWindow`, a contextWindow/maxTokens pair MTPLX wrote
    /// (`windowFieldsWereWrittenByMTPLX`) takes the served window. With
    /// `liveTextOnly` (the daemon's `/health` reported `vision.enabled ==
    /// false`), the active model's `input` drops a stale "image".
    static func mergedProviderConfig(
        existing: JSONValue?,
        fresh: [String: JSONValue],
        refreshManagedWindow: Bool = false,
        liveTextOnly: Bool = false
    ) -> [String: JSONValue] {
        guard let existingObject = existing?.objectValue else { return fresh }
        var defaults = fresh
        defaults.removeValue(forKey: "models")
        defaults.removeValue(forKey: "headers")
        defaults.removeValue(forKey: "compat")
        var merged = fillMissingDeep(existing: existingObject, defaults: defaults)
        for key in ["baseUrl", "api", "apiKey", "authHeader"] {
            if let value = fresh[key] { merged[key] = value }
        }
        // `compat` says which wire fields the server supports: MTPLX's
        // contract with Pi, not a user preference, so a block an older MTPLX
        // wrote must not outlive the engine that wrote it. A 2.9.x-era
        // `supportsReasoningEffort: false` survived every sync as a "user
        // value" and switched Pi's effort dial off after an upgrade. MTPLX's
        // keys win; compat keys the user added stay. SYNC PAIR: mtplx/pi.py
        // merge_pi_provider_config.
        var compat = existingObject["compat"]?.objectValue ?? [:]
        for (key, value) in fresh["compat"]?.objectValue ?? [:] {
            compat[key] = value
        }
        if !compat.isEmpty {
            merged["compat"] = .object(compat)
        }
        var headers: [String: JSONValue] = [:]
        if let existingHeaders = existingObject["headers"]?.objectValue {
            for (key, value) in existingHeaders where key.lowercased() != "x-mtplx-client" {
                headers[key] = value
            }
        }
        if let freshHeaders = fresh["headers"]?.objectValue {
            for (key, value) in freshHeaders { headers[key] = value }
        }
        merged["headers"] = .object(headers)

        let freshModels = fresh["models"]?.arrayValue ?? []
        guard let existingModels = existingObject["models"]?.arrayValue else {
            merged["models"] = fresh["models"] ?? .array([])
            return merged
        }
        let freshIDs = Set(freshModels.compactMap { $0.objectValue?["id"]?.stringValue })
        // Stale MTPLX-owned entries (our own previous model ids, always
        // "mtplx-"-prefixed) are pruned so switching models does not pile
        // up dead picker rows; user-added models never match the prefix.
        var resultModels = existingModels.filter { entry in
            guard let id = entry.objectValue?["id"]?.stringValue else { return true }
            return !(id.hasPrefix("mtplx-") && !freshIDs.contains(id))
        }
        for freshModel in freshModels {
            guard let freshObject = freshModel.objectValue,
                  let freshID = freshObject["id"]?.stringValue else { continue }
            if let index = resultModels.firstIndex(where: {
                $0.objectValue?["id"]?.stringValue == freshID
            }) {
                let existingEntry = resultModels[index].objectValue ?? [:]
                var entry = fillMissingDeep(existing: existingEntry, defaults: freshObject)
                // `liveTextOnly`: the running engine said it loaded no vision
                // tower, so a kept "image" would let Pi send images it refuses.
                if liveTextOnly
                    || freshObject["input"]?.arrayValue?.contains(.string("image")) == true
                {
                    entry["input"] = freshObject["input"]
                }
                if refreshManagedWindow, Self.windowFieldsWereWrittenByMTPLX(existingEntry) {
                    // The engine's executed window is engine truth, like
                    // `input` above; a pair the user edited stays theirs.
                    entry["contextWindow"] = freshObject["contextWindow"]
                    entry["maxTokens"] = freshObject["maxTokens"]
                }
                resultModels[index] = .object(entry)
            } else {
                resultModels.append(freshModel)
            }
        }
        merged["models"] = .array(resultModels)
        return merged
    }

    /// Whether a model entry's `contextWindow`/`maxTokens` pair is one MTPLX
    /// wrote: `maxTokens` equal to the window. Any other pair is a user edit
    /// and survives every sync (#282). SYNC PAIR: mtplx/pi.py
    /// `_window_fields_written_by_mtplx`.
    static func windowFieldsWereWrittenByMTPLX(_ entry: [String: JSONValue]) -> Bool {
        guard let window = entry["contextWindow"]?.intValue,
              let maxTokens = entry["maxTokens"]?.intValue,
              window > 0
        else { return false }
        return maxTokens == window
    }

    private static func providerConfig(
        modelID: String,
        baseURL: String,
        apiKey: String,
        contextWindow: Int,
        vision: Bool,
        reasoningEnabled: Bool
    ) -> [String: JSONValue] {
        let inkling = MTPLXModelOption.modelFamily(for: modelID) == "inkling2"
        let levelMap: [String: JSONValue] = inkling
            ? ["minimal": .string("minimal"), "xhigh": .string("xhigh"), "max": .string("max")]
            : ["minimal": .null, "xhigh": .string("xhigh")]
        // Mirrors the CLI provider block (mtplx/pi.py build_pi_provider_config):
        // the Qwen thinking format makes Pi 0.84.x serialize exactly the
        // request fields the MTPLX server accepts - top-level enable_thinking
        // plus reasoning_effort mapped through thinkingLevelMap. The server
        // narrows effort to the loaded family's declared tiers; Pi's default
        // level is "medium", the Qwen 3.8 family coding default.
        return [
            "baseUrl": .string(baseURL),
            "api": .string("openai-completions"),
            "apiKey": .string(apiKey),
            "authHeader": .bool(true),
            "headers": .object([
                "x-mtplx-client": .string("pi"),
            ]),
            "compat": .object([
                "supportsDeveloperRole": .bool(false),
                "supportsReasoningEffort": .bool(true),
                "thinkingFormat": .string("qwen"),
                "maxTokensField": .string("max_tokens"),
            ]),
            "models": .array([
                .object([
                    "id": .string(modelID),
                    "name": .string("MTPLX \(modelID)"),
                    "reasoning": .bool(reasoningEnabled),
                    // Pi's ladder is off/minimal/low/medium/high/xhigh/max;
                    // MTPLX vocabulary is low/medium/high/xhigh. null hides
                    // Pi's duplicate "minimal" tier; "xhigh" must be mapped
                    // to appear in Pi's picker at all; "max" stays hidden.
                    "thinkingLevelMap": .object(levelMap),
                    "input": .array(vision ? [.string("text"), .string("image")] : [.string("text")]),
                    "contextWindow": .number(Double(contextWindow)),
                    // Pi silently substitutes a 16,384 output ceiling for
                    // models whose metadata omits maxTokens. Advertise the
                    // real context ceiling: Pi clamps each request to the
                    // room its prompt leaves, and the server caps each answer
                    // to the memory actually free. The request-policy
                    // extension strips exactly this advertised value from
                    // the wire (it is built with it), so an explicit user
                    // cap, any other number, still passes through untouched.
                    "maxTokens": .number(Double(contextWindow)),
                    "cost": .object([
                        "input": .number(0),
                        "output": .number(0),
                        "cacheRead": .number(0),
                        "cacheWrite": .number(0),
                    ]),
                ]),
            ]),
        ]
    }

    /// The current `models.json`, read as Pi reads it, or nil when there is
    /// none. A file that does not parse is left in place and reported
    /// (`ClientConfigFileError`); it used to be moved aside and replaced by
    /// MTPLX's provider alone, which dropped every other provider and any
    /// window pair the user set.
    private func loadRoot() throws -> [String: JSONValue]? {
        try ClientConfigFile.readObject(at: configURL)
    }

    private func uniqueBackupURL(reason: String) -> URL {
        let directory = configURL.deletingLastPathComponent()
        let timestamp = Self.timestamp()
        let basename = configURL.lastPathComponent
        var candidate = directory.appendingPathComponent("\(basename).\(reason)-\(timestamp).bak")
        var index = 2
        while FileManager.default.fileExists(atPath: candidate.path) {
            candidate = directory.appendingPathComponent(
                "\(basename).\(reason)-\(timestamp)-\(index).bak"
            )
            index += 1
        }
        return candidate
    }

    private static func timestamp() -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter.string(from: Date())
    }

    private static func terminalLaunchCommand(for model: String) -> String {
        "\(shellQuote(piExecutable())) --model \(shellQuote(modelReference(for: model))) "
            + "--tools \(shellQuote(codingTools)) --append-system-prompt "
            + "\(shellQuote(agentOperatingHintsURL().path))"
    }

    private static func piExecutable() -> String {
        let home = NSHomeDirectory()
        for path in [
            "/opt/homebrew/bin/pi",
            "/usr/local/bin/pi",
            "\(home)/.local/bin/pi",
            "\(home)/.npm-global/bin/pi",
        ] where FileManager.default.isExecutableFile(atPath: path) {
            return path
        }
        return "pi"
    }

    private static func shellQuote(_ value: String) -> String {
        "'\(value.replacingOccurrences(of: "'", with: "'\\''"))'"
    }

    public static func resolvedWorkspacePath(
        configuration: MTPLXAppConfiguration,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String {
        let configured = MTPLXAppConfiguration.normalizedHermesWorkspacePath(
            configuration.hermesWorkspacePath
        )
        if isDirectory(configured) {
            return configured
        }

        let fallback = MTPLXAppConfiguration.defaultHermesWorkspacePath()
        if isDirectory(fallback) {
            return fallback
        }

        return environment["HOME"] ?? NSHomeDirectory()
    }

    private static func isDirectory(_ path: String) -> Bool {
        var isDirectory = ObjCBool(false)
        return FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory)
            && isDirectory.boolValue
    }

    private struct TerminalHandoffFiles: Sendable {
        let handoffID: UUID
        let commandURL: URL
        let receiptURL: URL
        let cancellationMarkerURL: URL
    }

    private func makeTerminalHandoffFiles() -> TerminalHandoffFiles {
        let handoffID = UUID()
        let suffix = handoffID.uuidString.lowercased()
        return TerminalHandoffFiles(
            handoffID: handoffID,
            commandURL: handoffDirectory.appendingPathComponent("open-pi-\(suffix).command"),
            receiptURL: handoffDirectory.appendingPathComponent("open-pi-\(suffix).pid"),
            cancellationMarkerURL: handoffDirectory.appendingPathComponent("open-pi-\(suffix).cancelled")
        )
    }

    static func isPiAgentCommand(_ command: String) -> Bool {
        let words = commandWords(command)
        guard let first = words.first else { return false }

        if isPiExecutableToken(first) {
            return true
        }

        guard isNodeExecutableToken(first), words.count >= 2 else {
            return false
        }

        let script = words[1]
        let hasPiScript = isPiExecutableToken(script) || isPiAgentScriptToken(script)
        guard hasPiScript else { return false }

        return hasPiLaunchIntent(words)
    }

    private static func terminate(pid: pid_t) {
        guard kill(pid, 0) == 0 else { return }
        _ = kill(pid, SIGTERM)
        for _ in 0..<20 {
            if kill(pid, 0) != 0 { return }
            Thread.sleep(forTimeInterval: 0.05)
        }
        _ = kill(pid, SIGKILL)
    }

    private static func commandWords(_ command: String) -> [String] {
        command
            .split(whereSeparator: { $0.isWhitespace })
            .map { stripShellTokenQuotes(String($0)) }
            .filter { !$0.isEmpty }
    }

    private static func stripShellTokenQuotes(_ token: String) -> String {
        var value = token.trimmingCharacters(in: .whitespacesAndNewlines)
        while value.count >= 2,
              let first = value.first,
              let last = value.last,
              (first == "'" || first == "\""),
              first == last {
            value.removeFirst()
            value.removeLast()
        }
        return value
    }

    private static func isPiExecutableToken(_ token: String) -> Bool {
        URL(fileURLWithPath: token).lastPathComponent == "pi"
    }

    private static func isNodeExecutableToken(_ token: String) -> Bool {
        URL(fileURLWithPath: token).lastPathComponent == "node"
    }

    private static func isPiAgentScriptToken(_ token: String) -> Bool {
        let normalized = token.replacingOccurrences(of: "\\", with: "/")
        return normalized.contains("@earendil-works/pi-coding-agent/")
            && URL(fileURLWithPath: normalized).lastPathComponent == "cli.js"
    }

    private static func hasPiLaunchIntent(_ words: [String]) -> Bool {
        let normalized = Set(words.map { $0.lowercased() })
        if normalized.contains("--tools") {
            return true
        }
        if normalized.contains("--model"),
           words.contains(where: { $0.lowercased().hasPrefix("\(providerID)/") }) {
            return true
        }
        return false
    }

    private func writeTerminalCommandFile(
        command: String,
        configuration: MTPLXAppConfiguration,
        handoff: TerminalHandoffFiles
    ) throws {
        let directory = handoff.commandURL.deletingLastPathComponent()
        try MTPLXTerminalHandoffLease.prepareArtifactDirectory(directory)
        _ = try Self.writeAgentOperatingHintsFile()
        let workspacePath = Self.resolvedWorkspacePath(configuration: configuration)
        let script = """
        #!/bin/zsh
        _mtplx_handoff_cancel=\(Self.shellQuote(handoff.cancellationMarkerURL.path))
        _mtplx_handoff_receipt=\(Self.shellQuote(handoff.receiptURL.path))
        export MTPLX_APP_HANDOFF_ID=\(Self.shellQuote(handoff.handoffID.uuidString.lowercased()))
        if [[ -e "$_mtplx_handoff_cancel" ]]; then
          exit 0
        fi
        cd \(Self.shellQuote(workspacePath))
        if [[ -e "$_mtplx_handoff_cancel" ]]; then
          exit 0
        fi
        umask 077
        print -r -- "$$" > "${_mtplx_handoff_receipt}.$$.tmp"
        mv -f "${_mtplx_handoff_receipt}.$$.tmp" "$_mtplx_handoff_receipt"
        if [[ -e "$_mtplx_handoff_cancel" ]]; then
          exit 0
        fi
        exec \(command)
        """
        try MTPLXTerminalHandoffLease.writeSecureCommandScript(script, to: handoff.commandURL)
    }

    @discardableResult
    private static func writeAgentOperatingHintsFile(
        homeDirectory: String = NSHomeDirectory()
    ) throws -> URL {
        let url = agentOperatingHintsURL(homeDirectory: homeDirectory)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let data = Data(agentOperatingHints.utf8)
        if (try? Data(contentsOf: url)) != data {
            try data.write(to: url, options: [.atomic])
        }
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o600],
            ofItemAtPath: url.path
        )
        return url
    }
}

private extension JSONValue {
    var objectValue: [String: JSONValue]? {
        if case .object(let value) = self { value } else { nil }
    }

    var arrayValue: [JSONValue]? {
        if case .array(let value) = self { value } else { nil }
    }
}
