import Foundation
#if canImport(AppKit)
import AppKit
#endif
#if canImport(SQLite3)
import SQLite3
#endif

public enum OpenCodeIntegrationError: Error, Equatable {
    case invalidTopLevelConfig(String)
    case desktopAppNotFound(String)
    case desktopRelaunchFailed(String)
}

public struct OpenCodeConfigResult: Equatable, Sendable {
    public let configPath: String
    public let baseURL: String
    public let modelReference: String
    public let sessionHeadersPluginPath: String
    public let didChange: Bool
    public let backupPath: String?
    public let reasoningVisibilityPath: String
    public let reasoningVisibilityDidChange: Bool
    public let reasoningVisibilityBackupPath: String?
}

public struct OpenCodeDesktopStateRepairResult: Equatable, Sendable {
    public let path: String
    public let didChange: Bool
    public let backupPath: String?
    public let removedEntries: Int
    public let missingPaths: [String]
    public let status: String
}

public struct OpenCodeDesktopModelReconcileResult: Equatable, Sendable {
    public let servedModelID: String
    public let didChange: Bool
    public let updatedEntries: Int
    public let touchedStores: [String]
    public let status: String

    public init(
        servedModelID: String,
        didChange: Bool,
        updatedEntries: Int,
        touchedStores: [String],
        status: String
    ) {
        self.servedModelID = servedModelID
        self.didChange = didChange
        self.updatedEntries = updatedEntries
        self.touchedStores = touchedStores
        self.status = status
    }
}

public enum OpenCodeDesktopAction: String, Equatable, Sendable {
    case unavailable
    case opened
    case relaunched
    case focused
}

public struct OpenCodeDesktopResult: Equatable, Sendable {
    public let action: OpenCodeDesktopAction
    public let wasRunning: Bool
    public let didTerminateExistingInstance: Bool
    public let didOpen: Bool
    public let detail: String
    /// A PID is exposed only when LaunchServices created a process that was
    /// not already present before this invocation. It is diagnostic only;
    /// stale cleanup needs the PID-plus-launch-date identity below.
    public let launchedProcessID: Int?
    public let launchedDesktopIdentity: MTPLXDesktopHandoffIdentity?

    public init(
        action: OpenCodeDesktopAction,
        wasRunning: Bool,
        didTerminateExistingInstance: Bool,
        didOpen: Bool,
        detail: String,
        launchedProcessID: Int? = nil,
        launchedDesktopIdentity: MTPLXDesktopHandoffIdentity? = nil
    ) {
        self.action = action
        self.wasRunning = wasRunning
        self.didTerminateExistingInstance = didTerminateExistingInstance
        self.didOpen = didOpen
        self.detail = detail
        self.launchedProcessID = launchedProcessID
        self.launchedDesktopIdentity = launchedDesktopIdentity
    }
}

private struct OpenCodeReasoningVisibilityResult: Equatable, Sendable {
    let path: String
    let didChange: Bool
    let backupPath: String?
}

public struct OpenCodeIntegration: Sendable {
    private static let desktopGlobalStoreName = "opencode.global.dat"
    /// The managed plugin is the package the CLI installs
    /// (`mtplx.opencode.write_opencode_session_headers_plugin`), byte for
    /// byte, at the same place: `plugins/mtplx-session-headers/` beside
    /// opencode.json, with `package.json`, the V1 entrypoint `index.js` and
    /// the V2 entrypoint `server.js`. OpenCode 1.x imports the package main
    /// and calls its `chat.headers`/`chat.params` hooks; OpenCode 2.x
    /// resolves `./server` and calls only `model.request`, so a single-file
    /// V1 plugin did nothing there. Both writers compare content before
    /// rewriting, so the app and the CLI never fight over the files.
    /// `OpenCodePluginParityTests` reads the CLI's sources at test time and
    /// fails when the two drift.
    static let sessionHeadersPackageName = "mtplx-session-headers"
    /// The single-file plugin earlier app versions wrote next to
    /// opencode.json. Its registration is replaced by the package so the
    /// V1 hooks never run twice; the file itself is inert once unregistered.
    static let legacySessionHeadersPluginName = "mtplx-session-headers.js"

    /// `index.js` (`mtplx.opencode.OPENCODE_SESSION_HEADERS_PLUGIN_SOURCE`).
    /// It carries the session headers and strips exactly the values
    /// OpenCode 1.x injects: its output ceiling (provider/transform.ts
    /// maxOutputTokens, min(limit.output, 32,000) on every request, which on
    /// a small window is the reply reserve `outputLimit(forContextWindow:)`
    /// writes) and the qwen-keyed sampler OpenCode <= 1.18.20 sends. MTPLX
    /// then owns the uncapped generation contract while every explicit
    /// client choice passes through untouched, and an answer cap the user
    /// gave the CLI (the model's `x-mtplx-max-response-tokens` header) is
    /// sent whole.
    static let sessionHeadersPluginSource = """
    const mtplxProviderID = (input) =>
      input?.model?.providerID || input?.provider?.id;

    const mtplxInjectedOutputCap = 32000;
    const mtplxRequestedOutputHeader = "x-mtplx-max-response-tokens";
    const mtplxInjectedQwenTemperature = 0.55;
    const mtplxInjectedQwenTopP = 1;

    export const MTPLXSessionHeaders = async () => ({
      "chat.headers": async (input, output) => {
        output.headers ||= {};
        const providerID = mtplxProviderID(input);
        if (providerID && providerID !== "mtplx") return;
        output.headers["x-mtplx-client"] = "opencode";
        if (input?.sessionID) {
          output.headers["x-mtplx-session-id"] = String(input.sessionID);
        }
        if (input?.message?.id) {
          output.headers["x-mtplx-client-turn-id"] = String(input.message.id);
        }
      },
      "chat.params": async (input, output) => {
        const providerID = mtplxProviderID(input);
        if (providerID && providerID !== "mtplx") return;
        // OpenCode sends maxOutputTokens = min(limit.output, 32000) with every
        // request and hands this hook the model with its limit and headers.
        // MTPLX writes limit.output as OpenCode's reply reserve, half the window
        // and at most 32,000 (#480), so by default that value is OpenCode's own
        // and is stripped: the server's own limits apply. An answer cap the user
        // asked MTPLX for (--max-response-tokens) is the model's
        // x-mtplx-max-response-tokens header and is sent whole, past OpenCode's
        // 32,000 ceiling; a limit.output that is not MTPLX's reserve is sent the
        // same way. Any other value is a cap set in OpenCode itself and passes
        // through untouched.
        const positive = (value) => (Number.isInteger(value) && value > 0 ? value : null);
        const limit = input?.model?.limit;
        const configuredOutput = positive(limit?.output);
        const opencodeDefault = configuredOutput === null
          ? mtplxInjectedOutputCap
          : Math.min(configuredOutput, mtplxInjectedOutputCap);
        if (output.maxOutputTokens === opencodeDefault) {
          const context = positive(limit?.context);
          const mtplxReserve = context === null
            ? null
            : Math.min(mtplxInjectedOutputCap, Math.max(1, Math.floor(context / 2)));
          const requested = positive(Number(input?.model?.headers?.[mtplxRequestedOutputHeader]));
          output.maxOutputTokens = requested
            ?? (configuredOutput !== null && configuredOutput !== mtplxReserve
              ? configuredOutput
              : undefined);
        }
        // OpenCode <= 1.18.20 (Desktop 1.18.18 included) injects a qwen-keyed
        // sampler (temperature 0.55, topP 1) for any model id containing
        // "qwen"; 1.18.21 removed the rule. Strip exactly that injected pair so
        // the MTPLX server's family-native sampler applies; any other value is
        // a deliberate client choice and passes through untouched.
        const modelID = String(input?.model?.id ?? input?.model?.modelID ?? "").toLowerCase();
        if (modelID.includes("qwen")) {
          if (output.temperature === mtplxInjectedQwenTemperature) {
            output.temperature = undefined;
          }
          if (output.topP === mtplxInjectedQwenTopP) {
            output.topP = undefined;
          }
        }
      }
    });
    export default MTPLXSessionHeaders;

    """

    /// `server.js` (`mtplx.opencode.OPENCODE_SESSION_HEADERS_V2_SOURCE`): the
    /// OpenCode 2.x entrypoint. Its `model.request` hook sends the session
    /// headers and OpenCode's request kind (`x-mtplx-request-kind`), which
    /// lets the server tell a title request from the conversation it names.
    static let sessionHeadersServerSource = """
    // Older V1 imports index.js; modern V1 and V2 resolve this entrypoint.
    // No prompt, tool-schema or generation-option rewriting belongs here.
    import { MTPLXSessionHeaders } from "./index.js";
    export default {
      id: "mtplx.session-headers",
      server: MTPLXSessionHeaders,
      async setup(ctx) {
        await ctx.session.hook("model.request", (event) => {
          event.headers["x-mtplx-client"] = "opencode";
          event.headers["x-mtplx-session-id"] = String(event.sessionID);
          if (event.kind) event.headers["x-mtplx-request-kind"] = String(event.kind);
        }, { providerID: "mtplx" });
      }
    };

    """

    /// `package.json`, as the CLI's `json.dumps(..., indent=2)` writes it.
    static let sessionHeadersPackageJSON = """
    {
      "name": "mtplx-session-headers",
      "private": true,
      "type": "module",
      "main": "./index.js",
      "exports": {
        ".": "./index.js",
        "./server": "./server.js"
      }
    }

    """

    public let configURL: URL
    public let desktopSettingsStoreURL: URL
    public let desktopDataDirectoryURL: URL
    public let cliStateDirectoryURL: URL
    public let desktopBundleIdentifier: String
    public let desktopApplicationURL: URL

    public init(
        configURL: URL = OpenCodeIntegration.defaultConfigURL(),
        desktopSettingsStoreURL: URL = OpenCodeIntegration.defaultDesktopSettingsStoreURL(),
        desktopDataDirectoryURL: URL = OpenCodeIntegration.defaultDesktopDataDirectoryURL(),
        cliStateDirectoryURL: URL = OpenCodeIntegration.defaultCLIStateDirectoryURL(),
        desktopBundleIdentifier: String = "ai.opencode.desktop",
        desktopApplicationURL: URL = URL(fileURLWithPath: "/Applications/OpenCode.app")
    ) {
        self.configURL = configURL
        self.desktopSettingsStoreURL = desktopSettingsStoreURL
        self.desktopDataDirectoryURL = desktopDataDirectoryURL
        self.cliStateDirectoryURL = cliStateDirectoryURL
        self.desktopBundleIdentifier = desktopBundleIdentifier
        self.desktopApplicationURL = desktopApplicationURL
    }

    public static func defaultConfigURL() -> URL {
        URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".config")
            .appendingPathComponent("opencode")
            .appendingPathComponent("opencode.json")
    }

    public static func defaultDesktopSettingsStoreURL() -> URL {
        URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent("Library")
            .appendingPathComponent("Application Support")
            .appendingPathComponent("ai.opencode.desktop")
            .appendingPathComponent("default.dat")
    }

    public static func defaultDesktopDataDirectoryURL() -> URL {
        URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".local")
            .appendingPathComponent("share")
            .appendingPathComponent("opencode")
    }

    public static func defaultCLIStateDirectoryURL() -> URL {
        URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".local")
            .appendingPathComponent("state")
            .appendingPathComponent("opencode")
    }

    /// `servedWindow` is the window the running daemon published
    /// (`/health` `execution_window`); the limits follow it. Without it (the
    /// write before the daemon starts) the limits already written for this
    /// model are kept, so a launch never rewrites them twice; a model with no
    /// limits yet gets the window setting.
    ///
    /// `liveVision` is that daemon's `/health` `vision.enabled`: with it, image
    /// input follows what the engine loaded, not what the pack's files say.
    @discardableResult
    public func sync(
        configuration: MTPLXAppConfiguration,
        servedWindow: ServedExecutionWindow? = nil,
        liveVision: Bool? = nil
    ) throws -> OpenCodeConfigResult {
        let modelID = Self.modelID(for: configuration.model)
        let modelReference = "mtplx/\(modelID)"
        let baseURL = Self.baseURLString(host: configuration.host, port: configuration.port)
        let sessionHeadersPluginURL = Self.sessionHeadersPluginURL(configURL: configURL)
        var backupURL: URL?

        // A file OpenCode accepts (comments, trailing commas) is merged; one
        // that does not parse throws before anything is written.
        let existingRoot = try loadRoot()
        var root = existingRoot ?? [:]
        var providers = root["provider"]?.objectValue ?? [:]
        let limits = Self.modelLimits(
            configuration: configuration,
            servedWindow: servedWindow,
            existingProvider: providers["mtplx"],
            modelID: modelID
        )
        providers["mtplx"] = .object(
            Self.providerConfig(
                modelID: modelID,
                baseURL: baseURL,
                apiKey: configuration.apiKey,
                limits: limits,
                vision: MTPLXModelOption.supportsVision(model: configuration.model, liveVision: liveVision),
                reasoningEffort: Self.resolvedReasoningEffort(
                    forModelID: modelID,
                    configuredEffort: configuration.reasoningEffort
                )
            )
        )
        root["provider"] = .object(providers)
        root["model"] = .string(modelReference)
        root["small_model"] = .string(modelReference)
        _ = Self.ensureManagedSessionHeadersPlugin(
            in: &root,
            path: sessionHeadersPluginURL.path
        )
        if root["$schema"] == nil {
            root["$schema"] = .string("https://opencode.ai/config.json")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let nextData = try encoder.encode(root)

        let fileManager = FileManager.default
        try fileManager.createDirectory(
            at: configURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let pluginFileDidChange = try Self.installSessionHeadersPlugin(
            at: sessionHeadersPluginURL
        )

        // A file that already says this is left exactly as the user wrote
        // it, comments and formatting included.
        if let existingRoot, existingRoot == root {
            let visibility = try ensureReasoningSummariesVisible()
            try? fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: configURL.path)
            return OpenCodeConfigResult(
                configPath: configURL.path,
                baseURL: baseURL,
                modelReference: modelReference,
                sessionHeadersPluginPath: sessionHeadersPluginURL.path,
                didChange: pluginFileDidChange || visibility.didChange,
                backupPath: nil,
                reasoningVisibilityPath: visibility.path,
                reasoningVisibilityDidChange: visibility.didChange,
                reasoningVisibilityBackupPath: visibility.backupPath
            )
        }

        if fileManager.fileExists(atPath: configURL.path) {
            let backup = uniqueBackupURL(reason: "bak")
            try fileManager.copyItem(at: configURL, to: backup)
            backupURL = backup
        }
        try nextData.write(to: configURL, options: [.atomic])
        try fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: configURL.path)

        let visibility = try ensureReasoningSummariesVisible()
        return OpenCodeConfigResult(
            configPath: configURL.path,
            baseURL: baseURL,
            modelReference: modelReference,
            sessionHeadersPluginPath: sessionHeadersPluginURL.path,
            didChange: true,
            backupPath: backupURL?.path,
            reasoningVisibilityPath: visibility.path,
            reasoningVisibilityDidChange: visibility.didChange,
            reasoningVisibilityBackupPath: visibility.backupPath
        )
    }

    /// OpenCode Desktop keeps provider configuration inside its sidecar
    /// process. Updating `~/.config/opencode/opencode.json` is necessary,
    /// but an already-running Desktop instance can keep using a stale
    /// baseURL until its sidecar restarts. The MTPLX app's OpenCode launch
    /// target therefore owns this handoff: after the daemon is ready, reload
    /// Desktop so users do not have to discover the "restart OpenCode" fix.
    @MainActor
    public func reloadDesktopAfterDaemonReady(
        servedModelID: String? = nil,
        isCurrent: (() -> Bool)? = nil
    ) async -> OpenCodeDesktopResult {
        #if canImport(AppKit)
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: desktopApplicationURL.path) else {
            return OpenCodeDesktopResult(
                action: .unavailable,
                wasRunning: false,
                didTerminateExistingInstance: false,
                didOpen: false,
                detail: tr("OpenCode.app not found at %@", desktopApplicationURL.path)
            )
        }
        guard isCurrent?() ?? true else { return staleDesktopHandoffResult() }
        let preexistingProcessIDs = Set(
            NSRunningApplication
                .runningApplications(withBundleIdentifier: desktopBundleIdentifier)
                .filter { !$0.isTerminated }
                .map { Int($0.processIdentifier) }
        )

        let running = NSRunningApplication
            .runningApplications(withBundleIdentifier: desktopBundleIdentifier)
            .filter { !$0.isTerminated }
        let wasRunning = !running.isEmpty
        var terminatedExisting = false

        if wasRunning {
            guard isCurrent?() ?? true else { return staleDesktopHandoffResult() }
            for app in running {
                app.terminate()
            }
            terminatedExisting = await waitUntilApplicationsExit(running, timeoutSeconds: 5)
            guard isCurrent?() ?? true else { return staleDesktopHandoffResult() }
            if !terminatedExisting {
                guard isCurrent?() ?? true else { return staleDesktopHandoffResult() }
                for app in running where !app.isTerminated {
                    app.forceTerminate()
                }
                terminatedExisting = await waitUntilApplicationsExit(running, timeoutSeconds: 2)
                guard isCurrent?() ?? true else { return staleDesktopHandoffResult() }
            }
        }

        // Only mutate OpenCode Desktop's SQLite/state files after any running
        // Electron instance has flushed and exited so we never race its
        // write-behind buffer or corrupt an open WAL database.
        let desktopExited = !wasRunning || terminatedExisting
        let stateRepair: OpenCodeDesktopStateRepairResult? = desktopExited
            ? repairDesktopStateBeforeLaunch()
            : nil
        let resolvedModelID = servedModelID ?? configuredMTPLXModelID()
        let modelRepair: OpenCodeDesktopModelReconcileResult? = (desktopExited ? resolvedModelID : nil)
            .map { reconcileDesktopModelSelection(servedModelID: $0) }
        guard isCurrent?() ?? true else { return staleDesktopHandoffResult() }

        let opened = await openDesktopApplication()
        let launchedDesktopIdentity: MTPLXDesktopHandoffIdentity?
        if opened.didOpen,
           let processID = opened.processID,
           let launchDate = opened.launchDate,
           !preexistingProcessIDs.contains(processID) {
            launchedDesktopIdentity = MTPLXDesktopHandoffIdentity(
                processID: processID,
                launchDate: launchDate
            )
        } else {
            launchedDesktopIdentity = nil
        }
        guard isCurrent?() ?? true else {
            return staleDesktopHandoffResult(launchedDesktopIdentity: launchedDesktopIdentity)
        }
        let action: OpenCodeDesktopAction
        if wasRunning {
            action = opened.didOpen ? .relaunched : .unavailable
        } else {
            action = opened.didOpen ? .opened : .unavailable
        }

        var detailParts = [
            wasRunning
                ? "reloaded OpenCode Desktop so its sidecar re-reads MTPLX provider config"
                : "opened OpenCode Desktop",
        ]
        if let stateRepair, stateRepair.didChange {
            detailParts.append(
                "repaired \(stateRepair.removedEntries) stale OpenCode workspace state entr\(stateRepair.removedEntries == 1 ? "y" : "ies")"
            )
        }
        if let modelRepair, modelRepair.didChange {
            detailParts.append(
                "reconciled \(modelRepair.updatedEntries) stale OpenCode model selection\(modelRepair.updatedEntries == 1 ? "" : "s") to \(modelRepair.servedModelID)"
            )
        }

        return OpenCodeDesktopResult(
            action: action,
            wasRunning: wasRunning,
            didTerminateExistingInstance: wasRunning ? terminatedExisting : false,
            didOpen: opened.didOpen,
            detail: detailParts.joined(separator: "; "),
            launchedProcessID: launchedDesktopIdentity?.processID,
            launchedDesktopIdentity: launchedDesktopIdentity
        )
        #else
        return OpenCodeDesktopResult(
            action: .unavailable,
            wasRunning: false,
            didTerminateExistingInstance: false,
            didOpen: false,
            detail: tr("AppKit is unavailable")
        )
        #endif
    }

    private func staleDesktopHandoffResult(
        launchedDesktopIdentity: MTPLXDesktopHandoffIdentity? = nil
    ) -> OpenCodeDesktopResult {
        OpenCodeDesktopResult(
            action: .unavailable,
            wasRunning: false,
            didTerminateExistingInstance: false,
            didOpen: false,
            detail: tr("OpenCode handoff cancelled because the daemon lifecycle changed."),
            launchedProcessID: launchedDesktopIdentity?.processID,
            launchedDesktopIdentity: launchedDesktopIdentity
        )
    }

    /// Reap only the process opened by this invocation. The Store calls this
    /// when the lifecycle changes after LaunchServices returns a new PID; an
    /// already-running OpenCode instance is deliberately never targeted.
    @MainActor
    @discardableResult
    public func cancelLaunchedDesktop(_ identity: MTPLXDesktopHandoffIdentity) -> Bool {
        #if canImport(AppKit)
        guard identity.processID > 1,
              let application = NSRunningApplication
                .runningApplications(withBundleIdentifier: desktopBundleIdentifier)
                .first(where: {
                    !$0.isTerminated
                        && identity.matches(
                            processID: Int($0.processIdentifier),
                            launchDate: $0.launchDate
                        )
                })
        else { return false }
        application.terminate()
        return true
        #else
        _ = identity
        return false
        #endif
    }

    public static func modelID(for model: String) -> String {
        // Exact released identities, including legacy Bonsai folder/served
        // aliases. MiMo must match here: its names also contain "qwen" and
        // "optimized-speed", which the generic branch below claims for the
        // Qwen 3.6 27B.
        if let option = MTPLXModelOption.option(matching: model),
           [
               "flash-next-optimized-quality",
               "bonsai-2-27b-optimized-speed",
               "mimo-v26-qwen-9b-optimized-speed",
           ].contains(option.id) {
            return "mtplx-\(option.id)"
        }
        // Inkling 2 Mini: every folder of an official pack (the repository's name, a download's
        // Youssofal--<repo>, the folder the packs were built under) serves one id, the pack's first
        // alias (engine twin: default_models._public_model_id_from_name over _INKLING_CATALOG_IDS).
        // An exact catalog match, so a derivative folder keeps its own sanitized id.
        if let option = MTPLXModelOption.option(matching: model),
           option.id.hasPrefix("inkling2-mini-"),
           let servedID = option.aliases.first {
            return servedID
        }
        // Qwen 4 35B-A3B: each official pack serves "mtplx-<catalog id>",
        // the `served_model_id` its mtplx_runtime.json carries (FP16 siblings
        // included). Any other Qwen 4 name keeps its own sanitized id: the
        // generic branches below would claim "qwen" + "optimized-speed" for
        // the Qwen 3.6 27B, an id the daemon does not serve for these packs.
        if let option = MTPLXModelOption.option(matching: model),
           option.id.hasPrefix("qwen4-35b-a3b-") {
            return "mtplx-\(option.id)"
        }
        // Qwen 3.5 4B official packs: resolve exact catalog identities ahead of
        // generic branches so 4B V2 advertises its stamped runtime id (without a
        // bit suffix), old 4-bit and 8-bit Quality keep their own ids, and none
        // collapse into Qwen 3.6 27B V2 below.
        if let option = MTPLXModelOption.option(matching: model) {
            switch option.id {
            case "qwen35-4b-optimized-speed-v2":
                return "qwen3.5-4b-mtplx-optimized-speed-v2"
            case "qwen35-4b-optimized-speed-v2-fp16":
                return "qwen3.5-4b-mtplx-optimized-speed-v2-fp16"
            case "qwen35-4b-optimized-speed":
                return "qwen3.5-4b-mtplx-optimized-speed"
            case "qwen35-4b-optimized-quality":
                return "qwen3.5-4b-mtplx-optimized-quality"
            default:
                break
            }
        }
        // The id the pack itself states, ahead of anything read from the
        // folder's name: an official pack opened through a renamed folder
        // ("workbench") still serves its stamped id, and with it its family's
        // effort ladder (engine twin: default_models._public_model_id_from_metadata,
        // which the daemon consults before any name).
        if let stamped = stampedModelID(inModelDirectory: model) {
            return stamped
        }
        if Qwen4Family.isReleased(Qwen4Family.family(forHint: model)) {
            return sanitizedModelID(from: model)
        }
        let lower = model.lowercased()
        if lower.contains("gemma4") || lower.contains("gemma-4") {
            return "gemma4-mtplx-optimized-speed"
        }
        if lower.contains("stepfun")
            || lower.contains("step3p5")
            || lower.contains("step3.7")
            || lower.contains("step-3.7")
            || lower.contains("step-3-7")
        {
            return "step-3.7-flash-mtplx-step3p5"
        }
        if lower.contains("qwen3.6-35b-a3b")
            || lower.contains("qwen36-35b-a3b")
            || lower.contains("qwen3-6-35b-a3b")
        {
            return "mtplx-qwen36-35b-a3b-optimized-speed"
        }
        // Any other Qwen 3.5 4B reference (such as a local experimental folder
        // or a derivative) keeps its own sanitized id instead of collapsing
        // into old 4-bit, V2, or the Qwen 3.6 27B branches below.
        if lower.contains("qwen3.5-4b")
            || lower.contains("qwen35-4b")
            || lower.contains("qwen3-5-4b")
            || (lower.contains("qwen") && lower.contains("4b"))
        {
            return sanitizedModelID(from: model)
        }
        // Flash-Next (qwen4_exp) before the 3.8 branch: the pack names
        // carry "Qwen3.8-Flash-Next"+"bare-speed"/"optimized-speed" and
        // would otherwise be claimed by the 27B ids below (engine twin:
        // default_models._public_model_id_from_name resolves flash-next
        // first). Derivative names fall through to the sanitized id.
        if lower.contains("flash-next") || lower.contains("flash_next") {
            if lower.contains("bare-speed") {
                return "mtplx-flash-next-bare-speed"
            }
            if lower.contains("optimized-speed") {
                return "mtplx-flash-next-optimized-speed"
            }
        }
        if (lower.contains("flash-next") || lower.contains("flash_next"))
            && lower.contains("optimized-quality") {
            return sanitizedModelID(from: model)
        }
        // Qwen 3.8 family before the generic qwen branches: a 3.8 name
        // also contains "qwen"+"optimized-speed"/"optimized-quality" and
        // would otherwise be claimed by the 3.6 ids below.
        if lower.contains("qwen3.8") || lower.contains("qwen38") || lower.contains("qwen3-8") {
            // The FP16 precision siblings are served under the parent id
            // plus "-fp16" (mirrors default_models._public_model_id_from_name),
            // so the OpenCode config names the id the server advertises.
            let precision = lower.contains("-fp16") ? "-fp16" : ""
            if lower.contains("bare-speed") {
                return "mtplx-qwen38-27b-bare-speed" + precision
            }
            if lower.contains("optimized-quality") {
                return "mtplx-qwen38-27b-optimized-quality" + precision
            }
            if lower.contains("optimized-speed") {
                return "mtplx-qwen38-27b-optimized-speed" + precision
            }
        }
        let isQwen35 = lower.contains("qwen3.5") || lower.contains("qwen35") || lower.contains("qwen3-5")
        if lower.contains("qwen") && !isQwen35 && lower.contains("optimized-speed-v2") {
            return "mtplx-qwen36-27b-optimized-speed-v2"
        }
        if lower.contains("qwen") && lower.contains("optimized-speed-fp16") {
            return "mtplx-qwen36-27b-optimized-speed-fp16"
        }
        if lower.contains("qwen") && lower.contains("optimized-speed") {
            return "mtplx-qwen36-27b-optimized-speed"
        }
        if lower.contains("qwen") && lower.contains("optimized-quality-fp16") {
            return "mtplx-qwen36-27b-optimized-quality-fp16"
        }
        if lower.contains("qwen") && lower.contains("optimized-quality") {
            return "mtplx-qwen36-27b-optimized-quality"
        }
        if lower.contains("gdn8-speed4") {
            return "mtplx-qwen36-27b-gdn8-speed4"
        }

        return sanitizedModelID(from: model)
    }

    /// `public_model_id`, else `served_model_id`, else `model_id` from the
    /// `mtplx_runtime.json` in `model` when `model` is a folder on disk, as the
    /// daemon sanitizes it (default_models._sanitize_public_model_id).
    static func stampedModelID(inModelDirectory model: String) -> String? {
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("/") || trimmed.hasPrefix("~") else { return nil }
        let runtimeURL = URL(fileURLWithPath: NSString(string: trimmed).expandingTildeInPath)
            .appendingPathComponent("mtplx_runtime.json")
        guard let data = try? Data(contentsOf: runtimeURL),
              let runtime = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return nil }
        for key in ["public_model_id", "served_model_id", "model_id"] {
            guard let raw = runtime[key] as? String,
                  !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            else { continue }
            let lowered = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
                .replacingOccurrences(of: "_", with: "-")
            let sanitized = lowered
                .replacingOccurrences(of: "[^a-z0-9.-]+", with: "-", options: .regularExpression)
                .replacingOccurrences(of: "-{2,}", with: "-", options: .regularExpression)
                .trimmingCharacters(in: CharacterSet(charactersIn: "-."))
            guard !sanitized.isEmpty else { return nil }
            // Bonsai packs stamped with the retired id serve the current one.
            if sanitized == "mtplx-bonsai-38-27b-optimized-speed" {
                return "mtplx-bonsai-2-27b-optimized-speed"
            }
            return sanitized
        }
        return nil
    }

    private static func sanitizedModelID(from model: String) -> String {
        let lastComponent = URL(fileURLWithPath: model).lastPathComponent
        let seed = lastComponent.isEmpty ? model : lastComponent
        let sanitized = seed
            .lowercased()
            .map { character -> Character in
                if character.isLetter || character.isNumber || character == "-" || character == "_" {
                    return character
                }
                return "-"
            }
        let collapsed = String(sanitized)
            .split(separator: "-", omittingEmptySubsequences: true)
            .joined(separator: "-")
        return collapsed.isEmpty ? "mtplx-local-model" : collapsed
    }

    public static func baseURLString(host: String, port: Int) -> String {
        // Shared bind->connect resolution (MTPLXServerURLs is the single
        // Swift twin of mtplx/server_urls.py).
        MTPLXServerURLs.baseURL(bindHost: host, port: port)
            .absoluteString + "/v1"
    }

    public static func samplerTopK(forModelID modelID: String) -> Int {
        let lower = modelID.lowercased()
        if lower.contains("gemma4") || lower.contains("gemma-4") {
            return 64
        }
        return 20
    }

    public static func samplerTemperature(forModelID modelID: String) -> Double {
        let lower = modelID.lowercased()
        if lower.contains("gemma4") || lower.contains("gemma-4") {
            return 1.0
        }
        return 0.6
    }

    public static func samplerTopP(forModelID modelID: String) -> Double {
        let lower = modelID.lowercased()
        if lower.contains("gemma4") || lower.contains("gemma-4") {
            return 0.95
        }
        if lower.contains("step") {
            return 0.95
        }
        return 1.0
    }

    public static func reasoningEnabled(forModelID modelID: String) -> Bool {
        _ = modelID
        return true
    }

    /// Swift twin of `descriptors.reasoning_policy_for_model` for the
    /// OpenCode config surface: nil = no verified reasoning codec, [] =
    /// reasoning without an effort dial (Qwen3.5/3.6 trunk), a list = the
    /// family effort dial.
    public static func reasoningEffortLevels(forModelID modelID: String) -> [String]? {
        let lower = modelID.lowercased()
        if MTPLXModelOption.modelFamily(for: modelID) == "inkling2" {
            return ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
        }
        if MTPLXModelOption.isBonsai2Model(modelID) {
            return ["xhigh", "medium"]
        }
        // Flash-Next (qwen4_exp) before the 3.8 markers: the pack names
        // carry "Qwen3.8-Flash-Next" and would otherwise be claimed by the
        // 27B codec below (engine twin: descriptors._QWEN4_PREVIEW_MARKER
        // routes flash-next away first).
        // Released Qwen 4 (qwen4, qwen4_moe: Qwen4-35B-A3B) has its own
        // ladder, with no "medium" (QWEN4_REASONING_CODEC). Flash-Next keeps
        // the Qwen 3.8 triple.
        switch Qwen4Family.family(forHint: modelID) {
        case Qwen4Family.flashNext?:
            // QWEN4_EXP_REASONING_CODEC: same official effort triple.
            return Qwen4Family.flashNextEffortLevels
        case .some:
            return Qwen4Family.releasedEffortLevels
        case nil:
            break
        }
        if MTPLXModelOption.modelFamily(for: modelID) == "qwen3_8" {
            // QWEN3_8_REASONING_CODEC: official reasoning_effort levels.
            return ["xhigh", "medium", "low"]
        }
        if lower.contains("step") {
            return ["low", "medium", "high"]
        }
        if lower.contains("qwen") {
            return []
        }
        return nil
    }

    public static func reasoningEffort(forModelID modelID: String) -> String? {
        let lower = modelID.lowercased()
        if MTPLXModelOption.modelFamily(for: modelID) == "inkling2" {
            return "high"
        }
        switch Qwen4Family.family(forHint: modelID) {
        case Qwen4Family.flashNext?:
            // Agent-lane default is medium (engine codec default_agent_effort):
            // the 2026-08-28 wall-clock A/B on the identical multifile coding
            // task measured xhigh 150.2s vs medium 44.2s with the same correct
            // output. Chat surfaces keep the family chat default (xhigh); the
            // OpenCode effort picker still offers xhigh per request. Checked
            // before the 3.8 markers, which the pack names also contain.
            return Qwen4Family.flashNextAgentEffort
        case .some:
            // QWEN4_REASONING_CODEC default_agent_effort: high. "medium" is
            // not on this ladder (the server would map it to high and log it).
            return Qwen4Family.releasedDefaultEffort
        case nil:
            break
        }
        if MTPLXModelOption.modelFamily(for: modelID) == "qwen3_8" {
            // QWEN3_8_REASONING_CODEC default: medium (strict max-fan A/B,
            // 2026-08-14 - same correct uncapped result 51.52s vs 314.91s
            // at xhigh).
            return "medium"
        }
        return lower.contains("step") ? "low" : nil
    }

    /// The effort OpenCode's model entry carries: the app dial when the user
    /// set one, otherwise the family default. Explicit effort choices made
    /// inside OpenCode merge after model options and win per request.
    public static func resolvedReasoningEffort(
        forModelID modelID: String,
        configuredEffort: String?
    ) -> String? {
        guard reasoningEffortLevels(forModelID: modelID) != nil else { return nil }
        if let configured = configuredEffort?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
            !configured.isEmpty,
            configured != "auto"
        {
            return configured
        }
        return reasoningEffort(forModelID: modelID)
    }

    public func repairDesktopStateBeforeLaunch() -> OpenCodeDesktopStateRepairResult {
        let globalStoreURL = desktopSettingsStoreURL
            .deletingLastPathComponent()
            .appendingPathComponent(Self.desktopGlobalStoreName)
        return Self.repairDeadWorkspaceState(globalStoreURL: globalStoreURL)
    }

    /// Reconcile remembered stale `mtplx/*` model selections across OpenCode
    /// Desktop 2.5.1 (`drafts.sqlite`), OpenCode durable sessions
    /// (`~/.local/share/opencode/opencode.db`), CLI model preferences
    /// (`~/.local/state/opencode/model.json`), and legacy 1.x `.dat` stores so
    /// OpenCode never opens stuck on a retired MTPLX model ID (`(unavailable)`).
    /// All non-MTPLX providers, models, sessions, presets, and favorites are
    /// preserved untouched.
    @discardableResult
    public func reconcileDesktopModelSelection(
        servedModelID: String,
        includeDraftsSQLite: Bool = true
    ) -> OpenCodeDesktopModelReconcileResult {
        Self.reconcileModelSelection(
            servedModelID: servedModelID,
            appSupportDirectory: desktopSettingsStoreURL.deletingLastPathComponent(),
            dataDirectory: desktopDataDirectoryURL,
            cliStateDirectory: cliStateDirectoryURL,
            includeDraftsSQLite: includeDraftsSQLite
        )
    }

    private func configuredMTPLXModelID() -> String? {
        guard let root = try? loadRoot(),
              let ref = root["model"]?.stringValue,
              ref.hasPrefix("mtplx/")
        else { return nil }
        let modelID = String(ref.dropFirst("mtplx/".count))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return modelID.isEmpty ? nil : modelID
    }

    public static func reconcileModelSelection(
        servedModelID: String,
        appSupportDirectory: URL,
        dataDirectory: URL? = nil,
        cliStateDirectory: URL? = nil,
        includeDraftsSQLite: Bool = true,
        fileManager: FileManager = .default
    ) -> OpenCodeDesktopModelReconcileResult {
        let targetID = servedModelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !targetID.isEmpty else {
            return OpenCodeDesktopModelReconcileResult(
                servedModelID: targetID,
                didChange: false,
                updatedEntries: 0,
                touchedStores: [],
                status: "empty_model_id"
            )
        }

        var updatedEntries = 0
        var touchedStores: [String] = []

        if includeDraftsSQLite {
            let draftsSQLiteURL = appSupportDirectory.appendingPathComponent("drafts.sqlite")
            let draftsUpdates = reconcileDraftsSQLite(
                at: draftsSQLiteURL,
                servedModelID: targetID,
                fileManager: fileManager
            )
            if draftsUpdates > 0 {
                updatedEntries += draftsUpdates
                touchedStores.append(draftsSQLiteURL.path)
            }

            let legacyUpdates = reconcileLegacyDatStores(
                in: appSupportDirectory,
                servedModelID: targetID,
                fileManager: fileManager
            )
            if legacyUpdates.count > 0 {
                updatedEntries += legacyUpdates.count
                touchedStores.append(contentsOf: legacyUpdates.paths)
            }
        }

        if let dataDirectory {
            let openCodeDBURL = dataDirectory.appendingPathComponent("opencode.db")
            let dbUpdates = reconcileOpenCodeSessionDB(
                at: openCodeDBURL,
                servedModelID: targetID,
                fileManager: fileManager
            )
            if dbUpdates > 0 {
                updatedEntries += dbUpdates
                touchedStores.append(openCodeDBURL.path)
            }
        }

        if let cliStateDirectory {
            let modelJSONURL = cliStateDirectory.appendingPathComponent("model.json")
            let cliUpdates = reconcileCLIModelJSON(
                at: modelJSONURL,
                servedModelID: targetID,
                fileManager: fileManager
            )
            if cliUpdates > 0 {
                updatedEntries += cliUpdates
                touchedStores.append(modelJSONURL.path)
            }
        }

        return OpenCodeDesktopModelReconcileResult(
            servedModelID: targetID,
            didChange: updatedEntries > 0,
            updatedEntries: updatedEntries,
            touchedStores: touchedStores,
            status: updatedEntries > 0 ? "reconciled" : "clean"
        )
    }

    private static func reconcileDraftsSQLite(
        at url: URL,
        servedModelID: String,
        fileManager: FileManager
    ) -> Int {
        #if canImport(SQLite3)
        guard fileManager.fileExists(atPath: url.path) else { return 0 }
        var db: OpaquePointer?
        guard sqlite3_open_v2(url.path, &db, SQLITE_OPEN_READWRITE, nil) == SQLITE_OK,
              let db
        else {
            if let db { sqlite3_close_v2(db) }
            return 0
        }
        defer { sqlite3_close_v2(db) }
        sqlite3_busy_timeout(db, 3000)

        var stateUpdates: [(name: String, key: String, value: String)] = []
        var documentUpdates: [(key: String, value: String)] = []
        var totalChanges = 0

        if sqliteTableExists(db, name: "state") {
            let query = """
                SELECT name, key, value FROM state
                WHERE key = 'workspace:model-selection'
                   OR key LIKE '%:prompt'
                   OR (name = 'opencode.global.dat' AND key IN ('model', 'model.presets'))
                """
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, query, -1, &stmt, nil) == SQLITE_OK, let stmt {
                defer { sqlite3_finalize(stmt) }
                while sqlite3_step(stmt) == SQLITE_ROW {
                    guard let name = sqliteColumnString(stmt, index: 0),
                          let key = sqliteColumnString(stmt, index: 1),
                          let value = sqliteColumnString(stmt, index: 2)
                    else { continue }
                    let reconciled: (String, Int)?
                    if key == "workspace:model-selection" {
                        reconciled = reconcileWorkspaceModelSelectionJSON(
                            value,
                            servedModelID: servedModelID
                        )
                    } else if key.hasSuffix(":prompt") {
                        reconciled = reconcilePromptDocumentJSON(
                            value,
                            servedModelID: servedModelID
                        )
                    } else if name == desktopGlobalStoreName && key == "model" {
                        reconciled = reconcileGlobalModelPrefsJSON(
                            value,
                            servedModelID: servedModelID,
                            pretty: false
                        )
                    } else if name == desktopGlobalStoreName && key == "model.presets" {
                        reconciled = reconcileModelPresetsJSON(
                            value,
                            servedModelID: servedModelID
                        )
                    } else {
                        reconciled = nil
                    }
                    if let (nextValue, count) = reconciled, count > 0 {
                        stateUpdates.append((name: name, key: key, value: nextValue))
                        totalChanges += count
                    }
                }
            }
        }

        if sqliteTableExists(db, name: "document") {
            let query = "SELECT key, value FROM document WHERE key LIKE '%:prompt'"
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, query, -1, &stmt, nil) == SQLITE_OK, let stmt {
                defer { sqlite3_finalize(stmt) }
                while sqlite3_step(stmt) == SQLITE_ROW {
                    guard let key = sqliteColumnString(stmt, index: 0),
                          let value = sqliteColumnString(stmt, index: 1)
                    else { continue }
                    if let (nextValue, count) = reconcilePromptDocumentJSON(
                        value,
                        servedModelID: servedModelID
                    ), count > 0 {
                        documentUpdates.append((key: key, value: nextValue))
                        totalChanges += count
                    }
                }
            }
        }

        guard !stateUpdates.isEmpty || !documentUpdates.isEmpty else { return 0 }
        guard sqlite3_exec(db, "BEGIN IMMEDIATE", nil, nil, nil) == SQLITE_OK else { return 0 }

        let nowMs = Int64(Date().timeIntervalSince1970 * 1000)
        var succeeded = true

        if !stateUpdates.isEmpty {
            let sql = "UPDATE state SET value = ?, updated_at = ? WHERE name = ? AND key = ?"
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt {
                defer { sqlite3_finalize(stmt) }
                for row in stateUpdates {
                    sqlite3_reset(stmt)
                    sqlite3_clear_bindings(stmt)
                    sqliteBindText(stmt, index: 1, value: row.value)
                    sqlite3_bind_int64(stmt, 2, nowMs)
                    sqliteBindText(stmt, index: 3, value: row.name)
                    sqliteBindText(stmt, index: 4, value: row.key)
                    if sqlite3_step(stmt) != SQLITE_DONE {
                        succeeded = false
                        break
                    }
                }
            } else {
                succeeded = false
            }
        }

        if succeeded, !documentUpdates.isEmpty {
            let sql = "UPDATE document SET value = ? WHERE key = ?"
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt {
                defer { sqlite3_finalize(stmt) }
                for row in documentUpdates {
                    sqlite3_reset(stmt)
                    sqlite3_clear_bindings(stmt)
                    sqliteBindText(stmt, index: 1, value: row.value)
                    sqliteBindText(stmt, index: 2, value: row.key)
                    if sqlite3_step(stmt) != SQLITE_DONE {
                        succeeded = false
                        break
                    }
                }
            } else {
                succeeded = false
            }
        }

        if succeeded, sqlite3_exec(db, "COMMIT", nil, nil, nil) == SQLITE_OK {
            return totalChanges
        }
        sqlite3_exec(db, "ROLLBACK", nil, nil, nil)
        return 0
        #else
        _ = (url, servedModelID, fileManager)
        return 0
        #endif
    }

    private static func reconcileOpenCodeSessionDB(
        at url: URL,
        servedModelID: String,
        fileManager: FileManager
    ) -> Int {
        #if canImport(SQLite3)
        guard fileManager.fileExists(atPath: url.path) else { return 0 }
        var db: OpaquePointer?
        guard sqlite3_open_v2(url.path, &db, SQLITE_OPEN_READWRITE, nil) == SQLITE_OK,
              let db
        else {
            if let db { sqlite3_close_v2(db) }
            return 0
        }
        defer { sqlite3_close_v2(db) }
        sqlite3_busy_timeout(db, 3000)

        var tableUpdates: [(table: String, rows: [(id: String, model: String)])] = []
        var totalChanges = 0

        for table in ["session_v2", "session"] {
            guard sqliteTableHasColumn(db, table: table, column: "model") else { continue }
            var rows: [(id: String, model: String)] = []
            let query = "SELECT id, model FROM \"\(table)\" WHERE model IS NOT NULL AND model LIKE '%\"mtplx\"%'"
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, query, -1, &stmt, nil) == SQLITE_OK, let stmt {
                defer { sqlite3_finalize(stmt) }
                while sqlite3_step(stmt) == SQLITE_ROW {
                    guard let id = sqliteColumnString(stmt, index: 0),
                          let modelJSON = sqliteColumnString(stmt, index: 1)
                    else { continue }
                    if let (nextJSON, count) = reconcileSessionModelJSON(
                        modelJSON,
                        servedModelID: servedModelID
                    ), count > 0 {
                        rows.append((id: id, model: nextJSON))
                        totalChanges += count
                    }
                }
            }
            if !rows.isEmpty {
                tableUpdates.append((table: table, rows: rows))
            }
        }

        guard !tableUpdates.isEmpty else { return 0 }
        guard sqlite3_exec(db, "BEGIN IMMEDIATE", nil, nil, nil) == SQLITE_OK else { return 0 }

        var succeeded = true
        for update in tableUpdates {
            let sql = "UPDATE \"\(update.table)\" SET model = ? WHERE id = ?"
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt {
                defer { sqlite3_finalize(stmt) }
                for row in update.rows {
                    sqlite3_reset(stmt)
                    sqlite3_clear_bindings(stmt)
                    sqliteBindText(stmt, index: 1, value: row.model)
                    sqliteBindText(stmt, index: 2, value: row.id)
                    if sqlite3_step(stmt) != SQLITE_DONE {
                        succeeded = false
                        break
                    }
                }
            } else {
                succeeded = false
            }
            if !succeeded { break }
        }

        if succeeded, sqlite3_exec(db, "COMMIT", nil, nil, nil) == SQLITE_OK {
            return totalChanges
        }
        sqlite3_exec(db, "ROLLBACK", nil, nil, nil)
        return 0
        #else
        _ = (url, servedModelID, fileManager)
        return 0
        #endif
    }

    private static func reconcileCLIModelJSON(
        at url: URL,
        servedModelID: String,
        fileManager: FileManager
    ) -> Int {
        guard fileManager.fileExists(atPath: url.path),
              let raw = try? String(contentsOf: url, encoding: .utf8),
              let (nextText, count) = reconcileGlobalModelPrefsJSON(
                  raw,
                  servedModelID: servedModelID,
                  pretty: true
              ),
              count > 0
        else { return 0 }
        do {
            try Data((nextText + "\n").utf8).write(to: url, options: [.atomic])
            try? fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
            return count
        } catch {
            return 0
        }
    }

    private static func reconcileLegacyDatStores(
        in directory: URL,
        servedModelID: String,
        fileManager: FileManager
    ) -> (count: Int, paths: [String]) {
        guard let children = try? fileManager.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else { return (0, []) }

        var totalCount = 0
        var touched: [String] = []

        for fileURL in children.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let name = fileURL.lastPathComponent
            guard name == desktopGlobalStoreName
                    || (name.hasPrefix("opencode.workspace.") && name.hasSuffix(".dat"))
                    || (name.hasPrefix("opencode.draft.") && name.hasSuffix(".dat"))
            else { continue }
            guard let data = try? Data(contentsOf: fileURL),
                  var root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            else { continue }

            var fileChanges = 0
            for (key, rawValue) in root {
                guard let text = rawValue as? String else { continue }
                let reconciled: (String, Int)?
                if key == "workspace:model-selection" {
                    reconciled = reconcileWorkspaceModelSelectionJSON(
                        text,
                        servedModelID: servedModelID
                    )
                } else if key.hasSuffix(":prompt") {
                    reconciled = reconcilePromptDocumentJSON(
                        text,
                        servedModelID: servedModelID
                    )
                } else if name == desktopGlobalStoreName && key == "model" {
                    reconciled = reconcileGlobalModelPrefsJSON(
                        text,
                        servedModelID: servedModelID,
                        pretty: false
                    )
                } else if name == desktopGlobalStoreName && key == "model.presets" {
                    reconciled = reconcileModelPresetsJSON(
                        text,
                        servedModelID: servedModelID
                    )
                } else {
                    reconciled = nil
                }
                if let (nextValue, count) = reconciled, count > 0 {
                    root[key] = nextValue
                    fileChanges += count
                }
            }

            guard fileChanges > 0,
                  let nextData = try? JSONSerialization.data(
                      withJSONObject: root,
                      options: [.prettyPrinted, .sortedKeys]
                  )
            else { continue }
            do {
                try nextData.write(to: fileURL, options: [.atomic])
                try? fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: fileURL.path)
                totalCount += fileChanges
                touched.append(fileURL.path)
            } catch {
                continue
            }
        }
        return (totalCount, touched)
    }

    private static func reconcileWorkspaceModelSelectionJSON(
        _ text: String,
        servedModelID: String
    ) -> (String, Int)? {
        guard var root = jsonObject(from: text),
              var sessions = root["session"] as? [String: Any]
        else { return nil }

        var changes = 0
        for (sessionID, rawEntry) in sessions {
            guard var entry = rawEntry as? [String: Any] else { continue }
            var entryChanged = false

            if var choice = entry["choice"] as? [String: Any],
               choice["providerID"] as? String == "mtplx",
               let currentModelID = choice["modelID"] as? String,
               currentModelID != servedModelID {
                choice["modelID"] = servedModelID
                if let variant = choice["variant"] as? [String: Any],
                   variant["type"] as? String == "named" {
                    choice["variant"] = ["type": "inherit"]
                }
                entry["choice"] = choice
                changes += 1
                entryChanged = true
            }

            if var legacyModel = entry["model"] as? [String: Any],
               legacyModel["providerID"] as? String == "mtplx",
               let currentModelID = legacyModel["modelID"] as? String,
               currentModelID != servedModelID {
                legacyModel["modelID"] = servedModelID
                entry["model"] = legacyModel
                if entry["variant"] is String {
                    entry.removeValue(forKey: "variant")
                }
                changes += 1
                entryChanged = true
            }

            if var choices = entry["choices"] as? [String: Any] {
                var choicesChanged = false
                for (agentName, rawAgentChoice) in choices {
                    guard var agentChoice = rawAgentChoice as? [String: Any],
                          agentChoice["providerID"] as? String == "mtplx",
                          let currentModelID = agentChoice["modelID"] as? String,
                          currentModelID != servedModelID
                    else { continue }
                    agentChoice["modelID"] = servedModelID
                    if let variant = agentChoice["variant"] as? [String: Any],
                       variant["type"] as? String == "named" {
                        agentChoice["variant"] = ["type": "inherit"]
                    }
                    choices[agentName] = agentChoice
                    changes += 1
                    choicesChanged = true
                }
                if choicesChanged {
                    entry["choices"] = choices
                    entryChanged = true
                }
            }

            if entryChanged {
                sessions[sessionID] = entry
            }
        }

        guard changes > 0 else { return nil }
        root["session"] = sessions
        return (jsonString(from: root), changes)
    }

    private static func reconcilePromptDocumentJSON(
        _ text: String,
        servedModelID: String
    ) -> (String, Int)? {
        guard var root = jsonObject(from: text),
              var model = root["model"] as? [String: Any],
              model["providerID"] as? String == "mtplx",
              let currentModelID = model["modelID"] as? String,
              currentModelID != servedModelID
        else { return nil }
        model["modelID"] = servedModelID
        if model["variant"] is String {
            model.removeValue(forKey: "variant")
        }
        root["model"] = model
        return (jsonString(from: root), 1)
    }

    private static func reconcileGlobalModelPrefsJSON(
        _ text: String,
        servedModelID: String,
        pretty: Bool
    ) -> (String, Int)? {
        guard var root = jsonObject(from: text) else { return nil }
        var changes = 0

        for listKey in ["recent", "favorite"] {
            guard let items = root[listKey] as? [Any] else { continue }
            var next: [Any] = []
            var seenMTPLX = false
            var listChanges = 0
            for item in items {
                guard var row = item as? [String: Any],
                      row["providerID"] as? String == "mtplx",
                      let currentModelID = row["modelID"] as? String
                else {
                    next.append(item)
                    continue
                }
                if seenMTPLX {
                    listChanges += 1
                    continue
                }
                seenMTPLX = true
                if currentModelID != servedModelID {
                    row["modelID"] = servedModelID
                    listChanges += 1
                }
                next.append(row)
            }
            if listChanges > 0 {
                root[listKey] = next
                changes += listChanges
            }
        }

        if let users = root["user"] as? [Any] {
            var next: [Any] = []
            var seenMTPLXShow = false
            var userChanges = 0
            for item in users {
                guard var row = item as? [String: Any],
                      row["providerID"] as? String == "mtplx",
                      row["visibility"] as? String == "show",
                      let currentModelID = row["modelID"] as? String
                else {
                    next.append(item)
                    continue
                }
                if seenMTPLXShow {
                    userChanges += 1
                    continue
                }
                seenMTPLXShow = true
                if currentModelID != servedModelID {
                    row["modelID"] = servedModelID
                    userChanges += 1
                }
                next.append(row)
            }
            if userChanges > 0 {
                root["user"] = next
                changes += userChanges
            }
        }

        if var variants = root["variant"] as? [String: Any] {
            let keepKey = "mtplx/\(servedModelID)"
            let staleKeys = variants.keys.filter { $0.hasPrefix("mtplx/") && $0 != keepKey }
            if !staleKeys.isEmpty {
                for key in staleKeys {
                    variants.removeValue(forKey: key)
                }
                root["variant"] = variants
                changes += staleKeys.count
            }
        }

        guard changes > 0 else { return nil }
        let options: JSONSerialization.WritingOptions = pretty ? [.prettyPrinted, .sortedKeys] : []
        guard let data = try? JSONSerialization.data(withJSONObject: root, options: options),
              let encoded = String(data: data, encoding: .utf8)
        else { return nil }
        return (encoded, changes)
    }

    private static func reconcileModelPresetsJSON(
        _ text: String,
        servedModelID: String
    ) -> (String, Int)? {
        guard var root = jsonObject(from: text),
              let items = root["items"] as? [Any]
        else { return nil }
        var next: [Any] = []
        var seenMTPLXKeys = Set<String>()
        var changes = 0
        for item in items {
            guard var row = item as? [String: Any],
                  row["providerID"] as? String == "mtplx",
                  let currentModelID = row["modelID"] as? String
            else {
                next.append(item)
                continue
            }
            if currentModelID != servedModelID {
                row["modelID"] = servedModelID
                row.removeValue(forKey: "variant")
                changes += 1
            }
            let dedupKey = "\(servedModelID)|\(row["variant"] as? String ?? "")|\(row["speed"] as? String ?? "")"
            if seenMTPLXKeys.contains(dedupKey) {
                changes += 1
                continue
            }
            seenMTPLXKeys.insert(dedupKey)
            next.append(row)
        }
        guard changes > 0 else { return nil }
        root["items"] = next
        return (jsonString(from: root), changes)
    }

    private static func reconcileSessionModelJSON(
        _ text: String,
        servedModelID: String
    ) -> (String, Int)? {
        guard var obj = jsonObject(from: text),
              obj["providerID"] as? String == "mtplx"
        else { return nil }
        if let currentID = obj["id"] as? String {
            guard currentID != servedModelID else { return nil }
            obj["id"] = servedModelID
            obj.removeValue(forKey: "variant")
            return (jsonString(from: obj), 1)
        }
        if let currentModelID = obj["modelID"] as? String {
            guard currentModelID != servedModelID else { return nil }
            obj["modelID"] = servedModelID
            obj.removeValue(forKey: "variant")
            return (jsonString(from: obj), 1)
        }
        return nil
    }

    #if canImport(SQLite3)
    private static func sqliteTableExists(_ db: OpaquePointer, name: String) -> Bool {
        let sql = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else {
            return false
        }
        defer { sqlite3_finalize(stmt) }
        sqliteBindText(stmt, index: 1, value: name)
        return sqlite3_step(stmt) == SQLITE_ROW
    }

    private static func sqliteTableHasColumn(
        _ db: OpaquePointer,
        table: String,
        column: String
    ) -> Bool {
        guard sqliteTableExists(db, name: table) else { return false }
        let sql = "PRAGMA table_info(\"\(table)\")"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else {
            return false
        }
        defer { sqlite3_finalize(stmt) }
        while sqlite3_step(stmt) == SQLITE_ROW {
            if sqliteColumnString(stmt, index: 1) == column {
                return true
            }
        }
        return false
    }

    private static func sqliteColumnString(_ stmt: OpaquePointer, index: Int32) -> String? {
        guard let cString = sqlite3_column_text(stmt, index) else { return nil }
        return String(cString: cString)
    }

    private static func sqliteBindText(_ stmt: OpaquePointer, index: Int32, value: String) {
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        sqlite3_bind_text(stmt, index, value, -1, transient)
    }
    #endif

    /// The current `opencode.json`, read as OpenCode reads it (JSON with
    /// comments and trailing commas), or nil when there is none. A file that
    /// does not parse is left in place and reported (`ClientConfigFileError`);
    /// it used to be moved aside and replaced by MTPLX's provider alone.
    private func loadRoot() throws -> [String: JSONValue]? {
        try ClientConfigFile.readObject(at: configURL)
    }

    /// The managed plugin package: `plugins/mtplx-session-headers` beside
    /// opencode.json (`mtplx.opencode.opencode_session_headers_plugin_path`).
    static func sessionHeadersPluginURL(configURL: URL) -> URL {
        configURL.deletingLastPathComponent()
            .appendingPathComponent("plugins", isDirectory: true)
            .appendingPathComponent(sessionHeadersPackageName, isDirectory: true)
    }

    /// Register the managed plugin in the config's `plugin` list, replacing
    /// any stale registration of it under another path (the CLI's merge
    /// rule): the package or the single file earlier versions installed,
    /// since a second copy would run the V1 hooks twice.
    private static func ensureManagedSessionHeadersPlugin(
        in root: inout [String: JSONValue],
        path: String
    ) -> Bool {
        let existing: [JSONValue]
        if let current = root["plugin"] {
            if let plugins = current.arrayValue {
                existing = plugins
            } else {
                existing = [current]
            }
        } else {
            existing = []
        }
        var next = existing.filter { plugin in
            guard let pluginPath = plugin.stringValue else { return true }
            if pluginPath == path { return true }
            let name = URL(fileURLWithPath: pluginPath).lastPathComponent
            return name != sessionHeadersPackageName && name != legacySessionHeadersPluginName
        }
        if !next.contains(where: { $0.stringValue == path }) {
            next.append(.string(path))
        }
        let didChange = next != existing
        root["plugin"] = .array(next)
        return didChange
    }

    /// Write the managed plugin package. Each file is content-compared
    /// before writing, so repeat launches (and the Python `mtplx start
    /// opencode` writer, which installs the identical bytes) never churn
    /// it, and is private to the user like the CLI's copy.
    private static func installSessionHeadersPlugin(at directory: URL) throws -> Bool {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var changed = false
        for (name, source) in [
            ("package.json", sessionHeadersPackageJSON),
            ("index.js", sessionHeadersPluginSource),
            ("server.js", sessionHeadersServerSource),
        ] {
            let url = directory.appendingPathComponent(name)
            let data = Data(source.utf8)
            if let existing = try? Data(contentsOf: url), existing == data {
                continue
            }
            try data.write(to: url, options: [.atomic])
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
            changed = true
        }
        return changed
    }

    public static func repairDeadWorkspaceState(
        globalStoreURL: URL,
        fileManager: FileManager = .default
    ) -> OpenCodeDesktopStateRepairResult {
        guard fileManager.fileExists(atPath: globalStoreURL.path) else {
            return OpenCodeDesktopStateRepairResult(
                path: globalStoreURL.path,
                didChange: false,
                backupPath: nil,
                removedEntries: 0,
                missingPaths: [],
                status: "missing_store"
            )
        }
        guard
            let data = try? Data(contentsOf: globalStoreURL),
            let rootObject = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return OpenCodeDesktopStateRepairResult(
                path: globalStoreURL.path,
                didChange: false,
                backupPath: nil,
                removedEntries: 0,
                missingPaths: [],
                status: "unreadable_store"
            )
        }

        var root = rootObject
        let missingPaths = missingWorkspacePaths(in: root, fileManager: fileManager)
        guard !missingPaths.isEmpty else {
            return OpenCodeDesktopStateRepairResult(
                path: globalStoreURL.path,
                didChange: false,
                backupPath: nil,
                removedEntries: 0,
                missingPaths: [],
                status: "clean"
            )
        }

        var removedEntries = 0
        if let layoutText = root["layout"] as? String,
           var layout = jsonObject(from: layoutText) {
            for sectionName in ["sessionTabs", "sessionView"] {
                guard let section = layout[sectionName] as? [String: Any] else { continue }
                var next: [String: Any] = [:]
                for (key, value) in section {
                    if let decodedPath = projectPath(fromOpenCodeKey: key),
                       missingPaths.contains(decodedPath) {
                        removedEntries += 1
                        continue
                    }
                    next[key] = value
                }
                layout[sectionName] = next
            }
            root["layout"] = jsonString(from: layout)
        }

        if let pageText = root["layout.page"] as? String,
           var page = jsonObject(from: pageText) {
            if let sessions = page["lastProjectSession"] as? [String: Any] {
                let next = sessions.filter { !missingPaths.contains($0.key) }
                removedEntries += sessions.count - next.count
                page["lastProjectSession"] = next
            }
            for mapName in ["workspaceOrder", "workspaceName", "workspaceBranchName", "workspaceExpanded"] {
                guard let map = page[mapName] as? [String: Any] else { continue }
                let next = map.filter { !missingPaths.contains($0.key) }
                removedEntries += map.count - next.count
                page[mapName] = next
            }
            root["layout.page"] = jsonString(from: page)
        }

        if let serverText = root["server"] as? String,
           var server = jsonObject(from: serverText),
           var projects = server["projects"] as? [String: Any] {
            for (group, entries) in projects {
                guard let rows = entries as? [[String: Any]] else { continue }
                let next = rows.filter { row in
                    guard let worktree = row["worktree"] as? String else { return true }
                    return !missingPaths.contains(worktree)
                }
                removedEntries += rows.count - next.count
                projects[group] = next
            }
            server["projects"] = projects
            root["server"] = jsonString(from: server)
        }

        guard removedEntries > 0,
              let nextData = try? JSONSerialization.data(withJSONObject: root, options: [.prettyPrinted])
        else {
            return OpenCodeDesktopStateRepairResult(
                path: globalStoreURL.path,
                didChange: false,
                backupPath: nil,
                removedEntries: 0,
                missingPaths: Array(missingPaths).sorted(),
                status: "no_matching_entries"
            )
        }

        do {
            let backupURL = uniqueBackupURL(for: globalStoreURL, reason: "dead-workspaces")
            try fileManager.copyItem(at: globalStoreURL, to: backupURL)
            try nextData.write(to: globalStoreURL, options: [.atomic])
            try? fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: globalStoreURL.path)
            return OpenCodeDesktopStateRepairResult(
                path: globalStoreURL.path,
                didChange: true,
                backupPath: backupURL.path,
                removedEntries: removedEntries,
                missingPaths: Array(missingPaths).sorted(),
                status: "repaired"
            )
        } catch {
            return OpenCodeDesktopStateRepairResult(
                path: globalStoreURL.path,
                didChange: false,
                backupPath: nil,
                removedEntries: 0,
                missingPaths: Array(missingPaths).sorted(),
                status: "write_failed"
            )
        }
    }

    private static func missingWorkspacePaths(
        in root: [String: Any],
        fileManager: FileManager
    ) -> Set<String> {
        var candidates = Set<String>()
        if let layoutText = root["layout"] as? String,
           let layout = jsonObject(from: layoutText) {
            for sectionName in ["sessionTabs", "sessionView"] {
                guard let section = layout[sectionName] as? [String: Any] else { continue }
                for key in section.keys {
                    if let decodedPath = projectPath(fromOpenCodeKey: key) {
                        candidates.insert(decodedPath)
                    }
                }
            }
        }
        if let pageText = root["layout.page"] as? String,
           let page = jsonObject(from: pageText) {
            if let sessions = page["lastProjectSession"] as? [String: Any] {
                candidates.formUnion(sessions.keys)
            }
            for mapName in ["workspaceOrder", "workspaceName", "workspaceBranchName", "workspaceExpanded"] {
                if let map = page[mapName] as? [String: Any] {
                    candidates.formUnion(map.keys)
                }
            }
        }
        if let serverText = root["server"] as? String,
           let server = jsonObject(from: serverText),
           let projects = server["projects"] as? [String: Any] {
            for entries in projects.values {
                guard let rows = entries as? [[String: Any]] else { continue }
                for row in rows {
                    if let worktree = row["worktree"] as? String {
                        candidates.insert(worktree)
                    }
                }
            }
        }
        return Set(candidates.filter { path in
            path.hasPrefix("/") && !fileManager.fileExists(atPath: path)
        })
    }

    private static func projectPath(fromOpenCodeKey key: String) -> String? {
        let projectKey = String(key.split(separator: "/", maxSplits: 1).first ?? "")
        guard !projectKey.isEmpty else { return nil }
        let base64 = projectKey
            .replacingOccurrences(of: "-", with: "+")
            .replacingOccurrences(of: "_", with: "/")
        let remainder = projectKey.count % 4
        let padded = remainder == 0
            ? base64
            : base64 + String(repeating: "=", count: 4 - remainder)
        guard let data = Data(base64Encoded: padded),
              let decoded = String(data: data, encoding: .utf8),
              decoded.hasPrefix("/")
        else {
            return nil
        }
        return decoded
    }

    private static func jsonObject(from text: String) -> [String: Any]? {
        guard let data = text.data(using: .utf8) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    private static func jsonString(from object: [String: Any]) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: []),
              let text = String(data: data, encoding: .utf8)
        else {
            return "{}"
        }
        return text
    }

    /// OpenCode's built-in effort tiers for reasoning-capable
    /// openai-compatible models (sst/opencode provider/transform.ts
    /// OPENAI_EFFORTS, identical at 1.18.18 and 1.18.21). The generated
    /// config disables the tiers a family contract does not define so
    /// OpenCode's effort picker mirrors the MTPLX dial.
    private static let openCodeDefaultEffortTiers = [
        "none", "minimal", "low", "medium", "high", "xhigh",
    ]

    private static func effortVariants(familyLevels: [String]) -> [String: JSONValue] {
        var variants: [String: JSONValue] = [:]
        for tier in openCodeDefaultEffortTiers where !familyLevels.contains(tier) {
            variants[tier] = .object(["disabled": .bool(true)])
        }
        // Every family tier is declared as an explicit variant, not only the
        // ones outside OPENAI_EFFORTS: Desktop 1.18.21's picker does not
        // surface its full built-in list for a custom openai-compatible
        // provider (xhigh was missing live for the Flash-Next dial while
        // low/medium rendered). An explicit variant renders on every version
        // and merges over a same-named built-in.
        for level in familyLevels {
            variants[level] = .object(["reasoningEffort": .string(level)])
        }
        return variants
    }

    /// OpenCode plans `min(limit.output, 32_000)` of the window for the reply
    /// and compacts once a turn's total tokens reach the rest (overflow.ts,
    /// 1.18.29). Mirroring the context into the output limit left a zero-token
    /// conversation window on small seats, so every reply was summarised
    /// (issue #480). Half the window, capped at the 32,000 OpenCode injects.
    /// OpenCode also sends this reserve as every request's max_tokens; the
    /// managed plugin strips it there (`mtplxReserve`), so the server's own
    /// limits apply at every window. SYNC: mtplx/opencode.py
    /// `opencode_output_limit`.
    static func outputLimit(forContextWindow context: Int) -> Int {
        min(32_000, max(1, context / 2))
    }

    /// `limit.context` and `limit.output` for the MTPLX model: from the
    /// served window when known, else the limits this model already has,
    /// else the window setting. The output limit is OpenCode's reply reserve
    /// for that window (`outputLimit(forContextWindow:)`).
    static func modelLimits(
        configuration: MTPLXAppConfiguration,
        servedWindow: ServedExecutionWindow?,
        existingProvider: JSONValue?,
        modelID: String
    ) -> (context: Int, output: Int) {
        if servedWindow == nil,
           let limit = existingProvider?.objectValue?["models"]?.objectValue?[modelID]?
               .objectValue?["limit"]?.objectValue,
           let context = limit["context"]?.intValue, context > 0,
           let output = limit["output"]?.intValue, output > 0 {
            return (context, output)
        }
        let context = ClientContextBudget.window(
            configuration: configuration,
            served: servedWindow,
            defaultWindow: 262_144
        )
        return (context, outputLimit(forContextWindow: context))
    }

    private static func providerConfig(
        modelID: String,
        baseURL: String,
        apiKey: String?,
        limits: (context: Int, output: Int),
        vision: Bool,
        reasoningEffort: String?
    ) -> [String: JSONValue] {
        var options: [String: JSONValue] = [
            "baseURL": .string(baseURL),
            "timeout": .bool(false),
            "chunkTimeout": .number(900_000),
            "headers": .object([
                "x-mtplx-client": .string("opencode")
            ]),
        ]
        if let apiKey, !apiKey.isEmpty {
            options["apiKey"] = .string(apiKey)
        }

        // Reasoning + temperature are declared capable so OpenCode
        // round-trips assistant reasoning_content (preserve_thinking) and
        // transmits explicit client-side choices; with nothing chosen,
        // OpenCode 1.18.21 sends no sampler for MTPLX model ids and the
        // server's family defaults (the app's source of truth) apply. The
        // family sampler is deliberately not written into model options:
        // @ai-sdk/openai-compatible 2.0.41 has no per-model sampler
        // transport, only reasoningEffort rides options.
        let effortLevels = Self.reasoningEffortLevels(forModelID: modelID)
        let reasoningSupported = effortLevels != nil
        var model: [String: JSONValue] = [
            "name": .string("MTPLX \(modelID)"),
            "reasoning": .bool(reasoningSupported),
            "tool_call": .bool(true),
            "temperature": .bool(true),
            "limit": .object([
                "context": .number(Double(limits.context)),
                "output": .number(Double(limits.output)),
            ]),
            "modalities": .object([
                "input": .array(vision ? [.string("text"), .string("image")] : [.string("text")]),
                "output": .array([.string("text")]),
            ]),
        ]
        if let effortLevels {
            if let reasoningEffort, !reasoningEffort.isEmpty {
                model["options"] = .object([
                    "reasoningEffort": .string(reasoningEffort)
                ])
            }
            let variants = Self.effortVariants(familyLevels: effortLevels)
            if !variants.isEmpty {
                model["variants"] = .object(variants)
            }
        }

        return [
            "npm": .string("@ai-sdk/openai-compatible"),
            "name": .string("MTPLX (local)"),
            "options": .object(options),
            "models": .object([
                modelID: .object(model),
            ]),
        ]
    }

    private func uniqueBackupURL(reason: String) -> URL {
        uniqueBackupURL(for: configURL, reason: reason)
    }

    private func uniqueBackupURL(for url: URL, reason: String) -> URL {
        Self.uniqueBackupURL(for: url, reason: reason)
    }

    private static func uniqueBackupURL(for url: URL, reason: String) -> URL {
        let directory = url.deletingLastPathComponent()
        let timestamp = Self.timestamp()
        let basename = url.lastPathComponent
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

    private func ensureReasoningSummariesVisible() throws -> OpenCodeReasoningVisibilityResult {
        let fileManager = FileManager.default
        var root: [String: JSONValue] = [:]
        var backupURL: URL?
        let existingData = try? Data(contentsOf: desktopSettingsStoreURL)

        if let existingData, !existingData.isEmpty {
            do {
                root = try JSONDecoder().decode([String: JSONValue].self, from: existingData)
            } catch {
                let backup = uniqueBackupURL(for: desktopSettingsStoreURL, reason: "invalid")
                try fileManager.createDirectory(
                    at: desktopSettingsStoreURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try fileManager.copyItem(at: desktopSettingsStoreURL, to: backup)
                backupURL = backup
                root = [:]
            }
        }

        var settings: [String: JSONValue] = [:]
        if let raw = root["settings.v3"]?.stringValue,
           let data = raw.data(using: .utf8),
           let parsed = try? JSONDecoder().decode([String: JSONValue].self, from: data) {
            settings = parsed
        } else if let object = root["settings.v3"]?.objectValue {
            settings = object
        }

        var general = settings["general"]?.objectValue ?? [:]
        if general["showReasoningSummaries"]?.boolValue == true {
            return OpenCodeReasoningVisibilityResult(
                path: desktopSettingsStoreURL.path,
                didChange: false,
                backupPath: nil
            )
        }

        general["showReasoningSummaries"] = .bool(true)
        settings["general"] = .object(general)

        let settingsEncoder = JSONEncoder()
        settingsEncoder.outputFormatting = [.sortedKeys]
        let settingsData = try settingsEncoder.encode(settings)
        root["settings.v3"] = .string(String(decoding: settingsData, as: UTF8.self))

        let rootEncoder = JSONEncoder()
        rootEncoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let nextData = try rootEncoder.encode(root)

        try fileManager.createDirectory(
            at: desktopSettingsStoreURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        if existingData != nil, backupURL == nil {
            let backup = uniqueBackupURL(for: desktopSettingsStoreURL, reason: "reasoning-visible")
            try fileManager.copyItem(at: desktopSettingsStoreURL, to: backup)
            backupURL = backup
        }
        try nextData.write(to: desktopSettingsStoreURL, options: [.atomic])
        try? fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: desktopSettingsStoreURL.path)

        return OpenCodeReasoningVisibilityResult(
            path: desktopSettingsStoreURL.path,
            didChange: true,
            backupPath: backupURL?.path
        )
    }

    private static func timestamp() -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter.string(from: Date())
    }

    #if canImport(AppKit)
    @MainActor
    private func waitUntilApplicationsExit(
        _ applications: [NSRunningApplication],
        timeoutSeconds: TimeInterval
    ) async -> Bool {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while Date() < deadline {
            if applications.allSatisfy(\.isTerminated) {
                return true
            }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        return applications.allSatisfy(\.isTerminated)
    }

    @MainActor
    private func openDesktopApplication() async -> (
        didOpen: Bool,
        processID: Int?,
        launchDate: Date?
    ) {
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = true

        return await withCheckedContinuation { continuation in
            NSWorkspace.shared.openApplication(
                at: desktopApplicationURL,
                configuration: configuration
            ) { application, error in
                continuation.resume(
                    returning: (
                        error == nil,
                        application.map { Int($0.processIdentifier) },
                        application?.launchDate
                    )
                )
            }
        }
    }

    /// OpenCode's terminal UI on the MTPLX model, in the terminal picked for
    /// OpenCode (Settings, or `opencode_opens_in`), as `mtplx start opencode`
    /// opens it. It reads the config `sync` wrote, like the Desktop app.
    /// The window is the user's: Stop does not close it.
    @MainActor
    public func launchInTerminal(
        configuration: MTPLXAppConfiguration,
        handoffDirectory: URL = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".mtplx/handoffs", isDirectory: true)
    ) async -> OpenCodeDesktopResult {
        let opening = ClientOpenings.currentTerminal(.openCode)
        func result(_ action: OpenCodeDesktopAction, _ detail: String) -> OpenCodeDesktopResult {
            OpenCodeDesktopResult(
                action: action, wasRunning: false, didTerminateExistingInstance: false,
                didOpen: action == .opened, detail: detail
            )
        }
        let quote = AgentCLIIntegration.shellQuote
        // The provider `sync` writes (`providers["mtplx"]`).
        let servedModelID = Self.modelID(for: configuration.model)
        _ = reconcileDesktopModelSelection(
            servedModelID: servedModelID,
            includeDraftsSQLite: false
        )
        let reference = "mtplx/\(servedModelID)"
        let script = [
            "#!/bin/zsh",
            "cd \(quote(PiIntegration.resolvedWorkspacePath(configuration: configuration))) || exit 1",
            "command -v opencode >/dev/null 2>&1 || { print -r -- "
                + quote("OpenCode for the terminal is not installed: npm install -g opencode-ai")
                + "; exit 127; }",
            "exec opencode --model \(quote(reference))",
        ].joined(separator: "\n") + "\n"
        let scriptURL = handoffDirectory
            .appendingPathComponent("open-opencode-\(UUID().uuidString.lowercased()).command")
        do {
            try MTPLXTerminalHandoffLease.writeSecureCommandScript(script, to: scriptURL)
        } catch {
            return result(.unavailable, tr("could not open OpenCode automatically: %@", String(describing: error)))
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        process.arguments = ["-a", opening.openApplication, scriptURL.path]
        let watchdog = SubprocessWatchdog(process)
        do {
            try process.run()
        } catch {
            return result(.unavailable, tr("could not open OpenCode automatically: %@", String(describing: error)))
        }
        guard watchdog.wait(for: process, timeout: 30), process.terminationStatus == 0 else {
            return result(.unavailable, tr("could not open OpenCode automatically: %@", "open exited \(process.terminationStatus)"))
        }
        return result(.opened, tr("opened OpenCode in %@", opening.terminalName))
    }
    #endif
}

private extension JSONValue {
    var objectValue: [String: JSONValue]? {
        if case .object(let value) = self { value } else { nil }
    }

    var arrayValue: [JSONValue]? {
        if case .array(let value) = self { value } else { nil }
    }
}
