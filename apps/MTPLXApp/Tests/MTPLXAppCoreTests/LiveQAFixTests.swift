import Foundation
import XCTest

@testable import MTPLXAppCore

/// The defects the live QA pass of the installed 3.0.0 app found on
/// 9 Dec 2026, each pinned where it broke: a saved S-Mode that launched
/// Default, Codex and DeepSeek Harness opening on a setting the local
/// server refuses, a Forge that would not take a local folder or tell an
/// estimate from a guess, and a top bar that named one model three ways.
final class LiveQAFixTests: XCTestCase {
    private var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-liveqa-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: scratch)
    }

    private func write(_ text: String, to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        try Data(text.utf8).write(to: url)
    }

    // MARK: - S-Mode on a pack whose drafter is optional

    private static let qwen38Speed = "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"

    /// Qwen 3.8 27B Optimized-Speed BF16 with its optional drafter installed
    /// (in the shared cache, where the pack folder shows nothing) and S-Mode
    /// saved: the launch states `--s-mode`. It used to state nothing, and the
    /// engine ran Default under a Settings page that said S-Mode.
    func testSavedSModeOnAPackWithAnOptionalDrafterLaunchesSMode() throws {
        let config = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: Self.qwen38Speed,
            computeMode: MTPLXComputeMode.smodeStandard.rawValue
        )
        XCTAssertFalse(
            MTPLXComputeMode.isSModeSupported(forFamily: MTPLXModelOption.modelFamily(for: config.model)),
            "the family alone does not offer S-Mode: the drafter is what does"
        )
        let builder = MTPLXCommandBuilder(environment: [:])
        for target in [LaunchTarget.chat, .pi, .openCode, .hermes, .claudeCode, .codex] {
            let launch = try builder.buildServeCommand(
                configuration: config, target: target, hasOptionalDrafter: true
            )
            XCTAssertTrue(launch.arguments.contains("--s-mode"), "\(target)")
        }
        let withoutDrafter = try builder.buildServeCommand(configuration: config, target: .chat)
        XCTAssertFalse(withoutDrafter.arguments.contains("--s-mode"))

        var lossless = config
        lossless.computeMode = MTPLXComputeMode.lossless.rawValue
        let defaultMode = try builder.buildServeCommand(
            configuration: lossless, target: .chat, hasOptionalDrafter: true
        )
        XCTAssertFalse(defaultMode.arguments.contains("--s-mode"), "Default mode never states S-Mode")
    }

    /// The launch and Settings read one answer: the engine's check row.
    @MainActor
    func testTheLaunchReadsTheSameOptionalDrafterAnswerAsSettings() async {
        let row = ModelUpdateInfo(
            repoID: Self.qwen38Speed,
            state: "up-to-date",
            optionalDrafter: OptionalDrafterInfo(available: true, installed: true, kind: "block_drafter")
        )
        XCTAssertTrue(row.offersOptionalDrafter)
        XCTAssertFalse(ModelUpdateInfo(repoID: "owner/pack", state: "up-to-date").offersOptionalDrafter)

        let store = MTPLXBackendStore(modelUpdateChecker: { [row] })
        XCTAssertFalse(store.hasOptionalDrafter(forModel: Self.qwen38Speed), "no check has run yet")
        await store.refreshModelUpdates(force: true)
        XCTAssertTrue(store.hasOptionalDrafter(forModel: Self.qwen38Speed))
        XCTAssertFalse(store.hasOptionalDrafter(forModel: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed"))
        XCTAssertEqual(store.modelUpdates.checkRow(forModel: Self.qwen38Speed), row)
    }

    // MARK: - Codex

    /// Start -> Codex in Terminal states MTPLX's own reasoning level, above
    /// the user's `~/.codex/config.toml`. A "max" left there reached the
    /// local server, which refuses it, and the first request failed.
    func testCodexInTerminalStatesMTPLXsReasoningLevel() {
        let integration = AgentCLIIntegration(clientsDirectory: scratch, handoffDirectory: scratch)
        func effort(_ reasoning: String?, _ level: String?) -> String? {
            let config = MTPLXAppConfiguration(
                executablePath: "/usr/bin/env",
                model: "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
                reasoning: reasoning,
                reasoningEffort: level
            )
            let plan = integration.plan(
                client: .codex,
                configuration: config,
                baseURL: URL(string: "http://127.0.0.1:8000")!,
                apiKey: nil,
                servedWindow: nil
            )
            let overrides = zip(plan.argv, plan.argv.dropFirst())
                .filter { $0.0 == "-c" }
                .map(\.1)
            return overrides.first { $0.hasPrefix("model_reasoning_effort=") }
        }
        XCTAssertEqual(effort("on", "xhigh"), #"model_reasoning_effort="xhigh""#)
        XCTAssertEqual(effort("auto", "low"), #"model_reasoning_effort="low""#)
        XCTAssertEqual(effort("auto", "auto"), #"model_reasoning_effort="medium""#, "Auto is the measured default")
        XCTAssertEqual(effort(nil, nil), #"model_reasoning_effort="medium""#)
        XCTAssertEqual(effort("on", "max"), #"model_reasoning_effort="medium""#, "never a level the server refuses")
        XCTAssertEqual(effort("off", "xhigh"), #"model_reasoning_effort="none""#, "thinking off stays off")

        // Claude Code takes no such override, and the CLI's own plan (no
        // level given) is unchanged.
        let claude = integration.plan(
            client: .claudeCode,
            configuration: MTPLXAppConfiguration(executablePath: "/usr/bin/env", model: "m", reasoningEffort: "xhigh"),
            baseURL: URL(string: "http://127.0.0.1:8000")!,
            apiKey: nil,
            servedWindow: nil
        )
        XCTAssertFalse(claude.argv.contains { $0.contains("model_reasoning_effort") })
        XCTAssertFalse(
            AgentCLIIntegration.codexConfigOverrides(baseURL: "http://127.0.0.1:8000", contextWindow: nil)
                .contains { $0.contains("model_reasoning_effort") }
        )
    }

    /// MTPLX's own copy of the Codex app: a level the local server takes is
    /// the user's and stays; one it refuses is replaced by the default.
    func testTheCodexAppCopyNeverKeepsAReasoningLevelTheServerRefuses() {
        func config(_ existing: String?) -> String {
            CodexDesktopIntegration.configText(
                existing: existing,
                baseURL: "http://127.0.0.1:8000",
                modelID: "mtplx-qwen4-35b-a3b-b4-lm4-g32",
                contextWindow: nil,
                apiKey: nil
            )
        }
        let stale = config("model_reasoning_effort = \"max\"\nmodel = \"gpt-hosted\"\n")
        XCTAssertTrue(stale.contains(#"model_reasoning_effort = "medium""#))
        XCTAssertFalse(stale.contains("max"))
        XCTAssertFalse(stale.contains("gpt-hosted"), "the model is always the one MTPLX serves")
        XCTAssertTrue(stale.contains(#"model = "mtplx-qwen4-35b-a3b-b4-lm4-g32""#))

        let kept = config("model_reasoning_effort = \"xhigh\"  # mine\n")
        XCTAssertTrue(kept.contains(#"model_reasoning_effort = "xhigh"  # mine"#))
        XCTAssertFalse(kept.contains(#"model_reasoning_effort = "medium""#))
        XCTAssertEqual(config(kept), kept, "stable across launches")
        XCTAssertEqual(config(stale), stale, "stable across launches")
    }

    // MARK: - DeepSeek Harness

    /// The harness remembers the model last picked in its composer. A pick
    /// left from another pack is dropped before it opens, so the composer
    /// starts on the model MTPLX serves and the first message is answered.
    func testDeepSeekHarnessDropsAModelPickLeftFromAnotherPack() async throws {
        let settings = scratch.appendingPathComponent("home/settings.yaml")
        let remembered = """
        ui-onboarding:
          welcomeNoticeVersion: 2026-08-13.1
        agent-default-model:
          provider: mtplx
          model: mtplx-qwen4-35b-a3b-optimized-quality
        theme:
          name: dark

        """
        try write(remembered, to: settings)
        let harness = DeepSeekHarnessIntegration(
            processEnvironment: ["PATH": "/usr/bin:/bin"],
            runner: { _, _, _ in
                (0, Data(#"{"integration":"deepseek-harness","opened":true,"surface":"web"}"#.utf8), Data())
            },
            settingsURL: settings
        )
        let custom = scratch.appendingPathComponent("runtime/mtplx")
        try write("#!/bin/sh\n", to: custom)

        // The pick is the served model: nothing is touched.
        _ = await harness.launch(
            port: 18_234, apiKey: nil, workspace: scratch.path, executablePath: custom.path,
            servedModelID: "mtplx-qwen4-35b-a3b-optimized-quality"
        )
        XCTAssertEqual(try String(contentsOf: settings, encoding: .utf8), remembered)

        // No served model known: nothing is touched.
        _ = await harness.launch(port: 18_234, apiKey: nil, workspace: scratch.path, executablePath: custom.path)
        XCTAssertEqual(try String(contentsOf: settings, encoding: .utf8), remembered)

        // Another pack is served now: the stale pick goes, the rest stays.
        _ = await harness.launch(
            port: 18_234, apiKey: nil, workspace: scratch.path, executablePath: custom.path,
            servedModelID: "mtplx-qwen4-35b-a3b-b4-lm4-g32"
        )
        XCTAssertEqual(
            try String(contentsOf: settings, encoding: .utf8),
            """
            ui-onboarding:
              welcomeNoticeVersion: 2026-08-13.1
            theme:
              name: dark

            """
        )
        XCTAssertNil(DeepSeekHarnessIntegration.settingsDroppingStaleModel("theme:\n  name: dark\n", servedModelID: "m"))
    }

    // MARK: - Forge

    /// No estimate until bytes land at a real rate: at zero bytes the card
    /// showed "ETA 1,571 hours".
    func testForgeShowsNoETAUntilBytesFlow() {
        let trickle = ForgeDownloadProgress(
            bytesOnDisk: 0, totalBytes: 113_700_000_000, bytesPerSecond: 20_000, etaSeconds: 5_655_600
        )
        XCTAssertFalse(trickle.isFlowing)
        XCTAssertNil(trickle.trustedETASeconds)
        let connecting = ForgeDownloadProgress(
            bytesOnDisk: 0, totalBytes: 113_700_000_000, bytesPerSecond: 90_000_000, etaSeconds: 1_263
        )
        XCTAssertNil(connecting.trustedETASeconds, "a rate with nothing on disk is not a transfer yet")
        let flowing = ForgeDownloadProgress(
            bytesOnDisk: 2_000_000_000, totalBytes: 113_700_000_000, bytesPerSecond: 90_000_000, etaSeconds: 1_241
        )
        XCTAssertTrue(flowing.isFlowing)
        XCTAssertEqual(flowing.trustedETASeconds, 1_241)
        let stalled = ForgeDownloadProgress(
            bytesOnDisk: 2_000_000_000, totalBytes: 113_700_000_000, bytesPerSecond: 0, etaSeconds: nil
        )
        XCTAssertNil(stalled.trustedETASeconds)
    }

    /// A model folder on this Mac is a Forge source, read where it is. Its
    /// path used to be refused as "invalid_repo_id" and the same source was
    /// downloaded again. No network is used: the probe's runner fails the test.
    func testForgeTakesALocalModelFolderAsItsSource() async throws {
        let probe = HuggingFaceProbe(runner: { url, _ in
            XCTFail("a local folder must not reach the network: \(url)")
            throw URLError(.notConnectedToInternet)
        })
        let folder = scratch.appendingPathComponent("hub/models--Qwen--Qwen4-35B-A3B/snapshots/abc123")
        try write(#"{"model_type":"qwen4_moe","mtp_num_hidden_layers":1}"#, to: folder.appendingPathComponent("config.json"))
        try write("weights", to: folder.appendingPathComponent("model-00001-of-00002.safetensors"))
        try write("weights!", to: folder.appendingPathComponent("model-00002-of-00002.safetensors"))
        try write("mtp", to: folder.appendingPathComponent("mtp.safetensors"))

        let source = try XCTUnwrap(MTPLXModelOption.canonicalFolderPath(folder.path))
        let found = await probe.forgeProbe(repo: folder.path + "/")
        XCTAssertEqual(found.verdict, .forgeable, found.message)
        XCTAssertEqual(found.hfRepo, source, "the folder is the source the build is given")
        XCTAssertTrue(found.hasMtpWeights)
        XCTAssertEqual(found.estimatedSizeBytes, 18)
        XCTAssertEqual(found.modelType, "qwen4_moe")
        XCTAssertEqual(
            ForgeBuilder.buildArguments(
                for: ForgeBuilder.BuildRequest(
                    sourceRepo: found.hfRepo, recipe: ForgeRecipe(), brandedName: "n",
                    outputDir: scratch.path, runID: "r", modelDirectory: scratch.path
                ),
                recipeJSON: "{}",
                outputDir: scratch.path
            ).prefix(4),
            ["forge", "build", "--repo", source]
        )
        // Named after the repo it is a snapshot of, not after its whole path.
        XCTAssertEqual(ForgeBrandInfo.sourceLabel(source), "Qwen/Qwen4-35B-A3B")
        XCTAssertEqual(ForgeBrandInfo.sourceLabel("/Volumes/SSD/My-Model"), "My-Model")
        XCTAssertEqual(ForgeBrandInfo.sourceLabel("Qwen/Qwen4-35B-A3B"), "Qwen/Qwen4-35B-A3B")

        let empty = scratch.appendingPathComponent("not-a-model", isDirectory: true)
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        let refused = await probe.forgeProbe(repo: empty.path)
        XCTAssertEqual(refused.verdict, .probeFailed)
        XCTAssertEqual(refused.diagnostic, "missing_config")

        let noHeads = scratch.appendingPathComponent("plain", isDirectory: true)
        try write(#"{"model_type":"llama"}"#, to: noHeads.appendingPathComponent("config.json"))
        try write("weights", to: noHeads.appendingPathComponent("model.safetensors"))
        let plain = await probe.forgeProbe(repo: noHeads.path)
        XCTAssertEqual(plain.verdict, .noMtpHeads)
    }

    /// Cancel says what the build left in the model folder. It used to
    /// return to the recipe with 9.5 GB kept and not a word about it.
    func testForgeCancelSaysWhatStaysOnDisk() {
        XCTAssertNil(
            ForgeCanceledLeftover.after(
                downloadedBytes: 0, phasesStarted: false, source: "Qwen/Qwen4-35B-A3B", modelFolder: "/models"
            ),
            "nothing was written, nothing to say"
        )
        XCTAssertEqual(
            ForgeCanceledLeftover.after(
                downloadedBytes: 9_490_000_000, phasesStarted: false,
                source: "Qwen/Qwen4-35B-A3B", modelFolder: "/models"
            ),
            ForgeCanceledLeftover(downloadedBytes: 9_490_000_000, modelFolder: "/models")
        )
        // A local source: the count is the user's own folder, never "downloaded".
        XCTAssertEqual(
            ForgeCanceledLeftover.after(
                downloadedBytes: 113_700_000_000, phasesStarted: true,
                source: "/Volumes/SSD/Qwen4-35B-A3B", modelFolder: "/models"
            ),
            ForgeCanceledLeftover(downloadedBytes: nil, modelFolder: "/models")
        )
        XCTAssertEqual(
            ForgeCanceledLeftover.after(
                downloadedBytes: 0, phasesStarted: true, source: "Qwen/Qwen4-35B-A3B", modelFolder: "/models"
            ),
            ForgeCanceledLeftover(downloadedBytes: nil, modelFolder: "/models")
        )
    }

    // MARK: - One name for the active model

    /// The top bar names the same pack the same way stopped, starting and
    /// running. It used to show the folder's name when stopped and the
    /// engine's internal id ("mtplx-qwen4-...") once the engine was up.
    func testTheTopBarNamesOnePackOneWayInEveryEngineState() throws {
        let pack = scratch.appendingPathComponent("Qwen4-35B-A3B-MTPLX-Bare-Speed-v6-QAD", isDirectory: true)
        try write(#"{"public_model_id":"mtplx-qwen4-35b-a3b-b4-lm4-g32"}"#, to: pack.appendingPathComponent("mtplx_runtime.json"))
        try write(#"{"display_name":"Qwen 4 35B-A3B Bare Speed"}"#, to: pack.appendingPathComponent("mtplx-pack.json"))

        func name(liveModel: String?, liveModelPath: String?) -> String {
            MTPLXModelOption.displayName(
                for: MTPLXModelOption.activeModelReference(
                    configured: pack.path, liveModel: liveModel, liveModelPath: liveModelPath
                ),
                customModels: []
            )
        }
        let stopped = name(liveModel: nil, liveModelPath: nil)
        XCTAssertEqual(stopped, "Qwen 4 35B-A3B Bare Speed")
        XCTAssertEqual(name(liveModel: "mtplx-qwen4-35b-a3b-b4-lm4-g32", liveModelPath: pack.path), stopped)
        XCTAssertEqual(name(liveModel: "mtplx-qwen4-35b-a3b-b4-lm4-g32", liveModelPath: ""), stopped)
        XCTAssertEqual(name(liveModel: "mtplx-qwen4-35b-a3b-b4-lm4-g32", liveModelPath: nil), stopped)

        // A catalog pack keeps its catalog name, by id and by any reference.
        let catalog = try XCTUnwrap(MTPLXModelOption.officialCatalog.first)
        XCTAssertEqual(
            MTPLXModelOption.displayName(
                for: MTPLXModelOption.activeModelReference(
                    configured: pack.path, liveModel: catalog.hfModelID, liveModelPath: nil
                ),
                customModels: []
            ),
            catalog.displayName,
            "an engine serving another, known model is named as that model"
        )
        // A folder with no pack metadata keeps its own name.
        let bare = scratch.appendingPathComponent("my-experiment", isDirectory: true)
        try FileManager.default.createDirectory(at: bare, withIntermediateDirectories: true)
        XCTAssertEqual(MTPLXModelOption.displayName(for: bare.path), "my-experiment")
    }
}
