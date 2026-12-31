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

    /// MTPLX's own copy of the Codex app: supported levels stay, `"max"`
    /// canonicalizes to `"xhigh"` (matching the Responses API translator), and
    /// truly unsupported levels (`"ultra"`) fall back to the default.
    func testTheCodexAppCopyNeverKeepsAReasoningLevelTheServerRefuses() {
        func config(_ existing: String?, userConfig: String? = nil) -> String {
            CodexDesktopIntegration.configText(
                existing: existing,
                baseURL: "http://127.0.0.1:8000",
                modelID: "mtplx-qwen4-35b-a3b-b4-lm4-g32",
                contextWindow: nil,
                apiKey: nil,
                userConfigText: userConfig
            )
        }
        let maxAlias = config("model_reasoning_effort = \"max\"\nmodel = \"gpt-hosted\"\n")
        XCTAssertTrue(maxAlias.contains(#"model_reasoning_effort = "xhigh""#))
        XCTAssertFalse(maxAlias.contains(#"model_reasoning_effort = "medium""#))
        XCTAssertFalse(maxAlias.contains(#"model_reasoning_effort = "max""#))
        XCTAssertFalse(maxAlias.contains("gpt-hosted"), "the model is always the one MTPLX serves")
        XCTAssertTrue(maxAlias.contains(#"model = "mtplx-qwen4-35b-a3b-b4-lm4-g32""#))
        XCTAssertTrue(maxAlias.contains(#"model_catalog_url = "http://127.0.0.1:8000/v1/models""#))
        XCTAssertTrue(maxAlias.contains(#"approvals_reviewer = "user""#))
        XCTAssertEqual(config(maxAlias), maxAlias, "stable across launches")

        let unsupported = config("model_reasoning_effort = \"ultra\"\nmodel = \"gpt-hosted\"\n")
        XCTAssertTrue(unsupported.contains(#"model_reasoning_effort = "medium""#))
        XCTAssertFalse(unsupported.contains("ultra"))
        XCTAssertEqual(config(unsupported), unsupported, "stable across launches")

        let kept = config("model_reasoning_effort = \"xhigh\"  # mine\n")
        XCTAssertTrue(kept.contains(#"model_reasoning_effort = "xhigh"  # mine"#))
        XCTAssertFalse(kept.contains(#"model_reasoning_effort = "medium""#))
        XCTAssertEqual(config(kept), kept, "stable across launches")
    }

    func testCodexDesktopPreservesGranularApprovalPolicyAlongsideSandboxMode() {
        let inlineUserConfig = """
        approval_policy = { granular = { rules = true } }
        sandbox_mode = "workspace-write"
        [profiles.fast]
        sandbox_mode = "danger-full-access"
        """
        let fromInline = CodexDesktopIntegration.configText(
            existing: nil,
            baseURL: "http://127.0.0.1:8000",
            modelID: "mtplx-qwen4-35b-a3b-b4-lm4-g32",
            contextWindow: 65536,
            apiKey: nil,
            userConfigText: inlineUserConfig
        )
        XCTAssertTrue(fromInline.contains("approval_policy = { granular = { rules = true } }"))
        XCTAssertTrue(fromInline.contains(#"sandbox_mode = "workspace-write""#))
        XCTAssertFalse(fromInline.contains("danger-full-access"))
        XCTAssertEqual(
            CodexDesktopIntegration.configText(
                existing: fromInline,
                baseURL: "http://127.0.0.1:8000",
                modelID: "mtplx-qwen4-35b-a3b-b4-lm4-g32",
                contextWindow: 65536,
                apiKey: nil,
                userConfigText: inlineUserConfig
            ),
            fromInline
        )

        let tableUserConfig = """
        sandbox_mode = "workspace-write"

        [approval_policy.granular]
        rules = true
        sandbox_approval = false

        [profiles.fast]
        sandbox_mode = "danger-full-access"
        """
        let fromTable = CodexDesktopIntegration.configText(
            existing: nil,
            baseURL: "http://127.0.0.1:8000",
            modelID: "mtplx-qwen4-35b-a3b-b4-lm4-g32",
            contextWindow: 65536,
            apiKey: nil,
            userConfigText: tableUserConfig
        )
        XCTAssertTrue(fromTable.contains(#"sandbox_mode = "workspace-write""#))
        XCTAssertTrue(fromTable.contains("[approval_policy.granular]\nrules = true\nsandbox_approval = false"))
        XCTAssertFalse(fromTable.contains("danger-full-access"))
        XCTAssertEqual(
            CodexDesktopIntegration.configText(
                existing: fromTable,
                baseURL: "http://127.0.0.1:8000",
                modelID: "mtplx-qwen4-35b-a3b-b4-lm4-g32",
                contextWindow: 65536,
                apiKey: nil,
                userConfigText: tableUserConfig
            ),
            fromTable
        )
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

    private static let qwen4Source = "Qwen/Qwen4-35B-A3B"
    private static let qwen4SourceBytes: Int64 = 113_675_787_173

    private func sizeText(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    private func shownFolder(_ url: URL) -> String {
        (url.path as NSString).abbreviatingWithTildeInPath
    }

    /// Cancel says what the build left on disk and where. With the source
    /// reused from a shared Hugging Face cache it said that copy's 113.68 GB
    /// "stays in" the model folder, and never named the 6.9 GB n-gram table
    /// the build had started in the new model's own folder.
    func testForgeCancelNamesTheUnfinishedModelAndNeverAReusedSource() throws {
        let models = scratch.appendingPathComponent("models", isDirectory: true)
        let output = models.appendingPathComponent("Qwen-Qwen4-35B-A3B-MTPLX", isDirectory: true)
        let reused = ForgeDownloadProgress(
            bytesOnDisk: Self.qwen4SourceBytes, totalBytes: Self.qwen4SourceBytes,
            bytesPerSecond: 0, etaSeconds: nil, label: "already downloaded"
        )
        func leftover(_ download: ForgeDownloadProgress?, source: String = Self.qwen4Source) -> ForgeCanceledLeftover {
            ForgeCanceledLeftover.after(
                download: download, source: source, modelFolder: models.path, outputFolder: output
            )
        }

        // Canceled before the build made the new model's folder.
        let early = leftover(reused)
        XCTAssertNil(early.outputBytes)
        XCTAssertNil(early.sourceDownloadedBytes, "a copy that was on disk already is not a download")
        XCTAssertEqual(early.detail, tr("It left no model files on this Mac."))

        // The n-gram table: made at its full length, a part of it filled in.
        let table = output.appendingPathComponent("ngram-table.partial")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        try Data(repeating: 0xAB, count: 3 << 20).write(to: table)
        let handle = try FileHandle(forWritingTo: table)
        try handle.truncate(atOffset: 1 << 30)
        try handle.close()

        let midConvert = leftover(reused)
        let onDisk = try XCTUnwrap(midConvert.outputBytes)
        XCTAssertGreaterThanOrEqual(onDisk, 3 << 20)
        XCTAssertLessThan(onDisk, 64 << 20, "the space the table takes, not its 1 GiB length")
        XCTAssertEqual(midConvert.outputFolder, output.path)
        XCTAssertNil(midConvert.sourceDownloadedBytes)
        XCTAssertEqual(
            midConvert.detail,
            tr(
                "The unfinished model, %@, is in %@. Delete that folder if you no longer want it.",
                sizeText(onDisk), shownFolder(output)
            )
        )
        XCTAssertFalse(midConvert.detail.contains(sizeText(Self.qwen4SourceBytes)))

        // A local source: its size is the user's own folder, never "downloaded".
        let local = ForgeDownloadProgress(
            bytesOnDisk: Self.qwen4SourceBytes, totalBytes: Self.qwen4SourceBytes,
            bytesPerSecond: 0, etaSeconds: nil, label: "local source"
        )
        XCTAssertNil(leftover(local, source: "/Volumes/SSD/Qwen4-35B-A3B").sourceDownloadedBytes)
        XCTAssertNil(leftover(nil, source: "/Volumes/SSD/Qwen4-35B-A3B").sourceDownloadedBytes)
        // Both labels are the engine's own words in download.json.
        let engine = try String(
            contentsOf: URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
                .deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("mtplx/commands/forge.py"),
            encoding: .utf8
        )
        for label in ["already downloaded", "local source"] {
            XCTAssertTrue(engine.contains("label=\"\(label)\""), "the engine no longer writes \(label)")
        }

        // A source this build did download stays in the model folder, and
        // the note says so beside the unfinished model.
        let downloaded = ForgeDownloadProgress(
            bytesOnDisk: 9_490_000_000, totalBytes: 113_700_000_000,
            bytesPerSecond: 90_000_000, etaSeconds: 1_158, label: "downloading"
        )
        let both = leftover(downloaded)
        XCTAssertEqual(both.sourceDownloadedBytes, 9_490_000_000)
        XCTAssertEqual(
            both.detail.split(separator: "\n").map(String.init),
            [
                midConvert.detail,
                tr(
                    "%@ already downloaded stays in %@, so the next build reuses it. Delete it there if you no longer want it.",
                    sizeText(9_490_000_000), shownFolder(models)
                ),
            ]
        )
    }

    /// The app looks for the unfinished model where the engine writes it:
    /// under the build's name, or the next free numbered name.
    func testForgeKnowsTheFolderABuildWritesTo() throws {
        let models = scratch.appendingPathComponent("models", isDirectory: true)
        let request = ForgeBuilder.BuildRequest(
            sourceRepo: Self.qwen4Source,
            recipe: ForgeRecipe.defaultFor(format: .bf16Native),
            brandedName: "Qwen-Qwen4-35B-A3B-MTPLX",
            outputDir: scratch.appendingPathComponent("runs").path,
            runID: "run",
            modelDirectory: models.path
        )
        let root = URL(fileURLWithPath: request.modelDirectory, isDirectory: true)
        XCTAssertEqual(
            ForgeBuilder.outputFolder(for: request).path,
            root.appendingPathComponent("Qwen-Qwen4-35B-A3B-MTPLX").path
        )
        for taken in ["Qwen-Qwen4-35B-A3B-MTPLX", "Qwen-Qwen4-35B-A3B-MTPLX-1"] {
            try FileManager.default.createDirectory(
                at: models.appendingPathComponent(taken, isDirectory: true), withIntermediateDirectories: true
            )
        }
        XCTAssertEqual(ForgeBuilder.outputFolder(for: request).lastPathComponent, "Qwen-Qwen4-35B-A3B-MTPLX-2")
    }

    /// The whole cancel, against a stand-in for `mtplx forge build` that
    /// reuses a source already on disk, starts the n-gram table in the new
    /// model's folder, and writes once more before it exits. The note names
    /// that folder and the space taken there, counted again when the worker
    /// is gone, and says nothing of the reused 113.68 GB.
    @MainActor
    func testCancelingABuildReportsTheFolderItWroteTo() async throws {
        let bin = scratch.appendingPathComponent("bin", isDirectory: true)
        let models = scratch.appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
        let worker = bin.appendingPathComponent("mtplx")
        try write(
            """
            #!/bin/sh
            while [ $# -gt 0 ]; do
              case "$1" in
                --out) out="$2"; shift ;;
                --run-id) run="$2"; shift ;;
                --model-root) root="$2"; shift ;;
                --branded-name) name="$2"; shift ;;
              esac
              shift
            done
            table="$root/$name/ngram-table.partial"
            /bin/mkdir -p "$out/$run" "$root/$name"
            printf '%s' '{"bytes_on_disk":\(Self.qwen4SourceBytes),"total_bytes":\(Self.qwen4SourceBytes),"mb_per_s":0.0,"label":"already downloaded","finished":true}' > "$out/$run/download.json"
            /bin/dd if=/dev/urandom of="$table" bs=1048576 count=2 2>/dev/null
            trap '/bin/dd if=/dev/urandom of="$table" bs=1048576 count=2 seek=2 conv=notrunc 2>/dev/null; exit 130' INT
            printf '%s' '{"progress":0.14,"label":"ngram_sidecar","finished":false}' > "$out/$run/convert.json"
            while :; do /bin/sleep 0.05; done
            """,
            to: worker
        )
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: worker.path)

        var state = ForgeFeatureState()
        state.recordProbe(ForgeSourceProbe(
            verdict: .forgeable, hfRepo: Self.qwen4Source, sourceFormat: .bf16Native, hasMtpWeights: true,
            message: ""
        ))
        let orchestrator = ForgeOrchestrator(
            forgeBuilder: ForgeBuilder(
                processEnvironment: [
                    "PATH": bin.path, "HOME": scratch.path, "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
                ],
                pollInterval: 0.05
            ),
            initialState: state
        )
        let library = ModelLibrary(primaryDirectory: models.path)
        addTeardownBlock { @MainActor in
            orchestrator.cancelAll()
            if let runDir = orchestrator.buildRunDir {
                try? FileManager.default.removeItem(atPath: runDir)
            }
        }
        func wait(for what: String, until done: @MainActor () -> Bool) async throws {
            let deadline = Date().addingTimeInterval(20)
            while !done() {
                guard Date() < deadline else { return XCTFail("timed out waiting for \(what)") }
                try await Task.sleep(nanoseconds: 20_000_000)
            }
        }

        orchestrator.startBuild(modelLibrary: library)
        XCTAssertTrue(orchestrator.isBuilding)
        try await wait(for: "the conversion to start") { orchestrator.convertPhases[.convert] != nil }
        orchestrator.cancelBuild()

        let output = library.primaryDirectory.appendingPathComponent("Qwen-Qwen4-35B-A3B-MTPLX", isDirectory: true)
        let atCancel = try XCTUnwrap(orchestrator.canceledBuildLeftover)
        XCTAssertEqual(orchestrator.state.step, .plan)
        XCTAssertEqual(atCancel.outputFolder, output.path)
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(atCancel.outputBytes), 2 << 20)
        XCTAssertNil(atCancel.sourceDownloadedBytes, "the source was on disk before the build")

        try await wait(for: "the worker's last write to be counted") {
            (orchestrator.canceledBuildLeftover?.outputBytes ?? 0) >= 4 << 20
        }
        let settled = try XCTUnwrap(orchestrator.canceledBuildLeftover)
        XCTAssertEqual(
            settled.detail,
            tr(
                "The unfinished model, %@, is in %@. Delete that folder if you no longer want it.",
                sizeText(try XCTUnwrap(settled.outputBytes)), shownFolder(output)
            )
        )
        XCTAssertFalse(settled.detail.contains(sizeText(Self.qwen4SourceBytes)))
    }

    /// Replicates `write_ngram_sidecar`: a sparse multi-MB `ngram-table.partial`
    /// written via `mmap` reports only its 4 KB header block on APFS until the
    /// worker exits and flushes dirty pages. Cancel must not display a bogus
    /// "4 KB" while the worker is exiting, and once the worker exits it must
    /// report the real multi-MB allocated size (not 4 KB, and not the 1 GiB
    /// logical sparse length).
    @MainActor
    func testForgeCancelWithUnflushedSparseMmapPartialReportsRealAllocatedBytesAfterExit() async throws {
        let bin = scratch.appendingPathComponent("bin-mmap", isDirectory: true)
        let models = scratch.appendingPathComponent("models-mmap", isDirectory: true)
        try FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
        let worker = bin.appendingPathComponent("mtplx")
        try write(
            """
            #!/usr/bin/env python3
            import json, mmap, os, pathlib, signal, struct, sys, time

            out = run = root = name = None
            args = sys.argv[1:]
            for idx, arg in enumerate(args):
                if arg == "--out": out = args[idx + 1]
                elif arg == "--run-id": run = args[idx + 1]
                elif arg == "--model-root": root = args[idx + 1]
                elif arg == "--branded-name": name = args[idx + 1]

            run_dir = pathlib.Path(out) / run
            model_dir = pathlib.Path(root) / name
            run_dir.mkdir(parents=True, exist_ok=True)
            model_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "download.json").write_text(json.dumps({
                "bytes_on_disk": \(Self.qwen4SourceBytes),
                "total_bytes": \(Self.qwen4SourceBytes),
                "mb_per_s": 0.0,
                "label": "already downloaded",
                "finished": True,
            }))
            partial = model_dir / "ngram-table.partial"
            with open(partial, "wb") as fh:
                fh.write(struct.pack("<Q", 64))
                fh.write(b" " * 64)
                fh.truncate(1 << 30)  # 1 GiB logical sparse length
            fh = open(partial, "r+b")
            mm = mmap.mmap(fh.fileno(), 0)
            # Dirty 8 MiB in page cache without flushing; APFS reports 4 KB until exit.
            mm[4096 : 4096 + (8 << 20)] = b"\\x5A" * (8 << 20)
            (run_dir / "convert.json").write_text(json.dumps({
                "progress": 0.11,
                "label": "ngram_sidecar",
                "finished": False,
            }))

            def _stop(_signum, _frame):
                time.sleep(0.25)
                mm.flush()
                mm.close()
                fh.close()
                sys.exit(130)

            signal.signal(signal.SIGINT, _stop)
            while True:
                time.sleep(0.05)
            """,
            to: worker
        )
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: worker.path)

        var state = ForgeFeatureState()
        state.recordProbe(ForgeSourceProbe(
            verdict: .forgeable, hfRepo: Self.qwen4Source, sourceFormat: .bf16Native, hasMtpWeights: true,
            message: ""
        ))
        let orchestrator = ForgeOrchestrator(
            forgeBuilder: ForgeBuilder(
                processEnvironment: [
                    "PATH": bin.path + ":/usr/bin:/bin", "HOME": scratch.path,
                    "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
                ],
                pollInterval: 0.05
            ),
            initialState: state
        )
        let library = ModelLibrary(primaryDirectory: models.path)
        addTeardownBlock { @MainActor in
            orchestrator.cancelAll()
            if let runDir = orchestrator.buildRunDir {
                try? FileManager.default.removeItem(atPath: runDir)
            }
        }
        func wait(for what: String, until done: @MainActor () -> Bool) async throws {
            let deadline = Date().addingTimeInterval(20)
            while !done() {
                guard Date() < deadline else { return XCTFail("timed out waiting for \(what)") }
                try await Task.sleep(nanoseconds: 20_000_000)
            }
        }

        orchestrator.startBuild(modelLibrary: library)
        try await wait(for: "ngram_sidecar conversion to start") { orchestrator.convertPhases[.convert] != nil }
        orchestrator.cancelBuild()

        let atCancel = try XCTUnwrap(orchestrator.canceledBuildLeftover)
        XCTAssertTrue(atCancel.isFinalizing)
        XCTAssertFalse(
            atCancel.detail.contains("4 KB"),
            "must never display a stale 4 KB header size while the worker is still exiting: \(atCancel.detail)"
        )

        try await wait(for: "post-exit re-weigh of sparse ngram-table.partial") {
            guard let leftover = orchestrator.canceledBuildLeftover else { return false }
            return !leftover.isFinalizing && (leftover.outputBytes ?? 0) >= (8 << 20)
        }
        let settled = try XCTUnwrap(orchestrator.canceledBuildLeftover)
        let bytes = try XCTUnwrap(settled.outputBytes)
        XCTAssertGreaterThanOrEqual(bytes, 8 << 20)
        XCTAssertLessThan(bytes, 64 << 20, "must measure allocated blocks, not 1 GiB logical sparse length")
        XCTAssertFalse(settled.detail.contains("4 KB"), settled.detail)
        XCTAssertTrue(settled.detail.contains(sizeText(bytes)), settled.detail)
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

    /// A catalog pack kept in the model folder as a link to a build stored
    /// elsewhere keeps its catalog name. Picking "Qwen 4 35B-A3B Bare Speed"
    /// resolved through the link to the build's own folder, which declares
    /// only the id it is served under, and the top bar showed
    /// "MTPLX-QWEN4-35B-A3B-B4-LM4-G32" stopped, starting and running.
    func testACatalogPackLinkedToABuildElsewhereKeepsItsCatalogName() throws {
        let previousHome = getenv("HOME").map { String(cString: $0) }
        setenv("HOME", scratch.path, 1)
        defer {
            if let previousHome {
                setenv("HOME", previousHome, 1)
            } else {
                unsetenv("HOME")
            }
        }
        let servedID = "mtplx-qwen4-35b-a3b-b4-lm4-g32"
        let runtime = #"{"public_model_id":"\#(servedID)","served_model_id":"\#(servedID)"}"#
        let build = scratch.appendingPathComponent(
            "forged-packs/Qwen4-35B-A3B-MTPLX-Bare-Speed-v5-LM4-GPTQ", isDirectory: true
        )
        try write(runtime, to: build.appendingPathComponent("mtplx_runtime.json"))
        let link = scratch.appendingPathComponent(
            ".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed", isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: link.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: build)

        // What picking the catalog row stores: its install location with
        // the link followed (`installedLocalPath`).
        let configured = ModelLibrary.canonicalURL(for: link.path).path
        XCTAssertEqual(
            URL(fileURLWithPath: configured).lastPathComponent, "Qwen4-35B-A3B-MTPLX-Bare-Speed-v5-LM4-GPTQ"
        )
        func name(liveModel: String?, liveModelPath: String?) -> String {
            MTPLXModelOption.displayName(
                for: MTPLXModelOption.activeModelReference(
                    configured: configured, liveModel: liveModel, liveModelPath: liveModelPath
                ),
                customModels: []
            )
        }
        let catalogName = "Qwen 4 35B-A3B Bare Speed"
        XCTAssertEqual(name(liveModel: nil, liveModelPath: nil), catalogName, "stopped")
        XCTAssertEqual(name(liveModel: servedID, liveModelPath: nil), catalogName, "starting")
        XCTAssertEqual(name(liveModel: servedID, liveModelPath: configured), catalogName, "running")
        XCTAssertEqual(name(liveModel: servedID, liveModelPath: link.path), catalogName, "running, by the link")

        // The same build in a folder no catalog pack links to is no catalog
        // pack: it keeps the name it declares.
        let stray = scratch.appendingPathComponent("elsewhere/Bare-Speed-copy", isDirectory: true)
        try write(runtime, to: stray.appendingPathComponent("mtplx_runtime.json"))
        XCTAssertEqual(MTPLXModelOption.displayName(for: stray.path), servedID)
    }

    /// The first start without internet ended in four lines of pip's own words,
    /// cut off before the reason, on a page whose one button is Retry.
    func testAFirstStartWithoutInternetSaysSo() {
        func shown(_ output: String) -> String? {
            MTPLXRuntimeBootstrapperError.commandFailed(
                command: "runtime python -m pip install -U bundled MTPLX", exitCode: 1, output: output
            ).errorDescription
        }
        let begins = "Processing /Applications/MTPLX.app/Contents/Resources/Runtime/Native/mtplx-3.2.1-cp314-cp314-macosx_15_0_arm64.whl (from mtplx==3.2.1)\n"
        func retry(_ cause: String) -> String {
            "WARNING: Retrying (Retry(total=0, connect=None, read=None, redirect=None, status=None)) after connection broken by '\(cause)': /simple/mlx/\n"
        }
        let notFound = """
        ERROR: Could not find a version that satisfies the requirement mlx==0.31.4 (from mtplx) (from versions: none)
        ERROR: No matching distribution found for mlx==0.31.4
        """
        let offline = retry(#"NameResolutionError("HTTPSConnection(host='pypi.org', port=443): Failed to resolve 'pypi.org' ([Errno 8] nodename nor servname provided, or not known)")"#)
        let refused = retry(#"NewConnectionError("HTTPSConnection(host='pypi.org', port=443): Failed to establish a new connection: [Errno 61] Connection refused")"#)
        let needsInternet = "MTPLX needs the internet once, for about 110 MB. Check your connection, then press Retry."
        XCTAssertEqual(shown(begins + offline + notFound), needsInternet)
        XCTAssertEqual(shown(begins + refused + notFound), needsInternet)

        // The network works, or it came back: every other failure keeps its text.
        let untrusted = retry("SSLError(SSLCertVerificationError('“pypi.org” certificate is not trusted'))")
        let full = "ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device"
        for output in [untrusted + notFound, full, offline + full] {
            XCTAssertEqual(
                shown(begins + output),
                "runtime python -m pip install -U bundled MTPLX failed with exit code 1: " + begins + output
            )
        }
    }

    func testHomebrewUpgradeFailureKeepsDiagnosticTailOutOfPublicSummary() {
        let secretTail = "Error: private-org/internal-tap at /Users/alice/secret failed"
        let cmdErr = MTPLXRuntimeBootstrapperError.commandFailed(
            command: "brew upgrade youssofal/mtplx/mtplx",
            exitCode: 1,
            output: "\n\(secretTail)\n"
        )
        let cmdParts = RuntimeSetupService.homebrewUpgradeFailureLogParts(cmdErr)
        XCTAssertEqual(cmdParts.publicSummary, "brew upgrade youssofal/mtplx/mtplx exited 1")
        XCTAssertFalse(cmdParts.publicSummary.contains("alice"))
        XCTAssertFalse(cmdParts.publicSummary.contains("internal-tap"))
        XCTAssertEqual(cmdParts.privateDetail, secretTail)

        let missingParts = RuntimeSetupService.homebrewUpgradeFailureLogParts(
            MTPLXRuntimeBootstrapperError.runtimeStillMissing(output: secretTail)
        )
        XCTAssertEqual(missingParts.publicSummary, "runtimeStillMissing")
        XCTAssertEqual(missingParts.privateDetail, secretTail)
    }
}
