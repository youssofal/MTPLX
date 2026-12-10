import XCTest

@testable import MTPLXAppCore

/// Qwen4-35B-A3B (a `qwen4_moe` checkpoint) and the dense `qwen4` trunks are
/// families of their own in the app: never the Qwen 3.6 35B-A3B its name
/// resembles, never Flash-Next (`qwen4_exp`), whose architecture id it shares,
/// and never "unknown". Engine twins: mtplx/backends/descriptors.py
/// (`model_family_from_inspection`, QWEN4_REASONING_CODEC,
/// QWEN4_EXP_SAMPLER_DEFAULTS) and mtplx/launch_lane.py SAMPLER_OWNING_FAMILIES.
final class Qwen4FamilyTests: XCTestCase {
    private static let packs = ["Bare-Speed", "Optimized-Speed", "Optimized-Quality"]
    private static let repos = packs.flatMap { pack in
        ["Youssofal/Qwen4-35B-A3B-MTPLX-\(pack)", "Youssofal/Qwen4-35B-A3B-MTPLX-\(pack)-FP16"]
    }

    private var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory
            // No family marker in the folder's own name: a path is read whole.
            .appendingPathComponent("family-fixture-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: scratch)
    }

    /// A pack folder with only the two metadata files the family resolver reads.
    private func pack(
        named name: String,
        runtime: [String: Any]? = nil,
        config: [String: Any]? = nil
    ) throws -> String {
        let folder = scratch.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        if let runtime {
            try JSONSerialization.data(withJSONObject: runtime)
                .write(to: folder.appendingPathComponent("mtplx_runtime.json"))
        }
        if let config {
            try JSONSerialization.data(withJSONObject: config)
                .write(to: folder.appendingPathComponent("config.json"))
        }
        return folder.path
    }

    private func value(after flag: String, in arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: flag), index + 1 < arguments.count else { return nil }
        return arguments[index + 1]
    }

    // MARK: - Naming

    func testHintsNameTheThreeQwen4Families() {
        for hint in ["qwen4_moe", "qwen4_moe_text", "qwen4-moe", "Qwen4MoEForConditionalGeneration",
                     "Qwen/Qwen4-35B-A3B", "qwen4-35b", "mtplx-qwen4-35b-a3b-optimized-speed",
                     "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16"] {
            XCTAssertEqual(Qwen4Family.family(forHint: hint), "qwen4_moe", hint)
        }
        for hint in ["qwen4", "qwen4_text", "Qwen/Qwen4-27B", "qwen-4-9b", "  QWEN4  "] {
            XCTAssertEqual(Qwen4Family.family(forHint: hint), "qwen4", hint)
        }
        for hint in ["qwen4_exp", "qwen4-exp", "qwen4_exp_text", "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
                     "flash_next", "flashnext"] {
            XCTAssertEqual(Qwen4Family.family(forHint: hint), "qwen4_exp", hint)
        }
        // A "4B" parameter count after an older version is not the generation.
        for hint in ["", "Qwen/Qwen3.5-4B", "qwen35-4b-optimized-speed", "Qwen3.6-35B-A3B", "Qwen3.8-27B",
                     "gemma-4", "inkling-2-mini"] {
            XCTAssertNil(Qwen4Family.family(forHint: hint), hint)
        }
        XCTAssertTrue(Qwen4Family.isReleased("qwen4"))
        XCTAssertTrue(Qwen4Family.isReleased("qwen4_moe"))
        XCTAssertFalse(Qwen4Family.isReleased("qwen4_exp"))
        XCTAssertFalse(Qwen4Family.isReleased("qwen3_6"))
        XCTAssertFalse(Qwen4Family.isReleased(nil))
        XCTAssertTrue(Qwen4Family.isQwen4Generation("qwen4_exp"))
    }

    func testEveryQwen4_35BNameResolvesToTheMoEFamilyNeverQwen36OrUnknown() {
        let names = Self.repos + [
            "/Users/example/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed",
            "/Users/example/.mtplx/models/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
            "mtplx-qwen4-35b-a3b-optimized-quality",
            "Qwen/Qwen4-35B-A3B",
            "qwen4_moe",
            "qwen4-35b",
        ]
        for name in names {
            XCTAssertEqual(MTPLXModelOption.modelFamily(for: name), "qwen4_moe", name)
        }
        for name in ["qwen4", "Qwen/Qwen4-27B", "some-org/qwen4-9b-mlx"] {
            XCTAssertEqual(MTPLXModelOption.modelFamily(for: name), "qwen4", name)
        }
    }

    func testTheNeighbouringFamiliesKeepTheirOwnNames() {
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed"),
            "qwen3_6"
        )
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"),
            "qwen4_exp"
        )
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"),
            "qwen3_8"
        )
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed"),
            "qwen3_5"
        )
    }

    func testCheckpointArchitectureNeverCallsQwen4_35BTheQwen36MoE() {
        for repo in Self.repos {
            XCTAssertEqual(MTPLXModelOption.checkpointArchitecture(for: repo), "qwen4_moe", repo)
        }
        XCTAssertEqual(MTPLXModelOption.checkpointArchitecture(for: "Qwen/Qwen4-27B"), "qwen4")
        XCTAssertEqual(
            MTPLXModelOption.checkpointArchitecture(for: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed"),
            "qwen3_5_moe"
        )
        XCTAssertEqual(
            MTPLXModelOption.checkpointArchitecture(for: "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed"),
            "qwen4_exp"
        )
    }

    // MARK: - A pack on disk

    /// The released packs and Flash-Next share the `qwen4-next` architecture
    /// id. A renamed folder is told apart by what the artifact declares.
    func testARenamedPackFollowsItsDeclaredFamilyNotTheSharedArchitectureID() throws {
        let declared = try pack(
            named: "my-coding-model",
            runtime: [
                "arch_id": "qwen4-next",
                "model_family": "qwen4_moe",
                "public_model_id": "mtplx-qwen4-35b-a3b-optimized-speed",
                "base_trunk": "Qwen/Qwen4-35B-A3B",
            ],
            config: ["model_type": "qwen4_moe"]
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: declared), "qwen4_moe")

        // No declared family at all: the checkpoint's model_type decides.
        let moeByConfig = try pack(
            named: "plain-moe",
            runtime: ["arch_id": "qwen4-next"],
            config: ["model_type": "qwen4_moe"]
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: moeByConfig), "qwen4_moe")

        let denseByConfig = try pack(
            named: "plain-dense",
            runtime: ["arch_id": "qwen4-next"],
            config: ["model_type": "qwen4"]
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: denseByConfig), "qwen4")

        let textOnly = try pack(named: "plain-text", config: ["model_type": "qwen4_moe_text"])
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: textOnly), "qwen4_moe")

        // Flash-Next keeps the family the architecture id always gave it.
        let flashNext = try pack(
            named: "plain-preview",
            runtime: ["arch_id": "qwen4-next"],
            config: ["model_type": "qwen4_exp"]
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: flashNext), "qwen4_exp")
        let archOnly = try pack(named: "arch-only", runtime: ["arch_id": "qwen4-next"])
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: archOnly), "qwen4_exp")
    }

    func testSymlinkedAndResolvedBareOptSpeedAndRenamedFoldersResolveToQwen4Moe() throws {
        let bareTarget = try pack(
            named: "Bare-v6-QAD-3dn8-BF16",
            runtime: [
                "arch_id": "qwen4-next",
                "model_family": "qwen4_moe",
                "base_trunk": "Qwen/Qwen4-35B-A3B",
                "forge_provenance": ["source_repo": "Qwen/Qwen4-35B-A3B"],
            ],
            config: ["model_type": "qwen4_moe"]
        )
        let bareSymlink = scratch.appendingPathComponent("Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
        try FileManager.default.createSymbolicLink(atPath: bareSymlink.path, withDestinationPath: bareTarget)

        let optTarget = try pack(
            named: "Opt-Speed-v6-GPTQ-BF16",
            runtime: [
                "arch_id": "qwen4-next",
                "model_family": "qwen4_moe",
                "base_trunk": "Qwen/Qwen4-35B-A3B",
            ],
            config: ["model_type": "qwen4_moe"]
        )
        let optSymlink = scratch.appendingPathComponent("Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed")
        try FileManager.default.createSymbolicLink(atPath: optSymlink.path, withDestinationPath: optTarget)

        let qualityTarget = try pack(
            named: "Optimized-Quality",
            runtime: [
                "arch_id": "qwen4-next",
                "model_family": "qwen4_moe",
            ],
            config: ["model_type": "qwen4_moe"]
        )
        let nestedConfigOnly = try pack(
            named: "my-custom-bare-v6",
            config: ["text_config": ["model_type": "qwen4_moe_text"]]
        )
        let renamedFlashNext = try pack(
            named: "my-custom-preview",
            config: ["model_type": "qwen4_exp"]
        )

        for path in [bareTarget, bareSymlink.path, optTarget, optSymlink.path, qualityTarget, nestedConfigOnly] {
            XCTAssertEqual(MTPLXModelOption.modelFamily(for: path), "qwen4_moe", path)
        }
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: renamedFlashNext), "qwen4_exp")
    }

    // MARK: - Catalog

    func testTheCatalogCarriesTheTrioAndItsFP16Siblings() throws {
        for pack in ["bare-speed", "optimized-speed", "optimized-quality"] {
            let modern = try XCTUnwrap(
                MTPLXModelOption.officialCatalog.first { $0.id == "qwen4-35b-a3b-\(pack)" }, pack
            )
            let legacy = try XCTUnwrap(
                MTPLXModelOption.officialCatalog.first { $0.id == "qwen4-35b-a3b-\(pack)-fp16" }, pack
            )
            XCTAssertEqual(modern.recommendedFor, [.modernApple], pack)
            XCTAssertEqual(legacy.recommendedFor, [.legacyApple], pack)
            XCTAssertEqual(legacy.hfModelID, modern.hfModelID + "-FP16", pack)
            XCTAssertEqual(legacy.displayName, modern.displayName + " FP16", pack)
            XCTAssertEqual(legacy.peakMemoryGiB, modern.peakMemoryGiB, pack)
            for row in [modern, legacy] {
                XCTAssertTrue(row.hfModelID.hasPrefix("Youssofal/Qwen4-35B-A3B-MTPLX-"), row.id)
                XCTAssertTrue(row.displayName.hasPrefix("Qwen 4 35B-A3B "), row.id)
                XCTAssertEqual(row.modelFamily, "qwen4_moe", row.id)
                XCTAssertEqual(MTPLXModelOption.checkpointArchitecture(for: row.hfModelID), "qwen4_moe", row.id)
                XCTAssertEqual(row.aliases.first, "mtplx-\(row.id)", row.id)
                XCTAssertGreaterThan(row.sizeBytes, 30_000_000_000, row.id)
                XCTAssertGreaterThanOrEqual(row.peakMemoryGiB, 32, row.id)
                XCTAssertFalse(row.arOnly, row.id)
                XCTAssertTrue(
                    row.localCandidates.contains("~/.mtplx/models/Youssofal--" + row.hfModelID.dropFirst("Youssofal/".count)),
                    row.id
                )
            }
        }
        let ids = MTPLXModelOption.officialCatalog.map(\.id)
        XCTAssertEqual(Set(ids).count, ids.count, "catalog ids must stay unique")
    }

    func testEachRepoAndDownloadFolderMatchesItsOwnRowOnly() throws {
        for repo in Self.repos {
            let name = String(repo.dropFirst("Youssofal/".count))
            let expectedID = "qwen4-35b-a3b-" + name
                .dropFirst("Qwen4-35B-A3B-MTPLX-".count)
                .lowercased()
            for reference in [
                repo,
                "/Users/example/.mtplx/models/\(name)",
                "/Users/example/.mtplx/models/Youssofal--\(name)",
                "mtplx-\(expectedID)",
            ] {
                let option = try XCTUnwrap(MTPLXModelOption.option(matching: reference), reference)
                XCTAssertEqual(option.id, expectedID, reference)
                XCTAssertTrue(MTPLXModelOption.representsOfficialCatalogPack(repo), repo)
            }
        }
    }

    /// The served id is the pack's own (`served_model_id` in its
    /// mtplx_runtime.json), not the Qwen 3.6 27B id the generic "qwen" +
    /// "optimized-speed" rule used to hand every client config.
    func testClientsAreGivenThePacksOwnServedModelID() {
        for repo in Self.repos {
            let name = String(repo.dropFirst("Youssofal/".count))
            let expected = "mtplx-qwen4-35b-a3b-" + name
                .dropFirst("Qwen4-35B-A3B-MTPLX-".count)
                .lowercased()
            XCTAssertEqual(OpenCodeIntegration.modelID(for: repo), expected, repo)
            XCTAssertEqual(
                OpenCodeIntegration.modelID(for: "/Users/example/.mtplx/models/\(name)"), expected, repo
            )
            XCTAssertEqual(PiIntegration.modelID(for: repo), expected, repo)
        }
        // A Qwen 4 pack the catalog does not list keeps its own name.
        XCTAssertEqual(
            OpenCodeIntegration.modelID(for: "/models/Qwen4-27B-Community-Optimized-Speed"),
            "qwen4-27b-community-optimized-speed"
        )
        // The 3.6 27B rule still answers for the model it was written for.
        XCTAssertEqual(
            OpenCodeIntegration.modelID(for: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed"),
            "mtplx-qwen36-27b-optimized-speed"
        )
    }

    // MARK: - Launch command

    /// OpenCode and Hermes pre-fill the 3.6-era coding sampler (0.6) and Pi
    /// its top-p/top-k. None of it may reach a Qwen 4 daemon: an explicit
    /// flag replaces the family's own 1.0 / 0.95 / 20.
    func testNoTargetPinsA36EraSamplerOnQwen4() throws {
        let builder = MTPLXCommandBuilder(environment: [:])
        for model in [
            "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
            "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
            "/Users/example/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality",
            "Qwen/Qwen4-27B",
        ] {
            for target in LaunchTarget.allCases {
                let command = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(
                        executablePath: "/usr/bin/env",
                        model: model,
                        profile: "auto"
                    ),
                    target: target,
                    launchID: "qwen4-\(target.rawValue)"
                )
                let label = "\(model) / \(target.rawValue)"
                for flag in ["--temperature", "--top-p", "--top-k",
                             "--draft-temperature", "--draft-top-p", "--draft-top-k"] {
                    XCTAssertFalse(command.arguments.contains(flag), "\(flag) on \(label)")
                }
                // The engine picks the Qwen 4 codec and its default effort by
                // family; the app names neither, and never Flash-Next's pins.
                XCTAssertFalse(command.arguments.contains("--reasoning-parser"), label)
                XCTAssertFalse(command.arguments.contains("--reasoning-effort"), label)
                XCTAssertFalse(command.arguments.contains("--profile"), label)
                // The 3.6 35B-A3B contract (depth 1, target_prefix) is another model's.
                XCTAssertFalse(command.arguments.contains("--verify-strategy"), label)
                XCTAssertNotEqual(value(after: "--depth", in: command.arguments), "1", label)
            }
        }
    }

    /// The custom-model lane strips the coding-agent tool and template
    /// defaults. Qwen 4 is not on it: its coding targets launch with the same
    /// block `mtplx start <client>` exports.
    func testCodingTargetsKeepTheirToolTemplateAndAgentEnvironment() throws {
        let builder = MTPLXCommandBuilder(environment: [:])
        let model = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        for target in [LaunchTarget.pi, .openCode, .hermes] {
            let qwen4 = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: "/usr/bin/env", model: model, profile: "auto"),
                target: target,
                launchID: "t"
            )
            XCTAssertEqual(value(after: "--tool-prompt-mode", in: qwen4.arguments), "hybrid", target.rawValue)
            XCTAssertNil(
                value(after: "--chat-template-profile", in: qwen4.arguments), target.rawValue
            )
            XCTAssertEqual(qwen4.environment["MTPLX_TOOL_PROMPT_MODE"], "hybrid", target.rawValue)
            XCTAssertEqual(qwen4.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], "local_qwen36", target.rawValue)
            XCTAssertEqual(qwen4.environment["MTPLX_SESSION_BLOCK_PREFIX_RESTORE"], "1", target.rawValue)
            XCTAssertEqual(value(after: "--reasoning", in: qwen4.arguments), "auto", target.rawValue)

            // The same environment the dense Qwen 3.8 launch carries.
            let qwen38 = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: "/usr/bin/env",
                    model: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
                    profile: "auto"
                ),
                target: target,
                launchID: "t"
            )
            XCTAssertEqual(qwen4.environment, qwen38.environment, target.rawValue)
        }
        for target in [LaunchTarget.claudeCode, .codex, .deepseekHarness] {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: "/usr/bin/env", model: model, profile: "auto"),
                target: target,
                launchID: "t"
            )
            XCTAssertEqual(command.environment["MTPLX_TOOL_PROMPT_MODE"], "hybrid", target.rawValue)
            XCTAssertEqual(command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], "local_qwen36", target.rawValue)
        }
    }

    /// The whole Qwen 4 generation launches at its fixed depth: no target
    /// preset names an adaptive policy for it (3.0). Pi and Hermes keep
    /// their expected-value policy on the Qwen 3.x models, and an explicit
    /// choice under Advanced Settings still reaches a Qwen 4 launch.
    func testNoTargetPresetNamesAnAdaptivePolicyForTheQwen4Generation() throws {
        let builder = MTPLXCommandBuilder(environment: [:])
        func policy(_ model: String, _ target: LaunchTarget) throws -> String? {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: "/usr/bin/env", model: model, profile: "auto"),
                target: target,
                launchID: "t"
            )
            return value(after: "--adaptive-policy", in: command.arguments)
        }
        for target in [LaunchTarget.pi, .hermes] {
            for model in [
                "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
                "Youssofal/Qwen4-27B-MTPLX-Optimized-Speed",
                "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            ] {
                XCTAssertNil(try policy(model, target), "\(target.rawValue) / \(model)")
            }
            XCTAssertEqual(
                try policy("Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed", target),
                "expected_value",
                target.rawValue
            )
        }

        var chosen = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
        )
        chosen.setAdaptiveDepthOverride(true)
        let command = try builder.buildServeCommand(configuration: chosen, target: .pi, launchID: "t")
        XCTAssertEqual(value(after: "--adaptive-policy", in: command.arguments), "expected_value")
    }

    /// A sampler the user set in Settings for this family still rides on the
    /// chat lane, as for every family.
    func testASamplerSetInSettingsStillReachesTheChatLane() throws {
        let builder = MTPLXCommandBuilder(environment: [:])
        var configuration = MTPLXAppConfiguration(
            executablePath: "/usr/bin/env",
            model: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
            profile: "auto"
        )
        configuration.temperature = 0.3
        configuration.liveSettingsModelFamily = "qwen4_moe"
        let chat = try builder.buildServeCommand(configuration: configuration, target: .chat, launchID: "t")
        XCTAssertEqual(value(after: "--temperature", in: chat.arguments), "0.3")
        let openCode = try builder.buildServeCommand(configuration: configuration, target: .openCode, launchID: "t")
        XCTAssertFalse(openCode.arguments.contains("--temperature"))
    }

    // MARK: - Reasoning

    func testOpenCodeEffortLadderIsQwen4sOwnAndFlashNextKeepsItsTriple() {
        for model in ["mtplx-qwen4-35b-a3b-optimized-speed", "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
                      "Qwen/Qwen4-27B"] {
            XCTAssertEqual(
                OpenCodeIntegration.reasoningEffortLevels(forModelID: model), ["xhigh", "high", "low", "off"], model
            )
            XCTAssertEqual(OpenCodeIntegration.reasoningEffort(forModelID: model), "high", model)
            XCTAssertEqual(
                OpenCodeIntegration.resolvedReasoningEffort(forModelID: model, configuredEffort: nil), "high", model
            )
            XCTAssertEqual(
                OpenCodeIntegration.resolvedReasoningEffort(forModelID: model, configuredEffort: "xhigh"),
                "xhigh",
                model
            )
        }
        for model in ["mtplx-flash-next-optimized-speed", "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
                      "qwen4_exp"] {
            XCTAssertEqual(
                OpenCodeIntegration.reasoningEffortLevels(forModelID: model), ["xhigh", "medium", "low"], model
            )
            XCTAssertEqual(OpenCodeIntegration.reasoningEffort(forModelID: model), "medium", model)
        }
        XCTAssertEqual(
            OpenCodeIntegration.reasoningEffortLevels(forModelID: "mtplx-qwen38-27b-optimized-speed"),
            ["xhigh", "medium", "low"]
        )
        XCTAssertEqual(Qwen4Family.releasedDefaultEffort, "high")
        XCTAssertFalse(Qwen4Family.releasedEffortLevels.contains("medium"))
        XCTAssertEqual(Qwen4Family.flashNextDefaultEffort, "xhigh")
    }

    func testTheFamilySamplerIsTheOfficialTriple() {
        XCTAssertEqual(Qwen4Family.temperature, 1.0)
        XCTAssertEqual(Qwen4Family.topP, 0.95)
        XCTAssertEqual(Qwen4Family.topK, 20)
    }

    func testChatLeavesThinkingToTheTemplateForEveryQwen4Family() {
        for family in ["qwen4", "qwen4_moe", "qwen4_exp"] {
            // "auto": no enable_thinking is forced either way.
            XCTAssertNil(
                ChatReasoningPolicy.enableThinking(explicitMode: nil, modelFamily: family), family
            )
            XCTAssertNil(
                ChatReasoningPolicy.enableThinking(explicitMode: "auto", modelFamily: family), family
            )
            XCTAssertEqual(
                ChatReasoningPolicy.enableThinking(explicitMode: "off", modelFamily: family), false, family
            )
            XCTAssertEqual(
                ChatReasoningPolicy.enableThinking(explicitMode: "on", modelFamily: family), true, family
            )
            // A launch default of "off" still decides when nothing else does.
            XCTAssertEqual(
                ChatReasoningPolicy.enableThinking(explicitMode: nil, modelFamily: family, fallbackMode: "off"),
                false,
                family
            )
        }
    }

    // MARK: - Settings scope

    func testQwen4OwnsItsLiveSettingsScope() {
        XCTAssertEqual(
            MTPLXModelOption.liveSettingsModelFamily(for: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"),
            "qwen4_moe"
        )
        // A sampler saved for the 3.6 family never carries into Qwen 4.
        XCTAssertFalse(MTPLXModelOption.settingsFamiliesCompatible(stored: "qwen3_6", current: "qwen4_moe"))
        XCTAssertFalse(MTPLXModelOption.settingsFamiliesCompatible(stored: "qwen4_exp", current: "qwen4_moe"))
        XCTAssertTrue(MTPLXModelOption.settingsFamiliesCompatible(stored: "qwen4_moe", current: "qwen4_moe"))
        XCTAssertTrue(MTPLXModelOption.settingsFamiliesCompatible(stored: "qwen4", current: "qwen4_moe"))
        XCTAssertTrue(MTPLXModelOption.settingsFamiliesCompatible(stored: "qwen4_moe", current: "qwen4"))
    }

    func testStepSubstringInUserHomePathDoesNotHijackModelFamily() throws {
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "/Users/stephen/.mtplx/models/Inkling-2-Mini-MTPLX-Bare-Speed"),
            "inkling2"
        )
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "/Users/stephen/.mtplx/models/DeepSeek-V3"),
            "deepseek"
        )
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "/Users/stephen/.mtplx/models/Laguna-S-2.1"),
            "laguna"
        )
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "/Users/stephen/.mtplx/models/GLM-4.7"),
            "glm"
        )
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "/Users/stephen/.mtplx/models/Custom-Local-Model"),
            "unknown"
        )
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "stepfun-ai/Step-3.5-Flash"),
            "step"
        )
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "Youssofal/Step-3.7-MTPLX"),
            "step"
        )

        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-stephen-\(UUID().uuidString)")
        let modelDir = root.appendingPathComponent("stephen/my-qwen4-pack", isDirectory: true)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try JSONSerialization.data(withJSONObject: [
            "base_trunk": "/Users/stephen/models/Qwen4-35B-A3B",
        ]).write(to: modelDir.appendingPathComponent("mtplx_runtime.json"))
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: modelDir.path), "qwen4_moe")
    }
}
