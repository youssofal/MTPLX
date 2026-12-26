import Foundation
import XCTest

@testable import MTPLXAppCore

/// The launch contract behind Settings > Model.
///
/// A launch from the app must read exactly like `mtplx serve` typed by
/// hand: the engine's own defaults in Simple mode, the Advanced overrides
/// only in Advanced mode, the documented flags and no private environment
/// variables, and the same sampler from every one of the seven Start
/// targets.
final class ModelControlsLaunchTests: XCTestCase {
    private static let harnesses: [LaunchTarget] = [
        .chat, .pi, .openCode, .hermes, .claudeCode, .codex, .deepseekHarness,
    ]

    private static let qwen4MoE = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    private static let qwen4Dense = "Youssofal/Qwen4-27B-MTPLX-Optimized-Speed"
    private static let flashNext = "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"
    private static let qwen38 = "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
    private static let bonsai = "Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed"

    private func makeExecutable() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-model-controls-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("mtplx")
        try "#!/bin/sh\nexit 0\n".write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return url
    }

    private func builder(_ fake: URL, macGiB: UInt64? = nil) -> MTPLXCommandBuilder {
        var env = ["PATH": fake.deletingLastPathComponent().path]
        if let macGiB {
            env["MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES"] = String(macGiB * 1_073_741_824)
        }
        return MTPLXCommandBuilder(environment: env)
    }

    private func value(_ flag: String, in arguments: [String]) -> String? {
        MTPLXCommandBuilder.flagValue(flag, in: arguments)
    }

    // MARK: Families

    func testTheTestModelsResolveToTheFamiliesTheyStandFor() {
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: Self.qwen4MoE), Qwen4Family.moe)
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: Self.qwen4Dense), Qwen4Family.dense)
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: Self.flashNext), Qwen4Family.flashNext)
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: Self.qwen38), "qwen3_8")
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: Self.bonsai), "qwen3_8")
    }

    // MARK: Simple mode is the engine's own defaults

    /// A bare default launch names none of the model-control flags and
    /// carries no private lane variable, on every harness and family.
    func testADefaultLaunchSendsNoModelControlFlagAndNoPrivateLaneVariable() throws {
        let fake = try makeExecutable()
        let builder = builder(fake)
        let controlFlags = [
            "--s-mode", "--overdrive", "--speculation", "--attention-quant", "--kv-quant",
            "--ngram-table", "--ngram-prewarm", "--precision", "--profile",
        ]
        // Variables that would move a default launch onto another lane.
        let laneVariables = [
            "MTPLX_VLLM_METAL_PAGED_KV_QUANT", "MTPLX_BLOCK_DRAFTER", "MTPLX_QWEN4_HC_VERIFY_Q4",
            "MTPLX_SMODE", "MTPLX_S_MODE", "MTPLX_COMPUTE_MODE", "MTPLX_SPECULATION",
            "MTPLX_ATTENTION_QUANT", "MTPLX_NGRAM_TABLE", "MTPLX_NGRAM_PREWARM",
            MTPLXOverdriveMode.environmentKey,
        ]
        for model in [Self.qwen4MoE, Self.qwen4Dense, Self.flashNext, Self.qwen38, Self.bonsai] {
            for target in Self.harnesses {
                let command = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(executablePath: fake.path, model: model),
                    target: target,
                    launchID: "default"
                )
                let cell = "\(target.rawValue) / \(model)"
                for flag in controlFlags {
                    XCTAssertFalse(
                        command.arguments.contains { $0 == flag || $0.hasPrefix(flag + "=") },
                        "\(flag) on a default launch: \(cell)"
                    )
                }
                for variable in laneVariables {
                    XCTAssertNil(command.environment[variable], "\(variable) on a default launch: \(cell)")
                }
            }
        }
    }

    /// Every stored override is kept in the file and none is sent while the
    /// page is in Simple mode.
    func testStoredOverridesAreNotSentInSimpleMode() throws {
        let fake = try makeExecutable()
        var configuration = MTPLXAppConfiguration(
            executablePath: fake.path,
            model: Self.qwen4MoE,
            profile: "sustained",
            adaptiveDepth: true,
            pagedKVQuantization: "q8",
            modelControlsMode: "simple",
            speculationMode: "block-drafter",
            attentionQuant: "hc-q4",
            ngramPrewarm: "all",
            draftDepth: 2
        )
        XCTAssertEqual(configuration.advancedOverrideCount, 7)
        XCTAssertFalse(configuration.advancedControlsActive)
        let simple = try builder(fake).buildServeCommand(configuration: configuration, target: .pi)
        for flag in ["--speculation", "--attention-quant", "--kv-quant", "--ngram-prewarm", "--profile",
                     "--adaptive-policy"] {
            XCTAssertFalse(simple.arguments.contains(flag), "\(flag) in Simple mode")
        }

        // The same file in Advanced mode sends each one.
        configuration.setModelControlsMode(.advanced)
        let advanced = try builder(fake).buildServeCommand(configuration: configuration, target: .pi)
        XCTAssertEqual(value("--speculation", in: advanced.arguments), "block-drafter")
        XCTAssertEqual(value("--attention-quant", in: advanced.arguments), "hc-q4")
        XCTAssertEqual(value("--ngram-prewarm", in: advanced.arguments), "all")
        XCTAssertEqual(value("--profile", in: advanced.arguments), "sustained")
        XCTAssertEqual(value("--depth", in: advanced.arguments), "2")
        XCTAssertEqual(value("--adaptive-policy", in: advanced.arguments), "expected_value")
        // Qwen 4 has no quantized KV lane, so that override has nothing to send.
        XCTAssertFalse(advanced.arguments.contains("--kv-quant"))

        // Reset puts every override back on the engine's choice.
        configuration.resetAdvancedOverrides()
        XCTAssertEqual(configuration.advancedOverrideCount, 0)
        let reset = try builder(fake).buildServeCommand(configuration: configuration, target: .pi)
        for flag in ["--speculation", "--attention-quant", "--ngram-prewarm", "--profile", "--adaptive-policy"] {
            XCTAssertFalse(reset.arguments.contains(flag), "\(flag) after reset")
        }
    }

    /// The overrides a model does not have are never sent for it.
    func testAnOverrideIsSentOnlyToAModelThatHasTheChoice() throws {
        let fake = try makeExecutable()
        let onQwen38 = try builder(fake).buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: Self.qwen38,
                pagedKVQuantization: "q8",
                modelControlsMode: "advanced",
                attentionQuant: "hc-q8",
                ngramTableMode: "ssd",
                ngramPrewarm: "all"
            ),
            target: .chat
        )
        XCTAssertEqual(value("--kv-quant", in: onQwen38.arguments), "q8")
        XCTAssertFalse(onQwen38.arguments.contains("--attention-quant"), "attention width is a Qwen 4 choice")
        XCTAssertFalse(onQwen38.arguments.contains("--ngram-table"), "Qwen 3.8 has no n-gram table")
        XCTAssertFalse(onQwen38.arguments.contains("--ngram-prewarm"))
    }

    // MARK: N-Gram Table

    /// The table's placement sits at the top of the page for everyone, so
    /// it is sent in Simple mode too. Storage (`ssd`) is the engine's default
    /// and sends nothing.
    func testNgramTableIsSentInBothModesOnTheModelThatHasOne() throws {
        let fake = try makeExecutable()
        for (stored, expected) in [("ssd", String?.none), ("storage", nil), ("auto", "auto"),
                                   ("gpu", "gpu"), ("ram", "gpu"), ("nonsense", nil)] {
            for mode in ["simple", "advanced"] {
                let command = try builder(fake, macGiB: 128).buildServeCommand(
                    configuration: MTPLXAppConfiguration(
                        executablePath: fake.path,
                        model: Self.qwen4MoE,
                        modelControlsMode: mode,
                        ngramTableMode: stored
                    ),
                    target: .pi
                )
                XCTAssertEqual(value("--ngram-table", in: command.arguments), expected, "\(stored) in \(mode)")
            }
        }
        for family in [Qwen4Family.moe, Qwen4Family.flashNext] {
            XCTAssertTrue(MTPLXNgramTableMode.isOffered(forFamily: family), family)
        }
        for (stored, expected) in [("ssd", String?.none), ("auto", "auto"), ("gpu", "gpu"), ("ram", "gpu")] {
            for mode in ["simple", "advanced"] {
                let command = try builder(fake, macGiB: 256).buildServeCommand(
                    configuration: MTPLXAppConfiguration(
                        executablePath: fake.path,
                        model: Self.flashNext,
                        modelControlsMode: mode,
                        ngramTableMode: stored
                    ),
                    target: .pi
                )
                XCTAssertEqual(value("--ngram-table", in: command.arguments), expected, "flashNext \(stored) in \(mode)")
            }
        }
        for family in [Qwen4Family.dense, "qwen3_8", "gemma4", "inkling2"] {
            XCTAssertFalse(MTPLXNgramTableMode.isOffered(forFamily: family), family)
            XCTAssertEqual(
                MTPLXAppConfiguration(ngramTableMode: "gpu").effectiveNgramTableMode(modelFamily: family),
                .ssd,
                family
            )
        }
        XCTAssertEqual(MTPLXNgramTableMode.allCases.map(\.title), ["Auto", "RAM", "Storage"])
    }

    func testNgramTableMemoryHintMatchesThePacksOnA36GBMac() throws {
        XCTAssertEqual(NgramTableMemoryHint.tableGigabytes, 12.80, accuracy: 1e-9)
        // Bare Speed: 35.3 GB on disk, of which the table is 12.80 GB.
        let hint = try XCTUnwrap(NgramTableMemoryHint(packBytes: 35_300_000_000, macBytes: 36 * 1_073_741_824))
        XCTAssertEqual(hint.streamedGigabytes, 23, "streamed from storage")
        XCTAssertEqual(hint.pinnedGigabytes, 36, "pinned in RAM")
        XCTAssertTrue(hint.pinnedIsTight, "a 36 GB Mac cannot pin a 36 GB pack and still hold a conversation")
        // A pack smaller than the table is not a pack with a table.
        XCTAssertNil(NgramTableMemoryHint(packBytes: 9_000_000_000, macBytes: 36 * 1_073_741_824))
        // Flash-Next Opt-Speed: 115.06 GB on disk, of which the table is 32.00 GB.
        XCTAssertEqual(NgramTableMemoryHint.tableGigabytes(forFamily: Qwen4Family.flashNext), 32.00, accuracy: 1e-9)
        let fnHint = try XCTUnwrap(NgramTableMemoryHint(
            packBytes: 115_061_256_248,
            macBytes: 256 * 1_073_741_824,
            tableGigabytes: NgramTableMemoryHint.tableGigabytes(forFamily: Qwen4Family.flashNext)
        ))
        XCTAssertEqual(fnHint.streamedGigabytes, 84, "streamed from storage")
        XCTAssertEqual(fnHint.pinnedGigabytes, 116, "pinned in RAM")
        XCTAssertFalse(fnHint.pinnedIsTight, "a 256 GB Mac has room to pin Flash-Next in RAM")
    }

    /// App-wide RAM (`gpu`) pins only when pack + scaled headroom (8..16 GiB)
    /// fit inside the 75% Metal working set; otherwise launch degrades to
    /// `auto` and `pinnedIsTight` warns before load.
    func testNgramTableOOMGuardAcrossMacMemoryTiers() throws {
        let fake = try makeExecutable()
        let gib: Int64 = 1_073_741_824
        let qwen4Packs: [(String, Int64)] = [
            ("Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed", 35_721_227_803),
            ("Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed", 38_316_662_762),
            ("Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality", 52_224_670_870),
        ]
        let flashNextPacks: [(String, Int64)] = [
            ("Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed", 106_336_815_505),
            ("Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed", 115_061_256_248),
            ("Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality", 169_958_536_896),
        ]

        // Qwen4-35B fits pinned across all 96/128/256/512 GB Macs.
        for macGiB: UInt64 in [96, 128, 256, 512] {
            for (model, bytes) in qwen4Packs {
                let hint = try XCTUnwrap(NgramTableMemoryHint(
                    packBytes: bytes,
                    macBytes: Int64(macGiB) * gib,
                    tableGigabytes: NgramTableMemoryHint.tableGigabytes(forFamily: Qwen4Family.moe)
                ))
                XCTAssertFalse(hint.pinnedIsTight, "\(model) on \(macGiB) GB")
                let cmd = try builder(fake, macGiB: macGiB).buildServeCommand(
                    configuration: MTPLXAppConfiguration(
                        executablePath: fake.path,
                        model: model,
                        ngramTableMode: "gpu"
                    ),
                    target: .pi
                )
                XCTAssertEqual(value("--ngram-table", in: cmd.arguments), "gpu", "\(model) on \(macGiB) GB")
            }
        }

        // Flash-Next 125B (32 GB table): tight on 96/128 GB (downgrades to auto),
        // safe to pin on 256/512 GB Macs (e.g. M5 Ultra).
        for (macGiB, expectTight, expectFlag) in [
            (UInt64(96), true, "auto"),
            (UInt64(128), true, "auto"),
            (UInt64(256), false, "gpu"),
            (UInt64(512), false, "gpu"),
        ] {
            for (model, bytes) in flashNextPacks {
                let hint = try XCTUnwrap(NgramTableMemoryHint(
                    packBytes: bytes,
                    macBytes: Int64(macGiB) * gib,
                    tableGigabytes: NgramTableMemoryHint.tableGigabytes(forFamily: Qwen4Family.flashNext)
                ))
                XCTAssertEqual(hint.pinnedIsTight, expectTight, "\(model) on \(macGiB) GB")
                for stored in ["gpu", "ram"] {
                    let cmd = try builder(fake, macGiB: macGiB).buildServeCommand(
                        configuration: MTPLXAppConfiguration(
                            executablePath: fake.path,
                            model: model,
                            ngramTableMode: stored
                        ),
                        target: .pi
                    )
                    XCTAssertEqual(
                        value("--ngram-table", in: cmd.arguments),
                        expectFlag,
                        "\(model) \(stored) on \(macGiB) GB"
                    )
                }
            }
        }

        // Unlisted local Flash-Next path defers RAM choice to engine auto admission.
        let unlisted = try builder(fake, macGiB: 128).buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Volumes/models/custom-qwen3.8-flash-next",
                ngramTableMode: "gpu"
            ),
            target: .pi
        )
        XCTAssertEqual(value("--ngram-table", in: unlisted.arguments), "auto")
    }

    // MARK: Adaptive depth policy

    /// The Qwen 4 generation launches with no adaptive policy from every
    /// harness; `expected_value` is sent only when the user asks for it.
    func testQwen4FamiliesGetNoAdaptivePolicyByDefaultOnAnyHarness() throws {
        let fake = try makeExecutable()
        for model in [Self.qwen4MoE, Self.qwen4Dense, Self.flashNext] {
            for target in Self.harnesses {
                let command = try builder(fake).buildServeCommand(
                    configuration: MTPLXAppConfiguration(executablePath: fake.path, model: model),
                    target: target,
                    launchID: "adaptive-default"
                )
                let cell = "\(target.rawValue) / \(model)"
                XCTAssertFalse(command.arguments.contains("--adaptive-policy"), cell)
                XCTAssertFalse(command.arguments.contains("expected_value"), cell)
            }
        }
    }

    func testAnExplicitAdaptiveDepthChoiceStillReachesAQwen4Launch() throws {
        let fake = try makeExecutable()
        var configuration = MTPLXAppConfiguration(executablePath: fake.path, model: Self.qwen4MoE)
        configuration.setAdaptiveDepthOverride(true)
        XCTAssertTrue(configuration.advancedControlsActive, "the popover's switch puts the page in Advanced mode")
        let on = try builder(fake).buildServeCommand(configuration: configuration, target: .pi)
        XCTAssertEqual(value("--adaptive-policy", in: on.arguments), "expected_value")

        configuration.setAdaptiveDepthOverride(false)
        let off = try builder(fake).buildServeCommand(configuration: configuration, target: .pi)
        XCTAssertNotEqual(value("--adaptive-policy", in: off.arguments), "expected_value")
    }

    /// `arguments` without the named flags and the value each one takes.
    private func dropping(_ flags: Set<String>, from arguments: [String]) -> [String] {
        var kept: [String] = []
        var index = arguments.startIndex
        while index < arguments.endIndex {
            if flags.contains(arguments[index]) {
                index += 2
            } else {
                kept.append(arguments[index])
                index += 1
            }
        }
        return kept
    }

    /// The popover's switch, thrown in Simple mode, changes the depth policy
    /// and nothing else. The overrides the file kept were not in force and
    /// do not come back with it: a Q4 KV cache saved in Advanced once ran
    /// at the next launch.
    func testTheDepthSwitchFromSimpleModeBringsNoStoredOverrideBackOn() throws {
        let fake = try makeExecutable()
        var configuration = MTPLXAppConfiguration(
            executablePath: fake.path,
            model: Self.qwen38,
            profile: "sustained",
            pagedKVQuantization: "q4",
            modelControlsMode: "advanced",
            speculationMode: "mtp",
            ngramPrewarm: "all",
            draftDepth: 2
        )
        configuration.setModelControlsMode(.simple)
        XCTAssertEqual(configuration.advancedOverrideCount, 5)
        let simple = try builder(fake).buildServeCommand(configuration: configuration, target: .pi)
        XCTAssertFalse(simple.arguments.contains("--kv-quant"))

        configuration.setAdaptiveDepthOverride(false)

        XCTAssertTrue(configuration.advancedControlsActive)
        XCTAssertEqual(configuration.adaptiveDepth, false)
        XCTAssertEqual(configuration.advancedOverrideCount, 1, "the depth switch is the only override")
        let next = try builder(fake).buildServeCommand(configuration: configuration, target: .pi)
        XCTAssertEqual(value("--adaptive-policy", in: next.arguments), "none")
        XCTAssertEqual(value("--kv-quant", in: next.arguments), "off", "never the stored q4")
        // The rest of the launch is the Simple launch, flag for flag.
        let depthPolicy: Set<String> = [
            "--adaptive-policy", "--adaptive-min-depth", "--adaptive-ev-base-depth",
            "--adaptive-ev-warmup-full-depth-cycles", "--adaptive-ev-exploration-interval", "--kv-quant",
        ]
        XCTAssertEqual(
            dropping(depthPolicy, from: next.arguments),
            dropping(depthPolicy, from: simple.arguments)
        )

        // Already in Advanced, the switch leaves a width picked there alone.
        configuration.pagedKVQuantization = "q8"
        configuration.setAdaptiveDepthOverride(true)
        XCTAssertEqual(configuration.pagedKVQuantization, "q8")
        let advanced = try builder(fake).buildServeCommand(configuration: configuration, target: .pi)
        XCTAssertEqual(value("--kv-quant", in: advanced.arguments), "q8")
        XCTAssertEqual(value("--adaptive-policy", in: advanced.arguments), "expected_value")
    }

    /// The generation mode is sent in both modes, so the switch leaves it
    /// where Simple had it: a stored Speculation Off stays handed back, and
    /// a baseline launch stays a baseline launch.
    func testTheDepthSwitchFromSimpleModeLeavesTheGenerationModeAlone() {
        var handedBack = MTPLXAppConfiguration(modelControlsMode: "advanced")
        handedBack.selectSpeculation(.off)
        handedBack.setModelControlsMode(.simple)
        handedBack.setAdaptiveDepthOverride(true)
        XCTAssertEqual(handedBack.generationMode, "mtp")
        XCTAssertTrue(handedBack.loadMTP)
        XCTAssertEqual(handedBack.speculationSelection, .auto, "the page reads what the launch sends")
        XCTAssertEqual(handedBack.effectiveSpeculationMode, .auto)

        var baseline = MTPLXAppConfiguration(generationMode: "ar", loadMTP: false, modelControlsMode: "simple")
        baseline.setAdaptiveDepthOverride(true)
        XCTAssertEqual(baseline.generationMode, "ar")
        XCTAssertFalse(baseline.loadMTP)
        XCTAssertEqual(baseline.speculationSelection, .off)
    }

    // MARK: KV cache width

    /// Off picked in Advanced is said outright. With the flag left out the
    /// engine reads `paged_kv_quantization` from the user's own config
    /// file, and a q4 there ran under a page that said Off.
    func testKVQuantOffIsStatedInAdvancedModeAndLeftToTheEngineInSimple() throws {
        let fake = try makeExecutable()
        for target in Self.harnesses {
            let advanced = try builder(fake).buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: fake.path,
                    model: Self.qwen38,
                    pagedKVQuantization: "off",
                    modelControlsMode: "advanced"
                ),
                target: target
            )
            XCTAssertEqual(value("--kv-quant", in: advanced.arguments), "off", target.rawValue)
            XCTAssertNil(advanced.environment["MTPLX_VLLM_METAL_PAGED_KV_QUANT"], target.rawValue)

            // Simple is the engine's own choice, the user's config file included.
            let simple = try builder(fake).buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: fake.path,
                    model: Self.qwen38,
                    pagedKVQuantization: "off",
                    modelControlsMode: "simple"
                ),
                target: target
            )
            XCTAssertFalse(simple.arguments.contains("--kv-quant"), target.rawValue)
        }
        // A model without the lane has nothing to state.
        for model in [Self.qwen4MoE, Self.qwen4Dense, Self.flashNext] {
            let command = try builder(fake).buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: fake.path,
                    model: model,
                    pagedKVQuantization: "off",
                    modelControlsMode: "advanced"
                ),
                target: .chat
            )
            XCTAssertFalse(command.arguments.contains("--kv-quant"), model)
        }
        XCTAssertNil(MTPLXAppConfiguration(modelControlsMode: "simple").effectiveKVQuant(modelFamily: "qwen3_8"))
        XCTAssertNil(MTPLXAppConfiguration(modelControlsMode: "advanced").effectiveKVQuant(modelFamily: "gemma4"))
        XCTAssertEqual(
            MTPLXAppConfiguration(modelControlsMode: "advanced").effectiveKVQuant(modelFamily: "qwen3_8"),
            "off"
        )
    }

    @MainActor
    func testStoppedNanoDialSavesOnlyTheModeBeforePlay() throws {
        let fake = try makeExecutable()
        let builder = builder(fake)
        let file = MTPLXSettingsStore(
            settingsURL: fake.deletingLastPathComponent().appendingPathComponent("settings.json"),
            modelFolderSharing: .off
        )
        var config = MTPLXAppConfiguration(
            executablePath: fake.path, model: "Youssofal--NemoChonk-Nano-95B-A7B-MTPLX-Bare-Speed"
        )
        config.liveSettingsModelFamily = "nemochonk"
        config.reasoningEffort = "xhigh"
        let backend = MTPLXBackendStore(configuration: config, settingsStore: file)
        let drafts = SettingsDraftStore(configuration: config)
        drafts.draft.port = 8123
        XCTAssertFalse(DaemonState.stopping.modelControlsRequireRestart)
        XCTAssertTrue(DaemonState.running.modelControlsRequireRestart)
        for mode in [MTPLXComputeMode.smodeStandard, .lossless] {
            XCTAssertTrue(drafts.saveComputeModeIfStopped(mode, backend: backend))
            XCTAssertEqual(try file.load().computeMode, mode.rawValue)
            XCTAssertEqual(backend.configuration.port, config.port)
            XCTAssertEqual(drafts.draft.port, 8123)
            XCTAssertEqual(drafts.mergedForSave(against: backend.configuration).computeMode, mode.rawValue)
            for target in LaunchTarget.allCases {
                let args = try builder.buildServeCommand(configuration: backend.configuration, target: target).arguments
                XCTAssertEqual(args.contains("--s-mode"), mode.isSMode, target.rawValue)
                XCTAssertFalse(args.contains("--speculation"), target.rawValue)
                XCTAssertEqual(value("--reasoning-effort", in: args), "xhigh", target.rawValue)
            }
        }
    }

    // MARK: Sampler

    func testNanoLeavesModelDefaultsToTheEngineOnEveryTarget() throws {
        let fake = try makeExecutable()
        let builder = builder(fake)
        var config = MTPLXAppConfiguration(
            executablePath: fake.path, model: "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Speed"
        )
        for target in LaunchTarget.allCases {
            let command = try builder.buildServeCommand(configuration: config, target: target)
            let args = command.arguments
            for flag in ["--unsafe-force-unverified", "--tool-prompt-mode", "--chat-template-profile", "--reasoning-parser",
                         "--temperature", "--top-p", "--top-k", "--min-p", "--draft-temperature",
                         "--draft-top-p", "--draft-top-k", "--depth", "--speculation"] {
                XCTAssertFalse(args.contains(flag), "\(flag) for \(target.rawValue)")
            }
            XCTAssertNil(command.environment["MTPLX_TOOL_PROMPT_MODE"], target.rawValue)
            XCTAssertNil(command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], target.rawValue)
            XCTAssertEqual(value("--scheduler-mode", in: args), target == .other ? "ar_batch" : "serial", target.rawValue)
            XCTAssertEqual(value("--ssd-session-cache", in: args), target == .benchmark ? "off" : "on", target.rawValue)
            XCTAssertEqual(MTPLXCommandBuilder.defaultSSDSessionCache(for: target), value("--ssd-session-cache", in: args), "the settings page says another default for \(target.rawValue)")
            XCTAssertNil(value("--adaptive-policy", in: args), target.rawValue)
        }

        config.setModelControlsMode(.advanced)
        config.draftDepth = 1
        config.selectSpeculation(.blockDrafter)
        let pinned = try builder.buildServeCommand(configuration: config, target: .openCode, hasOptionalDrafter: true)
        XCTAssertEqual(value("--depth", in: pinned.arguments), "1")
        XCTAssertEqual(value("--speculation", in: pinned.arguments), "block-drafter")
    }

    /// Qwen 4 and Qwen 3.8 sample at 1.0 / 0.95 / 20 from every harness.
    /// The value is either sent as exactly that or left to the engine,
    /// which owns the same triple; no harness preset may bring 0.6 or a
    /// top-p of 1.0 to these models.
    func testQwen4AndQwen38SampleAtOnePointZeroFromEveryHarness() throws {
        let fake = try makeExecutable()
        XCTAssertEqual(Qwen4Family.temperature, 1.0)
        XCTAssertEqual(Qwen4Family.topP, 0.95)
        XCTAssertEqual(Qwen4Family.topK, 20)
        for model in [Self.qwen4MoE, Self.qwen4Dense, Self.flashNext, Self.qwen38, Self.bonsai] {
            for target in Self.harnesses {
                let command = try builder(fake).buildServeCommand(
                    configuration: MTPLXAppConfiguration(executablePath: fake.path, model: model),
                    target: target,
                    launchID: "sampler"
                )
                let cell = "\(target.rawValue) / \(model)"
                for (flag, expected) in [
                    ("--temperature", 1.0), ("--draft-temperature", 1.0),
                    ("--top-p", 0.95), ("--draft-top-p", 0.95),
                    ("--top-k", 20.0), ("--draft-top-k", 20.0),
                ] {
                    guard let raw = value(flag, in: command.arguments) else { continue }
                    XCTAssertEqual(try XCTUnwrap(Double(raw), "\(flag) \(raw) for \(cell)"), expected, accuracy: 1e-9,
                                   "\(flag) for \(cell)")
                }
            }
        }
    }

    /// The dense Qwen 3.8 pack states its sampler outright, so a launch
    /// from any harness is readable in `ps`.
    func testQwen38StatesItsSamplerOnEveryHarness() throws {
        let fake = try makeExecutable()
        for target in Self.harnesses {
            let command = try builder(fake).buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: fake.path, model: Self.qwen38),
                target: target,
                launchID: "sampler-38"
            )
            XCTAssertEqual(value("--temperature", in: command.arguments).flatMap(Double.init), 1.0, target.rawValue)
            XCTAssertEqual(value("--top-p", in: command.arguments).flatMap(Double.init), 0.95, target.rawValue)
            XCTAssertEqual(value("--top-k", in: command.arguments).flatMap(Double.init), 20, target.rawValue)
        }
    }

    // MARK: Settings file

    func testAFileFromBeforeAdvancedSettingsKeepsTheOverridesItHad() throws {
        let decoder = JSONDecoder()
        // Nothing overridden: Simple.
        let plain = try decoder.decode(MTPLXAppConfiguration.self, from: Data(#"{"model":"/models/qwen"}"#.utf8))
        XCTAssertEqual(plain.modelControlsMode, "simple")
        XCTAssertEqual(plain.advancedOverrideCount, 0)

        // A picked profile was in force and stays in force.
        let tuned = try decoder.decode(
            MTPLXAppConfiguration.self,
            from: Data(#"{"profile":"turbo","adaptive_depth":false}"#.utf8)
        )
        XCTAssertEqual(tuned.modelControlsMode, "advanced")
        XCTAssertEqual(tuned.effectiveProfile, "turbo")
        XCTAssertEqual(tuned.effectiveAdaptiveDepth, false)

        // "Load MTP head" off is Speculation Off now.
        let baseline = try decoder.decode(MTPLXAppConfiguration.self, from: Data(#"{"load_mtp":false}"#.utf8))
        XCTAssertEqual(baseline.speculationSelection, .off)
        XCTAssertEqual(baseline.modelControlsMode, "advanced")

        // A file that states its mode is taken at its word.
        let stated = try decoder.decode(
            MTPLXAppConfiguration.self,
            from: Data(#"{"profile":"turbo","model_controls_mode":"simple"}"#.utf8)
        )
        XCTAssertEqual(stated.modelControlsMode, "simple")
        XCTAssertEqual(stated.profile, "turbo", "the stored override is kept")
        XCTAssertEqual(stated.effectiveProfile, "auto", "and not sent")
    }

    func testTheNewKeysRoundTripUnderTheirFrozenNames() throws {
        let configuration = MTPLXAppConfiguration(
            pagedKVQuantization: "q4",
            modelControlsMode: "advanced",
            speculationMode: "mtp",
            attentionQuant: "hc-q8",
            ngramTableMode: "ssd",
            ngramPrewarm: "off",
            draftDepth: 3
        )
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(configuration)) as? [String: Any]
        )
        XCTAssertEqual(object["model_controls_mode"] as? String, "advanced")
        XCTAssertEqual(object["speculation_mode"] as? String, "mtp")
        XCTAssertEqual(object["attention_quant"] as? String, "hc-q8")
        XCTAssertEqual(object["paged_kv_quantization"] as? String, "q4")
        XCTAssertEqual(object["ngram_table_mode"] as? String, "ssd")
        XCTAssertEqual(object["ngram_prewarm"] as? String, "off")
        XCTAssertEqual(object["draft_depth"] as? Int, 3)
        XCTAssertNil(object["precision"])

        let decoded = try JSONDecoder().decode(
            MTPLXAppConfiguration.self, from: JSONEncoder().encode(configuration)
        )
        XCTAssertEqual(decoded.modelControlsMode, "advanced")
        XCTAssertEqual(decoded.speculationMode, "mtp")
        XCTAssertEqual(decoded.attentionQuant, "hc-q8")
        XCTAssertEqual(decoded.pagedKVQuantization, "q4")
        XCTAssertEqual(decoded.ngramTableMode, "ssd")
        XCTAssertEqual(decoded.ngramPrewarm, "off")
        XCTAssertEqual(decoded.draftDepth, 3)

        // A value the app does not know falls back to the engine's choice.
        let unknown = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: Data(#"{"speculation_mode":"turbo","attention_quant":7,"ngram_table_mode":"cloud"}"#.utf8)
        )
        XCTAssertEqual(unknown.speculationMode, "auto")
        XCTAssertEqual(unknown.attentionQuant, "auto")
        XCTAssertEqual(unknown.ngramTableMode, "ssd")
    }

    func testSpeculationOffIsTheBaselineLaneAndSimpleModeHandsDraftingBack() {
        var configuration = MTPLXAppConfiguration(modelControlsMode: "advanced")
        configuration.selectSpeculation(.off)
        XCTAssertEqual(configuration.generationMode, "ar")
        XCTAssertFalse(configuration.loadMTP)
        XCTAssertEqual(configuration.speculationSelection, .off)

        configuration.setModelControlsMode(.simple)
        XCTAssertEqual(configuration.generationMode, "mtp")
        XCTAssertTrue(configuration.loadMTP)
        XCTAssertEqual(configuration.effectiveSpeculationMode, .auto)

        configuration.setModelControlsMode(.advanced)
        XCTAssertEqual(configuration.generationMode, "ar")
        XCTAssertFalse(configuration.loadMTP)
    }

    func testDraftDepthIsPinnedOnlyInsideWhatTheFamilyAccepts() {
        XCTAssertEqual(MTPLXDraftDepth.range(forFamily: "qwen3_8"), 1...3)
        XCTAssertEqual(MTPLXDraftDepth.range(forFamily: "gemma4"), 2...8)
        XCTAssertNil(MTPLXDraftDepth.range(forFamily: "laguna"))
        XCTAssertEqual(MTPLXDraftDepth.validated(3, family: "qwen3_8"), 3)
        XCTAssertNil(MTPLXDraftDepth.validated(7, family: "qwen3_8"))
        XCTAssertNil(MTPLXDraftDepth.validated(nil, family: "qwen3_8"))
        let pinned = MTPLXAppConfiguration(modelControlsMode: "advanced", draftDepth: 9)
        XCTAssertNil(pinned.effectiveDraftDepth(modelFamily: "qwen3_8"), "an out-of-range depth is not sent")
    }

    // MARK: Hardware

    func testEveryAppleSiliconGenerationThroughM6IsRecognized() {
        XCTAssertEqual(DetectedHardware.generationNumber(in: "Apple M1"), 1)
        XCTAssertEqual(DetectedHardware.generationNumber(in: "Apple M2 Pro"), 2)
        XCTAssertEqual(DetectedHardware.generationNumber(in: "Apple M5 Max"), 5)
        XCTAssertEqual(DetectedHardware.generationNumber(in: "Apple M6 Ultra"), 6)
        XCTAssertEqual(DetectedHardware.generationNumber(in: "apple m12"), 12)
        XCTAssertNil(DetectedHardware.generationNumber(in: "Intel Core i9"))
        XCTAssertNil(DetectedHardware.generationNumber(in: "Mac14,5"), "a model identifier is not a chip name")

        XCTAssertEqual(DetectedHardware.tier(forGeneration: 1), .legacyApple)
        XCTAssertEqual(DetectedHardware.tier(forGeneration: 2), .legacyApple)
        for generation in 3...8 {
            XCTAssertEqual(DetectedHardware.tier(forGeneration: generation), .modernApple, "M\(generation)")
        }
    }

    // MARK: Model menu families

    func testModelsAreListedUnderTheirFamily() {
        func group(_ name: String, _ reference: String = "") -> ModelPickerFamilyGroup {
            ModelPickerFamilyGroup.group(displayName: name, reference: reference)
        }
        XCTAssertEqual(group("Qwen4 35B-A3B Optimized Speed", Self.qwen4MoE), .qwen4)
        XCTAssertEqual(group("Flash-Next Optimized Speed", Self.flashNext), .flashNext, "not listed under Qwen 3.8")
        XCTAssertEqual(group("Qwen 3.8 27B Optimized Speed", Self.qwen38), .qwen38)
        XCTAssertEqual(group("Qwen 3.6 27B", "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed"), .qwen36)
        XCTAssertEqual(group("Qwen 3.5 9B", "Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed"), .qwen35)
        XCTAssertEqual(group("Inkling 2 Mini", "Youssofal/MTPLX-Inkling-2-Mini-Bare-Speed"), .inkling)
        XCTAssertEqual(group("Ternary Bonsai 2 27B", Self.bonsai), .bonsai)
        XCTAssertEqual(group("Gemma 4 12B", "example/gemma-4-12b"), .gemma)
        XCTAssertEqual(group("Mistral 5 Nano Bare Speed", "Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed"), .mistral)
        XCTAssertEqual(group("My local model", "/Volumes/SSD/models/custom"), .other)

        // Each family once, in the order its first model is listed.
        let listed: [ModelPickerFamilyGroup] = [.qwen38, .qwen4, .qwen38, .other, .qwen4]
        let sections = ModelPickerFamilyGroup.sections(listed) { $0 }
        XCTAssertEqual(sections.map(\.group), [.qwen38, .qwen4, .other])
        XCTAssertEqual(sections.map(\.items.count), [2, 2, 1])
        XCTAssertTrue(ModelPickerFamilyGroup.sections([ModelPickerFamilyGroup](), group: { $0 }).isEmpty)

        L10n.activate(.english)
        XCTAssertEqual(ModelPickerFamilyGroup.qwen4.title, "Qwen 4")
        XCTAssertEqual(ModelPickerFamilyGroup.other.title, "Other models")
    }

    func testInklingKeepsItsVisionWordingAndTheEightBitPackNoLongerClaimsPerfectQuality() throws {
        L10n.activate(.english)
        let inkling = MTPLXModelOption.officialCatalog.filter { $0.id.lowercased().contains("inkling") }
        XCTAssertFalse(inkling.isEmpty)
        XCTAssertTrue(
            inkling.contains { $0.localizedDetail.lowercased().contains("with vision") },
            "Inkling 2 Mini is a vision model and says so"
        )
        for model in MTPLXModelOption.officialCatalog {
            XCTAssertFalse(model.localizedDetail.lowercased().contains("perfect quality"), model.id)
        }
    }

    // MARK: Login shell probe

    /// A login rc that never returns used to hold Runtime Setup forever.
    func testLoginShellProbeGivesUpOnAShellThatHangs() {
        XCTAssertEqual(MTPLXCommandBuilder.loginShellProbeTimeout, 5)
        let started = Date()
        let hung = MTPLXCommandBuilder.loginShellOutput(shell: "/bin/sh", script: "sleep 30", timeout: 0.4)
        XCTAssertNil(hung)
        XCTAssertLessThan(Date().timeIntervalSince(started), 6, "the probe is ended, not waited out")

        let quick = MTPLXCommandBuilder.loginShellOutput(shell: "/bin/sh", script: "printf ready", timeout: 5)
        XCTAssertEqual(quick, "ready")
        XCTAssertNil(MTPLXCommandBuilder.loginShellOutput(shell: "/nonexistent/shell", script: "true", timeout: 1))
    }
}
