import Foundation
import XCTest

@testable import MTPLXAppCore

/// Focused core tests for opt-in BF16 Inkling 2 Mini V2 catalog entries,
/// calibrated identity guards, and picker/installer separation.
final class InklingV2CatalogTests: XCTestCase {
    private let source = "thinkingmachines/Inkling-2-Mini"
    private let momentsSHA = "39adef2e3c5e80be84b201328b8c8dfe5f056be855d601b324e198b10966abef"

    private struct V2Spec {
        let id: String
        let displayName: String
        let repo: String
        let servedID: String
        let recipe: String
        let bits: Int
        let groupSize: Int
        let sizeBytes: Int64
        let peakGiB: Double
        let detail: String
        let v1ID: String

        var repoTail: String { String(repo.split(separator: "/")[1]) }
    }

    private struct PackOptions {
        var calibrated = true
        var extraStamp: [String: Any] = [:]
        var dropConfigCalibration = false
        var wrongRotationBits = false
    }

    private let specs: [V2Spec] = [
        V2Spec(
            id: "inkling2-mini-bare-speed-v2",
            displayName: "Inkling 2 Mini Bare Speed V2",
            repo: "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed-V2",
            servedID: "mtplx-inkling-2-mini-bare-speed-v2",
            recipe: "bare-speed-v2",
            bits: 4,
            groupSize: 64,
            sizeBytes: 16_023_207_373,
            peakGiB: 18.21,
            detail: "Calibrated V2: 4-bit attention and output, with vision and speculative decoding.",
            v1ID: "inkling2-mini-bare-speed"
        ),
        V2Spec(
            id: "inkling2-mini-optimized-speed-v2",
            displayName: "Inkling 2 Mini Optimized Speed V2",
            repo: "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed-V2",
            servedID: "mtplx-inkling-2-mini-optimized-speed-v2",
            recipe: "speed-v2",
            bits: 8,
            groupSize: 128,
            sizeBytes: 17_237_091_714,
            peakGiB: 19.92,
            detail: "Calibrated V2: 8-bit attention, with vision and speculative decoding.",
            v1ID: "inkling2-mini-optimized-speed"
        ),
    ]

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    private func temporaryDirectory(_ label: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-inkling-v2-\(label)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    private func mac(_ generation: String, gib: Double) -> DetectedHardware {
        DetectedHardware(
            chipName: "Apple \(generation.uppercased())",
            appleSiliconGeneration: generation,
            unifiedMemoryBytes: Int64(gib * 1_073_741_824)
        )
    }

    private func writeJSON(_ object: Any, to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]).write(to: url)
    }

    private func writeSafetensors(at url: URL, keys: [String]) throws {
        var header: [String: Any] = [:]
        var raw = Data()
        for key in keys {
            let start = raw.count
            raw.append(contentsOf: [0x80, 0x3F])
            header[key] = ["dtype": "BF16", "shape": [1], "data_offsets": [start, raw.count]]
        }
        let headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var length = UInt64(headerData.count).littleEndian
        var payload = Data(bytes: &length, count: 8)
        payload.append(headerData)
        payload.append(raw)
        try payload.write(to: url)
    }

    private func writeInklingV2Pack(
        at folder: URL,
        spec: V2Spec,
        options: PackOptions = PackOptions()
    ) throws {
        try? FileManager.default.removeItem(at: folder)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let cal: [String: Any]? = options.calibrated
            ? ["version": 1, "moments_sha256": momentsSHA]
            : nil
        let bits = options.wrongRotationBits ? (spec.bits == 4 ? 8 : 4) : spec.bits
        let rot: [String: Any] = [
            "version": 1,
            "type": "signed-sylvester",
            "seed": 20261212,
            "bits": bits,
            "group_size": spec.groupSize,
        ]
        var stamp: [String: Any] = [
            "display_name": options.calibrated ? "\(spec.displayName) Calibrated" : spec.displayName,
            "recipe": spec.recipe,
            "source": source,
            "mtplx_inkling_rotation": rot,
            "draft_tensors": 54,
        ]
        if let cal {
            stamp["mtplx_inkling_calibration"] = cal
        }
        for (key, value) in options.extraStamp {
            stamp[key] = value
        }
        var config: [String: Any] = [
            "model_type": "inkling2_loop",
            "vision_config": ["hidden_size": 1024, "num_hidden_layers": 23],
            "mtp_config": ["num_hidden_layers": 2],
            "mtplx_inkling_rotation": rot,
        ]
        if let cal, !options.dropConfigCalibration {
            config["mtplx_inkling_calibration"] = cal
        }
        try writeJSON(config, to: folder.appendingPathComponent("config.json"))
        try writeJSON(stamp, to: folder.appendingPathComponent("mtplx-pack.json"))
        for file in ["tokenizer.json", "processor_config.json"] {
            try "{}".write(to: folder.appendingPathComponent(file), atomically: true, encoding: .utf8)
        }
        let shard = "model-00001-of-00001.safetensors"
        let shardKeys = ["model.llm.embed.weight", "model.visual.patch_embed.weight"]
        try writeSafetensors(at: folder.appendingPathComponent(shard), keys: shardKeys)
        try writeJSON(
            ["weight_map": Dictionary(uniqueKeysWithValues: shardKeys.map { ($0, shard) })],
            to: folder.appendingPathComponent("model.safetensors.index.json")
        )
        try writeSafetensors(at: folder.appendingPathComponent("mtp.safetensors"), keys: ["norm.weight"])
    }

    func testCatalogMetadataLocalizationsAndOptInDefaultsPreserved() throws {
        for spec in specs {
            let model = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == spec.id }, spec.id)
            XCTAssertEqual(model.displayName, spec.displayName)
            XCTAssertEqual(model.shortName, spec.displayName)
            XCTAssertEqual(model.detail, spec.detail)
            XCTAssertEqual(model.hfModelID, spec.repo)
            XCTAssertEqual(model.aliases.first, spec.servedID)
            XCTAssertEqual(model.sizeBytes, spec.sizeBytes)
            XCTAssertEqual(model.peakMemoryGiB, spec.peakGiB, accuracy: 0.001)
            XCTAssertEqual(model.recommendedFor, [.modernApple])
            XCTAssertFalse(model.arOnly)
            XCTAssertEqual(model.modelFamily, "inkling2")
            XCTAssertEqual(model.checkpointArchitecture, "inkling2_loop")
            XCTAssertTrue(MTPLXComputeMode.isSModeSupported(forFamily: model.modelFamily))
            XCTAssertTrue(MTPLXComputeMode.isBlockDrafterSupported(forFamily: model.modelFamily))
            XCTAssertEqual(
                ModelPickerFamilyGroup.group(displayName: model.displayName, reference: model.hfModelID),
                .inkling
            )
            XCTAssertFalse(model.detail.lowercased().contains("recommended"))
            XCTAssertFalse(model.detail.contains("\u{2014}"))
            for language in AppLanguage.allCases {
                L10n.activate(language)
                let translated = model.localizedDetail
                XCTAssertFalse(translated.isEmpty, "\(spec.id) \(language.code)")
                XCTAssertFalse(translated.contains("\u{2014}"), "\(spec.id) \(language.code)")
                if language != .english {
                    XCTAssertNotEqual(translated, spec.detail, "\(spec.id) \(language.code)")
                }
            }
            L10n.activate(.english)

            // When explicitly selected as currentModel, an opt-in V2 row appears in the official picker list.
            let rows = MTPLXModelOption.hardwareAwareOfficialCatalog(
                hardware: mac("m5", gib: 64),
                currentModel: spec.repo,
                includeInstalledOverrides: false
            )
            XCTAssertTrue(rows.contains { $0.id == spec.id }, spec.id)
        }

        // Opt-in only: excluded from every RAM/chip recommendation list; old defaults unchanged.
        let v2IDs = Set(specs.map(\.id))
        for gen in ["m2", "m5"] {
            for gib in [8.0, 16, 24, 32, 36, 48, 64, 96, 128, 256, 512] {
                let ids = MTPLXModelOption.recommendedCatalogIDs(for: mac(gen, gib: gib))
                XCTAssertTrue(v2IDs.isDisjoint(with: ids), "\(gen) \(gib)")
            }
        }
        XCTAssertTrue(v2IDs.isDisjoint(with: MTPLXModelOption.recommendedCatalogIDs(for: nil)))
        XCTAssertEqual(
            MTPLXModelOption.option(matching: MTPLXAppConfiguration.defaultLocalModelPath(for: mac("m5", gib: 32)))?.id,
            "inkling2-mini-bare-speed"
        )
        XCTAssertEqual(
            MTPLXModelOption.option(matching: MTPLXAppConfiguration.defaultLocalModelPath(for: mac("m2", gib: 32)))?.id,
            "inkling2-mini-bare-speed-fp16"
        )
    }

    func testCalibratedIdentityRejectsPlainSupersededAndRejectedBuilds() throws {
        let root = try temporaryDirectory("identity")
        let hex: (String) -> String = { String(repeating: $0, count: 64) }
        let badCases: [(String, PackOptions)] = [
            ("cov-uncal", PackOptions(calibrated: false, extraStamp: ["calibrated_affine_sha256": hex("a")])),
            ("response", PackOptions(calibrated: false, extraStamp: ["calibrated_affine_sha256": hex("a"), "calibrated_experts_sha256": hex("b")])),
            ("speed-cov-leak", PackOptions(extraStamp: ["calibrated_affine_sha256": hex("c")])),
            ("cfg-missing-cal", PackOptions(dropConfigCalibration: true)),
            ("fp16-stamp", PackOptions(extraStamp: ["precision_variant": "fp16"])),
            ("wrong-bits", PackOptions(wrongRotationBits: true)),
        ]

        for spec in specs {
            let option = try XCTUnwrap(MTPLXModelOption.option(matching: spec.id))
            let v1 = try XCTUnwrap(MTPLXModelOption.option(matching: spec.v1ID))
            let v1FP16 = try XCTUnwrap(MTPLXModelOption.option(matching: "\(spec.v1ID)-fp16"))

            // Plain uncalibrated V2 sharing the exact official basename must be excluded.
            let expRoot = root.appendingPathComponent("exp-\(spec.recipe)", isDirectory: true)
            let plainDir = expRoot.appendingPathComponent(spec.repoTail, isDirectory: true)
            try writeInklingV2Pack(at: plainDir, spec: spec, options: PackOptions(calibrated: false))

            XCTAssertNotNil(option.packIdentityProblem(at: plainDir.path))
            XCTAssertFalse(option.matches(plainDir.path))
            XCTAssertNil(MTPLXModelOption.option(matching: plainDir.path))
            XCTAssertNil(MTPLXModelOption.inferredRepoID(at: plainDir.path))
            XCTAssertFalse(MTPLXModelOption.representsOfficialCatalogPack(plainDir.path))
            XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: plainDir.path, expectedRepoID: spec.repo))
            XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: plainDir.path, expectedRepoID: nil))
            XCTAssertFalse(MTPLXModelOption.verifyPackIntegrity(at: plainDir.path, expectedRepoID: spec.repo).isValid)

            // Superseded & rejected experimental builds must fail packIdentityProblem.
            for (label, options) in badCases {
                let badDir = root.appendingPathComponent("bad-\(spec.recipe)-\(label)", isDirectory: true)
                try writeInklingV2Pack(at: badDir, spec: spec, options: options)
                XCTAssertNotNil(option.packIdentityProblem(at: badDir.path), "\(spec.id) \(label)")
                XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: badDir.path, expectedRepoID: spec.repo), "\(spec.id) \(label)")
                XCTAssertNil(MTPLXModelOption.inferredRepoID(at: badDir.path), "\(spec.id) \(label)")
            }

            // Picker keeps uncalibrated local folder separate and attaches genuine calibrated pull to official V2 row.
            let primary = root.appendingPathComponent("primary-\(spec.recipe)", isDirectory: true)
            let officialPull = primary.appendingPathComponent("Youssofal--\(spec.repoTail)", isDirectory: true)
            try writeInklingV2Pack(at: officialPull, spec: spec)

            XCTAssertNil(option.packIdentityProblem(at: officialPull.path))
            XCTAssertNotNil(v1.packIdentityProblem(at: officialPull.path))
            XCTAssertNotNil(v1FP16.packIdentityProblem(at: officialPull.path))
            XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: officialPull.path, expectedRepoID: spec.repo))
            XCTAssertTrue(MTPLXModelOption.supportsVision(model: officialPull.path))
            XCTAssertTrue(MTPLXModelOption.representsOfficialCatalogPack(officialPull.path))
            XCTAssertEqual(MTPLXModelOption.inferredRepoID(at: officialPull.path), spec.repo)
            XCTAssertEqual(MTPLXModelOption.option(matching: officialPull.path)?.id, spec.id)
            XCTAssertTrue(MTPLXModelOption.verifyPackIntegrity(at: officialPull.path, expectedRepoID: spec.repo).isValid)

            let library = ModelLibrary(
                primaryDirectory: primary.path,
                additionalDirectories: [expRoot.path],
                includeHuggingFaceCache: false
            )
            XCTAssertEqual(
                option.installedLocalPath(in: library).map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().path },
                officialPull.resolvingSymlinksInPath().path
            )
            let rows = MTPLXModelOption.pickerCatalog(
                customModels: [],
                hardware: mac("m5", gib: 64),
                modelLibrary: library
            )
            XCTAssertTrue(rows.contains { $0.id == spec.id }, spec.id)
            let canonicalPlain = plainDir.resolvingSymlinksInPath().path
            XCTAssertTrue(
                rows.contains { $0.id.hasPrefix("local:") && $0.localCandidates.contains(canonicalPlain) },
                spec.id
            )

            // Client IDs route cleanly and third-party repos never match official V2.
            XCTAssertEqual(OpenCodeIntegration.modelID(for: officialPull.path), spec.servedID)
            XCTAssertEqual(PiIntegration.modelID(for: spec.repo), spec.servedID)
            XCTAssertTrue(HermesIntegration.launchCommand(for: spec.repo).contains(spec.servedID))
            XCTAssertNotEqual(OpenCodeIntegration.modelID(for: plainDir.path), spec.servedID)
            XCTAssertNil(MTPLXModelOption.option(matching: "alice/\(spec.repoTail)"))
            XCTAssertFalse(MTPLXModelOption.representsOfficialCatalogPack("alice/\(spec.repoTail)"))
            XCTAssertNil(MTPLXModelOption.option(matching: "\(spec.repo)-FP16"))
        }
    }
}
