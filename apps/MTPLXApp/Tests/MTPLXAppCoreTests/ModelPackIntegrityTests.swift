import Foundation
import XCTest
@testable import MTPLXAppCore

final class ModelPackIntegrityTests: XCTestCase {
    private func temporaryDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-integrity-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    /// Builds a genuine safetensors payload with real little-endian 8-byte
    /// header length, JSON header, and raw tensor bytes.
    private func makeSafetensorsData(
        tensors: [(name: String, dtype: String, shape: [Int], byteCount: Int)],
        truncatePayloadBy: Int = 0
    ) throws -> Data {
        var header: [String: Any] = [:]
        var cursor = 0
        for tensor in tensors {
            let end = cursor + tensor.byteCount
            header[tensor.name] = [
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "data_offsets": [cursor, end],
            ]
            cursor = end
        }
        let headerBytes = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var lengthLE = UInt64(headerBytes.count).littleEndian
        var out = Data(bytes: &lengthLE, count: MemoryLayout<UInt64>.size)
        out.append(headerBytes)
        let actualPayload = max(0, cursor - truncatePayloadBy)
        out.append(Data(repeating: 0x2a, count: actualPayload))
        return out
    }

    private func makeHealthyShardedPack(
        at root: URL,
        repoID: String = "Example/Test-Model",
        includeDrafter: Bool = false
    ) throws -> (shard1: URL, shard2: URL) {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let configData = Data(#"{"model_type":"qwen3_5_moe","hidden_size":2048}"#.utf8)
        let tokenizerData = Data(#"{"version":"1.0"}"#.utf8)
        let shard1Data = try makeSafetensorsData(tensors: [
            ("model.embed_tokens.weight", "BF16", [4, 4], 32),
        ])
        let shard2Data = try makeSafetensorsData(tensors: [
            ("lm_head.weight", "BF16", [4, 4], 32),
        ])
        let indexObj: [String: Any] = [
            "metadata": ["total_size": shard1Data.count + shard2Data.count],
            "weight_map": [
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors",
            ],
        ]
        let indexData = try JSONSerialization.data(withJSONObject: indexObj, options: [.sortedKeys])

        let configURL = root.appendingPathComponent("config.json")
        let tokenizerURL = root.appendingPathComponent("tokenizer.json")
        let indexURL = root.appendingPathComponent("model.safetensors.index.json")
        let shard1URL = root.appendingPathComponent("model-00001-of-00002.safetensors")
        let shard2URL = root.appendingPathComponent("model-00002-of-00002.safetensors")

        try configData.write(to: configURL)
        try tokenizerData.write(to: tokenizerURL)
        try indexData.write(to: indexURL)
        try shard1Data.write(to: shard1URL)
        try shard2Data.write(to: shard2URL)

        let sourceMarker: [String: Any] = [
            "repo_id": repoID,
            "files": [
                "config.json": ["size": configData.count],
                "tokenizer.json": ["size": tokenizerData.count],
                "model.safetensors.index.json": ["size": indexData.count],
                "model-00001-of-00002.safetensors": ["size": shard1Data.count],
                "model-00002-of-00002.safetensors": ["size": shard2Data.count],
            ],
        ]
        let markerData = try JSONSerialization.data(withJSONObject: sourceMarker, options: [.sortedKeys])
        try markerData.write(to: root.appendingPathComponent(".mtplx-source.json"))

        if includeDrafter {
            let drafterDir = root.appendingPathComponent("drafter", isDirectory: true)
            try FileManager.default.createDirectory(at: drafterDir, withIntermediateDirectories: true)
            try Data(#"{"model_type":"dflash2"}"#.utf8).write(to: drafterDir.appendingPathComponent("config.json"))
            let drafterData = try makeSafetensorsData(tensors: [
                ("draft.weight", "BF16", [2, 2], 8),
            ])
            try drafterData.write(to: drafterDir.appendingPathComponent("model.safetensors"))
        }

        return (shard1URL, shard2URL)
    }

    func testLinkedMistralSnapshotKeepsItsRepoAndChecksConsolidatedWeights() throws {
        let root = temporaryDirectory()
        let models = root.appendingPathComponent("models")
        let hub = root.appendingPathComponent("hub")
        let name = "NemoChonk-Nano-95B-A7B-Preview"
        let raw = hub.appendingPathComponent("models--mistralai--\(name)/snapshots/abc123def")
        let fm = FileManager.default
        try fm.createDirectory(at: models, withIntermediateDirectories: true)
        try fm.createDirectory(at: raw, withIntermediateDirectories: true)
        let link = models.appendingPathComponent("Youssofal--NemoChonk-Nano-95B-A7B-MTPLX-Optimized-Quality")
        try fm.createSymbolicLink(at: link, withDestinationURL: raw)
        let params = raw.appendingPathComponent("params.json")
        try Data(#"{"gdp":{},"dsa":{},"hybrid_layer_pattern":"M-*"}"#.utf8).write(to: params)
        try Data("{}".utf8).write(to: raw.appendingPathComponent("tekken.json"))
        let index = "consolidated.safetensors.index.json"
        let shard = raw.appendingPathComponent("consolidated-00001-of-00001.safetensors")
        try JSONSerialization.data(withJSONObject: ["weight_map": ["w": shard.lastPathComponent]])
            .write(to: raw.appendingPathComponent(index))
        try makeSafetensorsData(tensors: [("w", "BF16", [1], 2)]).write(to: shard)

        let library = ModelLibrary(
            primaryDirectory: models.path, additionalDirectories: [hub.path], includeHuggingFaceCache: false
        )
        let path = ModelLibrary.canonicalURL(for: raw.path).path
        let repo = "mistralai/\(name)"
        XCTAssertEqual(library.discoverCompleteModels(), [.init(path: path, reference: repo, displayName: name)])
        XCTAssertEqual(ModelLibrary.listedPackName(atFolder: link.path), name)
        var selected = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: path))
        XCTAssertEqual(selected.displayName, name)
        selected.displayName = raw.lastPathComponent
        let rows = MTPLXModelOption.pickerCatalog(customModels: [selected], currentModel: path, modelLibrary: library)
        XCTAssertEqual(rows.filter { $0.matches(path) }.map(\.displayName), [name])
        let report = MTPLXModelOption.verifyPackIntegrity(at: path, expectedRepoID: repo)
        XCTAssertTrue(report.isValid, "\(report.issues)")
        XCTAssertEqual(report.checkedWeightShards, 1)
        let branded = MTPLXModelOption.verifyPackIntegrity(
            at: path, expectedRepoID: "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality"
        )
        XCTAssertTrue(branded.issues.contains { $0.kind == .identityMismatch })

        try makeSafetensorsData(tensors: [("other", "BF16", [1], 2)]).write(to: shard)
        let broken = MTPLXModelOption.verifyPackIntegrity(at: path)
        XCTAssertTrue(broken.issues.contains { $0.kind == .corruptSafetensors })
        XCTAssertEqual(Set(broken.repairableRelativeFiles), [shard.lastPathComponent, index])
        try fm.removeItem(at: shard)
        XCTAssertEqual(selected.localBrokenInstallReport(in: library)?.repairableRelativeFiles, [shard.lastPathComponent])
    }

    /// The pack checks are remembered against the folder's files. A clean
    /// pack that then loses, gains or damages a file must be checked again
    /// on the very next look, before it could be started.
    func testARememberedCleanPackIsCheckedAgainTheMomentAFileChanges() throws {
        let repo = "Example/Test-Model"
        let pack = temporaryDirectory().appendingPathComponent("Example--Remembered", isDirectory: true)
        let (_, shard2) = try makeHealthyShardedPack(at: pack, includeDrafter: true)
        func complete() -> Bool { MTPLXModelOption.hasCompleteInstall(at: pack.path, expectedRepoID: repo) }
        func broken() -> ModelPackIntegrityReport? {
            MTPLXModelOption.brokenPackReport(at: pack.path, expectedRepoID: repo)
        }
        for _ in 0..<2 {
            XCTAssertTrue(complete())
            XCTAssertNil(broken())
        }

        // A transfer that started again leaves its marker.
        let marker = pack.appendingPathComponent(".mtplx-transfer.json")
        try Data("{}".utf8).write(to: marker)
        XCTAssertFalse(complete())
        XCTAssertEqual(broken()?.issues.contains { $0.kind == .incompleteTransfer }, true)
        try FileManager.default.removeItem(at: marker)
        XCTAssertTrue(complete())
        XCTAssertNil(broken())

        // A drafter file one folder down is damaged.
        let drafter = try XCTUnwrap(
            ["block_drafter", "drafter"].map { pack.appendingPathComponent($0, isDirectory: true) }
                .first { FileManager.default.fileExists(atPath: $0.path) }
        )
        let drafterFile = try XCTUnwrap(
            FileManager.default.contentsOfDirectory(at: drafter, includingPropertiesForKeys: nil)
                .first { $0.pathExtension == "safetensors" }
        )
        let drafterBytes = try Data(contentsOf: drafterFile)
        try Data(drafterBytes.prefix(drafterBytes.count / 2)).write(to: drafterFile)
        XCTAssertNotNil(broken())
        try drafterBytes.write(to: drafterFile)
        XCTAssertNil(broken())

        // A weight shard cut short where it lies.
        let bytes = try Data(contentsOf: shard2)
        try Data(bytes.prefix(bytes.count / 2)).write(to: shard2)
        XCTAssertFalse(complete())
        XCTAssertNotNil(broken())
        try FileManager.default.removeItem(at: shard2)
        XCTAssertFalse(complete())
        XCTAssertNotNil(broken())
    }

    /// The first list after an install or an update is drawn from what the
    /// last run found: no pack is read for it and nothing it says is kept.
    /// The checked list behind it, and Start, still get the real answer.
    func testAGuessedListReadsNoPackAndIsNeverRemembered() throws {
        let repo = "Example/Test-Model"
        let models = temporaryDirectory()
        let pack = models.appendingPathComponent("Example--Guessed", isDirectory: true)
        let (_, shard2) = try makeHealthyShardedPack(at: pack)
        let stranger = models.appendingPathComponent("Example--Never-Seen", isDirectory: true)
        _ = try makeHealthyShardedPack(at: stranger)
        // The last run's scan found the first pack complete. Since then a
        // weight file was cut short: it would not load.
        let index = temporaryDirectory().appendingPathComponent("model-folders-seen.json")
        let seen: [String: Any] = [
            "version": 1,
            "folders": [models.path: [["path": pack.path, "reference": repo, "displayName": "Guessed"]]],
        ]
        try JSONSerialization.data(withJSONObject: seen).write(to: index)
        ModelFolderIndex.location = index
        defer { ModelFolderIndex.location = nil }
        let handle = try FileHandle(forWritingTo: shard2)
        try handle.truncate(atOffset: 8)
        try handle.close()

        XCTAssertTrue(PackCheckMemo.canGuess)
        PackCheckMemo.$guessing.withValue(true) {
            XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: pack.path, expectedRepoID: repo))
            XCTAssertNil(MTPLXModelOption.brokenPackReport(at: pack.path, expectedRepoID: repo))
            XCTAssertFalse(
                MTPLXModelOption.hasCompleteInstall(at: stranger.path, expectedRepoID: repo),
                "a folder the last run did not know is not guessed as installed"
            )
        }
        XCTAssertNotNil(
            MTPLXModelOption.brokenPackReport(at: pack.path, expectedRepoID: repo),
            "the guess was not remembered: the first real look finds the damage"
        )
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: stranger.path, expectedRepoID: repo))
        PackCheckMemo.$guessing.withValue(true) {
            XCTAssertNotNil(
                MTPLXModelOption.brokenPackReport(at: pack.path, expectedRepoID: repo),
                "once checked, the answer leads and no guess replaces it"
            )
        }
    }

    /// What another build of the app remembered is good for the first list
    /// and for nothing else: this build verifies every pack once itself.
    func testAnotherBuildsAnswersAreGuessesUntilThisBuildHasChecked() throws {
        let saved = temporaryDirectory().appendingPathComponent("pack-checks.json")
        let folder = temporaryDirectory()
        try Data("x".utf8).write(to: folder.appendingPathComponent("file"))
        let fingerprint = try XCTUnwrap(PackCheckMemo.fingerprint(of: folder.path))
        let earlier: [String: Any] = [
            "build": "an earlier build",
            "entries": [folder.path: ["fingerprint": fingerprint, "answers": ["test": false]]],
        ]
        try JSONSerialization.data(withJSONObject: earlier).write(to: saved)
        PackCheckMemo.reset()
        PackCheckMemo.location = saved
        defer {
            PackCheckMemo.location = nil
            PackCheckMemo.reset()
        }
        var computed = 0
        func ask(guessing: Bool) -> Bool {
            PackCheckMemo.$guessing.withValue(guessing) {
                PackCheckMemo.answer("test", directory: folder.path, guess: { true }) {
                    computed += 1
                    return true
                }
            }
        }
        XCTAssertFalse(ask(guessing: true), "the earlier build's answer about the same files")
        XCTAssertEqual(computed, 0)
        XCTAssertTrue(ask(guessing: false), "this build checks for itself")
        XCTAssertEqual(computed, 1)
        XCTAssertTrue(ask(guessing: true), "and its own answer leads from then on")

        // The files changed since the earlier build looked: its answer is void.
        PackCheckMemo.reset()
        PackCheckMemo.location = saved
        try Data("xy".utf8).write(to: folder.appendingPathComponent("file"))
        XCTAssertTrue(ask(guessing: true), "the look at the folder, not a stale answer")
        XCTAssertEqual(computed, 1)
    }

    /// A file that cannot be opened for a moment (a drive that drops out, a
    /// wrong permission) comes back without having changed. The NO it
    /// caused must not outlive it, now or after a relaunch.
    func testAPackThatCouldNotBeReadForAMomentIsNotRememberedAsDamaged() throws {
        let repo = "Example/Test-Model"
        let saved = temporaryDirectory().appendingPathComponent("pack-checks.json")
        PackCheckMemo.location = saved
        defer { PackCheckMemo.location = nil }
        for unreadable in ["config.json", "a weight file"] {
            let pack = temporaryDirectory().appendingPathComponent("Example--Unreadable", isDirectory: true)
            let (_, shard2) = try makeHealthyShardedPack(at: pack)
            let file = unreadable == "config.json" ? pack.appendingPathComponent(unreadable) : shard2
            try FileManager.default.setAttributes([.posixPermissions: 0o000], ofItemAtPath: file.path)
            XCTAssertNotNil(MTPLXModelOption.brokenPackReport(at: pack.path, expectedRepoID: repo), unreadable)
            _ = MTPLXModelOption.hasCompleteInstall(at: pack.path, expectedRepoID: repo)
            PackCheckMemo.save()
            try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: file.path)

            for relaunched in [false, true] {
                if relaunched {
                    PackCheckMemo.reset()
                    PackCheckMemo.location = saved
                }
                XCTAssertTrue(
                    MTPLXModelOption.hasCompleteInstall(at: pack.path, expectedRepoID: repo),
                    "\(unreadable), relaunched: \(relaunched)"
                )
                XCTAssertNil(
                    MTPLXModelOption.brokenPackReport(at: pack.path, expectedRepoID: repo),
                    "\(unreadable), relaunched: \(relaunched)"
                )
            }
        }
    }

    /// A NO that was kept is still never shown for a pack that verifies
    /// clean: here a weight file is damaged and put right with the same
    /// size and modified time, which the fingerprint cannot see.
    func testAKeptNoIsNotShownForAPackThatVerifiesClean() throws {
        let repo = "Example/Test-Model"
        let pack = temporaryDirectory().appendingPathComponent("Example--Restored", isDirectory: true)
        let (_, shard2) = try makeHealthyShardedPack(at: pack)
        let stamp = Date(timeIntervalSince1970: 1_700_000_000)
        func write(_ data: Data) throws {
            try data.write(to: shard2)
            try FileManager.default.setAttributes([.modificationDate: stamp], ofItemAtPath: shard2.path)
        }
        let healthy = try Data(contentsOf: shard2)
        var damaged = healthy
        damaged.replaceSubrange(0..<8, with: Data(repeating: 0xFF, count: 8))
        try write(damaged)
        XCTAssertNotNil(MTPLXModelOption.brokenPackReport(at: pack.path, expectedRepoID: repo))
        try write(healthy)
        XCTAssertNil(MTPLXModelOption.brokenPackReport(at: pack.path, expectedRepoID: repo))
    }

    func testAPackCheckRunsOncePerStateOfTheFolderAndSurvivesARelaunch() throws {
        let folder = temporaryDirectory().appendingPathComponent("memo", isDirectory: true)
        let inner = folder.appendingPathComponent("drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: inner, withIntermediateDirectories: true)
        let file = folder.appendingPathComponent("config.json")
        try Data("{}".utf8).write(to: file)
        var runs = 0
        func ask() -> Bool {
            PackCheckMemo.answer("test", directory: folder.path) {
                runs += 1
                return true
            }
        }
        XCTAssertTrue(ask())
        XCTAssertTrue(ask())
        XCTAssertEqual(runs, 1)
        try Data("{ }".utf8).write(to: file)
        _ = ask()
        XCTAssertEqual(runs, 2, "a rewritten file")
        try Data(count: 8).write(to: inner.appendingPathComponent("weights.safetensors"))
        _ = ask()
        XCTAssertEqual(runs, 3, "a new file one folder down")
        _ = ask()
        XCTAssertEqual(runs, 3)

        // Saved, forgotten (a relaunch), loaded: still no second run.
        let saved = temporaryDirectory().appendingPathComponent("pack-checks.json")
        PackCheckMemo.location = saved
        defer { PackCheckMemo.location = nil }
        try Data("{}".utf8).write(to: folder.appendingPathComponent("tokenizer.json"))
        _ = ask()
        XCTAssertEqual(runs, 4)
        PackCheckMemo.save()
        PackCheckMemo.reset()
        PackCheckMemo.location = saved
        _ = ask()
        XCTAssertEqual(runs, 4, "the saved answer was not used after a relaunch")
        try FileManager.default.removeItem(at: file)
        _ = ask()
        XCTAssertEqual(runs, 5, "a removed file")

        // A folder that cannot be listed is never remembered.
        let missing = folder.appendingPathComponent("gone").path
        var missingRuns = 0
        for _ in 0..<2 {
            _ = PackCheckMemo.answer("test", directory: missing) {
                missingRuns += 1
                return false
            }
        }
        XCTAssertEqual(missingRuns, 2)
    }

    func testHealthyShardedPackPassesIntegrityVerification() throws {
        let pack = temporaryDirectory().appendingPathComponent("Example--Healthy", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack, includeDrafter: true)

        // Legacy hidden `.cache/huggingface/download/*.incomplete` must NOT trigger false positives.
        let legacyCache = pack.appendingPathComponent(".cache/huggingface/download", isDirectory: true)
        try FileManager.default.createDirectory(at: legacyCache, withIntermediateDirectories: true)
        try Data(count: 16).write(to: legacyCache.appendingPathComponent("stale.incomplete"))

        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: pack.path, expectedRepoID: "Example/Test-Model"))
        let report = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/Test-Model")
        XCTAssertTrue(report.isValid, "Expected valid pack, got issues: \(report.issues)")
        XCTAssertEqual(report.checkedWeightShards, 3)
        XCTAssertTrue(report.checkedOptionalDrafter)
    }

    func testDetectsTruncatedSafetensorsShardPastPayloadSize() throws {
        let pack = temporaryDirectory().appendingPathComponent("Example--Truncated", isDirectory: true)
        let (_, shard2) = try makeHealthyShardedPack(at: pack)

        // Overwrite shard 2 with a truncated payload (declares 64 bytes, only 16 on disk)
        // and remove `.mtplx-source.json` so detection relies purely on safetensors headers.
        try FileManager.default.removeItem(at: pack.appendingPathComponent(".mtplx-source.json"))
        let truncated = try makeSafetensorsData(
            tensors: [("lm_head.weight", "BF16", [4, 8], 64)],
            truncatePayloadBy: 48
        )
        try truncated.write(to: shard2)

        let report = MTPLXModelOption.verifyPackIntegrity(at: pack.path)
        XCTAssertFalse(report.isValid)
        XCTAssertTrue(report.issues.contains { $0.kind == .corruptSafetensors && $0.file == "model-00002-of-00002.safetensors" })
        XCTAssertTrue(report.recoveryMessage.contains("integrity verification"), report.recoveryMessage)
        XCTAssertTrue(report.recoveryMessage.contains("Retry"), report.recoveryMessage)
    }

    func testDetectsHTMLAndLFSPointerInSafetensorsShard() throws {
        for payload in [
            "<!DOCTYPE html><html><body>502 Bad Gateway</body></html>",
            "version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\nsize 123456\n",
        ] {
            let pack = temporaryDirectory().appendingPathComponent("Example--Corrupt-\(UUID().uuidString)", isDirectory: true)
            let (shard1, _) = try makeHealthyShardedPack(at: pack)
            try FileManager.default.removeItem(at: pack.appendingPathComponent(".mtplx-source.json"))
            try Data(payload.utf8).write(to: shard1)

            let report = MTPLXModelOption.verifyPackIntegrity(at: pack.path)
            XCTAssertFalse(report.isValid)
            XCTAssertTrue(
                report.issues.contains { $0.kind == .corruptSafetensors && $0.file == "model-00001-of-00002.safetensors" },
                "Failed to catch non-safetensors payload: \(report.issues)"
            )
        }
    }

    func testDetectsMissingTensorListedInWeightMapIndex() throws {
        let pack = temporaryDirectory().appendingPathComponent("Example--MissingTensor", isDirectory: true)
        let (_, shard2) = try makeHealthyShardedPack(at: pack)
        try FileManager.default.removeItem(at: pack.appendingPathComponent(".mtplx-source.json"))

        // Valid safetensors binary, but holds a different tensor than `lm_head.weight`.
        let wrongTensor = try makeSafetensorsData(tensors: [
            ("wrong.tensor.weight", "BF16", [2, 2], 8),
        ])
        try wrongTensor.write(to: shard2)

        let report = MTPLXModelOption.verifyPackIntegrity(at: pack.path)
        XCTAssertFalse(report.isValid)
        XCTAssertTrue(
            report.issues.contains {
                $0.kind == .corruptSafetensors
                    && $0.file == "model-00002-of-00002.safetensors"
                    && $0.detail.contains("lm_head.weight")
            },
            "Expected missing tensor error, got: \(report.issues)"
        )
    }

    func testDetectsSourceMarkerSizeMismatchAndDanglingIncompleteFiles() throws {
        let pack = temporaryDirectory().appendingPathComponent("Example--SizeMismatch", isDirectory: true)
        let (shard1, _) = try makeHealthyShardedPack(at: pack)

        // Append extra bytes so actual size no longer matches `.mtplx-source.json`.
        var altered = try Data(contentsOf: shard1)
        altered.append(Data(repeating: 0, count: 12))
        try altered.write(to: shard1)

        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: pack.path, expectedRepoID: "Example/Test-Model"))
        let sizeReport = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/Test-Model")
        XCTAssertFalse(sizeReport.isValid)
        XCTAssertTrue(sizeReport.issues.contains { $0.kind == .sizeMismatch && $0.file == "model-00001-of-00002.safetensors" })

        // Now test dangling `.incomplete` file (missing final shard) and
        // `.mtplx-transfer.json` on a pack.
        let pack2 = temporaryDirectory().appendingPathComponent("Example--IncompleteMarker", isDirectory: true)
        let (_, pack2Shard2) = try makeHealthyShardedPack(at: pack2)
        try FileManager.default.removeItem(at: pack2Shard2)
        try Data(count: 64).write(to: pack2.appendingPathComponent("model-00002-of-00002.safetensors.incomplete"))
        try Data("{}".utf8).write(to: pack2.appendingPathComponent(".mtplx-transfer.json"))

        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: pack2.path))
        let partialReport = MTPLXModelOption.verifyPackIntegrity(at: pack2.path)
        XCTAssertFalse(partialReport.isValid)
        XCTAssertTrue(partialReport.issues.contains { $0.kind == .incompleteTransfer && $0.file == ".mtplx-transfer.json" })
        XCTAssertTrue(partialReport.issues.contains { $0.kind == .incompleteTransfer && $0.file == "model-00002-of-00002.safetensors.incomplete" })
    }

    func testStaleIncompleteSiblingNextToCompleteFinalFileIsValid() throws {
        // (a) Valid complete `model.safetensors` + leftover `model.safetensors.incomplete` -> VALID.
        let singlePack = temporaryDirectory().appendingPathComponent("Example--StalePartial", isDirectory: true)
        try FileManager.default.createDirectory(at: singlePack, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3_5"}"#.utf8).write(to: singlePack.appendingPathComponent("config.json"))
        try Data(#"{"version":"1.0"}"#.utf8).write(to: singlePack.appendingPathComponent("tokenizer.json"))
        let validWeights = try makeSafetensorsData(tensors: [
            ("model.embed_tokens.weight", "BF16", [2, 2], 8),
        ])
        let finalWeightsURL = singlePack.appendingPathComponent("model.safetensors")
        let partialWeightsURL = singlePack.appendingPathComponent("model.safetensors.incomplete")
        try validWeights.write(to: finalWeightsURL)
        try Data(repeating: 0x01, count: 16).write(to: partialWeightsURL)

        XCTAssertTrue(MTPLXModelOption.incompleteTopLevelFiles(at: singlePack).isEmpty)
        XCTAssertTrue(MTPLXModelOption.hasCompleteModelDirectory(at: singlePack))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: singlePack.path))
        let validReport = MTPLXModelOption.verifyPackIntegrity(at: singlePack.path)
        XCTAssertTrue(validReport.isValid, "Expected stale .incomplete sibling to pass, got: \(validReport.issues)")

        // Truncated/corrupt final shard with stale `.incomplete` sibling must still fail integrity.
        let truncatedPack = temporaryDirectory().appendingPathComponent("Example--CorruptFinalWithPartial", isDirectory: true)
        try FileManager.default.createDirectory(at: truncatedPack, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3_5"}"#.utf8).write(to: truncatedPack.appendingPathComponent("config.json"))
        try Data(#"{"version":"1.0"}"#.utf8).write(to: truncatedPack.appendingPathComponent("tokenizer.json"))
        let truncatedWeights = try makeSafetensorsData(
            tensors: [("model.embed_tokens.weight", "BF16", [4, 8], 64)],
            truncatePayloadBy: 48
        )
        try truncatedWeights.write(to: truncatedPack.appendingPathComponent("model.safetensors"))
        try Data(repeating: 0x01, count: 16).write(to: truncatedPack.appendingPathComponent("model.safetensors.incomplete"))
        let truncatedReport = MTPLXModelOption.verifyPackIntegrity(at: truncatedPack.path)
        XCTAssertFalse(truncatedReport.isValid)
        XCTAssertTrue(truncatedReport.issues.contains { $0.kind == .corruptSafetensors && $0.file == "model.safetensors" })

        // (b) Missing `model.safetensors` (or 0-byte final) + `model.safetensors.incomplete` -> INVALID.
        try FileManager.default.removeItem(at: finalWeightsURL)
        XCTAssertEqual(MTPLXModelOption.incompleteTopLevelFiles(at: singlePack), ["model.safetensors.incomplete"])
        XCTAssertFalse(MTPLXModelOption.hasCompleteModelDirectory(at: singlePack))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: singlePack.path))
        let missingFinalReport = MTPLXModelOption.verifyPackIntegrity(at: singlePack.path)
        XCTAssertFalse(missingFinalReport.isValid)
        XCTAssertTrue(missingFinalReport.issues.contains { $0.kind == .incompleteTransfer && $0.file == "model.safetensors.incomplete" })

        try Data().write(to: finalWeightsURL)
        XCTAssertEqual(MTPLXModelOption.incompleteTopLevelFiles(at: singlePack), ["model.safetensors.incomplete"])
        XCTAssertFalse(MTPLXModelOption.hasCompleteModelDirectory(at: singlePack))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: singlePack.path))
        XCTAssertFalse(MTPLXModelOption.verifyPackIntegrity(at: singlePack.path).isValid)

        // (c) `.mtplx-transfer.json` present alongside valid final weights -> INVALID.
        try validWeights.write(to: finalWeightsURL)
        try Data("{}".utf8).write(to: singlePack.appendingPathComponent(".mtplx-transfer.json"))
        XCTAssertFalse(MTPLXModelOption.hasCompleteModelDirectory(at: singlePack))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: singlePack.path))
        let transferReport = MTPLXModelOption.verifyPackIntegrity(at: singlePack.path)
        XCTAssertFalse(transferReport.isValid)
        XCTAssertTrue(transferReport.issues.contains { $0.kind == .incompleteTransfer && $0.file == ".mtplx-transfer.json" })
    }

    func testDetectsCorruptConfigAndRuntimeJSON() throws {
        let pack = temporaryDirectory().appendingPathComponent("Example--BadJSON", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack)
        try Data("{not valid json".utf8).write(to: pack.appendingPathComponent("config.json"))
        try Data("{also broken".utf8).write(to: pack.appendingPathComponent("mtplx_runtime.json"))

        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: pack.path))
        let report = MTPLXModelOption.verifyPackIntegrity(at: pack.path)
        XCTAssertFalse(report.isValid)
        XCTAssertTrue(report.issues.contains { $0.kind == .corruptJSON && $0.file == "config.json" })
        XCTAssertTrue(report.issues.contains { $0.kind == .corruptJSON && $0.file == "mtplx_runtime.json" })
    }

    func testDetectsConfigOnlyOrCorruptOptionalDrafter() throws {
        let pack = temporaryDirectory().appendingPathComponent("Example--BrokenDrafter", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack, includeDrafter: false)
        let drafterDir = pack.appendingPathComponent("drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: drafterDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"dflash2"}"#.utf8).write(to: drafterDir.appendingPathComponent("config.json"))

        // Config-only drafter (no weight file).
        let missingWeightsReport = MTPLXModelOption.verifyPackIntegrity(at: pack.path)
        XCTAssertFalse(missingWeightsReport.isValid)
        XCTAssertTrue(missingWeightsReport.issues.contains { $0.kind == .corruptDrafter && $0.file == "drafter/model.safetensors" })

        // Corrupt safetensors header inside drafter.
        try Data("not-a-safetensors-file".utf8).write(to: drafterDir.appendingPathComponent("model.safetensors"))
        let corruptDrafterReport = MTPLXModelOption.verifyPackIntegrity(at: pack.path)
        XCTAssertFalse(corruptDrafterReport.isValid)
        XCTAssertTrue(corruptDrafterReport.issues.contains { $0.kind == .corruptDrafter && $0.file == "drafter/model.safetensors" })
        XCTAssertTrue(corruptDrafterReport.recoveryMessage.contains("faster drafter"), corruptDrafterReport.recoveryMessage)
    }

    @MainActor
    func testBackendStoreRejectsCorruptPostDownloadPackWithActionableError() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Example--CorruptDownload", isDirectory: true)
        let (_, shard2) = try makeHealthyShardedPack(at: pack, repoID: "Example/CorruptDownload")
        // Corrupt shard 2 without changing `.mtplx-source.json` presence.
        try FileManager.default.removeItem(at: pack.appendingPathComponent(".mtplx-source.json"))
        let truncated = try makeSafetensorsData(
            tensors: [("lm_head.weight", "BF16", [4, 8], 64)],
            truncatePayloadBy: 32
        )
        try truncated.write(to: shard2)

        let settingsStore = MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/CorruptDownload"),
            settingsStore: settingsStore
        )
        let request = PendingModelDownload(
            repoID: "Example/CorruptDownload",
            displayName: "Corrupt Download",
            shortName: "Corrupt",
            target: .chat,
            launchAction: .start,
            totalBytes: 1024,
            destinationPath: pack.path
        )

        await backend.handleModelDownloadEvent(
            .complete(bytesOnDisk: 1024, path: pack.path),
            request: request
        )

        XCTAssertEqual(backend.modelDownloadProgress?.isComplete, false)
        XCTAssertEqual(backend.modelDownloadProgress?.statusMessage, "Incomplete")
        XCTAssertNil(backend.pendingModelTune)
        XCTAssertFalse(FileManager.default.fileExists(atPath: settingsStore.settingsURL.path))
        let failure = try XCTUnwrap(backend.modelDownloadFailure)
        XCTAssertTrue(failure.contains("integrity verification"), failure)
        XCTAssertTrue(failure.contains("model-00002-of-00002.safetensors"), failure)
        let canonical = ModelLibrary.canonicalURL(for: pack.path).path
        XCTAssertNotNil(backend.packIntegrityReports[canonical])
    }

    @MainActor
    func testOnboardingOrchestratorRejectsCorruptPostDownloadPack() throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Example--OnboardingCorrupt", isDirectory: true)
        let (shard1, _) = try makeHealthyShardedPack(at: pack, repoID: "Example/OnboardingCorrupt")
        try FileManager.default.removeItem(at: pack.appendingPathComponent(".mtplx-source.json"))
        try Data("<html>503</html>".utf8).write(to: shard1)

        let orchestrator = OnboardingOrchestrator(
            initialState: OnboardingFeatureState(
                step: .download,
                pick: .other(hfRepo: "Example/OnboardingCorrupt")
            )
        )

        orchestrator.handleDownloadEvent(.complete(bytesOnDisk: 512, path: pack.path))

        XCTAssertEqual(orchestrator.state.step, .download, "Corrupt download must not advance to tune")
        XCTAssertEqual(orchestrator.downloadProgress?.isComplete, false)
        XCTAssertEqual(orchestrator.downloadProgress?.statusMessage, "Incomplete")
        XCTAssertNotNil(orchestrator.lastIntegrityReport)
        let failure = try XCTUnwrap(orchestrator.downloadFailure)
        XCTAssertTrue(failure.contains("integrity verification"), failure)
    }

    @MainActor
    func testBackendStoreRejectsCorruptOptionalDrafterTransfer() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Youssofal--Inkling-CorruptDrafter", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack, repoID: "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed")
        let drafterDir = pack.appendingPathComponent("drafter", isDirectory: true)

        let script = root.appendingPathComponent("fake-mtplx")
        let body = """
        #!/bin/sh
        /bin/mkdir -p '\(drafterDir.path)'
        printf '{"model_type":"dflash2"}' > '\(drafterDir.path)/config.json'
        printf '<html>corrupt</html>' > '\(drafterDir.path)/model.safetensors'
        echo '{"event":"complete","size_bytes":20,"total_bytes":20}'
        exit 0
        """
        try body.write(to: script, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)

        let row = ModelUpdateInfo(
            repoID: "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
            path: pack.path,
            state: "current",
            optionalDrafter: OptionalDrafterInfo(
                available: true,
                installed: false,
                kind: "dflash2",
                repoID: "Youssofal/Inkling-2-Mini-DFlash2",
                approxBytes: 1_000_000,
                defaultInLossless: true
            )
        )
        let downloader = ModelDownloader(
            processEnvironment: ["HOME": root.path, "PATH": "/usr/bin:/bin"],
            modelCacheRoot: root,
            executableOverride: script
        )
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader,
            modelUpdateChecker: { [row] }
        )
        await store.refreshModelUpdates(force: true)

        store.installFasterDrafter(for: row)
        let deadline = Date().addingTimeInterval(5)
        while store.modelPackTransfer?.isRunning == true && Date() < deadline {  // the pack is checked after its download
            try await Task.sleep(nanoseconds: 25_000_000)
        }

        XCTAssertEqual(store.modelUpdates.first?.optionalDrafter?.installed, false)
        let failure = try XCTUnwrap(store.modelPackTransfer?.failure)
        XCTAssertTrue(failure.contains("integrity verification"), failure)
        XCTAssertNil(store.modelPackUpdateNeedsRestart)
    }

    func testRepairableRelativeFilesDeduplicatesSortsAndExcludesMetaMarkers() {
        let report = ModelPackIntegrityReport(
            directory: "/tmp/pack",
            issues: [
                ModelPackIntegrityIssue(kind: .incompleteTransfer, file: ".mtplx-transfer.json", detail: "active"),
                ModelPackIntegrityIssue(kind: .incompleteTransfer, file: "model-00002-of-00005.safetensors.incomplete", detail: "partial"),
                ModelPackIntegrityIssue(kind: .corruptJSON, file: ".mtplx-source.json", detail: "bad marker"),
                ModelPackIntegrityIssue(kind: .corruptSafetensors, file: "model-00002-of-00005.safetensors", detail: "bad header"),
                ModelPackIntegrityIssue(kind: .sizeMismatch, file: "./model-00002-of-00005.safetensors", detail: "duplicate"),
                ModelPackIntegrityIssue(kind: .corruptJSON, file: "config.json", detail: "bad json"),
                ModelPackIntegrityIssue(kind: .missingFile, file: "mtp.safetensors", detail: "missing"),
                ModelPackIntegrityIssue(kind: .emptyFile, file: "model-00001-of-00005.safetensors", detail: "empty"),
                ModelPackIntegrityIssue(kind: .corruptDrafter, file: "block_drafter/model.safetensors", detail: "drafter"),
                ModelPackIntegrityIssue(kind: .repoMismatch, file: ".mtplx-source.json", detail: "mismatch"),
                ModelPackIntegrityIssue(kind: .identityMismatch, file: "mtplx-pack.json", detail: "wrong pack"),
                ModelPackIntegrityIssue(kind: .missingFile, file: "../escape.safetensors", detail: "invalid"),
            ]
        )
        XCTAssertEqual(
            report.repairableRelativeFiles,
            [
                "config.json",
                "model-00001-of-00005.safetensors",
                "model-00002-of-00005.safetensors",
                "mtp.safetensors",
            ]
        )
    }

    func testStreamArgumentsEmitsRepairFileFlagsOnPullAndUpdate() {
        let pullArgs = ModelDownloader.streamArguments(
            repo: "owner/pack",
            update: false,
            cacheRoot: URL(fileURLWithPath: "/models"),
            repairFiles: ["model-00002.safetensors", "config.json", "model-00002.safetensors", ".mtplx-transfer.json"]
        )
        XCTAssertEqual(
            pullArgs,
            [
                "pull", "owner/pack", "--progress-json",
                "--cache-dir", "/models",
                "--repair-file", "config.json",
                "--repair-file", "model-00002.safetensors",
            ]
        )

        let updateArgs = ModelDownloader.streamArguments(
            repo: "owner/pack",
            update: true,
            destinationPath: "/models/owner--pack",
            cacheRoot: URL(fileURLWithPath: "/models"),
            repairFiles: ["model-00001-of-00005.safetensors"]
        )
        XCTAssertEqual(
            updateArgs,
            [
                "models", "--update", "owner/pack", "--progress-json",
                "--installed-path", "/models/owner--pack",
                "--cache-dir", "/models",
                "--repair-file", "model-00001-of-00005.safetensors",
            ]
        )
    }

    @MainActor
    func testOnboardingRetryForwardsRepairableRelativeFilesAndClearsOnSuccessOrSwitch() async throws {
        let root = temporaryDirectory()
        let modelsRoot = root.appendingPathComponent("models", isDirectory: true)
        let pack = modelsRoot.appendingPathComponent("Example--OnboardingRepair", isDirectory: true)
        let (_, shard2) = try makeHealthyShardedPack(at: pack, repoID: "Example/OnboardingRepair")
        let validShard2Data = try Data(contentsOf: shard2)
        // Corrupt shard 2 with the exact same byte count so naive size/revision reuse would miss it.
        let sameSizeCorrupt = Data(repeating: 0x58, count: validShard2Data.count)
        try sameSizeCorrupt.write(to: shard2)

        let validCopy = root.appendingPathComponent("valid-shard2.safetensors")
        try validShard2Data.write(to: validCopy)
        let argvLog = root.appendingPathComponent("argv.log")
        let cli = root.appendingPathComponent("fake-mtplx")
        try """
        #!/bin/sh
        printf '%s\\n' "$*" >> '\(argvLog.path)'
        /bin/cp '\(validCopy.path)' '\(shard2.path)'
        echo '{"event":"complete","size_bytes":100,"total_bytes":100}'
        exit 0
        """.write(to: cli, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: cli.path)

        let downloader = ModelDownloader(
            processEnvironment: ["HOME": root.path, "PATH": "/usr/bin:/bin"],
            modelCacheRoot: modelsRoot,
            executableOverride: cli
        )
        let orchestrator = OnboardingOrchestrator(
            modelDownloader: downloader,
            modelLibrary: ModelLibrary(primaryDirectory: modelsRoot.path),
            initialState: OnboardingFeatureState(
                step: .download,
                pick: .other(hfRepo: "Example/OnboardingRepair")
            )
        )

        // First completion fails verification and retains the failed relative file path.
        orchestrator.handleDownloadEvent(.complete(bytesOnDisk: 100, path: pack.path))
        XCTAssertEqual(orchestrator.state.step, .download)
        XCTAssertEqual(orchestrator.pendingRepairFiles, ["model-00002-of-00002.safetensors"])

        // Retry forwards `--repair-file model-00002-of-00002.safetensors` to `mtplx pull`.
        orchestrator.startDownload()
        let deadline = Date().addingTimeInterval(5)
        while orchestrator.isDownloading && Date() < deadline {
            try await Task.sleep(nanoseconds: 25_000_000)
        }

        let logged = try String(contentsOf: argvLog, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertTrue(logged.contains("pull Example/OnboardingRepair"), logged)
        XCTAssertTrue(logged.contains("--repair-file model-00002-of-00002.safetensors"), logged)
        XCTAssertEqual(orchestrator.state.step, .tune)
        XCTAssertNil(orchestrator.lastIntegrityReport)
        XCTAssertTrue(orchestrator.pendingRepairFiles.isEmpty)

        // Switching models clears any pending repair list.
        try sameSizeCorrupt.write(to: shard2)
        orchestrator.handleDownloadEvent(.complete(bytesOnDisk: 100, path: pack.path))
        XCTAssertEqual(orchestrator.pendingRepairFiles, ["model-00002-of-00002.safetensors"])
        orchestrator.select(.other(hfRepo: "Example/OtherModel"))
        XCTAssertNil(orchestrator.lastIntegrityReport)
        XCTAssertTrue(orchestrator.pendingRepairFiles.isEmpty)
    }

    @MainActor
    func testStoreRepairInvokesTargetedRepairWhenLocalIntegrityFailedDespiteCurrentRevision() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Example--CurrentCorrupt", isDirectory: true)
        let (_, shard2) = try makeHealthyShardedPack(at: pack, repoID: "Example/CurrentCorrupt")
        let validShard2Data = try Data(contentsOf: shard2)
        try Data(repeating: 0x59, count: validShard2Data.count).write(to: shard2)

        let localReport = MTPLXModelOption.verifyPackIntegrity(
            at: pack.path,
            expectedRepoID: "Example/CurrentCorrupt",
            verifySafetensorsHeaders: true
        )
        XCTAssertFalse(localReport.isValid)
        XCTAssertEqual(localReport.repairableRelativeFiles, ["model-00002-of-00002.safetensors"])

        let validCopy = root.appendingPathComponent("valid-shard2.safetensors")
        try validShard2Data.write(to: validCopy)
        let argvLog = root.appendingPathComponent("argv.log")
        let cli = root.appendingPathComponent("fake-mtplx")
        try """
        #!/bin/sh
        printf '%s\\n' "$*" >> '\(argvLog.path)'
        /bin/cp '\(validCopy.path)' '\(shard2.path)'
        echo '{"event":"complete","size_bytes":100,"total_bytes":100}'
        exit 0
        """.write(to: cli, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: cli.path)

        let row = ModelUpdateInfo(
            repoID: "Example/CurrentCorrupt",
            path: pack.path,
            state: "current",
            localRevision: "abc123",
            remoteRevision: "abc123",
            isPrimary: true
        )
        let downloader = ModelDownloader(
            processEnvironment: ["HOME": root.path, "PATH": "/usr/bin:/bin"],
            modelCacheRoot: root,
            executableOverride: cli
        )
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: downloader,
            modelUpdateChecker: { [row] }
        )
        await store.refreshModelUpdates(force: true)
        store.setPackIntegrityReport(localReport, forPath: pack.path)

        XCTAssertTrue(store.isPackRepairNeeded(row))
        XCTAssertEqual(store.repairableModelPacks, [row])

        store.updateModelPack(row)
        XCTAssertEqual(store.modelPackTransfer, ModelPackTransfer(packID: row.id, kind: .repair))
        let deadline = Date().addingTimeInterval(5)
        while store.modelPackTransfer?.isRunning == true && Date() < deadline {  // the pack is checked after its download
            try await Task.sleep(nanoseconds: 25_000_000)
        }

        let logged = try String(contentsOf: argvLog, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertEqual(
            logged,
            "models --update Example/CurrentCorrupt --progress-json --installed-path \(pack.path) --cache-dir \(root.path) --repair-file model-00002-of-00002.safetensors"
        )
        XCTAssertNil(store.modelPackTransfer)
        let canonical = ModelLibrary.canonicalURL(for: pack.path).path
        XCTAssertNil(store.packIntegrityReports[canonical])
    }

    func testBlockDrafterVerificationValidMissingConfigAndCorruptHeader() throws {
        // (a) Valid `block_drafter/` passes both verifyOptionalDrafter and verifyPackIntegrity.
        let pack = temporaryDirectory().appendingPathComponent("Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack, repoID: "Example/Qwen4-BlockDrafter", includeDrafter: false)
        let blockDrafterDir = pack.appendingPathComponent("block_drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: blockDrafterDir, withIntermediateDirectories: true)
        let configURL = blockDrafterDir.appendingPathComponent("config.json")
        let weightsURL = blockDrafterDir.appendingPathComponent("model.safetensors")
        let validWeights = try makeSafetensorsData(tensors: [("draft.weight", "BF16", [2, 2], 8)])
        try Data(#"{"model_type":"dflash2"}"#.utf8).write(to: configURL)
        try validWeights.write(to: weightsURL)

        let directValid = MTPLXModelOption.verifyOptionalDrafter(at: blockDrafterDir.path)
        XCTAssertTrue(directValid.isValid, "Expected valid block_drafter, got: \(directValid.issues)")
        let packValid = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/Qwen4-BlockDrafter")
        XCTAssertTrue(packValid.isValid, "Expected pack with valid block_drafter to pass, got: \(packValid.issues)")
        XCTAssertTrue(packValid.checkedOptionalDrafter)
        XCTAssertEqual(packValid.checkedWeightShards, 3)

        // (b) `block_drafter/` missing `config.json` fails even with valid weights.
        try FileManager.default.removeItem(at: configURL)
        let directMissingConfig = MTPLXModelOption.verifyOptionalDrafter(at: blockDrafterDir.path)
        XCTAssertFalse(directMissingConfig.isValid)
        XCTAssertTrue(directMissingConfig.issues.contains { $0.kind == .corruptDrafter && $0.file == "config.json" })
        let packMissingConfig = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/Qwen4-BlockDrafter")
        XCTAssertFalse(packMissingConfig.isValid)
        XCTAssertTrue(packMissingConfig.issues.contains { $0.kind == .corruptDrafter && $0.file == "block_drafter/config.json" })

        // (d) Corrupt weight header in `block_drafter/` fails offline pack verification and localBrokenInstallReport.
        try Data(#"{"model_type":"dflash2"}"#.utf8).write(to: configURL)
        try Data("<html>corrupt-block-drafter</html>".utf8).write(to: weightsURL)
        let packCorrupt = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/Qwen4-BlockDrafter")
        XCTAssertFalse(packCorrupt.isValid)
        XCTAssertTrue(packCorrupt.issues.contains { $0.kind == .corruptDrafter && $0.file == "block_drafter/model.safetensors" })

        let option = MTPLXModelOption(
            id: "test-qwen4-block-drafter",
            displayName: "Test Qwen4",
            shortName: "Qwen4",
            detail: "Test pack",
            hfModelID: "Example/Qwen4-BlockDrafter",
            localCandidates: [pack.path],
            sizeBytes: 1_000,
            peakMemoryGiB: 1
        )
        let brokenReport = option.localBrokenInstallReport(in: ModelLibrary(primaryDirectory: pack.deletingLastPathComponent().path))
        XCTAssertNotNil(brokenReport)
        XCTAssertTrue(brokenReport?.issues.contains { $0.kind == .corruptDrafter && $0.file == "block_drafter/model.safetensors" } ?? false)
    }

    @MainActor
    func testBackendStoreDrafterInstallVerifiesResolvedBlockDrafterTargetAndRejectsMissingOrCorrupt() async throws {
        let root = temporaryDirectory()
        let pack = root.appendingPathComponent("Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack, repoID: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed")
        let blockDrafterDir = pack.appendingPathComponent("block_drafter", isDirectory: true)

        let makeRow: @Sendable (Bool) -> ModelUpdateInfo = { installed in
            ModelUpdateInfo(
                repoID: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
                path: pack.path,
                state: "current",
                isPrimary: true,
                optionalDrafter: OptionalDrafterInfo(
                    available: true,
                    installed: installed,
                    kind: "block_drafter",
                    repoID: "RadixArk/Qwen4-35B-A3B-Dflash2",
                    approxBytes: 790_333_844,
                    targetSubdir: "block_drafter",
                    targetPath: blockDrafterDir.path,
                    defaultInLossless: true
                )
            )
        }

        func runInstall(cliBody: String, name: String) async throws -> MTPLXBackendStore {
            let script = root.appendingPathComponent("fake-mtplx-\(name)")
            try """
            #!/bin/sh
            \(cliBody)
            echo '{"event":"complete","size_bytes":20,"total_bytes":20}'
            exit 0
            """.write(to: script, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
            let row = makeRow(false)
            let downloader = ModelDownloader(
                processEnvironment: ["HOME": root.path, "PATH": "/usr/bin:/bin"],
                modelCacheRoot: root,
                executableOverride: script
            )
            let store = MTPLXBackendStore(
                configuration: MTPLXAppConfiguration(model: pack.path),
                settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings-\(name).json")),
                modelDownloader: downloader,
                modelUpdateChecker: { [row] }
            )
            await store.refreshModelUpdates(force: true)
            store.installFasterDrafter(for: row)
            let deadline = Date().addingTimeInterval(5)
            while store.modelPackTransfer?.isRunning == true && Date() < deadline {  // the pack is checked after its download
                try await Task.sleep(nanoseconds: 25_000_000)
            }
            return store
        }

        // (c) Missing `block_drafter/` after `.completed` must FAIL and leave `installed == false`.
        let missingStore = try await runInstall(cliBody: "", name: "missing")
        XCTAssertEqual(missingStore.modelUpdates.first?.optionalDrafter?.installed, false)
        let missingFailure = try XCTUnwrap(missingStore.modelPackTransfer?.failure)
        XCTAssertTrue(missingFailure.contains("drafter folder is missing"), missingFailure)

        // (d) Corrupt weight header in `block_drafter/` (with no `drafter/` dir) must FAIL.
        let corruptStore = try await runInstall(
            cliBody: """
            /bin/mkdir -p '\(blockDrafterDir.path)'
            printf '{"model_type":"dflash2"}' > '\(blockDrafterDir.path)/config.json'
            printf '<html>corrupt</html>' > '\(blockDrafterDir.path)/model.safetensors'
            """,
            name: "corrupt"
        )
        XCTAssertEqual(corruptStore.modelUpdates.first?.optionalDrafter?.installed, false)
        let corruptFailure = try XCTUnwrap(corruptStore.modelPackTransfer?.failure)
        XCTAssertTrue(corruptFailure.contains("model.safetensors"), corruptFailure)

        // (b) Missing `config.json` in `block_drafter/` must FAIL.
        try? FileManager.default.removeItem(at: blockDrafterDir)
        let validWeights = try makeSafetensorsData(tensors: [("draft.weight", "BF16", [2, 2], 8)])
        let validWeightsCopy = root.appendingPathComponent("valid-drafter.safetensors")
        try validWeights.write(to: validWeightsCopy)
        let missingConfigStore = try await runInstall(
            cliBody: """
            /bin/mkdir -p '\(blockDrafterDir.path)'
            /bin/cp '\(validWeightsCopy.path)' '\(blockDrafterDir.path)/model.safetensors'
            """,
            name: "no-config"
        )
        XCTAssertEqual(missingConfigStore.modelUpdates.first?.optionalDrafter?.installed, false)
        let noConfigFailure = try XCTUnwrap(missingConfigStore.modelPackTransfer?.failure)
        XCTAssertTrue(noConfigFailure.contains("config.json"), noConfigFailure)

        // (a) Valid `block_drafter/` with config.json + valid safetensors succeeds and sets installed == true.
        try? FileManager.default.removeItem(at: blockDrafterDir)
        let validScript = root.appendingPathComponent("fake-mtplx-valid")
        try """
        #!/bin/sh
        /bin/mkdir -p '\(blockDrafterDir.path)'
        printf '{"model_type":"dflash2"}' > '\(blockDrafterDir.path)/config.json'
        /bin/cp '\(validWeightsCopy.path)' '\(blockDrafterDir.path)/model.safetensors'
        echo '{"event":"complete","size_bytes":20,"total_bytes":20}'
        exit 0
        """.write(to: validScript, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: validScript.path)
        let validSeed = makeRow(false)
        let validDownloader = ModelDownloader(
            processEnvironment: ["HOME": root.path, "PATH": "/usr/bin:/bin"],
            modelCacheRoot: root,
            executableOverride: validScript
        )
        let validStore = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings-valid.json")),
            modelDownloader: validDownloader,
            modelUpdateChecker: {
                let exists = FileManager.default.fileExists(atPath: blockDrafterDir.appendingPathComponent("config.json").path)
                return [makeRow(exists)]
            }
        )
        await validStore.refreshModelUpdates(force: true)
        validStore.installFasterDrafter(for: validSeed)
        let deadline = Date().addingTimeInterval(5)
        while validStore.modelPackTransfer?.isRunning == true && Date() < deadline {  // the pack is checked after its download
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        XCTAssertNil(validStore.modelPackTransfer)
        XCTAssertEqual(validStore.modelUpdates.first?.optionalDrafter?.installed, true)
    }

    @MainActor
    func testCorruptOptionalDrafterRepairsViaInstallDrafterInOnboardingAndPicker() async throws {
        let root = temporaryDirectory()
        let modelsRoot = root.appendingPathComponent("models", isDirectory: true)
        let repoID = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality"
        let pack = modelsRoot.appendingPathComponent("Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack, repoID: repoID)
        // Satisfy official Qwen MTPLX payload requirements (mtplx_runtime.json + mtp.safetensors).
        let runtimeData = Data(#"{"arch_id":"qwen4-next","mtp_depth_default":2}"#.utf8)
        let mtpData = try makeSafetensorsData(tensors: [("mtp.fc.weight", "BF16", [2, 2], 8)])
        try runtimeData.write(to: pack.appendingPathComponent("mtplx_runtime.json"))
        try mtpData.write(to: pack.appendingPathComponent("mtp.safetensors"))
        // Remove `.mtplx-source.json` so extra Qwen payload files are checked directly without rewriting marker.
        try FileManager.default.removeItem(at: pack.appendingPathComponent(".mtplx-source.json"))

        let blockDrafterDir = pack.appendingPathComponent("block_drafter", isDirectory: true)
        try FileManager.default.createDirectory(at: blockDrafterDir, withIntermediateDirectories: true)
        let validDrafterWeights = try makeSafetensorsData(tensors: [("draft.weight", "BF16", [2, 2], 8)])
        try Data("{corrupt-json".utf8).write(to: blockDrafterDir.appendingPathComponent("config.json"))
        try validDrafterWeights.write(to: blockDrafterDir.appendingPathComponent("model.safetensors"))

        // 1. Report exposes drafter-only flags cleanly with empty main-pack repair list.
        let report = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: repoID)
        XCTAssertFalse(report.isValid)
        XCTAssertTrue(report.hasCorruptOptionalDrafter)
        XCTAssertTrue(report.isOptionalDrafterOnlyFailure)
        XCTAssertTrue(report.repairableRelativeFiles.isEmpty)

        // 2. Onboarding Retry runs `models --install-drafter <pack>` and re-verifies before advancing.
        let validConfigCopy = root.appendingPathComponent("valid-drafter-config.json")
        try Data(#"{"model_type":"dflash2"}"#.utf8).write(to: validConfigCopy)
        let onboardingArgvLog = root.appendingPathComponent("onboarding-argv.log")
        let cli = root.appendingPathComponent("fake-mtplx-drafter-repair")
        try """
        #!/bin/sh
        printf '%s\\n' "$*" >> '\(onboardingArgvLog.path)'
        /bin/cp '\(validConfigCopy.path)' '\(blockDrafterDir.path)/config.json'
        echo '{"event":"complete","size_bytes":20,"total_bytes":20}'
        exit 0
        """.write(to: cli, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: cli.path)

        let downloader = ModelDownloader(
            processEnvironment: ["HOME": root.path, "PATH": "/usr/bin:/bin"],
            modelCacheRoot: modelsRoot,
            executableOverride: cli
        )
        let orchestrator = OnboardingOrchestrator(
            modelDownloader: downloader,
            modelLibrary: ModelLibrary(primaryDirectory: modelsRoot.path),
            initialState: OnboardingFeatureState(
                step: .download,
                pick: .other(hfRepo: repoID)
            )
        )
        orchestrator.handleDownloadEvent(.complete(bytesOnDisk: 100, path: pack.path))
        XCTAssertEqual(orchestrator.state.step, .download)
        XCTAssertEqual(orchestrator.lastIntegrityReport?.isOptionalDrafterOnlyFailure, true)
        XCTAssertEqual(orchestrator.pendingDrafterRepairPackPath, pack.path)
        XCTAssertTrue(orchestrator.pendingRepairFiles.isEmpty)

        orchestrator.startDownload()
        let onboardingDeadline = Date().addingTimeInterval(5)
        while orchestrator.isDownloading && Date() < onboardingDeadline {
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        let onboardingLogged = try String(contentsOf: onboardingArgvLog, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertEqual(
            onboardingLogged,
            "models --install-drafter \(pack.path) --progress-json --cache-dir \(modelsRoot.path)"
        )
        XCTAssertEqual(orchestrator.state.step, .tune)
        XCTAssertNil(orchestrator.lastIntegrityReport)
        XCTAssertNil(orchestrator.pendingDrafterRepairPackPath)

        // 3. Picker / store allows drafter repair even when stale check metadata reports installed == true.
        try Data("{corrupt-again".utf8).write(to: blockDrafterDir.appendingPathComponent("config.json"))
        let corruptAgainReport = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: repoID)
        XCTAssertTrue(corruptAgainReport.isOptionalDrafterOnlyFailure)

        let pickerArgvLog = root.appendingPathComponent("picker-argv.log")
        let pickerCLI = root.appendingPathComponent("fake-mtplx-picker-drafter-repair")
        try """
        #!/bin/sh
        printf '%s\\n' "$*" >> '\(pickerArgvLog.path)'
        /bin/cp '\(validConfigCopy.path)' '\(blockDrafterDir.path)/config.json'
        echo '{"event":"complete","size_bytes":20,"total_bytes":20}'
        exit 0
        """.write(to: pickerCLI, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: pickerCLI.path)

        let staleInstalledRow = ModelUpdateInfo(
            repoID: repoID,
            path: pack.path,
            state: "current",
            isPrimary: true,
            optionalDrafter: OptionalDrafterInfo(
                available: true,
                installed: true,
                kind: "block_drafter",
                repoID: "RadixArk/Qwen4-35B-A3B-Dflash2",
                approxBytes: 790_333_844,
                targetSubdir: "block_drafter",
                targetPath: blockDrafterDir.path,
                defaultInLossless: true
            )
        )
        let pickerDownloader = ModelDownloader(
            processEnvironment: ["HOME": root.path, "PATH": "/usr/bin:/bin"],
            modelCacheRoot: modelsRoot,
            executableOverride: pickerCLI
        )
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: pack.path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("picker-settings.json")),
            modelDownloader: pickerDownloader,
            modelUpdateChecker: { [staleInstalledRow] }
        )
        await store.refreshModelUpdates(force: true)
        store.setPackIntegrityReport(corruptAgainReport, forPath: pack.path)

        XCTAssertTrue(store.hasCorruptOptionalDrafter(for: staleInstalledRow))
        XCTAssertTrue(store.isDrafterInstallableOrRepairable(for: staleInstalledRow))
        XCTAssertTrue(store.isPackRepairNeeded(staleInstalledRow))
        XCTAssertEqual(store.modelUpdates.first?.optionalDrafter?.installed, false)
        XCTAssertNotEqual(
            FasterDrafterState.resolve(
                check: staleInstalledRow,
                transfer: nil,
                status: nil,
                drafterCorrupt: true
            ),
            .installed
        )

        // Clicking Repair (`updateModelPack`) routes drafter-only failures straight to `--install-drafter`.
        store.updateModelPack(staleInstalledRow)
        XCTAssertEqual(store.modelPackTransfer, ModelPackTransfer(packID: staleInstalledRow.id, kind: .drafter))
        let pickerDeadline = Date().addingTimeInterval(5)
        while store.modelPackTransfer?.isRunning == true && Date() < pickerDeadline {  // the pack is checked after its download
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        let pickerLogged = try String(contentsOf: pickerArgvLog, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertEqual(
            pickerLogged,
            "models --install-drafter \(pack.path) --progress-json --cache-dir \(modelsRoot.path)"
        )
        let canonicalPack = ModelLibrary.canonicalURL(for: pack.path).path
        XCTAssertNil(store.packIntegrityReports[canonicalPack])
        XCTAssertNil(store.modelPackTransfer)
        XCTAssertEqual(store.modelUpdates.first?.optionalDrafter?.installed, true)
    }

    func testMissingIndexedTensorIncludesWeightIndexAndExcludesUnpublishedRuntimeJSON() throws {
        let pack = temporaryDirectory().appendingPathComponent("Example--BadIndexAndLocalRuntime", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack, repoID: "Example/BadIndexAndLocalRuntime")

        // Rewrite `model.safetensors.index.json` with a wrong tensor name (preserving shard 2 healthy on disk).
        let badIndexObj: [String: Any] = [
            "weight_map": [
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "lm_head.wrong_key": "model-00002-of-00002.safetensors",
            ],
        ]
        let badIndexData = try JSONSerialization.data(withJSONObject: badIndexObj, options: [.sortedKeys])
        try badIndexData.write(to: pack.appendingPathComponent("model.safetensors.index.json"))

        // Update `.mtplx-source.json` so the index matches the recorded byte size (simulating same-size wrong index)
        // and intentionally omit `mtplx_runtime.json` from the published manifest.
        let configSize = try Data(contentsOf: pack.appendingPathComponent("config.json")).count
        let tokSize = try Data(contentsOf: pack.appendingPathComponent("tokenizer.json")).count
        let s1Size = try Data(contentsOf: pack.appendingPathComponent("model-00001-of-00002.safetensors")).count
        let s2Size = try Data(contentsOf: pack.appendingPathComponent("model-00002-of-00002.safetensors")).count
        let sourceMarker: [String: Any] = [
            "repo_id": "Example/BadIndexAndLocalRuntime",
            "files": [
                "config.json": ["size": configSize],
                "tokenizer.json": ["size": tokSize],
                "model.safetensors.index.json": ["size": badIndexData.count],
                "model-00001-of-00002.safetensors": ["size": s1Size],
                "model-00002-of-00002.safetensors": ["size": s2Size],
            ],
        ]
        try JSONSerialization.data(withJSONObject: sourceMarker, options: [.sortedKeys])
            .write(to: pack.appendingPathComponent(".mtplx-source.json"))

        // Add an invalid local-only `mtplx_runtime.json` not listed in `.mtplx-source.json`.
        try Data("{not-json".utf8).write(to: pack.appendingPathComponent("mtplx_runtime.json"))

        let report = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/BadIndexAndLocalRuntime")
        XCTAssertFalse(report.isValid)
        XCTAssertTrue(report.issues.contains { $0.kind == .corruptJSON && $0.file == "mtplx_runtime.json" })
        XCTAssertEqual(
            report.repairableRelativeFiles,
            [
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
            ],
            "Missing indexed tensor must repair BOTH shard and index, and exclude unpublished mtplx_runtime.json"
        )

        // Contrast: when `.mtplx-source.json` DOES publish `mtplx_runtime.json`, it IS repairable.
        var publishedMarker = sourceMarker
        var publishedFiles = (publishedMarker["files"] as? [String: Any]) ?? [:]
        publishedFiles["mtplx_runtime.json"] = ["size": Data("{not-json".utf8).count]
        publishedMarker["files"] = publishedFiles
        try JSONSerialization.data(withJSONObject: publishedMarker, options: [.sortedKeys])
            .write(to: pack.appendingPathComponent(".mtplx-source.json"))

        let publishedReport = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/BadIndexAndLocalRuntime")
        XCTAssertTrue(publishedReport.repairableRelativeFiles.contains("mtplx_runtime.json"))
        XCTAssertTrue(publishedReport.repairableRelativeFiles.contains("model.safetensors.index.json"))
        XCTAssertTrue(publishedReport.repairableRelativeFiles.contains("model-00002-of-00002.safetensors"))
    }

    func testObsoletePartialFromSupersededShardLayoutIgnoredWhileCurrentMissingShardFails() throws {
        let pack = temporaryDirectory().appendingPathComponent("Example--NineShardPack", isDirectory: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)

        let configData = Data(#"{"model_type":"qwen3_5_moe","hidden_size":2048}"#.utf8)
        let tokenizerData = Data(#"{"version":"1.0"}"#.utf8)
        try configData.write(to: pack.appendingPathComponent("config.json"))
        try tokenizerData.write(to: pack.appendingPathComponent("tokenizer.json"))

        var weightMap: [String: String] = [:]
        var manifestFiles: [String: [String: Int]] = [
            "config.json": ["size": configData.count],
            "tokenizer.json": ["size": tokenizerData.count],
        ]
        for shardIndex in 1...9 {
            let shardName = String(format: "model-%05d-of-00009.safetensors", shardIndex)
            let tensorName = "model.layers.\(shardIndex).weight"
            let shardData = try makeSafetensorsData(tensors: [(tensorName, "BF16", [2, 2], 8)])
            try shardData.write(to: pack.appendingPathComponent(shardName))
            weightMap[tensorName] = shardName
            manifestFiles[shardName] = ["size": shardData.count]
        }
        let indexData = try JSONSerialization.data(
            withJSONObject: ["weight_map": weightMap],
            options: [.sortedKeys]
        )
        try indexData.write(to: pack.appendingPathComponent("model.safetensors.index.json"))
        manifestFiles["model.safetensors.index.json"] = ["size": indexData.count]

        // Obsolete partial from a previous 10-shard layout.
        let obsoletePartial = pack.appendingPathComponent("model-00010-of-00010.safetensors.incomplete")
        try Data(repeating: 0x05, count: 32).write(to: obsoletePartial)

        // Valid without `.mtplx-source.json` (index alone defines expected shards).
        XCTAssertTrue(MTPLXModelOption.incompleteTopLevelFiles(at: pack).isEmpty)
        XCTAssertTrue(MTPLXModelOption.hasCompleteModelDirectory(at: pack))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: pack.path))
        XCTAssertTrue(MTPLXModelOption.verifyPackIntegrity(at: pack.path).isValid)

        // Valid with `.mtplx-source.json` too.
        let markerData = try JSONSerialization.data(
            withJSONObject: ["repo_id": "Example/NineShardPack", "files": manifestFiles],
            options: [.sortedKeys]
        )
        try markerData.write(to: pack.appendingPathComponent(".mtplx-source.json"))
        XCTAssertTrue(MTPLXModelOption.incompleteTopLevelFiles(at: pack).isEmpty)
        XCTAssertTrue(MTPLXModelOption.hasCompleteModelDirectory(at: pack))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: pack.path, expectedRepoID: "Example/NineShardPack"))
        XCTAssertTrue(MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/NineShardPack").isValid)

        // Active `.mtplx-transfer.json` still fails even when all 9 shards landed.
        let transferMarker = pack.appendingPathComponent(".mtplx-transfer.json")
        try Data("{}".utf8).write(to: transferMarker)
        XCTAssertFalse(MTPLXModelOption.hasCompleteModelDirectory(at: pack))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: pack.path, expectedRepoID: "Example/NineShardPack"))
        XCTAssertFalse(MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/NineShardPack").isValid)
        try FileManager.default.removeItem(at: transferMarker)

        // Missing current shard 9 + `model-00009-of-00009.safetensors.incomplete` must FAIL.
        try FileManager.default.removeItem(at: pack.appendingPathComponent("model-00009-of-00009.safetensors"))
        try Data(repeating: 0x06, count: 32).write(
            to: pack.appendingPathComponent("model-00009-of-00009.safetensors.incomplete")
        )
        XCTAssertTrue(
            MTPLXModelOption.incompleteTopLevelFiles(at: pack)
                .contains("model-00009-of-00009.safetensors.incomplete")
        )
        XCTAssertFalse(MTPLXModelOption.hasCompleteModelDirectory(at: pack))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: pack.path, expectedRepoID: "Example/NineShardPack"))
        let missingShardReport = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: "Example/NineShardPack")
        XCTAssertFalse(missingShardReport.isValid)
        XCTAssertTrue(
            missingShardReport.issues.contains {
                $0.kind == .incompleteTransfer && $0.file == "model-00009-of-00009.safetensors.incomplete"
            }
        )
    }

    func testPairBundleWithRootTransferMarkerIsRejectedAsIncomplete() throws {
        let pack = temporaryDirectory().appendingPathComponent("Youssofal--Gemma4-MTPLX-Optimized-Speed", isDirectory: true)
        let target = pack.appendingPathComponent("target", isDirectory: true)
        let assistant = pack.appendingPathComponent("assistant", isDirectory: true)
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: assistant, withIntermediateDirectories: true)
        try Data(#"{"target":"target","assistant":"assistant"}"#.utf8)
            .write(to: pack.appendingPathComponent("mtplx_pair.json"))

        let validWeights = try makeSafetensorsData(tensors: [("model.embed_tokens.weight", "BF16", [2, 2], 8)])
        for subDir in [target, assistant] {
            try Data(#"{"model_type":"gemma4"}"#.utf8).write(to: subDir.appendingPathComponent("config.json"))
            try Data(#"{"version":"1.0"}"#.utf8).write(to: subDir.appendingPathComponent("tokenizer.json"))
            try validWeights.write(to: subDir.appendingPathComponent("model.safetensors"))
        }

        // Complete pair bundle without transfer marker is valid.
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: pack.path))
        XCTAssertTrue(MTPLXModelOption.verifyPackIntegrity(at: pack.path).isValid)

        // Adding a pack-root `.mtplx-transfer.json` must reject the pair bundle immediately.
        let transferMarker = pack.appendingPathComponent(".mtplx-transfer.json")
        try Data("{}".utf8).write(to: transferMarker)
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: pack.path))
        XCTAssertFalse(MTPLXModelOption.hasCompleteModelDirectory(at: pack))
        let report = MTPLXModelOption.verifyPackIntegrity(at: pack.path)
        XCTAssertFalse(report.isValid)
        XCTAssertTrue(report.issues.contains { $0.kind == .incompleteTransfer && $0.file == ".mtplx-transfer.json" })
    }

    func testMarkerlessOfficialQwen4CorruptRuntimeJSONIsRepairableWhileManifestOmissionExcludesIt() throws {
        let repoID = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality"
        let pack = temporaryDirectory().appendingPathComponent(
            "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality",
            isDirectory: true
        )
        _ = try makeHealthyShardedPack(at: pack, repoID: repoID)
        let mtpData = try makeSafetensorsData(tensors: [("mtp.fc.weight", "BF16", [2, 2], 8)])
        try mtpData.write(to: pack.appendingPathComponent("mtp.safetensors"))
        // Remove `.mtplx-source.json` to match markerless official Qwen4 installs.
        try FileManager.default.removeItem(at: pack.appendingPathComponent(".mtplx-source.json"))
        try Data("{corrupt-runtime".utf8).write(to: pack.appendingPathComponent("mtplx_runtime.json"))

        let markerlessReport = MTPLXModelOption.verifyPackIntegrity(at: pack.path, expectedRepoID: repoID)
        XCTAssertFalse(markerlessReport.isValid)
        XCTAssertEqual(markerlessReport.repairableRelativeFiles, ["mtplx_runtime.json"])

        // When `.mtplx-source.json` explicitly lists published files and omits `mtplx_runtime.json`,
        // treat it as local-only and exclude it from remote repair targets.
        let nonQwenPack = temporaryDirectory().appendingPathComponent("Example--LocalOnlyRuntime", isDirectory: true)
        _ = try makeHealthyShardedPack(at: nonQwenPack, repoID: "Example/LocalOnlyRuntime")
        try Data("{corrupt-local-runtime".utf8).write(to: nonQwenPack.appendingPathComponent("mtplx_runtime.json"))
        let localOnlyReport = MTPLXModelOption.verifyPackIntegrity(
            at: nonQwenPack.path,
            expectedRepoID: "Example/LocalOnlyRuntime"
        )
        XCTAssertFalse(localOnlyReport.isValid)
        XCTAssertTrue(localOnlyReport.repairableRelativeFiles.isEmpty)
        let runtimeIssue = try XCTUnwrap(localOnlyReport.issues.first { $0.file == "mtplx_runtime.json" })
        XCTAssertFalse(runtimeIssue.isRemoteRepairable)
        XCTAssertTrue(runtimeIssue.detail.contains("local-only"), runtimeIssue.detail)
        XCTAssertFalse(
            localOnlyReport.recoveryMessage.contains("Retry"),
            "Local-only corrupt JSON must not prompt Retry: \(localOnlyReport.recoveryMessage)"
        )
        XCTAssertTrue(
            localOnlyReport.recoveryMessage.contains("Fix or remove the local file manually"),
            localOnlyReport.recoveryMessage
        )

        // Local-only 0-byte `mtplx_runtime.json` also must not prompt Retry.
        try Data().write(to: nonQwenPack.appendingPathComponent("mtplx_runtime.json"))
        let localOnlyEmptyReport = MTPLXModelOption.verifyPackIntegrity(
            at: nonQwenPack.path,
            expectedRepoID: "Example/LocalOnlyRuntime"
        )
        XCTAssertFalse(localOnlyEmptyReport.isValid)
        XCTAssertTrue(localOnlyEmptyReport.repairableRelativeFiles.isEmpty)
        XCTAssertFalse(
            localOnlyEmptyReport.recoveryMessage.contains("Retry"),
            "Local-only empty file must not prompt Retry: \(localOnlyEmptyReport.recoveryMessage)"
        )

        // Contrast: remote-repairable markerless official Qwen4 runtime JSON still offers Retry.
        XCTAssertTrue(
            markerlessReport.recoveryMessage.contains("Press Retry to repair the corrupted files."),
            markerlessReport.recoveryMessage
        )
    }

    func testStaleIndexNamingUnpublishedShardRepairsOnlyIndex() throws {
        let pack = temporaryDirectory().appendingPathComponent("Example--StaleIndexShard", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack, repoID: "Example/StaleIndexShard")

        // Overwrite `model.safetensors.index.json` with a same-length stale index naming
        // an unpublished `model-00003-of-00003.safetensors` while both published 2-shard files stay intact.
        let origIndexData = try Data(contentsOf: pack.appendingPathComponent("model.safetensors.index.json"))
        let origIndexText = try XCTUnwrap(String(data: origIndexData, encoding: .utf8))
        let staleIndexText = origIndexText.replacingOccurrences(
            of: "model-00002-of-00002.safetensors",
            with: "model-00003-of-00003.safetensors"
        )
        XCTAssertEqual(staleIndexText.utf8.count, origIndexData.count)
        try Data(staleIndexText.utf8).write(to: pack.appendingPathComponent("model.safetensors.index.json"))

        // 1. With `.mtplx-source.json` publishing the 2-shard layout + index: repair ONLY the index.
        let withMarker = MTPLXModelOption.verifyPackIntegrity(
            at: pack.path,
            expectedRepoID: "Example/StaleIndexShard"
        )
        XCTAssertFalse(withMarker.isValid)
        XCTAssertEqual(withMarker.repairableRelativeFiles, ["model.safetensors.index.json"])

        // 2. Without `.mtplx-source.json`, the complete on-disk 2-shard layout still points repair at the index.
        try FileManager.default.removeItem(at: pack.appendingPathComponent(".mtplx-source.json"))
        let markerless = MTPLXModelOption.verifyPackIntegrity(
            at: pack.path,
            expectedRepoID: "Example/StaleIndexShard"
        )
        XCTAssertFalse(markerless.isValid)
        XCTAssertEqual(markerless.repairableRelativeFiles, ["model.safetensors.index.json"])

        // 3. Contrast: when the index is valid and a published shard is genuinely missing, repair that shard.
        try origIndexData.write(to: pack.appendingPathComponent("model.safetensors.index.json"))
        try FileManager.default.removeItem(at: pack.appendingPathComponent("model-00002-of-00002.safetensors"))
        let genuineMissing = MTPLXModelOption.verifyPackIntegrity(
            at: pack.path,
            expectedRepoID: "Example/StaleIndexShard"
        )
        XCTAssertFalse(genuineMissing.isValid)
        XCTAssertEqual(genuineMissing.repairableRelativeFiles, ["model-00002-of-00002.safetensors"])
    }
}
