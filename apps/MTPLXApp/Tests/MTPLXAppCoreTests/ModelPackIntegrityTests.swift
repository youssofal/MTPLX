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

        // Now test dangling `.incomplete` file and `.mtplx-transfer.json` on a healthy pack.
        let pack2 = temporaryDirectory().appendingPathComponent("Example--IncompleteMarker", isDirectory: true)
        _ = try makeHealthyShardedPack(at: pack2)
        try Data(count: 64).write(to: pack2.appendingPathComponent("model-00002-of-00002.safetensors.incomplete"))
        try Data("{}".utf8).write(to: pack2.appendingPathComponent(".mtplx-transfer.json"))

        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: pack2.path))
        let partialReport = MTPLXModelOption.verifyPackIntegrity(at: pack2.path)
        XCTAssertFalse(partialReport.isValid)
        XCTAssertTrue(partialReport.issues.contains { $0.kind == .incompleteTransfer && $0.file == ".mtplx-transfer.json" })
        XCTAssertTrue(partialReport.issues.contains { $0.kind == .incompleteTransfer && $0.file == "model-00002-of-00002.safetensors.incomplete" })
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
        while store.modelPackUpdatingRepoID != nil && Date() < deadline {
            try await Task.sleep(nanoseconds: 25_000_000)
        }

        XCTAssertEqual(store.modelUpdates.first?.optionalDrafter?.installed, false)
        let failure = try XCTUnwrap(store.modelPackTransfer?.failure)
        XCTAssertTrue(failure.contains("integrity verification"), failure)
        XCTAssertNil(store.modelPackUpdateNeedsRestart)
    }
}
