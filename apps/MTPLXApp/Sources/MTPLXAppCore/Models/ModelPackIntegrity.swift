import Foundation

public enum ModelPackIntegrityIssueKind: String, Equatable, Sendable {
    case missingDirectory
    case repoMismatch
    case identityMismatch
    case incompleteTransfer
    case missingFile
    case emptyFile
    case sizeMismatch
    case corruptJSON
    case corruptSafetensors
    case corruptDrafter
}

public struct ModelPackIntegrityIssue: Equatable, Sendable {
    public let kind: ModelPackIntegrityIssueKind
    public let file: String?
    public let detail: String

    public init(kind: ModelPackIntegrityIssueKind, file: String? = nil, detail: String) {
        self.kind = kind
        self.file = file
        self.detail = detail
    }
}

public struct ModelPackIntegrityReport: Equatable, Sendable {
    public let directory: String
    public let expectedRepoID: String?
    public let checkedWeightShards: Int
    public let checkedOptionalDrafter: Bool
    public let issues: [ModelPackIntegrityIssue]

    public init(
        directory: String,
        expectedRepoID: String? = nil,
        checkedWeightShards: Int = 0,
        checkedOptionalDrafter: Bool = false,
        issues: [ModelPackIntegrityIssue]
    ) {
        self.directory = directory
        self.expectedRepoID = expectedRepoID
        self.checkedWeightShards = checkedWeightShards
        self.checkedOptionalDrafter = checkedOptionalDrafter
        self.issues = issues
    }

    public var isValid: Bool { issues.isEmpty }

    public var summary: String {
        guard let first = issues.first else {
            return tr("All required model files verified.")
        }
        let head: String
        if let file = first.file, !file.isEmpty {
            head = "\(file): \(first.detail)"
        } else {
            head = first.detail
        }
        if issues.count > 1 {
            return "\(head) (+\(issues.count - 1) more)"
        }
        return head
    }

    public var recoveryMessage: String {
        guard !issues.isEmpty else { return "" }
        let kinds = Set(issues.map(\.kind))
        if kinds == [.corruptDrafter] {
            return tr(
                "The faster drafter download finished, but its files failed integrity verification (%@). Retry installing the drafter.",
                summary
            )
        }
        if kinds.contains(.repoMismatch) || kinds.contains(.identityMismatch) {
            return tr(
                "Download finished, but the model folder does not match the expected pack (%@). Press Retry or remove the folder to download again.",
                summary
            )
        }
        if kinds.contains(.sizeMismatch)
            || kinds.contains(.corruptSafetensors)
            || kinds.contains(.corruptJSON)
            || kinds.contains(.corruptDrafter)
        {
            return tr(
                "Download finished, but the downloaded model failed integrity verification (%@). Press Retry to repair the corrupted files.",
                summary
            )
        }
        let namedFiles = issues.compactMap(\.file).filter { !$0.isEmpty }
        if namedFiles.isEmpty {
            return tr("Download finished, but files the source repo ships are still missing from the model folder. Press Retry to resume the Hugging Face download.")
        }
        let preview = namedFiles.prefix(3).joined(separator: ", ")
        let suffix = namedFiles.count > 3 ? " (+\(namedFiles.count - 3) more)" : ""
        return tr(
            "Download finished, but files the source repo ships are still missing from the model folder (%@). Press Retry to resume the Hugging Face download.",
            "\(preview)\(suffix)"
        )
    }
}

extension MTPLXModelOption {
    /// Ceiling from the safetensors format specification (100 MiB) so malformed
    /// or non-safetensors files (e.g. HTML error pages, Git LFS pointers) fail
    /// closed immediately without allocating unbounded memory.
    static let safetensorsMaxHeaderBytes: UInt64 = 100 * 1024 * 1024

    /// Verifies that a local model folder is complete and structurally intact.
    ///
    /// Checks required config/tokenizer/index/sidecar files, `.mtplx-source.json`
    /// byte sizes, dangling `.incomplete` / `.mtplx-transfer.json` markers,
    /// pinned Laguna hashes, optional `drafter/` integrity, and (when
    /// `verifySafetensorsHeaders` is true) O(1) safetensors binary headers,
    /// tensor `data_offsets` payload bounds, and `weight_map` tensor coverage.
    /// Never hashes multi-GB weight payloads on disk.
    public static func verifyPackIntegrity(
        at directory: String,
        expectedRepoID: String? = nil,
        verifySafetensorsHeaders: Bool = true
    ) -> ModelPackIntegrityReport {
        let fm = FileManager.default
        let expanded = Self.expand(directory)
        let url = URL(fileURLWithPath: expanded, isDirectory: true)

        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else {
            return ModelPackIntegrityReport(
                directory: expanded,
                expectedRepoID: expectedRepoID,
                issues: [
                    ModelPackIntegrityIssue(
                        kind: .missingDirectory,
                        detail: "model folder does not exist on disk"
                    ),
                ]
            )
        }

        var issues: [ModelPackIntegrityIssue] = []
        var checkedShards = 0
        var checkedDrafter = false

        // 1. Reject dangling transfer markers or top-level partial shards.
        if fm.fileExists(atPath: url.appendingPathComponent(".mtplx-transfer.json").path) {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .incompleteTransfer,
                    file: ".mtplx-transfer.json",
                    detail: "download transfer marker was not finalized"
                )
            )
        }
        for partial in Self.incompleteTopLevelFiles(at: url) {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .incompleteTransfer,
                    file: partial,
                    detail: "partial download file still on disk"
                )
            )
        }

        // 2. Identity & repo provenance checks.
        let sourceMarkerPath = url.appendingPathComponent(".mtplx-source.json").path
        let sourceMarkerExists = fm.fileExists(atPath: sourceMarkerPath)
        let sourceMarker = Self.readJSONObject(at: sourceMarkerPath)
        if sourceMarkerExists && sourceMarker == nil {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .corruptJSON,
                    file: ".mtplx-source.json",
                    detail: "not valid JSON"
                )
            )
        }

        let explicitExpectedRepoID: String? = {
            guard let expectedRepoID else { return nil }
            let trimmed = expectedRepoID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, Self.canonicalFolderPath(trimmed) == nil else { return nil }
            return Self.normalizedHuggingFaceRepoID(trimmed)
        }()

        let effectiveRepoID = explicitExpectedRepoID ?? Self.inferredRepoID(
            at: url,
            directory: expanded,
            sourceMarker: sourceMarker
        )

        let expectedOfficial: MTPLXModelOption? = effectiveRepoID.flatMap { repoID in
            Self.officialCatalog.first { $0.nameMatches(repoID) }
        }

        if let expectedOfficial, let problem = expectedOfficial.packIdentityProblem(at: expanded) {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .identityMismatch,
                    file: "mtplx-pack.json",
                    detail: problem
                )
            )
        }

        if let effectiveRepoID,
           let recordedRepo = Self.stringValue(sourceMarker?["repo_id"])?
               .trimmingCharacters(in: .whitespacesAndNewlines),
           !recordedRepo.isEmpty,
           recordedRepo.lowercased() != effectiveRepoID.lowercased()
        {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .repoMismatch,
                    file: ".mtplx-source.json",
                    detail: "expected \(effectiveRepoID), found \(recordedRepo)"
                )
            )
        }

        // 3. Pair bundle (`mtplx_pair.json`: target + assistant sub-packs).
        let pairURL = url.appendingPathComponent("mtplx_pair.json")
        if fm.fileExists(atPath: pairURL.path) {
            if Self.readJSONObject(at: pairURL.path) == nil {
                issues.append(
                    ModelPackIntegrityIssue(
                        kind: .corruptJSON,
                        file: "mtplx_pair.json",
                        detail: "not valid JSON"
                    )
                )
            }
            for subName in ["target", "assistant"] {
                let subReport = Self.verifyPackIntegrity(
                    at: url.appendingPathComponent(subName, isDirectory: true).path,
                    expectedRepoID: nil,
                    verifySafetensorsHeaders: verifySafetensorsHeaders
                )
                checkedShards += subReport.checkedWeightShards
                for subIssue in subReport.issues {
                    let prefixed = subIssue.file.map { "\(subName)/\($0)" } ?? subName
                    issues.append(
                        ModelPackIntegrityIssue(
                            kind: subIssue.kind,
                            file: prefixed,
                            detail: subIssue.detail
                        )
                    )
                }
            }
            return ModelPackIntegrityReport(
                directory: expanded,
                expectedRepoID: effectiveRepoID,
                checkedWeightShards: checkedShards,
                checkedOptionalDrafter: false,
                issues: issues
            )
        }

        if expectedOfficial?.id == "gemma4-optimized-speed" {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .missingFile,
                    file: "mtplx_pair.json",
                    detail: "required pair manifest is missing"
                )
            )
        }

        // 4. Core config, runtime contract, and tokenizer files.
        let configURL = url.appendingPathComponent("config.json")
        if let size = Self.regularFileSize(at: configURL) {
            if size <= 0 {
                issues.append(ModelPackIntegrityIssue(kind: .emptyFile, file: "config.json", detail: "file is 0 bytes"))
            } else if Self.readJSONObject(at: configURL.path) == nil {
                issues.append(ModelPackIntegrityIssue(kind: .corruptJSON, file: "config.json", detail: "not valid JSON"))
            }
        } else {
            issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: "config.json", detail: "required config is missing"))
        }

        let runtimeURL = url.appendingPathComponent("mtplx_runtime.json")
        if fm.fileExists(atPath: runtimeURL.path) {
            if let size = Self.regularFileSize(at: runtimeURL), size > 0 {
                if Self.readJSONObject(at: runtimeURL.path) == nil {
                    issues.append(ModelPackIntegrityIssue(kind: .corruptJSON, file: "mtplx_runtime.json", detail: "not valid JSON"))
                }
            } else {
                issues.append(ModelPackIntegrityIssue(kind: .emptyFile, file: "mtplx_runtime.json", detail: "file is 0 bytes"))
            }
        }

        let hasTokenizer = Self.tokenizerFileNames.contains { name in
            Self.isNonEmptyRegularFile(at: url.appendingPathComponent(name))
        }
        if !hasTokenizer {
            issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: "tokenizer.json", detail: "tokenizer file is missing"))
        }

        // 5. Source manifest file presence and byte-size checks.
        let expectedSizes = Self.sourceMarkerExpectedSizes(from: sourceMarker)
        for name in Self.sourceMarkerFileList(from: sourceMarker) {
            let fileURL = url.appendingPathComponent(name)
            let lower = name.lowercased()
            let actualSize = Self.regularFileSize(at: fileURL)
            if let expectedSize = expectedSizes[name] {
                guard let actualSize else {
                    issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: name, detail: "missing from model folder"))
                    continue
                }
                if actualSize != expectedSize {
                    issues.append(
                        ModelPackIntegrityIssue(
                            kind: .sizeMismatch,
                            file: name,
                            detail: "size \(actualSize) B does not match expected \(expectedSize) B"
                        )
                    )
                }
            } else if lower.hasSuffix(".safetensors") || lower.hasSuffix(".bin") || lower.hasSuffix(".gguf") {
                guard let actualSize else {
                    issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: name, detail: "missing weight file"))
                    continue
                }
                if actualSize <= 0 {
                    issues.append(ModelPackIntegrityIssue(kind: .emptyFile, file: name, detail: "weight file is 0 bytes"))
                }
            } else if !fm.fileExists(atPath: fileURL.path) {
                issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: name, detail: "missing from model folder"))
            }
        }

        // 6. Pinned Laguna shard sizes and sidecar digests.
        let lagunaSpec = Self.currentLagunaPinnedSpec
        if let effectiveRepoID,
           effectiveRepoID.lowercased() == lagunaSpec.repoID.lowercased()
        {
            if let marker = sourceMarker {
                if let rev = Self.stringValue(marker["revision"])?.trimmingCharacters(in: .whitespacesAndNewlines),
                   !rev.isEmpty,
                   rev.lowercased() != lagunaSpec.revision.lowercased()
                {
                    issues.append(ModelPackIntegrityIssue(kind: .repoMismatch, file: ".mtplx-source.json", detail: "revision mismatch for pinned pack"))
                }
                if let rawSHA = marker["resolved_sha"], !(rawSHA is NSNull) {
                    if let sha = rawSHA as? String {
                        let trimmedSHA = sha.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !trimmedSHA.isEmpty && trimmedSHA.lowercased() != lagunaSpec.revision.lowercased() {
                            issues.append(ModelPackIntegrityIssue(kind: .repoMismatch, file: ".mtplx-source.json", detail: "resolved SHA mismatch for pinned pack"))
                        }
                    } else {
                        issues.append(ModelPackIntegrityIssue(kind: .corruptJSON, file: ".mtplx-source.json", detail: "invalid resolved_sha"))
                    }
                }
            }
            for (name, expectedSize) in lagunaSpec.shardSizes.sorted(by: { $0.key < $1.key }) {
                let actual = Self.regularFileSize(at: url.appendingPathComponent(name))
                if actual == nil {
                    issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: name, detail: "missing required shard"))
                } else if actual != expectedSize {
                    issues.append(ModelPackIntegrityIssue(kind: .sizeMismatch, file: name, detail: "size \(actual!) B does not match expected \(expectedSize) B"))
                }
            }
            for (name, expectedSHA) in lagunaSpec.sidecarSHA256.sorted(by: { $0.key < $1.key }) {
                let sidecarURL = url.appendingPathComponent(name)
                if !Self.isNonEmptyRegularFile(at: sidecarURL) {
                    issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: name, detail: "missing required sidecar"))
                } else if Self.sha256Hex(of: sidecarURL) != expectedSHA {
                    issues.append(ModelPackIntegrityIssue(kind: .corruptSafetensors, file: name, detail: "sidecar checksum mismatch"))
                }
            }
        }

        // 7. Declared n-gram sidecar check.
        if !Self.hasDeclaredNgramSidecar(at: url) {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .missingFile,
                    file: "ngram-table.safetensors",
                    detail: "declared n-gram sidecar is missing or incomplete"
                )
            )
        }

        // 8. Weight index, shard presence, and Qwen/MTP payload rules.
        var safetensorsToCheck = Set<String>()
        var expectedTensorsByShard: [String: [String]] = [:]

        let safetensorsIndexURL = url.appendingPathComponent("model.safetensors.index.json")
        let binIndexURL = url.appendingPathComponent("pytorch_model.bin.index.json")
        if fm.fileExists(atPath: safetensorsIndexURL.path) {
            if let parsed = Self.readJSONObject(at: safetensorsIndexURL.path),
               let weightMap = parsed["weight_map"] as? [String: Any],
               !weightMap.isEmpty
            {
                for (tensorKey, rawShard) in weightMap {
                    guard let shardName = (rawShard as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
                          !shardName.isEmpty
                    else { continue }
                    expectedTensorsByShard[shardName, default: []].append(tensorKey)
                }
                if expectedTensorsByShard.isEmpty {
                    issues.append(ModelPackIntegrityIssue(kind: .corruptJSON, file: "model.safetensors.index.json", detail: "weight_map has no valid shard entries"))
                } else {
                    for shardName in expectedTensorsByShard.keys.sorted() {
                        let shardURL = url.appendingPathComponent(shardName)
                        guard let size = Self.regularFileSize(at: shardURL) else {
                            issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: shardName, detail: "shard listed in index is missing"))
                            continue
                        }
                        if size <= 0 {
                            issues.append(ModelPackIntegrityIssue(kind: .emptyFile, file: shardName, detail: "shard file is 0 bytes"))
                            continue
                        }
                        if shardName.lowercased().hasSuffix(".safetensors") {
                            safetensorsToCheck.insert(shardName)
                        }
                    }
                }
            } else {
                issues.append(ModelPackIntegrityIssue(kind: .corruptJSON, file: "model.safetensors.index.json", detail: "unreadable or empty weight_map"))
            }
        } else if fm.fileExists(atPath: binIndexURL.path) {
            if !Self.hasCompleteIndexedWeights(at: url, indexName: "pytorch_model.bin.index.json") {
                issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: "pytorch_model.bin.index.json", detail: "one or more indexed weight shards are missing"))
            }
        } else if Self.containsShardNamedWeightFile(at: url) {
            issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: "model.safetensors.index.json", detail: "sharded weights found without index file"))
        } else {
            let singleURL = url.appendingPathComponent("model.safetensors")
            if let size = Self.regularFileSize(at: singleURL) {
                if size <= 0 {
                    issues.append(ModelPackIntegrityIssue(kind: .emptyFile, file: "model.safetensors", detail: "weight file is 0 bytes"))
                } else {
                    safetensorsToCheck.insert("model.safetensors")
                }
            } else {
                issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: "model.safetensors", detail: "model weights are missing"))
            }
        }

        if let effectiveRepoID, Self.repoRequiresQwenMTPLXPayload(effectiveRepoID) {
            if !Self.hasTokenizerJSON(at: url) {
                issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: "tokenizer.json", detail: "tokenizer.json is missing"))
            }
            if !fm.fileExists(atPath: runtimeURL.path) {
                issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: "mtplx_runtime.json", detail: "required runtime metadata is missing"))
            }
            if !Self.indexContainsEmbeddedMTP(at: url) && !Self.hasMTPSidecar(at: url) {
                issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: "mtp.safetensors", detail: "required MTP draft weights are missing"))
            }
        } else if !Self.hasRequiredMTPSidecar(at: url, expectedOfficial: expectedOfficial) {
            let mtpName = Self.configuredMTPSidecar(at: url) ?? "mtp.safetensors"
            issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: mtpName, detail: "required MTP draft weights are missing"))
        }

        // Collect present MTP and n-gram safetensors sidecars for header validation.
        for candidate in Self.mtpSidecarCandidates(at: url) {
            if candidate.lowercased().hasSuffix(".safetensors"),
               Self.isNonEmptyRegularFile(at: url.appendingPathComponent(candidate))
            {
                safetensorsToCheck.insert(candidate)
            }
        }
        if let rootEntries = try? fm.contentsOfDirectory(atPath: url.path) {
            for name in rootEntries where name.hasPrefix("ngram-table") && name.lowercased().hasSuffix(".safetensors") {
                if Self.isNonEmptyRegularFile(at: url.appendingPathComponent(name)) {
                    safetensorsToCheck.insert(name)
                }
            }
        }

        // 9. Fast O(1) safetensors header, payload bounds, and weight_map coverage checks.
        if verifySafetensorsHeaders {
            for relPath in safetensorsToCheck.sorted() {
                checkedShards += 1
                if let problem = Self.verifySafetensorsFile(
                    at: url.appendingPathComponent(relPath),
                    requiredTensorKeys: expectedTensorsByShard[relPath]
                ) {
                    issues.append(
                        ModelPackIntegrityIssue(
                            kind: .corruptSafetensors,
                            file: relPath,
                            detail: problem
                        )
                    )
                }
            }
        }

        // 10. Optional block drafter folder (`drafter/`), when present on disk.
        let drafterURL = url.appendingPathComponent("drafter", isDirectory: true)
        var drafterIsDir: ObjCBool = false
        if fm.fileExists(atPath: drafterURL.path, isDirectory: &drafterIsDir), drafterIsDir.boolValue {
            checkedDrafter = true
            let drafterReport = Self.verifyOptionalDrafter(
                at: drafterURL.path,
                verifySafetensorsHeaders: verifySafetensorsHeaders
            )
            checkedShards += drafterReport.checkedWeightShards
            for drafterIssue in drafterReport.issues {
                let prefixed = drafterIssue.file.map { "drafter/\($0)" } ?? "drafter"
                issues.append(
                    ModelPackIntegrityIssue(
                        kind: .corruptDrafter,
                        file: prefixed,
                        detail: drafterIssue.detail
                    )
                )
            }
        }

        return ModelPackIntegrityReport(
            directory: expanded,
            expectedRepoID: effectiveRepoID,
            checkedWeightShards: checkedShards,
            checkedOptionalDrafter: checkedDrafter,
            issues: Self.deduplicatedIntegrityIssues(issues)
        )
    }

    /// Verifies an optional block-drafter directory (`<pack>/drafter/`).
    public static func verifyOptionalDrafter(
        at directory: String,
        verifySafetensorsHeaders: Bool = true
    ) -> ModelPackIntegrityReport {
        let fm = FileManager.default
        let expanded = Self.expand(directory)
        let url = URL(fileURLWithPath: expanded, isDirectory: true)

        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else {
            return ModelPackIntegrityReport(
                directory: expanded,
                checkedOptionalDrafter: true,
                issues: [
                    ModelPackIntegrityIssue(
                        kind: .corruptDrafter,
                        detail: "drafter folder is missing"
                    ),
                ]
            )
        }

        var issues: [ModelPackIntegrityIssue] = []
        var checkedShards = 0

        if fm.fileExists(atPath: url.appendingPathComponent(".mtplx-transfer.json").path) {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .corruptDrafter,
                    file: ".mtplx-transfer.json",
                    detail: "drafter transfer marker was not finalized"
                )
            )
        }
        for partial in Self.incompleteTopLevelFiles(at: url) {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .corruptDrafter,
                    file: partial,
                    detail: "partial drafter download file still on disk"
                )
            )
        }

        let configURL = url.appendingPathComponent("config.json")
        if fm.fileExists(atPath: configURL.path),
           (!Self.isNonEmptyRegularFile(at: configURL) || Self.readJSONObject(at: configURL.path) == nil)
        {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .corruptDrafter,
                    file: "config.json",
                    detail: "drafter config.json is empty or invalid JSON"
                )
            )
        }

        let sourceMarker = Self.readJSONObject(at: url.appendingPathComponent(".mtplx-source.json").path)
        let expectedSizes = Self.sourceMarkerExpectedSizes(from: sourceMarker)
        for name in Self.sourceMarkerFileList(from: sourceMarker) {
            let fileURL = url.appendingPathComponent(name)
            let actual = Self.regularFileSize(at: fileURL)
            if let expected = expectedSizes[name] {
                if actual == nil {
                    issues.append(ModelPackIntegrityIssue(kind: .corruptDrafter, file: name, detail: "missing from drafter folder"))
                } else if actual != expected {
                    issues.append(ModelPackIntegrityIssue(kind: .corruptDrafter, file: name, detail: "size \(actual!) B does not match expected \(expected) B"))
                }
            } else if !fm.fileExists(atPath: fileURL.path) {
                issues.append(ModelPackIntegrityIssue(kind: .corruptDrafter, file: name, detail: "missing from drafter folder"))
            }
        }

        var shardsToCheck = Set<String>()
        var expectedTensorsByShard: [String: [String]] = [:]
        let indexURL = url.appendingPathComponent("model.safetensors.index.json")
        if fm.fileExists(atPath: indexURL.path) {
            if let parsed = Self.readJSONObject(at: indexURL.path),
               let weightMap = parsed["weight_map"] as? [String: Any],
               !weightMap.isEmpty
            {
                for (tensorKey, rawShard) in weightMap {
                    guard let shardName = (rawShard as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
                          !shardName.isEmpty
                    else { continue }
                    expectedTensorsByShard[shardName, default: []].append(tensorKey)
                }
                for shardName in expectedTensorsByShard.keys.sorted() {
                    let shardURL = url.appendingPathComponent(shardName)
                    guard let size = Self.regularFileSize(at: shardURL) else {
                        issues.append(ModelPackIntegrityIssue(kind: .corruptDrafter, file: shardName, detail: "drafter shard listed in index is missing"))
                        continue
                    }
                    if size <= 0 {
                        issues.append(ModelPackIntegrityIssue(kind: .corruptDrafter, file: shardName, detail: "drafter shard is 0 bytes"))
                        continue
                    }
                    if shardName.lowercased().hasSuffix(".safetensors") {
                        shardsToCheck.insert(shardName)
                    }
                }
            } else {
                issues.append(ModelPackIntegrityIssue(kind: .corruptDrafter, file: "model.safetensors.index.json", detail: "drafter index is unreadable or empty"))
            }
        } else {
            let entries = (try? fm.contentsOfDirectory(atPath: url.path)) ?? []
            let weightFiles = entries
                .filter { !$0.hasPrefix("._") && $0.lowercased().hasSuffix(".safetensors") }
                .sorted()
            if weightFiles.isEmpty {
                issues.append(
                    ModelPackIntegrityIssue(
                        kind: .corruptDrafter,
                        file: "model.safetensors",
                        detail: "drafter weights are missing"
                    )
                )
            } else {
                for name in weightFiles {
                    let fileURL = url.appendingPathComponent(name)
                    guard let size = Self.regularFileSize(at: fileURL), size > 0 else {
                        issues.append(ModelPackIntegrityIssue(kind: .corruptDrafter, file: name, detail: "drafter weight file is 0 bytes"))
                        continue
                    }
                    shardsToCheck.insert(name)
                }
            }
        }

        if verifySafetensorsHeaders {
            for relPath in shardsToCheck.sorted() {
                checkedShards += 1
                if let problem = Self.verifySafetensorsFile(
                    at: url.appendingPathComponent(relPath),
                    requiredTensorKeys: expectedTensorsByShard[relPath]
                ) {
                    issues.append(
                        ModelPackIntegrityIssue(
                            kind: .corruptDrafter,
                            file: relPath,
                            detail: problem
                        )
                    )
                }
            }
        }

        return ModelPackIntegrityReport(
            directory: expanded,
            checkedWeightShards: checkedShards,
            checkedOptionalDrafter: true,
            issues: Self.deduplicatedIntegrityIssues(issues)
        )
    }

    /// Reads only the 8-byte header length and JSON header of a `.safetensors`
    /// file, checking JSON syntax, per-tensor `data_offsets` bounds against
    /// file size, and optional required tensor keys from an index `weight_map`.
    /// Returns nil when valid, or a short error description when corrupt.
    static func verifySafetensorsFile(
        at url: URL,
        requiredTensorKeys: [String]? = nil
    ) -> String? {
        let resolved = url.resolvingSymlinksInPath()
        guard let fileSize = Self.regularFileSize(at: resolved) else {
            return "file is missing or not a regular file"
        }
        guard fileSize >= 8 else {
            return "truncated safetensors header (\(fileSize) B)"
        }
        guard let handle = try? FileHandle(forReadingFrom: resolved) else {
            return "could not open file for reading"
        }
        defer { try? handle.close() }

        guard let prefix = try? handle.read(upToCount: 8), prefix.count == 8 else {
            return "could not read safetensors header length"
        }
        let headerLength = prefix.enumerated().reduce(UInt64(0)) {
            $0 | (UInt64($1.element) << (8 * UInt64($1.offset)))
        }
        guard headerLength > 0, headerLength <= Self.safetensorsMaxHeaderBytes else {
            return "invalid safetensors header length (\(headerLength) B)"
        }
        let headerEnd = Int64(8) + Int64(headerLength)
        guard headerEnd <= fileSize else {
            return "safetensors header (\(headerLength) B) exceeds file size (\(fileSize) B)"
        }
        guard let headerData = try? handle.read(upToCount: Int(headerLength)),
              headerData.count == Int(headerLength)
        else {
            return "truncated safetensors header bytes"
        }
        guard let parsed = try? JSONSerialization.jsonObject(with: headerData),
              let header = parsed as? [String: Any]
        else {
            return "safetensors header is not valid JSON"
        }

        let payloadSize = fileSize - headerEnd
        for (tensorName, rawMeta) in header {
            if tensorName == "__metadata__" { continue }
            guard let meta = rawMeta as? [String: Any],
                  let dtype = meta["dtype"] as? String, !dtype.isEmpty,
                  meta["shape"] is [Any],
                  let offsets = meta["data_offsets"] as? [NSNumber],
                  offsets.count == 2
            else {
                return "malformed tensor metadata for \(tensorName)"
            }
            let start = offsets[0].int64Value
            let end = offsets[1].int64Value
            if start < 0 || end < start || end > payloadSize {
                return "truncated tensor \(tensorName) (offsets [\(start), \(end)] exceed payload \(payloadSize) B)"
            }
        }

        if let requiredTensorKeys, !requiredTensorKeys.isEmpty {
            for key in requiredTensorKeys where header[key] == nil {
                return "missing tensor \(key) listed in index"
            }
        }
        return nil
    }

    /// Detects a broken or partial local install for this model option on disk,
    /// even when offline or before `mtplx models --check` has run.
    public func localBrokenInstallReport(
        in library: ModelLibrary = .default,
        verifySafetensorsHeaders: Bool = true
    ) -> ModelPackIntegrityReport? {
        guard Self.localModelScanEnabled else { return nil }
        let expectedRepoID = Self.normalizedHuggingFaceRepoID(hfModelID)
        if let installed = installedLocalPath(in: library) {
            let report = Self.verifyPackIntegrity(
                at: installed,
                expectedRepoID: expectedRepoID,
                verifySafetensorsHeaders: verifySafetensorsHeaders
            )
            return report.isValid ? nil : report
        }

        let fm = FileManager.default
        var seen: Set<String> = []
        let libraryCandidates = Self.canonicalFolderPath(hfModelID) == nil
            ? library.candidatePaths(for: hfModelID)
            : []
        for candidate in libraryCandidates + localCandidates {
            let expanded = Self.expand(candidate)
            let canonical = ModelLibrary.canonicalURL(for: expanded).path
            guard seen.insert(canonical).inserted else { continue }
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue else { continue }
            let url = URL(fileURLWithPath: expanded, isDirectory: true)
            guard Self.directoryLooksLikeModelPack(at: url) else { continue }
            let report = Self.verifyPackIntegrity(
                at: expanded,
                expectedRepoID: expectedRepoID,
                verifySafetensorsHeaders: verifySafetensorsHeaders
            )
            if !report.isValid {
                return report
            }
        }
        return nil
    }

    static func directoryLooksLikeModelPack(at url: URL) -> Bool {
        let fm = FileManager.default
        let markerFiles = [
            "config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
            "mtplx_runtime.json",
            "mtplx-pack.json",
            "mtplx_pair.json",
            ".mtplx-source.json",
            ".mtplx-transfer.json",
        ]
        if markerFiles.contains(where: { fm.fileExists(atPath: url.appendingPathComponent($0).path) }) {
            return true
        }
        let entries = (try? fm.contentsOfDirectory(atPath: url.path)) ?? []
        return entries.contains { name in
            guard !name.hasPrefix("._") else { return false }
            let lower = name.lowercased()
            return lower.hasSuffix(".safetensors")
                || lower.hasSuffix(".incomplete")
                || lower.hasSuffix(".bin")
                || lower.hasSuffix(".gguf")
        }
    }

    private static func deduplicatedIntegrityIssues(
        _ issues: [ModelPackIntegrityIssue]
    ) -> [ModelPackIntegrityIssue] {
        var seen = Set<String>()
        var result: [ModelPackIntegrityIssue] = []
        for issue in issues {
            let key = "\(issue.kind.rawValue)|\(issue.file ?? "")|\(issue.detail)"
            if seen.insert(key).inserted {
                result.append(issue)
            }
        }
        return result
    }
}
