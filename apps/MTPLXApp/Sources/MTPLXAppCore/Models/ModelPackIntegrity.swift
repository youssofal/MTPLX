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
    /// Whether `file` is known to be published by the model repository and
    /// eligible for `--repair-file` re-download. Local-only optional files
    /// absent from `.mtplx-source.json` set this to false so repairs never ask
    /// the publisher for files it does not ship.
    public let isRemoteRepairable: Bool
    /// Additional repo-relative files to re-fetch alongside `file` during
    /// targeted repair (for example `model.safetensors.index.json` when a shard
    /// fails an index-driven tensor-coverage check).
    public let additionalRepairFiles: [String]

    public init(
        kind: ModelPackIntegrityIssueKind,
        file: String? = nil,
        detail: String,
        isRemoteRepairable: Bool = true,
        additionalRepairFiles: [String] = []
    ) {
        self.kind = kind
        self.file = file
        self.detail = detail
        self.isRemoteRepairable = isRemoteRepairable
        self.additionalRepairFiles = additionalRepairFiles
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

    /// True when any issue in this report flags a corrupt or incomplete
    /// optional block/DFlash2 drafter directory.
    public var hasCorruptOptionalDrafter: Bool {
        issues.contains { $0.kind == .corruptDrafter }
    }

    /// True when the main model pack passed verification and ONLY an optional
    /// block/DFlash2 drafter failed integrity checks.
    public var isOptionalDrafterOnlyFailure: Bool {
        !issues.isEmpty && issues.allSatisfy { $0.kind == .corruptDrafter }
    }

    /// Deduplicated, sorted repo-relative file paths from structural or corrupt
    /// issues that can be atomically re-fetched via `--repair-file <RELPATH>`.
    /// Excludes local transfer/source metadata markers, local-only optional
    /// files not recorded in `.mtplx-source.json`, and optional drafter files
    /// (which belong to a separate drafter repo).
    public var repairableRelativeFiles: [String] {
        var result = Set<String>()
        func addIfValid(_ rawPath: String?) {
            guard let raw = rawPath?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !raw.isEmpty
            else { return }
            var normalized = raw
            while normalized.hasPrefix("./") {
                normalized.removeFirst(2)
            }
            guard !normalized.isEmpty, !normalized.hasPrefix("/") else { return }
            let parts = normalized.split(separator: "/", omittingEmptySubsequences: false)
            guard !parts.contains(".."), !parts.contains("") else { return }
            guard let last = parts.last else { return }
            let lowerLast = last.lowercased()
            if lowerLast.hasPrefix(".mtplx-") || lowerLast.hasSuffix(".incomplete") {
                return
            }
            result.insert(normalized)
        }
        for issue in issues {
            switch issue.kind {
            case .corruptSafetensors, .corruptJSON, .sizeMismatch, .emptyFile, .missingFile:
                break
            case .missingDirectory, .repoMismatch, .identityMismatch, .incompleteTransfer, .corruptDrafter:
                continue
            }
            if issue.isRemoteRepairable {
                addIfValid(issue.file)
            }
            for extra in issue.additionalRepairFiles {
                addIfValid(extra)
            }
        }
        return result.sorted()
    }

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
        if !issues.contains(where: \.isRemoteRepairable),
           repairableRelativeFiles.isEmpty,
           !hasCorruptOptionalDrafter,
           !kinds.contains(.incompleteTransfer),
           !kinds.contains(.missingDirectory)
        {
            return tr(
                "Model integrity verification failed on a local-only file (%@). Fix or remove the local file manually, or re-download the model pack.",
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
    /// Canonical relative subdirectory names where MTPLX installs optional
    /// block/DFlash2 drafters inside a model pack (`mtplx/model_updates.py`).
    static let defaultOptionalDrafterSubdirs: [String] = ["block_drafter", "drafter"]

    private static func sanitizedRelativeSubdir(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimSet = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "/"))
        let trimmed = raw.trimmingCharacters(in: trimSet)
        guard !trimmed.isEmpty, !trimmed.hasPrefix("/") else { return nil }
        let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false)
        guard !parts.contains(".."), !parts.contains("") else { return nil }
        return trimmed
    }

    /// Reads an explicit `optional_drafter.target_subdir` override from a pack's
    /// `config.json` or `mtplx_runtime.json`, mirroring `mtplx/model_updates.py`.
    private static func configuredOptionalDrafterSubdir(at packURL: URL) -> String? {
        var resolved: String?
        for filename in ["config.json", "mtplx_runtime.json"] {
            guard let doc = Self.readJSONObject(at: packURL.appendingPathComponent(filename).path),
                  let override = doc["optional_drafter"] as? [String: Any],
                  let subdir = Self.sanitizedRelativeSubdir(override["target_subdir"] as? String)
            else { continue }
            resolved = subdir
        }
        return resolved
    }

    /// Resolves the target directory URL where an optional drafter lives for the
    /// pack at `packDirectory`. Shared by drafter install progress tracking,
    /// post-install verification, and offline pack integrity scans.
    public static func resolveOptionalDrafterTargetURL(
        forPackAt packDirectory: String,
        optionalDrafter: OptionalDrafterInfo? = nil,
        repoID: String? = nil
    ) -> URL {
        let expandedPack = Self.expand(packDirectory)
        let packURL = URL(fileURLWithPath: expandedPack, isDirectory: true)

        if let rawTargetPath = optionalDrafter?.targetPath?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawTargetPath.isEmpty
        {
            return URL(fileURLWithPath: Self.expand(rawTargetPath), isDirectory: true)
        }

        if let explicitSubdir = Self.sanitizedRelativeSubdir(optionalDrafter?.targetSubdir) {
            return packURL.appendingPathComponent(explicitSubdir, isDirectory: true)
        }

        if let configuredSubdir = Self.configuredOptionalDrafterSubdir(at: packURL) {
            return packURL.appendingPathComponent(configuredSubdir, isDirectory: true)
        }

        if let kind = optionalDrafter?.kind?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            if kind == "dflash2" {
                return packURL.appendingPathComponent("drafter", isDirectory: true)
            }
            if kind == "block_drafter" {
                return packURL.appendingPathComponent("block_drafter", isDirectory: true)
            }
        }

        let familyFromPack = Self.modelFamily(for: expandedPack)
        if let published = DrafterAutoFetch.published(forFamily: familyFromPack) {
            return packURL.appendingPathComponent(published.folder, isDirectory: true)
        }
        if let repoID, !repoID.isEmpty {
            let familyFromRepo = Self.modelFamily(for: repoID)
            if let published = DrafterAutoFetch.published(forFamily: familyFromRepo) {
                return packURL.appendingPathComponent(published.folder, isDirectory: true)
            }
        }

        let fm = FileManager.default
        for subdir in Self.defaultOptionalDrafterSubdirs {
            let candidate = packURL.appendingPathComponent(subdir, isDirectory: true)
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue {
                return candidate
            }
        }
        return packURL.appendingPathComponent("block_drafter", isDirectory: true)
    }

    /// Returns every optional drafter directory currently present on disk for
    /// `packDirectory`, prioritizing the pack's resolved target directory and
    /// inspecting both `block_drafter/` and `drafter/`.
    static func existingOptionalDrafterDirectories(
        forPackAt packDirectory: String,
        optionalDrafter: OptionalDrafterInfo? = nil,
        repoID: String? = nil
    ) -> [(label: String, url: URL)] {
        let fm = FileManager.default
        let expandedPack = Self.expand(packDirectory)
        let packURL = URL(fileURLWithPath: expandedPack, isDirectory: true)
        let standardizedPackPath = packURL.standardizedFileURL.path
        let standardizedPackPrefix = standardizedPackPath.hasSuffix("/")
            ? standardizedPackPath
            : standardizedPackPath + "/"
        let canonicalPackPath = ModelLibrary.canonicalURL(for: expandedPack).path
        let canonicalPackPrefix = canonicalPackPath.hasSuffix("/")
            ? canonicalPackPath
            : canonicalPackPath + "/"

        var orderedCandidates: [URL] = [
            Self.resolveOptionalDrafterTargetURL(
                forPackAt: expandedPack,
                optionalDrafter: optionalDrafter,
                repoID: repoID
            ),
        ]
        for subdir in Self.defaultOptionalDrafterSubdirs {
            orderedCandidates.append(packURL.appendingPathComponent(subdir, isDirectory: true))
        }

        var seen = Set<String>()
        var found: [(label: String, url: URL)] = []
        for candidate in orderedCandidates {
            let canonical = ModelLibrary.canonicalURL(for: candidate.path).path
            guard seen.insert(canonical).inserted else { continue }
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue else {
                continue
            }
            let standardizedCandidate = candidate.standardizedFileURL.path
            let label: String
            if standardizedCandidate.hasPrefix(standardizedPackPrefix) {
                label = String(standardizedCandidate.dropFirst(standardizedPackPrefix.count))
            } else if canonical.hasPrefix(canonicalPackPrefix) {
                label = String(canonical.dropFirst(canonicalPackPrefix.count))
            } else {
                label = candidate.lastPathComponent
            }
            found.append((label: label, url: candidate))
        }
        return found
    }

    /// Ceiling from the safetensors format specification (100 MiB) so malformed
    /// or non-safetensors files (e.g. HTML error pages, Git LFS pointers) fail
    /// closed immediately without allocating unbounded memory.
    static let safetensorsMaxHeaderBytes: UInt64 = 100 * 1024 * 1024

    /// What is wrong with the pack, weight-file headers included, or nil
    /// when it is intact. An answer is kept until a file in the folder
    /// changes; a damaged pack is verified again each time so its report
    /// is current.
    public static func brokenPackReport(
        at directory: String,
        expectedRepoID: String? = nil
    ) -> ModelPackIntegrityReport? {
        var broken: ModelPackIntegrityReport?
        let intact = PackCheckMemo.answer(
            "intact|\(expectedRepoID ?? "")",
            directory: Self.expand(directory),
            guess: { true }
        ) {
            let report = verifyPackIntegrity(at: directory, expectedRepoID: expectedRepoID)
            if !report.isValid { broken = report }
            return report.isValid
        }
        if intact { return nil }
        let report = broken ?? verifyPackIntegrity(at: directory, expectedRepoID: expectedRepoID)
        return report.isValid ? nil : report
    }

    /// Verifies that a local model folder is complete and structurally intact.
    ///
    /// Checks required config/tokenizer/index/sidecar files, `.mtplx-source.json`
    /// byte sizes, dangling `.incomplete` / `.mtplx-transfer.json` markers,
    /// pinned Laguna hashes, optional drafter (`block_drafter/` / `drafter/`)
    /// integrity, and (when `verifySafetensorsHeaders` is true) O(1) safetensors
    /// binary headers, tensor `data_offsets` payload bounds, and `weight_map`
    /// tensor coverage. Never hashes multi-GB weight payloads on disk.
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

        let expectedOfficial = effectiveRepoID.flatMap(Self.expectedCatalogPack(for:))

        if let expectedOfficial, let problem = expectedOfficial.packIdentityProblem(at: expanded) {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .identityMismatch,
                    file: expectedOfficial.packIdentityFileName,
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
                            detail: subIssue.detail,
                            isRemoteRepairable: subIssue.isRemoteRepairable,
                            additionalRepairFiles: subIssue.additionalRepairFiles.map { "\(subName)/\($0)" }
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
        if !Self.hasValidCheckpointConfig(at: url) {
            let name = Self.checkpointConfigName(at: url)
            if let size = Self.regularFileSize(at: url.appendingPathComponent(name)) {
                issues.append(size == 0
                    ? ModelPackIntegrityIssue(kind: .emptyFile, file: name, detail: "file is 0 bytes")
                    : ModelPackIntegrityIssue(kind: .corruptJSON, file: name, detail: "invalid checkpoint config"))
            } else {
                issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: name, detail: "required config is missing"))
            }
        }

        let sourceMarkerFiles = Set(Self.sourceMarkerFileList(from: sourceMarker))
        let runtimePublished = sourceMarkerFiles.isEmpty
            ? (effectiveRepoID.map(Self.repoRequiresQwenMTPLXPayload) ?? false)
            : sourceMarkerFiles.contains("mtplx_runtime.json")
        let runtimeURL = url.appendingPathComponent("mtplx_runtime.json")
        if fm.fileExists(atPath: runtimeURL.path) {
            if let size = Self.regularFileSize(at: runtimeURL), size > 0 {
                if Self.readJSONObject(at: runtimeURL.path) == nil {
                    issues.append(ModelPackIntegrityIssue(
                        kind: .corruptJSON,
                        file: "mtplx_runtime.json",
                        detail: runtimePublished
                            ? "not valid JSON"
                            : "local-only file is not valid JSON; fix or remove it manually",
                        isRemoteRepairable: runtimePublished
                    ))
                }
            } else {
                issues.append(ModelPackIntegrityIssue(
                    kind: .emptyFile,
                    file: "mtplx_runtime.json",
                    detail: runtimePublished
                        ? "file is 0 bytes"
                        : "local-only file is 0 bytes; fix or remove it manually",
                    isRemoteRepairable: runtimePublished
                ))
            }
        }

        let hasTokenizer = Self.tokenizerFileNames.contains { name in
            Self.isNonEmptyRegularFile(at: url.appendingPathComponent(name))
        }
        if !hasTokenizer {
            issues.append(ModelPackIntegrityIssue(
                kind: .missingFile,
                file: "tokenizer.json",
                detail: "tokenizer file is missing",
                isRemoteRepairable: sourceMarkerFiles.isEmpty || sourceMarkerFiles.contains("tokenizer.json")
            ))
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

        let indexName = ["model.safetensors.index.json", "consolidated.safetensors.index.json"]
            .first { fm.fileExists(atPath: url.appendingPathComponent($0).path) }
            ?? "model.safetensors.index.json"
        let safetensorsIndexURL = url.appendingPathComponent(indexName)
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
                    issues.append(ModelPackIntegrityIssue(kind: .corruptJSON, file: indexName, detail: "weight_map has no valid shard entries"))
                } else {
                    for shardName in expectedTensorsByShard.keys.sorted() {
                        let shardURL = url.appendingPathComponent(shardName)
                        guard let size = Self.regularFileSize(at: shardURL) else {
                            let shardUnpublished = !sourceMarkerFiles.isEmpty
                                ? !sourceMarkerFiles.contains(shardName)
                                : Self.hasCompleteOnDiskShardLayoutMismatching(shardName, at: url)
                            let indexRepairable = sourceMarkerFiles.isEmpty
                                || sourceMarkerFiles.contains(indexName)
                            issues.append(
                                ModelPackIntegrityIssue(
                                    kind: .missingFile,
                                    file: shardName,
                                    detail: shardUnpublished
                                        ? "index references unpublished shard"
                                        : "shard listed in index is missing",
                                    isRemoteRepairable: !shardUnpublished,
                                    additionalRepairFiles: (shardUnpublished && indexRepairable)
                                        ? [indexName]
                                        : []
                                )
                            )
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
                issues.append(ModelPackIntegrityIssue(kind: .corruptJSON, file: indexName, detail: "unreadable or empty weight_map"))
            }
        } else if fm.fileExists(atPath: binIndexURL.path) {
            if !Self.hasCompleteIndexedWeights(at: url, indexName: "pytorch_model.bin.index.json") {
                issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: "pytorch_model.bin.index.json", detail: "one or more indexed weight shards are missing"))
            }
        } else if Self.containsShardNamedWeightFile(at: url) {
            issues.append(ModelPackIntegrityIssue(kind: .missingFile, file: indexName, detail: "sharded weights found without index file"))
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
                if let failure = Self.verifySafetensorsFile(
                    at: url.appendingPathComponent(relPath),
                    requiredTensorKeys: expectedTensorsByShard[relPath]
                ) {
                    issues.append(
                        ModelPackIntegrityIssue(
                            kind: .corruptSafetensors,
                            file: relPath,
                            detail: failure.detail,
                            additionalRepairFiles: failure.isIndexCoverageMismatch
                                ? [indexName]
                                : []
                        )
                    )
                }
            }
        }

        // 10. Optional block/DFlash2 drafter folder(s) (`block_drafter/`,
        // `drafter/`, or a pack-configured `optional_drafter.target_subdir`),
        // when present on disk.
        for drafter in Self.existingOptionalDrafterDirectories(
            forPackAt: expanded,
            repoID: effectiveRepoID
        ) {
            checkedDrafter = true
            let drafterReport = Self.verifyOptionalDrafter(
                at: drafter.url.path,
                verifySafetensorsHeaders: verifySafetensorsHeaders
            )
            checkedShards += drafterReport.checkedWeightShards
            for drafterIssue in drafterReport.issues {
                let prefixed = drafterIssue.file.map { "\(drafter.label)/\($0)" } ?? drafter.label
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

    /// Verifies an optional block/DFlash2 drafter directory (`<pack>/block_drafter/`
    /// or `<pack>/drafter/`). Requires both valid non-empty JSON `config.json`
    /// and valid weight shard(s), matching `serve_loop.py` and `model_updates.py`.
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
        if let size = Self.regularFileSize(at: configURL) {
            if size <= 0 || Self.readJSONObject(at: configURL.path) == nil {
                issues.append(
                    ModelPackIntegrityIssue(
                        kind: .corruptDrafter,
                        file: "config.json",
                        detail: "drafter config.json is empty or invalid JSON"
                    )
                )
            }
        } else {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .corruptDrafter,
                    file: "config.json",
                    detail: "drafter config.json is missing"
                )
            )
        }

        let sourceMarkerPath = url.appendingPathComponent(".mtplx-source.json").path
        let sourceMarkerExists = fm.fileExists(atPath: sourceMarkerPath)
        let sourceMarker = Self.readJSONObject(at: sourceMarkerPath)
        if sourceMarkerExists && sourceMarker == nil {
            issues.append(
                ModelPackIntegrityIssue(
                    kind: .corruptDrafter,
                    file: ".mtplx-source.json",
                    detail: "drafter source marker is not valid JSON"
                )
            )
        }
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
                if expectedTensorsByShard.isEmpty {
                    issues.append(ModelPackIntegrityIssue(kind: .corruptDrafter, file: "model.safetensors.index.json", detail: "drafter index weight_map has no valid shard entries"))
                } else {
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
                if let failure = Self.verifySafetensorsFile(
                    at: url.appendingPathComponent(relPath),
                    requiredTensorKeys: expectedTensorsByShard[relPath]
                ) {
                    issues.append(
                        ModelPackIntegrityIssue(
                            kind: .corruptDrafter,
                            file: relPath,
                            detail: failure.detail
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

    struct SafetensorsCheckFailure: Equatable, Sendable {
        let detail: String
        let isIndexCoverageMismatch: Bool
    }

    /// Reads only the 8-byte header length and JSON header of a `.safetensors`
    /// file, checking JSON syntax, per-tensor `data_offsets` bounds against
    /// file size, and optional required tensor keys from an index `weight_map`.
    /// Returns nil when valid, or a short failure description when corrupt.
    static func verifySafetensorsFile(
        at url: URL,
        requiredTensorKeys: [String]? = nil
    ) -> SafetensorsCheckFailure? {
        let resolved = url.resolvingSymlinksInPath()
        guard let fileSize = Self.regularFileSize(at: resolved) else {
            return SafetensorsCheckFailure(detail: "file is missing or not a regular file", isIndexCoverageMismatch: false)
        }
        guard fileSize >= 8 else {
            return SafetensorsCheckFailure(detail: "truncated safetensors header (\(fileSize) B)", isIndexCoverageMismatch: false)
        }
        guard let handle = try? FileHandle(forReadingFrom: resolved) else {
            return SafetensorsCheckFailure(detail: "could not open file for reading", isIndexCoverageMismatch: false)
        }
        defer { try? handle.close() }

        guard let prefix = try? handle.read(upToCount: 8), prefix.count == 8 else {
            return SafetensorsCheckFailure(detail: "could not read safetensors header length", isIndexCoverageMismatch: false)
        }
        let headerLength = prefix.enumerated().reduce(UInt64(0)) {
            $0 | (UInt64($1.element) << (8 * UInt64($1.offset)))
        }
        guard headerLength > 0, headerLength <= Self.safetensorsMaxHeaderBytes else {
            return SafetensorsCheckFailure(detail: "invalid safetensors header length (\(headerLength) B)", isIndexCoverageMismatch: false)
        }
        let headerEnd = Int64(8) + Int64(headerLength)
        guard headerEnd <= fileSize else {
            return SafetensorsCheckFailure(detail: "safetensors header (\(headerLength) B) exceeds file size (\(fileSize) B)", isIndexCoverageMismatch: false)
        }
        guard let headerData = try? handle.read(upToCount: Int(headerLength)),
              headerData.count == Int(headerLength)
        else {
            return SafetensorsCheckFailure(detail: "truncated safetensors header bytes", isIndexCoverageMismatch: false)
        }
        guard let parsed = try? JSONSerialization.jsonObject(with: headerData),
              let header = parsed as? [String: Any]
        else {
            return SafetensorsCheckFailure(detail: "safetensors header is not valid JSON", isIndexCoverageMismatch: false)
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
                return SafetensorsCheckFailure(detail: "malformed tensor metadata for \(tensorName)", isIndexCoverageMismatch: false)
            }
            let start = offsets[0].int64Value
            let end = offsets[1].int64Value
            if start < 0 || end < start || end > payloadSize {
                return SafetensorsCheckFailure(detail: "truncated tensor \(tensorName) (offsets [\(start), \(end)] exceed payload \(payloadSize) B)", isIndexCoverageMismatch: false)
            }
        }

        if let requiredTensorKeys, !requiredTensorKeys.isEmpty {
            for key in requiredTensorKeys.sorted() where header[key] == nil {
                return SafetensorsCheckFailure(detail: "missing tensor \(key) listed in index", isIndexCoverageMismatch: true)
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
            "params.json",
            "consolidated.safetensors.index.json",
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

    /// Parses `<prefix>-XXXXX-of-YYYYY.<ext>` shard names (5-digit index/total).
    private static func parsedShardFilename(
        _ name: String
    ) -> (prefix: String, index: Int, total: Int, ext: String)? {
        let lower = name.lowercased()
        let ext: String
        if lower.hasSuffix(".safetensors") {
            ext = ".safetensors"
        } else if lower.hasSuffix(".bin") {
            ext = ".bin"
        } else {
            return nil
        }
        let stem = String(lower.dropLast(ext.count))
        guard stem.count > 15 else { return nil }
        let suffixStart = stem.index(stem.endIndex, offsetBy: -15)
        let parts = stem[suffixStart...].split(separator: "-", omittingEmptySubsequences: false)
        guard parts.count == 4,
              parts[0].isEmpty,
              parts[2] == "of",
              parts[1].count == 5,
              parts[3].count == 5,
              let index = Int(parts[1]),
              let total = Int(parts[3]),
              index >= 1,
              total >= 1
        else { return nil }
        return (prefix: String(stem[..<suffixStart]), index: index, total: total, ext: ext)
    }

    /// True when `url` already has a complete numbered shard set on disk whose
    /// total count differs from `shardName` (indicating a stale shard index).
    private static func hasCompleteOnDiskShardLayoutMismatching(
        _ shardName: String,
        at url: URL
    ) -> Bool {
        guard let target = Self.parsedShardFilename(shardName),
              let entries = try? FileManager.default.contentsOfDirectory(atPath: url.path)
        else { return false }
        var indicesByTotal: [Int: Set<Int>] = [:]
        for entry in entries where !entry.hasPrefix("._") {
            guard let parsed = Self.parsedShardFilename(entry),
                  parsed.prefix == target.prefix,
                  parsed.ext == target.ext,
                  parsed.index <= parsed.total,
                  target.index > target.total || parsed.total != target.total,
                  Self.isNonEmptyRegularFile(at: url.appendingPathComponent(entry))
            else { continue }
            indicesByTotal[parsed.total, default: []].insert(parsed.index)
        }
        return indicesByTotal.contains { total, indices in
            indices.count == total
        }
    }

    private static func deduplicatedIntegrityIssues(
        _ issues: [ModelPackIntegrityIssue]
    ) -> [ModelPackIntegrityIssue] {
        var indexByKey: [String: Int] = [:]
        var result: [ModelPackIntegrityIssue] = []
        for issue in issues {
            let key = "\(issue.kind.rawValue)|\(issue.file ?? "")|\(issue.detail)"
            if let existingIndex = indexByKey[key] {
                let existing = result[existingIndex]
                let mergedExtras = Array(Set(existing.additionalRepairFiles + issue.additionalRepairFiles)).sorted()
                let mergedRepairable = existing.isRemoteRepairable || issue.isRemoteRepairable
                if mergedExtras != existing.additionalRepairFiles || mergedRepairable != existing.isRemoteRepairable {
                    result[existingIndex] = ModelPackIntegrityIssue(
                        kind: existing.kind,
                        file: existing.file,
                        detail: existing.detail,
                        isRemoteRepairable: mergedRepairable,
                        additionalRepairFiles: mergedExtras
                    )
                }
            } else {
                indexByKey[key] = result.count
                result.append(issue)
            }
        }
        return result
    }
}
