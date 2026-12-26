import Foundation

// MARK: - HuggingFaceProbe
//
// Pre-download verification for the `Other` model-pick path. Reads
// the public `config.json` first for the MTP arch fields, then checks
// the Hugging Face tree listing for the `mtp.safetensors` sidecar file
// when needed. The probe deliberately avoids a separate auth/existence
// preflight: public model downloads should not be blocked by a brittle
// metadata endpoint.
//
// Verdict rules mirror the daemon's `_classify_scanned_model` at
// `mtplx/ui/onboarding.py:314-496` but for a remote repository:
//   .ready          arch supports MTP AND mtp.safetensors is published,
//                    OR the repo is a rootless assistant-pair bundle
//                    (mtplx_pair.json + target/config.json, the official
//                    Gemma 4 layout - mirrors `_inspect_hf_model` in
//                    `mtplx/artifacts.py`)
//   .missingSidecar arch supports MTP but no sidecar weights in tree
//   .unverified     arch supports MTP but the tree listing did not come
//                    back, so nothing is claimed about the weights
//   .noMTP          architecture does not declare MTP at all
//   .tooLarge       one of our models that this Mac is too small for
//   .probeFailed    network / 404 / private-or-gated / malformed config

public struct HuggingFaceProbe: Sendable {
    /// Injectable for tests. Returns (httpStatusCode, body).
    public typealias HTTPRunner = @Sendable (URL, String) async throws -> (Int, Data)

    private let runner: HTTPRunner
    private let endpointBase: String
    private let macGiB: Double

    /// `endpoint` is the user's HF download mirror from Settings
    /// (nil/empty = huggingface.co). The probe must follow it: on
    /// networks where huggingface.co is blocked, probing the blocked
    /// host would fail every Check & Add even though downloads work.
    public init(
        endpoint: String? = nil,
        macGiB: Double = HardwareInspector.memoryGiB,
        runner: @escaping HTTPRunner = Self.defaultRunner
    ) {
        self.endpointBase = Self.normalizedEndpoint(endpoint)
        self.macGiB = macGiB
        self.runner = runner
    }

    static func normalizedEndpoint(_ raw: String?) -> String {
        var value = (raw ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        while value.hasSuffix("/") { value = String(value.dropLast()) }
        return value.isEmpty ? "https://huggingface.co" : value
    }

    // MARK: - Onboarding flow (unchanged)

    public func probe(repo rawRepo: String) async -> OtherModelProbe {
        guard let repo = Self.normalizedRepoID(rawRepo) else {
            return OtherModelProbe(
                verdict: .probeFailed,
                hfRepo: rawRepo.trimmingCharacters(in: .whitespacesAndNewlines),
                message: tr("Paste a Hugging Face repo or link."),
                diagnostic: "invalid_repo_id"
            )
        }

        // One of our models: what there is to say about it on this Mac is said
        // at once, before anything is asked of Hugging Face or downloaded.
        let ours = MTPLXModelOption.option(matching: repo)
        let memory = ours.flatMap { ModelMemoryNote(model: $0, ramGiB: macGiB) }
        if let memory, !memory.runs {
            return OtherModelProbe(verdict: .tooLarge, hfRepo: repo, message: memory.text)
        }
        let ready = OtherModelProbe(
            verdict: .ready,
            hfRepo: repo,
            message: [tr("MTP heads detected. Ready to download."), memory?.text].compactMap { $0 }.joined(separator: " ")
        )
        if let ours, !ours.arOnly, ours.hfModelID.lowercased() == repo.lowercased() {
            // Its config is not asked for its draft heads: Mistral 5 Nano's
            // names them differently and read as a model without any.
            return ready
        }

        let configOutcome = await fetchConfig(repo: repo)
        let config: [String: Any]
        switch configOutcome {
        case .failed(let probe):
            return probe
        case .ok(let dict):
            config = dict
        }

        if !Self.configDeclaresMTP(config) {
            return OtherModelProbe(
                verdict: .noMTP,
                hfRepo: repo,
                message: tr("MTP unavailable: runs autoregressive (no speculative speed boost, ~2-3× slower than an MTP build).")
            )
        }

        switch await publishedMTPWeights(repo: repo, config: config) {
        case .published:
            return ready
        case .absent:
            return OtherModelProbe(
                verdict: .missingSidecar,
                hfRepo: repo,
                message: tr("Model declares MTP but mtp.safetensors isn't published. Speed will drop to standard decoding.")
            )
        case .unknown:
            // The file list did not come back (offline, rate limit, a slow
            // Hub). That says nothing about the model, so say only that.
            return OtherModelProbe(
                verdict: .unverified,
                hfRepo: repo,
                message: tr("Couldn't verify yet. Hugging Face didn't return this repo's file list, so its speed features are unknown. Check again in a moment; the download itself is not affected."),
                diagnostic: "tree_unavailable"
            )
        }
    }

    // MARK: - Forge flow
    //
    // Returns a Forge-shaped verdict (`ForgeSourceProbe`) rather than
    // the onboarding-shaped `OtherModelProbe`. Forge has different
    // routing needs:
    //
    //   .alreadyMTPLX   repo already carries an mtplx_runtime.json,
    //                    so SourceStage swaps the primary CTA from
    //                    "Forge" to "Install instead"
    //   .forgeable      ready to forge, with the detected source
    //                    format threaded through so PlanStage can
    //                    auto-pick the right recipe
    //   .noMtpHeads     refuse - Forge cannot synthesize MTP heads
    //                    from nothing
    //   .probeFailed    network/404/private/malformed
    //
    // Implementation reuses the same fetchConfig +
    // checkSidecarPublished + configDeclaresMTP helpers as the
    // onboarding flow; the extra work is one HEAD-ish GET for the
    // mtplx_runtime.json marker and source-format classification
    // against `quantization_config` + `mlx_lm_extra_tensors` hints.
    // We deliberately do NOT pollute OtherModelProbe with Forge-
    // specific verdict cases - onboarding's switch statements stay
    // untouched and the two flows evolve independently.

    public func forgeProbe(repo rawRepo: String) async -> ForgeSourceProbe {
        // A model folder already on this Mac is read where it is. Forge
        // refused the path and downloaded the same 113 GB source again.
        if let folder = MTPLXModelOption.canonicalFolderPath(rawRepo) {
            return await Self.forgeProbe(localFolder: folder)
        }
        guard let repo = Self.normalizedRepoID(rawRepo) else {
            return ForgeSourceProbe(
                verdict: .probeFailed,
                hfRepo: rawRepo.trimmingCharacters(in: .whitespacesAndNewlines),
                sourceFormat: .unknown,
                hasMtpWeights: false,
                message: tr("Paste a Hugging Face repo or link."),
                diagnostic: "invalid_repo_id"
            )
        }

        // Cheapest signal first: is this an already-MTPLX-branded
        // artifact? If yes, short-circuit before doing the heavier
        // config + tree fetches.
        if let runtimeJSON = await fetchMtplxRuntimeJSON(repo: repo) {
            let format: ForgeSourceFormat = runtimeJSON["mtp_sidecar"] != nil
                ? .mlxAffineWithMtp
                : .mlxAffine
            let depth = (runtimeJSON["mtp_depth_max"] as? Int) ?? 1
            return ForgeSourceProbe(
                verdict: .alreadyMTPLX,
                hfRepo: repo,
                sourceFormat: format,
                hasMtpWeights: true,
                message: tr("Already MTPLX-branded (depth %lld verified). Install instead of rebuilding.", depth),
                diagnostic: nil
            )
        }

        let configOutcome = await fetchConfig(repo: repo)
        let config: [String: Any]
        switch configOutcome {
        case .failed(let probe):
            if probe.verdict == .ready {
                // The 404 triage recognised a rootless pair bundle -
                // an already-finished official MTPLX artifact whose
                // speculation comes from the draft model, not an MTP
                // sidecar. Forge routes it to install, same as the
                // mtplx_runtime.json short-circuit above; there is
                // nothing to rebuild.
                return ForgeSourceProbe(
                    verdict: .alreadyMTPLX,
                    hfRepo: repo,
                    sourceFormat: .unknown,
                    hasMtpWeights: false,
                    message: tr("Official MTPLX pair bundle (target + draft). Install it instead of rebuilding."),
                    diagnostic: nil
                )
            }
            return ForgeSourceProbe(
                verdict: .probeFailed,
                hfRepo: repo,
                sourceFormat: .unknown,
                hasMtpWeights: false,
                message: probe.message,
                diagnostic: probe.diagnostic
            )
        case .ok(let dict):
            config = dict
        }

        return await Self.forgeVerdict(
            source: repo,
            config: config,
            tree: await fetchRepoTree(repo: repo),
            indexJSON: { await self.fetchRepoJSON(repo: repo, path: $0) }
        )
    }

    /// The verdict once a source's config and file list are in hand, for a
    /// Hugging Face repo and for a local folder alike. `indexJSON` reads the
    /// safetensors index, asked for only when no MTP sidecar is listed.
    private static func forgeVerdict(
        source: String,
        config: [String: Any],
        tree: (paths: [String], weightBytes: Int64)?,
        indexJSON: (String) async -> [String: Any]?
    ) async -> ForgeSourceProbe {
        let hasMTP = configDeclaresMTP(config)
        let treePaths = tree?.paths
        if !hasMTP {
            return ForgeSourceProbe(
                verdict: .noMtpHeads,
                hfRepo: source,
                sourceFormat: Self.classifySourceFormat(
                    config: config,
                    hasMTP: false,
                    files: treePaths ?? []
                ),
                hasMtpWeights: false,
                message: tr("Architecture has no MTP heads. Forge cannot synthesize them. Pick a model with `mtp_num_hidden_layers > 0` in config.json.")
            )
        }

        guard let paths = treePaths else {
            return ForgeSourceProbe(
                verdict: .probeFailed,
                hfRepo: source,
                sourceFormat: .unknown,
                hasMtpWeights: false,
                message: tr("Couldn't inspect repository files to verify published weights."),
                diagnostic: "tree_unavailable"
            )
        }

        let hasPublishedWeights = Self.treeHasPublishedWeights(paths)
        let format = Self.classifySourceFormat(config: config, hasMTP: true, files: paths)
        if !hasPublishedWeights {
            return ForgeSourceProbe(
                verdict: .noMtpHeads,
                hfRepo: source,
                sourceFormat: format,
                hasMtpWeights: false,
                message: tr("Source is config-only: no model weights (*.safetensors) are present, so there is nothing to forge."),
                diagnostic: "missing_weights"
            )
        }

        let hasSidecar = Self.treeHasMTPSidecar(paths, config: config)
        var hasIndexMTPWeights = false
        if !hasSidecar {
            if let indexPath = Self.safetensorsIndexPath(in: paths) {
                guard let indexJSON = await indexJSON(indexPath) else {
                    return ForgeSourceProbe(
                        verdict: .probeFailed,
                        hfRepo: source,
                        sourceFormat: format,
                        hasMtpWeights: false,
                        message: tr("Couldn't inspect repository files to verify published weights."),
                        diagnostic: "index_unavailable"
                    )
                }
                let indexEvidence = Self.indexHasPublishedMTPWeights(
                    indexJSON,
                    indexPath: indexPath,
                    config: config,
                    publishedPaths: paths
                )
                if !indexEvidence {
                    return ForgeSourceProbe(
                        verdict: .noMtpHeads,
                        hfRepo: source,
                        sourceFormat: format,
                        hasMtpWeights: false,
                        message: tr("No MTP head weights were found in the published files. Forge cannot synthesize missing MTP weights."),
                        diagnostic: "missing_mtp_weights"
                    )
                }
                hasIndexMTPWeights = true
            } else if Self.configuredMTPSidecarPath(in: config) != nil {
                return ForgeSourceProbe(
                    verdict: .noMtpHeads,
                    hfRepo: source,
                    sourceFormat: format,
                    hasMtpWeights: false,
                    message: tr("No MTP head weights were found in the published files. Forge cannot synthesize missing MTP weights."),
                    diagnostic: "missing_mtp_weights"
                )
            }
        }

        let hasMtpWeights = hasSidecar || hasIndexMTPWeights
        let weightBytes = tree?.weightBytes ?? 0
        return ForgeSourceProbe(
            verdict: .forgeable,
            hfRepo: source,
            sourceFormat: format,
            hasMtpWeights: hasMtpWeights,
            estimatedSizeBytes: weightBytes > 0 ? weightBytes : nil,
            estimatedPeakGiB: Self.estimatedForgedPeakGiB(sourceWeightBytes: weightBytes, format: format),
            modelType: Self.declaredModelType(config),
            message: Self.forgeableMessage(format: format, hasSidecar: hasSidecar)
        )
    }

    /// `forgeProbe` for a model folder on this Mac: the same checks, read
    /// from its files. `folder` is the canonical path, which is also the
    /// source `mtplx forge build --repo` is given.
    private static func forgeProbe(localFolder folder: String) async -> ForgeSourceProbe {
        let root = URL(fileURLWithPath: folder, isDirectory: true)
        func json(_ path: String) -> [String: Any]? {
            (try? Data(contentsOf: root.appendingPathComponent(path)))
                .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        }
        guard let config = json("config.json") else {
            return ForgeSourceProbe(
                verdict: .probeFailed,
                hfRepo: folder,
                sourceFormat: .unknown,
                hasMtpWeights: false,
                message: tr("This folder has no config.json, so it is not a model folder."),
                diagnostic: "missing_config"
            )
        }
        if let runtime = json("mtplx_runtime.json") {
            return ForgeSourceProbe(
                verdict: .alreadyMTPLX,
                hfRepo: folder,
                sourceFormat: runtime["mtp_sidecar"] != nil ? .mlxAffineWithMtp : .mlxAffine,
                hasMtpWeights: true,
                message: tr(
                    "Already MTPLX-branded (depth %lld verified). Install instead of rebuilding.",
                    (runtime["mtp_depth_max"] as? Int) ?? 1
                ),
                diagnostic: nil
            )
        }
        return await forgeVerdict(
            source: folder,
            config: config,
            tree: localFileList(folder: folder),
            indexJSON: { json($0) }
        )
    }

    /// A folder's files as a repo's file list gives them: paths relative to
    /// the folder, and the size of its weights. Hidden entries are left out.
    private static func localFileList(folder: String) -> (paths: [String], weightBytes: Int64) {
        let root = URL(fileURLWithPath: folder, isDirectory: true)
        var paths: [String] = []
        var weightBytes: Int64 = 0
        let files = FileManager.default.enumerator(atPath: folder)
        while let path = files?.nextObject() as? String {
            if path.split(separator: "/").contains(where: { $0.hasPrefix(".") }) { continue }
            paths.append(path)
            // A Hugging Face cache snapshot lists its shards as links.
            if path.lowercased().hasSuffix(".safetensors"),
               let size = try? root.appendingPathComponent(path).resolvingSymlinksInPath()
                   .resourceValues(forKeys: [.fileSizeKey]).fileSize {
                weightBytes += Int64(size)
            }
        }
        return (paths, weightBytes)
    }

    /// The `model_type` a source's config states: the text tower's where
    /// there is one, else the root's.
    static func declaredModelType(_ config: [String: Any]) -> String? {
        let text = config["text_config"] as? [String: Any]
        return (text?["model_type"] as? String) ?? (config["model_type"] as? String)
    }

    /// Memory the forged model needs to run, from the size of the source's
    /// weights. A full-precision source (16 bits a weight) is forged to
    /// about 4.5 at the default recipe (4-bit, group 64, plus scales); a
    /// source that is already quantized keeps its size. Running a pack
    /// takes about a fifth more than its weights. An estimate for the plan's
    /// "fits this Mac" line, never a measurement: nil when the hub gave no
    /// sizes, so the plan says nothing instead of "fits everywhere".
    static func estimatedForgedPeakGiB(sourceWeightBytes: Int64, format: ForgeSourceFormat) -> Double? {
        guard sourceWeightBytes > 0 else { return nil }
        let forgedShare: Double
        switch format {
        case .bf16Native, .hfSafetensors, .unknown: forgedShare = 4.5 / 16
        case .mlxAffine, .mlxAffineWithMtp, .compressedTensorsAwq, .compressedTensorsNvfp4: forgedShare = 1
        }
        return Double(sourceWeightBytes) * forgedShare * 1.2 / 1_073_741_824
    }

    private func fetchMtplxRuntimeJSON(repo: String) async -> [String: Any]? {
        await fetchRepoJSON(repo: repo, path: "mtplx_runtime.json")
    }

    /// GET `<endpoint>/<repo>/resolve/main/<path>` and decode a JSON
    /// object. `nil` on any failure - callers treat these fetches as
    /// best-effort signals, never hard errors.
    private func fetchRepoJSON(repo: String, path: String) async -> [String: Any]? {
        await fetchRepoJSON(repo: repo, revision: "main", path: path)
    }

    private func fetchRepoJSON(
        repo: String,
        revision: String,
        path: String
    ) async -> [String: Any]? {
        guard let url = URL(string: "\(endpointBase)/\(repo)/resolve/\(revision)/\(path)") else {
            return nil
        }
        do {
            let (status, body) = try await runner(url, "GET")
            guard status == 200 else { return nil }
            return try? JSONSerialization.jsonObject(with: body) as? [String: Any]
        } catch {
            return nil
        }
    }

    /// Classify the source artifact's quantization layout from `config.json`
    /// and the published file tree (matching `mtplx/commands/forge.py:523`).
    /// Detection priority:
    ///
    /// 1. `quantization_config` indicating compressed-tensors NVFP4 / FP4
    ///    (`nvfp4`/`fp4` hints or `config_groups.*.weights.type == "float"`) →
    ///    `.compressedTensorsNvfp4` (never misclassified as AWQ).
    /// 2. `quantization_config.quant_method == "compressed-tensors"` INT4 or
    ///    AWQ hints → `.compressedTensorsAwq`. Needs the AWQ → MLX-affine path.
    /// 3. `mlx_lm_extra_tensors.mtp_file` present → already an MLX artifact
    ///    with packed MTP sidecar. Verify-only.
    /// 4. `quantization` block with MLX-style fields → `.mlxAffine`.
    /// 5. Unquantized default: `.bf16Native` when MTP is declared (and weights
    ///    are present when `files` is supplied), `.hfSafetensors` when
    ///    published safetensors weights exist, otherwise `.unknown` for
    ///    config-only repos with no weight files.
    static func classifySourceFormat(
        config: [String: Any],
        hasMTP: Bool,
        files: [String]? = nil
    ) -> ForgeSourceFormat {
        let textConfig = (config["text_config"] as? [String: Any]) ?? [:]
        let quantConfig = (config["quantization_config"] as? [String: Any])
            ?? (textConfig["quantization_config"] as? [String: Any])
        if let quantConfig {
            let quantText = Self.quantizationText(quantConfig)
            if Self.isCompressedTensorsNVFP4(quant: quantConfig, quantText: quantText) {
                return .compressedTensorsNvfp4
            }
            if Self.isCompressedTensorsAWQ(quant: quantConfig, quantText: quantText) {
                return .compressedTensorsAwq
            }
        }
        if let extras = config["mlx_lm_extra_tensors"] as? [String: Any],
           extras["mtp_file"] != nil {
            return .mlxAffineWithMtp
        }
        if config["quantization"] is [String: Any] || textConfig["quantization"] is [String: Any] {
            return .mlxAffine
        }
        if let files {
            guard Self.treeHasPublishedWeights(files) else {
                return .unknown
            }
            return hasMTP ? .bf16Native : .hfSafetensors
        }
        return hasMTP ? .bf16Native : .unknown
    }

    private static func quantizationText(_ quant: [String: Any]) -> String {
        var parts: [String] = []
        for key in ["quant_method", "format", "bits", "group_size", "desc_act", "scheme"] {
            if let value = quant[key] {
                parts.append(String(describing: value))
            }
        }
        for value in quant.values {
            if let str = value as? String {
                parts.append(str)
            }
        }
        return parts.joined(separator: " ").lowercased()
    }

    private static func isCompressedTensorsNVFP4(quant: [String: Any], quantText: String) -> Bool {
        if quantText.contains("nvfp4") || quantText.contains("fp4") {
            return true
        }
        let method = (quant["quant_method"] as? String)?.lowercased() ?? ""
        guard method == "compressed-tensors" || method == "compressed_tensors" else {
            return false
        }
        guard let groups = quant["config_groups"] as? [String: Any] else {
            return false
        }
        for value in groups.values {
            guard let group = value as? [String: Any],
                  let weights = group["weights"] as? [String: Any],
                  let weightType = (weights["type"] as? String)?.lowercased()
            else { continue }
            if weightType == "float" {
                return true
            }
        }
        return false
    }

    private static func isCompressedTensorsAWQ(quant: [String: Any], quantText: String) -> Bool {
        let method = (quant["quant_method"] as? String)?.lowercased() ?? ""
        let format = (quant["format"] as? String)?.lowercased() ?? ""
        if method == "awq" || method.contains("awq") || quantText.contains("autoawq") || quantText.contains("awq") {
            return true
        }
        let isCompressedTensors = method == "compressed-tensors"
            || method == "compressed_tensors"
            || format.contains("compressed-tensors")
            || format.contains("compressed_tensors")
            || quantText.contains("compressed")
        guard isCompressedTensors else { return false }
        guard let groups = quant["config_groups"] as? [String: Any] else {
            return true
        }
        for value in groups.values {
            guard let group = value as? [String: Any],
                  let weights = group["weights"] as? [String: Any],
                  let weightType = (weights["type"] as? String)?.lowercased()
            else { continue }
            if weightType == "int" {
                return true
            }
        }
        return false
    }

    private static func forgeableMessage(format: ForgeSourceFormat, hasSidecar: Bool) -> String {
        switch format {
        case .compressedTensorsAwq:
            return tr("AWQ source detected (compressed-tensors format). Forge will convert the body to MLX-affine and extract the MTP sidecar.")
        case .compressedTensorsNvfp4:
            return tr("Compressed-tensors NVFP4 MTP source detected. Forge will convert FP4 weights to MLX-affine and verify.")
        case .mlxAffineWithMtp:
            return tr("MLX-affine artifact with packed MTP sidecar. Forge will requantize the body and re-pack.")
        case .mlxAffine:
            return hasSidecar ? tr("MLX-affine source. Forge will package the MTP sidecar from mtp.safetensors.") : tr("MLX-affine source. Forge will package the MTP sidecar from the main shards.")
        case .bf16Native:
            return tr("BF16 source with MTP heads. Forge will quantize the body and keep MTP weights at BF16 (safest).")
        case .hfSafetensors:
            return tr("Hugging Face source. Forge will convert to MLX and pack the MTP sidecar.")
        case .unknown:
            return tr("Source detected but format is unfamiliar. Forge will attempt a BF16-native recipe; review the Plan step carefully.")
        }
    }

    private enum ConfigOutcome {
        case ok([String: Any])
        case failed(OtherModelProbe)
    }

    // MARK: - Step 1: GET <endpoint>/<repo>/resolve/main/config.json
    //
    // The Hub's raw-file route can occasionally stall long enough to
    // trip URLSession's short onboarding timeout, especially for
    // generated MLX configs with large per-tensor quantization maps.
    // On transport errors, transient HTTP failures, or malformed raw
    // responses, fall back to the model API's `config` expansion. The
    // raw file remains authoritative and auth/404 handling stays
    // unchanged.

    private func fetchConfig(repo: String) async -> ConfigOutcome {
        guard let url = URL(string: "\(endpointBase)/\(repo)/resolve/main/config.json") else {
            return .failed(OtherModelProbe(
                verdict: .probeFailed,
                hfRepo: repo,
                message: tr("Could not build URL for config.json."),
                diagnostic: "url_build_failed"
            ))
        }
        do {
            let (status, body) = try await runner(url, "GET")
            switch status {
            case 200:
                break
            case 401, 403:
                return .failed(OtherModelProbe(
                    verdict: .probeFailed,
                    hfRepo: repo,
                    message: tr("This repo is private or gated. Public Hugging Face models download without a login."),
                    diagnostic: "http_\(status)"
                ))
            case 404:
                // A missing config.json does not mean a missing repo:
                // GGUF exports carry no config.json at all, and they
                // are exactly what users paste when a model trends
                // with "MTP" in its name. One metadata GET separates
                // "typo" from "wrong format" so the message can help
                // instead of claiming the repo does not exist.
                return .failed(await classifyMissingConfig(repo: repo))
            default:
                if let config = await fetchConfigFromModelAPI(repo: repo) {
                    return .ok(config)
                }
                return .failed(OtherModelProbe(
                    verdict: .probeFailed,
                    hfRepo: repo,
                    message: tr("config.json is unavailable (HTTP %@).", String(status)),
                    diagnostic: "http_\(status)"
                ))
            }
            guard let json = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else {
                if let config = await fetchConfigFromModelAPI(repo: repo) {
                    return .ok(config)
                }
                return .failed(OtherModelProbe(
                    verdict: .probeFailed,
                    hfRepo: repo,
                    message: tr("config.json was malformed."),
                    diagnostic: "config_decode_failed"
                ))
            }
            return .ok(json)
        } catch {
            if let config = await fetchConfigFromModelAPI(repo: repo) {
                return .ok(config)
            }
            return .failed(OtherModelProbe(
                verdict: .probeFailed,
                hfRepo: repo,
                message: tr("Couldn't fetch config.json."),
                diagnostic: error.localizedDescription
            ))
        }
    }

    /// Uses Hugging Face's compact model metadata to recover from a
    /// raw-file failure. The indexed config is accepted only when it
    /// carries a positive MTP marker; the Hub intentionally omits many
    /// model-specific fields from that representation, so treating its
    /// absence as "no MTP" would create a false negative. Prefer the
    /// returned immutable revision to retry the complete raw config,
    /// retaining the indexed config only as a last positive signal.
    /// Failures return nil so the caller preserves the original raw-file
    /// diagnostic.
    private func fetchConfigFromModelAPI(repo: String) async -> [String: Any]? {
        guard var components = URLComponents(string: "\(endpointBase)/api/models/\(repo)") else {
            return nil
        }
        components.queryItems = [
            URLQueryItem(name: "expand", value: "config"),
            URLQueryItem(name: "expand", value: "sha"),
        ]
        guard let url = components.url else { return nil }
        guard let (status, body) = try? await runner(url, "GET"), status == 200 else {
            return nil
        }
        guard let metadata = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else {
            return nil
        }
        let indexedConfig = (metadata["config"] as? [String: Any]) ?? [:]

        if let revision = metadata["sha"] as? String,
           !revision.isEmpty,
           revision.unicodeScalars.allSatisfy({
               CharacterSet.alphanumerics.contains($0)
           }),
           let config = await fetchRepoJSON(
               repo: repo,
               revision: revision,
               path: "config.json"
           ) {
            return config
        }
        return Self.configDeclaresMTP(indexedConfig) ? indexedConfig : nil
    }

    // MARK: - Missing-config triage

    /// Decides what a config.json 404 actually means by asking the
    /// repo metadata endpoint. Three honest outcomes instead of one
    /// wrong one: the repo is GGUF (unsupported binary format),
    /// the repo exists but is unreadable, or the repo truly is not
    /// there.
    private func classifyMissingConfig(repo: String) async -> OtherModelProbe {
        let fallback = OtherModelProbe(
            verdict: .probeFailed,
            hfRepo: repo,
            message: tr("Repository or config.json not found on Hugging Face."),
            diagnostic: "http_404"
        )
        guard let url = URL(string: "\(endpointBase)/api/models/\(repo)") else {
            return fallback
        }
        guard let (status, body) = try? await runner(url, "GET") else {
            return fallback
        }
        switch status {
        case 200:
            break
        case 401, 403:
            // Live behavior: the metadata endpoint answers 401 for
            // repos that do not exist at all. HF deliberately blurs
            // missing and private, so the message covers both.
            return OtherModelProbe(
                verdict: .probeFailed,
                hfRepo: repo,
                message: tr("This repo doesn't exist on Hugging Face, or it's private or gated. Check the name; public models download without a login."),
                diagnostic: "repo_not_found_or_gated"
            )
        case 404:
            return OtherModelProbe(
                verdict: .probeFailed,
                hfRepo: repo,
                message: tr("This repo doesn't exist on Hugging Face. Check the name and try again."),
                diagnostic: "repo_not_found"
            )
        default:
            return fallback
        }
        let metadata = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
        let tags = (metadata["tags"] as? [String]) ?? []
        let siblings = (metadata["siblings"] as? [[String: Any]]) ?? []
        // Rootless assistant-pair bundles (the official Gemma 4 repos)
        // publish NO root config.json by design: configs live under
        // target/ and draft/ with mtplx_pair.json at the bundle root.
        // The daemon accepts exactly this shape (`_inspect_hf_model`,
        // mtplx/artifacts.py): the file listing names mtplx_pair.json
        // and both the pair manifest and target/config.json load. The
        // probe must reach the same verdict instead of refusing what
        // the engine can run. Fetch/parse failures fall through to the
        // honest classifications below.
        let hasPairManifest = siblings.contains {
            (($0["rfilename"] as? String) ?? "") == "mtplx_pair.json"
        }
        if hasPairManifest, let pairBundle = await classifyPairBundle(repo: repo) {
            return pairBundle
        }
        let hasGGUF = tags.contains { $0.lowercased() == "gguf" }
            || siblings.contains {
                (($0["rfilename"] as? String) ?? "").lowercased().hasSuffix(".gguf")
            }
        if hasGGUF {
            let source = Self.baseModelSuggestion(
                tags: tags,
                cardData: metadata["cardData"] as? [String: Any]
            )
            let pointer = source.map {
                tr("This one was made from %@. Paste that repo instead and Forge can convert it.", $0)
            } ?? tr("Paste the original repo it was made from instead and Forge can convert it.")
            return OtherModelProbe(
                verdict: .probeFailed,
                hfRepo: repo,
                message: tr("GGUF repos aren't supported: MTPLX runs MLX models, not GGUF files. %@", pointer),
                diagnostic: "gguf_repo"
            )
        }
        return OtherModelProbe(
            verdict: .probeFailed,
            hfRepo: repo,
            message: tr("This repo exists but has no config.json, so MTPLX can't read it. If it's a converted export, paste the original repo instead."),
            diagnostic: "config_missing"
        )
    }

    /// Validates a rootless pair bundle the way the daemon does
    /// (`_inspect_hf_model`, mtplx/artifacts.py): the pair manifest
    /// AND target/config.json must BOTH fetch and parse before the
    /// repo is accepted. Returns `nil` on any failure so the caller
    /// falls back to the existing "exists but unreadable" outcome.
    private func classifyPairBundle(repo: String) async -> OtherModelProbe? {
        guard await fetchRepoJSON(repo: repo, path: "mtplx_pair.json") != nil,
              let targetConfig = await fetchRepoJSON(repo: repo, path: "target/config.json")
        else {
            return nil
        }
        // Mirror the daemon's identity extraction: architectures read
        // the root config first, then text_config; model_type checks
        // text_config first, then the root.
        let textConfig = (targetConfig["text_config"] as? [String: Any]) ?? targetConfig
        let architecture = (targetConfig["architectures"] as? [String])?.first
            ?? (textConfig["architectures"] as? [String])?.first
        let modelType = (textConfig["model_type"] as? String)
            ?? (targetConfig["model_type"] as? String)
        let described = (architecture ?? modelType).map { tr(" (%@ target + draft)", $0) }
            ?? tr(" (target + draft)")
        return OtherModelProbe(
            verdict: .ready,
            hfRepo: repo,
            message: tr("MTPLX pair bundle detected%@. Ready to download.", described)
        )
    }

    /// Pulls the source repo out of HF metadata. Plain
    /// `base_model:Org/Name` tags win; relation-prefixed tags
    /// (`base_model:quantized:Org/Name`) and cardData are fallbacks.
    static func baseModelSuggestion(tags: [String], cardData: [String: Any]?) -> String? {
        var relationFallback: String?
        for tag in tags {
            guard tag.lowercased().hasPrefix("base_model:") else { continue }
            let value = String(tag.dropFirst("base_model:".count))
            if let colon = value.firstIndex(of: ":") {
                let repoPart = String(value[value.index(after: colon)...])
                if relationFallback == nil, repoPart.contains("/") {
                    relationFallback = repoPart
                }
            } else if value.contains("/") {
                return value
            }
        }
        if let card = cardData?["base_model"] as? String, card.contains("/") {
            return card
        }
        if let cards = cardData?["base_model"] as? [String],
           let first = cards.first(where: { $0.contains("/") }) {
            return first
        }
        return relationFallback
    }

    // MARK: - Step 2: GET <endpoint>/api/models/<repo>/tree/main

    /// The repo's files, and the bytes of its published weights: the tree
    /// lists each file with its size, the real one for a large file.
    private func fetchRepoTree(repo: String) async -> (paths: [String], weightBytes: Int64)? {
        guard let url = URL(string: "\(endpointBase)/api/models/\(repo)/tree/main") else {
            return nil
        }
        guard let (status, body) = try? await runner(url, "GET"), status == 200 else {
            return nil
        }
        guard let entries = try? JSONSerialization.jsonObject(with: body) as? [[String: Any]] else {
            return nil
        }
        return (
            entries.compactMap { $0["path"] as? String },
            Self.publishedWeightBytes(entries)
        )
    }

    /// Sum of the `.safetensors` sizes in a tree listing. A large file
    /// carries its real size under `lfs`; `size` alone is right for the rest.
    static func publishedWeightBytes(_ entries: [[String: Any]]) -> Int64 {
        entries.reduce(Int64(0)) { total, entry in
            guard let path = entry["path"] as? String,
                  path.lowercased().hasSuffix(".safetensors") else { return total }
            let lfs = (entry["lfs"] as? [String: Any])?["size"] as? NSNumber
            let size = lfs ?? (entry["size"] as? NSNumber)
            return total + (size?.int64Value ?? 0)
        }
    }

    /// Requires at least one published `.safetensors` weight shard. An index
    /// filename (`model.safetensors.index.json`) alone is not weight evidence.
    static func treeHasPublishedWeights(_ paths: [String]) -> Bool {
        paths.contains { $0.lowercased().hasSuffix(".safetensors") }
    }

    private static func normalizedRepoRelativePath(_ rawPath: String) -> String {
        var value = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\\", with: "/")
        while value.hasPrefix("./") {
            value.removeFirst(2)
        }
        while value.hasPrefix("/") {
            value.removeFirst()
        }
        return value.lowercased()
    }

    static func configuredMTPSidecarPath(in config: [String: Any]) -> String? {
        if let extras = config["mlx_lm_extra_tensors"] as? [String: Any],
           let mtpFile = extras["mtp_file"] as? String
        {
            let trimmed = mtpFile.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { return trimmed }
        }
        if let mtp = config["mtp"] as? [String: Any] {
            for key in ["mtp_file", "file", "weights_file"] {
                if let value = mtp[key] as? String {
                    let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !trimmed.isEmpty { return trimmed }
                }
            }
        }
        return nil
    }

    static func treeHasMTPSidecar(_ paths: [String], config: [String: Any]? = nil) -> Bool {
        let configured = config.flatMap { Self.configuredMTPSidecarPath(in: $0) }
            .map(Self.normalizedRepoRelativePath)
        for rawPath in paths {
            let path = Self.normalizedRepoRelativePath(rawPath)
            guard path.hasSuffix(".safetensors") else { continue }
            if let configured, path == configured {
                return true
            }
            if path == "mtp.safetensors"
                || path == "model-mtp.safetensors"
                || path == "mtp/weights.safetensors"
                || path.hasSuffix("/mtp.safetensors")
                || (path.contains("/mtp/") && path.hasSuffix(".safetensors"))
            {
                return true
            }
        }
        return false
    }

    static func safetensorsIndexPath(in paths: [String]) -> String? {
        if let root = paths.first(where: { Self.normalizedRepoRelativePath($0) == "model.safetensors.index.json" }) {
            return root
        }
        return paths.first { Self.normalizedRepoRelativePath($0).hasSuffix(".safetensors.index.json") }
    }

    static func indexHasPublishedMTPWeights(
        _ index: [String: Any],
        indexPath: String = "model.safetensors.index.json",
        config: [String: Any],
        publishedPaths: [String]
    ) -> Bool {
        guard let weightMap = index["weight_map"] as? [String: Any], !weightMap.isEmpty else {
            return false
        }
        let publishedShards = Set(
            publishedPaths
                .map(Self.normalizedRepoRelativePath)
                .filter { $0.hasSuffix(".safetensors") }
        )
        guard !publishedShards.isEmpty else { return false }

        let normalizedIndexPath = Self.normalizedRepoRelativePath(indexPath)
        let indexDir: String
        if let slash = normalizedIndexPath.lastIndex(of: "/") {
            indexDir = String(normalizedIndexPath[..<slash]) + "/"
        } else {
            indexDir = ""
        }

        for (key, value) in weightMap {
            guard Self.isMTPTensorKey(key, config: config),
                  let rawShard = value as? String
            else { continue }
            let shard = Self.normalizedRepoRelativePath(rawShard)
            guard !shard.isEmpty else { continue }
            if publishedShards.contains(shard)
                || (!indexDir.isEmpty && publishedShards.contains(indexDir + shard))
            {
                return true
            }
        }
        return false
    }

    static func isMTPTensorKey(_ key: String, config: [String: Any]) -> Bool {
        let lower = key.lowercased()
        if lower.hasPrefix("mtp.")
            || lower.hasPrefix("language_model.mtp.")
            || lower.hasPrefix("model.mtp.")
            || lower.hasPrefix("model.mtp_layers.")
            || lower.hasPrefix("mtp_layers.")
            || lower.hasPrefix("model.nextn.")
            || lower.hasPrefix("nextn.")
        {
            return true
        }
        let mtpLayers = Self.declaredMTPLayerCount(config)
        let hiddenLayers = Self.declaredHiddenLayerCount(config)
        guard mtpLayers > 0, hiddenLayers > 0 else { return false }
        for offset in 0..<mtpLayers {
            let layerIdx = hiddenLayers + offset
            if lower.hasPrefix("model.layers.\(layerIdx).")
                || lower.hasPrefix("language_model.model.layers.\(layerIdx).")
                || lower.hasPrefix("backbone.layers.\(layerIdx).")
                || lower.hasPrefix("layers.\(layerIdx).")
            {
                return true
            }
        }
        return false
    }

    private static func declaredMTPLayerCount(_ config: [String: Any]) -> Int {
        let keyPaths: [[String]] = [
            ["mtp_config", "num_hidden_layers"],
            ["text_config", "mtp_num_hidden_layers"],
            ["mtp_num_hidden_layers"],
            ["text_config", "num_nextn_predict_layers"],
            ["num_nextn_predict_layers"],
            ["text_config", "num_mtp_modules"],
            ["num_mtp_modules"],
        ]
        for path in keyPaths {
            if let value = Self.configInt(config, path), value > 0 {
                return value
            }
        }
        return 0
    }

    private static func declaredHiddenLayerCount(_ config: [String: Any]) -> Int {
        for path in [["text_config", "num_hidden_layers"], ["num_hidden_layers"]] {
            if let value = Self.configInt(config, path), value > 0 {
                return value
            }
        }
        return 0
    }

    /// What the published files say about a repo's MTP weights. `unknown`
    /// is a listing that could not be read: never evidence of absence.
    private enum PublishedMTPWeights {
        case published
        case absent
        case unknown
    }

    /// Looks for the MTP weights where a pack keeps them: the sidecar file
    /// (its configured name included), or inside the main shards as the
    /// safetensors index lists them.
    private func publishedMTPWeights(repo: String, config: [String: Any]) async -> PublishedMTPWeights {
        guard let paths = await fetchRepoTree(repo: repo)?.paths else { return .unknown }
        if Self.treeHasMTPSidecar(paths, config: config) { return .published }
        guard let indexPath = Self.safetensorsIndexPath(in: paths) else { return .absent }
        guard let index = await fetchRepoJSON(repo: repo, path: indexPath) else { return .unknown }
        return Self.indexHasPublishedMTPWeights(
            index,
            indexPath: indexPath,
            config: config,
            publishedPaths: paths
        ) ? .published : .absent
    }

    // MARK: - Architecture detection (config-only, no weight inspection)

    /// One count for every caller, the engine's own (`mtplx/artifacts.py`):
    /// Qwen declares its MTP heads under `text_config`, Inkling 2 Mini
    /// under `mtp_config`, older conversions at the root.
    static func configDeclaresMTP(_ config: [String: Any]) -> Bool {
        declaredMTPLayerCount(config) > 0
    }

    /// Walks a key path inside a JSON dict and coerces the leaf to Int.
    /// Accepts both `Int` and `Double` leaf values because HF configs
    /// sometimes serialise integers as floats.
    private static func configInt(_ config: [String: Any], _ keys: [String]) -> Int? {
        var cursor: Any = config
        for key in keys {
            guard let dict = cursor as? [String: Any], let next = dict[key] else {
                return nil
            }
            cursor = next
        }
        if let int = cursor as? Int { return int }
        if let double = cursor as? Double { return Int(double) }
        return nil
    }

    // MARK: - Repo id sanity

    static func normalizedRepoID(_ rawValue: String) -> String? {
        MTPLXModelOption.normalizedHuggingFaceRepoID(rawValue)
    }

    static func looksLikeRepoID(_ s: String) -> Bool {
        normalizedRepoID(s) != nil
    }

    // MARK: - Default URLSession runner

    @Sendable
    public static func defaultRunner(_ url: URL, _ method: String) async throws -> (Int, Data) {
        var request = URLRequest(url: url)
        request.httpMethod = method
        // Generated MLX configs can exceed 500 KB because they carry
        // per-tensor quantization maps. Twelve seconds produced false
        // "Unknown format" failures on otherwise public, forgeable
        // repos; keep the probe bounded but allow slow Hub responses.
        request.timeoutInterval = 30
        // Hugging Face honors a User-Agent and uses it to gate scraping
        // heuristics. Identify ourselves clearly so a probe failure is
        // traceable in HF logs back to MTPLX.
        request.setValue("MTPLXApp/1 OnboardingProbe", forHTTPHeaderField: "User-Agent")
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        return (status, data)
    }
}
