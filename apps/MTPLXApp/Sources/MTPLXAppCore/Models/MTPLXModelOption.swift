import CryptoKit
import Darwin
import Foundation
import os

public struct MTPLXModelOption: Codable, Equatable, Identifiable, Sendable {
    /// Match the engine's vision-spec probe: metadata and actual tower weights,
    /// never a model-name guess. The picker resolves downloaded aliases first.
    ///
    /// `liveVision` is the running daemon's own answer (`/health`
    /// `vision.enabled`) for this model; when the caller has it, it wins over
    /// anything read from disk.
    public static func supportsVision(model: String, liveVision: Bool? = nil) -> Bool {
        if let liveVision { return liveVision }
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let explicitPath = NSString(string: trimmed).expandingTildeInPath
        let path = FileManager.default.fileExists(atPath: explicitPath)
            ? explicitPath : (MTPLXModelOption.option(matching: trimmed)?.installedLocalPath ?? trimmed)
        let directory = URL(fileURLWithPath: NSString(string: path).expandingTildeInPath)
        // Asked after every state change while the engine is off; the
        // answer needs the whole weight index (megabytes for a Nano pack).
        return PackCheckMemo.answer("vision", directory: directory.path) {
            declaresVision(at: directory)
        }
    }

    private static func declaresVision(at directory: URL) -> Bool {
        let isPair = Self.pathEntryExists(at: directory.appendingPathComponent("mtplx_pair.json"))
        let resolved: (URL, [String: Any])? = isPair
            ? Self.resolvedPairLayout(at: directory).map { ($0.target, $0.targetConfig) }
            : (Self.validJSONObject(at: directory.appendingPathComponent("config.json"))
                ?? Self.validJSONObject(at: directory.appendingPathComponent("params.json")))
                .map { (directory, $0) }
        guard let (weightDir, config) = resolved,
              let visionConfig = (config["vision_config"] as? [String: Any])
                ?? (config["vision_encoder"] as? [String: Any]) else { return false }
        let requireTowerAndProjector = isPair
            || (config["model_type"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "gemma4"
            || (visionConfig["model_type"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "gemma4_vision"
        let indexURL = Self.pathEntryExists(at: weightDir.appendingPathComponent("model.safetensors.index.json"))
            ? weightDir.appendingPathComponent("model.safetensors.index.json")
            : weightDir.appendingPathComponent("consolidated.safetensors.index.json")
        if Self.pathEntryExists(at: indexURL) {
            guard let weights = Self.validJSONObject(at: indexURL)?["weight_map"] as? [String: String] else { return false }
            var hasTower = false, hasProjector = false
            return requireTowerAndProjector
                ? Self.hasTowerAndProjector(weights.keys, hasTower: &hasTower, hasProjector: &hasProjector)
                : weights.keys.contains(where: Self.isVisionTensorName)
        }
        // No index: a single-file pack. The engine finds the tower in the
        // safetensors header (artifacts._VISION_TENSOR_PREFIXES); so does this.
        return Self.singleFileWeightsDeclareVision(in: weightDir, requireTowerAndProjector: requireTowerAndProjector)
    }

    private static func pathEntryExists(at url: URL) -> Bool { (try? FileManager.default.attributesOfItem(atPath: url.path)) != nil }
    private static func validJSONObject(at url: URL) -> [String: Any]? { Self.isNonEmptyRegularFile(at: url) ? Self.readJSONObject(at: url.path) : nil }

    /// Resolve a pair bundle (`mtplx_pair.json`) to contained `target`/`assistant` dirs with parsed configs.
    private static func resolvedPairLayout(at root: URL) -> (target: URL, assistant: URL, targetConfig: [String: Any])? {
        guard let metadata = Self.validJSONObject(at: root.appendingPathComponent("mtplx_pair.json")),
              metadata["layout"] == nil || metadata["layout"] is [String: Any] else { return nil }
        let layout = metadata["layout"] as? [String: Any] ?? [:]
        let canonicalRoot = root.resolvingSymlinksInPath().standardizedFileURL.path
        let prefix = canonicalRoot.hasSuffix("/") ? canonicalRoot : canonicalRoot + "/"
        func subdir(_ key: String) -> (url: URL, canonical: String)? {
            guard layout[key] == nil || layout[key] is String else { return nil }
            let rel = ((layout[key] as? String) ?? key).trimmingCharacters(in: .whitespacesAndNewlines)
            let parts = rel.split(separator: "/")
            guard !rel.isEmpty, !rel.hasPrefix("/"), !rel.hasPrefix("~"), !rel.contains("\0"),
                  !parts.isEmpty, !parts.contains("."), !parts.contains("..") else { return nil }
            let candidate = root.appendingPathComponent(rel, isDirectory: true)
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue else { return nil }
            let canonical = candidate.resolvingSymlinksInPath().standardizedFileURL.path
            guard canonical.hasPrefix(prefix), canonical.count > prefix.count else { return nil }
            return (candidate, canonical)
        }
        guard let target = subdir("target"), let assistant = subdir("assistant"), target.canonical != assistant.canonical,
              let targetConfig = Self.validJSONObject(at: target.url.appendingPathComponent("config.json")),
              Self.validJSONObject(at: assistant.url.appendingPathComponent("config.json")) != nil else { return nil }
        return (target.url, assistant.url, targetConfig)
    }

    /// Engine twin: artifacts._VISION_TENSOR_PREFIXES + Pixtral (Mistral 5 Nano) vision prefixes.
    private static func isVisionTensorName(_ name: String) -> Bool {
        name.hasPrefix("vision_tower.")
            || name.hasPrefix("model.vision_tower.")
            || name.hasPrefix("embed_vision.")
            || name.hasPrefix("model.embed_vision.")
            || name.hasPrefix("model.visual.")
            || name.hasPrefix("visual.")
            || name.hasPrefix("vision_encoder.")
            || name.hasPrefix("patch_merger.")
            || name.hasPrefix("pre_mm_projector_norm.")
            || name.hasPrefix("vision_language_adapter.")
    }

    private static func hasTowerAndProjector<S: Sequence>(_ keys: S, hasTower: inout Bool, hasProjector: inout Bool) -> Bool where S.Element == String {
        for key in keys {
            hasTower = hasTower || key.hasPrefix("vision_tower.") || key.hasPrefix("model.vision_tower.")
            hasProjector = hasProjector || key.hasPrefix("embed_vision.") || key.hasPrefix("model.embed_vision.")
            if hasTower && hasProjector { return true }
        }
        return false
    }

    /// Largest safetensors header this probe will read. A 27B pack's header
    /// is a few hundred KB; the format's own ceiling is 100 MB.
    static let safetensorsHeaderReadLimit = 16 * 1024 * 1024

    /// Tensor names from a safetensors file's header: the 8-byte
    /// little-endian header length, then that many bytes of UTF-8 JSON.
    /// Reads the header only, never tensor data; nil when the file is not a
    /// safetensors file or its header is larger than `limit`.
    static func safetensorsTensorNames(
        at url: URL,
        limit: Int = safetensorsHeaderReadLimit
    ) -> [String]? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let prefix = try? handle.read(upToCount: 8), prefix.count == 8 else { return nil }
        let length = prefix.enumerated().reduce(UInt64(0)) { $0 | (UInt64($1.element) << (8 * UInt64($1.offset))) }
        guard length > 0, length <= UInt64(limit),
              let header = try? handle.read(upToCount: Int(length)), header.count == Int(length),
              let object = (try? JSONSerialization.jsonObject(with: header)) as? [String: Any]
        else { return nil }
        return object.keys.filter { $0 != "__metadata__" }
    }

    /// `model.safetensors` when present, else the folder's other
    /// `.safetensors` files, header only.
    private static func singleFileWeightsDeclareVision(in directory: URL, requireTowerAndProjector: Bool) -> Bool {
        let fm = FileManager.default
        var candidates = [directory.appendingPathComponent("model.safetensors")]
        let others = ((try? fm.contentsOfDirectory(atPath: directory.path)) ?? [])
            .filter { $0.lowercased().hasSuffix(".safetensors") && $0 != "model.safetensors" }
            .sorted()
        candidates.append(contentsOf: others.map { directory.appendingPathComponent($0) })
        var hasTower = false, hasProjector = false
        return candidates.contains { url in
            guard let names = safetensorsTensorNames(at: url) else { return false }
            return requireTowerAndProjector
                ? hasTowerAndProjector(names, hasTower: &hasTower, hasProjector: &hasProjector)
                : names.contains(where: isVisionTensorName)
        }
    }

    public var id: String
    public var displayName: String
    public var shortName: String
    /// Literal fallback text. Catalog and app-created rows also retain the
    /// English localization key separately so descriptions can resolve in
    /// whatever language is active when a picker renders.
    public var detail: String
    private var detailLocalizationKey: String?
    /// Set from the current folder scan. This state is never persisted in a model preference.
    public private(set) var isOnDisconnectedDrive = false
    public var hfModelID: String
    public var localCandidates: [String]
    public var aliases: [String]
    /// Approximate on-disk download size for the artifact in bytes.
    /// Used by the onboarding download step for percentage + ETA, and
    /// by `ModelFeasibility` for disk-space pre-flight (it adds the
    /// 5 GiB headroom `mtplx pull` keeps).
    /// Measured from real on-disk symlink-resolved sizes (Speed) or HF
    /// staging manifests (Quality); FP16 is the exact sum of the
    /// published HF repo files (2026-07-03 audit - FP16 keeps INT4
    /// packs and only downcasts BF16 floats, so it tracks its sibling).
    public var sizeBytes: Int64
    /// Approximate runtime peak unified-memory cost in GiB at the
    /// daemon's default `sustained` profile and a 16k context.
    /// `ModelFeasibility` multiplies by 1.5 for the safe-fit ceiling.
    /// Quality is the measured value from `benchmark_summary.peak_gib`;
    /// Speed and FP16 are conservative estimates from on-disk weight
    /// size + typical KV-cache overhead because their runtime jsons
    /// don't carry a `peak_gib` field.
    public var peakMemoryGiB: Double
    /// Measured peak with the n-gram table streamed from SSD, in GiB, for a
    /// pack that carries one; nil when the pack has no table to stream. The
    /// table is paged in on demand, so this is what the pack needs resident,
    /// while `peakMemoryGiB` stays the figure the pack's card states.
    /// Mirrors CatalogModel.ssd_resident_memory_gib.
    public var ssdResidentMemoryGiB: Double?
    /// A pack that can keep part of its experts on the SSD: Mac memory in GB
    /// to about what percent of its full speed it reaches there, from the
    /// smallest Mac that runs it to the first that holds all of it (100). nil
    /// when the pack has no streamed form. The engine decides the same way
    /// (`expert_placement` in mtplx/memory_plan.py). Mirrors
    /// CatalogModel.streamed_speed.
    public var streamedSpeed: [Int: Int]?
    /// Which Mac tiers the model is recommended for. Drives the green
    /// "Recommended for your Mac" badge on the model-pick step. M1/M2
    /// Speed → FP16 routing happens in `ModelPickStep`, not here.
    public var recommendedFor: [ChipTier]
    /// Target-only AR model (no native MTP head). The engine hard-rejects
    /// MTP loads for these (Laguna), so launches must carry `--no-mtp` and
    /// the depth/auto-tune lane must stay out of the serve command.
    public var arOnly: Bool
    /// Published hidden and intermediate dimensions when a dense checkpoint is not installed yet.
    private var catalogDenseShape: [Int]?
    /// Law 1 catalog vision capability tag (mirrors CatalogModel.supports_vision).
    public var supportsVision: Bool
    public init(
        id: String,
        displayName: String,
        shortName: String,
        detail: String,
        hfModelID: String,
        localCandidates: [String],
        aliases: [String] = [],
        sizeBytes: Int64 = 0,
        peakMemoryGiB: Double = 0,
        ssdResidentMemoryGiB: Double? = nil,
        streamedSpeed: [Int: Int]? = nil,
        recommendedFor: [ChipTier] = [],
        arOnly: Bool = false,
        catalogDenseShape: [Int]? = nil,
        supportsVision: Bool = false
    ) {
        self.id = id
        self.displayName = displayName
        self.shortName = shortName
        self.detail = detail
        self.detailLocalizationKey = nil
        self.hfModelID = hfModelID
        self.localCandidates = localCandidates
        self.aliases = aliases
        self.sizeBytes = sizeBytes
        self.peakMemoryGiB = peakMemoryGiB
        self.ssdResidentMemoryGiB = ssdResidentMemoryGiB
        self.streamedSpeed = streamedSpeed
        self.recommendedFor = recommendedFor
        self.arOnly = arOnly
        self.catalogDenseShape = catalogDenseShape
        self.supportsVision = supportsVision
    }

    public init(
        id: String,
        displayName: String,
        shortName: String,
        localizedDetailKey: String,
        hfModelID: String,
        localCandidates: [String],
        aliases: [String] = [],
        sizeBytes: Int64 = 0,
        peakMemoryGiB: Double = 0,
        ssdResidentMemoryGiB: Double? = nil,
        streamedSpeed: [Int: Int]? = nil,
        recommendedFor: [ChipTier] = [],
        arOnly: Bool = false,
        catalogDenseShape: [Int]? = nil,
        supportsVision: Bool = false
    ) {
        self.init(
            id: id,
            displayName: displayName,
            shortName: shortName,
            detail: localizedDetailKey,
            hfModelID: hfModelID,
            localCandidates: localCandidates,
            aliases: aliases,
            sizeBytes: sizeBytes,
            peakMemoryGiB: peakMemoryGiB,
            ssdResidentMemoryGiB: ssdResidentMemoryGiB,
            streamedSpeed: streamedSpeed,
            recommendedFor: recommendedFor,
            arOnly: arOnly,
            catalogDenseShape: catalogDenseShape,
            supportsVision: supportsVision
        )
        detailLocalizationKey = localizedDetailKey
    }

    /// A row whose pack is on a drive that is not plugged in says so in its
    /// detail line (already localized) instead of its catalog text.
    mutating func markNotConnected(_ text: String) {
        detail = text
        detailLocalizationKey = nil
        isOnDisconnectedDrive = true
    }

    /// The Macs that run the pack with part of its experts on the SSD, by
    /// memory in GB; below them it is refused, above them it is all in memory.
    public var streamedMemoryGiB: Range<Double>? {
        guard let streamedSpeed, let smallest = streamedSpeed.keys.min(),
              let whole = streamedSpeed.filter({ $0.value >= 100 }).keys.min(), smallest < whole
        else { return nil }
        return Double(smallest)..<Double(whole)
    }

    /// The engine does not start the pack on a Mac smaller than it needs, so
    /// the app says so before the download and offers no start. Every other
    /// model starts there with a short window.
    public var refusesSmallerMacs: Bool {
        streamedSpeed != nil || id.hasPrefix("flash-next")
    }

    /// The least unified memory the pack loads in: the smallest Mac that runs
    /// it with experts on the SSD, else its peak with the n-gram table on the
    /// SSD, else its peak. The recommendation filter and the model
    /// card's fit both read this one figure, so a card that is offered is a
    /// card that loads. Mirrors CatalogModel.effective_resident_memory_gib.
    public var effectiveResidentMemoryGiB: Double {
        streamedMemoryGiB?.lowerBound ?? ssdResidentMemoryGiB ?? peakMemoryGiB
    }

    /// Resolves only app-authored catalog text. Arbitrary details supplied by
    /// clients remain literal instead of accidentally becoming table keys.
    public var localizedDetail: String {
        guard let detailLocalizationKey else { return detail }
        return tr(detailLocalizationKey)
    }

    enum CodingKeys: String, CodingKey {
        case id
        case displayName
        case shortName
        case detail
        case detailLocalizationKey
        case hfModelID
        case localCandidates
        case aliases
        case sizeBytes
        case peakMemoryGiB
        case ssdResidentMemoryGiB
        case streamedSpeed
        case recommendedFor
        case arOnly
        case catalogDenseShape
        case supportsVision
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        displayName = try container.decode(String.self, forKey: .displayName)
        shortName = try container.decode(String.self, forKey: .shortName)
        detail = try container.decode(String.self, forKey: .detail)
        detailLocalizationKey = try container.decodeIfPresent(String.self, forKey: .detailLocalizationKey)
            ?? Self.legacyDetailLocalizationKey(for: id)
        hfModelID = try container.decode(String.self, forKey: .hfModelID)
        localCandidates = try container.decode([String].self, forKey: .localCandidates)
        aliases = try container.decodeIfPresent([String].self, forKey: .aliases) ?? []
        sizeBytes = try container.decodeIfPresent(Int64.self, forKey: .sizeBytes) ?? 0
        peakMemoryGiB = try container.decodeIfPresent(Double.self, forKey: .peakMemoryGiB) ?? 0
        ssdResidentMemoryGiB = try container.decodeIfPresent(Double.self, forKey: .ssdResidentMemoryGiB)
        streamedSpeed = try container.decodeIfPresent([Int: Int].self, forKey: .streamedSpeed)
        recommendedFor = try container.decodeIfPresent([ChipTier].self, forKey: .recommendedFor) ?? []
        arOnly = try container.decodeIfPresent(Bool.self, forKey: .arOnly) ?? false
        let decodedID = id
        catalogDenseShape = try container.decodeIfPresent([Int].self, forKey: .catalogDenseShape)
            ?? Self.officialCatalog.first(where: { $0.id == decodedID })?.catalogDenseShape
        supportsVision = try container.decodeIfPresent(Bool.self, forKey: .supportsVision) ?? false
    }

    /// Custom rows created before `detailLocalizationKey` shipped persisted
    /// the already-rendered text. Their stable id prefix identifies the
    /// semantic description without guessing from that old language.
    private static func legacyDetailLocalizationKey(for id: String) -> String? {
        if id.hasPrefix("custom-") {
            return "Custom Hugging Face model. MTPLX will use MTP when the repo includes a sidecar."
        }
        if id.hasPrefix("forged-") {
            return "Forged locally with MTPLX Forge."
        }
        if id.hasPrefix("local:") {
            return "Local MTPLX model in a configured library."
        }
        if id.hasPrefix("local-") {
            return "Local model folder on this Mac."
        }
        return nil
    }

    /// True when `reference` (a model string from configuration: catalog id,
    /// alias, HF id, or a local path) resolves to a target-only AR model.
    /// Used by the command builder so every app launch path carries the
    /// correct `--no-mtp` shape without each caller re-deriving it.
    public static func isAROnlyReference(_ reference: String) -> Bool {
        let trimmed = reference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let lower = trimmed.lowercased()
        for option in MTPLXModelOption.officialCatalog where option.arOnly {
            if option.id.lowercased() == lower { return true }
            if option.hfModelID.lowercased() == lower { return true }
            if option.aliases.contains(where: { $0.lowercased() == lower }) { return true }
            let tail = (trimmed as NSString).lastPathComponent.lowercased()
            let hfTail = (option.hfModelID as NSString).lastPathComponent.lowercased()
            let hfSafeDir = option.hfModelID.replacingOccurrences(of: "/", with: "--").lowercased()
            if !tail.isEmpty, tail == hfTail || tail == hfSafeDir {
                return true
            }
            if option.localCandidates.contains(where: {
                Self.expand($0).lowercased() == Self.expand(trimmed).lowercased()
            }) {
                return true
            }
        }
        return Self.modelFamily(for: trimmed) == "laguna"
    }

    public var resolvedReference: String {
        installedLocalPath ?? hfModelID
    }

    public func resolvedReference(in library: ModelLibrary) -> String {
        installedLocalPath(in: library) ?? hfModelID
    }

    /// A folder the user chose on this Mac (`localFolderModel(path:)`):
    /// its only identity is its path, so the picker and the chrome label
    /// treat it differently from a forged or Hugging Face entry.
    public var isLocalFolder: Bool {
        id.hasPrefix("local-")
    }

    /// First `localCandidates` entry that is a **completely
    /// downloaded** MTPLX install on disk - has the metadata files,
    /// the MTP sidecar, AND every weight shard referenced by the
    /// safetensors index. Runtime launchability belongs to the daemon:
    /// the app should attempt the selected complete model and surface
    /// the real startup result.
    public var installedLocalPath: String? {
        installedLocalPath(in: .default)
    }

    /// Whether any folder this model could be installed in exists, complete
    /// or not. A first list calls such a row "Checking" until the check
    /// has said whether the pack in it is whole.
    public func hasFolder(in library: ModelLibrary) -> Bool {
        guard Self.localModelScanEnabled else { return false }
        let libraryCandidates = Self.canonicalFolderPath(hfModelID) == nil
            ? library.candidatePaths(for: hfModelID)
            : []
        return (libraryCandidates + localCandidates).contains {
            FileManager.default.fileExists(atPath: Self.expand($0))
        }
    }

    public func installedLocalPath(in library: ModelLibrary) -> String? {
        guard Self.localModelScanEnabled else { return nil }
        var seen: Set<String> = []
        let expectedRepoID = Self.normalizedHuggingFaceRepoID(hfModelID)
        let libraryCandidates = Self.canonicalFolderPath(hfModelID) == nil
            ? library.candidatePaths(for: hfModelID)
            : []
        let candidates = libraryCandidates + localCandidates
        for candidate in candidates {
            let expanded = Self.expand(candidate)
            let canonical = ModelLibrary.canonicalURL(for: expanded).path
            guard seen.insert(canonical).inserted else { continue }
            guard FileManager.default.fileExists(atPath: expanded) else { continue }
            if Self.hasCompleteInstall(at: expanded, expectedRepoID: expectedRepoID), packIdentityProblem(at: expanded) == nil {
                return canonical
            }
        }
        return nil
    }

    /// What a pack says about itself in its own `mtplx-pack.json`.
    public struct PackIdentity: Equatable, Sendable {
        public var source: String
        public var recipe: String
        public var precisionVariant: String?
    }

    /// A folder that carries an Inkling pack's name is taken for that pack only when its
    /// mtplx-pack.json says it is that build: the source, the recipe, and the FP16 siblings'
    /// precision variant. The Mac the packs were built on kept two research builds under the
    /// published repository names (20 November), and a name alone served them as the catalog
    /// pack. The upstream revision is not pinned: a pack rebuilt from new weights moves it, and an
    /// older app would then refuse the new download. Mirrors `PACK_IDENTITIES` in
    /// mtplx/model_catalog.py.
    static let packIdentities: [String: PackIdentity] = {
        let source = "thinkingmachines/Inkling-2-Mini"
        let nano = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        return [
            "inkling2-mini-bare-speed": PackIdentity(source: source, recipe: "bare-speed"),
            "inkling2-mini-optimized-speed": PackIdentity(source: source, recipe: "speed"),
            "inkling2-mini-optimized-quality": PackIdentity(source: source, recipe: "quality"),
            "inkling2-mini-bare-speed-fp16": PackIdentity(source: source, recipe: "bare-speed", precisionVariant: "fp16"),
            "inkling2-mini-optimized-speed-fp16": PackIdentity(source: source, recipe: "speed", precisionVariant: "fp16"),
            "inkling2-mini-optimized-quality-fp16": PackIdentity(source: source, recipe: "quality", precisionVariant: "fp16"),
            "mistral5-nano-bare-speed": PackIdentity(source: nano, recipe: "bare-speed"),
            "mistral5-nano-optimized-speed": PackIdentity(source: nano, recipe: "optimized-speed"),
            "mistral5-nano-optimized-quality": PackIdentity(source: nano, recipe: "optimized-quality"),
            "mistral5-nano-bare-speed-fp16": PackIdentity(source: nano, recipe: "bare-speed", precisionVariant: "fp16"),
            "mistral5-nano-optimized-speed-fp16": PackIdentity(source: nano, recipe: "optimized-speed", precisionVariant: "fp16"),
            "mistral5-nano-optimized-quality-fp16": PackIdentity(source: nano, recipe: "optimized-quality", precisionVariant: "fp16"),
        ]
    }()

    static let qwen35FourBSpeedV2CatalogID = "qwen35-4b-optimized-speed-v2"
    static let qwen35FourBSpeedV2FP16CatalogID = "qwen35-4b-optimized-speed-v2-fp16"
    static let qwen35FourBSpeedV2CatalogIDs: Set<String> = [
        qwen35FourBSpeedV2CatalogID,
        qwen35FourBSpeedV2FP16CatalogID,
    ]
    private static let qwen35FourBSpeedV2ExpectedBodyBits = 6

    var hasPinnedPackIdentity: Bool {
        Self.packIdentities[id] != nil
            || Self.qwen35FourBSpeedV2CatalogIDs.contains(id)
    }

    var packIdentityFileName: String {
        Self.qwen35FourBSpeedV2CatalogIDs.contains(id) ? "config.json" : "mtplx-pack.json"
    }

    private static func jsonInteger(_ value: Any?) -> Int? {
        guard let number = value as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
        let doubleValue = number.doubleValue
        guard doubleValue.rounded() == doubleValue else { return nil }
        return number.intValue
    }

    /// Quantization bit widths declared by a local folder's `config.json` and
    /// `mtplx_runtime.json` (`forge_provenance.forge_recipe.body_bits`). Used to
    /// distinguish the official 6-bit 4B V2 packs (BF16 and FP16) from local
    /// experimental folders (such as the 5-bit experiment) sharing the same basename.
    private static func declaredQuantizationBits(at directory: String) -> [Int] {
        let dirURL = URL(fileURLWithPath: directory, isDirectory: true)
        var bits: [Int] = []
        if let config = Self.readJSONObject(at: dirURL.appendingPathComponent("config.json").path) {
            if let policy = config["mtplx_policy"] as? [String: Any],
               let recipe = policy["recipe"] as? [String: Any],
               let bodyBits = Self.jsonInteger(recipe["body_bits"]) {
                bits.append(bodyBits)
            }
            for container in [config, config["text_config"] as? [String: Any]].compactMap({ $0 }) {
                for key in ["quantization", "quantization_config"] {
                    if let quant = container[key] as? [String: Any],
                       let value = Self.jsonInteger(quant["bits"]) {
                        bits.append(value)
                    }
                }
            }
        }
        if let runtime = Self.readJSONObject(at: dirURL.appendingPathComponent("mtplx_runtime.json").path),
           let provenance = runtime["forge_provenance"] as? [String: Any],
           let recipe = provenance["forge_recipe"] as? [String: Any],
           let bodyBits = Self.jsonInteger(recipe["body_bits"]) {
            bits.append(bodyBits)
        }
        return bits
    }

    private static func declaresConflictingQwen35FourBV2Bits(at directory: String) -> Bool {
        declaredQuantizationBits(at: directory).contains { $0 != qwen35FourBSpeedV2ExpectedBodyBits }
    }

    /// Why the folder at `path` is not this pack although it carries its name; nil when it is,
    /// or when the catalog pins no identity for this pack. Mirrors `pack_identity_problem`.
    public func packIdentityProblem(at path: String) -> String? {
        if Self.qwen35FourBSpeedV2CatalogIDs.contains(id) {
            let expanded = Self.expand(path)
            let declaredBits = Self.declaredQuantizationBits(at: expanded)
            if let mismatch = declaredBits.first(where: { $0 != Self.qwen35FourBSpeedV2ExpectedBodyBits }) {
                return "its quantization recipe is \(mismatch)-bit, not \(displayName)"
            }
            guard declaredBits.contains(Self.qwen35FourBSpeedV2ExpectedBodyBits) else {
                return "it has no 6-bit config or runtime recipe, so it cannot be shown to be \(displayName)"
            }
            return nil
        }
        guard let expected = Self.packIdentities[id] else { return nil }
        let stampURL = URL(fileURLWithPath: Self.expand(path), isDirectory: true)
            .appendingPathComponent("mtplx-pack.json")
        guard let data = try? Data(contentsOf: stampURL) else {
            return "it has no readable mtplx-pack.json, so it cannot be shown to be \(displayName)"
        }
        guard let stamp = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            return "its mtplx-pack.json is not a pack description, so it cannot be shown to be \(displayName)"
        }
        func text(_ key: String) -> String? {
            guard let value = stamp[key] as? String, !value.isEmpty else { return nil }
            return value
        }
        let found = PackIdentity(
            source: text("source") ?? "",
            recipe: text("recipe") ?? "",
            precisionVariant: text("precision_variant")
        )
        if found == expected { return nil }
        let built = text("display_name")?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let precision = found.precisionVariant.map { ", \($0)" } ?? ""
        let recipe = found.recipe.isEmpty ? "missing" : found.recipe
        return "its mtplx-pack.json says it is \(built.isEmpty ? "another build" : built) (recipe \(recipe)\(precision)), not \(displayName)"
    }

    public var isInstalled: Bool {
        installedLocalPath != nil
    }

    public func isInstalled(in library: ModelLibrary) -> Bool {
        installedLocalPath(in: library) != nil
    }

    public var modelFamily: String {
        Self.modelFamily(for: hfModelID)
    }

    /// The checkpoint architecture the native engine's sites key on: the
    /// `model_type` of the pack's config.json (`qwen4_exp` for Flash-Next,
    /// `qwen4_moe` for Qwen4-35B-A3B, `qwen3_5_moe` for Qwen 3.6 35B-A3B,
    /// `qwen3_5` for dense 4B/9B/27B, `inkling2_loop` for Inkling 2 Mini).
    /// Named only where the catalog's name or installed config says it for
    /// sure; nil means no claim, so no V3 badge.
    public var checkpointArchitecture: String? {
        if let config = localCheckpointConfig {
            let type = config["model_type"] as? String
            if type == "qwen3_5_text" { return "qwen3_5" }
            if type == "qwen4_text" { return Qwen4Family.dense }
            if type == "qwen4_moe_text" { return Qwen4Family.moe }
            return type
        }
        return denseVerifyShape == nil ? Self.checkpointArchitecture(for: hfModelID) : "qwen3_5"
    }

    private var localCheckpointConfig: [String: Any]? {
        let path = anyLocalCandidatePath ?? hfModelID
        guard path.hasPrefix("/") || path.hasPrefix("~") else { return nil }
        let file = URL(fileURLWithPath: Self.expand(path)).appendingPathComponent("config.json")
        return Self.readJSONObject(at: file.path)
    }

    /// The hybrid-attention geometries the engine's dense verify serves, by
    /// depth: the 4B and 9B at 32 layers, the 27B at 64. The engine's own
    /// table is `DENSE_VERIFY_GEOMETRIES`; a pack of any other depth makes
    /// no claim. Checking 32 layers alone left every 27B without its badge.
    private static let denseVerifyGeometries: [Int: (heads: Int, valueHeads: Int)] = [
        32: (heads: 16, valueHeads: 32),
        64: (heads: 24, valueHeads: 48),
    ]

    /// Installed packs supply their own dimensions. Catalog rows supply the
    /// published dimensions for the picker before a download is available.
    var denseVerifyShape: [Int]? {
        if let config = localCheckpointConfig {
            let text = config["text_config"] as? [String: Any] ?? config
            guard let width = text["hidden_size"] as? Int, let mlp = text["intermediate_size"] as? Int,
                  let depth = text["num_hidden_layers"] as? Int,
                  let geometry = Self.denseVerifyGeometries[depth],
                  text["head_dim"] as? Int == 256,
                  text["num_attention_heads"] as? Int == geometry.heads,
                  text["num_key_value_heads"] as? Int == 4,
                  text["linear_num_key_heads"] as? Int == 16,
                  text["linear_num_value_heads"] as? Int == geometry.valueHeads,
                  text["linear_key_head_dim"] as? Int == 128, text["linear_value_head_dim"] as? Int == 128,
                  (text["linear_conv_kernel_dim"] as? Int ?? 4) == 4 else { return nil }
            if let layers = text["layer_types"] as? [String] {
                guard layers.count == depth, layers.enumerated().allSatisfy({ index, kind in
                    kind == (index % 4 == 3 ? "full_attention" : "linear_attention")
                }) else { return nil }
            } else if (text["full_attention_interval"] as? Int ?? 4) != 4 { return nil }
            return [width, mlp]
        }
        return catalogDenseShape
    }

    static func checkpointArchitecture(for model: String) -> String? {
        let name = Self.normalized(model).replacingOccurrences(of: "_", with: "-")
        // The Qwen 4 generation before the "35b-a3b" test below: Qwen4-35B-A3B
        // carries that token too, and is a qwen4_moe checkpoint, never the
        // Qwen 3.6 one (qwen3_5_moe).
        if let qwen4 = Qwen4Family.family(forHint: name) {
            return qwen4
        }
        if name.contains("35b-a3b") {
            return "qwen3_5_moe"
        }
        if name.contains("qwen3.5-4b-") || name.contains("qwen3.5-9b-") {
            return "qwen3_5"
        }
        if name.contains("inkling-2") || name.contains("inkling2") {
            return "inkling2_loop"
        }
        if name.contains("nemochonk") || name.contains("mistral-5-nano") || name.contains("mistral5-nano") || name.contains("mistral-large5") {
            return "nemochonk"
        }
        return nil
    }

    public var supportsOnboardingTune: Bool {
        Self.supportsOnboardingTune(family: modelFamily)
    }

    public var maxContextWindow: Int {
        Self.maxContextWindow(forFamily: modelFamily)
    }

    /// Lenient first-match for any local candidate directory that
    /// merely exists - used when we need to *recognise* an existing
    /// settings.json model path (which may be pointing at a partial
    /// install) without claiming it's loadable. Never use this as
    /// the source of truth for what to launch the daemon with.
    public var anyLocalCandidatePath: String? {
        guard Self.localModelScanEnabled else { return nil }
        for candidate in localCandidates {
            let expanded = Self.expand(candidate)
            if FileManager.default.fileExists(atPath: expanded) {
                return expanded
            }
        }
        return nil
    }

    static var localModelScanEnabled: Bool {
        !environmentFlag("MTPLX_APP_DISABLE_LOCAL_MODEL_SCAN")
    }

    private static func environmentFlag(_ name: String) -> Bool {
        guard let rawPointer = getenv(name) else { return false }
        let raw = String(cString: rawPointer)
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "true", "yes", "on"].contains(raw)
    }

    /// Pinned-artifact integrity contract for `mlx-community/Laguna-S-2.1-oQ4e`.
    /// Mirrors `mtplx/models/laguna_config.py` and `mtplx/hf_loader.py` so Swift
    /// snapshot completeness matches the Python loader's exact revision, shard
    /// byte-size, and sidecar SHA-256 requirements.
    struct LagunaPinnedSpec: Sendable {
        let repoID: String
        let revision: String
        let shardSizes: [String: Int64]
        let sidecarSHA256: [String: String]

        static let production = LagunaPinnedSpec(
            repoID: "mlx-community/Laguna-S-2.1-oQ4e",
            revision: "8e3f5cad513746264940c1c4195de48d7ea345a5",
            shardSizes: [
                "model-00001-of-00013.safetensors": 5_082_945_345,
                "model-00002-of-00013.safetensors": 5_133_833_178,
                "model-00003-of-00013.safetensors": 5_133_833_188,
                "model-00004-of-00013.safetensors": 5_133_833_222,
                "model-00005-of-00013.safetensors": 5_133_833_218,
                "model-00006-of-00013.safetensors": 5_133_833_226,
                "model-00007-of-00013.safetensors": 5_133_833_236,
                "model-00008-of-00013.safetensors": 5_133_833_208,
                "model-00009-of-00013.safetensors": 5_133_833_224,
                "model-00010-of-00013.safetensors": 5_133_833_218,
                "model-00011-of-00013.safetensors": 5_133_833_210,
                "model-00012-of-00013.safetensors": 5_133_833_230,
                "model-00013-of-00013.safetensors": 2_566_916_620,
            ],
            sidecarSHA256: [
                "config.json": "de530f3a85f0dbef0b22c6e7caff51d21b6b75d1f04024b07947d103e22a630c",
                "generation_config.json": "2deeac08584c9177028e108a994e37dffd06acf61ca429dc064f76fee52e2bea",
                "chat_template.jinja": "2d3c724b3c2e9eb71fe9ccc5423ff268a370a8bfa89e9238b6de14fe000825c8",
                "model.safetensors.index.json": "45709bf61be0398b4b34ed68845c80f8d2bab75f1f16d19e63c95e15571f0cc2",
                "tokenizer.json": "807c53a95141e77c14e45f68c51db3f84d2ea6b555a6ea832bc99c88dae6a279",
                "tokenizer_config.json": "ce5c24f821c92f73f1bf6d4d6a474636f9fb5ca1fabbbed149a8f466ccd18b56",
                "special_tokens_map.json": "70cd3459fde61761e9440751a590e89a108c09b1803cc7727f5ad1ed1ea6122b",
            ]
        )
    }

    private static let lagunaPinnedSpecLock = OSAllocatedUnfairLock<LagunaPinnedSpec>(
        initialState: .production
    )

    static var currentLagunaPinnedSpec: LagunaPinnedSpec {
        lagunaPinnedSpecLock.withLock { $0 }
    }

    static func withLagunaPinnedSpec<T>(_ spec: LagunaPinnedSpec, perform: () throws -> T) rethrows -> T {
        let previous = lagunaPinnedSpecLock.withLock { current in
            let prev = current
            current = spec
            return prev
        }
        defer { lagunaPinnedSpecLock.withLock { $0 = previous } }
        return try perform()
    }

    /// Qwen 4 packs ship the Hugging Face tokenizer under
    /// `tokenizer-compat/` and a tiktoken model at the root (engine twins:
    /// hf_loader REQUIRED files, qwen4_encoder tokenizer.json lookup).
    private static let tokenizerJSONRelativePaths = [
        "tokenizer.json",
        "tokenizer-compat/tokenizer.json",
    ]

    static func hasTokenizerJSON(at url: URL) -> Bool {
        tokenizerJSONRelativePaths.contains { isNonEmptyRegularFile(at: url.appendingPathComponent($0)) }
    }

    static let tokenizerFileNames = [
        "tokenizer.json",
        "tokenizer-compat/tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
        "vocab.json",
        "tekken.json",
    ]

    private static let localPathPrefixes: Set<String> = [
        "models",
        "outputs",
        "RESEARCH:PLANS",
        "REFERENCES:TOOLS",
    ]

    static func repoRequiresQwenMTPLXPayload(_ repoID: String) -> Bool {
        let lower = repoID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return (lower.hasPrefix("youssofal/qwen3.") || lower.hasPrefix("youssofal/qwen4"))
            && lower.contains("mtplx")
    }

    /// Extracts `"owner/repo"` when `rawPath` is a Hugging Face Hub cache repo
    /// directory (`.../models--<owner>--<repo>`) or snapshot directory
    /// (`.../models--<owner>--<repo>/snapshots/<rev>`), resolving symlinks when
    /// the path exists on disk.
    static func hfCacheRepoID(fromPath rawPath: String) -> String? {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let expanded = Self.expand(trimmed)
        let isExplicitPath = trimmed.hasPrefix("/")
            || trimmed.hasPrefix("~")
            || trimmed.hasPrefix("./")
            || trimmed.hasPrefix("../")
            || trimmed.contains("models--")
        guard isExplicitPath || FileManager.default.fileExists(atPath: expanded) else {
            return nil
        }
        let direct = URL(fileURLWithPath: expanded).standardizedFileURL
        var candidates = [direct]
        if FileManager.default.fileExists(atPath: direct.path) {
            let resolved = direct.resolvingSymlinksInPath().standardizedFileURL
            if resolved.path != direct.path {
                candidates.append(resolved)
            }
        }
        for url in candidates {
            let repoDirName: String
            if url.deletingLastPathComponent().lastPathComponent == "snapshots" {
                repoDirName = url
                    .deletingLastPathComponent()
                    .deletingLastPathComponent()
                    .lastPathComponent
            } else {
                repoDirName = url.lastPathComponent
            }
            guard repoDirName.hasPrefix("models--") else { continue }
            let rest = String(repoDirName.dropFirst("models--".count))
            guard let sep = rest.range(of: "--") else { continue }
            let owner = String(rest[..<sep.lowerBound])
            let repo = String(rest[sep.upperBound...])
            if !owner.isEmpty, !repo.isEmpty {
                return "\(owner)/\(repo)"
            }
        }
        return nil
    }

    private static func canonicalHFURLRepo(_ raw: String) -> String? {
        guard let components = URLComponents(string: raw),
              let scheme = components.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = components.host?.lowercased(),
              host == "huggingface.co" || host == "www.huggingface.co"
        else {
            return nil
        }
        let parts = components.path
            .split(separator: "/", omittingEmptySubsequences: true)
            .map(String.init)
        guard parts.count >= 2 else { return nil }
        let owner = parts[0]
        var repo = parts[1]
        if repo.hasSuffix(".git") {
            repo = String(repo.dropLast(4))
        }
        guard !owner.isEmpty, !repo.isEmpty else { return nil }
        return "\(owner)/\(repo)"
    }

    /// Mirrors `_is_qualified_repo_ref` in `mtplx/model_catalog.py`: returns
    /// true for remote `"owner/repo"` strings that are not existing local paths,
    /// ensuring third-party HF repos (e.g. `alice/<OfficialName>`) are matched
    /// strictly by full `owner/repo` and never by bare repo basename alone.
    private static func isQualifiedRepoRef(_ text: String, expandedPath: String) -> Bool {
        if FileManager.default.fileExists(atPath: expandedPath) {
            return false
        }
        if text.hasPrefix("/")
            || text.hasPrefix("./")
            || text.hasPrefix("../")
            || text.hasPrefix("~")
            || text.contains("\\")
        {
            return false
        }
        if text.count >= 2 {
            let first = text[text.startIndex]
            let second = text[text.index(after: text.startIndex)]
            if first.isLetter && second == ":" {
                return false
            }
        }
        let parts = text
            .split(separator: "/", omittingEmptySubsequences: true)
            .map(String.init)
        guard parts.count == 2 else { return false }
        let owner = parts[0]
        let repo = parts[1]
        if owner == "." || owner == ".." || repo == "." || repo == ".."
            || Self.localPathPrefixes.contains(owner)
        {
            return false
        }
        return true
    }

    /// Infers a Hugging Face `owner/repo` identity for a local model directory
    /// from its enclosing HF cache `models--<owner>--<repo>` parent, or from
    /// on-disk metadata (`.mtplx-source.json`, `mtplx-pack.json`,
    /// `mtplx_runtime.json`). Returns `nil` for unbranded local folders.
    public static func inferredRepoID(at directory: String) -> String? {
        let expanded = Self.expand(directory)
        let url = URL(fileURLWithPath: expanded, isDirectory: true)
        let sourceMarker = Self.readJSONObject(at: url.appendingPathComponent(".mtplx-source.json").path)
        return Self.inferredRepoID(at: url, directory: expanded, sourceMarker: sourceMarker)
    }

    static func inferredRepoID(
        at url: URL,
        directory: String,
        sourceMarker: [String: Any]?
    ) -> String? {
        if let cacheRepoID = Self.hfCacheRepoID(fromPath: directory) {
            return cacheRepoID
        }
        if let recordedRepo = Self.stringValue(sourceMarker?["repo_id"])?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           let normalized = Self.normalizedHuggingFaceRepoID(recordedRepo)
        {
            return normalized
        }
        if let stamp = Self.readJSONObject(at: url.appendingPathComponent("mtplx-pack.json").path) {
            for key in ["repo_id", "public_model_id", "id", "pack_id", "display_name", "name"] {
                guard let candidate = Self.stringValue(stamp[key])?
                    .trimmingCharacters(in: .whitespacesAndNewlines),
                      !candidate.isEmpty
                else { continue }
                if let normalized = Self.normalizedHuggingFaceRepoID(candidate) {
                    return normalized
                }
                if let official = Self.officialCatalog.first(where: {
                    $0.nameMatches(candidate)
                        && (!Self.qwen35FourBSpeedV2CatalogIDs.contains($0.id) || $0.packIdentityProblem(at: directory) == nil)
                }) {
                    return official.hfModelID
                }
            }
            if let source = Self.stringValue(stamp["source"]),
               let recipe = Self.stringValue(stamp["recipe"])
            {
                let precision = Self.stringValue(stamp["precision_variant"])
                let found = PackIdentity(
                    source: source,
                    recipe: recipe,
                    precisionVariant: precision?.isEmpty == true ? nil : precision
                )
                if let matchID = Self.packIdentities.first(where: { $0.value == found })?.key,
                   let official = Self.officialCatalog.first(where: { $0.id == matchID })
                {
                    return official.hfModelID
                }
            }
        }
        if let runtime = MTPLXRuntimeMetadata.read(
            at: url.appendingPathComponent("mtplx_runtime.json").path
        ) {
            var candidates: [String] = []
            for key in ["repo_id", "public_model_id", "served_model_id", "model_id"] {
                if let value = Self.stringValue(runtime.rawJSON[key])?
                    .trimmingCharacters(in: .whitespacesAndNewlines),
                   !value.isEmpty
                {
                    candidates.append(value)
                }
            }
            if let qualityPack = runtime.rawJSON["quality_pack"] as? [String: Any],
               let servedID = Self.stringValue(qualityPack["served_id"])?
                   .trimmingCharacters(in: .whitespacesAndNewlines),
               !servedID.isEmpty
            {
                candidates.append(servedID)
            }
            if let verifiedOn = runtime.rawJSON["verified_on"] as? [String: Any],
               let modelName = Self.stringValue(verifiedOn["model"])?
                   .trimmingCharacters(in: .whitespacesAndNewlines),
               !modelName.isEmpty
            {
                candidates.append(modelName)
            }
            for candidate in candidates {
                if let normalized = Self.normalizedHuggingFaceRepoID(candidate) {
                    return normalized
                }
                if let official = Self.officialCatalog.first(where: {
                    $0.nameMatches(candidate)
                        && (!Self.qwen35FourBSpeedV2CatalogIDs.contains($0.id) || $0.packIdentityProblem(at: directory) == nil)
                }) {
                    return official.hfModelID
                }
            }
        }
        return nil
    }

    static func expectedCatalogPack(for repoID: String) -> MTPLXModelOption? {
        officialCatalog.first { $0.nameMatches(repoID) }
    }

    /// Verify that `directory` contains a fully-downloaded MTPLX
    /// model. The contract mirrors the daemon's
    /// `REQUIRED_MTPLX_MODEL_FILES` check plus trunk-shard, MTP sidecar,
    /// Laguna pinned-revision integrity, and pack-identity verification so
    /// partial or mismatched snapshots never masquerade as installed or shadow
    /// older valid snapshots.
    /// Symlinked HF blob installs resolve transparently via
    /// `resolvingSymlinksInPath()` and require non-empty regular files.
    public static func hasCompleteInstall(
        at directory: String,
        expectedRepoID: String? = nil
    ) -> Bool {
        PackCheckMemo.answer(
            "complete|\(expectedRepoID ?? "")",
            directory: directory,
            // A first list: complete if the last scan found it complete.
            guess: { ModelFolderIndex.remembersPack(at: directory) }
        ) {
            checkCompleteInstall(at: directory, expectedRepoID: expectedRepoID)
        }
    }

    private static func checkCompleteInstall(
        at directory: String,
        expectedRepoID: String?
    ) -> Bool {
        let fm = FileManager.default
        let url = URL(fileURLWithPath: directory)
        let sourceMarker = Self.readJSONObject(at: url.appendingPathComponent(".mtplx-source.json").path)

        let explicitExpectedRepoID: String? = {
            guard let expectedRepoID else { return nil }
            let trimmed = expectedRepoID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, Self.canonicalFolderPath(trimmed) == nil else { return nil }
            return Self.normalizedHuggingFaceRepoID(trimmed)
        }()

        let effectiveRepoID = explicitExpectedRepoID ?? Self.inferredRepoID(
            at: url,
            directory: directory,
            sourceMarker: sourceMarker
        )

        let expectedOfficial = effectiveRepoID.flatMap(Self.expectedCatalogPack(for:))

        if let expectedOfficial, expectedOfficial.packIdentityProblem(at: directory) != nil {
            return false
        }

        if let effectiveRepoID,
           let recordedRepo = Self.stringValue(sourceMarker?["repo_id"])?
               .trimmingCharacters(in: .whitespacesAndNewlines),
           !recordedRepo.isEmpty,
           recordedRepo.lowercased() != effectiveRepoID.lowercased()
        {
            return false
        }

        // Active incomplete transfer markers in the pack root (`*.incomplete`
        // whose final file is expected and has not landed as a non-empty regular
        // file, or `.mtplx-transfer.json`) mean a download or update did not
        // finish cleanly. Checked before pair-bundle early return so an
        // interrupted pair bundle with a root `.mtplx-transfer.json` is never
        // reported complete. Legacy `.cache/huggingface/download/*.incomplete`
        // lives in a hidden directory and is intentionally ignored here.
        if !Self.incompleteTopLevelFiles(at: url).isEmpty
            || fm.fileExists(atPath: url.appendingPathComponent(".mtplx-transfer.json").path)
        {
            return false
        }

        if Self.pathEntryExists(at: url.appendingPathComponent("mtplx_pair.json")) {
            guard let pair = Self.resolvedPairLayout(at: url) else { return false }
            return Self.hasCompleteModelDirectory(at: pair.target)
                && Self.hasCompleteModelDirectory(at: pair.assistant)
        }
        if expectedOfficial?.id == "gemma4-optimized-speed" {
            return false
        }

        // Core completeness: a runnable checkpoint needs valid JSON config
        // (or validated publisher Mistral params.json + consolidated index),
        // a tokenizer in any standard form (including tekken.json), and every
        // trunk shard. mtplx_runtime.json and the MTP sidecar are MTPLX
        // branding, not load requirements for unbranded third-party checkpoints
        // (issue #359), unless the pack itself or official catalog contract
        // declares MTP.
        if !Self.hasValidCheckpointConfig(at: url) {
            return false
        }
        let runtimeURL = url.appendingPathComponent("mtplx_runtime.json")
        if fm.fileExists(atPath: runtimeURL.path),
           (!Self.isNonEmptyRegularFile(at: runtimeURL) || Self.readJSONObject(at: runtimeURL.path) == nil)
        {
            return false
        }
        let hasTokenizer = Self.tokenizerFileNames.contains { name in
            Self.isNonEmptyRegularFile(at: url.appendingPathComponent(name))
        }
        if !hasTokenizer {
            return false
        }

        // True download completeness: every file the source repo is known
        // to ship (recorded in .mtplx-source.json at pull time) must
        // exist and match its recorded byte size when present. Weight files
        // must be non-empty regular files.
        let expectedSizes = Self.sourceMarkerExpectedSizes(from: sourceMarker)
        for name in Self.sourceMarkerFileList(from: sourceMarker) {
            let fileURL = url.appendingPathComponent(name)
            let lower = name.lowercased()
            if let expectedSize = expectedSizes[name] {
                guard Self.regularFileSize(at: fileURL) == expectedSize else {
                    return false
                }
            } else if lower.hasSuffix(".safetensors") || lower.hasSuffix(".bin") || lower.hasSuffix(".gguf") {
                if !Self.isNonEmptyRegularFile(at: fileURL) {
                    return false
                }
            } else if !fm.fileExists(atPath: fileURL.path) {
                return false
            }
        }

        // Pinned Laguna contract (`mtplx/hf_loader.py`, `mtplx/models/laguna_config.py`):
        // verify shard presence/byte sizes and sidecar integrity without requiring
        // `.mtplx-source.json` (so `hf download` and manual local Laguna installs work
        // cleanly) and memoize sidecar digests by file stat so scans never re-hash.
        let lagunaSpec = Self.currentLagunaPinnedSpec
        if let effectiveRepoID,
           effectiveRepoID.lowercased() == lagunaSpec.repoID.lowercased()
        {
            guard Self.hasValidPinnedLagunaInstall(
                at: url,
                sourceMarker: sourceMarker,
                spec: lagunaSpec
            ) else {
                return false
            }
        }

        // A declared external n-gram table (Qwen4-35B: 12.8 GB, outside the
        // weight index) is a load requirement: without it the first lookup
        // fails.
        if !Self.hasDeclaredNgramSidecar(at: url) {
            return false
        }

        // Official Qwen / Flash-Next MTPLX packs: require `config.json`,
        // `tokenizer.json` (at the root, or under `tokenizer-compat/` as
        // every Qwen4-35B pack ships it), a complete weight set (either indexed shards via
        // `model.safetensors.index.json` OR an unsharded single-file
        // `model.safetensors`), valid JSON `mtplx_runtime.json`, AND an MTP
        // sidecar (or embedded MTP tensors).
        if let effectiveRepoID, Self.repoRequiresQwenMTPLXPayload(effectiveRepoID) {
            guard Self.hasTokenizerJSON(at: url),
                  Self.hasCompleteWeightSet(at: url),
                  Self.isNonEmptyRegularFile(at: url.appendingPathComponent("mtplx_runtime.json")),
                  Self.readJSONObject(at: url.appendingPathComponent("mtplx_runtime.json").path) != nil,
                  Self.indexContainsEmbeddedMTP(at: url) || Self.hasMTPSidecar(at: url)
            else {
                return false
            }
            return true
        }

        guard Self.hasCompleteWeightSet(at: url) else {
            return false
        }

        return Self.hasRequiredMTPSidecar(at: url, expectedOfficial: expectedOfficial)
    }

    private static func hasValidPinnedLagunaInstall(
        at url: URL,
        sourceMarker: [String: Any]?,
        spec: LagunaPinnedSpec
    ) -> Bool {
        // When `.mtplx-source.json` is present, an explicit repo or revision
        // mismatch still rejects stale/wrong snapshots. When absent (e.g.
        // `hf download` or manual local folders), fall through to structural
        // and cached sidecar checks instead of locking out valid installs.
        if let marker = sourceMarker {
            if let recordedRepo = Self.stringValue(marker["repo_id"])?
                .trimmingCharacters(in: .whitespacesAndNewlines),
               !recordedRepo.isEmpty,
               recordedRepo.lowercased() != spec.repoID.lowercased()
            {
                return false
            }
            if let recordedRevision = Self.stringValue(marker["revision"])?
                .trimmingCharacters(in: .whitespacesAndNewlines),
               !recordedRevision.isEmpty,
               recordedRevision.lowercased() != spec.revision.lowercased()
            {
                return false
            }
            if let rawSHA = marker["resolved_sha"], !(rawSHA is NSNull) {
                guard let sha = rawSHA as? String else {
                    return false
                }
                let trimmedSHA = sha.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmedSHA.isEmpty, trimmedSHA.lowercased() != spec.revision.lowercased() {
                    return false
                }
            }
        }
        // Fast stat-only structural completeness checks run before any sidecar
        // hashing so partial downloads fail immediately without reading files.
        for (name, expectedSize) in spec.shardSizes {
            guard Self.regularFileSize(at: url.appendingPathComponent(name)) == expectedSize else {
                return false
            }
        }
        for name in spec.sidecarSHA256.keys {
            guard Self.isNonEmptyRegularFile(at: url.appendingPathComponent(name)) else {
                return false
            }
        }
        guard Self.hasCompleteIndexedWeights(at: url, indexName: "model.safetensors.index.json") else {
            return false
        }
        for (name, expectedSHA256) in spec.sidecarSHA256 {
            guard Self.sha256Hex(of: url.appendingPathComponent(name)) == expectedSHA256 else {
                return false
            }
        }
        return true
    }

    private struct FileSHA256CacheKey: Hashable, Sendable {
        let path: String
        let dev: Int32
        let ino: UInt64
        let size: Int64
        let mtimeSec: Int
        let mtimeNsec: Int
    }

    private struct FileSHA256CacheState: Sendable {
        var digests: [FileSHA256CacheKey: String] = [:]
        var computeCount: Int = 0
    }

    private static let fileSHA256Cache = OSAllocatedUnfairLock<FileSHA256CacheState>(
        initialState: FileSHA256CacheState()
    )

    static func resetFileSHA256CacheForTesting() {
        fileSHA256Cache.withLock { state in
            state.digests.removeAll()
            state.computeCount = 0
        }
    }

    static var fileSHA256ComputeCountForTesting: Int {
        fileSHA256Cache.withLock { $0.computeCount }
    }

    static func regularFileSize(at url: URL) -> Int64? {
        let resolved = url.resolvingSymlinksInPath()
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: resolved.path),
              let fileType = attrs[.type] as? FileAttributeType,
              fileType == .typeRegular,
              let size = attrs[.size] as? NSNumber
        else {
            return nil
        }
        return size.int64Value
    }

    static func isNonEmptyRegularFile(at url: URL) -> Bool {
        guard let size = Self.regularFileSize(at: url) else { return false }
        return size > 0
    }

    static func sha256Hex(of url: URL) -> String? {
        let resolved = url.resolvingSymlinksInPath().standardizedFileURL
        var st = stat()
        guard Darwin.lstat(resolved.path, &st) == 0,
              (st.st_mode & S_IFMT) == S_IFREG
        else {
            return nil
        }
        let cacheKey = FileSHA256CacheKey(
            path: resolved.path,
            dev: st.st_dev,
            ino: st.st_ino,
            size: st.st_size,
            mtimeSec: st.st_mtimespec.tv_sec,
            mtimeNsec: st.st_mtimespec.tv_nsec
        )
        if let cached = fileSHA256Cache.withLock({ $0.digests[cacheKey] }) {
            return cached
        }
        guard let handle = try? FileHandle(forReadingFrom: resolved) else {
            return nil
        }
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            guard let chunk = try? handle.read(upToCount: 1_048_576), !chunk.isEmpty else {
                break
            }
            hasher.update(data: chunk)
        }
        let hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        fileSHA256Cache.withLock { state in
            if state.digests.count >= 512 {
                state.digests.removeAll(keepingCapacity: true)
            }
            state.digests[cacheKey] = hex
            state.computeCount += 1
        }
        return hex
    }

    static func sourceMarkerFileList(from marker: [String: Any]?) -> [String] {
        guard let files = marker?["files"] as? [String: Any] else {
            return []
        }
        return Array(files.keys).sorted()
    }

    static func sourceMarkerExpectedSizes(from marker: [String: Any]?) -> [String: Int64] {
        guard let files = marker?["files"] as? [String: Any] else {
            return [:]
        }
        var sizes: [String: Int64] = [:]
        for (name, rawEntry) in files {
            if let dict = rawEntry as? [String: Any] {
                if let num = (dict["size"] ?? dict["size_bytes"]) as? NSNumber, num.int64Value >= 0 {
                    sizes[name] = num.int64Value
                }
            } else if let num = rawEntry as? NSNumber, num.int64Value >= 0 {
                sizes[name] = num.int64Value
            }
        }
        return sizes
    }

    /// Returns the expected file set from `model.safetensors.index.json` /
    /// `pytorch_model.bin.index.json` and/or `.mtplx-source.json` when at least
    /// one manifest defines expected files, neither manifest is corrupt on disk,
    /// and every expected file is present as a valid regular file on disk.
    /// Used to distinguish obsolete `*.incomplete` partials from a superseded
    /// shard layout from active incomplete transfers (`mtplx/hf_loader.py`).
    private static func completeExpectedFileSet(at url: URL) -> Set<String>? {
        let fm = FileManager.default
        var expected = Set<String>()

        for indexName in ["model.safetensors.index.json", "consolidated.safetensors.index.json", "pytorch_model.bin.index.json"] {
            let indexURL = url.appendingPathComponent(indexName)
            guard fm.fileExists(atPath: indexURL.path) else { continue }
            guard Self.isNonEmptyRegularFile(at: indexURL),
                  let parsed = Self.readJSONObject(at: indexURL.path),
                  let weightMap = parsed["weight_map"] as? [String: Any]
            else {
                return nil
            }
            var shardCount = 0
            for value in weightMap.values {
                guard let shard = (value as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
                      !shard.isEmpty
                else { continue }
                expected.insert(shard)
                shardCount += 1
            }
            guard shardCount > 0 else { return nil }
            expected.insert(indexName)
        }

        let sourceURL = url.appendingPathComponent(".mtplx-source.json")
        var hasSourceManifest = false
        var sourceExpectedSizes: [String: Int64] = [:]
        if fm.fileExists(atPath: sourceURL.path) {
            guard let sourceMarker = Self.readJSONObject(at: sourceURL.path) else {
                return nil
            }
            let manifestFiles = Self.sourceMarkerFileList(from: sourceMarker)
            if !manifestFiles.isEmpty {
                hasSourceManifest = true
                sourceExpectedSizes = Self.sourceMarkerExpectedSizes(from: sourceMarker)
                for name in manifestFiles {
                    expected.insert(name)
                }
            }
        }

        guard !expected.isEmpty else { return nil }

        // When no full `.mtplx-source.json` manifest is present, require
        // `config.json` (or validated Mistral `params.json`) to be landed so an
        // incomplete config is never ignored solely because weight shards exist.
        if !hasSourceManifest {
            if fm.fileExists(atPath: url.appendingPathComponent("config.json").path)
                || !fm.fileExists(atPath: url.appendingPathComponent("params.json").path)
            {
                expected.insert("config.json")
            } else {
                expected.insert("params.json")
            }
        }

        for relPath in expected {
            let fileURL = url.appendingPathComponent(relPath)
            if let expectedSize = sourceExpectedSizes[relPath] {
                guard Self.regularFileSize(at: fileURL) == expectedSize else {
                    return nil
                }
            } else {
                guard Self.isNonEmptyRegularFile(at: fileURL) else {
                    return nil
                }
            }
        }

        return expected
    }

    static func incompleteTopLevelFiles(at url: URL) -> [String] {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: url,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }
        let suffixCount = ".incomplete".count
        var resolvedExpectedFiles = false
        var completeExpected: Set<String>?
        return entries
            .map(\.lastPathComponent)
            .filter { name in
                guard !name.hasPrefix("._"), name.lowercased().hasSuffix(".incomplete") else {
                    return false
                }
                // Match mtplx/hf_loader.py: a leftover `*.incomplete` next to a
                // landed non-empty final file is stale from an earlier attempt,
                // not an active incomplete transfer. Truncated/corrupt final
                // files are still caught by size and safetensors header checks.
                let finalName = String(name.dropLast(suffixCount))
                if !finalName.isEmpty,
                   Self.isNonEmptyRegularFile(at: url.appendingPathComponent(finalName))
                {
                    return false
                }
                // Also match hf_loader.py: if the current weight index and/or
                // `.mtplx-source.json` defines expected files and every expected
                // file has landed on disk, ignore obsolete `*.incomplete` files
                // from a previous shard layout that are not in the expected set.
                if !finalName.isEmpty {
                    if !resolvedExpectedFiles {
                        resolvedExpectedFiles = true
                        completeExpected = Self.completeExpectedFileSet(at: url)
                    }
                    if let completeExpected, !completeExpected.contains(finalName) {
                        return false
                    }
                }
                return true
            }
            .sorted()
    }

    private static func isValidMistralParamsConfig(_ obj: [String: Any]) -> Bool {
        obj["gdp"] is [String: Any]
            && obj["dsa"] is [String: Any]
            && (obj["hybrid_layer_pattern"] is String || obj["residual"] is [String: Any])
    }

    static func checkpointConfigName(at url: URL) -> String {
        if !Self.pathEntryExists(at: url.appendingPathComponent("config.json")),
           Self.pathEntryExists(at: url.appendingPathComponent("consolidated.safetensors.index.json")) {
            return "params.json"
        }
        return "config.json"
    }

    static func hasValidCheckpointConfig(at url: URL) -> Bool {
        let name = Self.checkpointConfigName(at: url)
        guard let config = Self.validJSONObject(at: url.appendingPathComponent(name)) else { return false }
        return name == "config.json" || (Self.isValidMistralParamsConfig(config)
            && Self.isNonEmptyRegularFile(at: url.appendingPathComponent("consolidated.safetensors.index.json")))
    }

    static func indexContainsEmbeddedMTP(at url: URL) -> Bool {
        for indexName in ["model.safetensors.index.json", "consolidated.safetensors.index.json"] {
            guard let parsed = Self.readJSONObject(at: url.appendingPathComponent(indexName).path),
                  let weightMap = parsed["weight_map"] as? [String: Any]
            else {
                continue
            }
            if weightMap.keys.contains(where: { key in
                key.hasPrefix("mtp.")
                    || key.hasPrefix("language_model.mtp.")
                    || key.hasPrefix("model.mtp_layers.")
            }) {
                return true
            }
            if weightMap["mtp_linear.weight"] != nil
                && weightMap.keys.contains(where: { $0.hasPrefix("mtp_layers.0.") })
            {
                return true
            }
        }
        return false
    }

    static func hasRequiredMTPSidecar(
        at url: URL,
        expectedOfficial: MTPLXModelOption?
    ) -> Bool {
        if Self.indexContainsEmbeddedMTP(at: url) {
            return true
        }

        // 1. Explicit MTP sidecar or MTP block declared in config.json.
        if let configured = Self.configuredMTPSidecar(at: url) {
            return Self.isNonEmptyRegularFile(at: url.appendingPathComponent(configured))
        }
        if let config = Self.readJSONObject(at: url.appendingPathComponent("config.json").path),
           let mtp = config["mtp"] as? [String: Any],
           !mtp.isEmpty,
           (mtp["enabled"] as? Bool) != false
        {
            return Self.hasMTPSidecar(at: url)
        }

        // 2. MTPLX pack manifest (`mtplx-pack.json`) declaring MTP / draft tensors
        //    (covers Inkling, MiMo, Bonsai, Qwen, Flash-Next packs even in HF cache
        //    without `.mtplx-source.json`).
        if let stamp = Self.readJSONObject(at: url.appendingPathComponent("mtplx-pack.json").path),
           (stamp["ar_only"] as? Bool) != true,
           (stamp["mtp_supported"] as? Bool) != false
        {
            if let mtpFile = Self.stringValue(stamp["mtp_file"])?
                .trimmingCharacters(in: .whitespacesAndNewlines),
               !mtpFile.isEmpty
            {
                return Self.isNonEmptyRegularFile(at: url.appendingPathComponent(mtpFile))
            }
            let draftTensors = (stamp["draft_tensors"] as? NSNumber)?.intValue ?? 0
            let hasRecipeIdentity = !(Self.stringValue(stamp["recipe"]) ?? "").isEmpty
                && !(Self.stringValue(stamp["source"]) ?? "").isEmpty
            let declaresMTP = draftTensors > 0
                || (stamp["mtp_supported"] as? Bool) == true
                || !(Self.stringValue(stamp["mtp_arch"]) ?? "").isEmpty
                || hasRecipeIdentity
            if declaresMTP {
                return Self.hasMTPSidecar(at: url)
            }
        }

        // 3. MTPLX runtime metadata (`mtplx_runtime.json`) declaring MTP.
        if let runtime = MTPLXRuntimeMetadata.read(
            at: url.appendingPathComponent("mtplx_runtime.json").path
        ),
           (runtime.rawJSON["ar_only"] as? Bool) != true,
           (runtime.rawJSON["mtp_supported"] as? Bool) != false
        {
            if let mtpFile = Self.stringValue(runtime.rawJSON["mtp_file"])?
                .trimmingCharacters(in: .whitespacesAndNewlines),
               !mtpFile.isEmpty
            {
                return Self.isNonEmptyRegularFile(at: url.appendingPathComponent(mtpFile))
            }
            let depthMax = (runtime.rawJSON["mtp_depth_max"] as? NSNumber)?.intValue ?? 0
            let arch = (runtime.archId ?? "").lowercased()
            let declaresMTP = (runtime.rawJSON["mtp_supported"] as? Bool) == true
                || depthMax > 0
                || !(Self.stringValue(runtime.rawJSON["mtp_arch"]) ?? "").isEmpty
                || arch.contains("-mtp")
                || arch.contains("_mtp")
                || arch.contains("inkling2")
            if declaresMTP {
                return Self.hasMTPSidecar(at: url)
            }
        }

        // 4. Official non-AR-only catalog repo (e.g. HF hub snapshot without
        //    `.mtplx-source.json`): every non-AR, non-pair official pack ships
        //    an MTP sidecar.
        if let expectedOfficial, !expectedOfficial.arOnly {
            return Self.hasMTPSidecar(at: url)
        }

        return true
    }

    /// False only when the pack declares an n-gram table that is not on disk.
    /// Engine twin: qwen4_exp `post_weight_load`, which reads the file
    /// `mlx_lm_extra_tensors.ngram_file` names (`ngram-table.safetensors`
    /// when `text_config.ngram_sidecar` is set without a name) or the
    /// `ngram-table-*` shard and per-layer forms.
    static func hasDeclaredNgramSidecar(at url: URL) -> Bool {
        var declared: String?
        var required = false
        for fileName in ["config.json", "mtplx_runtime.json"] {
            guard let json = Self.readJSONObject(at: url.appendingPathComponent(fileName).path) else {
                continue
            }
            if let value = (json["mlx_lm_extra_tensors"] as? [String: Any])?["ngram_file"] as? String,
               !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            {
                declared = declared ?? value.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if (json["text_config"] as? [String: Any])?["ngram_sidecar"] as? Bool == true
                || json["ngram_sidecar"] as? Bool == true
            {
                required = true
            }
        }
        guard declared != nil || required else { return true }
        let singleFilePresent = Self.isNonEmptyRegularFile(
            at: url.appendingPathComponent(declared ?? "ngram-table.safetensors")
        )
        // The engine reads the split forms ahead of the single file, so one
        // empty or missing piece breaks the load even beside a whole table.
        let names = (try? FileManager.default.contentsOfDirectory(atPath: url.path)) ?? []
        let split = names.filter { name in
            (name.hasPrefix("ngram-table-shard-") || name.hasPrefix("ngram-table-layer-"))
                && name.hasSuffix(".safetensors")
        }
        guard !split.isEmpty else { return singleFilePresent }
        guard split.allSatisfy({ Self.isNonEmptyRegularFile(at: url.appendingPathComponent($0)) }) else {
            return false
        }
        var sharedShards: [String] = []
        var layerShards: [Int: [String]] = [:]
        var layersOnDisk = Set<Int>()
        for name in split {
            let stem = String(name.dropLast(".safetensors".count))
            if stem.hasPrefix("ngram-table-shard-") {
                sharedShards.append(String(stem.dropFirst("ngram-table-shard-".count)))
                continue
            }
            let rest = stem.dropFirst("ngram-table-layer-".count)
            let digits = rest.prefix { $0.isNumber }
            guard let layer = Int(digits) else { continue }
            let tail = rest.dropFirst(digits.count)
            if tail.isEmpty {
                layersOnDisk.insert(layer)
            } else if tail.hasPrefix("-shard-") {
                layersOnDisk.insert(layer)
                layerShards[layer, default: []].append(String(tail.dropFirst("-shard-".count)))
            }
        }
        guard Self.isCompleteShardSet(sharedShards),
              layerShards.values.allSatisfy(Self.isCompleteShardSet)
        else {
            return false
        }
        // A shared shard set or the single file serves every layer; per-layer
        // files alone must cover each layer the config names.
        if !sharedShards.isEmpty || singleFilePresent { return true }
        if let declaredLayers = Self.declaredNgramLayers(at: url) {
            return declaredLayers.isSubset(of: layersOnDisk)
        }
        return !layersOnDisk.isEmpty
    }

    /// True when the shard suffixes of one table leave no gap:
    /// `00001-of-00003` names need all of 1...3, plain numbers need an
    /// unbroken run from 0 or 1.
    private static func isCompleteShardSet(_ suffixes: [String]) -> Bool {
        guard !suffixes.isEmpty else { return true }
        var indices = Set<Int>()
        var totals = Set<Int>()
        for suffix in suffixes {
            let parts = suffix.components(separatedBy: "-of-")
            if parts.count == 2, let index = Int(parts[0]), let total = Int(parts[1]) {
                indices.insert(index)
                totals.insert(total)
            } else if parts.count == 1, let index = Int(suffix) {
                indices.insert(index)
            } else {
                // A name with no number in it carries no count to check.
                return true
            }
        }
        if !totals.isEmpty {
            guard totals.count == 1, let total = totals.first, total >= 1 else { return false }
            return indices == Set(1...total)
        }
        guard let first = indices.min(), let last = indices.max(), first <= 1 else { return false }
        return indices.count == last - first + 1
    }

    /// Zero-based layers that carry n-gram rows, from the one-based
    /// `ple_layer_ids` the engine reads; nil when the config names none.
    private static func declaredNgramLayers(at url: URL) -> Set<Int>? {
        guard let json = Self.readJSONObject(at: url.appendingPathComponent("config.json").path) else {
            return nil
        }
        let raw = (json["text_config"] as? [String: Any])?["ple_layer_ids"] ?? json["ple_layer_ids"]
        guard let ids = raw as? [NSNumber], !ids.isEmpty else { return nil }
        return Set(ids.map { $0.intValue - 1 })
    }

    static func hasMTPSidecar(at url: URL) -> Bool {
        for rel in Self.mtpSidecarCandidates(at: url) {
            if Self.isNonEmptyRegularFile(at: url.appendingPathComponent(rel)) {
                return true
            }
        }
        return false
    }

    static func mtpSidecarCandidates(at url: URL) -> [String] {
        var result: [String] = []
        if let configured = Self.configuredMTPSidecar(at: url) {
            result.append(configured)
        }
        result.append(contentsOf: ["mtp.safetensors", "mtp/weights.safetensors", "model-mtp.safetensors"])
        var seen = Set<String>()
        return result.filter { seen.insert($0).inserted }
    }

    static func configuredMTPSidecar(at url: URL) -> String? {
        for fileName in ["config.json", "mtplx_runtime.json"] {
            guard let json = Self.readJSONObject(at: url.appendingPathComponent(fileName).path) else {
                continue
            }
            if let extras = json["mlx_lm_extra_tensors"] as? [String: Any],
               let value = extras["mtp_file"] as? String,
               !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            {
                return value
            }
            if fileName == "config.json", let mtp = json["mtp"] as? [String: Any] {
                for key in ["mtp_file", "file", "weights_file"] {
                    if let value = mtp[key] as? String,
                       !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    {
                        return value
                    }
                }
            }
            if fileName == "mtplx_runtime.json" {
                for key in ["mtp_file", "mtp_sidecar_file"] {
                    if let value = json[key] as? String,
                       !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    {
                        return value
                    }
                }
            }
        }
        return nil
    }

    static func hasCompleteModelDirectory(at url: URL) -> Bool {
        if !Self.incompleteTopLevelFiles(at: url).isEmpty
            || FileManager.default.fileExists(atPath: url.appendingPathComponent(".mtplx-transfer.json").path)
        {
            return false
        }
        if !Self.hasValidCheckpointConfig(at: url) {
            return false
        }
        guard Self.tokenizerFileNames.contains(where: { Self.isNonEmptyRegularFile(at: url.appendingPathComponent($0)) }) else {
            return false
        }
        return Self.hasCompleteWeightSet(at: url)
    }

    static func hasCompleteIndexedWeights(at url: URL, indexName: String) -> Bool {
        let indexURL = url.appendingPathComponent(indexName)
        guard Self.isNonEmptyRegularFile(at: indexURL),
              let parsed = Self.readJSONObject(at: indexURL.path),
              let weightMap = parsed["weight_map"] as? [String: Any]
        else {
            return false
        }
        var shardNames = Set<String>()
        for value in weightMap.values {
            guard let name = value as? String else { continue }
            let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                shardNames.insert(trimmed)
            }
        }
        guard !shardNames.isEmpty else { return false }
        for name in shardNames {
            if !Self.isNonEmptyRegularFile(at: url.appendingPathComponent(name)) {
                return false
            }
        }
        return true
    }

    static func hasCompleteWeightSet(at url: URL) -> Bool {
        let fm = FileManager.default
        // When a weight index exists, every shard listed in its `weight_map`
        // must be present and non-empty (matching `mtplx/hf_loader.py:727-731`).
        let indexNames = ["model.safetensors.index.json", "consolidated.safetensors.index.json", "pytorch_model.bin.index.json"]
        if indexNames.contains(where: { fm.fileExists(atPath: url.appendingPathComponent($0).path) }) {
            return indexNames.contains { Self.hasCompleteIndexedWeights(at: url, indexName: $0) }
        }
        // A shard-named weight file (`model-00001-of-00002.safetensors`, etc.)
        // implies an indexed multi-shard checkpoint whose index has not landed
        // yet - never treat it as a complete unindexed checkpoint.
        if Self.containsShardNamedWeightFile(at: url) {
            return false
        }
        // Unindexed single-file checkpoint.
        let singleWeights = url.appendingPathComponent("model.safetensors")
        return Self.isNonEmptyRegularFile(at: singleWeights)
    }

    static func containsShardNamedWeightFile(at url: URL) -> Bool {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: url,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else {
            return false
        }
        for entry in entries {
            let name = entry.lastPathComponent.lowercased()
            guard name.hasSuffix(".safetensors") || name.hasSuffix(".bin") else { continue }
            if name.range(of: #"-\d{5}-of-\d{5}\.(safetensors|bin)$"#, options: .regularExpression) != nil {
                return true
            }
        }
        return false
    }

    /// True when `model` identifies an official catalog pack OR a local directory
    /// representing/corrupting an official catalog pack (via catalog identifier,
    /// enclosing HF Hub cache `models--<owner>--<repo>` parent directory, exact
    /// catalog candidate path, owner-qualified `<owner>--<repo>` pull folder, or
    /// on-disk `.mtplx-source.json` / `mtplx-pack.json` / `mtplx_runtime.json`),
    /// even when `packIdentityProblem != nil`. Never matches arbitrary custom local
    /// folders by bare folder basename alone, so user fine-tunes sharing an official
    /// basename keep `--unsafe-force-unverified`.
    public static func representsOfficialCatalogPack(_ model: String) -> Bool {
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }

        let cacheLookupPath = Self.canonicalFolderPath(trimmed) ?? trimmed
        if let cacheRepoID = Self.hfCacheRepoID(fromPath: cacheLookupPath) {
            return officialCatalog.contains(where: { $0.matchesOfficialIdentifier(cacheRepoID) })
        }

        let expanded = Self.expand(trimmed)
        let isLocalPath = Self.canonicalFolderPath(trimmed) != nil
            || trimmed.hasPrefix("./")
            || trimmed.hasPrefix("../")
            || FileManager.default.fileExists(atPath: expanded)

        if !isLocalPath {
            return officialCatalog.contains(where: { $0.matchesOfficialIdentifier(trimmed) })
        }

        let pathString = Self.canonicalFolderPath(trimmed) ?? expanded
        let pathExists = FileManager.default.fileExists(atPath: pathString)
        let matchesOfficialForLocalDirectory: (MTPLXModelOption, Bool) -> Bool = { option, requireRecipe in
            guard Self.qwen35FourBSpeedV2CatalogIDs.contains(option.id) else { return true }
            guard pathExists else { return true }
            if requireRecipe {
                return option.packIdentityProblem(at: pathString) == nil
            }
            return !Self.declaresConflictingQwen35FourBV2Bits(at: pathString)
        }
        let normalizedPath = Self.normalized(pathString)
        let canonicalPath = Self.normalized(ModelLibrary.canonicalURL(for: pathString).path)
        for option in officialCatalog {
            if let matchedCandidate = option.localCandidates.first(where: { candidate in
                let expandedCandidate = Self.expand(candidate)
                if Self.normalized(expandedCandidate) == normalizedPath {
                    return true
                }
                let canonicalCandidate = Self.normalized(ModelLibrary.canonicalURL(for: expandedCandidate).path)
                return canonicalCandidate == canonicalPath
            }) {
                let isOwnerQualified = URL(fileURLWithPath: Self.expand(matchedCandidate))
                    .lastPathComponent
                    .contains("--")
                if matchesOfficialForLocalDirectory(option, !isOwnerQualified) {
                    return true
                }
            }
        }

        let folderName = URL(fileURLWithPath: pathString).lastPathComponent
        if folderName.contains("--") {
            let normalizedFolderName = Self.normalized(folderName)
            if officialCatalog.contains(where: {
                Self.normalized($0.hfModelID) == normalizedFolderName
                    && matchesOfficialForLocalDirectory($0, false)
            }) {
                return true
            }
        }

        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: pathString, isDirectory: &isDirectory),
              isDirectory.boolValue
        else {
            return false
        }
        let url = URL(fileURLWithPath: pathString, isDirectory: true)
        if let source = Self.readJSONObject(at: url.appendingPathComponent(".mtplx-source.json").path),
           let repoID = Self.stringValue(source["repo_id"]),
           !repoID.isEmpty,
           officialCatalog.contains(where: {
               $0.matchesOfficialIdentifier(repoID) && matchesOfficialForLocalDirectory($0, false)
           })
        {
            return true
        }
        if let stamp = Self.readJSONObject(at: url.appendingPathComponent("mtplx-pack.json").path) {
            for key in ["repo_id", "public_model_id", "id", "pack_id", "display_name", "name"] {
                if let candidate = Self.stringValue(stamp[key]),
                   !candidate.isEmpty,
                   officialCatalog.contains(where: {
                       $0.matchesOfficialIdentifier(candidate) && matchesOfficialForLocalDirectory($0, true)
                   })
                {
                    return true
                }
            }
            if let source = Self.stringValue(stamp["source"]),
               let recipe = Self.stringValue(stamp["recipe"])
            {
                let precision = Self.stringValue(stamp["precision_variant"])
                let found = PackIdentity(
                    source: source,
                    recipe: recipe,
                    precisionVariant: precision?.isEmpty == true ? nil : precision
                )
                if packIdentities.values.contains(found) {
                    return true
                }
            }
        }
        if let runtime = MTPLXRuntimeMetadata.read(
            at: url.appendingPathComponent("mtplx_runtime.json").path
        ) {
            for candidate in [
                Self.stringValue(runtime.rawJSON["repo_id"]),
                runtime.publicModelID,
                Self.stringValue(runtime.rawJSON["served_model_id"]),
                Self.stringValue(runtime.rawJSON["model_id"]),
            ].compactMap({ $0 }) where !candidate.isEmpty {
                if officialCatalog.contains(where: {
                    $0.matchesOfficialIdentifier(candidate) && matchesOfficialForLocalDirectory($0, true)
                }) {
                    return true
                }
            }
        }
        return false
    }

    private func matchesOfficialIdentifier(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let effectiveText: String
        if let urlRepo = Self.canonicalHFURLRepo(trimmed) {
            effectiveText = urlRepo
        } else if trimmed.contains("://") {
            return false
        } else {
            effectiveText = trimmed
        }
        let normalized = Self.normalized(effectiveText)
        if normalized == Self.normalized(id) { return true }
        if normalized == Self.normalized(displayName) { return true }
        if normalized == Self.normalized(shortName) { return true }
        if normalized == Self.normalized(hfModelID) { return true }
        if aliases.contains(where: { Self.normalized($0) == normalized }) { return true }
        return false
    }

    public func matches(_ model: String) -> Bool {
        guard nameMatches(model) else { return false }
        // A folder under a pinned pack's name is this pack only if its on-disk
        // metadata matches the official recipe (packIdentities / 4B V2 recipe).
        guard hasPinnedPackIdentity else { return true }
        var isDirectory: ObjCBool = false
        let path = Self.canonicalFolderPath(model) ?? Self.expand(model)
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory),
              isDirectory.boolValue else { return true }
        return packIdentityProblem(at: path) == nil
    }

    public func matches(_ model: String, resolvedReference: String) -> Bool {
        if matches(model) {
            return true
        }
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let normalizedModel: String
        let canonicalModel: String?
        if let folderPath = Self.canonicalFolderPath(trimmed) {
            normalizedModel = Self.normalized(folderPath)
            canonicalModel = Self.normalized(ModelLibrary.canonicalURL(for: folderPath).path)
        } else if let urlRepo = Self.canonicalHFURLRepo(trimmed) {
            normalizedModel = Self.normalized(urlRepo)
            canonicalModel = nil
        } else {
            normalizedModel = Self.normalized(trimmed)
            canonicalModel = nil
        }

        let trimmedResolved = resolvedReference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedResolved.isEmpty else { return false }
        let normalizedResolved: String
        let canonicalResolved: String?
        if let folderResolved = Self.canonicalFolderPath(trimmedResolved) {
            normalizedResolved = Self.normalized(folderResolved)
            canonicalResolved = Self.normalized(ModelLibrary.canonicalURL(for: folderResolved).path)
        } else if let urlResolved = Self.canonicalHFURLRepo(trimmedResolved) {
            normalizedResolved = Self.normalized(urlResolved)
            canonicalResolved = nil
        } else {
            normalizedResolved = Self.normalized(trimmedResolved)
            canonicalResolved = nil
        }

        if normalizedModel == normalizedResolved {
            return true
        }
        if let canonicalModel, let canonicalResolved, canonicalModel == canonicalResolved {
            return true
        }
        return false
    }

    func nameMatches(_ model: String) -> Bool {
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }

        let effectiveText: String
        let qualifiedRepo: Bool
        if let urlRepo = Self.canonicalHFURLRepo(trimmed) {
            effectiveText = urlRepo
            qualifiedRepo = true
        } else if trimmed.contains("://") {
            if let folderPath = Self.canonicalFolderPath(trimmed) {
                effectiveText = folderPath
                qualifiedRepo = false
            } else {
                return false
            }
        } else {
            let expanded = Self.expand(trimmed)
            effectiveText = trimmed
            qualifiedRepo = Self.isQualifiedRepoRef(trimmed, expandedPath: expanded)
        }

        if !qualifiedRepo, let cacheRepoID = Self.hfCacheRepoID(fromPath: effectiveText) {
            // Enclosing HF Hub cache `models--<owner>--<repo>` parent is
            // authoritative: match strictly by full `owner/repo` so
            // `models--Youssofal--.../snapshots/<rev>` resolves to the
            // official repo despite basename `<rev>`, while
            // `models--alice--.../snapshots/<rev>` never spoofs official.
            // A local/custom row storing an explicit snapshot path in
            // `hfModelID` or `localCandidates` still matches its own path.
            if Self.normalized(cacheRepoID) == Self.normalized(hfModelID) {
                return true
            }
            let inputPath = Self.canonicalFolderPath(effectiveText) ?? Self.expand(effectiveText)
            let normalizedInput = Self.normalized(inputPath)
            let canonicalInput = Self.normalized(ModelLibrary.canonicalURL(for: inputPath).path)
            if let ownPath = Self.canonicalFolderPath(hfModelID) {
                let normalizedOwn = Self.normalized(ownPath)
                let canonicalOwn = Self.normalized(ModelLibrary.canonicalURL(for: ownPath).path)
                if normalizedInput == normalizedOwn || canonicalInput == canonicalOwn {
                    return true
                }
            }
            return localCandidates.contains { candidate in
                let expandedCandidate = Self.canonicalFolderPath(candidate) ?? Self.expand(candidate)
                let normalizedCandidate = Self.normalized(expandedCandidate)
                if normalizedCandidate == normalizedInput {
                    return true
                }
                let canonicalCandidate = Self.normalized(ModelLibrary.canonicalURL(for: expandedCandidate).path)
                return canonicalCandidate == canonicalInput
            }
        }

        let normalized = Self.normalized(effectiveText)
        if normalized == Self.normalized(id) { return true }
        if normalized == Self.normalized(displayName) { return true }
        if normalized == Self.normalized(shortName) { return true }
        if normalized == Self.normalized(hfModelID) { return true }
        if aliases.contains(where: { Self.normalized($0) == normalized }) { return true }

        // Qualified remote `owner/repo` refs (and HF URLs) must match by full
        // `owner/repo` - never by bare repo basename against `localCandidates`
        // (mirrors `mtplx/model_catalog.py:805`).
        guard !qualifiedRepo else { return false }

        let basename = Self.normalized(URL(fileURLWithPath: effectiveText).lastPathComponent)
        return localCandidates.contains { candidate in
            let expanded = Self.expand(candidate)
            return Self.normalized(expanded) == normalized
                || Self.normalized(URL(fileURLWithPath: expanded).lastPathComponent) == basename
        }
    }

    public static func modelsMatch(_ lhs: String, _ rhs: String) -> Bool {
        let normalizedLHS = normalized(lhs)
        let normalizedRHS = normalized(rhs)
        if normalizedLHS == normalizedRHS { return true }
        let lhsOption = option(matching: lhs)
        let rhsOption = option(matching: rhs)
        if lhsOption != nil || rhsOption != nil {
            if let lhsOption, lhsOption.matches(rhs) { return true }
            if let rhsOption, rhsOption.matches(lhs) { return true }
            return false
        }
        return URL(fileURLWithPath: lhs).lastPathComponent
            .lowercased()
            .contains(URL(fileURLWithPath: rhs).lastPathComponent.lowercased())
            || URL(fileURLWithPath: rhs).lastPathComponent
                .lowercased()
                .contains(URL(fileURLWithPath: lhs).lastPathComponent.lowercased())
    }

    // SYNC PAIR: mtplx/model_catalog.py mirrors this catalog (entries,
    // sizes, peak memory, RAM tiers in recommendationIDs below) so the CLI
    // offers the same models as the app. Update both sides together.
    public static let officialCatalog: [MTPLXModelOption] = [
        MTPLXModelOption(
            id: "qwen35-4b-optimized-speed-v2",
            displayName: "Qwen 3.5 4B Optimized Speed V2",
            shortName: "Qwen 3.5 4B Optimized Speed V2",
            localizedDetailKey: "Full BF16 vision and calibrated multi-token prediction.",
            hfModelID: "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
                "~/.mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
            ],
            aliases: [
                "qwen3.5-4b-mtplx-optimized-speed-v2",
                "mtplx-qwen35-4b-optimized-speed-v2",
                "Qwen3.5 4B Optimized Speed V2",
                "Qwen 3.5 4B Speed V2",
            ],
            // Exact byte sum of the published HF repo files at 37104026 (2026-12-14),
            // including .gitattributes, 297-tensor BF16 vision tower, and MTP sidecar.
            sizeBytes: 4_521_313_534,
            // Measured 4K-context peak on M5 Max (2026-12-11): 5,858,485,133 B = 5.4561 GiB
            // (rounded up to 5.46 GiB; comfortable floor at 1.5x is 8.19 GiB, so 8 GB Macs
            // report an honest tight fit while 12 GB+ Macs score recommended).
            peakMemoryGiB: 5.46,
            recommendedFor: [.modernApple],
            catalogDenseShape: [2560, 9216]
        ),
        MTPLXModelOption(
            id: "qwen35-4b-optimized-speed-v2-fp16",
            displayName: "Qwen 3.5 4B Optimized Speed V2 FP16",
            shortName: "Qwen 3.5 4B Optimized Speed V2 FP16",
            localizedDetailKey: "Full FP16 vision and calibrated multi-token prediction. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
                "~/.mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
            ],
            aliases: [
                "qwen3.5-4b-mtplx-optimized-speed-v2-fp16",
                "mtplx-qwen35-4b-optimized-speed-v2-fp16",
                "mtplx-qwen35-4b-speed-v2-fp16",
                "Qwen3.5 4B Optimized Speed V2 FP16",
                "Qwen 3.5 4B Speed V2 FP16",
            ],
            sizeBytes: 4_521_321_027,
            // Same quantized packs and tensor bytes as BF16 V2; measured 4K-context peak
            // carried over (5.46 GiB; comfortable floor at 1.5x is 8.19 GiB).
            peakMemoryGiB: 5.46,
            recommendedFor: [.legacyApple],
            catalogDenseShape: [2560, 9216]
        ),
        MTPLXModelOption(
            id: "qwen35-4b-optimized-speed",
            displayName: "Qwen 3.5 4B Optimized Speed",
            shortName: "Qwen 3.5 4B Optimized Speed",
            localizedDetailKey: "4-bit quantization. Fastest fit for smaller Macs.",
            hfModelID: "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.5-4B-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "mtplx-qwen35-4b-optimized-speed",
                "qwen3.5-4b-mtplx-optimized-speed",
                "Qwen3.5 4B Optimized Speed",
                "Qwen 3.5 4B",
                "Small Qwen",
                "mtplx-qwen35-4b-speed",
            ],
            sizeBytes: 3_234_536_770,
            peakMemoryGiB: 2.86,
            recommendedFor: [.modernApple],
            catalogDenseShape: [2560, 9216]
        ),
        MTPLXModelOption(
            id: "qwen35-4b-optimized-quality",
            displayName: "Qwen 3.5 4B Optimized Quality",
            shortName: "Qwen 3.5 4B Optimized Quality",
            localizedDetailKey: "8-bit quantization. Highest-fidelity 4B; 2x MTP multiplier.",
            hfModelID: "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Quality",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.5-4B-MTPLX-Optimized-Quality",
                "~/.mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Quality",
            ],
            aliases: [
                "mtplx-qwen35-4b-optimized-quality",
                "qwen3.5-4b-mtplx-optimized-quality",
                "Qwen3.5 4B Optimized Quality",
                "Qwen 3.5 4B Quality",
            ],
            sizeBytes: 5_243_508_469,
            peakMemoryGiB: 4.75,
            recommendedFor: [.modernApple],
            catalogDenseShape: [2560, 9216]
        ),
        // MiMo V2.6 Qwen 9B (2026-09-23): Xiaomi's supervised fine-tune of
        // Qwen3.5-9B for agentic coding (XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B,
        // MIT), packed like the 6-bit 9B: 6-bit group-64 body, the Qwen3.5-9B
        // MTP head and the vision tower in BF16. The architecture is plain
        // Qwen 3.5, so it takes the Qwen 3.5 contract, never the MiMo one. No
        // FP16 sibling exists, so M1 and M2 are not offered it. Mirrors
        // model_catalog.OFFICIAL_CATALOG.
        MTPLXModelOption(
            id: "mimo-v26-qwen-9b-optimized-speed",
            displayName: "MiMo V2.6 Qwen 9B Optimized Speed",
            shortName: "MiMo V2.6 Qwen 9B Optimized Speed",
            localizedDetailKey: "6-bit quantization. Xiaomi's agentic coding distill of Qwen 3.5 9B.",
            hfModelID: "Youssofal/MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed",
                "~/Documents/MTPLX/models/MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "mtplx-mimo-v26-qwen-9b-optimized-speed",
                "MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed",
            ],
            // Published Hub bytes (2026-09-23). Same geometry and bytes as the
            // 6-bit 9B, so its peak carries over; measured 8.70 GiB at 15K tokens.
            sizeBytes: 8_695_113_783,
            peakMemoryGiB: 10.0,
            recommendedFor: [.modernApple],
            catalogDenseShape: [4096, 12288]
        ),
        MTPLXModelOption(
            id: "qwen35-9b-optimized-speed",
            displayName: "Qwen 3.5 9B Optimized Speed",
            shortName: "Qwen 3.5 9B Optimized Speed",
            localizedDetailKey: "6-bit quantization. Strong small-Mac speed pick.",
            hfModelID: "Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen-Qwen3.5-9B-MTPLX-Speed-6bit-OfficialCLI",
                "~/Documents/MTPLX/models/Qwen3.5-9B-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Youssofal--Qwen3.5-9B-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Youssofal--Qwen3.5-9B-MTPLX-Speed-6bit-OfficialCLI",
            ],
            aliases: [
                "mtplx-qwen35-9b-optimized-speed",
                "mtplx-qwen35-9b-speed-6bit",
                "Qwen-Qwen3.5-9B-MTPLX-Speed-6bit-OfficialCLI",
                "Qwen3.5-9B-MTPLX-Speed-6bit-OfficialCLI",
                "Qwen 3.5 9B Speed 6-bit",
                "Qwen 3.5 9B Speed",
            ],
            sizeBytes: 8_695_118_965,
            peakMemoryGiB: 10.0,
            recommendedFor: [.modernApple],
            catalogDenseShape: [4096, 12288]
        ),
        MTPLXModelOption(
            id: "qwen35-9b-optimized-speed-fp16",
            displayName: "Qwen 3.5 9B Optimized Speed FP16",
            shortName: "Qwen 3.5 9B Optimized Speed FP16",
            localizedDetailKey: "FP16-friendly 9B speed artifact for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed-FP16",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.5-9B-MTPLX-Optimized-Speed-FP16",
                "~/.mtplx/models/Youssofal--Qwen3.5-9B-MTPLX-Optimized-Speed-FP16",
            ],
            aliases: [
                "mtplx-qwen35-9b-optimized-speed-fp16",
                "Qwen3.5 9B Optimized Speed FP16",
                "Qwen 3.5 9B Speed FP16",
            ],
            sizeBytes: 8_695_467_609,
            peakMemoryGiB: 10.5,
            recommendedFor: [.legacyApple],
            catalogDenseShape: [4096, 12288]
        ),
        MTPLXModelOption(
            id: "qwen38-27b-bare-speed",
            displayName: "Qwen 3.8 27B Bare Speed",
            shortName: "Qwen 3.8 27B Bare Speed",
            localizedDetailKey: "Quickest burst chat speeds. Lower quality and slower on long coding tasks.",
            hfModelID: "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Bare-Speed",
                "~/.mtplx/models/Qwen3.8-27B-MTPLX-Bare-Speed",
            ],
            aliases: [
                "mtplx-qwen38-27b-bare-speed",
                "Qwen3.8 27B Bare Speed",
                "Qwen 3.8 Bare Speed",
                "Bare Speed",
            ],
            // Exact byte sum of the published HF repo files (2026-08-15 tree API).
            sizeBytes: 16_313_700_871,
            // Measured 2026-08-14: request-log MLX high-water 19.6 GiB during
            // quiet-window 2.4k-context serving (boot + Flappy arms + rung).
            peakMemoryGiB: 20.0,
            recommendedFor: [.modernApple],
            catalogDenseShape: [5120, 17408]
        ),
        MTPLXModelOption(
            id: "qwen38-27b-optimized-speed",
            displayName: "Qwen 3.8 27B Optimized Speed",
            shortName: "Qwen 3.8 27B Optimized Speed",
            localizedDetailKey: "4-bit dynamic quant. Great coding speeds and good quality.",
            hfModelID: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Qwen3.8-27B-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "mtplx-qwen38-27b-optimized-speed",
                "Qwen3.8 27B Optimized Speed",
                "Qwen 3.8 Optimized Speed",
            ],
            // Exact byte sum of the published HF repo files (2026-08-15 tree API).
            sizeBytes: 20_703_486_926,
            // Measured 2026-08-14: request-log MLX high-water 24.6 GiB during
            // quiet-window 2.4k-context serving (boot + Flappy arms + rung).
            peakMemoryGiB: 25.0,
            recommendedFor: [.modernApple],
            catalogDenseShape: [5120, 17408]
        ),
        MTPLXModelOption(
            id: "qwen38-27b-optimized-quality",
            displayName: "Qwen 3.8 27B Optimized Quality",
            shortName: "Qwen 3.8 27B Optimized Quality",
            localizedDetailKey: "8-bit dynamic quant. Good coding speeds, closest to the original weights.",
            hfModelID: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Quality",
                "~/.mtplx/models/Qwen3.8-27B-MTPLX-Optimized-Quality",
            ],
            aliases: [
                "mtplx-qwen38-27b-optimized-quality",
                "Qwen3.8 27B Optimized Quality",
                "Qwen 3.8 Optimized Quality",
            ],
            // Exact byte sum of the published HF repo files (2026-08-15 tree API).
            sizeBytes: 29_972_714_046,
            // Measured 2026-08-14: request-log MLX high-water 32.9 GiB during
            // quiet-window 2.4k-context serving (boot + Flappy arms + rung).
            peakMemoryGiB: 33.0,
            recommendedFor: [.modernApple],
            catalogDenseShape: [5120, 17408]
        ),
        // Qwen 3.8 FP16 precision siblings (built 2026-08-15): the same
        // quantized packs byte for byte, every 16-bit tensor cast
        // bf16 -> fp16, so M1 and M2 Macs (no native bf16) run the
        // identical model at full speed. They are the legacy tier's face
        // of the trio; the modern tier never sees them. Mirrors
        // model_catalog.OFFICIAL_CATALOG.
        MTPLXModelOption(
            id: "qwen38-27b-bare-speed-fp16",
            displayName: "Qwen 3.8 27B Bare Speed FP16",
            shortName: "Qwen 3.8 27B Bare Speed FP16",
            localizedDetailKey: "Quickest burst chat speeds. Lower quality and slower on long coding tasks. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed-FP16",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Bare-Speed-FP16",
                "~/.mtplx/models/Qwen3.8-27B-MTPLX-Bare-Speed-FP16",
            ],
            aliases: [
                "mtplx-qwen38-27b-bare-speed-fp16",
                "Qwen3.8 27B Bare Speed FP16",
                "Qwen 3.8 Bare Speed FP16",
                "Bare Speed FP16",
            ],
            // Exact byte sum of the local sibling at build time (2026-08-15).
            sizeBytes: 16_314_267_110,
            // Same packs and tensor bytes as the parent; peak carried over.
            peakMemoryGiB: 20.0,
            recommendedFor: [.legacyApple],
            catalogDenseShape: [5120, 17408]
        ),
        MTPLXModelOption(
            id: "qwen38-27b-optimized-speed-fp16",
            displayName: "Qwen 3.8 27B Optimized Speed FP16",
            shortName: "Qwen 3.8 27B Optimized Speed FP16",
            localizedDetailKey: "4-bit dynamic quant. Great coding speeds and good quality. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed-FP16",
                "~/.mtplx/models/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16",
            ],
            aliases: [
                "mtplx-qwen38-27b-optimized-speed-fp16",
                "Qwen3.8 27B Optimized Speed FP16",
                "Qwen 3.8 Optimized Speed FP16",
            ],
            // Exact byte sum of the local sibling at build time (2026-08-15).
            sizeBytes: 20_704_053_825,
            // Same packs and tensor bytes as the parent; peak carried over.
            peakMemoryGiB: 25.0,
            recommendedFor: [.legacyApple],
            catalogDenseShape: [5120, 17408]
        ),
        MTPLXModelOption(
            id: "qwen38-27b-optimized-quality-fp16",
            displayName: "Qwen 3.8 27B Optimized Quality FP16",
            shortName: "Qwen 3.8 27B Optimized Quality FP16",
            localizedDetailKey: "8-bit dynamic quant. Good coding speeds, closest to the original weights. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Quality-FP16",
                "~/.mtplx/models/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16",
            ],
            aliases: [
                "mtplx-qwen38-27b-optimized-quality-fp16",
                "Qwen3.8 27B Optimized Quality FP16",
                "Qwen 3.8 Optimized Quality FP16",
            ],
            // Exact byte sum of the local sibling at build time (2026-08-15).
            sizeBytes: 29_973_282_261,
            // Same packs and tensor bytes as the parent; peak carried over.
            peakMemoryGiB: 33.0,
            recommendedFor: [.legacyApple],
            catalogDenseShape: [5120, 17408]
        ),
        // Qwen 4 35B-A3B (MTPLX 3): the released Qwen 4 mixture-of-experts
        // trunk (256 routed experts, 8 active), a qwen4_moe checkpoint with
        // its MTP head, the full BF16 vision tower and an n-gram table that
        // streams from SSD. Sizes are the exact HF repo byte sums of each pack
        // (including the 12,800,287,096 B n-gram table): promoted v6 Bare-Speed
        // (+3dn8) and Optimized-Speed verified 2026-12-10; Optimized-Quality
        // from the 2026-12-04 build. `peakMemoryGiB` is the unified-memory
        // figure shared with model_catalog.py (36 / 48 / 64). `ssdResidentMemoryGiB` is the
        // measured serving peak with the n-gram table streamed from SSD, the
        // app's default: the higher of the Default and S-Mode rows of the
        // uncapped 26K coding session on an M5 Max, 8 to 9 December 2026
        // (outputs/v3-release-plan-20261208/MEASUREMENTS.md, section 2). With
        // the table pinned on the GPU the Bare Speed pack measured 37.99 GiB.
        // The recommendation order is recommendedCatalogIDs, which mirrors
        // model_catalog.recommended_catalog_ids.
        MTPLXModelOption(
            id: "qwen4-35b-a3b-bare-speed",
            displayName: "Qwen 4 35B-A3B Bare Speed",
            shortName: "Qwen 4 35B-A3B Bare Speed",
            localizedDetailKey: "Quickest burst chat speeds. Lower quality and slower on long coding tasks.",
            hfModelID: "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed",
                "~/.mtplx/models/Qwen4-35B-A3B-MTPLX-Bare-Speed",
            ],
            aliases: [
                "mtplx-qwen4-35b-a3b-bare-speed",
                "Qwen4 35B-A3B Bare Speed",
                "Qwen 4 Bare Speed",
            ],
            sizeBytes: 35_721_227_803,
            peakMemoryGiB: 36.0,
            ssdResidentMemoryGiB: 24.0,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "qwen4-35b-a3b-optimized-speed",
            displayName: "Qwen 4 35B-A3B Optimized Speed",
            shortName: "Qwen 4 35B-A3B Optimized Speed",
            localizedDetailKey: "4-bit dynamic quant. Great coding speeds and good quality.",
            hfModelID: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "mtplx-qwen4-35b-a3b-optimized-speed",
                "Qwen4 35B-A3B Optimized Speed",
                "Qwen 4 Optimized Speed",
            ],
            sizeBytes: 38_316_662_762,
            peakMemoryGiB: 48.0,
            ssdResidentMemoryGiB: 26.0,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "qwen4-35b-a3b-optimized-quality",
            displayName: "Qwen 4 35B-A3B Optimized Quality",
            shortName: "Qwen 4 35B-A3B Optimized Quality",
            localizedDetailKey: "8-bit dynamic quant. Good coding speeds, closest to the original weights.",
            hfModelID: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality",
                "~/.mtplx/models/Qwen4-35B-A3B-MTPLX-Optimized-Quality",
            ],
            aliases: [
                "mtplx-qwen4-35b-a3b-optimized-quality",
                "Qwen4 35B-A3B Optimized Quality",
                "Qwen 4 Optimized Quality",
            ],
            sizeBytes: 52_224_670_870,
            peakMemoryGiB: 64.0,
            ssdResidentMemoryGiB: 43.0,
            recommendedFor: [.modernApple]
        ),
        // Qwen 4 35B-A3B FP16 precision siblings: the same quantized packs,
        // every 16-bit tensor cast bf16 -> fp16, so M1 and M2 Macs (no native
        // bf16) run the identical model. The legacy tier's face of the trio,
        // as the Qwen 3.8 FP16 siblings are. Each carries its own measured
        // FP16 peak from the same scorecard.
        MTPLXModelOption(
            id: "qwen4-35b-a3b-bare-speed-fp16",
            displayName: "Qwen 4 35B-A3B Bare Speed FP16",
            shortName: "Qwen 4 35B-A3B Bare Speed FP16",
            localizedDetailKey: "Quickest burst chat speeds. Lower quality and slower on long coding tasks. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
                "~/.mtplx/models/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
            ],
            aliases: [
                "mtplx-qwen4-35b-a3b-bare-speed-fp16",
                "Qwen4 35B-A3B Bare Speed FP16",
                "Qwen 4 Bare Speed FP16",
            ],
            sizeBytes: 35_721_228_165,
            peakMemoryGiB: 36.0,
            ssdResidentMemoryGiB: 24.0,
            recommendedFor: [.legacyApple]
        ),
        MTPLXModelOption(
            id: "qwen4-35b-a3b-optimized-speed-fp16",
            displayName: "Qwen 4 35B-A3B Optimized Speed FP16",
            shortName: "Qwen 4 35B-A3B Optimized Speed FP16",
            localizedDetailKey: "4-bit dynamic quant. Great coding speeds and good quality. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16",
                "~/.mtplx/models/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16",
            ],
            aliases: [
                "mtplx-qwen4-35b-a3b-optimized-speed-fp16",
                "Qwen4 35B-A3B Optimized Speed FP16",
                "Qwen 4 Optimized Speed FP16",
            ],
            sizeBytes: 38_316_662_310,
            peakMemoryGiB: 48.0,
            ssdResidentMemoryGiB: 26.0,
            recommendedFor: [.legacyApple]
        ),
        MTPLXModelOption(
            id: "qwen4-35b-a3b-optimized-quality-fp16",
            displayName: "Qwen 4 35B-A3B Optimized Quality FP16",
            shortName: "Qwen 4 35B-A3B Optimized Quality FP16",
            localizedDetailKey: "8-bit dynamic quant. Good coding speeds, closest to the original weights. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality-FP16",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality-FP16",
                "~/.mtplx/models/Qwen4-35B-A3B-MTPLX-Optimized-Quality-FP16",
            ],
            aliases: [
                "mtplx-qwen4-35b-a3b-optimized-quality-fp16",
                "Qwen4 35B-A3B Optimized Quality FP16",
                "Qwen 4 Optimized Quality FP16",
            ],
            sizeBytes: 52_224_677_192,
            peakMemoryGiB: 64.0,
            ssdResidentMemoryGiB: 43.0,
            recommendedFor: [.legacyApple]
        ),
        // Qwen 3.8 Flash-Next (day-0 native, 2026-08-26): the 125B-A6B
        // Qwen4-generation preview (GDN hybrid MoE + Qwen Sparse Attention +
        // n-gram memory sidecar). The 32 GB n-gram table streams from SSD by
        // default, so resident peak is weights + MTP + working set, not the
        // full download size. Big-Mac exclusive: the peak-memory filter
        // hides both entries below ~96 GB unified memory.
        MTPLXModelOption(
            id: "flash-next-bare-speed",
            displayName: "Qwen 3.8 Flash-Next Bare Speed",
            shortName: "Flash-Next Bare Speed",
            localizedDetailKey: "Flat 4-bit quantization. Quickest Flash-Next speeds for chat and coding.",
            hfModelID: "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
                "~/.mtplx/models/Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
            ],
            aliases: [
                "mtplx-flash-next-bare-speed",
                "Qwen3.8 Flash-Next Bare Speed",
                "Flash-Next Bare Speed",
                "Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
            ],
            // Exact byte sum of the local pack (2026-08-27 audit); includes
            // the 32 GB SSD-streamed n-gram table and the vision tower.
            sizeBytes: 106_336_815_505,
            // Weights 72.6 GB + MTP 1.7 GB resident (n-gram on SSD) plus
            // KV/working headroom at the default profile.
            peakMemoryGiB: 78.0,
            streamedSpeed: [64: 40, 96: 100],
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "flash-next-optimized-speed",
            displayName: "Qwen 3.8 Flash-Next Optimized Speed",
            shortName: "Flash-Next Optimized Speed",
            localizedDetailKey: "Dynamic 4-bit quant with its sensitive parts in 8-bit. Higher quality and slightly slower.",
            hfModelID: "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "mtplx-flash-next-optimized-speed",
                "Qwen3.8 Flash-Next Optimized Speed",
                "Flash-Next Optimized Speed",
                "Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            ],
            // Exact byte sum of the local pack (2026-08-27 audit); includes
            // the 32 GB SSD-streamed n-gram table and the vision tower.
            sizeBytes: 115_061_256_248,
            // Weights 81.4 GB + MTP 1.7 GB resident (n-gram on SSD) plus
            // KV/working headroom at the default profile.
            peakMemoryGiB: 87.0,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "flash-next-optimized-quality",
            displayName: "Qwen 3.8 Flash-Next Optimized Quality",
            shortName: "Flash-Next Optimized Quality",
            localizedDetailKey: "8-bit body and MTP head, BF16 structural tensors, and a 4-bit n-gram table. Higher-fidelity Flash-Next build.",
            hfModelID: "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
                "~/.mtplx/models/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
            ],
            aliases: [
                "mtplx-flash-next-optimized-quality",
                "Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
                "Flash-Next Optimized Quality",
            ],
            // Recipe: body/MTP 8-bit group 64, BF16 structural tensors, n-gram 4-bit group 32.
            // Planner need at 128K with the n-gram table streamed from SSD (calculated,
            // not yet measured on a 256 GB Mac).
            sizeBytes: 169_958_536_896, peakMemoryGiB: 136.4,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "bonsai-2-27b-optimized-speed",
            displayName: "Bonsai 2 27B Optimized Speed",
            shortName: "Bonsai 2 27B Optimized Speed",
            localizedDetailKey: "Prism ML ternary 27B model with vision and MTP. Compact weights for smaller Macs.",
            hfModelID: "Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Bonsai-3.8-27B-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "mtplx-bonsai-2-27b-optimized-speed",
                "Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
                "Bonsai-3.8-27B-MTPLX-Optimized-Speed",
                "mtplx-bonsai-38-27b-optimized-speed",
            ],
            // Published Hub bytes (2026-09-22) and the measured 8K context peak.
            sizeBytes: 8_847_918_956, peakMemoryGiB: 11.80,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "optimized-speed-v2",
            displayName: "Qwen 3.6 27B Optimized Speed V2",
            shortName: "Qwen 3.6 27B Optimized Speed V2",
            localizedDetailKey: "Much higher quality for coding. Dynamic 4-bit hybrid quantization keeps hand-tuned sensitive parts at up to 16-bit. Faster on long agent tasks, slightly larger, and a little slower for short chats.",
            hfModelID: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
                "~/Documents/MTPLX/models/Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
                "~/Documents/MTPLX/hf-staging/Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
            ],
            aliases: [
                "mtplx-qwen36-27b-optimized-speed-v2",
                "Qwen3.6 27B Optimized Speed V2",
                "Optimized Speed V2",
            ],
            sizeBytes: 20_808_943_860,
            peakMemoryGiB: 21.5,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "optimized-speed",
            displayName: "Qwen 3.6 27B Optimized Speed",
            shortName: "Qwen 3.6 27B Optimized Speed",
            localizedDetailKey: "Smaller 4-bit model. A little faster for short chats.",
            hfModelID: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                "~/Documents/MTPLX/hf-staging/Qwen3.6-27B-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "mtplx-qwen36-27b-optimized-speed",
                "Qwen3.6 27B Optimized Speed",
                "Optimized Speed",
            ],
            sizeBytes: 16_419_081_848,
            peakMemoryGiB: 17.0,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "optimized-speed-fp16",
            displayName: "Qwen 3.6 27B Optimized Speed FP16",
            shortName: "Qwen 3.6 27B Optimized Speed FP16",
            localizedDetailKey: "FP16 speed artifact for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-FP16",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.6-27B-MTPLX-Optimized-Speed-FP16",
                "~/Documents/MTPLX/hf-staging/Qwen3.6-27B-MTPLX-Optimized-Speed-FP16",
                "~/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed-FP16",
            ],
            aliases: [
                "mtplx-qwen36-27b-optimized-speed-fp16",
                "Qwen3.6 27B Optimized Speed FP16",
                "Optimized Speed FP16",
            ],
            sizeBytes: 16_419_644_386,
            peakMemoryGiB: 17.5,
            recommendedFor: [.legacyApple]
        ),
        MTPLXModelOption(
            id: "qwen36-35b-a3b-optimized-speed",
            displayName: "Qwen 3.6 35B-A3B Optimized Speed",
            shortName: "Qwen 3.6 35B-A3B Optimized Speed",
            localizedDetailKey: "4-bit quantization. Blazingly fast and quite smart.",
            hfModelID: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
                "~/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Official4-CyanKiwiMTP-CleanRecipe",
                "~/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Flat4-CyanKiwiMTP-ForgeRepairClean",
                "~/.mtplx/models/Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "mtplx-qwen36-35b-a3b-optimized-speed",
                "Qwen3.6 35B-A3B Optimized Speed",
                "Qwen3.6 35B Speed",
                "Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
                "Qwen3.6-35B-A3B-MTPLX-Official4-CyanKiwiMTP-CleanRecipe",
                "Qwen3.6-35B-A3B-MTPLX-Flat4-CyanKiwiMTP-ForgeRepairClean",
            ],
            sizeBytes: 21_014_908_552,
            peakMemoryGiB: 28.0,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "qwen36-35b-a3b-optimized-speed-fp16",
            displayName: "Qwen 3.6 35B-A3B Optimized Speed FP16",
            shortName: "Qwen 3.6 35B-A3B Optimized Speed FP16",
            localizedDetailKey: "FP16-friendly 35B speed artifact for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed-FP16",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed-FP16",
                "~/.mtplx/models/Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed-FP16",
            ],
            aliases: [
                "mtplx-qwen36-35b-a3b-optimized-speed-fp16",
                "Qwen3.6 35B-A3B Optimized Speed FP16",
                "Qwen3.6 35B Speed FP16",
            ],
            sizeBytes: 21_016_116_514,
            peakMemoryGiB: 28.5,
            recommendedFor: [.legacyApple]
        ),
        MTPLXModelOption(
            id: "qwen36-35b-a3b-optimized-balance",
            displayName: "Qwen 3.6 35B-A3B Optimized Balance",
            shortName: "Qwen 3.6 35B-A3B Optimized Balance",
            localizedDetailKey: "6-bit quantization. Stronger balance of speed and quality.",
            hfModelID: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance",
                "~/.mtplx/models/Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Balance",
            ],
            aliases: [
                "mtplx-qwen36-35b-a3b-optimized-balance",
                "Qwen3.6 35B-A3B Optimized Balance",
                "Qwen3.6 35B Balance",
            ],
            sizeBytes: 29_671_037_163,
            peakMemoryGiB: 32.0,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "qwen36-35b-a3b-optimized-balance-fp16",
            displayName: "Qwen 3.6 35B-A3B Optimized Balance FP16",
            shortName: "Qwen 3.6 35B-A3B Optimized Balance FP16",
            localizedDetailKey: "FP16-friendly 35B balance artifact for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance-FP16",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance-FP16",
                "~/.mtplx/models/Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Balance-FP16",
            ],
            aliases: [
                "mtplx-qwen36-35b-a3b-optimized-balance-fp16",
                "Qwen3.6 35B-A3B Optimized Balance FP16",
                "Qwen3.6 35B Balance FP16",
            ],
            sizeBytes: 29_672_249_554,
            peakMemoryGiB: 32.5,
            recommendedFor: [.legacyApple]
        ),
        MTPLXModelOption(
            id: "gemma4-optimized-speed",
            displayName: "Gemma 4 31B Optimized Speed",
            shortName: "Gemma 4 31B Optimized Speed",
            localizedDetailKey: "High quality. Moderate speeds.",
            hfModelID: "Youssofal/Gemma4-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/Documents/MTPLX/models/hf-release/Gemma4-MTPLX-Optimized-Speed",
                "~/Documents/MTPLX/models/Gemma4-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Youssofal--Gemma4-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "Gemma4-MTPLX-Optimized-Speed",
                "Gemma4 Optimized Speed",
                "Gemma4 Speed",
                "gemma4-mtplx-optimized-speed",
                "mtplx/gemma4-mtplx-optimized-speed",
                "mtplx-gemma4-optimized-speed",
                "mtplx-gemma4-31b-assistant-mtp",
            ],
            sizeBytes: 18_867_137_813,
            peakMemoryGiB: 18.0,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "optimized-quality",
            displayName: "Qwen 3.6 27B Optimized Quality",
            shortName: "Qwen 3.6 27B Optimized Quality",
            localizedDetailKey: "Maximum quality. Moderate speeds.",
            hfModelID: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality",
            localCandidates: [
                "~/Documents/MTPLX/models/Qwen3.6-27B-MTPLX-Optimized-Quality",
                "~/Documents/MTPLX/hf-staging/Qwen3.6-27B-MTPLX-Optimized-Quality",
                "~/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Quality",
            ],
            aliases: [
                "mtplx-qwen36-27b-optimized-quality",
                "Qwen3.6 27B Optimized Quality",
                "Optimized Quality",
            ],
            sizeBytes: 30_016_961_495,
            peakMemoryGiB: 27.62,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "optimized-quality-fp16",
            displayName: "Qwen 3.6 27B Optimized Quality FP16",
            shortName: "Qwen 3.6 27B Optimized Quality FP16",
            localizedDetailKey: "FP16 quality artifact for M1 and M2 Macs.",
            hfModelID: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality-FP16",
            localCandidates: [
                "~/Documents/MTPLX/hf-staging/Qwen3.6-27B-MTPLX-Optimized-Quality-FP16",
                "~/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Quality-FP16",
            ],
            aliases: [
                "mtplx-qwen36-27b-optimized-quality-fp16",
                "Qwen3.6 27B Optimized Quality FP16",
                "Optimized Quality FP16",
            ],
            sizeBytes: 30_017_528_942,
            peakMemoryGiB: 28.12,
            recommendedFor: [.legacyApple]
        ),
        MTPLXModelOption(
            id: "laguna-s21-oq4e",
            displayName: "Laguna S-2.1 (community oQ4e)",
            shortName: "Laguna S-2.1",
            localizedDetailKey: "Poolside coding model, mixed-precision 4-bit. AR-only (no MTP head yet).",
            hfModelID: "mlx-community/Laguna-S-2.1-oQ4e",
            localCandidates: [
                "~/.mtplx/models/mlx-community--Laguna-S-2.1-oQ4e",
            ],
            aliases: [
                "mtplx-laguna-s21",
                "Laguna S-2.1",
                "Laguna-S-2.1-oQ4e",
                "mtplx-laguna-s-2-1-4bit",
            ],
            sizeBytes: 64_129_781_104,
            peakMemoryGiB: 74.0,
            recommendedFor: [.modernApple],
            arOnly: true
        ),
        MTPLXModelOption(
            id: "inkling2-mini-bare-speed",
            displayName: "Inkling 2 Mini Bare Speed",
            shortName: "Inkling 2 Mini Bare Speed",
            localizedDetailKey: "Fastest Inkling 2 Mini: 4-bit attention and output, with vision and speculative decoding.",
            hfModelID: "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
            localCandidates: [
                "~/.mtplx/models/MTPLX-Inkling-2-Mini-Bare-Speed",
                "~/.mtplx/models/Youssofal--MTPLX-Inkling-2-Mini-Bare-Speed",
                "~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed",
                "~/.mtplx/models/Inkling-2-Mini-MTPLX-Bare-Speed",
            ],
            aliases: ["mtplx-inkling-2-mini-bare-speed", "Inkling 2 Mini Bare Speed", "MTPLX-Inkling-2-Mini-Bare-Speed", "Inkling-2-Mini-MTPLX-Bare-Speed"],
            sizeBytes: 16_023_218_577,
            peakMemoryGiB: 18.21,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "inkling2-mini-optimized-speed",
            displayName: "Inkling 2 Mini Optimized Speed",
            shortName: "Inkling 2 Mini Optimized Speed",
            localizedDetailKey: "Closer to the original weights: 8-bit attention, with vision and speculative decoding.",
            hfModelID: "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/.mtplx/models/MTPLX-Inkling-2-Mini-Optimized-Speed",
                "~/.mtplx/models/Youssofal--MTPLX-Inkling-2-Mini-Optimized-Speed",
                "~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Inkling-2-Mini-MTPLX-Optimized-Speed",
            ],
            aliases: ["mtplx-inkling-2-mini-optimized-speed", "Inkling 2 Mini Optimized Speed", "MTPLX-Inkling-2-Mini-Optimized-Speed", "Inkling-2-Mini-MTPLX-Optimized-Speed"],
            sizeBytes: 17_237_102_492,
            peakMemoryGiB: 19.92,
            recommendedFor: [.modernApple]
        ),
        MTPLXModelOption(
            id: "inkling2-mini-optimized-quality",
            displayName: "Inkling 2 Mini Optimized Quality",
            shortName: "Inkling 2 Mini Optimized Quality",
            localizedDetailKey: "Original expert and attention weights, with vision and speculative decoding.",
            hfModelID: "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
            localCandidates: [
                "~/.mtplx/models/MTPLX-Inkling-2-Mini-Optimized-Quality",
                "~/.mtplx/models/Youssofal--MTPLX-Inkling-2-Mini-Optimized-Quality",
                "~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality",
                "~/.mtplx/models/Inkling-2-Mini-MTPLX-Optimized-Quality",
            ],
            aliases: ["mtplx-inkling-2-mini-optimized-quality", "Inkling 2 Mini", "MTPLX-Inkling-2-Mini-Optimized-Quality", "Inkling-2-Mini-MTPLX-Optimized-Quality"],
            sizeBytes: 20_191_604_720,
            peakMemoryGiB: 23.52,
            recommendedFor: [.modernApple]
        ),
        // FP16 siblings for M1 and M2 Macs (no native bfloat16): the same packs with every BF16
        // tensor cast to FP16. Recommended on the legacy tier (inklingLegacyOffer, on).
        MTPLXModelOption(
            id: "inkling2-mini-bare-speed-fp16",
            displayName: "Inkling 2 Mini Bare Speed FP16",
            shortName: "Inkling 2 Mini Bare Speed FP16",
            localizedDetailKey: "Fastest Inkling 2 Mini: 4-bit attention and output, with vision and speculative decoding. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed-FP16",
            localCandidates: [
                "~/.mtplx/models/MTPLX-Inkling-2-Mini-Bare-Speed-FP16",
                "~/.mtplx/models/Youssofal--MTPLX-Inkling-2-Mini-Bare-Speed-FP16",
                "~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed-FP16",
                "~/.mtplx/models/Inkling-2-Mini-MTPLX-Bare-Speed-FP16",
            ],
            aliases: ["mtplx-inkling-2-mini-bare-speed-fp16", "Inkling 2 Mini Bare Speed FP16", "MTPLX-Inkling-2-Mini-Bare-Speed-FP16", "Inkling-2-Mini-MTPLX-Bare-Speed-FP16"],
            sizeBytes: 16_023_221_900,
            peakMemoryGiB: 18.21,
            recommendedFor: [.legacyApple]
        ),
        MTPLXModelOption(
            id: "inkling2-mini-optimized-speed-fp16",
            displayName: "Inkling 2 Mini Optimized Speed FP16",
            shortName: "Inkling 2 Mini Optimized Speed FP16",
            localizedDetailKey: "Closer to the original weights: 8-bit attention, with vision and speculative decoding. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed-FP16",
            localCandidates: [
                "~/.mtplx/models/MTPLX-Inkling-2-Mini-Optimized-Speed-FP16",
                "~/.mtplx/models/Youssofal--MTPLX-Inkling-2-Mini-Optimized-Speed-FP16",
                "~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed-FP16",
                "~/.mtplx/models/Inkling-2-Mini-MTPLX-Optimized-Speed-FP16",
            ],
            aliases: ["mtplx-inkling-2-mini-optimized-speed-fp16", "Inkling 2 Mini Optimized Speed FP16", "MTPLX-Inkling-2-Mini-Optimized-Speed-FP16", "Inkling-2-Mini-MTPLX-Optimized-Speed-FP16"],
            sizeBytes: 17_237_106_207,
            peakMemoryGiB: 19.92,
            recommendedFor: [.legacyApple]
        ),
        MTPLXModelOption(
            id: "inkling2-mini-optimized-quality-fp16",
            displayName: "Inkling 2 Mini Optimized Quality FP16",
            shortName: "Inkling 2 Mini Optimized Quality FP16",
            localizedDetailKey: "Original expert and attention weights, with vision and speculative decoding. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
            localCandidates: [
                "~/.mtplx/models/MTPLX-Inkling-2-Mini-Optimized-Quality-FP16",
                "~/.mtplx/models/Youssofal--MTPLX-Inkling-2-Mini-Optimized-Quality-FP16",
                "~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
                "~/.mtplx/models/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
            ],
            aliases: ["mtplx-inkling-2-mini-optimized-quality-fp16", "Inkling 2 Mini Optimized Quality FP16", "MTPLX-Inkling-2-Mini-Optimized-Quality-FP16", "Inkling-2-Mini-MTPLX-Optimized-Quality-FP16"],
            sizeBytes: 20_191_606_379,
            peakMemoryGiB: 23.52,
            recommendedFor: [.legacyApple]
        ),
        // Mistral 5 Nano: experts, vision and draft heads are Mistral's own in every tier.
        MTPLXModelOption(
            id: "mistral5-nano-bare-speed",
            displayName: "Mistral 5 Nano Bare Speed",
            shortName: "Mistral 5 Nano Bare Speed",
            localizedDetailKey: "Fastest Mistral 5 Nano: 4-bit attention and Mistral's original experts, with vision and speculative decoding.",
            hfModelID: "Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Mistral-5-Nano-MTPLX-Bare-Speed",
                "~/.mtplx/models/Mistral-5-Nano-MTPLX-Bare-Speed",
                "~/.mtplx/models/Youssofal--NemoChonk-Nano-95B-A7B-MTPLX-Bare-Speed",
            ],
            aliases: [
                "mtplx-mistral5-nano-bare-speed",
                "Mistral 5 Nano Bare Speed",
                "Mistral-5-Nano-MTPLX-Bare-Speed",
                "nemochonk-nano-bare-speed",
                "Youssofal/NemoChonk-Nano-95B-A7B-MTPLX-Bare-Speed",
            ],
            sizeBytes: 56_544_465_010,
            peakMemoryGiB: 56.0,
            streamedSpeed: [36: 45, 48: 65, 64: 75, 96: 100],
            recommendedFor: [.modernApple],
            supportsVision: true
        ),
        MTPLXModelOption(
            id: "mistral5-nano-optimized-speed",
            displayName: "Mistral 5 Nano Optimized Speed",
            shortName: "Mistral 5 Nano Optimized Speed",
            localizedDetailKey: "Closer to the original weights: 8-bit attention and Mistral's original experts, with vision and speculative decoding.",
            hfModelID: "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Speed",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Mistral-5-Nano-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Mistral-5-Nano-MTPLX-Optimized-Speed",
                "~/.mtplx/models/Youssofal--NemoChonk-Nano-95B-A7B-MTPLX-Optimized-Speed",
            ],
            aliases: [
                "mtplx-mistral5-nano-optimized-speed",
                "Mistral 5 Nano Optimized Speed",
                "Mistral-5-Nano-MTPLX-Optimized-Speed",
                "nemochonk-nano-optimized-speed",
                "Youssofal/NemoChonk-Nano-95B-A7B-MTPLX-Optimized-Speed",
            ],
            sizeBytes: 59_300_123_105,
            peakMemoryGiB: 60.0,
            streamedSpeed: [36: 40, 48: 60, 64: 75, 96: 100],
            recommendedFor: [.modernApple],
            supportsVision: true
        ),
        MTPLXModelOption(
            id: "mistral5-nano-optimized-quality",
            displayName: "Mistral 5 Nano Optimized Quality",
            shortName: "Mistral 5 Nano Optimized Quality",
            localizedDetailKey: "Mistral's original weights, with vision and speculative decoding.",
            hfModelID: "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Mistral-5-Nano-MTPLX-Optimized-Quality",
                "~/.mtplx/models/Mistral-5-Nano-MTPLX-Optimized-Quality",
                "~/.mtplx/models/Youssofal--NemoChonk-Nano-95B-A7B-MTPLX-Optimized-Quality",
            ],
            aliases: [
                "mtplx-mistral5-nano-optimized-quality",
                "Mistral 5 Nano Optimized Quality",
                "Mistral 5 Nano",
                "Mistral-5-Nano-MTPLX-Optimized-Quality",
                "nemochonk-nano-optimized-quality",
                "Youssofal/NemoChonk-Nano-95B-A7B-MTPLX-Optimized-Quality",
            ],
            sizeBytes: 63_329_302_212,
            peakMemoryGiB: 66.0,
            streamedSpeed: [48: 50, 64: 70, 96: 100],
            recommendedFor: [.modernApple],
            supportsVision: true
        ),
        MTPLXModelOption(
            id: "mistral5-nano-bare-speed-fp16",
            displayName: "Mistral 5 Nano Bare Speed FP16",
            shortName: "Mistral 5 Nano Bare Speed FP16",
            localizedDetailKey: "Fastest Mistral 5 Nano: 4-bit attention and Mistral's original experts, with vision and speculative decoding. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed-FP16",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Mistral-5-Nano-MTPLX-Bare-Speed-FP16",
                "~/.mtplx/models/Mistral-5-Nano-MTPLX-Bare-Speed-FP16",
            ],
            aliases: [
                "mtplx-mistral5-nano-bare-speed-fp16",
                "Mistral 5 Nano Bare Speed FP16",
                "Mistral-5-Nano-MTPLX-Bare-Speed-FP16",
                "nemochonk-nano-bare-speed-fp16",
            ],
            sizeBytes: 56_544_464_071,
            peakMemoryGiB: 56.0,
            streamedSpeed: [36: 45, 48: 65, 64: 75, 96: 100],
            recommendedFor: [.legacyApple],
            supportsVision: true
        ),
        MTPLXModelOption(
            id: "mistral5-nano-optimized-speed-fp16",
            displayName: "Mistral 5 Nano Optimized Speed FP16",
            shortName: "Mistral 5 Nano Optimized Speed FP16",
            localizedDetailKey: "Closer to the original weights: 8-bit attention and Mistral's original experts, with vision and speculative decoding. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Speed-FP16",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Mistral-5-Nano-MTPLX-Optimized-Speed-FP16",
                "~/.mtplx/models/Mistral-5-Nano-MTPLX-Optimized-Speed-FP16",
            ],
            aliases: [
                "mtplx-mistral5-nano-optimized-speed-fp16",
                "Mistral 5 Nano Optimized Speed FP16",
                "Mistral-5-Nano-MTPLX-Optimized-Speed-FP16",
                "nemochonk-nano-optimized-speed-fp16",
            ],
            sizeBytes: 59_300_121_652,
            peakMemoryGiB: 60.0,
            streamedSpeed: [36: 40, 48: 60, 64: 75, 96: 100],
            recommendedFor: [.legacyApple],
            supportsVision: true
        ),
        MTPLXModelOption(
            id: "mistral5-nano-optimized-quality-fp16",
            displayName: "Mistral 5 Nano Optimized Quality FP16",
            shortName: "Mistral 5 Nano Optimized Quality FP16",
            localizedDetailKey: "Mistral's original weights, with vision and speculative decoding. FP16 build for M1 and M2 Macs.",
            hfModelID: "Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality-FP16",
            localCandidates: [
                "~/.mtplx/models/Youssofal--Mistral-5-Nano-MTPLX-Optimized-Quality-FP16",
                "~/.mtplx/models/Mistral-5-Nano-MTPLX-Optimized-Quality-FP16",
            ],
            aliases: [
                "mtplx-mistral5-nano-optimized-quality-fp16",
                "Mistral 5 Nano Optimized Quality FP16",
                "Mistral-5-Nano-MTPLX-Optimized-Quality-FP16",
                "nemochonk-nano-optimized-quality-fp16",
            ],
            sizeBytes: 63_328_232_242,
            peakMemoryGiB: 66.0,
            streamedSpeed: [48: 50, 64: 70, 96: 100],
            recommendedFor: [.legacyApple],
            supportsVision: true
        ),
    ]

    public static func option(matching model: String) -> MTPLXModelOption? {
        officialCatalog.first { $0.matches(model) }
    }

    /// The catalog pack whose install location is `folder`, links followed.
    /// A catalog pack kept as a link to a build stored elsewhere installs
    /// as the build's own folder (`installedLocalPath`), and that folder
    /// carries neither the pack's name nor a catalog id: the top bar named
    /// "Qwen 4 35B-A3B Bare Speed" by the id its build is served under.
    /// A snapshot in a Hugging Face cache is named by its repo already
    /// (`nameMatches`), so only the pack's own folders are compared.
    static func catalogOption(
        installedAt folder: String,
        in library: ModelLibrary = .default
    ) -> MTPLXModelOption? {
        let target = ModelLibrary.canonicalURL(for: folder).path
        return catalogInstallLocations(in: library)[target]?.first { $0.packIdentityProblem(at: target) == nil }
    }

    /// The catalog packs by the folder each would be installed in, links followed.
    private static func catalogInstallLocations(in library: ModelLibrary) -> [String: [MTPLXModelOption]] {
        var packs: [String: [MTPLXModelOption]] = [:]
        for option in officialCatalog {
            let named = option.hfModelID.replacingOccurrences(of: "/", with: "--")
            let locations = library.directories.map { $0.appendingPathComponent(named, isDirectory: true).path }
                + option.localCandidates
            for path in Set(locations.map { ModelLibrary.canonicalURL(for: expand($0)).path }) {
                packs[path, default: []].append(option)
            }
        }
        return packs
    }

    public static func pickerCatalog(
        customModels: [MTPLXModelOption],
        currentModel: String? = nil,
        hardware: DetectedHardware? = nil,
        modelLibrary: ModelLibrary = .default
    ) -> [MTPLXModelOption] {
        var rows = hardwareAwareOfficialCatalog(
            hardware: hardware,
            currentModel: currentModel
        )
        for custom in customModels {
            appendCustom(custom, to: &rows)
        }
        let locations = catalogInstallLocations(in: modelLibrary)
        func catalogPack(_ folder: String) -> MTPLXModelOption? {
            let path = ModelLibrary.canonicalURL(for: folder).path
            return locations[path]?.first { $0.packIdentityProblem(at: path) == nil }
        }
        // The model settings.json points at always has a row, even when
        // nothing remembers it yet: a pasted Hugging Face id, or a folder
        // chosen before the app remembered folders. Without the row the
        // user has to type the path again after every switch away. A catalog
        // pack kept as a link is saved as the folder it points to: its own
        // row lists it already, under its name.
        if let currentModel,
           canonicalFolderPath(currentModel).flatMap(catalogPack) == nil,
           let current = customHuggingFaceModel(repoID: currentModel)
               ?? localFolderModel(path: currentModel)
        {
            appendCustom(current, to: &rows)
        }
        // A discovered folder joins a catalog, remembered or current row when
        // it is that model: the row already lists the folder, or the folder's
        // name (see ModelLibrary) is the row's. Discovered folders never join
        // each other by name, so two builds keep two rows; only the same
        // install found under two library roots (same folder name, same
        // declared name) shares one row, first root first.
        // A catalog alias can point at an unstamped snapshot the user also chose by path.
        var listedInstalls: [String: [Int]] = [:]
        for (index, row) in rows.enumerated() {
            for candidate in row.localCandidates {
                let path = ModelLibrary.canonicalURL(for: expand(candidate)).path
                listedInstalls[path, default: []].append(index)
            }
        }
        var discoveredRows: [String: Int] = [:]
        let discovered = modelLibrary.discoverCompleteModels()
        // Remember what each readable folder holds, so its packs stay listed
        // (as not connected) while its drive is unplugged.
        // A guessed list records nothing: the checked one that follows does.
        if !PackCheckMemo.guessing {
            ModelFolderIndex.record(library: modelLibrary, discovered: discovered)
        }
        for local in discovered {
            let installed = catalogPack(local.path)
            let listedIndex = listedInstalls[local.path]?.first {
                rows[$0].packIdentityProblem(at: local.path) == nil
            } ?? installed.flatMap { pack in rows.firstIndex { $0.id == pack.id } }
            if let index = listedIndex ?? rows.indices.first(where: {
                !rows[$0].id.hasPrefix("local:")
                    && rows[$0].matches(local.reference)
                    && rows[$0].packIdentityProblem(at: local.path) == nil
            }) {
                // Older saved local rows used the snapshot revision as their default label.
                if rows[index].isLocalFolder, rows[index].displayName == (local.path as NSString).lastPathComponent,
                   Self.hfCacheRepoID(fromPath: local.path) != nil {
                    rows[index].displayName = local.displayName
                    rows[index].shortName = local.displayName
                }
                rows[index].localCandidates = insertLibraryPath(
                    local.path,
                    to: rows[index].localCandidates,
                    library: modelLibrary
                )
                continue
            }
            if var official = installed ?? officialCatalog.first(where: {
                $0.matches(local.reference) && $0.packIdentityProblem(at: local.path) == nil
            }) {
                official.localCandidates = insertLibraryPath(
                    local.path,
                    to: official.localCandidates,
                    library: modelLibrary
                )
                appendUnique(official, to: &rows)
                continue
            }
            let installKey = normalized(local.reference) + "\n"
                + normalized(URL(fileURLWithPath: local.path).lastPathComponent)
            if let index = discoveredRows[installKey] {
                rows[index].localCandidates = insertLibraryPath(
                    local.path,
                    to: rows[index].localCandidates,
                    library: modelLibrary
                )
                continue
            }
            discoveredRows[installKey] = rows.count
            rows.append(MTPLXModelOption(
                id: "local:\(local.path)",
                displayName: local.displayName,
                shortName: local.displayName,
                localizedDetailKey: "Local MTPLX model in a configured library.",
                hfModelID: local.reference,
                localCandidates: [local.path],
                aliases: [local.reference, local.path]
            ))
        }
        // Packs last seen on a drive that is unplugged: listed and marked, so
        // they neither vanish nor look like something to download again.
        for remembered in ModelFolderIndex.rememberedPacks(library: modelLibrary) {
            let text = ModelFolderIndex.notConnectedDetail(driveName: remembered.driveName)
            if let index = rows.indices.first(where: {
                rows[$0].localCandidates.contains(remembered.model.path)
                    || rows[$0].matches(remembered.model.reference)
            }) {
                if rows[index].installedLocalPath(in: modelLibrary) == nil {
                    // A selected folder is synthesized again on each scan. Its pack metadata is now off the Mac.
                    if rows[index].isLocalFolder, rows[index].hfModelID == remembered.model.path,
                       !customModels.contains(where: { $0.id == rows[index].id }) {
                        rows[index].displayName = remembered.model.displayName
                        rows[index].shortName = remembered.model.displayName
                    }
                    rows[index].markNotConnected(text)
                }
                continue
            }
            var row = MTPLXModelOption(
                id: "local:\(remembered.model.path)",
                displayName: remembered.model.displayName,
                shortName: remembered.model.displayName,
                detail: text,
                hfModelID: remembered.model.reference,
                localCandidates: [remembered.model.path],
                aliases: [remembered.model.reference, remembered.model.path]
            )
            row.markNotConnected(text)
            rows.append(row)
        }
        return rows
    }

    public static func hardwareAwareOfficialCatalog(
        hardware: DetectedHardware?,
        currentModel: String? = nil,
        includeInstalledOverrides: Bool = true
    ) -> [MTPLXModelOption] {
        var rows = recommendedCatalogIDs(for: hardware).compactMap(optionWithID)
        if let hardware, hardware.unifiedMemoryGiB > 0 {
            rows = rows.filter { option in
                shouldShowOfficialOption(option, hardware: hardware)
            }
        }
        if includeInstalledOverrides {
            for option in officialCatalog where option.isInstalled {
                if option.recommendedFor.isEmpty,
                   currentModel.map({ !option.matches($0) }) ?? true {
                    continue
                }
                appendUnique(option, to: &rows)
            }
        }
        if let currentModel {
            for option in officialCatalog where option.matches(currentModel) {
                appendUnique(option, to: &rows)
            }
        }
        return rows
    }

    /// Ordered fresh-user model matrix shared by the top-left picker and
    /// first-run onboarding: one list per memory tier (13) and chip tier (2).
    /// The V3 flagships lead wherever they fit. Qwen 4 35B-A3B leads from
    /// 36 GiB (Bare Speed), 48 to 64 GiB (Optimized Speed) and 96 GiB
    /// (Optimized Quality); on 32 GiB Macs Inkling 2 Mini Bare Speed leads
    /// and Qwen 4 35B-A3B Bare Speed sits below Inkling/27B as a tight fit;
    /// Inkling 2 Mini Bare Speed leads from 24 to 35 GiB; the 9B class leads
    /// from 16 to 23 GiB; below that the 4B group is the whole list. M1 and
    /// M2 Macs get the FP16 sibling of every pack that has one (including 4B
    /// V2 FP16 where memory allows), keeping the smaller 4B Speed pack first
    /// on tight 8 GB Macs. Mirrors model_catalog.recommended_catalog_ids row for row;
    /// tests/fixtures/release_2114_recommendations.json pins both.
    ///
    /// Bonsai 2 joins at this bound, with the 9B class.
    public static let bonsaiRecommendationMinGiB: Double = 16.0
    /// Inkling 2 Mini Bare Speed on 24 to 31 GiB Macs, where it leads. On
    /// (21 November). In a simulated 24 GiB envelope the memory plan serves a 24,576-token window,
    /// one in which every conversation can take its next turn (22 November): a 20K prompt, turns of
    /// 532 and 3,729 new tokens, an image, inside the 18 GiB engine budget (peak 17.92 GiB), no swap.
    /// True is the whole switch. Mirrors model_catalog.INKLING_TIGHT_MAC_OFFER.
    public static let inklingTightMacOffer = true
    /// The Inkling 2 Mini FP16 siblings on M1 and M2 Macs, where the modern tier
    /// gives the trio. On by the founder's order of 21 November; their FP16 numbers are checked on
    /// an M5 and the M1-M4 rehearsal switch, not yet on an M1 or M2 itself. True is the whole
    /// switch. Mirrors model_catalog.INKLING_LEGACY_OFFER.
    public static let inklingLegacyOffer = true

    public static func recommendedCatalogIDs(for hardware: DetectedHardware?) -> [String] {
        guard let hardware else { return modernTopRecommendationIDs }
        if hardware.tier == .intel { return [] }
        let legacy = hardware.tier == .legacyApple
        func sibling(_ id: String) -> String { legacy ? "\(id)-fp16" : id }

        let small = legacy ? ["qwen35-9b-optimized-speed-fp16"] : modernSmallIDs
        let speed27 = sibling("optimized-speed")
        let quality27 = sibling("optimized-quality")
        let speed35 = sibling("qwen36-35b-a3b-optimized-speed")
        let balance35 = sibling("qwen36-35b-a3b-optimized-balance")
        let gemma = "gemma4-optimized-speed"
        // Modern chips only: no FP16 build of either exists.
        let speed27V2 = legacy ? [] : ["optimized-speed-v2"]
        let bonsai = legacy ? [] : ["bonsai-2-27b-optimized-speed"]
        let inkling = legacy && !inklingLegacyOffer ? [] : inklingIDs.map(sibling)
        let trio38 = qwen38TrioIDs.map(sibling)
        let qwen4Speed = sibling("qwen4-35b-a3b-optimized-speed")
        let qwen4Bare = sibling("qwen4-35b-a3b-bare-speed")
        let qwen4Quality = sibling("qwen4-35b-a3b-optimized-quality")
        let nano = nanoIDs.map(sibling)
        // V2 6-bit (BF16 on M3+, FP16 sibling on M1/M2) needs 5.46 GiB measured at
        // 4K context (8.19 GiB comfortable at 1.5x). Where it fits comfortably
        // (>= 8.19 GiB, or unknown memory) it leads the 4B group; on an 8 GiB Mac
        // it is an honest tight fit so the smaller 4-bit pack stays #1 default with
        // V2 offered right below.
        let v2TinyID = sibling("qwen35-4b-optimized-speed-v2")
        let tightFourB = hardware.unifiedMemoryGiB > 0
            && hardware.unifiedMemoryGiB < Self.qwen35FourBSpeedV2ComfortableMinGiB
        let tinyIDs = tightFourB
            ? ["qwen35-4b-optimized-speed", v2TinyID, "qwen35-4b-optimized-quality"]
            : [v2TinyID, "qwen35-4b-optimized-speed", "qwen35-4b-optimized-quality"]

        // From 48 GiB every tier shares one tail behind its Qwen 4 and Flash-Next lead.
        let nanoAllInMemory = hardware.unifiedMemoryGiB <= 0 || hardware.unifiedMemoryGiB >= 96
        let tail = (nanoAllInMemory ? nano : [nano[1]]) + inkling + trio38 + speed27V2
            + [speed27, quality27, speed35, balance35, gemma] + small + bonsai + tinyIDs
        let qwen4Lead = [qwen4Quality, qwen4Speed, qwen4Bare]

        guard hardware.unifiedMemoryGiB > 0 else {
            // Memory unknown: the chip's full list, unfiltered.
            return legacy ? qwen4Lead + tail : modernTopRecommendationIDs
        }
        if hardware.unifiedMemoryGiB < bonsaiRecommendationMinGiB {
            return tinyIDs
        }
        if hardware.unifiedMemoryGiB < 32 {
            let lead = inklingTightMacOffer && hardware.unifiedMemoryGiB >= 24 ? Array(inkling.prefix(1)) : []
            return lead + small + bonsai + tinyIDs
        }
        if hardware.unifiedMemoryGiB < 48 {
            // 32 GiB: Inkling 2 Mini Bare Speed leads, then Qwen 3.8 27B Optimized Speed,
            //         with Qwen 4 35B-A3B Bare Speed right below Inkling/27B as a tight fit.
            // 36 GiB: Qwen 4 35B-A3B Bare Speed leads; its n-gram table streams from SSD.
            let lead = (hardware.unifiedMemoryGiB >= 36 ? [qwen4Bare] : [])
                + inkling.prefix(1) + trio38.prefix(1) + inkling.dropFirst() + trio38.dropFirst()
                + (hardware.unifiedMemoryGiB < 36 ? [qwen4Bare] : [])
            if legacy {
                return lead + small + [speed27, gemma, speed35, quality27] + tinyIDs
            }
            return lead + speed27V2 + [speed27] + small + [gemma, speed35, quality27] + bonsai + tinyIDs
                + (hardware.unifiedMemoryGiB >= 36 ? [nano[1]] : [])
        }
        if hardware.unifiedMemoryGiB < 64 {
            return [qwen4Speed, qwen4Bare] + tail
        }
        if hardware.unifiedMemoryGiB < 96 {
            // Flash-Next runs partly from the SSD there; no FP16 build exists for M1 and M2.
            return [qwen4Speed, qwen4Bare, qwen4Quality] + (legacy ? [] : ["flash-next-bare-speed"]) + tail
        }
        // From 96 GiB Flash-Next sits further up, on M3 and later.
        guard !legacy else {
            return qwen4Lead + tail
        }
        if hardware.unifiedMemoryGiB < 192 {
            // Optimized Speed's wired floor (80.3 GiB) is above a 96 GB Mac's stock GPU limit (about 72 GiB).
            let flashNext = hardware.unifiedMemoryGiB >= 128
                ? ["flash-next-bare-speed", "flash-next-optimized-speed"]
                : ["flash-next-bare-speed"]
            return [qwen4Quality, qwen4Speed] + flashNext + [qwen4Bare] + tail
        }
        // From 192 GiB Flash-Next Optimized Speed and Optimized Quality sit directly behind the
        // lead. Through 2.13 they led instead, from `hardware.unifiedMemoryGiB >= 256`.
        return [
            qwen4Quality,
            "flash-next-optimized-speed",
            "flash-next-optimized-quality",
            qwen4Speed,
            qwen4Bare,
            "flash-next-bare-speed",
        ] + tail
    }

    /// Never offer a pack whose least resident memory is more than the Mac
    /// has. Mirrors the filter in model_catalog.recommended_models.
    private static func shouldShowOfficialOption(
        _ option: MTPLXModelOption,
        hardware: DetectedHardware
    ) -> Bool {
        hardware.unifiedMemoryGiB >= option.effectiveResidentMemoryGiB
    }

    /// The list when nothing is known about the Mac. Mirrors
    /// model_catalog._MODERN_TOP_RECOMMENDATION_IDS.
    private static let modernTopRecommendationIDs = [
        "qwen4-35b-a3b-optimized-quality",
        "qwen4-35b-a3b-optimized-speed",
        "qwen4-35b-a3b-bare-speed",
        "flash-next-optimized-speed",
        "flash-next-optimized-quality",
        "flash-next-bare-speed",
        "mistral5-nano-optimized-speed",
        "mistral5-nano-bare-speed",
        "mistral5-nano-optimized-quality",
        "inkling2-mini-bare-speed",
        "inkling2-mini-optimized-speed",
        "inkling2-mini-optimized-quality",
        "qwen38-27b-optimized-speed",
        "qwen38-27b-bare-speed",
        "qwen38-27b-optimized-quality",
        "optimized-speed-v2",
        "optimized-speed",
        "optimized-quality",
        "qwen36-35b-a3b-optimized-speed",
        "qwen36-35b-a3b-optimized-balance",
        "gemma4-optimized-speed",
        "mimo-v26-qwen-9b-optimized-speed",
        "qwen35-9b-optimized-speed",
        "bonsai-2-27b-optimized-speed",
        "qwen35-4b-optimized-speed-v2",
        "qwen35-4b-optimized-speed",
        "qwen35-4b-optimized-quality",
    ]

    /// Comfortable unified-memory floor for 4B V2 6-bit (5.46 * 1.5 = 8.19 GiB).
    /// Mirrors ModelFeasibility's 1.5x safety factor so 8 GiB Macs keep the
    /// smaller 4-bit pack as default while offering V2 (or V2 FP16 on M1/M2)
    /// right below as a tight fit.
    private static let qwen35FourBSpeedV2ComfortableMinGiB: Double =
        5.46 * ModelFeasibility.memorySafetyFactor

    /// The 9B-class speed picks on modern chips. MiMo V2.6 Qwen 9B rides
    /// immediately ahead of the Qwen 3.5 9B wherever the 9B is offered
    /// (founder, 2026-09-23). Mirrors model_catalog._MODERN_SMALL_IDS.
    private static let modernSmallIDs = [
        "mimo-v26-qwen-9b-optimized-speed",
        "qwen35-9b-optimized-speed",
    ]

    /// Qwen 3.8 27B trio (2026-08-15 release): Optimized Speed, then Bare
    /// Speed, then Optimized Quality (which the memory filter drops on a
    /// 32 GiB Mac). M1 and M2 Macs get the FP16 siblings, same order.
    private static let qwen38TrioIDs = [
        "qwen38-27b-optimized-speed",
        "qwen38-27b-bare-speed",
        "qwen38-27b-optimized-quality",
    ]

    /// Inkling 2 Mini trio (2.13): Bare Speed, then Optimized Speed, then
    /// Optimized Quality. Below 32 GiB only Bare Speed, behind
    /// inklingTightMacOffer. Mirrors model_catalog._INKLING_IDS.
    private static let inklingIDs = [
        "inkling2-mini-bare-speed",
        "inkling2-mini-optimized-speed",
        "inkling2-mini-optimized-quality",
    ]

    /// Mistral 5 Nano trio (3.2), behind Qwen 4 35B-A3B and Flash-Next on every Mac. From 96 GiB,
    /// where it is all in memory, the three packs; from 48 GiB, where part of the
    /// experts stays on the SSD, Bare Speed alone; on 36 GiB the same, behind
    /// everything that runs from memory. Mirrors model_catalog._NANO_IDS.
    private static let nanoIDs = [
        "mistral5-nano-optimized-speed",
        "mistral5-nano-bare-speed",
        "mistral5-nano-optimized-quality",
    ]

    private static func optionWithID(_ id: String) -> MTPLXModelOption? {
        officialCatalog.first { $0.id == id }
    }

    private static func appendUnique(_ option: MTPLXModelOption, to rows: inout [MTPLXModelOption]) {
        guard !rows.contains(where: { $0.id == option.id }) else { return }
        rows.append(option)
    }

    private static func insertLibraryPath(
        _ path: String,
        to paths: [String],
        library: ModelLibrary
    ) -> [String] {
        let canonical = ModelLibrary.canonicalURL(for: path).path
        let roots = Set(library.directories.map(\.path))
        var libraryPaths: [String] = []
        var fallbackPaths: [String] = []
        for existing in paths {
            let existingCanonical = ModelLibrary.canonicalURL(for: Self.expand(existing)).path
            guard existingCanonical != canonical else { continue }
            let parent = URL(fileURLWithPath: existingCanonical).deletingLastPathComponent().path
            if roots.contains(parent) {
                libraryPaths.append(existingCanonical)
            } else {
                fallbackPaths.append(existing)
            }
        }
        return libraryPaths + [canonical] + fallbackPaths
    }

    public static func customHuggingFaceModel(repoID rawRepoID: String) -> MTPLXModelOption? {
        guard let repoID = normalizedHuggingFaceRepoID(rawRepoID) else { return nil }
        let repoName = repoID.split(separator: "/").last.map(String.init) ?? repoID
        let safeID = repoID
            .lowercased()
            .replacingOccurrences(of: "/", with: "--")
            .replacingOccurrences(of: "_", with: "-")
        return MTPLXModelOption(
            id: "custom-\(safeID)",
            displayName: repoName,
            shortName: repoName,
            localizedDetailKey: "Custom Hugging Face model. MTPLX will use MTP when the repo includes a sidecar.",
            hfModelID: repoID,
            localCandidates: [
                "~/.mtplx/models/\(repoID.replacingOccurrences(of: "/", with: "--"))",
                "~/Documents/MTPLX/models/\(repoName)",
                "~/Documents/MTPLX/hf-staging/\(repoName)",
                "~/Documents/MTPLX/models/hf-release/\(repoName)",
            ],
            aliases: [repoID]
        )
    }

    /// Factory for a locally-forged model. Unlike `customHuggingFaceModel`,
    /// the artifact lives only on disk - there's no HF repo behind it
    /// (yet; the Publish flow can flip that later). `hfModelID` carries
    /// the branded name as the well-known identifier so:
    ///   (a) `pickerCatalog(customModels:)` dedup via `matches(_:)`
    ///       works against a settings.json that points at the local path
    ///   (b) the chrome strip's model label shows the branded name
    ///       rather than the absolute local path
    /// Returns nil for an empty branded name.
    public static func forgedModel(
        brandedName: String,
        localPath: String,
        sizeBytes: Int64 = 0,
        peakMemoryGiB: Double = 0
    ) -> MTPLXModelOption? {
        let trimmedName = brandedName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedName.isEmpty else { return nil }
        let safeID = trimmedName
            .lowercased()
            .replacingOccurrences(of: "/", with: "--")
            .replacingOccurrences(of: "_", with: "-")
        return MTPLXModelOption(
            id: "forged-\(safeID)",
            displayName: trimmedName,
            shortName: trimmedName,
            localizedDetailKey: "Forged locally with MTPLX Forge.",
            hfModelID: trimmedName,
            localCandidates: [localPath],
            aliases: [trimmedName, localPath],
            sizeBytes: sizeBytes,
            peakMemoryGiB: peakMemoryGiB
        )
    }

    /// Factory for a model folder the user chose on this Mac. Like a
    /// forged model the artifact lives only on disk, so `hfModelID`
    /// carries the absolute path as the well-known identifier: `matches`
    /// finds the row from a settings.json that points at the folder, and
    /// selecting the row launches `--model <path>` exactly like
    /// onboarding's local pick. `~` and `file://` input canonicalize to
    /// one path so one folder is one entry. The folder's basename is the
    /// only name it has; a folder carrying a catalog model's folder name
    /// is folded into that catalog row by `pickerCatalog`. Returns nil
    /// unless `path` names a filesystem location.
    public static func localFolderModel(path rawPath: String) -> MTPLXModelOption? {
        guard let folder = canonicalFolderPath(rawPath) else { return nil }
        let name = (folder as NSString).lastPathComponent
        guard !name.isEmpty, name != "/" else { return nil }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: ".-"))
        let safeID = name.lowercased().unicodeScalars
            .map { allowed.contains($0) ? String($0) : "-" }
            .joined()
        let typed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        var aliases = [typed]
        if folder != typed {
            aliases.append(folder)
        }
        let displayName = ModelLibrary.packDisplayName(in: URL(fileURLWithPath: folder))
            ?? Self.hfCacheRepoID(fromPath: folder)?.split(separator: "/").last.map(String.init)
            ?? name
        return MTPLXModelOption(
            id: "local-\(safeID)",
            displayName: displayName,
            shortName: displayName,
            localizedDetailKey: "Local model folder on this Mac.",
            hfModelID: folder,
            localCandidates: [folder],
            aliases: aliases
        )
    }

    /// Canonical absolute form of a user-supplied folder: a `file://` URL
    /// or `~` unwrapped, trailing slash dropped. Nil unless the input
    /// names a filesystem location (`/…`, `~…`, `file://…`) - a Hugging
    /// Face id is never a folder, so the two add-model parsers can never
    /// both accept one input.
    static func canonicalFolderPath(_ raw: String) -> String? {
        var value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if value.lowercased().hasPrefix("file://") {
            guard let url = URL(string: value), url.isFileURL else { return nil }
            value = url.path
        }
        guard value.hasPrefix("/") || value.hasPrefix("~") else { return nil }
        value = expand(value)
        while value.count > 1, value.hasSuffix("/") {
            value.removeLast()
        }
        return value
    }

    /// True when `path` (canonical, see `canonicalFolderPath`) is one of
    /// this option's local candidate directories.
    func hasLocalCandidate(at path: String) -> Bool {
        localCandidates.contains { Self.canonicalFolderPath($0) == path }
    }

    public static func normalizedHuggingFaceRepoID(_ rawValue: String) -> String? {
        var value = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let prefix = "https://huggingface.co/"
        if value.lowercased().hasPrefix(prefix) {
            value = String(value.dropFirst(prefix.count))
        }
        // A filesystem path is never a repo id. Without this, "/Volumes/Foo"
        // survived the slash trim below as the repo "Volumes/Foo".
        if value.hasPrefix("/") || value.hasPrefix("~") {
            return nil
        }
        if let queryIndex = value.firstIndex(where: { $0 == "?" || $0 == "#" }) {
            value = String(value[..<queryIndex])
        }
        let pathMarkers = ["/tree/", "/resolve/", "/blob/"]
        for marker in pathMarkers {
            if let range = value.range(of: marker) {
                value = String(value[..<range.lowerBound])
                break
            }
        }
        value = value.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let parts = value.split(separator: "/", omittingEmptySubsequences: true)
        guard parts.count == 2 else { return nil }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        for part in parts {
            guard part.unicodeScalars.allSatisfy({ allowed.contains($0) }) else {
                return nil
            }
        }
        return parts.joined(separator: "/")
    }

    /// Memoized: chrome-strip bodies call this on every 10 Hz metrics
    /// tick, and a miss used to walk the 23-entry catalog with 5+
    /// string normalizations per entry PLUS `URL(fileURLWithPath:)` -
    /// which syscalls `getcwd()` - inside a view body (2026-08-17 field
    /// regression). The result is a pure function of the id.
    private static let displayNameCache = OSAllocatedUnfairLock<[String: String]>(
        initialState: [:]
    )

    public static func displayName(for model: String) -> String {
        if let cached = displayNameCache.withLock({ $0[model] }) {
            return cached
        }
        let resolved: String
        if let option = option(matching: model) {
            resolved = option.displayName
        } else if let folder = canonicalFolderPath(model),
                  let listed = ModelLibrary.listedPackName(atFolder: folder)
        {
            // A pack folder carries the name its picker row has. The top bar
            // showed the folder's own long name for the same model.
            resolved = listed
        } else {
            // Plain path-tail split - no URL(fileURLWithPath:), which
            // hits the filesystem to resolve the working directory.
            let tail = model.split(separator: "/").last.map(String.init) ?? model
            resolved = tail.isEmpty ? model : tail
        }
        displayNameCache.withLock { cache in
            if cache.count > 512 { cache.removeAll() }
            cache[model] = resolved
        }
        return resolved
    }

    /// The model the top bar names, the same in every engine state: the
    /// pack a running engine says it loaded (its folder), else the picked
    /// one. The id an engine serves a pack under ("mtplx-qwen4-...") is an
    /// internal name and is only used when the catalog knows it; the bar
    /// used to switch to it the moment the engine came up.
    public static func activeModelReference(
        configured: String,
        liveModel: String?,
        liveModelPath: String?
    ) -> String {
        if let path = liveModelPath, !path.isEmpty { return path }
        if let liveModel, option(matching: liveModel) != nil { return liveModel }
        return configured
    }

    public static func displayName(for model: String, customModels: [MTPLXModelOption]) -> String {
        // A chosen folder has no name beyond its basename, which is what
        // `displayName(for:)` derives anyway - and when the folder carries
        // a catalog model's name, that lookup answers with the catalog
        // name, matching the row the picker shows for it.
        if let custom = customModels.first(where: { $0.matches(model) }),
           !custom.isLocalFolder
        {
            // Earlier builds saved a Nano install as a custom repo named after its folder.
            if let pack = officialCatalog.first(where: { $0.matches(custom.hfModelID) && $0.matches(model) }) {
                return pack.displayName
            }
            return custom.displayName
        }
        return displayName(for: model)
    }

    public static func modelFamily(for model: String) -> String {
        // PRECISE forge provenance (source repo, assistant-pair marker)
        // outranks any name marker: a renamed or symlinked dir keeps the
        // family its artifact declares (engine F22 twin). Architecture ids
        // are NOT precise - every qwen3-next build of any version reports
        // the same arch - so arch/model_type-derived family stays a
        // fallback BELOW the name markers: a version token in the name
        // must beat the coarse arch mapping (the 3.5 9B pack is a
        // qwen3-next arch but a qwen3_5 family).
        if let preciseFamily = modelFamilyFromLocalMetadata(model, preciseOnly: true) {
            return preciseFamily
        }
        let normalized = Self.normalized(model)
            .replacingOccurrences(of: "_", with: "-")
        if normalized.contains("gemma4") || normalized.contains("gemma-4") {
            return "gemma4"
        }
        // Flash-Next must resolve BEFORE the 3.8 version token: the pack
        // names carry "Qwen3.8-Flash-Next", which would otherwise be
        // swallowed into the dense-27B qwen3_8 contract (engine F21/#268
        // twin - the families share a marketing version, not a behavior
        // contract).
        if normalized.contains("flash-next") || normalized.contains("flashnext") {
            return "qwen4_exp"
        }
        // The released Qwen 4 families (qwen4, qwen4_moe) by name, before any
        // Qwen 3.x token: "Qwen4-35B-A3B" names a qwen4_moe pack and must
        // never reach the 3.6-era contract, or "unknown".
        if let qwen4 = Qwen4Family.family(forHint: normalized) {
            return qwen4
        }
        if isBonsaiFamilyHint(normalized) || matchesQwen38VersionToken(normalized) {
            return "qwen3_8"
        }
        if isMiMoQwen35FamilyHint(normalized) {
            return "qwen3_5"
        }
        if normalized.contains("qwen3.6") || normalized.contains("qwen36") || normalized.contains("qwen3-6") {
            return "qwen3_6"
        }
        if normalized == "qwen" || normalized.hasSuffix("/qwen") {
            return "qwen3_6"
        }
        if normalized.contains("qwen3.5") || normalized.contains("qwen35") || normalized.contains("qwen3-5") {
            return "qwen3_5"
        }
        if normalized.contains("inkling-2") || normalized.contains("inkling2") {
            return "inkling2"
        }
        if normalized.contains("nemochonk") || normalized.contains("mistral-5-nano")
            || normalized.contains("mistral5-nano") || normalized.contains("mistral-large5")
        {
            return "nemochonk"
        }
        if normalized.contains("deepseek") {
            return "deepseek"
        }
        if normalized.contains("laguna") {
            return "laguna"
        }
        if normalized.contains("glm") {
            return "glm"
        }
        if isStepFamilyHint(normalized) {
            return "step"
        }

        // Coarse metadata (arch id, model_type): only when no name marker
        // resolved a version family above.
        if let metadataFamily = modelFamilyFromLocalMetadata(model, preciseOnly: false) {
            return metadataFamily
        }

        let marker = URL(fileURLWithPath: NSString(string: model).expandingTildeInPath)
            .appendingPathComponent("mtplx_pair.json")
            .path
        if FileManager.default.fileExists(atPath: marker) {
            return "gemma4"
        }
        return "unknown"
    }

    /// The 3.8 version token must not be a parameter count: stock
    /// `Qwen/Qwen3-8B` and `Qwen3-80B` (digit run ending in "b" right after
    /// the token) never claim the qwen3_8 family. Engine twin:
    /// descriptors.py `qwen3[._-]?8(?!\d*b)` (F21).
    private static func matchesQwen38VersionToken(_ dashNormalized: String) -> Bool {
        return dashNormalized.range(
            of: "qwen3[.-]?8(?![0-9]*b)",
            options: .regularExpression
        ) != nil
    }

    /// `preciseOnly: true` evaluates only the signals that identify one
    /// exact family (the assistant-pair marker and the forge source repo);
    /// `preciseOnly: false` evaluates only the coarse signals (arch ids and
    /// model_type, which are shared across model versions). The caller runs
    /// precise above the name markers and coarse below them.
    private static func modelFamilyFromLocalMetadata(_ model: String, preciseOnly: Bool) -> String? {
        let expanded = NSString(string: model).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: expanded, isDirectory: &isDirectory),
              isDirectory.boolValue
        else {
            return nil
        }

        if preciseOnly {
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("mtplx_pair.json").path) {
                return "gemma4"
            }
            if let runtime = MTPLXRuntimeMetadata.read(
                at: url.appendingPathComponent("mtplx_runtime.json").path
            ) {
                // Artifact-declared identity outranks its folder name and
                // the shared qwen3-next architecture id. Forge users are
                // free to brand a model "Bare Speed Beta"; the stable
                // public id / family must still expose the Qwen 3.8
                // reasoning contract without a curated catalog row.
                let declaredControls = runtime.rawJSON["model_controls"] as? [String: Any]
                let provenance = runtime.rawJSON["forge_provenance"] as? [String: Any]
                for hint in [
                    runtime.modelFamily,
                    stringValue(declaredControls?["model_family"]),
                    runtime.publicModelID,
                    stringValue(runtime.rawJSON["served_model_id"]),
                    stringValue(runtime.rawJSON["model_id"]),
                    runtime.forgeProvenance?.sourceRepo,
                    stringValue(provenance?["published_to_hf"]),
                    stringValue(runtime.rawJSON["base_trunk"]),
                ].compactMap({ $0 }) {
                    let family = modelFamilyFromHint(hint)
                    if family != "unknown" { return family }
                }
            }
            if let qwen4 = checkpointQwen4Family(
                in: readJSONObject(at: url.appendingPathComponent("config.json").path)
            ) {
                return qwen4
            }
            return nil
        }

        let config = readJSONObject(at: url.appendingPathComponent("config.json").path)
        // The qwen4-next architecture id is shared by Flash-Next and the
        // released Qwen 4 packs; the checkpoint's own model_type tells them
        // apart, so it is asked before the architecture id answers.
        let checkpointQwen4 = checkpointQwen4Family(in: config)
        if let runtime = MTPLXRuntimeMetadata.read(at: url.appendingPathComponent("mtplx_runtime.json").path) {
            if let archFamily = modelFamily(forArchitectureID: runtime.archId) {
                return archFamily == Qwen4Family.flashNext ? (checkpointQwen4 ?? archFamily) : archFamily
            }
        }

        guard let config else {
            return nil
        }
        if let checkpointQwen4 {
            return checkpointQwen4
        }
        if let archFamily = modelFamily(forArchitectureID: stringValue(config["arch_id"]) ?? stringValue(config["architecture_id"])) {
            return archFamily == Qwen4Family.flashNext ? (checkpointQwen4 ?? archFamily) : archFamily
        }
        if let mtpArch = (config["mtp"] as? [String: Any]).flatMap({ stringValue($0["arch_id"]) ?? stringValue($0["architecture_id"]) ?? stringValue($0["mtp_arch"]) }),
           let archFamily = modelFamily(forArchitectureID: mtpArch)
        {
            return archFamily == Qwen4Family.flashNext ? (checkpointQwen4 ?? archFamily) : archFamily
        }
        if let modelType = stringValue(config["model_type"]) {
            let family = modelFamilyFromHint(modelType)
            if family != "unknown" { return family }
        }
        if let architectures = config["architectures"] as? [String] {
            for architecture in architectures {
                let family = modelFamilyFromHint(architecture)
                if family != "unknown" { return family }
            }
        }
        return nil
    }

    private static func checkpointQwen4Family(in config: [String: Any]?) -> String? {
        guard let config else { return nil }
        let textConfig = config["text_config"] as? [String: Any]
        for raw in [
            stringValue(config["model_type"]),
            stringValue(textConfig?["model_type"]),
        ].compactMap({ $0 }) {
            if let family = Qwen4Family.family(forHint: raw) {
                return family
            }
        }
        for section in [config, textConfig].compactMap({ $0 }) {
            if let architectures = section["architectures"] as? [String] {
                for arch in architectures {
                    if let family = Qwen4Family.family(forHint: arch) {
                        return family
                    }
                }
            }
        }
        return nil
    }

    private static func modelFamily(forArchitectureID archID: String?) -> String? {
        guard let archID else { return nil }
        let normalized = archID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return nil }
        if normalized.contains("inkling2") || normalized.contains("inkling-2") || normalized.contains("inkling_2") {
            return "inkling2"
        }
        if normalized.contains("nemochonk") || normalized.contains("mistral-5-nano")
            || normalized.contains("mistral5-nano") || normalized.contains("mistral_large5")
            || normalized.contains("mistral-large5")
        {
            return "nemochonk"
        }
        if normalized.contains("laguna") { return "laguna" }
        if normalized.contains("gemma4") || normalized.contains("gemma-4") || normalized.contains("gemma_4") {
            return "gemma4"
        }
        if normalized.contains("deepseek") { return "deepseek" }
        if normalized.contains("glm") { return "glm" }
        if normalized == "step" || isStepFamilyHint(normalized) { return "step" }
        // The qwen4-next id is shared by Flash-Next and the released Qwen 4
        // packs. It reads as Flash-Next here, and the callers ask the
        // checkpoint's model_type to tell qwen4 and qwen4_moe apart.
        if normalized.contains("qwen4") { return Qwen4Family.flashNext }
        if normalized.contains("qwen3-next") || normalized.contains("qwen3_next") || normalized.contains("qwen3next")
            || normalized.contains("qwen3.6") || normalized.contains("qwen3_6")
            || normalized.contains("qwen3-6") || normalized.contains("qwen36")
        {
            return "qwen3_6"
        }
        if normalized.contains("qwen3.5") || normalized.contains("qwen3_5")
            || normalized.contains("qwen3-5") || normalized.contains("qwen35")
        {
            return "qwen3_5"
        }
        return nil
    }

    static func isBonsaiFamilyHint(_ text: String) -> Bool {
        ["bonsai-2-27b", "bonsai-3.8-27b", "bonsai-38-27b"].contains { text.contains($0) }
    }

    /// The MiMo V2.6 Qwen 9B catalog pack (repo and folder names, catalog
    /// and served ids) is Xiaomi's Qwen3.5-9B fine-tune, and none of its
    /// names carries a Qwen version token. "MiMo" names the publisher, not
    /// the architecture, so these resolve to qwen3_5 (engine twin:
    /// descriptors._MIMO_QWEN35_MARKERS).
    static func isMiMoQwen35FamilyHint(_ text: String) -> Bool {
        let dashed = text.lowercased().replacingOccurrences(of: "_", with: "-")
        return ["mimo-v2.6-qwen-9b", "mimo-v26-qwen-9b"].contains { dashed.contains($0) }
    }

    /// Memoized like the engine's lru_cached `_artifact_family_texts`: the
    /// effort picker asks on every render, and a miss resolves symlinks and
    /// reads mtplx_runtime.json.
    private static let bonsai2ModelCache = OSAllocatedUnfairLock<[String: Bool]>(
        initialState: [:]
    )

    public static func isBonsai2Model(_ model: String) -> Bool {
        if let cached = bonsai2ModelCache.withLock({ $0[model] }) {
            return cached
        }
        let resolved = resolveIsBonsai2Model(model)
        bonsai2ModelCache.withLock { cache in
            if cache.count > 512 { cache.removeAll() }
            cache[model] = resolved
        }
        return resolved
    }

    private static func resolveIsBonsai2Model(_ model: String) -> Bool {
        if isBonsaiFamilyHint(model.lowercased()) { return true }
        let path = URL(fileURLWithPath: NSString(string: model).expandingTildeInPath)
            .resolvingSymlinksInPath()
        if isBonsaiFamilyHint(path.path.lowercased()) { return true }
        guard let runtime = MTPLXRuntimeMetadata.read(
            at: path.appendingPathComponent("mtplx_runtime.json").path
        ) else { return false }
        return [runtime.publicModelID, runtime.forgeProvenance?.sourceRepo,
                stringValue(runtime.rawJSON["base_trunk"])]
            .compactMap { $0 }.contains { isBonsaiFamilyHint($0.lowercased()) }
    }

    private static func isStepFamilyHint(_ normalized: String) -> Bool {
        normalized.contains("step3")
            || normalized.contains("step-3")
            || normalized.contains("step_3")
            || normalized.contains("stepfun")
    }

    private static func modelFamilyFromHint(_ raw: String) -> String {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if normalized.contains("inkling2") || normalized.contains("inkling-2") || normalized.contains("inkling_2") {
            return "inkling2"
        }
        if normalized.contains("nemochonk") || normalized.contains("mistral-5-nano")
            || normalized.contains("mistral5-nano") || normalized.contains("mistral_large5")
            || normalized.contains("mistral-large5")
        {
            return "nemochonk"
        }
        if normalized.contains("laguna") { return "laguna" }
        if normalized.contains("gemma4") || normalized.contains("gemma-4") || normalized.contains("gemma_4") {
            return "gemma4"
        }
        if normalized.contains("deepseek") { return "deepseek" }
        if normalized.contains("glm") { return "glm" }
        // qwen4_exp / Flash-Next, qwen4_moe (`qwen4_moe`, `qwen4_moe_text`,
        // "Qwen4-35B") and qwen4 (`qwen4`, `qwen4_text`), in that order.
        if let qwen4 = Qwen4Family.family(forHint: normalized) {
            return qwen4
        }
        if isBonsaiFamilyHint(normalized) { return "qwen3_8" }
        if normalized.range(
            of: "qwen3[._-]?8(?![0-9]*b)",
            options: .regularExpression
        ) != nil {
            return "qwen3_8"
        }
        if isMiMoQwen35FamilyHint(normalized) { return "qwen3_5" }
        if normalized.contains("qwen3.5") || normalized.contains("qwen3_5")
            || normalized.contains("qwen3-5") || normalized.contains("qwen35")
        {
            return "qwen3_5"
        }
        if normalized.contains("qwen3.6") || normalized.contains("qwen3_6")
            || normalized.contains("qwen3-6") || normalized.contains("qwen36")
            || normalized.contains("qwen3_next") || normalized.contains("qwen3-next")
            || normalized.contains("qwen3next")
            || normalized == "qwen" || normalized.hasSuffix("/qwen")
        {
            return "qwen3_6"
        }
        if normalized == "step" || isStepFamilyHint(normalized) { return "step" }
        return "unknown"
    }

    static func readJSONObject(at path: String) -> [String: Any]? {
        SmallJSONMemo.object(at: path) { path in
            guard let data = FileManager.default.contents(atPath: path),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else {
                return nil
            }
            return json
        }
    }

    static func stringValue(_ value: Any?) -> String? {
        value as? String
    }

    public static func supportsTune(family: String) -> Bool {
        family == "qwen3_5" || family == "qwen3_6" || family == "qwen3_8"
    }

    public static func settingsFamiliesCompatible(stored: String, current: String) -> Bool {
        let storedFamily = stored.trimmingCharacters(in: .whitespacesAndNewlines)
        let currentFamily = current.trimmingCharacters(in: .whitespacesAndNewlines)
        if storedFamily.isEmpty || currentFamily.isEmpty { return false }
        if storedFamily == currentFamily { return true }
        if Qwen4Family.isReleased(storedFamily) && Qwen4Family.isReleased(currentFamily) {
            return true
        }
        return qwenDepthFamily(storedFamily) && qwenDepthFamily(currentFamily)
    }

    /// Canonical family tag stored in `MTPLXAppConfiguration.liveSettingsModelFamily`.
    /// Every recognized model family (including `"inkling2"`) owns its own live
    /// settings scope so picking or reloading within that family preserves
    /// reasoning, reasoning effort, and sampler preferences.
    public static func liveSettingsModelFamily(for model: String) -> String? {
        liveSettingsModelFamily(forFamily: modelFamily(for: model))
    }

    public static func liveSettingsModelFamily(forFamily family: String) -> String? {
        let trimmed = family.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != "unknown" else { return nil }
        return trimmed
    }

    private static func qwenDepthFamily(_ family: String) -> Bool {
        family == "qwen3_5" || family == "qwen3_6"
    }

    public static func supportsOnboardingTune(family: String) -> Bool {
        supportsTune(family: family) || family == "gemma4"
    }

    public static func maxContextWindow(for model: String) -> Int {
        maxContextWindow(for: model, family: modelFamily(for: model))
    }

    public static func maxContextWindow(for model: String, family: String) -> Int {
        declaredContextWindow(for: model) ?? maxContextWindow(forFamily: family)
    }

    /// The context window the checkpoint itself declares (tokens), or nil
    /// when no readable checkpoint config states one. Mirrors the server's
    /// `_resolve_context_window` (mtplx/server/openai.py): scans both
    /// `config.json` (top level and `text_config`) and `tokenizer_config.json`
    /// (`model_max_length`) with the same sanity bound (`0 < v <= 1_048_576`).
    /// Declared values replace the family table; they never raise a checkpoint
    /// past what its own files state.
    public static func declaredContextWindow(for model: String) -> Int? {
        let url = URL(fileURLWithPath: expand(model), isDirectory: true)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
              isDirectory.boolValue
        else {
            return nil
        }
        var candidates: [Int] = []
        if let tokenizerConfig = readJSONObject(
            at: url.appendingPathComponent("tokenizer_config.json").path
        ), let value = declaredContextInt(tokenizerConfig["model_max_length"]) {
            candidates.append(value)
        }
        if let config = readJSONObject(
            at: url.appendingPathComponent("config.json").path
        ) {
            for section in [config, config["text_config"] as? [String: Any] ?? [:]] {
                for key in [
                    "max_position_embeddings",
                    "model_max_length",
                    "max_sequence_length",
                    "seq_length",
                    "context_length",
                ] {
                    if let value = declaredContextInt(section[key]) {
                        candidates.append(value)
                    }
                }
            }
        }
        return candidates.max()
    }

    private static func declaredContextInt(_ raw: Any?) -> Int? {
        guard let number = raw as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID(),
              let value = raw as? Int,
              value > 0,
              value <= 1_048_576
        else {
            return nil
        }
        return value
    }

    public static func maxContextWindow(forFamily family: String) -> Int {
        switch family {
        case "inkling2", "nemochonk", "laguna", Qwen4Family.moe:
            return 1_048_576
        case Qwen4Family.dense, Qwen4Family.flashNext,
             "qwen3_5", "qwen3_6", "qwen3_8", "gemma4", "step", "glm", "deepseek":
            return 262_144
        default:
            return 262_144
        }
    }

    static func expand(_ path: String) -> String {
        if path == "~" || path.hasPrefix("~/") {
            let fallback = NSHomeDirectory()
            let home = getenv("HOME").map { String(cString: $0) } ?? fallback
            let normalizedHome = home.isEmpty ? fallback : home
            if path == "~" { return normalizedHome }
            return URL(fileURLWithPath: normalizedHome)
                .appendingPathComponent(String(path.dropFirst(2)))
                .path
        }
        return (path as NSString).expandingTildeInPath
    }

    private static func appendCustom(_ custom: MTPLXModelOption, to rows: inout [MTPLXModelOption]) {
        if let official = option(matching: custom.hfModelID) {
            // A chosen folder that carries a catalog model's folder name is
            // that model at a non-standard location (a nested org/repo
            // layout, an external drive). The catalog row learns the folder
            // as an install location so selecting the row launches it: a
            // second row would duplicate the model, and the row's HF id on
            // its own is not cached on this Mac.
            if custom.isLocalFolder {
                adoptLocalFolder(custom, into: official, rows: &rows)
            }
            return
        }
        guard !rows.contains(where: { existing in
            existing.matches(custom.hfModelID) || custom.matches(existing.hfModelID)
        }) else { return }
        rows.append(custom)
    }

    private static func adoptLocalFolder(
        _ folder: MTPLXModelOption,
        into official: MTPLXModelOption,
        rows: inout [MTPLXModelOption]
    ) {
        let index = rows.firstIndex { $0.id == official.id }
        var row = index.map { rows[$0] } ?? official
        for path in folder.localCandidates where !row.localCandidates.contains(path) {
            row.localCandidates.append(path)
        }
        if let index {
            rows[index] = row
        } else {
            rows.append(row)
        }
    }

    private static func normalized(_ value: String) -> String {
        value
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "\\", with: "/")
            .replacingOccurrences(of: "--", with: "/")
    }
}
