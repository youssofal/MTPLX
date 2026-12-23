import Foundation

// MARK: - ModelUpdateInfo
//
// One row of `mtplx models --check --json` - the model-pack counterpart of a
// Sparkle appcast item. The engine compares each cached pack's pull marker
// (exact commit sha recorded at download) against the published revision
// (models manifest on mtplx.com, Hugging Face API fallback) and reports a
// state per pack. Decoded verbatim from the CLI's JSON so the app never
// reimplements the freshness logic.
//
// The same row carries two more facts the app acts on: whether a required
// file is missing or the wrong size on disk (`repair-needed`), and whether
// the pack has an optional faster drafter it does not carry yet
// (`optional_drafter`). Both are answered by the engine; the app only
// offers the action.

public struct ModelUpdateInfo: Codable, Equatable, Sendable, Identifiable {
    public var id: String { path ?? repoID }

    public let repoID: String
    public let path: String?
    public let state: String
    public let localRevision: String?
    public let remoteRevision: String?
    public let source: String?
    public let note: String?
    public let minEngineVersion: String?
    public let updateBytes: Int64?
    public let changedFiles: [String]?
    public let root: String?
    public let rootIndex: Int?
    public let isPrimary: Bool?
    /// Required files that are not on disk (`repair-needed`).
    public let missingFiles: [String]?
    /// Required files whose size differs from the published one.
    public let wrongSizeFiles: [String]?
    /// The optional faster drafter of this pack's family, or nil when the
    /// family has none. A `var` so a finished install shows at once, before
    /// the next check confirms it.
    public var optionalDrafter: OptionalDrafterInfo?

    public var isUpdateAvailable: Bool { state == "update-available" }
    public var requiresEngineUpdate: Bool { state == "engine-update-required" }
    /// A required file is missing or the wrong size. The pack is repaired by
    /// the same delta download an update uses: only those files are fetched.
    public var isRepairNeeded: Bool { state == "repair-needed" }
    public var canUpdateInPlace: Bool { isPrimary != false }
    /// A faster drafter is published for this pack, installed or not. S-Mode
    /// is offered on it, and the launch reads the same answer: Settings and
    /// the command line once disagreed, and a saved S-Mode started Default.
    public var offersOptionalDrafter: Bool { optionalDrafter?.available == true }
    /// The faster drafter is published and this pack does not carry it.
    public var isDrafterInstallable: Bool {
        guard let optionalDrafter else { return false }
        return optionalDrafter.available && !optionalDrafter.installed
    }

    /// "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed" -> the pack name.
    public var shortName: String {
        repoID.split(separator: "/").last.map(String.init) ?? repoID
    }

    /// The files a repair fetches: the missing ones, then the resized ones.
    public var repairFiles: [String] {
        let listed = (missingFiles ?? []) + (wrongSizeFiles ?? [])
        return listed.isEmpty ? (changedFiles ?? []) : listed
    }

    enum CodingKeys: String, CodingKey {
        case repoID = "repo_id"
        case path
        case state
        case localRevision = "local_revision"
        case remoteRevision = "remote_revision"
        case source
        case note
        case minEngineVersion = "min_engine_version"
        case updateBytes = "update_bytes"
        case changedFiles = "changed_files"
        case root
        case rootIndex = "root_index"
        case isPrimary = "is_primary"
        case missingFiles = "missing_files"
        case wrongSizeFiles = "wrong_size_files"
        case optionalDrafter = "optional_drafter"
    }

    public init(
        repoID: String,
        path: String? = nil,
        state: String,
        localRevision: String? = nil,
        remoteRevision: String? = nil,
        source: String? = nil,
        note: String? = nil,
        minEngineVersion: String? = nil,
        updateBytes: Int64? = nil,
        changedFiles: [String]? = nil,
        root: String? = nil,
        rootIndex: Int? = nil,
        isPrimary: Bool? = nil,
        missingFiles: [String]? = nil,
        wrongSizeFiles: [String]? = nil,
        optionalDrafter: OptionalDrafterInfo? = nil
    ) {
        self.repoID = repoID
        self.path = path
        self.state = state
        self.localRevision = localRevision
        self.remoteRevision = remoteRevision
        self.source = source
        self.note = note
        self.minEngineVersion = minEngineVersion
        self.updateBytes = updateBytes
        self.changedFiles = changedFiles
        self.root = root
        self.rootIndex = rootIndex
        self.isPrimary = isPrimary
        self.missingFiles = missingFiles
        self.wrongSizeFiles = wrongSizeFiles
        self.optionalDrafter = optionalDrafter
    }
}

// MARK: - OptionalDrafterInfo
//
// `optional_drafter` of a check row: a separate, smaller download, the
// pack's block drafter. On Qwen 4 35B-A3B and Inkling 2 Mini, Default mode
// drafts with it where the Mac qualifies (`defaultInLossless`), and
// `mtplx pull` fetches it with the pack; on other packs it serves S-Mode
// alone. A pack without one is complete and drafts with its own MTP head.
// Installing it fetches the drafter alone into the pack's folder; the
// model's own weights are never downloaded again.

public struct OptionalDrafterInfo: Codable, Equatable, Sendable {
    /// A drafter is published for this family.
    public let available: Bool
    /// This pack can already use it (in its folder, or in the shared cache).
    public var installed: Bool
    /// `dflash2` or `block_drafter`.
    public let kind: String?
    public let repoID: String?
    /// Size of the download, when the engine knows it.
    public let approxBytes: Int64?
    /// Relative subdirectory inside the pack where the drafter lands
    /// (`block_drafter` or `drafter`).
    public let targetSubdir: String?
    /// The folder inside the pack the drafter is written to.
    public let targetPath: String?
    /// The drafter folder holds a config and no weights: an interrupted
    /// install. Installing again finishes it.
    public let configOnly: Bool
    /// The engine drafts with it in Default mode on this Mac
    /// (`default_in_lossless`).
    public let defaultInLossless: Bool
    /// The engine drafts with it in S-Mode on this Mac (`default_in_s_mode`).
    /// True for an engine that does not say.
    public let defaultInSMode: Bool

    enum CodingKeys: String, CodingKey {
        case available
        case installed
        case kind
        case repoID = "repo_id"
        case approxBytes = "approx_bytes"
        case targetSubdir = "target_subdir"
        case targetPath = "target_path"
        case configOnly = "config_only"
        case defaultInLossless = "default_in_lossless"
        case defaultInSMode = "default_in_s_mode"
    }

    public init(
        available: Bool,
        installed: Bool,
        kind: String? = nil,
        repoID: String? = nil,
        approxBytes: Int64? = nil,
        targetSubdir: String? = nil,
        targetPath: String? = nil,
        configOnly: Bool = false,
        defaultInLossless: Bool = false,
        defaultInSMode: Bool = true
    ) {
        self.available = available
        self.installed = installed
        self.kind = kind
        self.repoID = repoID
        self.approxBytes = approxBytes
        self.targetSubdir = targetSubdir
        self.targetPath = targetPath
        self.configOnly = configOnly
        self.defaultInLossless = defaultInLossless
        self.defaultInSMode = defaultInSMode
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        available = try container.decodeIfPresent(Bool.self, forKey: .available) ?? false
        installed = try container.decodeIfPresent(Bool.self, forKey: .installed) ?? false
        kind = try container.decodeIfPresent(String.self, forKey: .kind)
        repoID = try container.decodeIfPresent(String.self, forKey: .repoID)
        approxBytes = try container.decodeIfPresent(Int64.self, forKey: .approxBytes)
        targetSubdir = try container.decodeIfPresent(String.self, forKey: .targetSubdir)
        targetPath = try container.decodeIfPresent(String.self, forKey: .targetPath)
        configOnly = try container.decodeIfPresent(Bool.self, forKey: .configOnly) ?? false
        defaultInLossless = try container.decodeIfPresent(Bool.self, forKey: .defaultInLossless) ?? false
        defaultInSMode = try container.decodeIfPresent(Bool.self, forKey: .defaultInSMode) ?? true
    }
}

// MARK: - ModelPackTransfer
//
// A delta download into a pack that is already installed. All three kinds
// fetch only what differs and leave the rest of the pack alone.

public enum ModelPackTransferKind: String, Equatable, Sendable {
    /// A newer published revision.
    case update
    /// Required files that are missing or the wrong size.
    case repair
    /// The optional faster drafter.
    case drafter
}

public struct ModelPackTransfer: Equatable, Sendable {
    /// `ModelUpdateInfo.id` of the pack.
    public let packID: String
    public let kind: ModelPackTransferKind
    /// Nil while it runs. Once it stopped without finishing: why, in words
    /// for the user. The CLI retries on its own first, so this is only
    /// ever set after those retries were spent.
    public var failure: String?
    /// Stop was pressed and the CLI has not exited yet. It still holds the
    /// pack's staging folder, so the transfer stays the running one, and
    /// nothing else can start, until it is gone.
    public var isStopping = false

    public var isRunning: Bool { failure == nil }

    public init(packID: String, kind: ModelPackTransferKind, failure: String? = nil) {
        self.packID = packID
        self.kind = kind
        self.failure = failure
    }
}

// MARK: - FasterDrafterState
//
// What a pack's optional faster drafter asks of the user right now, worked
// out from the engine's check row and the store's transfer note. The model
// menu and Settings > Model both draw from this one value, so the two can
// never disagree about whether there is something to download.

public enum FasterDrafterState: Equatable, Sendable {
    /// Published, and this pack does not carry it. `size` is the download.
    case available(size: String?)
    /// The download is running; `status` is its progress line.
    case installing(status: String)
    /// Stop was pressed and the download is still ending. There is nothing
    /// to press until it has.
    case stopping
    /// The download stopped after the CLI's own retries. Trying again
    /// resumes from the bytes on disk.
    case failed(reason: String)
    /// In place. The engine drafts with it from the next start.
    case installed
    /// Published, but the pack sits in a folder the app only reads.
    /// `command` adds it from Terminal.
    case readOnly(command: String)

    /// Nil for a pack whose family has no optional drafter: nothing to say.
    /// When `drafterCorrupt` is true, a locally failing drafter is never shown
    /// as installed even if cached update metadata still carries `installed = true`.
    public static func resolve(
        check: ModelUpdateInfo,
        transfer: ModelPackTransfer?,
        status: String?,
        drafterCorrupt: Bool = false
    ) -> FasterDrafterState? {
        guard let drafter = check.optionalDrafter, drafter.available else { return nil }
        if let transfer, transfer.packID == check.id, transfer.kind == .drafter {
            if let failure = transfer.failure { return .failed(reason: failure) }
            if transfer.isStopping { return .stopping }
            return .installing(status: status ?? tr("Preparing…"))
        }
        // The model's own draft heads are faster here in every mode: a
        // "faster drafter" would be a slower one.
        guard drafter.defaultInLossless || drafter.defaultInSMode else { return nil }
        if drafter.installed && !drafterCorrupt { return .installed }
        guard let path = check.path else { return nil }
        guard check.canUpdateInPlace else {
            return .readOnly(command: "mtplx models --install-drafter " + shellQuoted(path))
        }
        return .available(size: drafter.approxBytes.flatMap(sizeText))
    }

    /// The button's words. One name on every surface.
    public static var actionTitle: String { tr("Download faster drafter") }

    /// Why the download is small and safe, for the tooltip and the caption.
    public static func reassurance(size: String?) -> String {
        if let size {
            return tr("Downloads only the drafter (%@). The model itself is not downloaded again.", size)
        }
        return tr("Downloads only the drafter. The model itself is not downloaded again.")
    }

    private static func sizeText(_ bytes: Int64) -> String? {
        guard bytes > 0 else { return nil }
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        return formatter.string(fromByteCount: bytes)
    }

    private static func shellQuoted(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\"'\"'") + "'"
    }
}

extension Array where Element == ModelUpdateInfo {
    /// The check row for one model. A model that is a folder on disk has
    /// the row of that exact folder or none: the row is where an update, a
    /// repair or a drafter is written, and another copy of the same repo
    /// is a folder the user did not pick. Only a model known by its repo
    /// alone takes the pack of that repo (the writable copy first). Plain
    /// string comparisons, so a view may call it while it draws; both
    /// sides carry the resolved folder (`ModelLibrary.canonicalURL` here,
    /// the engine's resolved library roots there).
    /// The check row of `model`, a pack folder or a repo id, matched the way
    /// `checkRow(installedPath:repoID:)` matches.
    ///
    /// A folder never asks the catalog for its repo: its row is found by
    /// path alone, and the catalog walk compares every option's names. The
    /// window shell asks this on every change of the backend store, many
    /// times a second while a model writes.
    public func checkRow(forModel model: String) -> ModelUpdateInfo? {
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("/") || trimmed.hasPrefix("~") || trimmed.hasPrefix("file://") {
            return checkRow(installedPath: ModelLibrary.canonicalURL(for: trimmed).path, repoID: trimmed)
        }
        return checkRow(
            installedPath: nil,
            repoID: MTPLXModelOption.option(matching: model)?.hfModelID ?? model
        )
    }

    public func checkRow(installedPath: String?, repoID: String) -> ModelUpdateInfo? {
        if let installedPath {
            return first { $0.path == installedPath }
        }
        let sameRepo = filter { $0.repoID.caseInsensitiveCompare(repoID) == .orderedSame }
        return sameRepo.first(where: \.canUpdateInPlace) ?? sameRepo.first
    }
}

public struct ModelUpdateCheckPayload: Codable, Equatable, Sendable {
    public let cacheDir: String?
    public let engineVersion: String?
    public let updatesAvailable: Int?
    public let models: [ModelUpdateInfo]

    enum CodingKeys: String, CodingKey {
        case cacheDir = "cache_dir"
        case engineVersion = "engine_version"
        case updatesAvailable = "updates_available"
        case models
    }
}
