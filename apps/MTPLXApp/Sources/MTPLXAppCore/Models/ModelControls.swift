import Foundation

// MARK: - Model controls
//
// The launch choices on Settings > Model. Two of them sit at the top of the
// page for everyone (`Default | S-Mode`, Overdrive) with the N-Gram Table
// beside them on the models that have one. The rest are overrides under
// Advanced Settings: they reach `mtplx serve` only while the page is in
// Advanced mode, so a Simple launch is the engine's own defaults and
// nothing else.
//
// Each type owns its stored spelling, its `mtplx serve` spelling and its
// label, so the Settings page, the saved file and the argv cannot drift.

/// Whether the Advanced Settings overrides apply (`model_controls_mode`).
public enum MTPLXModelControlsMode: String, CaseIterable, Codable, Sendable {
    /// The engine's defaults. Stored overrides are kept but not sent.
    case simple
    /// The overrides under Advanced Settings are sent at launch.
    case advanced

    public static func normalized(_ raw: String?) -> MTPLXModelControlsMode {
        MTPLXModelControlsMode(rawValue: ModelControlText.folded(raw)) ?? .simple
    }
}

/// How the engine drafts ahead of the model (`mtplx serve --speculation`).
public enum MTPLXSpeculationMode: String, CaseIterable, Codable, Sendable {
    /// The engine's choice. In Default mode that is DFlash2, the block
    /// drafter, on Qwen 4 35B-A3B and Inkling 2 Mini (M5 or newer, 48 GB or
    /// more, drafter installed), and native MTP everywhere else.
    case auto
    /// The model's own multi-token head, wherever the engine would pick
    /// the block drafter (`--speculation mtp`).
    case mtp
    /// The block drafter. Exact in Default mode: the model verifies every
    /// drafted token.
    case blockDrafter = "block-drafter"
    /// One token at a time, no drafting.
    case off

    public var title: String {
        switch self {
        case .auto: return tr("Auto")
        case .mtp: return tr("Native MTP")
        case .blockDrafter: return tr("Block Drafter")
        case .off: return tr("Off")
        }
    }

    public var help: String {
        switch self {
        case .auto: return tr("The engine picks. In Default mode, Qwen 4 35B-A3B and Inkling 2 Mini draft with DFlash2, the block drafter, on an M5 or newer Mac with 48 GB or more. Everything else drafts with the model's own MTP head.")
        case .mtp: return tr("Always drafts with the model's own MTP head, even where DFlash2 is the default. Exact.")
        case .blockDrafter: return tr("Drafts whole blocks with a separate drafter. In Default mode every token is still verified against the model's weights.")
        case .off: return tr("No drafting. One token at a time, the slowest and simplest path.")
        }
    }

    public static func normalized(_ raw: String?) -> MTPLXSpeculationMode {
        MTPLXSpeculationMode(rawValue: ModelControlText.folded(raw).replacingOccurrences(of: "_", with: "-"))
            ?? .auto
    }

    public var cliArguments: [String] {
        self == .auto ? [] : ["--speculation", rawValue]
    }
}

/// The width attention verification runs at (`mtplx serve --attention-quant`).
public enum MTPLXAttentionQuant: String, CaseIterable, Codable, Sendable {
    /// The engine's choice: exact on Default.
    case auto
    case exact
    case hcQ8 = "hc-q8"
    case hcQ4 = "hc-q4"

    public var title: String {
        switch self {
        case .auto: return tr("Auto")
        case .exact: return tr("Exact")
        case .hcQ8: return "HC-Q8"
        case .hcQ4: return "HC-Q4"
        }
    }

    public var help: String {
        switch self {
        case .auto: return tr("The engine picks. Default mode verifies attention exactly.")
        case .exact: return tr("Full-width attention verification. Exact.")
        case .hcQ8: return tr("8-bit attention verification. Faster, with small numerical differences.")
        case .hcQ4: return tr("4-bit attention verification. Fastest, with larger numerical differences.")
        }
    }

    /// False for the two widths that change output.
    public var isExact: Bool { self == .auto || self == .exact }

    public static func normalized(_ raw: String?) -> MTPLXAttentionQuant {
        MTPLXAttentionQuant(rawValue: ModelControlText.folded(raw).replacingOccurrences(of: "_", with: "-"))
            ?? .auto
    }

    public var cliArguments: [String] {
        self == .auto ? [] : ["--attention-quant", rawValue]
    }

    /// Only the Qwen 4 generation has this choice.
    public static func isOffered(forFamily family: String) -> Bool {
        Qwen4Family.isQwen4Generation(family)
    }
}

/// Where the n-gram table lives while the model serves
/// (`mtplx serve --ngram-table`).
public enum MTPLXNgramTableMode: String, CaseIterable, Codable, Sendable {
    /// RAM where this Mac has room, storage where it does not.
    case auto
    /// Pinned in memory.
    case gpu
    /// Streamed from the SSD.
    case ssd

    public var title: String {
        switch self {
        case .auto: return tr("Auto")
        case .gpu: return tr("RAM")
        case .ssd: return tr("Storage")
        }
    }

    public static func normalized(_ raw: String?) -> MTPLXNgramTableMode {
        switch ModelControlText.folded(raw) {
        case "auto": return .auto
        case "gpu", "ram", "memory": return .gpu
        case "ssd", "storage", "disk": return .ssd
        default: return .ssd
        }
    }

    /// Storage (`ssd`) is the engine's own default and sends no flag, so an
    /// untouched control launches exactly like `mtplx serve` without wiring
    /// ~12 GB of RAM.
    public var cliArguments: [String] {
        self == .ssd ? [] : ["--ngram-table", rawValue]
    }

    /// Qwen4-35B-A3B (12.8 GB) and Qwen3.8-Flash-Next (32 GB): the families
    /// whose packs ship an n-gram table that users can stream from SSD or pin
    /// in RAM on large-memory Macs. Every other model keeps the engine's own.
    public static func isOffered(forFamily family: String) -> Bool {
        family == Qwen4Family.moe || family == Qwen4Family.flashNext
    }
}

/// How much of the n-gram table is read ahead at load
/// (`mtplx serve --ngram-prewarm`).
public enum MTPLXNgramPrewarm: String, CaseIterable, Codable, Sendable {
    case auto
    case all
    case off

    public var title: String {
        switch self {
        case .auto: return tr("Auto")
        case .all: return tr("All")
        case .off: return tr("Off")
        }
    }

    public static func normalized(_ raw: String?) -> MTPLXNgramPrewarm {
        MTPLXNgramPrewarm(rawValue: ModelControlText.folded(raw)) ?? .auto
    }

    /// The families whose packs ship an n-gram table to read ahead.
    public static func isOffered(forFamily family: String) -> Bool {
        family == Qwen4Family.moe || family == Qwen4Family.flashNext
    }

    public var cliArguments: [String] {
        self == .auto ? [] : ["--ngram-prewarm", rawValue]
    }
}

/// The KV cache widths `mtplx serve --kv-quant` accepts.
public enum MTPLXKVQuant {
    public static let modes = ["off", "q8", "q4"]

    public static func normalized(_ raw: String?) -> String {
        switch ModelControlText.folded(raw).replacingOccurrences(of: "-", with: "_") {
        case "q8", "q8_0", "int8": return "q8"
        case "q4", "q4_0", "int4": return "q4"
        default: return "off"
        }
    }

    /// The qwen3_next attention layout shared by 3.5, 3.6 and 3.8; the
    /// server's policy declares q8 and q4 for these three and no others.
    public static func isOffered(forFamily family: String) -> Bool {
        family == "qwen3_5" || family == "qwen3_6" || family == "qwen3_8"
    }
}

/// The draft depths a launch may pin for a family.
public enum MTPLXDraftDepth {
    /// Nil where the model drafts nothing or owns its own depth.
    public static func range(forFamily family: String) -> ClosedRange<Int>? {
        switch family {
        case "gemma4": return 2...8
        case "laguna", "unknown", "glm", "deepseek": return nil
        default: return 1...3
        }
    }

    /// `raw` when the family accepts it, else nil.
    public static func validated(_ raw: Int?, family: String) -> Int? {
        guard let raw, let range = range(forFamily: family), range.contains(raw) else { return nil }
        return raw
    }
}

/// What the n-gram table costs in memory for one pack, so the control can
/// say what each choice means on this Mac.
public struct NgramTableMemoryHint: Equatable, Sendable {
    /// The table's own size. The Qwen4-35B-A3B v5 packs ship a 12.80 GB table;
    /// Qwen3.8-Flash-Next packs ship a 32.00 GB table.
    public static let tableGigabytes = 12.80
    public static let flashNextTableGigabytes = 32.00

    /// Declared n-gram table size in decimal GB for `family`.
    public static func tableGigabytes(forFamily family: String) -> Double {
        family == Qwen4Family.flashNext ? flashNextTableGigabytes : tableGigabytes
    }

    /// Memory in use with the table streamed from storage, in whole GB.
    public let streamedGigabytes: Int
    /// Memory in use with the table pinned in RAM, in whole GB.
    public let pinnedGigabytes: Int
    /// This Mac's unified memory, in whole GB.
    public let macGigabytes: Int
    private let pinnedFitsInWorkingSet: Bool

    /// Mirrors `ple_gpu_resident.gpu_ple_admission_decision` and
    /// `model_catalog.recommended_ngram_table_mode`: pack weights plus n-gram
    /// table and scaled runtime headroom (8 to 16 GiB) must fit inside the
    /// 75% Metal working set.
    public static func pinnedFits(packBytes: Int64, macBytes: Int64) -> Bool {
        guard packBytes > 0, macBytes > 0 else { return false }
        let gib = 1_073_741_824.0
        let totalGiB = Double(macBytes) / gib
        let workingSetGiB = totalGiB * 0.75
        let headroomGiB = min(16.0, max(8.0, totalGiB / 8.0))
        let packGiB = Double(packBytes) / gib
        return (packGiB + headroomGiB) <= workingSetGiB
    }

    /// Nil for a pack whose size the catalog does not know.
    public init?(
        packBytes: Int64,
        macBytes: Int64,
        tableGigabytes: Double = NgramTableMemoryHint.tableGigabytes
    ) {
        guard packBytes > 0, macBytes > 0, tableGigabytes > 0 else { return nil }
        let packGigabytes = Double(packBytes) / 1_000_000_000
        guard packGigabytes > tableGigabytes else { return nil }
        pinnedGigabytes = Int(packGigabytes.rounded(.up))
        streamedGigabytes = Int((packGigabytes - tableGigabytes).rounded(.up))
        macGigabytes = Int((Double(macBytes) / 1_073_741_824).rounded())
        pinnedFitsInWorkingSet = Self.pinnedFits(packBytes: packBytes, macBytes: macBytes)
    }

    /// The pinned table plus runtime headroom exceeds the 75% Metal working set.
    public var pinnedIsTight: Bool {
        !pinnedFitsInWorkingSet
    }
}

enum ModelControlText {
    static func folded(_ raw: String?) -> String {
        (raw ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }
}
