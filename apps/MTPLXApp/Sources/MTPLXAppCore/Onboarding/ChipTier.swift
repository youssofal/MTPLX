import Foundation

// MARK: - ChipTier
//
// Coarse classification of the user's Mac for onboarding decisions:
// which model variant to recommend and which memory ceilings to enforce.
// Deliberately matches the daemon's own M-series
// generation bucket in `mtplx/default_models.py` so the auto-routing
// stays consistent between the daemon's `select_default_model` and
// the Swift app's first-launch picker.
//
// Generation buckets (verified against daemon):
//   - M1, M2 (incl. Pro/Max/Ultra) → `.legacyApple` → FP16 variant
//   - M3 and every later generation (M4, M5, M6, incl. Pro/Max/Ultra)
//     → `.modernApple` → Q4 variant. A chip newer than this build knows
//     takes the newest path, as the daemon's
//     `classify_apple_silicon_generation` does.
//   - Intel x86 → `.intel` (unsupported but not blocked)
//   - anything we can't classify → `.unknown` (treat as modernApple)

public enum ChipTier: String, Codable, Equatable, Sendable {
    /// Apple Silicon M1/M2 families and their Pro/Max/Ultra variants.
    /// These chips' MLX kernels handle FP16 floats more predictably
    /// than the Q4 trunk path on the same model - the daemon's
    /// `select_default_model` routes them to the FP16 artifact.
    case legacyApple = "legacy_apple"

    /// Apple Silicon M3 and later (M4, M5, M6) families and their
    /// Pro/Max/Ultra variants. Default routing target - Q4 trunk + Q4 MTP
    /// sidecar is the proven fast path on these.
    case modernApple = "modern_apple"

    /// Intel Mac. The daemon technically still loads MLX-CPU but
    /// performance is degraded enough that no model is "recommended" -
    /// the picker still lets the user try, but every card shows a
    /// `tightFit` verdict at best.
    case intel = "intel"

    /// We couldn't detect the chip family at all. Treated identically
    /// to `.modernApple` for recommendations but rendered as a more
    /// hedged tier label on the scan screen.
    case unknown
}

// MARK: - DetectedHardware
//
// Snapshot of what we know about the user's Mac at the moment of the
// hardware scan. All fields are nullable except the two that are
// reliably present from `ProcessInfo` even when the daemon CLI is
// missing - chip name (via sysctl) and unified memory bytes. The
// optional GPU / CPU / model-identifier fields are populated only when
// `mtplx hardware inspect --json` succeeds; the sysctl fallback path
// fills the minimum needed for tier classification and feasibility
// gating.

public struct DetectedHardware: Equatable, Sendable {
    public var chipName: String
    public var appleSiliconGeneration: String?
    public var modelIdentifier: String?
    public var unifiedMemoryBytes: Int64
    public var gpuCoreCount: Int?
    public var cpuCoreCount: Int?
    /// The checkpoint architectures the Metal engine (V3) serves on this Mac:
    /// the `model_type` of a pack's config.json that its sites key on
    /// (`native_engine.serves` of `mtplx hardware inspect`, from the checks
    /// the engine makes before it serves); empty when it serves none or the
    /// CLI was not reached.
    public var nativeEngineArchitectures: [String]
    public var nativeEngineDenseShapes: [[Int]]
    /// True only when the native Metal engine loaded, passed its API/symbol
    /// checks, and is actively serving (not switched off or in shadow mode).
    public var nativeEngineActive: Bool

    public init(
        chipName: String,
        appleSiliconGeneration: String? = nil,
        modelIdentifier: String? = nil,
        unifiedMemoryBytes: Int64,
        gpuCoreCount: Int? = nil,
        cpuCoreCount: Int? = nil,
        nativeEngineArchitectures: [String] = [],
        nativeEngineDenseShapes: [[Int]] = [],
        nativeEngineActive: Bool? = nil
    ) {
        self.chipName = chipName
        self.appleSiliconGeneration = appleSiliconGeneration
        self.modelIdentifier = modelIdentifier
        self.unifiedMemoryBytes = unifiedMemoryBytes
        self.gpuCoreCount = gpuCoreCount
        self.cpuCoreCount = cpuCoreCount
        self.nativeEngineArchitectures = nativeEngineArchitectures
        self.nativeEngineDenseShapes = nativeEngineDenseShapes
        self.nativeEngineActive = nativeEngineActive ?? !nativeEngineArchitectures.isEmpty
    }

    /// Whether the Metal engine serves `option` on this Mac: the V3 badge.
    /// Gated on `nativeEngineActive` so an unavailable or disabled engine
    /// never displays a V3 badge. Compared by the checkpoint's architecture,
    /// the key the engine's sites use: a family name (`qwen3_6`) or a backend
    /// id (`qwen3_next`) is shared by dense and mixture-of-experts packs alike.
    public func nativeEngineServes(_ option: MTPLXModelOption) -> Bool {
        nativeEngineActive && nativeEngineServes(NativeEngineClaim(option))
    }

    public func nativeEngineServes(_ claim: NativeEngineClaim) -> Bool {
        guard nativeEngineActive else { return false }
        guard let architecture = claim.architecture else { return false }
        if architecture == "qwen3_5" {
            guard let shape = claim.denseShape else { return false }
            return nativeEngineArchitectures.contains(architecture) && nativeEngineDenseShapes.contains(shape)
        }
        return nativeEngineArchitectures.contains(architecture)
    }

    /// Bucket the chip into the tier the onboarding model picker uses.
    /// Mirrors the daemon's `_LEGACY_APPLE_FP16_GENERATIONS` /
    /// `_NEWER_APPLE_SPEED_GENERATIONS` sets exactly.
    public var tier: ChipTier {
        if let gen = appleSiliconGeneration?.lowercased() {
            // `mtplx hardware inspect` reports Intel Macs as the literal
            // generation string "intel" (classify_apple_silicon_generation,
            // mtplx/hardware.py). Without this case they landed in
            // `.unknown` - treated as modernApple - and were recommended
            // Q4 models the tier gating exists to warn about.
            if gen == "intel" { return .intel }
            if let number = Self.generationNumber(in: gen) {
                return Self.tier(forGeneration: number)
            }
            return .unknown
        }
        let lower = chipName.lowercased()
        if lower.contains("intel") { return .intel }
        if let number = Self.generationNumber(in: lower) {
            return Self.tier(forGeneration: number)
        }
        return .unknown
    }

    /// The M-series generation named in `text` ("m6", "Apple M6 Max"): 6.
    /// Nil when it names none.
    public static func generationNumber(in text: String) -> Int? {
        guard let match = text.lowercased().range(of: #"\bm[1-9][0-9]?\b"#, options: .regularExpression)
        else { return nil }
        return Int(text.lowercased()[match].dropFirst())
    }

    /// M1 and M2 take the FP16 packs; M3 and every later generation take
    /// the BF16 packs.
    static func tier(forGeneration number: Int) -> ChipTier {
        number <= 2 ? .legacyApple : .modernApple
    }

    /// Human-friendly tier label for non-onboarding surfaces that need
    /// a neutral chip bucket. The onboarding hardware reveal shows the
    /// chip and specs directly instead of a slogan.
    public var tierDisplayName: String {
        switch tier {
        case .legacyApple: return "Apple Silicon"
        case .modernApple: return "Apple Silicon"
        case .intel: return "Intel Mac"
        case .unknown: return "Apple Silicon"
        }
    }

    public var unifiedMemoryGiB: Double {
        Double(unifiedMemoryBytes) / 1_073_741_824.0
    }
}

/// What the V3 badge needs to know about a pack. It comes from the pack's
/// `config.json`, so it is read once when the model list is prepared and
/// never while a row is drawn.
public struct NativeEngineClaim: Equatable, Sendable {
    let architecture: String?
    let denseShape: [Int]?

    public init(_ option: MTPLXModelOption) {
        architecture = option.checkpointArchitecture
        denseShape = architecture == "qwen3_5" ? option.denseVerifyShape : nil
    }
}
