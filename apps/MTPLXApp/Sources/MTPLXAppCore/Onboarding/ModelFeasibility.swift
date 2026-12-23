import Foundation

// MARK: - ModelFeasibility
//
// Pure function that decides whether a curated model is a safe pick
// for the detected hardware. Drives the model-pick step's per-card
// badge (Recommended / Tight fit / Insufficient memory / Insufficient
// disk) and the green-amber-red border treatment.
//
// We do this on the Swift side rather than trusting the daemon's
// doctor command because doctor's RAM check is hardcoded to the
// Speed model size (`mtplx/diagnostics.py:29`, `DEFAULT_SPEED_MODEL_SIZE_BYTES`)
// and has no per-variant logic - so on a 24 GB M2 Air it would
// happily let the user select Quality (~28 GiB peak) which would
// OOM at first prompt.
//
// Rules:
//   1. Memory:  the model's least resident memory is
//      `model.effectiveResidentMemoryGiB`: its measured peak with the
//      n-gram table streamed from SSD when it carries one, else its peak.
//      Below it: insufficientMemory. Between it and 1.5x: tightFit.
//      Above: recommended (modulo disk). The recommendation filter reads
//      the same figure, so no offered card is ever a disabled card.
//      A pack with `streamedMemoryGiB` runs on the Macs in that range with
//      part of its experts on the SSD: streamsFromSSD. Below the range the
//      engine refuses it before loading.
//   2. Disk:    needed = bytes still to download + 5 GiB, the rule
//      `mtplx pull` enforces (`hf_loader._require_download_disk_headroom`).
//      The app downloads through `mtplx pull`, which writes each file as
//      `.incomplete` beside its final name and renames it in place, so no
//      second copy needs room. Below: insufficientDisk.
//   3. Intel:   every model returns insufficientMemory regardless -
//      MTPLX has no first-class Intel support. The user can still
//      proceed via the Other path with a smaller model.
//
// Returns a single, exhaustive verdict so the UI never has to combine
// multiple flags.
//
// SYNC PAIR: mtplx/model_catalog.py (MEMORY_SAFETY_FACTOR,
// DOWNLOAD_HEADROOM_GIB, evaluate_feasibility) mirrors these rules for the
// CLI. Update both sides together.

public enum ModelFeasibilityVerdict: Equatable, Sendable {
    /// Safe to download and run at the daemon's defaults.
    case recommended
    /// Will run but with little headroom for KV growth at long
    /// contexts; the model card shows an amber border + warning.
    case tightFit
    /// Runs with part of the model on the SSD: the same answers, at about
    /// this share of the speed it has with all of it in memory.
    case streamsFromSSD(speedPercent: Int)
    /// Not enough unified memory to load the model safely. Card is
    /// disabled with the required RAM in the message.
    case insufficientMemory(needsGiB: Double)
    /// Not enough free disk to download the weights. Card is disabled
    /// with the required free space in the message.
    case insufficientDisk(needsGiB: Double)
}

public struct ModelFeasibility: Sendable {
    /// `effectiveResidentMemoryGiB * memorySafetyFactor` is the floor for
    /// `.recommended`. At or above the resident figure but below this floor
    /// is `.tightFit`.
    public static let memorySafetyFactor: Double = 1.5
    /// Free space `mtplx pull` keeps beyond the bytes it still has to fetch.
    public static let downloadHeadroomGiB: Double = 5

    /// Free GiB a download of `sizeBytes` needs when `downloadedBytes` of it
    /// already sit in the model folder; 0 when the size is unknown.
    public static func requiredFreeDiskGiB(sizeBytes: Int64, downloadedBytes: Int64 = 0) -> Double {
        guard sizeBytes > 0 else { return 0 }
        return Double(max(0, sizeBytes - downloadedBytes)) / 1_073_741_824.0 + downloadHeadroomGiB
    }

    public init() {}

    /// The two memory figures a model card may quote: the least the model
    /// loads in (below it the card is disabled), and what leaves room for
    /// long conversations (below it the fit is tight). Two numbers, never
    /// one called "at least": a card that asked for the comfortable figure
    /// as a minimum contradicted the Mac next door that ran the same pack.
    public static func memoryRequirementGiB(
        for model: MTPLXModelOption
    ) -> (minimum: Double, comfortable: Double) {
        if let streamed = model.streamedMemoryGiB {
            return (streamed.lowerBound, streamed.upperBound)
        }
        return (model.effectiveResidentMemoryGiB, model.effectiveResidentMemoryGiB * memorySafetyFactor)
    }

    /// The line under a model card for `verdict`, nil when the model simply
    /// fits.
    public static func note(for verdict: ModelFeasibilityVerdict, model: MTPLXModelOption) -> String? {
        let memory = memoryRequirementGiB(for: model)
        // Round comfortable headroom up so a fractional floor (e.g. 43 * 1.5 = 64.5)
        // never prints "64 GB or more is comfortable" on a 64 GB tight-fit Mac.
        let comfortableGiB = ceil(memory.comfortable)
        switch verdict {
        case .recommended:
            return nil
        case .tightFit:
            return tr("Runs on this Mac with little room for long chats. %.0f GB or more is comfortable.", comfortableGiB)
        case .streamsFromSSD(let percent):
            return tr("Runs on this Mac at about %lld%% of full speed, reading part of the model from the SSD. %.0f GB holds all of it.", percent, comfortableGiB)
        case .insufficientMemory:
            return tr("Needs %.0f GB of memory to load and %.0f GB to run comfortably.", memory.minimum, comfortableGiB)
        case .insufficientDisk(let needs):
            return tr("Needs at least %.0f GB of free disk space.", needs)
        }
    }

    public func evaluate(
        model: MTPLXModelOption,
        chipTier: ChipTier,
        ramGiB: Double,
        diskFreeGiB: Double,
        downloadedBytes: Int64 = 0
    ) -> ModelFeasibilityVerdict {
        let memory = Self.memoryRequirementGiB(for: model)
        let diskRequired = Self.requiredFreeDiskGiB(
            sizeBytes: model.sizeBytes,
            downloadedBytes: downloadedBytes
        )

        // Disk pre-flight ahead of memory: a download blocker takes
        // priority over a runtime blocker.
        if diskFreeGiB < diskRequired {
            return .insufficientDisk(needsGiB: diskRequired)
        }

        // Intel: never recommend any catalog model. The user can
        // proceed via Other with a much smaller bespoke model.
        if chipTier == .intel {
            return .insufficientMemory(needsGiB: memory.comfortable)
        }

        if ramGiB < memory.minimum {
            return .insufficientMemory(needsGiB: model.streamedMemoryGiB == nil ? memory.comfortable : memory.minimum)
        }
        if model.streamedMemoryGiB?.contains(ramGiB) == true,
           let percent = model.streamedSpeed?.filter({ Double($0.key) <= ramGiB }).max(by: { $0.key < $1.key })?.value {
            return .streamsFromSSD(speedPercent: percent)
        }
        // The whole pack is in memory from here on.
        return ramGiB < (model.ssdResidentMemoryGiB ?? model.peakMemoryGiB) * Self.memorySafetyFactor ? .tightFit : .recommended
    }
}
