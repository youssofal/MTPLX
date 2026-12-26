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

/// What has to be said about a model before it is picked, downloaded or
/// started on this Mac: that it runs partly from the SSD and how fast, or
/// that this Mac is too small for it. Nil for every other model.
public struct ModelMemoryNote: Equatable, Sendable {
    public let text: String
    /// False when the engine would not start the model here.
    public let runs: Bool

    /// `isExternal`: the model lies on a drive that is not the Mac's own.
    /// The speeds are those of the Mac's SSD, so none is promised there.
    public init?(
        model: MTPLXModelOption,
        ramGiB: Double,
        limitGB: Int? = nil,
        isExternal: @autoclosure () -> Bool = false
    ) {
        guard ramGiB > 0 else { return nil }
        let verdict = ModelFeasibility.memoryVerdict(for: model, ramGiB: ramGiB, limitGB: limitGB)
        switch verdict {
        case .streamsFromSSD where isExternal():
            runs = true
            text = tr("Runs partly from this external drive, much slower than from the Mac's own SSD.")
        case .streamsFromSSD:
            runs = true
            text = ModelFeasibility.note(for: verdict, model: model) ?? ""
        case .insufficientMemory where model.refusesSmallerMacs:
            runs = false
            text = ModelFeasibility.note(for: verdict, model: model) ?? ""
        default:
            return nil
        }
    }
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

    /// The least memory the model loads in (below it the card is disabled),
    /// and what leaves room for long conversations (below it the fit is
    /// tight).
    public static func memoryRequirementGiB(
        for model: MTPLXModelOption
    ) -> (minimum: Double, comfortable: Double) {
        if let streamed = model.streamedMemoryGiB {
            return (streamed.lowerBound, streamed.upperBound)
        }
        return (model.effectiveResidentMemoryGiB, model.effectiveResidentMemoryGiB * memorySafetyFactor)
    }

    /// The one line that says how a model runs on this Mac, the same on every
    /// screen: the first start, the model menu, the question before a
    /// download, the settings. Nil when the model simply fits.
    public static func note(for verdict: ModelFeasibilityVerdict, model: MTPLXModelOption) -> String? {
        switch verdict {
        case .recommended:
            return nil
        case .tightFit:
            // The next Mac that has the room: no Mac comes with 65 or 117 GB.
            // A pack that also runs from the SSD is all in memory by now, so
            // its room is that of the whole pack.
            let room = (model.ssdResidentMemoryGiB ?? model.peakMemoryGiB) * memorySafetyFactor
            return tr("Runs on this Mac with little room for long chats. %.0f GB or more is comfortable.", Double(macGiB(holding: room)))
        case .streamsFromSSD(let percent):
            return tr("Runs partly from the SSD on this Mac, at about %lld%% of full speed.", percent)
        case .insufficientMemory:
            return tr("Needs a Mac with %lld GB of memory or more.", smallestMacGiB(for: model))
        case .insufficientDisk(let needs):
            return tr("Needs at least %.0f GB of free disk space.", needs)
        }
    }

    /// The smallest Mac that runs the model, in GB.
    static func smallestMacGiB(for model: MTPLXModelOption) -> Int {
        macGiB(holding: memoryRequirementGiB(for: model).minimum)
    }

    /// The smallest size Macs come in that has at least `gib` of memory.
    static func macGiB(holding gib: Double) -> Int {
        [8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512].first { Double($0) >= gib } ?? Int(gib.rounded(.up))
    }

    /// What the engine takes of a Mac's memory by itself, in GiB
    /// (`usable_engine_bytes` in mtplx/memory_plan.py).
    public static func automaticMemoryGiB(macGiB: Double) -> Double {
        min(macGiB * 0.75, macGiB >= 128 ? macGiB - 38 : macGiB, 192)
    }

    /// Whether this Mac holds the model: all of it, part of it with the rest
    /// on the SSD, or not at all. `limitGB` is the most the user lets the
    /// model use: 36 GB is what a 48 GB Mac gives a model by itself, so with
    /// that limit any larger Mac runs it the way that one does.
    public static func memoryVerdict(
        for model: MTPLXModelOption,
        ramGiB: Double,
        limitGB: Int? = nil
    ) -> ModelFeasibilityVerdict {
        let memory = memoryRequirementGiB(for: model)
        if ramGiB < memory.minimum {
            return .insufficientMemory(needsGiB: model.streamedMemoryGiB == nil ? memory.comfortable : memory.minimum)
        }
        let size = limitGB.map { Double($0) / 0.75 } ?? ramGiB
        if let streamed = model.streamedMemoryGiB, size < streamed.upperBound,
           let speeds = model.streamedSpeed?.sorted(by: { $0.key < $1.key }),
           let percent = (speeds.last { Double($0.key) <= size } ?? speeds.first)?.value {
            return .streamsFromSSD(speedPercent: percent)
        }
        // The whole pack is in memory from here on.
        return size < (model.ssdResidentMemoryGiB ?? model.peakMemoryGiB) * memorySafetyFactor ? .tightFit : .recommended
    }

    /// The limits offered for a model on this Mac, in GB: those with which it
    /// runs partly from the SSD at a known speed, then every step from what
    /// holds all of it up to what macOS can spare. What the engine takes by
    /// itself is Auto and not listed again; a limit already set always is.
    public static func memoryLimitChoices(for model: MTPLXModelOption?, ramGiB: Double, current: Int? = nil) -> [Int] {
        let streamed = model?.streamedSpeed?.filter { $0.value < 100 }.map { $0.key * 3 / 4 } ?? []
        let whole = model.map { $0.streamedMemoryGiB.map { $0.upperBound * 0.75 } ?? $0.effectiveResidentMemoryGiB } ?? 0
        let most = ramGiB - (ramGiB >= 128 ? 16 : max(8, ramGiB / 8))
        let steps = [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448]
        var choices = Set(streamed.filter { Double($0) < automaticMemoryGiB(macGiB: ramGiB) })
        choices.formUnion(steps.filter { Double($0) >= whole && Double($0) <= most })
        choices.remove(Int(automaticMemoryGiB(macGiB: ramGiB)))
        if let current { choices.insert(current) }
        return choices.sorted()
    }

    public func evaluate(
        model: MTPLXModelOption,
        chipTier: ChipTier,
        ramGiB: Double,
        diskFreeGiB: Double,
        downloadedBytes: Int64 = 0
    ) -> ModelFeasibilityVerdict {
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
            return .insufficientMemory(needsGiB: Self.memoryRequirementGiB(for: model).comfortable)
        }

        return Self.memoryVerdict(for: model, ramGiB: ramGiB)
    }
}
