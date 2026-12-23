import Foundation

// MARK: - DrafterAutoFetch
//
// The block drafter is a separate, smaller download (0.8 to 3.9 GB). A new
// `mtplx pull` brings it with the pack. A pack already on disk from an
// older version has none, and neither does a pack whose S-Mode was switched
// on later. Without it the engine drafts with the model's own MTP head and
// says nothing: the upgrader on the fastest Mac kept the slower lane until
// they found a button in Settings. So the Play that would use the drafter
// fetches it first.
//
// Two launches fetch:
//   - Default mode with speculation on Auto, on any Apple Silicon Mac that
//     meets the model family's memory floor (36 GB for Qwen 4 35B-A3B, 32 GB
//     for Inkling 2 Mini), for the packs Default mode drafts with it on.
//   - S-Mode where it uses the block drafter, or the block drafter picked by name.
// Native MTP and Off never fetch: the user chose not to draft with it.
//
// It always fails open. Offline, an error, a Stop: the launch goes on and
// the engine drafts with the model's own MTP head, as it did before.

public enum DrafterAutoFetch {
    public enum Skip: String, Equatable, Sendable {
        /// Speculation is Native MTP or Off.
        case speculationPinned
        /// Auto uses the model's own MTP head on this Mac.
        case nativeMTPDefault
        /// The model's family publishes no block drafter.
        case noDrafterForModel
        /// The drafter serves S-Mode only and this launch is Default mode.
        case sModeOnlyDrafter
        /// Default mode drafts with it on Apple Silicon Macs meeting the family's memory floor; this Mac is below.
        case macBelowDefaultModeFloor
        /// The model is not a pack folder on this Mac.
        case packNotOnDisk
        case drafterInstalled
    }

    public enum Decision: Equatable, Sendable {
        case fetch(pack: URL, drafterFolder: URL)
        case skip(Skip)
    }

    public enum Outcome: Equatable, Sendable {
        case installed
        /// Why nothing was installed. The launch goes on either way.
        case failedOpen(String)
    }

    /// Default mode drafts with the block drafter on all Apple Silicon Macs
    /// (M1 and newer) meeting the model family's memory floor. The engine
    /// applies the same floors itself.
    public static let defaultModeMinimumGeneration = 1
    public static let defaultModeMinimumMemoryBytes: UInt64 = 36 << 30

    /// Minimum unified memory required for Default mode to draft with the
    /// block drafter for `family` (matches Python
    /// `lossless_default_dflash2_min_ram_bytes`).
    public static func minimumMemoryBytes(forFamily family: String) -> UInt64 {
        switch family.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            .replacingOccurrences(of: "-", with: "_")
        {
        case Qwen4Family.moe, "qwen4_moe_text":
            return 36 << 30
        case "inkling2", "inkling2_loop", "inkling":
            return 32 << 30
        case "nemochonk":
            return 48 << 30
        default:
            return defaultModeMinimumMemoryBytes
        }
    }

    /// What the engine publishes for a model family: the folder inside the
    /// pack the drafter lands in, and whether Default mode drafts with it.
    /// The engine's own registry is the authority; this only decides whether
    /// a fetch is worth trying, and a try for a pack with no drafter fails
    /// and the launch goes on.
    static func published(forFamily family: String) -> (folder: String, defaultMode: Bool)? {
        switch family.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            .replacingOccurrences(of: "-", with: "_")
        {
        case Qwen4Family.moe, "qwen4_moe_text": return ("block_drafter", true)
        case "inkling2", "inkling2_loop", "inkling": return ("drafter", true)
        case "nemochonk": return ("block_drafter", true)
        case "qwen3_8": return ("block_drafter", false)
        default: return nil
        }
    }

    /// Whether the launch of `configuration` should fetch a drafter first.
    /// Reads the saved choices and the pack's folder, nothing else: no
    /// subprocess and no network.
    ///
    /// - Parameter checkRow: the pack's `optional_drafter` from the last
    ///   update check, when one is cached. It wins over the family table.
    public static func decision(
        configuration: MTPLXAppConfiguration,
        chipGeneration: Int?,
        memoryBytes: UInt64,
        checkRow: OptionalDrafterInfo? = nil
    ) -> Decision {
        let speculation = configuration.effectiveSpeculationMode
        guard speculation != .mtp, speculation != .off else { return .skip(.speculationPinned) }

        let family = MTPLXModelOption.modelFamily(for: configuration.model)
        // Nano Auto uses embedded MTP in both modes on tensor-unit Macs.
        // This only avoids an unused download. The engine selects the lane.
        if #available(macOS 26.2, *), family == "nemochonk", speculation == .auto,
           let chipGeneration, chipGeneration >= 5 {
            return .skip(.nativeMTPDefault)
        }
        let table = published(forFamily: family)
        if let checkRow, !checkRow.available { return .skip(.noDrafterForModel) }
        guard table != nil || checkRow != nil else { return .skip(.noDrafterForModel) }
        let existingPack = packFolder(for: configuration.model)
        if checkRow?.installed == true {
            let corruptLocalDrafter = existingPack.map {
                hasCorruptLocalDrafter(
                    atPack: $0,
                    optionalDrafter: checkRow,
                    repoID: configuration.model
                )
            } ?? false
            if !corruptLocalDrafter {
                return .skip(.drafterInstalled)
            }
        }

        let sModeAsked = MTPLXComputeMode.normalized(configuration.computeMode).isSMode
            || speculation == .blockDrafter
        if !sModeAsked {
            guard checkRow?.defaultInLossless ?? table?.defaultMode ?? false else {
                return .skip(.sModeOnlyDrafter)
            }
            let minMemoryBytes = minimumMemoryBytes(forFamily: family)
            guard let chipGeneration,
                  chipGeneration >= defaultModeMinimumGeneration,
                  memoryBytes >= minMemoryBytes
            else { return .skip(.macBelowDefaultModeFloor) }
        }

        guard let pack = existingPack else { return .skip(.packNotOnDisk) }
        if hasValidLocalDrafter(
            atPack: pack,
            optionalDrafter: checkRow,
            repoID: configuration.model
        ) {
            return .skip(.drafterInstalled)
        }
        let drafterFolder = checkRow?.targetPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? pack.appendingPathComponent(table?.folder ?? "block_drafter", isDirectory: true)
        return .fetch(pack: pack, drafterFolder: drafterFolder)
    }

    /// True when at least one local optional drafter directory exists inside
    /// `pack` and every present drafter directory passes structural verification
    /// (valid JSON `config.json`, non-empty weights with valid safetensors
    /// headers, no dangling transfer markers).
    static func hasValidLocalDrafter(
        atPack pack: URL,
        optionalDrafter: OptionalDrafterInfo? = nil,
        repoID: String? = nil
    ) -> Bool {
        let dirs = MTPLXModelOption.existingOptionalDrafterDirectories(
            forPackAt: pack.path,
            optionalDrafter: optionalDrafter,
            repoID: repoID
        )
        guard !dirs.isEmpty else { return false }
        return dirs.allSatisfy {
            MTPLXModelOption.verifyOptionalDrafter(
                at: $0.url.path,
                verifySafetensorsHeaders: true
            ).isValid
        }
    }

    /// True when a local optional drafter directory exists on disk inside `pack`
    /// and fails structural verification (for example malformed `config.json` or
    /// corrupt safetensors weight headers).
    static func hasCorruptLocalDrafter(
        atPack pack: URL,
        optionalDrafter: OptionalDrafterInfo? = nil,
        repoID: String? = nil
    ) -> Bool {
        let dirs = MTPLXModelOption.existingOptionalDrafterDirectories(
            forPackAt: pack.path,
            optionalDrafter: optionalDrafter,
            repoID: repoID
        )
        return dirs.contains {
            !MTPLXModelOption.verifyOptionalDrafter(
                at: $0.url.path,
                verifySafetensorsHeaders: true
            ).isValid
        }
    }

    /// The folder of a pack that is on this Mac: a path, or a catalog pack's
    /// installed location. Nil for a repo id that has not been downloaded.
    static func packFolder(for model: String) -> URL? {
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        let path: String
        if trimmed.hasPrefix("/") || trimmed.hasPrefix("~") || trimmed.hasPrefix("file://") {
            path = ModelLibrary.canonicalURL(for: trimmed).path
        } else if let installed = MTPLXModelOption.option(matching: trimmed)?.installedLocalPath {
            path = NSString(string: installed).expandingTildeInPath
        } else {
            return nil
        }
        let folder = URL(fileURLWithPath: path, isDirectory: true)
        guard FileManager.default.fileExists(atPath: folder.appendingPathComponent("config.json").path) else {
            return nil
        }
        return folder
    }

    /// Runs `mtplx models --install-drafter <pack> --progress-json` and
    /// waits for it. Build and consume it off the main actor: the stream
    /// resolves the runtime and spawns the CLI as it is built.
    ///
    /// A connection that never came up ends the wait at the first retry the
    /// CLI announces, so an offline Mac is not held through every retry.
    /// Once bytes are landing the CLI's own retries are left to work.
    /// Cancelling the task stops the CLI; what it fetched stays for a later
    /// attempt to resume.
    public static func fetch(
        pack: URL,
        drafterFolder: URL,
        downloader: ModelDownloader,
        environment: [String: String] = [:]
    ) async -> Outcome {
        // The first sample is what an earlier, interrupted install left; only
        // growth past it says this connection works.
        var firstSample: Int64?
        var bytesLanded = false
        for await event in downloader.installDrafterStream(
            target: pack.path,
            drafterDirectory: drafterFolder,
            totalBytes: nil,
            extraEnvironment: environment
        ) {
            switch event {
            case .progress(let bytesOnDisk, _, _, _):
                if let firstSample {
                    bytesLanded = bytesLanded || bytesOnDisk > firstSample
                } else {
                    firstSample = bytesOnDisk
                }
            case .retrying, .stalled:
                if !bytesLanded { return .failedOpen("no connection to the model hub") }
            case .complete:
                let report = MTPLXModelOption.verifyOptionalDrafter(
                    at: drafterFolder.path,
                    verifySafetensorsHeaders: true
                )
                return report.isValid
                    ? .installed
                    : .failedOpen("the install finished with an invalid drafter (\(report.summary))")
            case .failed(_, let stderrTail):
                let reason = stderrTail.trimmingCharacters(in: .whitespacesAndNewlines)
                return .failedOpen(reason.isEmpty ? "the install failed" : reason)
            case .cancelled:
                return .failedOpen("stopped")
            case .started, .status:
                break
            }
        }
        return .failedOpen(Task.isCancelled ? "stopped" : "the install ended without a result")
    }
}
