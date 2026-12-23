import Foundation

// MARK: - DrafterAutoFetch
//
// The block drafter is a separate, smaller download (0.8 to 3.9 GB). A new
// `mtplx pull` brings it with the pack; a pack from an older version has
// none, and neither does one whose S-Mode was switched on later.
//
// Which drafter a launch uses is the engine's decision alone
// (`mtplx/drafter_choice.py`). The app reads the answer from the pack's row
// of `mtplx models --check --json`, worked out by the engine for this Mac,
// and only decides whether to show the download before the launch. With no
// row to read it does not guess: the launch goes on, and the engine starts
// at once, says that the drafter is missing and fetches it while it answers.
//
// It always fails open. Offline, an error, a Stop: the launch goes on and
// the engine drafts with the model's own heads until the file is there.

public enum DrafterAutoFetch {
    public enum Skip: String, Equatable, Sendable {
        /// The user picked the model's own heads, or no drafting.
        case speculationPinned
        /// The engine has not said that an untouched launch drafts with it.
        /// If this one does (S-Mode), the engine starts and fetches by itself.
        case leftToTheEngine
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

    /// Where a family's drafter lands inside its pack, for a pack the engine
    /// has not described yet.
    struct Published: Equatable {
        let folder: String
    }

    static func published(forFamily family: String) -> Published? {
        switch family.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            .replacingOccurrences(of: "-", with: "_")
        {
        case Qwen4Family.moe, "qwen4_moe_text", "nemochonk", "qwen3_8": return Published(folder: "block_drafter")
        case "inkling2", "inkling2_loop", "inkling": return Published(folder: "drafter")
        default: return nil
        }
    }

    /// Whether the launch of `configuration` should fetch a drafter first.
    /// Reads the saved choice, the engine's answer and the pack's folder: no
    /// subprocess and no network. The chip and the memory are the engine's
    /// business, so they are not read here.
    ///
    /// - Parameter checkRow: the pack's `optional_drafter` from the last
    ///   update check: the engine's answer for this model on this Mac.
    public static func decision(
        configuration: MTPLXAppConfiguration,
        chipGeneration _: Int? = nil,
        memoryBytes _: UInt64 = 0,
        checkRow: OptionalDrafterInfo? = nil
    ) -> Decision {
        let speculation = configuration.effectiveSpeculationMode
        guard speculation != .mtp, speculation != .off else { return .skip(.speculationPinned) }
        guard let checkRow, checkRow.available,
              speculation == .blockDrafter || checkRow.defaultInLossless
        else { return .skip(.leftToTheEngine) }

        guard let pack = packFolder(for: configuration.model) else { return .skip(.packNotOnDisk) }
        let repoID = configuration.model
        if hasValidLocalDrafter(atPack: pack, optionalDrafter: checkRow, repoID: repoID)
            || (checkRow.installed && !hasCorruptLocalDrafter(atPack: pack, optionalDrafter: checkRow, repoID: repoID))
        {
            return .skip(.drafterInstalled)
        }
        return .fetch(
            pack: pack,
            drafterFolder: MTPLXModelOption.resolveOptionalDrafterTargetURL(
                forPackAt: pack.path, optionalDrafter: checkRow, repoID: repoID)
        )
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
