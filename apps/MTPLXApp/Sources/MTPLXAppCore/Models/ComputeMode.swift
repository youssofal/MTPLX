import Foundation

/// The compute mode a daemon is launched with (`mtplx serve --s-mode`).
///
/// `Default` is exact: verification matches the quantized model weights.
/// `S-Mode` is the opt-in faster lane with small numerical differences.
/// The mode is fixed for the life of a daemon, so changing it restarts
/// the engine.
public enum MTPLXComputeMode: String, CaseIterable, Codable, Sendable {
    /// The exact lane. Sends no flag.
    case lossless = "lossless"
    /// The opt-in faster lane (`--s-mode`).
    case smodeStandard = "smode_std"

    public static let defaultMode: MTPLXComputeMode = .lossless

    /// True while the opt-in faster lane is selected.
    public var isSMode: Bool {
        self == .smodeStandard
    }

    /// The name on the `Default | S-Mode` control.
    public var title: String {
        switch self {
        case .lossless: return tr("Default")
        case .smodeStandard: return tr("S-Mode")
        }
    }

    /// What the mode does, in plain words, shown under the control.
    public var explanation: String {
        switch self {
        case .lossless:
            return tr("Exact. Every token is verified against the model's weights.")
        case .smodeStandard:
            return tr("Faster decode and prefill. Output can differ slightly from Default.")
        }
    }

    /// The flag as it reads on a command line, or nil for Default.
    public var cliFlagDisplay: String? {
        cliArguments.first
    }

    /// Arguments appended to `mtplx serve` for this mode.
    public var cliArguments: [String] {
        isSMode ? ["--s-mode"] : []
    }

    /// Any stored or wire string as a mode. A missing or unknown value is
    /// Default. The retired Extreme tier reads as S-Mode: a settings file
    /// or a daemon that still names it lands on the tier that replaced it,
    /// never on a flag the app no longer offers. `shit_mode` is the CLI's
    /// spoken alias for S-Mode (`mtplx serve --shit-mode`); it reads as
    /// S-Mode here and still launches with the canonical `--s-mode`.
    public static func normalized(_ value: String?) -> MTPLXComputeMode {
        switch foldedKey(value) {
        case "smode_std", "smode_standard", "standard", "std", "s_mode", "smode",
             "shit_mode", "shitmode",
             "smode_extreme", "extreme":
            return .smodeStandard
        default:
            return .lossless
        }
    }

    /// True when `value` names the retired Extreme tier, so a load can say
    /// that it was moved to S-Mode.
    public static func namesRetiredExtremeTier(_ value: String?) -> Bool {
        ["smode_extreme", "extreme"].contains(foldedKey(value))
    }

    private static func foldedKey(_ value: String?) -> String {
        (value ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
    }
}

public extension MTPLXComputeMode {
    /// True when the model family ships a bundled or optional block drafter
    /// (`qwen4_moe`, `inkling2`, `nemochonk`), or when
    /// the pack carries a local drafter on disk or advertises an optional
    /// drafter download.
    static func isBlockDrafterSupported(
        forFamily family: String,
        hasLocalDrafter: Bool = false,
        hasOptionalDrafter: Bool = false
    ) -> Bool {
        if hasLocalDrafter || hasOptionalDrafter { return true }
        let normalized = family
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
        return normalized == Qwen4Family.moe
            || normalized == "inkling2"
            || normalized == "inkling2_loop"
            || normalized == "nemochonk"
    }

    /// True when the model supports S-Mode: either a block-drafter family
    /// (including Nano, which can use its own MTP head in S-Mode) or
    /// Flash-Next (`qwen4_exp`), which runs native S-Mode kernels directly
    /// without a block drafter.
    static func isSModeSupported(
        forFamily family: String,
        hasLocalDrafter: Bool = false,
        hasOptionalDrafter: Bool = false
    ) -> Bool {
        if isBlockDrafterSupported(
            forFamily: family,
            hasLocalDrafter: hasLocalDrafter,
            hasOptionalDrafter: hasOptionalDrafter
        ) {
            return true
        }
        let normalized = family
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
        return normalized == Qwen4Family.flashNext
    }

    /// True when a local pack directory on disk holds a non-empty
    /// `.safetensors` file under `block_drafter/` or `drafter/`.
    static func hasLocalBlockDrafter(atModelPath model: String) -> Bool {
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let folderURL: URL
        if trimmed.hasPrefix("file://"), let parsed = URL(string: trimmed), parsed.isFileURL {
            folderURL = parsed
        } else if trimmed.hasPrefix("/") || trimmed.hasPrefix("~") {
            folderURL = URL(
                fileURLWithPath: NSString(string: trimmed).expandingTildeInPath,
                isDirectory: true
            )
        } else if let installed = MTPLXModelOption.option(matching: trimmed)?.installedLocalPath {
            folderURL = URL(
                fileURLWithPath: NSString(string: installed).expandingTildeInPath,
                isDirectory: true
            )
        } else {
            return false
        }
        let fm = FileManager.default
        for subdir in ["block_drafter", "drafter"] {
            let dir = folderURL.appendingPathComponent(subdir, isDirectory: true).resolvingSymlinksInPath()
            let configURL = dir.appendingPathComponent("config.json")
            if fm.fileExists(atPath: configURL.path),
               (!MTPLXModelOption.isNonEmptyRegularFile(at: configURL)
                   || MTPLXModelOption.readJSONObject(at: configURL.path) == nil)
            {
                continue
            }
            guard let entries = try? fm.contentsOfDirectory(
                at: dir,
                includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
                options: [.skipsHiddenFiles]
            ) else { continue }
            for entry in entries where entry.pathExtension.lowercased() == "safetensors" {
                // Check extension before resolving symlinks because HF cache
                // blobs carry content-hash names without `.safetensors`.
                let target = entry.resolvingSymlinksInPath()
                let values = try? target.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
                if values?.isRegularFile == true, (values?.fileSize ?? 0) > 0 {
                    return true
                }
            }
        }
        return false
    }
}
