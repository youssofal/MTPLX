import Foundation

/// Immutable load-time compute mode (`mtplx serve --s-mode` / `--s-mode=extreme`).
///
/// Strictly OFF (`.lossless`) by default. Toggling S-Mode always restarts the
/// daemon because S-Mode changes KV layouts and quantized operators across
/// shared model weights — never mutated per-request.
public enum MTPLXComputeMode: String, CaseIterable, Codable, Sendable {
    /// Default exact lossless inference.
    case lossless = "lossless"
    /// Opt-in lossy S-Mode Standard (`--s-mode`).
    case smodeStandard = "smode_std"
    /// Opt-in lossy S-Mode Extreme (`--s-mode=extreme`).
    case smodeExtreme = "smode_extreme"

    /// True whenever an opt-in lossy S-Mode tier is active.
    public var isSMode: Bool {
        self != .lossless
    }

    /// CLI arguments appended to `mtplx serve` for this compute mode.
    public var cliArguments: [String] {
        switch self {
        case .lossless:
            return []
        case .smodeStandard:
            return ["--s-mode"]
        case .smodeExtreme:
            return ["--s-mode=extreme"]
        }
    }

    /// Normalize any wire/legacy string; unknown or missing values fail closed to `.lossless`.
    public static func normalized(_ value: String?) -> MTPLXComputeMode {
        let key = (value ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
        switch key {
        case "", "lossless", "off", "exact":
            return .lossless
        case "smode_std", "smode_standard", "standard", "std", "s_mode", "smode":
            return .smodeStandard
        case "smode_extreme", "extreme":
            return .smodeExtreme
        default:
            return .lossless
        }
    }
}
