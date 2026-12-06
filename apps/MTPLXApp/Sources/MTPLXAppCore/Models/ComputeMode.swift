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
            return tr("Bit-faithful, lossless verification matching the quantized model weights exactly.")
        case .smodeStandard:
            return tr("Boosts decode and prefill speed with faster quantized verification. Quality stays on par with or higher than typical local engines, with small numerical differences versus exact Default mode.")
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
    /// never on a flag the app no longer offers.
    public static func normalized(_ value: String?) -> MTPLXComputeMode {
        switch foldedKey(value) {
        case "smode_std", "smode_standard", "standard", "std", "s_mode", "smode",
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
