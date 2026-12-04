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

    /// Canonical default compute mode (strictly OFF / lossless).
    public static let defaultMode: MTPLXComputeMode = .lossless

    /// True whenever an opt-in lossy S-Mode tier is active.
    public var isSMode: Bool {
        self != .lossless
    }

    /// Zero-based clockwise detent index on the 3-position S-Mode Red Dial
    /// (`0` = Off / Lossless, `1` = S-Mode, `2` = S-Mode Extreme).
    public var detentIndex: Int {
        switch self {
        case .lossless:
            return 0
        case .smodeStandard:
            return 1
        case .smodeExtreme:
            return 2
        }
    }

    /// Relative clockwise detent angle in degrees across the 90° red dial sweep:
    /// Left `0°` (`Off`), Center `+45°` (`S-Mode`), Right `+90°` (`S-Mode Extreme`).
    public var detentAngleDegrees: Double {
        Double(detentIndex) * 45.0
    }

    /// Displayable CLI flag string when opt-in S-Mode is active, or `nil` for default lossless.
    public var cliFlagDisplay: String? {
        cliArguments.first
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

    /// Step clamped along the 3-detent dial (used by keyboard arrows and VoiceOver).
    public func stepped(by delta: Int) -> MTPLXComputeMode {
        Self.fromDetentIndex(detentIndex + delta)
    }

    /// Cycle clockwise through the 3 detents (`Off → S-Mode → Extreme → Off`).
    public var nextCycled: MTPLXComputeMode {
        Self.fromDetentIndex((detentIndex + 1) % Self.allCases.count)
    }

    /// Resolve a clamped 0...2 detent index to its compute mode.
    public static func fromDetentIndex(_ index: Int) -> MTPLXComputeMode {
        switch max(0, min(2, index)) {
        case 0:
            return .lossless
        case 1:
            return .smodeStandard
        default:
            return .smodeExtreme
        }
    }

    /// Snap a continuous dial sweep angle (`0°...90°`) to the nearest detent:
    /// `< 22.5°` → `.lossless`, `22.5°..<67.5°` → `.smodeStandard`, `>= 67.5°` → `.smodeExtreme`.
    public static func fromDetentAngle(_ degrees: Double) -> MTPLXComputeMode {
        let clamped = max(0.0, min(90.0, degrees))
        if clamped < 22.5 {
            return .lossless
        }
        if clamped < 67.5 {
            return .smodeStandard
        }
        return .smodeExtreme
    }

    /// Map a pointer vector `(dx, dy)` relative to the circular dial center
    /// (screen coordinates: `+x` right, `+y` down) onto the `0°...90°` top-crown sweep
    /// centered around 12 o'clock (`-45°` = 10:30 Left → `0°`, `0°` = 12:00 Top → `45°`,
    /// `+45°` = 1:30 Right → `90°`).
    public static func detentAngle(forDragDeltaX dx: Double, deltaY dy: Double) -> Double {
        guard dx != 0 || dy != 0 else { return 45.0 }
        let angleFromNorth = atan2(dx, -dy) * 180.0 / .pi
        return max(0.0, min(90.0, angleFromNorth + 45.0))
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
