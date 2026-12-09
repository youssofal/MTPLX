import Foundation

/// The cooling tier MTPLX runs with, lowest to highest:
/// `Default | Smart | Max | Overdrive` (`mtplx serve --fan-mode`).
///
/// The first three only move the fans. Overdrive is the tier above Max: the
/// same pinned fans plus macOS High Power Mode on AC power and a thermal
/// guard that steps back when the Mac runs hot. It is its own choice and is
/// never switched on by picking Max.
public enum MTPLXFanMode: String, CaseIterable, Codable, Equatable, Sendable {
    case `default`
    case smart
    case max
    case overdrive

    public var title: String {
        switch self {
        case .default: return tr("Default")
        case .smart: return tr("Smart")
        case .max: return tr("Max")
        case .overdrive: return tr("Overdrive")
        }
    }

    public var help: String {
        switch self {
        case .default:
            return tr("Apple's fan curve owns idle and generation.")
        case .smart:
            return tr("Fans stay quiet on short turns, ramp gently as heat builds, then return to auto.")
        case .max:
            return tr("Fans pin to verified max until you change mode or stop.")
        case .overdrive:
            return MTPLXOverdriveMode.max.help
        }
    }

    /// True for the tiers that hold the fans at full speed.
    public var pinsFansAtMax: Bool {
        self == .max || self == .overdrive
    }

    /// The tier a launch can run on this Mac. A Mac that reports no fans
    /// has nothing to pin, so Max and Overdrive start as Default there.
    public func launchable(fanless: Bool) -> MTPLXFanMode {
        fanless && pinsFansAtMax ? .default : self
    }

    /// The tiers the cooling control offers: all four, or on a Mac without
    /// fans only the ones that pin nothing.
    public static func offered(fanless: Bool) -> [MTPLXFanMode] {
        fanless ? allCases.filter { !$0.pinsFansAtMax } : allCases
    }

    /// What the launch's `--overdrive` choice is for this tier. Only the
    /// Overdrive tier turns it on.
    public var overdriveMode: MTPLXOverdriveMode {
        self == .overdrive ? .max : .off
    }

    /// The one tier a saved fan mode and a saved Overdrive choice add up to.
    /// A settings file from before the four tiers stores them apart
    /// (`fan_mode: max`, `overdrive_mode: max`); either naming Overdrive
    /// reads as the Overdrive tier.
    public static func tier(fanMode: String?, overdrive: MTPLXOverdriveMode) -> MTPLXFanMode {
        overdrive.isEnabled ? .overdrive : normalized(fanMode)
    }

    public static func normalized(_ raw: String?) -> MTPLXFanMode {
        switch (raw ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "auto", "apple", "apple-default", "system", "off", "default":
            return .default
        case "max", "maximum", "performance", "sustained-max":
            return .max
        case "overdrive":
            return .overdrive
        case "smart", "request", "request-scoped":
            return .smart
        default:
            return .smart
        }
    }
}
