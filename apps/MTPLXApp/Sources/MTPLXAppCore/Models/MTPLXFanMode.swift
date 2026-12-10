import Foundation

/// The cooling tier MTPLX runs with, lowest to highest:
/// `Default | Smart | Max` (`mtplx serve --fan-mode`).
///
/// `.overdrive` is retained solely as a retired legacy case for decoding older
/// settings and payloads; it is never offered in UI and normalizes to `.max`.
public enum MTPLXFanMode: String, CaseIterable, Codable, Equatable, Sendable {
    case `default`
    case smart
    case max
    case overdrive

    public var title: String {
        switch self {
        case .default: return tr("Default")
        case .smart: return tr("Smart")
        case .max, .overdrive: return tr("Max")
        }
    }

    public var help: String {
        switch self {
        case .default:
            return tr("Apple's fan curve owns idle and generation.")
        case .smart:
            return tr("Fans stay quiet on short turns, ramp gently as heat builds, then return to auto.")
        case .max, .overdrive:
            return tr("Fans pin to verified max until you change mode or stop.")
        }
    }

    /// True for tiers that hold the fans at full speed.
    public var pinsFansAtMax: Bool {
        self == .max || self == .overdrive
    }

    /// The tier a launch can run on this Mac. A Mac that reports no fans
    /// has nothing to pin, so Max starts as Default there. A legacy Overdrive
    /// value always normalizes to Max (or Default on a fanless Mac).
    public func launchable(fanless: Bool) -> MTPLXFanMode {
        let canonical: MTPLXFanMode = self == .overdrive ? .max : self
        return fanless && canonical.pinsFansAtMax ? .default : canonical
    }

    /// The tiers the cooling control offers: Default, Smart and Max, or on a
    /// Mac without fans only the ones that pin nothing.
    public static func offered(fanless: Bool) -> [MTPLXFanMode] {
        fanless ? [.default, .smart] : [.default, .smart, .max]
    }

    /// What the launch's `--overdrive` choice is for this tier. The app never
    /// launches Overdrive.
    public var overdriveMode: MTPLXOverdriveMode {
        .off
    }

    /// The cooling tier a saved fan mode and legacy Overdrive setting resolve
    /// to. Legacy Overdrive settings preserve Max Fans without re-enabling
    /// Overdrive.
    public static func tier(fanMode: String?, overdrive: MTPLXOverdriveMode) -> MTPLXFanMode {
        overdrive.isEnabled ? .max : normalized(fanMode)
    }

    /// True when a stored fan mode value names the retired Overdrive tier.
    public static func namesRetiredOverdriveTier(_ raw: String?) -> Bool {
        (raw ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "overdrive"
    }

    public static func normalized(_ raw: String?) -> MTPLXFanMode {
        switch (raw ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "auto", "apple", "apple-default", "system", "off", "default":
            return .default
        case "max", "maximum", "performance", "sustained-max", "overdrive":
            return .max
        case "smart", "request", "request-scoped":
            return .smart
        default:
            return .smart
        }
    }
}
