import Foundation

/// The speed and quality dial's positions (`mtplx serve --precision`), in
/// dial order. What each one does depends on the served model and the Mac:
/// the server resolves it (mtplx/precision.py), and `mtplx precision
/// --model M --json` says it without loading the model (`PrecisionProbe`).
public enum MTPLXPrecision: String, CaseIterable, Codable, Sendable {
    /// The model's full output. The default.
    case quality
    case balanced
    case speed

    /// An unknown or missing value is Quality: the model's full output.
    public static func normalized(_ value: String?) -> MTPLXPrecision {
        let key = (value ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return MTPLXPrecision(rawValue: key) ?? .quality
    }
}
