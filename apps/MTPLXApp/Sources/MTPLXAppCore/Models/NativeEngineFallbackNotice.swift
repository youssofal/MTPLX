import Foundation

/// The server came up without its compiled Metal engine and serves every
/// model on the slower MLX path. `/health` says so in `native_engine_active`
/// and gives the cause in `native_engine_reason`; this is the notice the
/// Live tab and the runtime receipt draw from them, so a V3 app at Python
/// speed is never a small tag the user has to go looking for.
///
/// Two states are choices, not fallbacks, and show nothing: the engine
/// switched off by `MTPLX_NATIVE_ENGINE=0`, and the developer shadow mode.
/// A server that predates the engine reports no state at all and shows
/// nothing either.
public struct NativeEngineFallbackNotice: Equatable, Sendable {
    /// The engine's own words for why it did not load, possibly empty.
    public var reason: String

    public init(reason: String) {
        self.reason = reason
    }

    public static func from(_ health: HealthPayload?) -> NativeEngineFallbackNotice? {
        guard let health, health.nativeEngineActive == false else { return nil }
        let reason = (health.nativeEngineReason ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if reason.hasPrefix("switched off") || reason.hasPrefix("shadow mode") {
            return nil
        }
        return NativeEngineFallbackNotice(reason: reason)
    }

    public var title: String {
        tr("Running without the Metal engine")
    }

    public var message: String {
        let base = tr("MTPLX's Metal engine did not load, so this model is running on the slower MLX path. Stop and start MTPLX once to repair the runtime. If this notice stays, the engine does not support this Mac yet.")
        guard !reason.isEmpty else { return base }
        // Bounded: a load failure can name every path it tried.
        let shown = reason.count > 200 ? String(reason.prefix(200)) + "…" : reason
        return base + " " + tr("Reason: %@", shown)
    }
}
