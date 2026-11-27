import Foundation
import QuartzCore

// MARK: - StreamCadencePolicy
//
// Standalone streaming refresh-rate policy and benchmark accumulator for
// apples-to-apples 60 Hz vs 120 Hz (and 30 Hz Performance mode) UI cadence
// comparisons.
//
// Set `MTPLX_UI_STREAM_MAX_FPS=60` (or `120`, `30`, `auto`) in the app
// environment to cap the reveal display link without toggling Performance mode
// or changing Markdown rendering fidelity.
//
// Integration hook (3 lines when wiring into `ChatViewModel` / `UIStreamPerfProbe`):
//   1. `ChatViewModel.preferredDisplayLinkFrameRateRange`:
//        return StreamCadencePolicy.frameRateRange(
//            screenMaximumFramesPerSecond: maximumFramesPerSecond,
//            performanceLock: performanceLock
//        )
//   2. `ChatViewModel.nominalDisplayLinkFrameInterval`:
//        return StreamCadencePolicy.nominalFrameInterval(
//            screenMaximumFramesPerSecond: maxFPS,
//            performanceLock: performanceLock
//        )
//   3. `UIStreamPerfProbe.startPaintWatchdog`:
//        link.preferredFrameRateRange = StreamCadencePolicy.frameRateRange(
//            screenMaximumFramesPerSecond: screen.maximumFramesPerSecond
//        )
public enum StreamCadencePolicy: Sendable {
    public static let maxFPSEnvironmentKey = "MTPLX_UI_STREAM_MAX_FPS"
    public static let minimumSupportedFPS = 15
    public static let performanceLockMaxFPS = 30
    public static let standardDisplayFPS = 60

    public enum CadenceMode: Equatable, Sendable {
        case native(Int)
        case envCapped(Int)
        case performanceLock(Int)

        public var targetFPS: Int {
            switch self {
            case .native(let fps), .envCapped(let fps), .performanceLock(let fps):
                return fps
            }
        }

        public var diagnosticLabel: String {
            switch self {
            case .native(let fps):
                return "native_\(fps)hz"
            case .envCapped(let fps):
                return "capped_\(fps)hz"
            case .performanceLock(let fps):
                return "perf_lock_\(fps)hz"
            }
        }
    }

    public struct ResolvedCadence: Equatable, Sendable {
        public let mode: CadenceMode
        public let minimumFPS: Int
        public let maximumFPS: Int
        public let preferredFPS: Int
        public let screenCeilingFPS: Int
        public let envOverrideFPS: Int?

        public var frameRateRange: CAFrameRateRange {
            CAFrameRateRange(
                minimum: Float(minimumFPS),
                maximum: Float(maximumFPS),
                preferred: Float(preferredFPS)
            )
        }

        public var nominalFrameIntervalSeconds: Double {
            1.0 / Double(max(minimumSupportedFPS, preferredFPS))
        }

        public var headlessFlushInterval: Duration {
            let nanos = Int64((nominalFrameIntervalSeconds * 1_000_000_000.0).rounded())
            return .nanoseconds(max(1_000_000, nanos))
        }

        public var diagnosticFields: [String: String] {
            var fields: [String: String] = [
                "cadence_mode": mode.diagnosticLabel,
                "target_fps": String(preferredFPS),
                "min_fps": String(minimumFPS),
                "max_fps": String(maximumFPS),
                "screen_ceiling_fps": String(screenCeilingFPS),
                "frame_budget_ms": String(format: "%.2f", nominalFrameIntervalSeconds * 1000.0),
            ]
            if let envOverrideFPS {
                fields["env_max_fps"] = String(envOverrideFPS)
            }
            return fields
        }
    }

    /// Parses `MTPLX_UI_STREAM_MAX_FPS` from `environment`.
    /// Accepts positive integers (e.g. `"60"`, `"120"`, `"30"`, or `"60hz"`).
    /// Returns `nil` when unset, empty, `"auto"`/`"native"`, or invalid.
    public static func configuredMaxFPS(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int? {
        guard let raw = environment[maxFPSEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
              !raw.isEmpty,
              raw != "auto",
              raw != "native"
        else {
            return nil
        }
        let cleaned = raw.hasSuffix("hz")
            ? String(raw.dropLast(2)).trimmingCharacters(in: .whitespacesAndNewlines)
            : raw
        guard let parsed = Int(cleaned), parsed > 0 else {
            return nil
        }
        return max(minimumSupportedFPS, parsed)
    }

    /// Resolves the effective streaming display-link cadence for a screen and
    /// environment. When `MTPLX_UI_STREAM_MAX_FPS` is unset, matches the exact
    /// native behavior (`30 Hz` in Performance mode; `60–120 Hz` on ProMotion
    /// panels; `60 Hz` on standard panels). When set (e.g. `60` on a 120 Hz
    /// display), caps the link cleanly to `min(screenCeiling, override)`.
    public static func resolve(
        screenMaximumFramesPerSecond: Int,
        performanceLock: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ResolvedCadence {
        let screenCeiling = max(standardDisplayFPS, screenMaximumFramesPerSecond)
        let envOverride = configuredMaxFPS(environment: environment)

        if performanceLock {
            let target = min(performanceLockMaxFPS, envOverride ?? performanceLockMaxFPS)
            let floor = min(minimumSupportedFPS, target)
            return ResolvedCadence(
                mode: .performanceLock(target),
                minimumFPS: floor,
                maximumFPS: target,
                preferredFPS: target,
                screenCeilingFPS: screenCeiling,
                envOverrideFPS: envOverride
            )
        }

        if let override = envOverride {
            let clamped = min(screenCeiling, max(minimumSupportedFPS, override))
            let floor = clamped >= standardDisplayFPS ? standardDisplayFPS : min(minimumSupportedFPS, clamped)
            return ResolvedCadence(
                mode: .envCapped(clamped),
                minimumFPS: floor,
                maximumFPS: clamped,
                preferredFPS: clamped,
                screenCeilingFPS: screenCeiling,
                envOverrideFPS: envOverride
            )
        }

        return ResolvedCadence(
            mode: .native(screenCeiling),
            minimumFPS: standardDisplayFPS,
            maximumFPS: screenCeiling,
            preferredFPS: screenCeiling,
            screenCeilingFPS: screenCeiling,
            envOverrideFPS: nil
        )
    }

    public static func effectiveMaxFPS(
        screenMaximumFramesPerSecond: Int,
        performanceLock: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        resolve(
            screenMaximumFramesPerSecond: screenMaximumFramesPerSecond,
            performanceLock: performanceLock,
            environment: environment
        ).preferredFPS
    }

    public static func frameRateRange(
        screenMaximumFramesPerSecond: Int,
        performanceLock: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> CAFrameRateRange {
        resolve(
            screenMaximumFramesPerSecond: screenMaximumFramesPerSecond,
            performanceLock: performanceLock,
            environment: environment
        ).frameRateRange
    }

    public static func nominalFrameInterval(
        screenMaximumFramesPerSecond: Int,
        performanceLock: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Double {
        resolve(
            screenMaximumFramesPerSecond: screenMaximumFramesPerSecond,
            performanceLock: performanceLock,
            environment: environment
        ).nominalFrameIntervalSeconds
    }

    public static func headlessFlushInterval(
        performanceLock: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Duration {
        resolve(
            screenMaximumFramesPerSecond: standardDisplayFPS,
            performanceLock: performanceLock,
            environment: environment
        ).headlessFlushInterval
    }
}

// MARK: - StreamCadenceMetrics

/// Lightweight per-run frame-timing accumulator for comparing 60 Hz vs 120 Hz
/// streaming cadence in benchmarks and diagnostic sessions.
public struct StreamCadenceSummary: Equatable, Sendable {
    public let cadenceMode: String
    public let targetFPS: Int
    public let targetFrameMs: Double
    public let frameCount: Int
    public let achievedFPS: Double
    public let frameGapMsP50: Double
    public let frameGapMsP95: Double
    public let frameGapMsMax: Double
    public let droppedFramesOver2xTarget: Int
    public let flushApplyCount: Int
    public let flushApplyMsP50: Double
    public let flushApplyMsP95: Double
    public let flushApplyMsMax: Double
}

public struct StreamCadenceMetrics: Sendable {
    public let cadence: StreamCadencePolicy.ResolvedCadence
    private var frameGapsMs: [Double] = []
    private var flushAppliesMs: [Double] = []

    public init(cadence: StreamCadencePolicy.ResolvedCadence) {
        self.cadence = cadence
    }

    public mutating func recordFrameGapMs(_ gapMs: Double) {
        guard gapMs.isFinite, gapMs > 0 else { return }
        frameGapsMs.append(gapMs)
    }

    public mutating func recordFlushApplyMs(_ applyMs: Double) {
        guard applyMs.isFinite, applyMs >= 0 else { return }
        flushAppliesMs.append(applyMs)
    }

    public mutating func reset() {
        frameGapsMs.removeAll(keepingCapacity: true)
        flushAppliesMs.removeAll(keepingCapacity: true)
    }

    public func summary() -> StreamCadenceSummary {
        let targetFrameMs = cadence.nominalFrameIntervalSeconds * 1000.0
        let totalFrameMs = frameGapsMs.reduce(0, +)
        let achievedFPS = totalFrameMs > 0
            ? (Double(frameGapsMs.count) * 1000.0 / totalFrameMs)
            : 0.0
        let dropThresholdMs = targetFrameMs * 2.0
        let dropped = frameGapsMs.filter { $0 > dropThresholdMs }.count
        return StreamCadenceSummary(
            cadenceMode: cadence.mode.diagnosticLabel,
            targetFPS: cadence.preferredFPS,
            targetFrameMs: Self.round2(targetFrameMs),
            frameCount: frameGapsMs.count,
            achievedFPS: Self.round1(achievedFPS),
            frameGapMsP50: Self.round1(Self.percentile(frameGapsMs, 50)),
            frameGapMsP95: Self.round1(Self.percentile(frameGapsMs, 95)),
            frameGapMsMax: Self.round1(frameGapsMs.max() ?? 0),
            droppedFramesOver2xTarget: dropped,
            flushApplyCount: flushAppliesMs.count,
            flushApplyMsP50: Self.round2(Self.percentile(flushAppliesMs, 50)),
            flushApplyMsP95: Self.round2(Self.percentile(flushAppliesMs, 95)),
            flushApplyMsMax: Self.round2(flushAppliesMs.max() ?? 0)
        )
    }

    private static func percentile(_ values: [Double], _ p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let rank = min(
            sorted.count - 1,
            max(0, Int((Double(sorted.count) * p / 100.0).rounded(.down)))
        )
        return sorted[rank]
    }

    private static func round1(_ value: Double) -> Double {
        (value * 10.0).rounded() / 10.0
    }

    private static func round2(_ value: Double) -> Double {
        (value * 100.0).rounded() / 100.0
    }
}
