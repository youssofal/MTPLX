import XCTest
@testable import MTPLXAppCore

final class StreamCadencePolicyTests: XCTestCase {
    /// With no override the reveal link runs at native 120 Hz on ProMotion
    /// panels (with a 60 Hz floor so it never halves to 30 Hz) and 60 Hz on
    /// standard displays. At 200 tok/s that is about 6.7 characters a tick.
    func testUnsetEnvRunsTheAnswerLinkAtNative120HzOnProMotionAnd60HzOnStandardDisplays() {
        let proMotion = StreamCadencePolicy.resolve(
            screenMaximumFramesPerSecond: 120,
            performanceLock: false,
            environment: [:]
        )
        XCTAssertEqual(proMotion.mode, .calm(120))
        XCTAssertEqual(proMotion.frameRateRange.minimum, 60)
        XCTAssertEqual(proMotion.frameRateRange.maximum, 120)
        XCTAssertEqual(proMotion.frameRateRange.preferred, 120)
        XCTAssertEqual(proMotion.nominalFrameIntervalSeconds, 1.0 / 120.0, accuracy: 1e-9)
        XCTAssertEqual(proMotion.screenCeilingFPS, 120)
        XCTAssertNil(proMotion.envOverrideFPS)
        XCTAssertEqual(proMotion.diagnosticFields["cadence_mode"], "calm_120hz")

        let standard = StreamCadencePolicy.resolve(
            screenMaximumFramesPerSecond: 60,
            performanceLock: false,
            environment: [:]
        )
        XCTAssertEqual(standard.mode, .calm(60))
        XCTAssertEqual(standard.frameRateRange.minimum, 60)
        XCTAssertEqual(standard.frameRateRange.maximum, 60)
        XCTAssertEqual(standard.frameRateRange.preferred, 60)
        XCTAssertEqual(standard.nominalFrameIntervalSeconds, 1.0 / 60.0, accuracy: 1e-9)
        XCTAssertEqual(standard.screenCeilingFPS, 60)
        XCTAssertNil(standard.envOverrideFPS)
        XCTAssertEqual(standard.diagnosticFields["cadence_mode"], "calm_60hz")

        // About 4 characters a token: 200 tok/s lands ~6.7 characters a tick at 120 Hz.
        let charactersPerTick = 200.0 * 4.0 / Double(StreamCadencePolicy.answerMaxFPS)
        XCTAssertEqual(charactersPerTick, 6.67, accuracy: 0.1)
    }

    func testEnvMaxFPSCleanlyCaps120HzDisplayTo60HzForBenchmarks() {
        let capped60 = StreamCadencePolicy.resolve(
            screenMaximumFramesPerSecond: 120,
            performanceLock: false,
            environment: [StreamCadencePolicy.maxFPSEnvironmentKey: "60"]
        )
        XCTAssertEqual(capped60.mode, .envCapped(60))
        XCTAssertEqual(capped60.frameRateRange.minimum, 60)
        XCTAssertEqual(capped60.frameRateRange.maximum, 60)
        XCTAssertEqual(capped60.frameRateRange.preferred, 60)
        XCTAssertEqual(capped60.nominalFrameIntervalSeconds, 1.0 / 60.0, accuracy: 1e-9)
        XCTAssertEqual(capped60.diagnosticFields["cadence_mode"], "capped_60hz")
        XCTAssertEqual(capped60.diagnosticFields["target_fps"], "60")
        XCTAssertEqual(capped60.diagnosticFields["env_max_fps"], "60")

        let explicit120 = StreamCadencePolicy.resolve(
            screenMaximumFramesPerSecond: 120,
            performanceLock: false,
            environment: [StreamCadencePolicy.maxFPSEnvironmentKey: "120Hz"]
        )
        XCTAssertEqual(explicit120.mode, .envCapped(120))
        XCTAssertEqual(explicit120.frameRateRange.minimum, 60)
        XCTAssertEqual(explicit120.frameRateRange.maximum, 120)
        XCTAssertEqual(explicit120.frameRateRange.preferred, 120)

        // Requesting 120 Hz on a 60 Hz display clamps safely to the display ceiling.
        let clampedTo60 = StreamCadencePolicy.resolve(
            screenMaximumFramesPerSecond: 60,
            performanceLock: false,
            environment: [StreamCadencePolicy.maxFPSEnvironmentKey: "120"]
        )
        XCTAssertEqual(clampedTo60.preferredFPS, 60)
        XCTAssertEqual(clampedTo60.frameRateRange.maximum, 60)
    }

    func testEnvParserIgnoresAutoNativeAndMalformedValues() {
        for raw in ["", "   ", "auto", "NATIVE", "0", "-60", "fast"] {
            XCTAssertNil(
                StreamCadencePolicy.configuredMaxFPS(
                    environment: [StreamCadencePolicy.maxFPSEnvironmentKey: raw]
                ),
                "unexpectedly parsed \(raw)"
            )
        }
        XCTAssertEqual(
            StreamCadencePolicy.configuredMaxFPS(
                environment: [StreamCadencePolicy.maxFPSEnvironmentKey: " 10 "]
            ),
            StreamCadencePolicy.minimumSupportedFPS
        )
        XCTAssertEqual(
            StreamCadencePolicy.configuredMaxFPS(
                environment: [StreamCadencePolicy.maxFPSEnvironmentKey: "60hz"]
            ),
            60
        )
    }

    func testPerformanceLockCapsAt30HzEvenWithHigherEnvOverride() {
        let locked = StreamCadencePolicy.resolve(
            screenMaximumFramesPerSecond: 120,
            performanceLock: true,
            environment: [StreamCadencePolicy.maxFPSEnvironmentKey: "120"]
        )
        XCTAssertEqual(locked.mode, .performanceLock(30))
        XCTAssertEqual(locked.frameRateRange.minimum, 15)
        XCTAssertEqual(locked.frameRateRange.maximum, 30)
        XCTAssertEqual(locked.frameRateRange.preferred, 30)
        XCTAssertEqual(locked.nominalFrameIntervalSeconds, 1.0 / 30.0, accuracy: 1e-9)
    }

    func testMetricsAccumulatorComputesAchievedFPSPercentilesAndDrops() {
        let cadence120 = StreamCadencePolicy.resolve(
            screenMaximumFramesPerSecond: 120,
            environment: [StreamCadencePolicy.maxFPSEnvironmentKey: "120"]
        )
        var metrics = StreamCadenceMetrics(cadence: cadence120)
        for gap in [8.3, 8.3, 8.4, 8.3, 8.3, 8.4, 8.3, 8.3, 8.4, 20.0] {
            metrics.recordFrameGapMs(gap)
        }
        metrics.recordFrameGapMs(-1) // ignored
        metrics.recordFrameGapMs(.nan) // ignored
        for apply in [0.25, 0.30, 0.45, 0.80] {
            metrics.recordFlushApplyMs(apply)
        }

        let summary = metrics.summary()
        XCTAssertEqual(summary.cadenceMode, "capped_120hz")
        XCTAssertEqual(summary.targetFPS, 120)
        XCTAssertEqual(summary.targetFrameMs, 8.33, accuracy: 0.01)
        XCTAssertEqual(summary.frameCount, 10)
        XCTAssertEqual(summary.droppedFramesOver2xTarget, 1, "20 ms > 2 * 8.33 ms = 16.67 ms")
        XCTAssertEqual(summary.frameGapMsP50, 8.3, accuracy: 0.1)
        XCTAssertEqual(summary.frameGapMsMax, 20.0, accuracy: 0.1)
        XCTAssertGreaterThan(summary.achievedFPS, 100.0)
        XCTAssertEqual(summary.flushApplyCount, 4)
        XCTAssertEqual(summary.flushApplyMsMax, 0.80, accuracy: 0.01)
    }
}
