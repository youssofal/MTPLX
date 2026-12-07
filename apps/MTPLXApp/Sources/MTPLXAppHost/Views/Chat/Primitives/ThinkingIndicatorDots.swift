import SwiftUI
import MTPLXAppCore

// MARK: - ThinkingIndicatorDots
//
// Three dots next to "Thinking" / "Searching the web" / "Solving" titles
// while a tool call, reasoning stream, or benchmark problem is in flight.
//
// The dots are on screen for the whole thinking span, which is exactly when
// the model is decoding on the GPU the window is composited on. So they are
// a step, not an animation: one dot lights at a time, four steps a second,
// with nothing interpolated between steps. The 30 Hz opacity and scale pulse
// they replace kept the window's display loop awake at 30 frames a second
// for minutes, Performance mode included.
//
// Performance mode, the app's Reduce Motion preference and the system's all
// hold the dots still.
//
// The step is read from the wall clock through a `TimelineView` whose
// schedule starts at a fixed date. Two earlier versions are the reason:
// a `Timer` stored as a plain `let` was recreated by any parent that
// re-rendered faster than its tick and never fired, so the dots froze; and
// a `.repeatForever` started in `.onAppear` outlived the view and drove
// display cycles for every settled turn (25 to 50 percent CPU at rest,
// 2026-08-18). A schedule anchored to a fixed date survives re-renders, and
// one owned by the mounted view stops when the view goes.

struct ThinkingIndicatorDots: View {
    var color: Color = Brand.typeSecondary
    var size: CGFloat = 4
    var spacing: CGFloat = 3

    @Environment(\.accessibilityReduceMotion) private var systemReduceMotion
    @Environment(\.mtplxPerformanceLock) private var performanceLock
    /// The app's own Reduce Motion switch (`ThemeStore.reduceMotionPreference`),
    /// read from its defaults key so the dots need no environment object.
    @AppStorage("mtplx.app.reduceMotion") private var reduceMotionPreference = false

    static let stepsPerSecond = 4.0
    private static let stepEpoch = Date(timeIntervalSinceReferenceDate: 0)

    var body: some View {
        Group {
            if Self.holdsStill(
                performanceLock: performanceLock,
                reduceMotionPreference: reduceMotionPreference,
                systemReduceMotion: systemReduceMotion
            ) {
                dots(lit: nil)
            } else {
                TimelineView(.periodic(from: Self.stepEpoch, by: 1.0 / Self.stepsPerSecond)) { context in
                    dots(lit: Self.litDot(at: context.date.timeIntervalSinceReferenceDate))
                }
            }
        }
        .accessibilityLabel(tr("Working"))
    }

    private func dots(lit: Int?) -> some View {
        HStack(spacing: spacing) {
            ForEach(0..<3, id: \.self) { index in
                Circle()
                    .fill(color)
                    .frame(width: size, height: size)
                    .opacity(Self.opacity(dot: index, lit: lit, still: lit == nil))
            }
        }
    }

    static func holdsStill(
        performanceLock: Bool,
        reduceMotionPreference: Bool,
        systemReduceMotion: Bool
    ) -> Bool {
        performanceLock || reduceMotionPreference || systemReduceMotion
    }

    /// Which dot is lit at `time`: 0, 1, 2, then a rest beat (nil), once a
    /// second.
    static func litDot(at time: Double) -> Int? {
        let step = Int((time * stepsPerSecond).rounded(.down)) % 4
        let wrapped = step < 0 ? step + 4 : step
        return wrapped < 3 ? wrapped : nil
    }

    static func opacity(dot: Int, lit: Int?, still: Bool) -> Double {
        if still { return 0.65 }
        return dot == lit ? 0.95 : 0.35
    }
}
