import SwiftUI

// MARK: - SModeOutline
//
// S-Mode is shown by one thing: a crimson rule drawn outside an instrument,
// a gap away from its own edge. The instrument keeps its surface, its
// border and its color; nothing white turns red.
//
// The rule is drawn, not switched on. When S-Mode engages it runs around
// the shape from its start point with a bright leading edge, and the edge
// fades once the rule closes. When S-Mode ends it retracts the way it
// came. The instruments ignite in sequence (`SModeIgnition`), so the eye
// is led from the dial to the gauge and across the controls in about a
// second.
//
// At rest it is a single flat vector stroke: no shadow, no blur, no
// timeline, nothing that redraws while a model decodes. The glow exists
// only under the leading edge and only while it travels.
//
// It lives in an overlay, so it takes no part in layout: an instrument is
// the same size and in the same place with the rule or without it.
//
// Under Reduce Motion (the system's or the app's) and in Performance mode
// the rule is simply there or not there.

/// When each instrument's rule starts after S-Mode engages, in seconds.
enum SModeIgnition {
    /// The gauge's rim sweeps like a rev needle just after the dial.
    static let gaugeRim: Double = 0.10
    /// Its ticks land one by one once the rim has passed the first of them.
    static let gaugeTicks: Double = 0.25
    /// The chrome pucks: settings, model controls, start.
    static let pucks: Double = 0.35
    /// The key in force on each segmented control.
    static let keys: Double = 0.50

    /// A full ring or outline.
    static let draw: Double = 0.45
    /// A small control.
    static let short: Double = 0.30
    /// The gauge's 270 degree sweep.
    static let sweep: Double = 0.70
    /// Every rule leaves in this time, with no leading edge.
    static let retract: Double = 0.22

    /// Fast away from the start, long and soft into the close.
    static func curve(_ duration: Double) -> Animation {
        .timingCurve(0.2, 0.0, 0.0, 1.0, duration: duration)
    }
}

/// The ring around a top bar puck. Neighbouring pucks sit `spacing` apart
/// and each ring reaches `outset` past its puck, so two rings take half
/// of that space and leave the other half clear between them.
enum SModePuckRing {
    static let spacing: CGFloat = 8
    static let lineWidth: CGFloat = 1
    static let gap: CGFloat = 1
    static var outset: CGFloat { gap + lineWidth }
    static var clearance: CGFloat { spacing - 2 * outset }
}

/// Whether S-Mode's rules may travel here: not under Reduce Motion (the
/// system's or the app's) and not in Performance mode.
@propertyWrapper
struct SModeMotion: DynamicProperty {
    @Environment(\.accessibilityReduceMotion) private var systemReduceMotion
    @Environment(\.mtplxPerformanceLock) private var performanceLock
    @AppStorage("mtplx.app.reduceMotion") private var reduceMotionPreference = false

    var wrappedValue: Bool {
        !systemReduceMotion && !reduceMotionPreference && !performanceLock
    }
}

struct SModeOutline<S: InsettableShape>: ViewModifier {
    let shape: S
    /// Nil follows the app's active compute mode. A control that names a
    /// mode itself (the dial) passes its own.
    var isOn: Bool?
    var lineWidth: CGFloat
    /// Clear space between the element's own edge and the rule.
    var gap: CGFloat
    /// The part of the perimeter the rule covers: 1 closes it, the gauge's
    /// open rim is 0.75.
    var sweep: CGFloat
    /// Where the rule starts. Only a circle may turn it: rotating any
    /// other outline would move it off its element.
    var startAngle: Angle
    var delay: Double
    var duration: Double
    /// False where the owner already knows motion is off.
    var motionEnabled: Bool

    @SModeMotion private var motionAllowed
    /// How much of the rule is drawn, 0 to 1.
    @State private var progress: CGFloat = 0
    /// The leading edge: 1 while the rule draws, 0 at rest.
    @State private var spark: Double = 0

    private var on: Bool { isOn ?? Brand.isSModeActive }
    private var animates: Bool { motionEnabled && motionAllowed }

    func body(content: Content) -> some View {
        content
            .overlay {
                let rule = shape.inset(by: -(gap + lineWidth / 2))
                let drawn = sweep * progress
                ZStack {
                    rule.trim(from: 0, to: drawn)
                        .stroke(Brand.sModeRed, style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
                    rule.trim(from: max(0, drawn - Self.sparkLength), to: drawn)
                        .stroke(Brand.sModeSpark, style: StrokeStyle(lineWidth: lineWidth + 0.5, lineCap: .round))
                        .shadow(color: Brand.sModeGlow.opacity(0.45 * spark), radius: 4 * spark)
                        .opacity(spark)
                }
                .rotationEffect(startAngle)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
            }
            .onChange(of: on, initial: true) { was, now in
                // Already in this state when the view appeared (a relaunch
                // in S-Mode), or motion is off: no travel.
                guard animates, was != now else {
                    spark = 0
                    progress = now ? 1 : 0
                    return
                }
                if now {
                    spark = 1
                    withAnimation(SModeIgnition.curve(duration).delay(delay)) { progress = 1 }
                    withAnimation(.easeOut(duration: 0.25).delay(delay + duration)) { spark = 0 }
                } else {
                    spark = 0
                    withAnimation(.easeIn(duration: SModeIgnition.retract)) { progress = 0 }
                }
            }
    }

    /// The leading edge, as a fraction of the perimeter.
    private static var sparkLength: CGFloat { 0.06 }
}

// MARK: - SModeRimTicks
//
// Calibration marks on an S-Mode ring: one short radial tick per stop,
// standing on the rule and pointing out. They land one by one, in order,
// as the rule sweeps past them. Like the rule they are flat vector marks
// in an overlay: nothing at rest, nothing in layout.

struct SModeRimTicks: View {
    /// Where each tick stands along the ring, 0 to 1 of its sweep.
    let fractions: [Double]
    let isOn: Bool
    /// The ring they stand on, as given to `sModeOutline`.
    var ringLineWidth: CGFloat = 1.5
    var ringGap: CGFloat = 2
    var startDegrees: Double = 0
    var sweepDegrees: Double = 360
    var motionEnabled: Bool = true

    @SModeMotion private var motionAllowed
    @State private var shown = false

    private static let size = CGSize(width: 1.5, height: 5)

    var body: some View {
        let animates = motionEnabled && motionAllowed
        ZStack {
            ForEach(Array(fractions.enumerated()), id: \.offset) { index, fraction in
                Capsule(style: .continuous)
                    .fill(Brand.sModeRed)
                    .frame(width: Self.size.width, height: Self.size.height)
                    .scaleEffect(y: shown ? 1 : 0.2, anchor: .bottom)
                    .opacity(shown ? 1 : 0)
                    // Stood at 12 o'clock with its foot on the rule, then
                    // turned to its stop.
                    .frame(maxHeight: .infinity, alignment: .top)
                    .offset(y: -(ringGap + ringLineWidth / 2 + Self.size.height))
                    .rotationEffect(.degrees(startDegrees + sweepDegrees * fraction + 90))
                    .animation(
                        animates
                            ? (shown
                                ? Motion.gaugeTickSpawn.delay(
                                    SModeIgnition.gaugeTicks + Double(index) * Motion.gaugeTickStaggerStep
                                )
                                : .easeIn(duration: SModeIgnition.retract))
                            : nil,
                        value: shown
                    )
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
        .onChange(of: isOn, initial: true) { was, now in
            // Already on when the view appeared: the ticks are simply there.
            var transaction = Transaction()
            transaction.disablesAnimations = was == now
            withTransaction(transaction) { shown = now }
        }
    }
}

extension View {
    /// Draws the S-Mode rule outside `shape`, which is this view's own edge.
    /// See `SModeOutline` for what each parameter means.
    func sModeOutline<S: InsettableShape>(
        _ shape: S,
        isOn: Bool? = nil,
        lineWidth: CGFloat = 1.5,
        gap: CGFloat = 2,
        sweep: CGFloat = 1,
        startAngle: Angle = .zero,
        delay: Double = 0,
        duration: Double = SModeIgnition.draw,
        motionEnabled: Bool = true
    ) -> some View {
        modifier(SModeOutline(
            shape: shape,
            isOn: isOn,
            lineWidth: lineWidth,
            gap: gap,
            sweep: sweep,
            startAngle: startAngle,
            delay: delay,
            duration: duration,
            motionEnabled: motionEnabled
        ))
    }
}
