import SwiftUI
import MTPLXAppCore

// MARK: - SModeRedDialView
//
// The compute mode as a two-detent rotary switch: `Default` on the left in
// steel, `S-Mode` on the right in the S-Mode crimson. It heads the Model
// controls popover and Settings > Model, the same component in both, so the
// most consequential choice in the app is one glance and one click away.
//
// Three ways to turn it, all landing on the same binding:
//   - click the knob (it flips), or drag it left or right;
//   - click a detent's name;
//   - with keyboard focus, the arrow keys pick a side and Space flips.
//
// The whole dial is flat geometry: a hairline bezel, two detent marks, a
// cap and its pointer. Nothing animates on its own. Turning it to S-Mode
// turns the cap once and draws a crimson ring around the bezel, outside
// it, starting at the S-Mode detent (`sModeOutline`); both are skipped
// under Performance mode or Reduce Motion. At rest it is still vector
// geometry and costs nothing while a model streams.
//
// Nothing in the dial changes size when the mode changes: both names are
// set in one weight and one fixed width, and the selection is carried by
// color alone. A weight that followed the selection made the names a
// point or two wider and narrower on every turn.
//
// The dial only edits the binding. What a change does (apply now, or wait
// for Apply + Restart) is the owner's decision.

struct SModeRedDialView: View {
    @Binding var mode: MTPLXComputeMode
    /// Root of the accessibility identifiers: the knob is `<identifier>`,
    /// the detents `<identifier>.default` and `<identifier>.s-mode`.
    let identifier: String
    /// False under Performance mode or Reduce Motion: the cap jumps.
    var motionEnabled: Bool = true
    /// Non-nil when the current model does not support S-Mode. The dial stays
    /// clickable (never silently `.disabled(true)`) so tapping, dragging or
    /// keyboard selection of S-Mode triggers `onUnavailableTap`.
    var sModeUnavailableReason: String? = nil
    /// Invoked whenever the user tries to select S-Mode while unavailable.
    var onUnavailableTap: (() -> Void)? = nil
    /// False while a restart is in progress: ignores duplicate clicks and
    /// keyboard toggles without applying disabled dimming to the dial.
    var isInteractive: Bool = true

    @Environment(\.isEnabled) private var isEnabled
    @FocusState private var knobFocused: Bool
    @State private var hoveredDetent: MTPLXComputeMode?
    @State private var dragNotifiedUnavailable = false

    private static let knobSize: CGFloat = 44
    /// How far the cap sits inside the bezel: the ring the marks live in.
    private static let ringWidth: CGFloat = 7
    /// Both names get the same width, so the knob stays centered between
    /// them in every language.
    private static let labelWidth: CGFloat = 64
    /// A drag this far to one side picks that side.
    private static let dragThreshold: CGFloat = 8
    /// The cap lands on its detent and stays: critically damped, so the
    /// pointer never runs past the mark and comes back.
    static let turn: Animation = .spring(response: 0.26, dampingFraction: 1.0)
    /// One weight for both names, selected or not.
    static let labelFont: Font = .system(size: 12.5, weight: .semibold)
    /// How far outside the bezel the keyboard focus ring sits: clear of the
    /// S-Mode ring, which ends 3.5 pt out.
    private static let focusRingGap: CGFloat = 5

    private var sModeUnavailable: Bool {
        sModeUnavailableReason != nil
    }

    private var displayedMode: MTPLXComputeMode {
        sModeUnavailable ? .lossless : mode
    }

    var body: some View {
        HStack(spacing: 10) {
            detentLabel(.lossless)
            knob
            detentLabel(.smodeStandard)
        }
        .opacity(isEnabled ? 1 : 0.5)
        .allowsHitTesting(isInteractive)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(tr("Compute Mode"))
    }

    // MARK: Geometry

    /// Where the pointer rests for a mode, measured from straight up.
    static func angle(for mode: MTPLXComputeMode) -> Angle {
        .degrees(mode.isSMode ? 45 : -45)
    }

    /// The color a mode is named in: steel for Default, crimson for S-Mode.
    /// Fixed per detent, whichever mode the rest of the app is themed for.
    static func tint(for mode: MTPLXComputeMode) -> Color {
        mode.isSMode ? Brand.sModeRed : Brand.steel
    }

    /// The side a horizontal drag picks, or nil inside the dead zone.
    static func detent(forDragTranslation width: CGFloat) -> MTPLXComputeMode? {
        if width >= dragThreshold { return .smodeStandard }
        if width <= -dragThreshold { return .lossless }
        return nil
    }

    /// Pure transition rule for tests and interaction handlers.
    static func resolveSelection(
        current: MTPLXComputeMode,
        target: MTPLXComputeMode,
        unavailable: Bool
    ) -> (next: MTPLXComputeMode?, blocked: Bool) {
        if target.isSMode, unavailable {
            return (nil, true)
        }
        let displayed: MTPLXComputeMode = unavailable ? .lossless : current
        guard target != displayed else { return (nil, false) }
        return (target, false)
    }

    // MARK: Knob

    private var knob: some View {
        let active = displayedMode
        return ZStack {
            // Bezel: the recess the cap turns in.
            Circle()
                .fill(Brand.wash.opacity(0.05))
                .overlay {
                    Circle().strokeBorder(Brand.separatorStrong, lineWidth: Brand.hairline)
                }
            // One mark per detent; the one in force takes its mode's color.
            ForEach(MTPLXComputeMode.allCases, id: \.self) { detent in
                let muted = detent.isSMode && sModeUnavailable
                Capsule(style: .continuous)
                    .fill(
                        detent == active
                            ? Self.tint(for: detent)
                            : Brand.typeTertiary.opacity(muted ? 0.42 : 1)
                    )
                    .frame(width: 2, height: 4)
                    .offset(y: -(Self.knobSize / 2 - Self.ringWidth / 2))
                    .rotationEffect(Self.angle(for: detent))
            }
            // Cap and pointer. The pointer is the only part that turns.
            Circle()
                .fill(Brand.raisedSurface)
                .overlay {
                    Circle().strokeBorder(Self.tint(for: active).opacity(0.6), lineWidth: Brand.hairlineStrong)
                }
                .overlay(alignment: .top) {
                    Capsule(style: .continuous)
                        .fill(Self.tint(for: active))
                        .frame(width: 2.5, height: 9)
                        .padding(.top, 3.5)
                }
                .padding(Self.ringWidth)
                .rotationEffect(Self.angle(for: active))
        }
        .frame(width: Self.knobSize, height: Self.knobSize)
        // The S-Mode ring follows the dial's own mode, so it answers the
        // click that turned it. It starts at the S-Mode detent.
        .sModeOutline(
            Circle(),
            isOn: active.isSMode,
            startAngle: Self.angle(for: .smodeStandard) - .degrees(90),
            motionEnabled: motionEnabled
        )
        // Keyboard focus, in the app's own ink. Drawn outside the bezel in
        // an overlay, so it changes no layout.
        .overlay {
            Circle()
                .strokeBorder(Brand.typeHi.opacity(knobFocused ? 0.85 : 0), lineWidth: 1.5)
                .padding(-(Self.focusRingGap + 1.5))
                .allowsHitTesting(false)
        }
        .contentShape(Circle())
        .help(sModeUnavailableReason ?? "")
        .animation(motionEnabled ? Self.turn : nil, value: active)
        .onTapGesture { select(active.isSMode ? .lossless : .smodeStandard) }
        .gesture(
            DragGesture(minimumDistance: 4)
                .onChanged { drag in
                    if let detent = Self.detent(forDragTranslation: drag.translation.width) {
                        if detent.isSMode, sModeUnavailable {
                            guard !dragNotifiedUnavailable else { return }
                            dragNotifiedUnavailable = true
                        }
                        select(detent)
                    }
                }
                .onEnded { _ in
                    dragNotifiedUnavailable = false
                }
        )
        // Keyboard focus only: a click turns the dial and does not take
        // focus, and the system's accent-colored ring is never drawn.
        .focusable(interactions: .activate)
        .focusEffectDisabled()
        .focused($knobFocused)
        .onKeyPress(.leftArrow) { select(.lossless); return .handled }
        .onKeyPress(.rightArrow) { select(.smodeStandard); return .handled }
        .onKeyPress(.space) { select(active.isSMode ? .lossless : .smodeStandard); return .handled }
        .accessibilityElement()
        .accessibilityLabel(tr("S-Mode Dial"))
        .accessibilityValue(active.title)
        .accessibilityHint(sModeUnavailableReason ?? "")
        .accessibilityAddTraits(.isButton)
        .accessibilityAction { select(active.isSMode ? .lossless : .smodeStandard) }
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: select(.smodeStandard)
            case .decrement: select(.lossless)
            @unknown default: break
            }
        }
        .accessibilityIdentifier(identifier)
    }

    // MARK: Detent names

    private func detentLabel(_ detent: MTPLXComputeMode) -> some View {
        let muted = detent.isSMode && sModeUnavailable
        let selected = detent == displayedMode
        return Button {
            select(detent)
        } label: {
            Text(detent.title)
                .font(Self.labelFont)
                .foregroundStyle(
                    selected
                        ? Brand.typeHi
                        : (!muted && hoveredDetent == detent ? Brand.typeBody : Brand.typeSecondary)
                )
                .opacity(muted ? 0.42 : 1)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .frame(width: Self.labelWidth, alignment: detent.isSMode ? .leading : .trailing)
                .frame(height: Self.knobSize)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(muted ? (sModeUnavailableReason ?? "") : "")
        .onHover { hoveredDetent = $0 ? detent : (hoveredDetent == detent ? nil : hoveredDetent) }
        .accessibilityLabel(detent.title)
        .accessibilityHint(muted ? (sModeUnavailableReason ?? "") : "")
        .accessibilityAddTraits(selected ? [.isSelected] : [])
        .accessibilityIdentifier("\(identifier).\(detent.isSMode ? "s-mode" : "default")")
    }

    private func select(_ next: MTPLXComputeMode) {
        guard isEnabled, isInteractive else { return }
        let resolution = Self.resolveSelection(
            current: mode,
            target: next,
            unavailable: sModeUnavailable
        )
        if resolution.blocked {
            Haptics.tick(.alignment)
            onUnavailableTap?()
            return
        }
        guard let accepted = resolution.next else { return }
        Haptics.tick(.levelChange)
        mode = accepted
    }
}
