import AppKit
import MTPLXAppCore
import SwiftUI

// MARK: - SModeDialPalette
//
// Calibrated appearance-aware color system for the S-Mode Color Red Dial.
// Designed for MTPLX's Jet Chrome (dark) and Cream (light) looks:
//   - Off (0°):        cool neutral brushed graphite/aluminum, zero red wash
//   - S-Mode (+45°):   warm glowing crimson red arc & anodized crimson accent
//   - Extreme (+90°):  deep saturated danger scarlet ring & unmistakable red dial
//
// Every text/accent tone holds >= 5.0:1 contrast (WCAG AA+) on all card surfaces
// in both Dark and Light appearances (guarded by SModeAndRuntimeReceiptHostTests).

struct SModeDialPalette: Sendable {
    let offKnobTop: BrandPalette.Tone
    let offKnobBottom: BrandPalette.Tone
    let offRim: BrandPalette.Tone
    let offIndicator: BrandPalette.Tone

    let standardRed: BrandPalette.Tone
    let standardRedGlow: BrandPalette.Tone
    let standardKnobTop: BrandPalette.Tone
    let standardKnobBottom: BrandPalette.Tone

    let extremeRed: BrandPalette.Tone
    let extremeRedDeep: BrandPalette.Tone
    let extremeRedHighlight: BrandPalette.Tone
    let extremeKnobTop: BrandPalette.Tone
    let extremeKnobBottom: BrandPalette.Tone
    let extremeIndicator: BrandPalette.Tone

    let wellInner: BrandPalette.Tone
    let wellOuter: BrandPalette.Tone

    let glowOpacityStandard: Double
    let glowOpacityExtreme: Double
    let cardTintOpacityStandard: Double
    let cardTintOpacityExtreme: Double

    static let dark = SModeDialPalette(
        offKnobTop: BrandPalette.Tone(0x2A2D31),
        offKnobBottom: BrandPalette.Tone(0x16181B),
        offRim: BrandPalette.Tone(0x98A0A8),
        offIndicator: BrandPalette.Tone(0xDCE3E8),
        standardRed: BrandPalette.Tone(0xF25555),
        standardRedGlow: BrandPalette.Tone(0xFF3B30),
        standardKnobTop: BrandPalette.Tone(0x361719),
        standardKnobBottom: BrandPalette.Tone(0x1B0C0D),
        extremeRed: BrandPalette.Tone(0xFF4545),
        extremeRedDeep: BrandPalette.Tone(0xCC1620),
        extremeRedHighlight: BrandPalette.Tone(0xFF7A7A),
        extremeKnobTop: BrandPalette.Tone(0x8C161E),
        extremeKnobBottom: BrandPalette.Tone(0x460A0F),
        extremeIndicator: BrandPalette.Tone(0xFFF5F5),
        wellInner: BrandPalette.Tone(0x09090A),
        wellOuter: BrandPalette.Tone(0x18181A),
        glowOpacityStandard: 0.24,
        glowOpacityExtreme: 0.44,
        cardTintOpacityStandard: 0.065,
        cardTintOpacityExtreme: 0.11
    )

    static let light = SModeDialPalette(
        offKnobTop: BrandPalette.Tone(0xFAF7F0),
        offKnobBottom: BrandPalette.Tone(0xE3DDD1),
        offRim: BrandPalette.Tone(0x6D665C),
        offIndicator: BrandPalette.Tone(0x373E44),
        standardRed: BrandPalette.Tone(0xC42323),
        standardRedGlow: BrandPalette.Tone(0xDC2626),
        standardKnobTop: BrandPalette.Tone(0xFBF0EC),
        standardKnobBottom: BrandPalette.Tone(0xEED5CE),
        extremeRed: BrandPalette.Tone(0xB30F1B),
        extremeRedDeep: BrandPalette.Tone(0x8C0B15),
        extremeRedHighlight: BrandPalette.Tone(0xE53935),
        extremeKnobTop: BrandPalette.Tone(0xC41C26),
        extremeKnobBottom: BrandPalette.Tone(0x8E0D16),
        extremeIndicator: BrandPalette.Tone(0xFFFFFF),
        wellInner: BrandPalette.Tone(0xEAE3D4),
        wellOuter: BrandPalette.Tone(0xFBF7EE),
        glowOpacityStandard: 0.13,
        glowOpacityExtreme: 0.24,
        cardTintOpacityStandard: 0.045,
        cardTintOpacityExtreme: 0.08
    )

    static func current(for colorScheme: ColorScheme) -> SModeDialPalette {
        colorScheme == .dark ? .dark : .light
    }

    func accentColor(for mode: MTPLXComputeMode) -> Color {
        switch mode {
        case .lossless:
            return Color(nsColor: offRim.nsColor)
        case .smodeStandard:
            return Color(nsColor: standardRed.nsColor)
        case .smodeExtreme:
            return Color(nsColor: extremeRed.nsColor)
        }
    }
}

// MARK: - SModeDialStyle

enum SModeDialStyle: Sendable {
    /// Sleek full-width hardware instrument strip for the Live dashboard.
    case dashboard
    /// Showcase layout for Settings > Model > Speed and quality.
    case settings
    /// Compact control for the 340pt Model Controls popover.
    case compact
}

// MARK: - SModeRedDialView

/// Tactile, physical-feel 3-detent circular rotary Red Dial for MTPLX's
/// opt-in S-Mode compute engine:
///   - Left   (0°):   Off (Lossless — Default)
///   - Center (+45°): S-Mode (Turbo — Rotated INT8 KV + QSA, `--s-mode`)
///   - Right  (+90°): S-Mode Extreme (Max Danger Red, `--s-mode=extreme`)
///
/// Supports direct rotary drag, clickable detent pills, keyboard arrow stepping,
/// and VoiceOver adjustable actions with `.levelChange` trackpad haptic clicks.
struct SModeRedDialView: View {
    let selection: MTPLXComputeMode
    let style: SModeDialStyle
    /// Optional container width (handed down by `LiveTab` just like `TileRow`)
    /// so wide layouts stay on one steady horizontal row across all 3 states
    /// without ever jumping vertically when switching detents.
    var availableWidth: CGFloat? = nil
    var pending: Bool = false
    var disabled: Bool = false
    var motionEnabled: Bool = true
    let onSelect: (MTPLXComputeMode) -> Void

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var systemReduceMotion

    init(
        selection: MTPLXComputeMode,
        style: SModeDialStyle = .dashboard,
        availableWidth: CGFloat? = nil,
        pending: Bool = false,
        disabled: Bool = false,
        motionEnabled: Bool = true,
        onSelect: @escaping (MTPLXComputeMode) -> Void
    ) {
        self.selection = selection
        self.style = style
        self.availableWidth = availableWidth
        self.pending = pending
        self.disabled = disabled
        self.motionEnabled = motionEnabled
        self.onSelect = onSelect
    }

    init(
        selection: Binding<MTPLXComputeMode>,
        style: SModeDialStyle = .settings,
        availableWidth: CGFloat? = nil,
        pending: Bool = false,
        disabled: Bool = false,
        motionEnabled: Bool = true
    ) {
        self.init(
            selection: selection.wrappedValue,
            style: style,
            availableWidth: availableWidth,
            pending: pending,
            disabled: disabled,
            motionEnabled: motionEnabled,
            onSelect: { selection.wrappedValue = $0 }
        )
    }

    private var effectiveMotion: Bool {
        motionEnabled && !systemReduceMotion
    }

    private var palette: SModeDialPalette {
        SModeDialPalette.current(for: colorScheme)
    }

    private var isInteractive: Bool {
        !disabled && !pending
    }

    var body: some View {
        Group {
            switch style {
            case .dashboard:
                dashboardBody
            case .settings:
                settingsBody
            case .compact:
                compactBody
            }
        }
        .opacity(disabled ? 0.55 : 1.0)
    }

    // MARK: - Dashboard layout (LiveTab)

    private var dashboardStacksVertically: Bool {
        if let availableWidth {
            return availableWidth < 540
        }
        return false
    }

    private var dashboardBody: some View {
        Group {
            if dashboardStacksVertically {
                VStack(alignment: .leading, spacing: 12) {
                    HStack(alignment: .center, spacing: 14) {
                        rotaryDial(knobDiameter: 52)
                        dashboardCopy
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    HStack(spacing: 8) {
                        detentStrip(compact: false)
                        Spacer(minLength: 0)
                        pendingSlot
                    }
                }
            } else {
                HStack(alignment: .center, spacing: 18) {
                    rotaryDial(knobDiameter: 56)
                    dashboardCopy
                        .frame(maxWidth: .infinity, alignment: .leading)
                    HStack(spacing: 8) {
                        pendingSlot
                        detentStrip(compact: false)
                            .fixedSize()
                    }
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(dashboardSurface)
    }

    private var dashboardCopy: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Text(tr("S-Mode").uppercased())
                    .font(.system(size: 10, weight: .heavy, design: .monospaced))
                    .tracking(2.0)
                    .foregroundStyle(selection.isSMode ? palette.accentColor(for: selection) : Brand.typeTertiary)
                modeBadge(for: selection)
                if let flag = selection.cliFlagDisplay {
                    flagChip(flag, isActiveSMode: true)
                }
            }
            Text(Self.tradeOffCopy(for: selection))
                .font(.system(size: 11.5, weight: .regular))
                .foregroundStyle(Brand.typeSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var dashboardSurface: some View {
        let shape = RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
        let tintColor: Color = {
            switch selection {
            case .lossless:
                return .clear
            case .smodeStandard:
                return Color(nsColor: palette.standardRedGlow.nsColor)
                    .opacity(palette.cardTintOpacityStandard)
            case .smodeExtreme:
                return Color(nsColor: palette.extremeRed.nsColor)
                    .opacity(palette.cardTintOpacityExtreme)
            }
        }()
        let borderColor: Color = {
            switch selection {
            case .lossless:
                return Brand.separator
            case .smodeStandard:
                return Color(nsColor: palette.standardRed.nsColor).opacity(0.45)
            case .smodeExtreme:
                return Color(nsColor: palette.extremeRed.nsColor).opacity(0.75)
            }
        }()
        let borderWidth: CGFloat = selection == .smodeExtreme ? 1.25 : (selection == .smodeStandard ? 1.0 : Brand.hairline)

        return shape
            .fill(Brand.cardSurface)
            .overlay(shape.fill(tintColor))
            .overlay(shape.strokeBorder(borderColor, lineWidth: borderWidth))
            .shadow(
                color: selection == .smodeExtreme
                    ? Color(nsColor: palette.extremeRed.nsColor).opacity(colorScheme == .dark ? 0.18 : 0.10)
                    : Brand.Elevation.low.color,
                radius: selection == .smodeExtreme ? 12 : Brand.Elevation.low.radius,
                x: 0,
                y: Brand.Elevation.low.y
            )
            .animation(effectiveMotion ? .smooth(duration: 0.28) : nil, value: selection)
    }

    // MARK: - Settings layout (SettingsTab > Model > Speed and quality)

    private var settingsBody: some View {
        VStack(alignment: .leading, spacing: 12) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 20) {
                    rotaryDial(knobDiameter: 68)
                    settingsDetails
                        .frame(minWidth: 260, maxWidth: .infinity, alignment: .leading)
                }

                VStack(alignment: .leading, spacing: 14) {
                    HStack(spacing: 14) {
                        rotaryDial(knobDiameter: 60)
                        VStack(alignment: .leading, spacing: 5) {
                            modeBadge(for: selection)
                            flagChip(
                                selection.cliFlagDisplay ?? tr("Default (no flag)"),
                                isActiveSMode: selection.isSMode
                            )
                        }
                        Spacer(minLength: 0)
                    }
                    detentCards
                    Text(Self.tradeOffCopy(for: selection))
                        .font(.system(size: 11.5))
                        .foregroundStyle(Brand.typeSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(settingsWell)
    }

    private var settingsDetails: some View {
        VStack(alignment: .leading, spacing: 10) {
            detentCards

            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(Self.tradeOffCopy(for: selection))
                    .font(.system(size: 11.5))
                    .foregroundStyle(Brand.typeSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 8)
                flagChip(
                    selection.cliFlagDisplay ?? tr("Default (no flag)"),
                    isActiveSMode: selection.isSMode
                )
            }
        }
    }

    private var detentCards: some View {
        HStack(spacing: 8) {
            ForEach(MTPLXComputeMode.allCases, id: \.self) { mode in
                settingsDetentButton(for: mode)
            }
        }
    }

    private func settingsDetentButton(for mode: MTPLXComputeMode) -> some View {
        let selected = mode == selection
        let accent = palette.accentColor(for: mode)
        let fill: Color = {
            guard selected else { return Brand.wash.opacity(0.03) }
            switch mode {
            case .lossless:
                return Brand.wash.opacity(colorScheme == .dark ? 0.10 : 0.08)
            case .smodeStandard:
                return Color(nsColor: palette.standardRedGlow.nsColor).opacity(colorScheme == .dark ? 0.20 : 0.11)
            case .smodeExtreme:
                return Color(nsColor: palette.extremeRed.nsColor).opacity(colorScheme == .dark ? 0.28 : 0.14)
            }
        }()
        let border: Color = {
            guard selected else { return Brand.separator }
            switch mode {
            case .lossless:
                return Brand.separatorStrong
            case .smodeStandard:
                return Color(nsColor: palette.standardRed.nsColor).opacity(0.75)
            case .smodeExtreme:
                return Color(nsColor: palette.extremeRed.nsColor).opacity(0.95)
            }
        }()

        return Button {
            selectMode(mode)
        } label: {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 5) {
                    Image(systemName: Self.symbolName(for: mode))
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(selected ? (mode.isSMode ? accent : Brand.typeHi) : Brand.typeTertiary)
                    Text(Self.shortDetentTitle(for: mode))
                        .font(.system(size: 11.5, weight: .bold, design: .rounded))
                        .foregroundStyle(selected ? (mode.isSMode ? accent : Brand.typeHi) : Brand.typeBody)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                    Spacer(minLength: 2)
                    Text(verbatim: Self.angleCaption(for: mode))
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(selected ? (mode.isSMode ? accent : Brand.typeSecondary) : Brand.typeTertiary)
                        .monospacedDigit()
                }
                Text(Self.subtitleTag(for: mode))
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(selected ? Brand.typeSecondary : Brand.typeTertiary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                    .fill(fill)
                    .overlay(
                        RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                            .strokeBorder(border, lineWidth: selected ? 1.25 : Brand.hairline)
                    )
            )
            .contentShape(RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous))
        }
        .buttonStyle(.plain)
        .disabled(!isInteractive)
        .accessibilityLabel(Self.fullModeTitle(for: mode))
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private var settingsWell: some View {
        let shape = RoundedRectangle(cornerRadius: 10, style: .continuous)
        let border: Color = {
            switch selection {
            case .lossless:
                return Brand.separator
            case .smodeStandard:
                return Color(nsColor: palette.standardRed.nsColor).opacity(0.42)
            case .smodeExtreme:
                return Color(nsColor: palette.extremeRed.nsColor).opacity(0.72)
            }
        }()
        let tint: Color = {
            switch selection {
            case .lossless:
                return .clear
            case .smodeStandard:
                return Color(nsColor: palette.standardRedGlow.nsColor).opacity(palette.cardTintOpacityStandard)
            case .smodeExtreme:
                return Color(nsColor: palette.extremeRed.nsColor).opacity(palette.cardTintOpacityExtreme)
            }
        }()

        return shape
            .fill(Brand.bgInner.opacity(colorScheme == .dark ? 0.72 : 0.85))
            .overlay(shape.fill(tint))
            .overlay(shape.strokeBorder(border, lineWidth: selection.isSMode ? 1.0 : Brand.hairline))
            .animation(effectiveMotion ? .smooth(duration: 0.25) : nil, value: selection)
    }

    // MARK: - Compact layout (InferenceParamsOverlay)

    private var compactBody: some View {
        HStack(alignment: .center, spacing: 14) {
            rotaryDial(knobDiameter: 48)
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    modeBadge(for: selection)
                    if let flag = selection.cliFlagDisplay {
                        flagChip(flag, isActiveSMode: true)
                    }
                    Spacer(minLength: 0)
                }
                detentStrip(compact: true)
                Text(Self.tradeOffCopy(for: selection))
                    .font(.caption2)
                    .foregroundStyle(Brand.typeTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: - Shared subviews

    private func rotaryDial(knobDiameter: CGFloat) -> some View {
        SModeRotaryKnob(
            selection: selection,
            knobDiameter: knobDiameter,
            palette: palette,
            motionEnabled: effectiveMotion,
            isInteractive: isInteractive,
            onSelect: { mode, haptic in
                selectMode(mode, haptic: haptic)
            }
        )
    }

    private func detentStrip(compact: Bool) -> some View {
        HStack(spacing: compact ? 3 : 4) {
            ForEach(MTPLXComputeMode.allCases, id: \.self) { mode in
                let selected = mode == selection
                let accent = palette.accentColor(for: mode)
                let bg: Color = {
                    guard selected else { return .clear }
                    switch mode {
                    case .lossless:
                        return Brand.wash.opacity(colorScheme == .dark ? 0.14 : 0.10)
                    case .smodeStandard:
                        return Color(nsColor: palette.standardRedGlow.nsColor).opacity(colorScheme == .dark ? 0.24 : 0.14)
                    case .smodeExtreme:
                        return Color(nsColor: palette.extremeRed.nsColor).opacity(colorScheme == .dark ? 0.34 : 0.18)
                    }
                }()
                let stroke: Color = {
                    guard selected else { return .clear }
                    switch mode {
                    case .lossless:
                        return Brand.separatorStrong
                    case .smodeStandard:
                        return Color(nsColor: palette.standardRed.nsColor).opacity(0.70)
                    case .smodeExtreme:
                        return Color(nsColor: palette.extremeRed.nsColor).opacity(0.92)
                    }
                }()

                Button {
                    selectMode(mode)
                } label: {
                    HStack(spacing: 4) {
                        if mode.isSMode {
                            Image(systemName: Self.symbolName(for: mode))
                                .font(.system(size: compact ? 8.5 : 9.5, weight: .bold))
                                .foregroundStyle(selected ? accent : Brand.typeTertiary)
                        }
                        Text(Self.shortDetentTitle(for: mode))
                            .font(.system(size: compact ? 10.5 : 11, weight: selected ? .bold : .semibold, design: .rounded))
                            .foregroundStyle(selected ? (mode.isSMode ? accent : Brand.typeHi) : Brand.typeSecondary)
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                    }
                    .padding(.horizontal, compact ? 7 : 10)
                    .padding(.vertical, compact ? 5 : 6)
                    .frame(maxWidth: compact ? .infinity : nil)
                    .background(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(bg)
                            .overlay(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .strokeBorder(stroke, lineWidth: selected ? 1.0 : 0)
                            )
                    )
                    .contentShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
                .buttonStyle(.plain)
                .disabled(!isInteractive)
                .accessibilityLabel(Self.fullModeTitle(for: mode))
                .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
        .padding(3)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Brand.wash.opacity(0.04))
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Brand.separator, lineWidth: Brand.hairline)
                )
        )
    }

    private func modeBadge(for mode: MTPLXComputeMode) -> some View {
        let accent = palette.accentColor(for: mode)
        let fg: Color = mode.isSMode ? accent : Brand.typeSecondary
        let bg: Color = {
            switch mode {
            case .lossless:
                return Brand.wash.opacity(0.06)
            case .smodeStandard:
                return Color(nsColor: palette.standardRedGlow.nsColor).opacity(colorScheme == .dark ? 0.16 : 0.10)
            case .smodeExtreme:
                return Color(nsColor: palette.extremeRed.nsColor).opacity(colorScheme == .dark ? 0.24 : 0.14)
            }
        }()

        return HStack(spacing: 4) {
            Image(systemName: Self.symbolName(for: mode))
                .font(.system(size: 9, weight: .bold))
            Text(Self.subtitleTag(for: mode))
                .font(.system(size: 10, weight: .bold, design: .rounded))
                .lineLimit(1)
        }
        .foregroundStyle(fg)
        .padding(.horizontal, 7)
        .padding(.vertical, 2.5)
        .background(
            Capsule(style: .continuous)
                .fill(bg)
                .overlay(
                    Capsule(style: .continuous)
                        .strokeBorder(
                            mode.isSMode ? accent.opacity(0.45) : Brand.separator,
                            lineWidth: Brand.hairline
                        )
                )
        )
    }

    private func flagChip(_ text: String, isActiveSMode: Bool) -> some View {
        Text(verbatim: text)
            .font(.system(size: 10, weight: .semibold, design: .monospaced))
            .foregroundStyle(isActiveSMode ? palette.accentColor(for: selection) : Brand.typeTertiary)
            .lineLimit(1)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(
                RoundedRectangle(cornerRadius: 4, style: .continuous)
                    .fill(Brand.wash.opacity(0.05))
                    .overlay(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .strokeBorder(Brand.separator, lineWidth: Brand.hairline)
                    )
            )
    }

    private var pendingSlot: some View {
        HStack(spacing: 5) {
            if pending {
                ProgressView()
                    .controlSize(.small)
                    .scaleEffect(0.68)
                Text(tr("Restarting…"))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(Brand.typeSecondary)
                    .lineLimit(1)
            }
        }
        .frame(minWidth: pending ? 86 : 0, alignment: .trailing)
    }

    private func selectMode(_ mode: MTPLXComputeMode, haptic: Bool = true) {
        guard isInteractive, mode != selection else { return }
        if haptic {
            Haptics.tick(.levelChange)
        }
        onSelect(mode)
    }

    // MARK: - Localized Copy Helpers

    static func shortDetentTitle(for mode: MTPLXComputeMode) -> String {
        switch mode {
        case .lossless: return tr("Off")
        case .smodeStandard: return tr("S-Mode")
        case .smodeExtreme: return tr("Extreme")
        }
    }

    static func fullModeTitle(for mode: MTPLXComputeMode) -> String {
        switch mode {
        case .lossless: return tr("Off (Lossless)")
        case .smodeStandard: return tr("S-Mode Standard")
        case .smodeExtreme: return tr("S-Mode Extreme")
        }
    }

    static func subtitleTag(for mode: MTPLXComputeMode) -> String {
        switch mode {
        case .lossless: return tr("Lossless")
        case .smodeStandard: return tr("Turbo")
        case .smodeExtreme: return tr("Max Danger")
        }
    }

    static func tradeOffCopy(for mode: MTPLXComputeMode) -> String {
        switch mode {
        case .lossless:
            return tr("Exact lossless output. Default — no approximation.")
        case .smodeStandard:
            return tr("Rotated INT8 KV + QSA. Faster long-context and ~2× less KV RAM, with slight approximation.")
        case .smodeExtreme:
            return tr("Maximum speed and lowest KV RAM. Highest approximation — verify critical output.")
        }
    }

    static func symbolName(for mode: MTPLXComputeMode) -> String {
        switch mode {
        case .lossless: return "checkmark.shield"
        case .smodeStandard: return "bolt.fill"
        case .smodeExtreme: return "flame.fill"
        }
    }

    static func angleCaption(for mode: MTPLXComputeMode) -> String {
        switch mode {
        case .lossless: return "0°"
        case .smodeStandard: return "+45°"
        case .smodeExtreme: return "+90°"
        }
    }
}

// MARK: - SModeRotaryKnob

/// Physical-feel circular rotary dial with a 90° top-crown precision scale
/// (`0°` Left → `+45°` Center → `+90°` Right), radial tick marks, glowing
/// crimson/scarlet arc, machined metallic/anodized knob, and live drag +
/// keyboard + VoiceOver support.
private struct SModeRotaryKnob: View {
    let selection: MTPLXComputeMode
    let knobDiameter: CGFloat
    let palette: SModeDialPalette
    let motionEnabled: Bool
    let isInteractive: Bool
    let onSelect: (MTPLXComputeMode, Bool) -> Void

    @Environment(\.colorScheme) private var colorScheme
    @State private var liveDragAngle: Double? = nil
    @State private var dragStartAngle: Double = 0
    @State private var dragUsesRadialTracking: Bool = false
    @State private var lastHapticDetent: MTPLXComputeMode? = nil
    @State private var hovering: Bool = false
    @FocusState private var isFocused: Bool

    private var frameSize: CGFloat { knobDiameter + 26 }

    /// Displayed angle in `0°...90°` (follows finger/pointer during drag,
    /// springs smoothly to the exact detent angle at rest).
    private var displayedAngle: Double {
        liveDragAngle ?? selection.detentAngleDegrees
    }

    /// Preview mode while dragging, or committed selection at rest.
    private var displayedMode: MTPLXComputeMode {
        if let liveDragAngle {
            return MTPLXComputeMode.fromDetentAngle(liveDragAngle)
        }
        return selection
    }

    private var springAnimation: Animation? {
        guard motionEnabled, liveDragAngle == nil else { return nil }
        return .spring(response: 0.28, dampingFraction: 0.72)
    }

    var body: some View {
        ZStack {
            // 1. State-driven red ambient bloom behind the bezel
            ambientGlow

            // 2. Recessed outer housing, radial tick marks, and glowing red arc
            scaleArcCanvas

            // 3. Physical machined rotary knob + rotating precision needle
            knobAssembly
        }
        .frame(width: frameSize, height: frameSize)
        // Instrument dial always sweeps clockwise Left (0°) → Center (+45°) → Right (+90°),
        // even when app text runs right-to-left (Arabic), matching GaugeView.
        .environment(\.layoutDirection, .leftToRight)
        .contentShape(Circle())
        .scaleEffect(hovering && isInteractive && liveDragAngle == nil ? 1.03 : 1.0)
        .animation(motionEnabled ? Motion.controlHoverSpring : nil, value: hovering)
        .animation(springAnimation, value: displayedAngle)
        .animation(motionEnabled ? .smooth(duration: 0.22) : nil, value: displayedMode)
        .onHover { hovering = $0 }
        .gesture(dialGesture)
        .focusable(isInteractive)
        .focused($isFocused)
        .overlay {
            if isFocused {
                Circle()
                    .strokeBorder(
                        displayedMode.isSMode
                            ? palette.accentColor(for: displayedMode)
                            : Brand.accentChrome,
                        lineWidth: 2.0
                    )
                    .padding(1)
            }
        }
        .onKeyPress(.leftArrow) {
            step(by: -1)
            return .handled
        }
        .onKeyPress(.downArrow) {
            step(by: -1)
            return .handled
        }
        .onKeyPress(.rightArrow) {
            step(by: 1)
            return .handled
        }
        .onKeyPress(.upArrow) {
            step(by: 1)
            return .handled
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(tr("S-Mode Red Dial"))
        .accessibilityValue(SModeRedDialView.fullModeTitle(for: selection))
        .accessibilityHint(tr("Turn clockwise for S-Mode or S-Mode Extreme. Strictly off (lossless) by default."))
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment:
                step(by: 1)
            case .decrement:
                step(by: -1)
            @unknown default:
                break
            }
        }
    }

    // MARK: - Ambient Glow

    private var ambientGlow: some View {
        let glowColor: Color = {
            switch displayedMode {
            case .lossless:
                return .clear
            case .smodeStandard:
                return Color(nsColor: palette.standardRedGlow.nsColor)
            case .smodeExtreme:
                return Color(nsColor: palette.extremeRed.nsColor)
            }
        }()
        let glowOpacity: Double = {
            switch displayedMode {
            case .lossless:
                return 0
            case .smodeStandard:
                return palette.glowOpacityStandard
            case .smodeExtreme:
                return palette.glowOpacityExtreme
            }
        }()

        return Circle()
            .fill(
                RadialGradient(
                    colors: [
                        glowColor.opacity(glowOpacity),
                        glowColor.opacity(glowOpacity * 0.35),
                        .clear,
                    ],
                    center: .center,
                    startRadius: knobDiameter * 0.25,
                    endRadius: frameSize * 0.56
                )
            )
            .allowsHitTesting(false)
    }

    // MARK: - Precision Arc & Radial Ticks

    private var scaleArcCanvas: some View {
        let angle = displayedAngle
        let mode = displayedMode
        let isDark = colorScheme == .dark
        let standardRed = Color(nsColor: palette.standardRed.nsColor)
        let standardGlow = Color(nsColor: palette.standardRedGlow.nsColor)
        let extremeRed = Color(nsColor: palette.extremeRed.nsColor)
        let offRim = Color(nsColor: palette.offRim.nsColor)

        return Canvas { context, size in
            let center = CGPoint(x: size.width / 2, y: size.height / 2)
            let knobRadius = knobDiameter / 2
            let trackRadius = knobRadius + 7.5
            let startDeg = 225.0 // 10:30 (Left / 0°)
            let endDeg = 315.0   // 1:30  (Right / +90°)

            func polar(_ relativeDeg: Double, _ r: Double) -> CGPoint {
                let rad = (startDeg + relativeDeg) * .pi / 180.0
                return CGPoint(
                    x: center.x + r * cos(rad),
                    y: center.y + r * sin(rad)
                )
            }

            // Recessed subtle circular housing well
            let wellRect = CGRect(
                x: center.x - knobRadius - 3.5,
                y: center.y - knobRadius - 3.5,
                width: (knobRadius + 3.5) * 2,
                height: (knobRadius + 3.5) * 2
            )
            context.fill(
                Path(ellipseIn: wellRect),
                with: .radialGradient(
                    Gradient(colors: [
                        Color(nsColor: palette.wellInner.nsColor),
                        Color(nsColor: palette.wellOuter.nsColor),
                    ]),
                    center: center,
                    startRadius: knobRadius * 0.65,
                    endRadius: knobRadius + 4.0
                )
            )

            // Base scale groove (0° → +90°)
            var baseTrack = Path()
            baseTrack.addArc(
                center: center,
                radius: trackRadius,
                startAngle: .degrees(startDeg),
                endAngle: .degrees(endDeg),
                clockwise: false
            )
            context.stroke(
                baseTrack,
                with: .color(Brand.wash.opacity(isDark ? 0.13 : 0.12)),
                style: StrokeStyle(lineWidth: 3.5, lineCap: .round)
            )

            // Subtle redline zone cue along the +45°..+90° upper-right track even when Off
            var redZoneHint = Path()
            redZoneHint.addArc(
                center: center,
                radius: trackRadius,
                startAngle: .degrees(startDeg + 45.0),
                endAngle: .degrees(endDeg),
                clockwise: false
            )
            context.stroke(
                redZoneHint,
                with: .color(extremeRed.opacity(mode == .lossless ? (isDark ? 0.24 : 0.22) : 0.0)),
                style: StrokeStyle(lineWidth: 2.0, lineCap: .round)
            )

            // Active illuminated red arc from 0° to displayedAngle
            if angle > 0.5 {
                var activeArc = Path()
                activeArc.addArc(
                    center: center,
                    radius: trackRadius,
                    startAngle: .degrees(startDeg),
                    endAngle: .degrees(startDeg + angle),
                    clockwise: false
                )

                // Soft under-glow
                context.drawLayer { layer in
                    layer.addFilter(.blur(radius: mode == .smodeExtreme ? 4.5 : 3.0))
                    layer.stroke(
                        activeArc,
                        with: .color(
                            (mode == .smodeExtreme ? extremeRed : standardGlow)
                                .opacity(isDark ? 0.65 : 0.35)
                        ),
                        style: StrokeStyle(lineWidth: 6.0, lineCap: .round)
                    )
                }

                // Crisp foreground crimson → scarlet sweep
                let arcGradient = Gradient(colors: [
                    standardRed,
                    mode == .smodeExtreme ? extremeRed : standardGlow,
                ])
                context.stroke(
                    activeArc,
                    with: .linearGradient(
                        arcGradient,
                        startPoint: polar(0, trackRadius),
                        endPoint: polar(90, trackRadius)
                    ),
                    style: StrokeStyle(lineWidth: 3.8, lineCap: .round)
                )
            }

            // 7 crisp radial tick marks (0°, 15°, 30°, 45°, 60°, 75°, 90°)
            for stepIndex in 0...6 {
                let tickAngle = Double(stepIndex) * 15.0
                let isMajor = stepIndex % 3 == 0
                let r0 = trackRadius + (isMajor ? 2.6 : 2.8)
                let r1 = trackRadius + (isMajor ? 6.6 : 4.8)

                var tick = Path()
                tick.move(to: polar(tickAngle, r0))
                tick.addLine(to: polar(tickAngle, r1))

                let tickColor: Color = {
                    if stepIndex == 0 {
                        return mode == .lossless ? offRim : offRim.opacity(0.45)
                    }
                    if stepIndex == 3 {
                        return angle >= 40.0 ? standardRed : standardRed.opacity(isDark ? 0.50 : 0.45)
                    }
                    if stepIndex == 6 {
                        return angle >= 85.0 ? extremeRed : extremeRed.opacity(isDark ? 0.55 : 0.50)
                    }
                    if tickAngle <= angle + 1.0 {
                        return (tickAngle > 45.0 ? extremeRed : standardRed).opacity(0.70)
                    }
                    return Brand.wash.opacity(isDark ? 0.22 : 0.24)
                }()

                context.stroke(
                    tick,
                    with: .color(tickColor),
                    style: StrokeStyle(lineWidth: isMajor ? 1.8 : 1.0, lineCap: .round)
                )
            }

            // Crisp jewel pip at the 0° detent when Off so Left position reads sharply
            if angle < 5.0 {
                let pipCenter = polar(0, trackRadius)
                let pipRect = CGRect(x: pipCenter.x - 2.3, y: pipCenter.y - 2.3, width: 4.6, height: 4.6)
                context.fill(Path(ellipseIn: pipRect), with: .color(Color(nsColor: palette.offIndicator.nsColor)))
            }
        }
        .allowsHitTesting(false)
    }

    // MARK: - Machined Rotary Knob & Indicator Assembly

    private var knobAssembly: some View {
        let isDark = colorScheme == .dark
        let knobTop: Color = {
            switch displayedMode {
            case .lossless: return Color(nsColor: palette.offKnobTop.nsColor)
            case .smodeStandard: return Color(nsColor: palette.standardKnobTop.nsColor)
            case .smodeExtreme: return Color(nsColor: palette.extremeKnobTop.nsColor)
            }
        }()
        let knobBottom: Color = {
            switch displayedMode {
            case .lossless: return Color(nsColor: palette.offKnobBottom.nsColor)
            case .smodeStandard: return Color(nsColor: palette.standardKnobBottom.nsColor)
            case .smodeExtreme: return Color(nsColor: palette.extremeKnobBottom.nsColor)
            }
        }()
        let rimStroke: AnyShapeStyle = {
            switch displayedMode {
            case .lossless:
                return AnyShapeStyle(
                    LinearGradient(
                        colors: [
                            Brand.wash.opacity(isDark ? 0.34 : 0.55),
                            Brand.wash.opacity(isDark ? 0.08 : 0.14),
                            Brand.wash.opacity(isDark ? 0.18 : 0.30),
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
            case .smodeStandard:
                return AnyShapeStyle(
                    LinearGradient(
                        colors: [
                            Color(nsColor: palette.standardRed.nsColor),
                            Color(nsColor: palette.standardRedGlow.nsColor).opacity(0.65),
                            Color(nsColor: palette.standardRed.nsColor).opacity(0.85),
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
            case .smodeExtreme:
                return AnyShapeStyle(
                    LinearGradient(
                        colors: [
                            Color(nsColor: palette.extremeRedHighlight.nsColor),
                            Color(nsColor: palette.extremeRed.nsColor),
                            Color(nsColor: palette.extremeRedDeep.nsColor),
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
            }
        }()
        let rimWidth: CGFloat = {
            switch displayedMode {
            case .lossless: return 1.25
            case .smodeStandard: return 1.75
            case .smodeExtreme: return 2.25
            }
        }()

        return ZStack {
            // Machined outer bezel & radial top cap
            Circle()
                .fill(
                    LinearGradient(
                        colors: [knobTop, knobBottom],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .overlay {
                    // Subtle brushed specular highlight on upper crescent
                    Circle()
                        .strokeBorder(rimStroke, lineWidth: rimWidth)
                }
                .overlay {
                    // Inner precision machined groove
                    Circle()
                        .inset(by: knobDiameter * 0.14)
                        .strokeBorder(
                            displayedMode == .smodeExtreme
                                ? Color(nsColor: palette.extremeRedHighlight.nsColor).opacity(0.35)
                                : (displayedMode == .smodeStandard
                                    ? Color(nsColor: palette.standardRed.nsColor).opacity(0.24)
                                    : Brand.wash.opacity(isDark ? 0.07 : 0.12)),
                            lineWidth: 0.75
                        )
                }
                .shadow(
                    color: displayedMode == .smodeExtreme
                        ? Color(nsColor: palette.extremeRed.nsColor).opacity(isDark ? 0.55 : 0.30)
                        : Brand.shade.opacity(isDark ? 0.55 : 0.25),
                    radius: displayedMode == .smodeExtreme ? 8 : 5,
                    x: 0,
                    y: displayedMode == .smodeExtreme ? 2 : 3
                )

            // Rotating precision indicator (points Left 0°, Center +45°, Right +90°)
            indicatorAssembly
                .rotationEffect(.degrees(displayedAngle - 45.0))

            // Upright center emblem / precision boss
            centerEmblem
        }
        .frame(width: knobDiameter, height: knobDiameter)
    }

    @ViewBuilder
    private var indicatorAssembly: some View {
        let r = knobDiameter / 2
        switch displayedMode {
        case .lossless:
            // Cool brushed-metal precision indicator dot at 0°
            VStack(spacing: 0) {
                Circle()
                    .fill(Color(nsColor: palette.offIndicator.nsColor))
                    .frame(width: max(4.5, knobDiameter * 0.105), height: max(4.5, knobDiameter * 0.105))
                    .shadow(color: Brand.shade.opacity(0.45), radius: 1, x: 0, y: 0.5)
                    .padding(.top, max(4.5, r * 0.18))
                Spacer(minLength: 0)
            }
            .frame(width: knobDiameter, height: knobDiameter)

        case .smodeStandard:
            // Glowing warm crimson needle + jewel indicator dot
            VStack(spacing: 0) {
                Capsule(style: .continuous)
                    .fill(Color(nsColor: palette.standardRed.nsColor))
                    .frame(width: max(3.0, knobDiameter * 0.062), height: max(9.0, r * 0.44))
                    .shadow(
                        color: Color(nsColor: palette.standardRedGlow.nsColor).opacity(0.85),
                        radius: 4.5,
                        x: 0,
                        y: 0
                    )
                    .padding(.top, max(3.5, r * 0.12))
                Spacer(minLength: 0)
            }
            .frame(width: knobDiameter, height: knobDiameter)

        case .smodeExtreme:
            // Vivid max-danger scarlet needle with bright white-hot core
            VStack(spacing: 0) {
                Capsule(style: .continuous)
                    .fill(Color(nsColor: palette.extremeIndicator.nsColor))
                    .frame(width: max(3.4, knobDiameter * 0.072), height: max(11.0, r * 0.50))
                    .overlay(
                        Capsule(style: .continuous)
                            .strokeBorder(Color(nsColor: palette.extremeRed.nsColor).opacity(0.65), lineWidth: 0.6)
                    )
                    .shadow(
                        color: Color(nsColor: palette.extremeRed.nsColor).opacity(0.95),
                        radius: 6.0,
                        x: 0,
                        y: 0
                    )
                    .padding(.top, max(3.0, r * 0.10))
                Spacer(minLength: 0)
            }
            .frame(width: knobDiameter, height: knobDiameter)
        }
    }

    @ViewBuilder
    private var centerEmblem: some View {
        switch displayedMode {
        case .lossless:
            // Calm precision hub micro-dot (minimalist Dieter Rams aesthetic)
            Circle()
                .fill(Brand.wash.opacity(colorScheme == .dark ? 0.14 : 0.16))
                .frame(width: max(5, knobDiameter * 0.11), height: max(5, knobDiameter * 0.11))
        case .smodeStandard:
            Image(systemName: "bolt.fill")
                .font(.system(size: max(9, knobDiameter * 0.19), weight: .bold))
                .foregroundStyle(Color(nsColor: palette.standardRed.nsColor))
                .offset(y: knobDiameter * 0.06)
        case .smodeExtreme:
            Image(systemName: "flame.fill")
                .font(.system(size: max(10, knobDiameter * 0.21), weight: .bold))
                .foregroundStyle(Color(nsColor: palette.extremeIndicator.nsColor))
                .shadow(color: Color(nsColor: palette.extremeRed.nsColor).opacity(0.85), radius: 3)
                .offset(y: knobDiameter * 0.07)
        }
    }

    // MARK: - Drag & Click Gesture

    private var dialGesture: some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .local)
            .onChanged { value in
                guard isInteractive else { return }
                let center = CGPoint(x: frameSize / 2, y: frameSize / 2)
                let startDx = Double(value.startLocation.x - center.x)
                let startDy = Double(value.startLocation.y - center.y)

                if liveDragAngle == nil {
                    dragStartAngle = selection.detentAngleDegrees
                    let startRadius = hypot(startDx, startDy)
                    dragUsesRadialTracking = startRadius >= Double(knobDiameter) * 0.42
                        && startDy <= Double(knobDiameter) * 0.25
                    lastHapticDetent = selection
                }

                let moveDist = hypot(value.translation.width, value.translation.height)
                guard moveDist >= 3.0 else { return }

                let nextAngle: Double
                if dragUsesRadialTracking {
                    let dx = Double(value.location.x - center.x)
                    let dy = Double(value.location.y - center.y)
                    nextAngle = MTPLXComputeMode.detentAngle(forDragDeltaX: dx, deltaY: dy)
                } else {
                    // Trackpad-friendly horizontal rotary drag (~32pt per 45° detent)
                    let deltaDeg = Double(value.translation.width) * 1.4
                    nextAngle = max(0.0, min(90.0, dragStartAngle + deltaDeg))
                }

                liveDragAngle = nextAngle
                let candidate = MTPLXComputeMode.fromDetentAngle(nextAngle)
                if candidate != lastHapticDetent {
                    lastHapticDetent = candidate
                    Haptics.tick(.levelChange)
                }
            }
            .onEnded { value in
                guard isInteractive else {
                    liveDragAngle = nil
                    lastHapticDetent = nil
                    return
                }
                let moveDist = hypot(value.translation.width, value.translation.height)
                let targetMode: MTPLXComputeMode
                if moveDist < 3.0 {
                    // Direct tap: outer arc jumps straight to the tapped detent,
                    // while tapping the knob center cycles smoothly clockwise.
                    let center = CGPoint(x: frameSize / 2, y: frameSize / 2)
                    let dx = Double(value.location.x - center.x)
                    let dy = Double(value.location.y - center.y)
                    if hypot(dx, dy) >= Double(knobDiameter) * 0.44 && dy <= Double(knobDiameter) * 0.22 {
                        let angle = MTPLXComputeMode.detentAngle(forDragDeltaX: dx, deltaY: dy)
                        targetMode = MTPLXComputeMode.fromDetentAngle(angle)
                    } else {
                        targetMode = selection.nextCycled
                    }
                } else if let finalAngle = liveDragAngle {
                    targetMode = MTPLXComputeMode.fromDetentAngle(finalAngle)
                } else {
                    targetMode = selection
                }

                let tickedDuringDrag = moveDist >= 3.0 && lastHapticDetent == targetMode
                liveDragAngle = nil
                lastHapticDetent = nil
                if targetMode != selection {
                    onSelect(targetMode, !tickedDuringDrag)
                }
            }
    }

    private func step(by delta: Int) {
        guard isInteractive else { return }
        let next = selection.stepped(by: delta)
        guard next != selection else { return }
        onSelect(next, true)
    }
}
