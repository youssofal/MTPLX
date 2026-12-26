import MTPLXAppCore
import SwiftUI

// MARK: - ChromeSegmentedControl
//
// MTPLX's own segmented control: a recessed track with one raised key that
// slides to the selection, edged in polished steel. It carries the top
// choices on Settings > Model (Default | S-Mode, N-Gram Table) and the short
// choices under Advanced Settings, so every model control reads as one family.
//
// Each segment is a real button with its own accessibility identifier
// (`<identifier>.<segment id>`) and a selected trait, so VoiceOver, full
// keyboard access and UI automation all address a choice by name.

enum ChromeSegmentedSize {
    /// The top-of-page choices.
    case regular
    /// Rows under Advanced Settings.
    case compact

    var height: CGFloat { self == .regular ? 30 : 26 }
    var horizontalPadding: CGFloat { self == .regular ? 16 : 11 }
    var fontSize: CGFloat { self == .regular ? 12.5 : 11.5 }
    var minimumSegmentWidth: CGFloat { self == .regular ? 68 : 44 }
}

struct ChromeSegmentedControl<Value: Hashable>: View {
    struct Segment: Identifiable {
        /// Stable, lowercase, not localized: the tail of the segment's
        /// accessibility identifier.
        let id: String
        let value: Value
        let title: String
    }

    let segments: [Segment]
    @Binding var selection: Value
    /// Root of the accessibility identifiers.
    let identifier: String
    /// What the control chooses, for VoiceOver.
    let label: String
    var size: ChromeSegmentedSize = .regular

    @Namespace private var key
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private static var inset: CGFloat { 2 }
    private static var trackRadius: CGFloat { 9 }
    private static var keyRadius: CGFloat { 7 }

    var body: some View {
        HStack(spacing: 2) {
            ForEach(segments) { segment in
                ChromeSegment(
                    title: segment.title,
                    selected: segment.value == selection,
                    size: size,
                    keyNamespace: key,
                    keyRadius: Self.keyRadius
                ) {
                    guard segment.value != selection else { return }
                    Haptics.tick(.levelChange)
                    selection = segment.value
                }
                .accessibilityIdentifier("\(identifier).\(segment.id)")
            }
        }
        .padding(Self.inset)
        .background {
            RoundedRectangle(cornerRadius: Self.trackRadius, style: .continuous)
                .fill(Brand.wash.opacity(0.045))
                .overlay {
                    RoundedRectangle(cornerRadius: Self.trackRadius, style: .continuous)
                        .strokeBorder(Brand.separator, lineWidth: Brand.hairline)
                }
        }
        .fixedSize()
        .opacity(isEnabled ? 1 : 0.5)
        .animation(reduceMotion ? nil : .spring(response: 0.26, dampingFraction: 0.86), value: selection)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier(identifier)
        .accessibilityLabel(label)
    }
}

private struct ChromeSegment: View {
    let title: String
    let selected: Bool
    let size: ChromeSegmentedSize
    let keyNamespace: Namespace.ID
    let keyRadius: CGFloat
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            // The width is always the semibold one, so picking a segment
            // changes its weight and nothing's size: the bar never moves.
            Text(title)
                .font(.system(size: size.fontSize, weight: .semibold))
                .hidden()
                .overlay {
                    Text(title)
                        .font(.system(size: size.fontSize, weight: selected ? .semibold : .medium))
                        .foregroundStyle(selected ? Brand.typeHi : (hovering ? Brand.typeBody : Brand.typeSecondary))
                        .fixedSize()
                }
                .lineLimit(1)
                .padding(.horizontal, size.horizontalPadding)
                .frame(minWidth: size.minimumSegmentWidth, minHeight: size.height - 4)
                .background {
                    if selected {
                        // The raised key: one surface up from the card, with
                        // the steel edge the brand keeps for what is active.
                        RoundedRectangle(cornerRadius: keyRadius, style: .continuous)
                            .fill(Brand.raisedSurface)
                            .overlay {
                                RoundedRectangle(cornerRadius: keyRadius, style: .continuous)
                                    .strokeBorder(Brand.chromeAccent.opacity(0.5), lineWidth: Brand.hairlineStrong)
                            }
                            .shadow(
                                color: Brand.Elevation.low.color,
                                radius: 3,
                                x: 0,
                                y: 1
                            )
                            // In S-Mode the key in force is edged in
                            // crimson, inside the track's 2 pt inset.
                            .sModeOutline(
                                RoundedRectangle(cornerRadius: keyRadius, style: .continuous),
                                lineWidth: 1,
                                gap: 0.5,
                                delay: SModeIgnition.keys,
                                duration: SModeIgnition.short
                            )
                            .matchedGeometryEffect(id: "key", in: keyNamespace)
                    } else if hovering {
                        RoundedRectangle(cornerRadius: keyRadius, style: .continuous)
                            .fill(Brand.wash.opacity(0.04))
                    }
                }
                .contentShape(RoundedRectangle(cornerRadius: keyRadius, style: .continuous))
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .accessibilityLabel(title)
        .accessibilityAddTraits(selected ? [.isSelected] : [])
    }
}

// MARK: - ChromeTag
//
// A word on a faint steel plate, in the monospaced capitals the app uses
// for its smallest labels. It names a state without raising its voice:
// the mode in force, a flag, a readout's unit.

/// A `ChromeTag` that keeps the width of its widest candidate. A tag that
/// names one of several states (`EXACT`, `FASTER`) is as wide as its word,
/// so on its own it moves whatever sits beside it each time the state
/// changes. Every candidate is laid out here and one is shown.
struct ChromeTagSlot: View {
    let text: String
    /// Every word the slot may show, the current one included.
    let candidates: [String]
    var tint: Color = Brand.accentChrome

    var body: some View {
        ZStack {
            ForEach(candidates, id: \.self) { candidate in
                ChromeTag.labelText(candidate, uppercased: true)
                    .hidden()
            }
            ChromeTag.labelText(text, uppercased: true)
                .foregroundStyle(tint)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 2.5)
        .background {
            ChromeTag.plate(tint: tint)
        }
        .fixedSize()
    }
}

struct ChromeTag: View {
    let text: String
    var tint: Color = Brand.accentChrome
    /// Flags and other literal text keep their own case.
    var uppercased: Bool = true

    static func labelText(_ text: String, uppercased: Bool) -> some View {
        Text(verbatim: uppercased ? text.uppercased() : text)
            .font(.system(size: 9.5, weight: .heavy, design: .monospaced))
            .tracking(letterSpacing(uppercased ? 1.1 : 0.2))
            .lineLimit(1)
            .fixedSize()
    }

    static func plate(tint: Color) -> some View {
        RoundedRectangle(cornerRadius: 4, style: .continuous)
            .fill(tint.opacity(0.10))
            .overlay {
                RoundedRectangle(cornerRadius: 4, style: .continuous)
                    .strokeBorder(tint.opacity(0.32), lineWidth: Brand.hairline)
            }
    }

    var body: some View {
        Self.labelText(text, uppercased: uppercased)
            .foregroundStyle(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2.5)
            .background {
                Self.plate(tint: tint)
            }
    }
}
