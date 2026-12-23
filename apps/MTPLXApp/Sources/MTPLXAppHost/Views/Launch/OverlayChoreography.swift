import SwiftUI

// MARK: - OverlayChoreography
//
// Shared entry/exit animations and row-hover treatment for the
// chrome-strip popovers (LaunchOverlay, InferenceParamsOverlay,
// ModelPickerOverlay). Each popover owns its own `borderProgress`,
// `headerVisible`, and `rowsVisibleCount` @State, but the actual spring
// and stagger choreography is centralised here so all three overlays
// look and feel identical. All timings come from `Motion`.

enum OverlayChoreography {
    /// Reset all three state values to zero, then reveal the border,
    /// header and rows in one transaction (`Motion.overlayEnter`). One
    /// state change means the popover's body runs once for the reveal
    /// instead of once per staggered beat. Pass the bindings to the three
    /// overlay @State fields. `settled` runs once the reveal has come to
    /// rest (at once when motion is off): the place for work that must not
    /// take frames from it.
    static func runEnter(
        motionEnabled: Bool,
        rowCount: Int,
        borderProgress: Binding<CGFloat>,
        headerVisible: Binding<Bool>,
        rowsVisibleCount: Binding<Int>,
        settled: (() -> Void)? = nil
    ) {
        borderProgress.wrappedValue = 0
        headerVisible.wrappedValue = false
        rowsVisibleCount.wrappedValue = 0

        withAnimation(motionEnabled ? Motion.overlayEnter : nil, completionCriteria: .removed) {
            borderProgress.wrappedValue = 1
            headerVisible.wrappedValue = true
            rowsVisibleCount.wrappedValue = rowCount
        } completion: {
            settled?()
        }
    }

    /// Animate the overlay out. `additionalReset` is a hook for
    /// surface-specific cleanup (e.g. collapsing an inline form) that
    /// should ride the same animation transaction.
    static func runExit(
        motionEnabled: Bool,
        borderProgress: Binding<CGFloat>,
        headerVisible: Binding<Bool>,
        rowsVisibleCount: Binding<Int>,
        additionalReset: (() -> Void)? = nil
    ) {
        let animation: Animation? = motionEnabled ? Motion.overlayExit : nil
        withAnimation(animation) {
            borderProgress.wrappedValue = 0
            headerVisible.wrappedValue = false
            rowsVisibleCount.wrappedValue = 0
            additionalReset?()
        }
    }
}

// MARK: - OverlayRowHover
//
// Pop on hover: subtle white-on-white card behind the row that lifts
// via shadow, plus a 1.02 magnify so the lift reads as a pop rather
// than a colour change. Lifted from the original `LaunchRow`
// implementation, parameterised on the motion flag, exposed so the
// inference and model overlays can adopt identical interaction feel.

struct OverlayRowHover: ViewModifier {
    let motionEnabled: Bool

    @State private var hovering: Bool = false

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: Motion.rowHoverCornerRadius, style: .continuous)
                    .fill(hovering ? Motion.rowHoverFill : Color.clear)
                    .padding(.horizontal, Motion.rowHoverInset)
                    .shadow(
                        color: Brand.shade.opacity(hovering ? Motion.rowHoverShadowOpacity : 0),
                        radius: hovering ? Motion.rowHoverShadowRadius : 0,
                        x: 0,
                        y: hovering ? Motion.rowHoverShadowYOffset : 0
                    )
            )
            .scaleEffect(hovering ? Motion.rowHoverScale : 1.0)
            .animation(motionEnabled ? Motion.rowHoverSpring : nil, value: hovering)
            .onHover { isHovering in
                if isHovering { Haptics.tick(.levelChange) }
                hovering = isHovering
            }
    }
}

extension View {
    /// Apply the chrome-strip popover row hover treatment (scale 1.02 +
    /// soft white fill + drop shadow). Used by LaunchRow, InferenceRow,
    /// and modelRow.
    func overlayRowHover(motionEnabled: Bool) -> some View {
        modifier(OverlayRowHover(motionEnabled: motionEnabled))
    }
}

// MARK: - Overlay surface and reveal
//
// What the three chrome-strip popovers share on screen: the raised fill,
// the border that draws in, the drop shadow, and the fade and grow from
// the toolbar corner. The look is the same as when each popover spelled it
// out; what changed is what each animation frame costs.

extension View {
    /// The popover's fill, drawn-in border and drop shadow. The shadow is
    /// cast by the fill alone, which never changes, so it is rendered
    /// once. Cast by fill and border together it was rendered again on
    /// every frame the border drew in.
    func overlaySurface(cornerRadius: CGFloat, borderProgress: CGFloat) -> some View {
        background(
            ZStack {
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Brand.raisedSurface)
                    .shadow(color: Brand.shade.opacity(0.55), radius: 18, x: 0, y: 10)
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .trim(from: 0, to: borderProgress)
                    .stroke(Brand.separatorStrong, lineWidth: 0.75)
            }
        )
    }

    /// The popover's fade and grow from `anchor`, applied to the popover
    /// as one layer. Without the group every control, label and divider
    /// inside was faded and scaled on its own, on every frame.
    func overlayReveal(_ progress: CGFloat, anchor: UnitPoint) -> some View {
        compositingGroup()
            .opacity(progress)
            .scaleEffect(progress > 0 ? 1 : 0.94, anchor: anchor)
    }
}
