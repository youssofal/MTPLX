import SwiftUI
import MTPLXAppCore

// MARK: - TopChromeStrip
//
// Replaces the macOS toolbar with a custom 48pt strip whose contents
// are vertically centred. Reading left → right:
//
//   [ WordmarkView(24) ]  [ ◉ Running ] | [ model name ]
//                                                       Spacer
//   [ Refresh ]  [ Settings ]  [ Model controls ]  [ LaunchButton ]
//
// The engine's state is one monochrome mark and its name
// (`RunningIndicator`), close to the wordmark so the user reads
// "MTPLX, Running" as one phrase.

struct TopChromeStrip: View {
    let backend: MTPLXBackendStore
    let daemonState: DaemonState
    let connectionState: MetricsConnectionState
    let activeModelLabel: String
    let configuration: MTPLXAppConfiguration

    @EnvironmentObject private var router: AppRouter

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            // Left cluster reads as three distinct beats:
            //   [MTPLX]  ·····  [○ Stopped]  |  [MODEL-NAME ▾]
            //
            // The wordmark gets 16pt of breathing room before the
            // status group; inside the status group the engine's
            // state and the model selector are separated by a
            // hairline rule with 10pt on each side. Without it they
            // read as one continuous monospace phrase. It is a rule
            // and not a middle dot because the state's own words can
            // carry one ("Running · reconnecting live stats").
            HStack(alignment: .center, spacing: Brand.Spacing.s4) {
                WordmarkView(height: 24)
                HStack(alignment: .center, spacing: 10) {
                    RunningIndicator(
                        daemonState: daemonState,
                        connectionState: connectionState
                    )
                    // In a narrow window the state stays whole and the
                    // model's name gives way: its tooltip carries it.
                    .layoutPriority(1)
                    Rectangle()
                        .fill(Brand.separatorStrong)
                        .frame(width: Brand.hairlineHeavy, height: 12)
                        .accessibilityHidden(true)
                    Button {
                        router.modelPickerPresented.toggle()
                    } label: {
                        HStack(spacing: 5) {
                            Text(modelShort(activeModelLabel))
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .tracking(1)
                                .lineLimit(1)
                                // .tail, not .middle: on macOS 26, middle
                                // truncation on a tracked single-line Text in
                                // a flexible frame can spin layout at 100%
                                // CPU (streamwar A7; Settings-click suspect).
                                .truncationMode(.tail)
                            Image(systemName: "chevron.down")
                                .font(.system(size: 8, weight: .bold))
                        }
                        .foregroundStyle(Brand.typeSecondary)
                        // Room for the longest catalog name in full at the
                        // default window size. At 280 points the end of the
                        // name, the part that tells the packs apart, was cut
                        // ("QWEN 3.8 FLASH-NEXT OPTIMIZED SPE…"). A narrower
                        // window still shrinks it.
                        .frame(maxWidth: 360, alignment: .leading)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    // The label is cut at the end (see above), so the
                    // tooltip carries the whole name.
                    .help(
                        MTPLXModelOption.displayName(
                            for: activeModelLabel,
                            customModels: configuration.customModels
                        ) + "\n" + tr("Change model")
                    )
                    .opacity(router.modelPickerPresented ? 1 : 0.82)
                    .animation(.smooth(duration: 0.2), value: router.modelPickerPresented)
                }
            }

            Spacer(minLength: 12)

            HStack(alignment: .center, spacing: SModePuckRing.spacing) {
                RefreshButton {
                    Task { await backend.refresh() }
                }
                // Left of the quick-settings puck so that puck, and the
                // popover anchored under it, keep their place.
                SettingsGearButton()
                InferenceParamsButton(
                    performanceLock: configuration.performanceLock
                )
                LaunchButton(
                    backend: backend,
                    daemonState: daemonState
                )
            }
        }
        // Top inset is intentionally larger than the bottom inset
        // because `windowStyle(.hiddenTitleBar)` doesn't reserve any
        // room for the traffic lights - they overlay directly on top
        // of the content. Without the extra top padding, the wordmark
        // sits at the same vertical line as the close/min/max dots and
        // its uppercase ascenders look clipped against the window edge.
        .padding(.horizontal, 14)
        .padding(.top, 12)
        .padding(.bottom, 8)
        .frame(minHeight: 52)
        .background(
            Brand.bgInner
                .overlay(
                    Rectangle()
                        .fill(Brand.separator)
                        .frame(height: Brand.hairline),
                    alignment: .bottom
                )
        )
    }

    /// Show catalog-backed names where possible so the top strip stays
    /// readable even when the backend reports a full path or HF id.
    private func modelShort(_ raw: String) -> String {
        let stripped = MTPLXModelOption.displayName(
            for: raw,
            customModels: configuration.customModels
        )
        return stripped.uppercased()
    }
}

// MARK: - RefreshButton (32x32 circle, monochrome white)

struct RefreshButton: View {
    let action: () -> Void

    @State private var spinning: Bool = false

    var body: some View {
        Button {
            spinning = true
            action()
            Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(600))
                spinning = false
            }
        } label: {
            Image(systemName: "arrow.clockwise")
                .font(.system(size: 13, weight: .semibold))
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(Brand.typeBody)
                .rotationEffect(.degrees(spinning ? 360 : 0))
                .animation(spinning ? .easeInOut(duration: 0.55) : nil, value: spinning)
                .frame(width: Brand.controlSize, height: Brand.controlSize)
                .background(
                    Circle()
                        .stroke(Brand.separatorStrong, lineWidth: 1.0)
                        .background(Circle().fill(Brand.wash.opacity(0.04)))
                )
        }
        .buttonStyle(.plain)
        .help(tr("Refresh snapshot + capabilities"))
    }
}
