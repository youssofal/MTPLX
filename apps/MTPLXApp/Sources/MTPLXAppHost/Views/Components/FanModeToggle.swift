import SwiftUI
import MTPLXAppCore

// MARK: - FanModeToggle
//
// The one cooling control: Default | Smart | Max | Overdrive, lowest tier
// first. Settings > Cooling and the Model controls popover both draw this
// view, so the two can never offer different tiers. Works whether the
// daemon is stopped (the pick is saved for the next launch) or running
// (the fans change live through `/v1/mtplx/thermal/fan_mode`). Reserves a
// fixed-width spinner slot so applying a live change never shifts the
// picker or triggers a parent reflow.
//
// A Mac that reports no fans is offered Default and Smart only: Max and
// Overdrive pin fans it does not have. The count is the Mac's own answer
// (`MTPLXFanHardware`), never a list of models.

struct FanModeToggle: View {
    let activeMode: MTPLXFanMode
    let pending: Bool
    /// True where the row should fill its width (the popover) instead of
    /// hugging its segments (a Settings row).
    var fillsWidth: Bool = false
    /// The tiers offered, lowest first.
    var tiers: [MTPLXFanMode] = FanModeToggle.offeredTiers
    let onSelect: (MTPLXFanMode) -> Void

    /// Delay before showing an in-flight spinner so instant stopped-daemon
    /// saves and fast local HTTP updates never flash.
    static let spinnerDelayMilliseconds = 150

    @State private var showDelayedSpinner = false

    /// The tiers this Mac can run.
    static var offeredTiers: [MTPLXFanMode] {
        MTPLXFanMode.offered(fanless: MTPLXFanHardware.hostIsFanless)
    }

    /// One plain sentence for a Mac without fans, nil everywhere else. Each
    /// surface draws it in its own caption style under the control.
    static var fanlessNote: String? {
        fanlessNote(fanless: MTPLXFanHardware.hostIsFanless)
    }

    static func fanlessNote(fanless: Bool) -> String? {
        fanless ? tr("This Mac has no fans, so Max and Overdrive are not available on it.") : nil
    }

    var body: some View {
        HStack(spacing: 8) {
            if !fillsWidth {
                // Always-reserved slot in Settings rows so toggling a delayed
                // spinner never shifts the segmented control horizontally.
                // When `fillsWidth` is true (Model Controls popover), the
                // picker stays 100% full width with zero sibling insertion.
                ZStack {
                    if showDelayedSpinner {
                        ProgressView()
                            .controlSize(.small)
                            .scaleEffect(0.72)
                    }
                }
                .frame(width: 14, height: 14)
            }

            Picker(tr("Fan Mode"), selection: Binding(
                get: { activeMode },
                set: { next in
                    guard next != activeMode, !pending else { return }
                    onSelect(next)
                }
            )) {
                ForEach(tiers, id: \.self) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize(horizontal: !fillsWidth, vertical: true)
            .accessibilityIdentifier(Self.identifier)
        }
        .help(activeMode.help)
        .task(id: pending) {
            guard pending else {
                showDelayedSpinner = false
                return
            }
            try? await Task.sleep(for: .milliseconds(Self.spinnerDelayMilliseconds))
            if !Task.isCancelled && pending {
                showDelayedSpinner = true
            }
        }
    }

    /// UI automation addresses the control by this name.
    static let identifier = "cooling.fan-mode"
}

// MARK: - CoolingTierCommit
//
// What picking a tier does, in one place for both surfaces. The fan part
// is live. Overdrive is also a launch choice (High Power Mode and the
// thermal guard start with the engine), so crossing into or out of the
// Overdrive tier is saved at once and reaches a running engine at its next
// start, unless that engine can switch it live and says so.

enum CoolingTierCommit {
    /// Applies `tier` and leaves the saved settings naming exactly that
    /// tier. Throws only when a fan change the engine should have taken
    /// failed; the saved choice is kept either way.
    @MainActor
    static func apply(
        _ tier: MTPLXFanMode,
        backend: MTPLXBackendStore,
        drafts: SettingsDraftStore? = nil
    ) async throws {
        var failure: Error?
        do {
            // The fans first, while the settings still say who owns them:
            // an engine with Overdrive running refuses, and the store says
            // so in its own notice.
            try await backend.setFanMode(tier.rawValue)
        } catch {
            failure = error
        }
        var config = backend.configuration
        let overdrive = tier.overdriveMode
        // An engine that predates the Overdrive tier refuses its name, so
        // the fan mode is written here; the launch names it.
        let fanModeUnsaved = failure != nil && tier == .overdrive
        if config.overdriveMode != overdrive || fanModeUnsaved {
            config.overdriveMode = overdrive
            if fanModeUnsaved { config.fanMode = tier.rawValue }
            try backend.saveSettings(config)
        }
        if let drafts {
            // Both halves, so the Settings page shows no unsaved edit and
            // a later Save cannot bring the old tier back.
            drafts.commitImmediateFanMode(MTPLXFanMode.normalized(backend.configuration.fanMode))
            drafts.draft.overdriveMode = backend.configuration.overdriveMode
            drafts.lastSynced.overdriveMode = backend.configuration.overdriveMode
        }
        if let failure, !fanModeUnsaved { throw failure }
    }
}
