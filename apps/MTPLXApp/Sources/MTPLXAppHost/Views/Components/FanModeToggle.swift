import SwiftUI
import MTPLXAppCore

// MARK: - FanModeToggle
//
// The one cooling control: Default | Smart | Max, lowest tier
// first. Settings > Cooling and the Model controls popover both draw this
// view, so the two can never offer different tiers. Works whether the
// daemon is stopped (the pick is saved for the next launch) or running
// (the fans change live through `/v1/mtplx/thermal/fan_mode`). Reserves a
// fixed-width spinner slot so applying a live change never shifts the
// picker or triggers a parent reflow.
//
// A Mac that reports no fans is offered Default and Smart only: Max
// pins fans it does not have. The count is the Mac's own answer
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
        fanless ? tr("This Mac has no fans, so Max is not available on it.") : nil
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
// What picking a tier does, in one place for both surfaces. All fan tiers
// apply live when the daemon is running and save immediately for the next launch.

enum CoolingTierCommit {
    /// Applies `tier` and leaves the saved settings naming exactly that
    /// tier (normalizing any legacy `.overdrive` input to `.max` with
    /// `overdriveMode = .off`). Throws only when a fan change the engine
    /// should have taken failed; the saved choice is kept either way.
    @MainActor
    static func apply(
        _ tier: MTPLXFanMode,
        backend: MTPLXBackendStore,
        drafts: SettingsDraftStore? = nil
    ) async throws {
        let normalized: MTPLXFanMode = tier == .overdrive ? .max : tier
        var failure: Error?
        do {
            try await backend.setFanMode(normalized.rawValue)
        } catch {
            failure = error
        }
        if backend.configuration.overdriveMode != .off {
            var config = backend.configuration
            config.overdriveMode = .off
            try backend.saveSettings(config)
        }
        if let drafts {
            // Keep both halves aligned so Settings shows no unsaved edit and
            // a later Save cannot revert the immediate fan selection.
            drafts.commitImmediateFanMode(MTPLXFanMode.normalized(backend.configuration.fanMode))
            drafts.draft.overdriveMode = .off
            drafts.lastSynced.overdriveMode = .off
        }
        if let failure { throw failure }
    }
}

/// The one way out of "Max is saved but the fans are not held": install the
/// fan helper again. Drawn under the sentence that says so.
struct FanControlSetupButton: View {
    /// The helper is being installed: the press has been taken.
    let running: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if running {
                    ProgressView().controlSize(.mini)
                }
                Text(tr("Set up fan control"))
            }
        }
        .controlSize(.small)
        .disabled(running)
    }
}
