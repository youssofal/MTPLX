import SwiftUI
import MTPLXAppCore

// MARK: - Faster drafter control
//
// Some packs draft faster with a block drafter that ships apart from the
// model: a separate download of about a gigabyte, fetched into the pack's
// own folder. On Qwen 4 35B-A3B and Inkling 2 Mini it is what Default mode
// drafts with on Apple Silicon Macs with enough memory, and `mtplx pull`
// fetches it with the pack; on other packs it serves S-Mode alone. A pack without it
// is complete and drafts with its own MTP head, so this is an offer and is
// drawn as one: steel accent, never the warning or danger color, and always
// beside the reassurance that only the drafter is downloaded.
//
// It is offered in two places, the model menu's row and Settings > Model,
// from one state (`FasterDrafterState`) and one button, so the two say the
// same thing. The identifiers below are the names UI automation and
// VoiceOver use; rename one and the QA scripts that address it break.

enum FasterDrafterIdentifier {
    /// Settings > Model: the download button (and "Try again").
    static let settings = "settings.model.install-drafter"
    /// Settings > Model: the progress or installed readout.
    static let settingsStatus = "settings.model.install-drafter.status"

    /// The model menu: the download button of one row.
    static func picker(_ rowID: String) -> String {
        "model-picker.install-drafter.\(rowID)"
    }

    /// The model menu: the progress or installed readout of one row.
    static func pickerStatus(_ rowID: String) -> String {
        "model-picker.install-drafter.\(rowID).status"
    }

    /// Stop, beside a running download: `<button identifier>.stop`.
    static func stop(_ button: String) -> String {
        "\(button).stop"
    }
}

/// The button that starts the drafter download: a hairline capsule in the
/// steel accent. Its tooltip and VoiceOver hint carry the reassurance.
struct FasterDrafterInstallButton: View {
    let title: String
    /// Size of the download, for the reassurance.
    let size: String?
    let identifier: String
    let action: () -> Void

    @Environment(\.isEnabled) private var isEnabled
    @State private var hovering = false

    var body: some View {
        let reassurance = FasterDrafterState.reassurance(size: size)
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: "arrow.down.circle")
                    .font(.system(size: 11, weight: .semibold))
                Text(title)
                    .font(.system(size: 11.5, weight: .semibold))
                    .lineLimit(1)
            }
            .foregroundStyle(Brand.accentChrome)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background {
                Capsule(style: .continuous)
                    .fill(Brand.accentChrome.opacity(hovering && isEnabled ? 0.16 : 0.08))
                    .overlay {
                        Capsule(style: .continuous)
                            .strokeBorder(Brand.accentChrome.opacity(0.40), lineWidth: Brand.hairline)
                    }
            }
            .contentShape(Capsule(style: .continuous))
        }
        .buttonStyle(.plain)
        .fixedSize()
        .opacity(isEnabled ? 1 : 0.45)
        .onHover { hovering = $0 }
        .help(reassurance)
        .accessibilityIdentifier(identifier)
        .accessibilityLabel(title)
        .accessibilityHint(reassurance)
    }
}

/// Stop, beside a running pack transfer: a quiet hairline capsule, so it
/// reads as a button and not as the last word of the progress line.
struct PackTransferStopButton: View {
    let identifier: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text(tr("Stop"))
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(Brand.typeSecondary)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background {
                    Capsule(style: .continuous)
                        .strokeBorder(Brand.separatorStrong, lineWidth: Brand.hairline)
                }
                .contentShape(Capsule(style: .continuous))
        }
        .buttonStyle(.plain)
        .fixedSize()
        .help(tr("Stops the download. What it fetched is kept, so starting again resumes."))
        .accessibilityIdentifier(identifier)
    }
}

/// The running download: a small spinner, the progress line and Stop.
/// The line is the store's own, retries included, so a dropped connection
/// reads as "Reconnecting" here and never as a failure. Once Stop has been
/// pressed there is no Stop (`stop` is nil) until the download has ended.
struct FasterDrafterProgress: View {
    let status: String
    let statusIdentifier: String
    let stopIdentifier: String
    let stop: (() -> Void)?

    var body: some View {
        HStack(spacing: 8) {
            ProgressView()
                .controlSize(.mini)
            Text(status)
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(Brand.typeSecondary)
                .monospacedDigit()
                .lineLimit(1)
                .truncationMode(.tail)
                .accessibilityIdentifier(statusIdentifier)
            if let stop {
                PackTransferStopButton(identifier: stopIdentifier, action: stop)
            }
        }
    }
}

/// The quiet mark of a drafter that is in place.
struct FasterDrafterInstalledMark: View {
    let identifier: String

    var body: some View {
        HStack(spacing: 4) {
            Image(systemName: "checkmark")
                .font(.system(size: 8.5, weight: .bold))
            Text(tr("Faster drafter installed"))
                .font(.caption2.weight(.medium))
                .lineLimit(1)
        }
        .foregroundStyle(Brand.typeTertiary)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier(identifier)
    }
}

// MARK: - Model menu row

/// The line under a model-menu row's description for a pack with an
/// optional drafter: the offer, its progress, why it stopped, or the mark
/// that it is in place.
struct ModelRowDrafterLine: View {
    /// What the line adds to a row's height, for the list's own height.
    static let height: CGFloat = 30

    let state: FasterDrafterState
    let rowID: String
    /// False while another pack transfer is running.
    let canStart: Bool
    let install: () -> Void
    let stop: () -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 8) {
            switch state {
            case .available(let size):
                FasterDrafterInstallButton(
                    title: FasterDrafterState.actionTitle,
                    size: size,
                    identifier: FasterDrafterIdentifier.picker(rowID),
                    action: install
                )
                .disabled(!canStart)
                Text(size.map { tr("%@, only the drafter", $0) } ?? tr("Only the drafter"))
                    .font(.caption2)
                    .foregroundStyle(Brand.typeTertiary)
                    .lineLimit(1)
                    .help(FasterDrafterState.reassurance(size: size))
            case .installing(let status):
                FasterDrafterProgress(
                    status: status,
                    statusIdentifier: FasterDrafterIdentifier.pickerStatus(rowID),
                    stopIdentifier: FasterDrafterIdentifier.stop(FasterDrafterIdentifier.picker(rowID)),
                    stop: stop
                )
            case .stopping:
                FasterDrafterProgress(
                    status: tr("Stopping…"),
                    statusIdentifier: FasterDrafterIdentifier.pickerStatus(rowID),
                    stopIdentifier: FasterDrafterIdentifier.stop(FasterDrafterIdentifier.picker(rowID)),
                    stop: nil
                )
            case .failed(let reason):
                Image(systemName: "exclamationmark.circle")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Brand.warning)
                Text(reason)
                    .font(.caption2)
                    .foregroundStyle(Brand.typeSecondary)
                    .lineLimit(2)
                    .help(reason)
                    .accessibilityIdentifier(FasterDrafterIdentifier.pickerStatus(rowID))
                Spacer(minLength: 4)
                FasterDrafterInstallButton(
                    title: tr("Try again"),
                    size: nil,
                    identifier: FasterDrafterIdentifier.picker(rowID),
                    action: install
                )
                .disabled(!canStart)
            case .installed:
                FasterDrafterInstalledMark(identifier: FasterDrafterIdentifier.pickerStatus(rowID))
            case .readOnly(let command):
                Label(tr("Faster drafter available"), systemImage: "arrow.down.circle")
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(Brand.typeTertiary)
                    .lineLimit(1)
                    .help(tr("This model is in a folder the app only reads. Add the drafter from Terminal: %@", command))
                    .accessibilityIdentifier(FasterDrafterIdentifier.pickerStatus(rowID))
            }
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - Settings > Model

/// The words under "Faster drafter" on Settings > Model: what it is, what
/// the download costs and what it leaves alone, in each state.
/// `servesDefaultMode` is the engine's own word (`default_in_lossless`) that
/// Default mode drafts with this drafter where the Mac qualifies; without it
/// the drafter serves S-Mode alone.
enum FasterDrafterSettingsWording {
    static func caption(
        _ state: FasterDrafterState,
        servesDefaultMode: Bool = false,
        nanoSelection: MTPLXSpeculationMode? = nil
    ) -> String {
        // The installed Nano sidecar can be idle in either compute mode.
        // Describe the selection here. Live reports the running drafter.
        if let nanoSelection {
            let selection = tr("Speculation") + " · " + nanoSelection.title
            switch state {
            case .installed:
                return selection
            case .available(let size):
                return selection + "\n" + FasterDrafterState.reassurance(size: size)
            default:
                break
            }
        }
        switch state {
        case .available(let size):
            if servesDefaultMode {
                return tr("The block drafter for this model. %@ Default mode drafts with it on Apple Silicon Macs with enough memory and stays exact, and S-Mode drafts with it too.", FasterDrafterState.reassurance(size: size))
            }
            return tr("An optional add-on that makes S-Mode draft faster on this model. %@ Default mode stays exact and does not use it.", FasterDrafterState.reassurance(size: size))
        case .installing:
            return tr("Downloading the drafter. The model keeps running as it is and is not downloaded again.")
        case .stopping:
            return tr("What it fetched is kept, so trying again resumes.")
        case .failed(let reason):
            // The reason is the CLI's own sentence; the promise goes on
            // its own line so it reads right whatever that sentence ends on.
            return tr("The drafter download stopped. %@", reason)
                + "\n" + tr("What it fetched is kept, so trying again resumes.")
        case .installed:
            if servesDefaultMode {
                return tr("Installed. From the next start, Default mode drafts with it on Apple Silicon Macs with enough memory, and S-Mode drafts with it too. Default stays exact.")
            }
            return tr("Installed. S-Mode drafts with it on this model at the next start. Default mode stays exact and does not use it.")
        case .readOnly:
            if servesDefaultMode {
                return tr("The block drafter for this model is available. Its folder is one the app only reads, so add it from Terminal:")
            }
            return tr("An optional add-on that makes S-Mode draft faster is available for this model. Its folder is one the app only reads, so add it from Terminal:")
        }
    }
}

/// The control beside "Faster drafter" on Settings > Model.
struct FasterDrafterSettingsControl: View {
    let state: FasterDrafterState
    /// False while another pack transfer is running.
    let canStart: Bool
    let install: () -> Void
    let stop: () -> Void

    var body: some View {
        switch state {
        case .available(let size):
            FasterDrafterInstallButton(
                title: FasterDrafterState.actionTitle,
                size: size,
                identifier: FasterDrafterIdentifier.settings,
                action: install
            )
            .disabled(!canStart)
        case .installing(let status):
            FasterDrafterProgress(
                status: status,
                statusIdentifier: FasterDrafterIdentifier.settingsStatus,
                stopIdentifier: FasterDrafterIdentifier.stop(FasterDrafterIdentifier.settings),
                stop: stop
            )
        case .stopping:
            FasterDrafterProgress(
                status: tr("Stopping…"),
                statusIdentifier: FasterDrafterIdentifier.settingsStatus,
                stopIdentifier: FasterDrafterIdentifier.stop(FasterDrafterIdentifier.settings),
                stop: nil
            )
        case .failed:
            FasterDrafterInstallButton(
                title: tr("Try again"),
                size: nil,
                identifier: FasterDrafterIdentifier.settings,
                action: install
            )
            .disabled(!canStart)
        case .installed:
            FasterDrafterInstalledMark(identifier: FasterDrafterIdentifier.settingsStatus)
        case .readOnly(let command):
            Text(verbatim: command)
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(Brand.typeSecondary)
                .textSelection(.enabled)
                .lineLimit(2)
                .truncationMode(.middle)
                .accessibilityIdentifier(FasterDrafterIdentifier.settingsStatus)
        }
    }
}
