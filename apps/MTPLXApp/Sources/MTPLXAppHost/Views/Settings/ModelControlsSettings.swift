import SwiftUI
import MTPLXAppCore

// MARK: - Model controls (Settings > Model)
//
// The pieces the Model page is built from: the readout under each of the
// top controls (Default | S-Mode, N-Gram Table), which says in plain words
// what the selected choice does, and the header that opens Advanced Settings
// at the foot of the page.
//
// The identifiers below are the names UI automation and VoiceOver use for
// these controls. They are part of the app's testing surface: rename one
// and the QA scripts that address it break.

enum ModelControlIdentifier {
    static let computeMode = "settings.model.compute-mode"
    static let computeModeExplanation = "settings.model.compute-mode.explanation"
    static let overdrive = "settings.model.overdrive"
    static let overdriveExplanation = "settings.model.overdrive.explanation"
    static let ngramTable = "settings.model.ngram-table"
    static let ngramTableExplanation = "settings.model.ngram-table.explanation"
    static let memoryLimit = "settings.model.memory-limit"
    static let advancedDisclosure = "settings.model.advanced"
    static let advancedMode = "settings.model.advanced.mode"
    static let advancedReset = "settings.model.advanced.reset"
    static let speculation = "settings.model.advanced.speculation"
    static let draftDepth = "settings.model.advanced.draft-depth"
    static let adaptiveDepth = "settings.model.advanced.adaptive-depth"
    static let attentionQuant = "settings.model.advanced.attention-quant"
    static let kvQuant = "settings.model.advanced.kv-quant"
    static let ngramPrewarm = "settings.model.advanced.ngram-prewarm"
    static let engineProfile = "settings.model.advanced.engine-profile"
    static let computeModeStrip = "live.compute-mode-strip"
    static let computeModeStripSwitch = "live.compute-mode-strip.switch-to-default"
    static let runtimeReceipt = "system.runtime-receipt"
}

/// What the selected choice of a top control does: a small steel tag that
/// names it, one or two sentences, and the `mtplx serve` flag it sends
/// when it sends one. The page and the command line stay one product.
struct ModelControlReadout: View {
    /// The selected choice, named.
    let tag: String
    let text: String
    /// A second line: what the choice costs on this Mac, or what the
    /// engine is doing right now.
    var detail: String? = nil
    /// Set when `detail` is a caution rather than a fact.
    var detailIsCaution: Bool = false
    /// The flag this choice puts on `mtplx serve`, or nil at the default.
    var flag: String? = nil
    /// Every tag this readout's control can show. The tag keeps the width
    /// of the widest, so the text beside it starts at the same point
    /// whichever choice is selected.
    var reservedTags: [String] = []
    let identifier: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            ChromeTagSlot(text: tag, candidates: reservedTags)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 5) {
                Text(text)
                    .font(.system(size: 11.5))
                    .foregroundStyle(Brand.typeSecondary)
                    .lineSpacing(1.5)
                    .fixedSize(horizontal: false, vertical: true)
                if let detail, !detail.isEmpty {
                    Text(detail)
                        .font(.system(size: 11))
                        .foregroundStyle(detailIsCaution ? Brand.warning : Brand.typeTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let flag {
                    Text(verbatim: "mtplx serve \(flag)")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(Brand.typeTertiary)
                        .textSelection(.enabled)
                        .accessibilityLabel(tr("Command line: %@", "mtplx serve \(flag)"))
                }
            }
            Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier(identifier)
    }
}

/// The header that opens Advanced Settings: the page's last block, closed
/// until asked for. It says which mode is in force and how many overrides
/// ride on the next launch, so a closed block never hides what will run.
struct AdvancedSettingsHeader: View {
    @Binding var expanded: Bool
    let mode: MTPLXModelControlsMode
    let overrideCount: Int
    var motionEnabled: Bool = true

    @State private var hovering = false

    private var summary: String {
        switch mode {
        case .simple:
            return tr("Simple. The engine makes these choices for the model and this Mac.")
        case .advanced:
            if overrideCount == 0 {
                return tr("Advanced. Nothing is overridden yet.")
            }
            return overrideCount == 1
                ? tr("Advanced. 1 override applies at the next start.")
                : tr("Advanced. %lld overrides apply at the next start.", overrideCount)
        }
    }

    var body: some View {
        Button {
            Haptics.tick(.alignment)
            if motionEnabled {
                withAnimation(.smooth(duration: 0.22)) { expanded.toggle() }
            } else {
                expanded.toggle()
            }
        } label: {
            HStack(alignment: .center, spacing: 12) {
                Image(systemName: "chevron.right")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(Brand.typeTertiary)
                    .rotationEffect(.degrees(expanded ? 90 : 0))
                    .frame(width: 12)
                VStack(alignment: .leading, spacing: 3) {
                    Text(tr("Advanced Settings"))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(Brand.typeBody)
                    Text(summary)
                        .font(.system(size: 11))
                        .foregroundStyle(Brand.typeTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                ChromeTag(
                    text: mode == .advanced ? tr("Advanced") : tr("Simple"),
                    tint: mode == .advanced ? Brand.accentChrome : Brand.typeTertiary
                )
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background {
            RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                .fill(Brand.cardSurface)
                .overlay {
                    RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                        .fill(Brand.wash.opacity(hovering ? 0.03 : 0))
                }
                .overlay {
                    RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                        .strokeBorder(Brand.separator, lineWidth: Brand.hairline)
                }
        }
        .onHover { hovering = $0 }
        .accessibilityIdentifier(ModelControlIdentifier.advancedDisclosure)
        .accessibilityLabel(tr("Advanced Settings"))
        .accessibilityValue(expanded ? tr("Expanded") : tr("Collapsed"))
        .accessibilityHint(summary)
    }
}

// MARK: - Stable readout
//
// A readout says what the selected choice does, and the choices do not say
// it at the same length: one line for Default, three and a command for
// S-Mode. Swapping one readout for another changed the plate's height and
// moved every row under it, each time the control was clicked. Here every
// choice's readout is laid out at once and only the selected one is shown,
// so the plate takes the size of its largest state once and never moves.

struct StableReadoutStack<Choice: Hashable, Readout: View>: View {
    let choices: [Choice]
    let selection: Choice
    @ViewBuilder let readout: (Choice) -> Readout

    var body: some View {
        ZStack(alignment: .topLeading) {
            ForEach(choices, id: \.self) { choice in
                let shown = choice == selection
                readout(choice)
                    .opacity(shown ? 1 : 0)
                    .allowsHitTesting(shown)
                    .accessibilityHidden(!shown)
            }
        }
    }
}

// MARK: - Readout wording

/// The words under each top control, worked out apart from the views so
/// the wording can be checked without drawing anything.
enum ModelControlWording {
    /// The tag that names a compute mode at a glance. S-Mode is named by
    /// what it gives, never by what it gives up.
    static func computeModeTag(_ mode: MTPLXComputeMode) -> String {
        switch mode {
        case .lossless: return tr("Exact")
        case .smodeStandard: return tr("Faster")
        }
    }

    /// Every compute mode tag, for the slot that reserves their width.
    static var computeModeTags: [String] {
        MTPLXComputeMode.allCases.map(computeModeTag)
    }

    /// The memory limit's help, and for a model that can run partly from the
    /// SSD what the chosen amount makes of it.
    static func memoryLimitCaption(_ model: MTPLXModelOption?, macGiB: Double, limit: Int?, isExternal: Bool = false) -> String? {
        guard let model, model.streamedSpeed != nil else { return nil }
        let outcome = ModelMemoryNote(model: model, ramGiB: macGiB, limitGB: limit, isExternal: isExternal)?.text
            ?? tr("All of this model fits in memory.")
        return [SettingsItem.memoryLimit.caption, outcome].compactMap { $0 }.joined(separator: "\n")
    }

    /// What the selected n-gram placement means for this pack on this Mac.
    static func ngramTableText(_ mode: MTPLXNgramTableMode) -> String {
        switch mode {
        case .auto:
            return tr("Keeps the table in RAM when this Mac has room, and streams it from storage when it does not.")
        case .gpu:
            return tr("Pinned in memory for the quickest decode.")
        case .ssd:
            return tr("Streamed from the SSD, which keeps memory free. Still fast.")
        }
    }

    /// The memory line for a placement, or nil when the pack's size is not
    /// known, or when part of the model itself stays on the SSD: then its
    /// limit says what it takes. A pinned table that does not fit this Mac is
    /// a caution.
    static func ngramTableDetail(
        _ mode: MTPLXNgramTableMode,
        hint: NgramTableMemoryHint?,
        running: MTPLXNgramTableMode?,
        partlyOnSSD: Bool = false
    ) -> (text: String, caution: Bool)? {
        if mode == .gpu, let hint, hint.pinnedIsTight {
            var text = tr(
                "RAM needs about %lld GB and this Mac has %lld GB. Storage is the safe choice here.",
                hint.pinnedGigabytes,
                hint.macGigabytes
            )
            if let running {
                text += " " + tr("Running now: %@.", running.title)
            }
            return (text, true)
        }
        var parts: [String] = []
        if let hint, !partlyOnSSD {
            switch mode {
            case .auto:
                parts.append(tr(
                    "With this pack: about %lld GB in memory from Storage, about %lld GB from RAM.",
                    hint.streamedGigabytes,
                    hint.pinnedGigabytes
                ))
            case .gpu:
                parts.append(tr("About %lld GB in memory with this pack.", hint.pinnedGigabytes))
            case .ssd:
                parts.append(tr("About %lld GB in memory with this pack.", hint.streamedGigabytes))
            }
        }
        if let running {
            parts.append(tr("Running now: %@.", running.title))
        }
        return parts.isEmpty ? nil : (parts.joined(separator: " "), false)
    }
}
