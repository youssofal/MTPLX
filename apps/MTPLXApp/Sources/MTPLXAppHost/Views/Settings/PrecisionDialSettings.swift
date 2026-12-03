import MTPLXAppCore
import SwiftUI

/// Settings > Model > Speed and quality: one control for the dial (`mtplx
/// serve --precision`) and, below it, each part the position sets with its
/// width. It offers a position only where it does something for the
/// selected model on this Mac, read from `mtplx precision` (the resolution
/// the server runs), so the 27B shows Quality and Balanced and Flash-Next
/// says it runs at full quality only. No speed figure: no position has a
/// scored row yet.
struct PrecisionDialRows: View {
    let model: String
    @Binding var selection: String

    @State private var loaded: PrecisionPositions?
    @State private var probedModel: String?

    var body: some View {
        Group {
            SettingsRow(item: .precision, caption: caption) {
                control
            }
            if let shown {
                SettingsInfoRow(item: .precisionParts) {
                    parts(shown, changeable: (loaded?.offered.count ?? 0) > 1)
                }
            }
        }
        .task(id: model) { await load() }
    }

    /// Runs again when the model changes (`task(id:)` cancels the last one).
    private func load() async {
        let found = await PrecisionProbe().positions(model: model)
        guard !Task.isCancelled else { return }
        loaded = found
        probedModel = model
    }

    private var probed: Bool { probedModel == model }

    private var saved: MTPLXPrecision { MTPLXPrecision.normalized(selection) }

    /// The position the control shows: the saved one, or what it runs as
    /// here when this model does not offer it.
    private var shown: PrecisionPositions.Position? {
        guard probed, let loaded else { return nil }
        return loaded.shown(for: saved)
    }

    @ViewBuilder
    private var control: some View {
        if let loaded, probed, loaded.offered.count > 1 {
            Picker(tr("Speed and quality"), selection: Binding(
                get: { shown?.position.rawValue ?? MTPLXPrecision.quality.rawValue },
                set: { selection = MTPLXPrecision.normalized($0).rawValue }
            )) {
                ForEach(loaded.offered, id: \.position) { option in
                    Text(Self.title(option.position)).tag(option.position.rawValue)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize()
        } else if probed {
            Text(Self.title(.quality))
                .font(.callout)
                .foregroundStyle(Brand.typeSecondary)
        } else {
            ProgressView()
                .controlSize(.small)
        }
    }

    private var caption: String? {
        guard probed else { return nil }
        guard let loaded, let shown else {
            return tr("MTPLX could not read this model's positions yet. It runs at Quality, the model's full output.")
        }
        if loaded.offered.count < 2 {
            return tr("This model runs at Quality only on this Mac, the model's full output: it has no smaller attention history or operands to trade yet.")
        }
        if shown.lossless {
            return tr("Quality is the model's full output. Balanced trades a little accuracy for memory. Applies when MTPLX restarts.")
        }
        if shown.historyBits == 8, shown.operandBits >= 16 {
            return tr("Attention history in 8 bits: about half the memory per token of context, so a longer context fits. Answers can differ slightly from Quality. Applies when MTPLX restarts.")
        }
        return tr("Answers can differ slightly from Quality. Applies when MTPLX restarts.")
    }

    /// The parts the shown position sets and, where the model offers a
    /// choice, what a change costs: prompts are saved per position (the
    /// position is part of a conversation's cache identity), so the next
    /// turn of each conversation reads its prompt again.
    private func parts(_ position: PrecisionPositions.Position, changeable: Bool) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 4) {
                GridRow {
                    Text(tr("Attention history"))
                    Text(Self.width(position.historyBits))
                }
                GridRow {
                    Text(tr("Wide matrix operands"))
                    Text(Self.width(position.operandBits))
                }
            }
            if changeable {
                Text(tr("After a change, each conversation you continue reads its whole prompt again once: saved prompts are kept per position."))
                    .foregroundStyle(Brand.typeTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    static func title(_ position: MTPLXPrecision) -> String {
        switch position {
        case .quality: return tr("Quality")
        case .balanced: return tr("Balanced")
        case .speed: return tr("Speed")
        }
    }

    static func width(_ bits: Int) -> String {
        bits >= 16 ? tr("%lld-bit, exact", bits) : tr("%lld-bit", bits)
    }
}
