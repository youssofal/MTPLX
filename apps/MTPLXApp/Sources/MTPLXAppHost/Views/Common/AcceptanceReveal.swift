import SwiftUI
import MTPLXAppCore

// MARK: - AcceptanceReveal
//
// Shared rendering primitives for the "AR vs MTP acceptance + TPS"
// reveal both the onboarding TuneStep and the Forge VerifyStage
// display. Extracted here so visual consistency is enforced by the
// shared codepath rather than by two parallel inline implementations
// drifting out of sync.
//
// Data input is the small `AcceptanceRevealData` value type below;
// the two callsites construct it via per-source adapters (one from
// `TuneResult`, one from `ForgeVerification`). The components
// themselves are display-only - they don't reach back into any
// orchestrator or state machine.
//
// Onboarding's TuneStep currently keeps its existing inline copies
// of these primitives intact; a future commit can refactor it to
// consume these shared components without risk to the proven
// onboarding flow. The Forge VerifyStage uses them straight away.

// MARK: - AcceptanceRevealData

public struct AcceptanceRevealData: Equatable, Sendable {
    public struct Row: Identifiable, Equatable, Sendable {
        public let id: String
        public var label: String          // "Base", "D1", "D2", "D3"
        public var tokS: Double
        public var meanAcceptance: Double? // 0...1, nil when unavailable
        public var isWinner: Bool

        public init(id: String, label: String, tokS: Double, meanAcceptance: Double?, isWinner: Bool = false) {
            self.id = id
            self.label = label
            self.tokS = tokS
            self.meanAcceptance = meanAcceptance
            self.isWinner = isWinner
        }
    }

    public var headline: String
    public var arTokS: Double
    public var bestTokS: Double
    public var multiplierVsAr: Double
    public var rows: [Row]

    public init(
        headline: String,
        arTokS: Double,
        bestTokS: Double,
        multiplierVsAr: Double,
        rows: [Row]
    ) {
        self.headline = headline
        self.arTokS = arTokS
        self.bestTokS = bestTokS
        self.multiplierVsAr = multiplierVsAr
        self.rows = rows
    }

    /// Build from a ForgeVerification record. Rows are AR first, then
    /// each MTP depth in ascending order.
    public static func from(_ verification: ForgeVerification) -> AcceptanceRevealData {
        var rows: [Row] = []
        rows.append(Row(
            id: "ar",
            label: tr("Base"),
            tokS: verification.arTokS,
            meanAcceptance: 1.0,
            isWinner: verification.bestDepth == 0
        ))
        let depths = verification.tokSByDepth.keys.sorted()
        for depth in depths {
            let tokS = verification.tokSByDepth[depth] ?? 0
            let mean = verification.meanAcceptance(for: depth)
            let isWinner = depth == verification.bestDepth
            let label = (isWinner && verification.isBlockDrafter)
                ? tr("Block")
                : tr("D%lld", depth)
            rows.append(Row(
                id: "d\(depth)",
                label: label,
                tokS: tokS,
                meanAcceptance: mean,
                isWinner: isWinner
            ))
        }
        let headline: String
        if verification.bestDepth == 0 {
            headline = tr("Baseline is fastest on this Mac.")
        } else if verification.isBlockDrafter {
            headline = tr("Block Drafter is fastest on this Mac.")
        } else {
            headline = tr("Depth %lld is fastest on this Mac.", verification.bestDepth)
        }
        let bestTokS = verification.bestDepth == 0
            ? verification.arTokS
            : (verification.tokSByDepth[verification.bestDepth] ?? verification.tokSByDepth.values.max() ?? 0)
        return AcceptanceRevealData(
            headline: headline,
            arTokS: verification.arTokS,
            bestTokS: bestTokS,
            multiplierVsAr: verification.multiplierVsAr,
            rows: rows
        )
    }
}

// MARK: - AcceptanceRevealTPSPanel
//
// "Before → After" hero. The "after" number is the loudest
// typographic element so the user gets a visual reward for sitting
// through the verification pass; the multiplier hovers to the right
// as the headline secondary payoff. The previous "huge 40pt 1.89×
// stacked below the before/after row" felt like two reveals fighting
// for the same eye-line; this single horizontal composition reads as
// one phrase: "23.6 → 44.7 · 1.89× faster."

public struct AcceptanceRevealTPSPanel: View {
    public let data: AcceptanceRevealData

    public init(data: AcceptanceRevealData) {
        self.data = data
    }

    public var body: some View {
        let showReveal = data.arTokS > 0
            && data.bestTokS > 0
            && data.multiplierVsAr > 1.0
        Group {
            if showReveal {
                // In a narrow window the gaps give way, not the numbers:
                // "112.4" broken over two lines read as "112." and "4".
                ViewThatFits(in: .horizontal) {
                    beforeAndNow(gap: 22)
                    beforeAndNow(gap: 10)
                }
            } else {
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text(String(format: "%.1f", locale: L10n.language.locale, data.bestTokS))
                        .font(.system(size: 32, weight: .heavy, design: .rounded))
                        .foregroundStyle(Brand.typeHi)
                        .monospacedDigit()
                    Text(tr("tok/s"))
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .foregroundStyle(Brand.typeSecondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(accessibilityLabel)
    }

    private func beforeAndNow(gap: CGFloat) -> some View {
        HStack(alignment: .center, spacing: gap) {
            beforeColumn
            arrow
            afterColumn
            Spacer(minLength: 8)
            multiplierColumn
        }
    }

    private var beforeColumn: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(tr("BEFORE"))
                .font(.system(size: 9, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.2))
                .foregroundStyle(Brand.typeTertiary)
            Text(String(format: "%.1f", locale: L10n.language.locale, data.arTokS))
                .font(.system(size: 22, weight: .medium, design: .rounded))
                .foregroundStyle(Brand.typeTertiary)
                .monospacedDigit()
        }
    }

    private var arrow: some View {
        Image(systemName: "arrow.right")
            .font(.system(size: 13, weight: .heavy))
            .foregroundStyle(Brand.typeTertiary.opacity(0.7))
            .padding(.top, 10)
    }

    private var afterColumn: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(tr("NOW"))
                .font(.system(size: 9, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.2))
                .foregroundStyle(Brand.typeBody)
            Text(String(format: "%.1f", locale: L10n.language.locale, data.bestTokS))
                .font(.system(size: 32, weight: .heavy, design: .rounded))
                .foregroundStyle(Brand.typeHi)
                .monospacedDigit()
                .contentTransition(.numericText())
        }
    }

    private var multiplierColumn: some View {
        VStack(alignment: .trailing, spacing: 2) {
            Text(tr("%.2f×", data.multiplierVsAr))
                .font(.system(size: 28, weight: .heavy, design: .rounded))
                .foregroundStyle(Brand.typeHi)
                .contentTransition(.numericText())
            Text(tr("FASTER"))
                .font(.system(size: 9, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.4))
                .foregroundStyle(Brand.typeSecondary)
        }
    }

    private var accessibilityLabel: String {
        if data.arTokS > 0 && data.bestTokS > 0 {
            return String(
                format: "From %.1f tokens per second to %.1f tokens per second, %.2f times faster",
                data.arTokS, data.bestTokS, data.multiplierVsAr
            )
        }
        return tr("%.1f tokens per second", data.bestTokS)
    }
}

// MARK: - AcceptanceBarGrid
//
// Per-depth horizontal bars showing mean acceptance, with tok/s
// printed on the right. Same colour ladder as TuneStep
// (green ≥ 0.9, blue ≥ 0.7, amber ≥ 0.5, red below). Winner row
// gets a subtle accent ring so the eye finds it without a label.
//
// The AR row is rendered specially: it has no real "acceptance" to
// report (AR generates one token at a time - there are no MTP
// predictions to accept or reject), so we show its tok/s as a
// monospace baseline value and skip the meaningless full-width bar
// that earlier versions painted as 100% green. That bar was the
// reason the reveal card seemed to grow a stray thick horizontal
// line.

public struct AcceptanceBarGrid: View {
    public let data: AcceptanceRevealData

    public init(data: AcceptanceRevealData) {
        self.data = data
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(tr("MTP ACCEPTANCE"))
                .font(.system(size: 9, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.2))
                .foregroundStyle(Brand.typeTertiary)
            VStack(spacing: 7) {
                ForEach(data.rows) { row in
                    if row.id == "ar" {
                        ARBaselineRow(row: row)
                    } else {
                        AcceptanceBarRow(row: row)
                    }
                }
            }
        }
    }
}

private struct ARBaselineRow: View {
    let row: AcceptanceRevealData.Row

    var body: some View {
        HStack(spacing: 10) {
            Text(row.label)
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .foregroundStyle(Brand.typeTertiary)
                .fixedSize()
                .frame(minWidth: 24, alignment: .leading)
            Text(tr("baseline (no MTP predictions)"))
                .font(.system(size: 11, weight: .regular))
                .foregroundStyle(Brand.typeTertiary)
            Spacer(minLength: 4)
            Text(tr("%.1f tok/s", row.tokS))
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(Brand.typeTertiary)
                .monospacedDigit()
        }
    }
}

private struct AcceptanceBarRow: View {
    let row: AcceptanceRevealData.Row

    var body: some View {
        HStack(spacing: 10) {
            Text(row.label)
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .foregroundStyle(row.isWinner ? Brand.typeHi : Brand.typeSecondary)
                .frame(width: row.label.count > 2 ? 42 : 24, alignment: .leading)
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Brand.separator.opacity(0.35))
                    if let rate = row.meanAcceptance {
                        Capsule()
                            .fill(acceptanceColor(rate))
                            .frame(width: max(4, geo.size.width * max(0, min(1, rate))))
                    }
                }
            }
            .frame(height: 6)
            Text(row.meanAcceptance.map { String(format: "%.0f%%", $0 * 100) } ?? tr("n/a"))
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .foregroundStyle(Brand.typeTertiary)
                .monospacedDigit()
                .frame(width: 36, alignment: .trailing)
            Text(tr("%.1f tok/s", row.tokS))
                .font(.system(size: 11, weight: row.isWinner ? .semibold : .medium, design: .monospaced))
                .foregroundStyle(row.isWinner ? Brand.typeHi : Brand.typeSecondary)
                .monospacedDigit()
                .frame(width: 76, alignment: .trailing)
        }
    }
}

func acceptanceColor(_ rate: Double) -> Color {
    if rate >= 0.9 { return Brand.success }
    if rate >= 0.7 { return Brand.accentChrome }
    if rate >= 0.5 { return Brand.warning }
    return Brand.danger
}
