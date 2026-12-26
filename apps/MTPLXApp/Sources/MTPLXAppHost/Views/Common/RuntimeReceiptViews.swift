import MTPLXAppCore
import SwiftUI

// MARK: - ComputeModeStrip
//
// The one sign on the Live tab that S-Mode is on: a single quiet line with
// the way back to Default. It is a statement of how the engine is running,
// not a warning, so it wears the app's steel and never a warning color.
// Nothing is drawn on Default.

struct ComputeModeStrip: View {
    /// A restart is under way after the switch was pressed.
    var pending: Bool = false
    let onSwitchToDefault: () -> Void

    @State private var hovering = false

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            ChromeTag(text: MTPLXComputeMode.smodeStandard.title)
                .accessibilityHidden(true)
            Text(tr("S-Mode is on. Faster, and output can differ slightly from Default."))
                .font(.system(size: 11.5))
                .foregroundStyle(Brand.typeSecondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            if pending {
                ProgressView()
                    .controlSize(.small)
                    .scaleEffect(0.72)
                    .frame(width: 14, height: 14)
            } else {
                Button(action: onSwitchToDefault) {
                    Text(tr("Switch to Default"))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(hovering ? Brand.typeHi : Brand.accentChrome)
                        .lineLimit(1)
                        .fixedSize()
                }
                .buttonStyle(.plain)
                .onHover { hovering = $0 }
                .accessibilityIdentifier(ModelControlIdentifier.computeModeStripSwitch)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background {
            RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                .fill(Brand.cardSurface)
                .overlay {
                    RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                        .strokeBorder(Brand.separatorStrong, lineWidth: Brand.hairline)
                }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier(ModelControlIdentifier.computeModeStrip)
    }
}

// MARK: - NativeEngineFallbackBanner
//
// The server runs without its compiled Metal engine. Drawn at the top of
// the Live tab and inside the runtime receipt, in the warning color: this is
// a defect the user should see without opening a card, not a mode.

struct NativeEngineFallbackBanner: View {
    let notice: NativeEngineFallbackNotice

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.title3)
                .foregroundStyle(Brand.warning)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(notice.title)
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Brand.warning)
                Text(notice.message)
                    .font(.caption)
                    .foregroundStyle(Brand.textHighlight.opacity(0.75))
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background {
            RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                .fill(Brand.warning.opacity(0.12))
                .overlay {
                    RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                        .strokeBorder(Brand.warning.opacity(0.45), lineWidth: Brand.hairlineStrong)
                }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier(Self.identifier)
    }

    /// UI automation addresses the banner by this name.
    static let identifier = "runtime.native-engine-fallback"
}

// MARK: - RuntimeReceiptReadout

/// What the runtime receipt shows, worked out from `/health`. Kept apart
/// from the view so every figure and word can be checked without drawing.
///
/// A stage that has run nothing has no percentage and reads "--". It never
/// reads 100: an engine that has served no round has proved nothing yet.
struct RuntimeReceiptReadout: Equatable {
    struct Stage: Equatable, Identifiable {
        /// Stable, lowercase: the tail of the stage's accessibility identifier.
        let id: String
        let label: String
        /// "98.4%" or "--".
        let value: String
        /// 0...1 for the bar; nil when nothing has run.
        let fraction: Double?
        /// Measured, short of fully native, and not only by first-time rounds.
        let isShort: Bool
    }

    struct Fallback: Equatable, Identifiable {
        let reason: String
        let count: String
        var id: String { reason }
    }

    struct Setting: Equatable, Identifiable {
        let label: String
        let value: String
        var id: String { label }
    }

    /// Below this a measured stage is drawn as falling short.
    static let fullyNativeFloor = 99.0

    let nativeEngineActive: Bool
    /// Set when the compiled engine itself did not load, which is more
    /// than one model running off the native routes.
    let engineFallback: NativeEngineFallbackNotice?
    let engineVersion: String?
    /// Native rounds first, then prefill, draft and verify.
    let stages: [Stage]
    /// The most frequent fallbacks, at most four.
    let fallbacks: [Fallback]
    /// How many more reasons there are than the four shown.
    let moreFallbacks: Int
    /// "6 of 13" while the engine prepares sizes of chat and group ahead.
    let gettingReady: String?
    /// "38", the rounds that were the first of their size. They are no fallbacks.
    let firstTimeRounds: String?
    /// What the daemon runs as: mode, speculation, attention, KV, n-gram.
    let settings: [Setting]
    /// "12.40 J (IOREPORT)", only when energy is measured.
    let energy: String?
    /// "0.474 J/tok": the energy of the answers over the tokens they wrote.
    /// Not a share of `energy`, which also counts the time without an answer.
    let energyPerToken: String?

    init(
        health: HealthPayload,
        activeComputeMode: MTPLXComputeMode,
        joulesPerToken: Double? = nil
    ) {
        nativeEngineActive = health.effectiveNativeEngineActive
        engineFallback = NativeEngineFallbackNotice.from(health)
        let version = health.runtimeReceipt?.engineVersion ?? health.nativeEngineVersion
        engineVersion = (version?.isEmpty == false && version != "0.0.0") ? version : nil

        let coverage = health.nativeStageCoverage
        let declines = health.effectiveDeclineCounters
        func isFirst(_ reason: String) -> Bool { HealthPayload.firstTimeReasons.contains(reason) }
        let first = declines.reduce(0) { isFirst($1.reason) ? $0 + $1.count : $0 }
        // A start needs a few dozen. More than that, and more than one step in
        // twenty, is not the first time: something goes on recording, and that
        // is a fallback like any other.
        let once = first > 0 && first <= max(60, coverage.steps / 20)
        firstTimeRounds = once ? Format.integer(first) : nil
        gettingReady = health.preparation.map { tr("%@ of %@", Format.integer($0.done), Format.integer($0.of)) }

        let explained = once && coverage.missed <= first
        stages = [
            Self.stage("native-rounds", tr("Native Rounds"), health.effectiveNativeRoundPct, explained: explained),
            Self.stage("prefill", tr("Prefill"), coverage.prefillNativePct, explained: explained),
            Self.stage("draft", tr("Draft"), coverage.draftNativePct, explained: explained),
            Self.stage("verify", tr("Verify"), coverage.verifyNativePct, explained: explained),
        ]

        let ranked = declines.filter { !(once && isFirst($0.reason)) }
        fallbacks = ranked.prefix(4).map {
            Fallback(reason: $0.reason, count: Format.integer($0.count))
        }
        moreFallbacks = max(0, ranked.count - 4)

        let runtime = health.effectiveSModeRuntime
        var rows = [Setting(label: tr("Mode"), value: activeComputeMode.title)]
        func add(_ label: String, _ raw: String?) {
            guard let raw, !raw.isEmpty else { return }
            rows.append(Setting(label: label, value: raw))
        }
        add(tr("Speculation"), runtime?.speculationActive)
        add(tr("Attention quant"), runtime?.attentionQuantActive)
        add(tr("KV cache quant"), runtime?.kvQuantActive)
        if let placement = runtime?.ngramTablePlacement {
            rows.append(Setting(label: tr("N-Gram Table"), value: placement.title))
        } else {
            add(tr("N-Gram Table"), runtime?.ngramTableActive)
        }
        settings = rows

        energy = health.effectiveEnergyJoules.map {
            String(format: "%.2f J (%@)", $0, health.effectiveEnergySource.uppercased())
        }
        energyPerToken = joulesPerToken.map { String(format: "%.3f J/tok", $0) }
    }

    private static func stage(_ id: String, _ label: String, _ pct: Double?, explained: Bool) -> Stage {
        let measured = pct.flatMap { $0.isFinite ? $0 : nil }
        return Stage(
            id: id,
            label: label,
            value: NativeStageCoverage.text(measured),
            fraction: measured.map { max(0, min(1, $0 / 100)) },
            isShort: measured.map { $0 < fullyNativeFloor && !explained } ?? false
        )
    }
}

// MARK: - RuntimeReceiptHUD

/// The runtime receipt on the System tab: how much of each stage ran on the
/// Metal engine, every fallback the daemon counted, and what it is actually
/// running as. The V3 badge is gated on `effectiveNativeEngineActive`.
struct RuntimeReceiptHUD: View {
    let readout: RuntimeReceiptReadout

    init(health: HealthPayload, activeComputeMode: MTPLXComputeMode, joulesPerToken: Double? = nil) {
        readout = RuntimeReceiptReadout(
            health: health,
            activeComputeMode: activeComputeMode,
            joulesPerToken: joulesPerToken
        )
    }

    var body: some View {
        Card(tr("Runtime Receipt")) {
            HStack(spacing: 8) {
                if let version = readout.engineVersion {
                    Text(verbatim: "v\(version)")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Brand.typeTertiary)
                }
                if readout.nativeEngineActive {
                    V3Badge()
                } else {
                    ChromeTag(text: tr("MLX Fallback"), tint: Brand.warning)
                }
            }
        } content: {
            VStack(alignment: .leading, spacing: 16) {
                if let notice = readout.engineFallback {
                    NativeEngineFallbackBanner(notice: notice)
                }
                EqualColumnsLayout(spacing: 20) {
                    ForEach(readout.stages) { stage in
                        stageMeter(stage)
                    }
                }
                if !readout.fallbacks.isEmpty {
                    fallbackList
                }
                FlowLayout(spacing: 18) {
                    ForEach(readout.settings) { setting in
                        fact(label: setting.label, value: setting.value)
                    }
                    if let energy = readout.energy {
                        fact(label: tr("SoC energy since the start"), value: energy)
                    }
                    if let perToken = readout.energyPerToken {
                        fact(label: tr("Energy per token"), value: perToken)
                            .help(tr("What the whole chip used while it worked on your answers, reading the prompts included, for each token it wrote since the start."))
                    }
                    if let gettingReady = readout.gettingReady {
                        fact(label: tr("Getting ready"), value: gettingReady).help(firstTimeHelp)
                    }
                    if let rounds = readout.firstTimeRounds {
                        fact(label: tr("First-time rounds"), value: rounds).help(firstTimeHelp)
                    }
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier(ModelControlIdentifier.runtimeReceipt)
    }

    private var firstTimeHelp: String {
        tr("After a start, MTPLX runs the first rounds of each chat length and each number of agents slowly once, to record and check them. In quiet moments it does this ahead of time.")
    }

    /// One stage: its name, its share, and a hairline bar of that share.
    /// A stage that has run nothing shows "--" over an empty bar.
    private func stageMeter(_ stage: RuntimeReceiptReadout.Stage) -> some View {
        let tint = stage.fraction == nil
            ? Brand.typeTertiary
            : (stage.isShort ? Brand.warning : Brand.typeHi)
        return VStack(alignment: .leading, spacing: 7) {
            Text(stage.label.uppercased())
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.4))
                .foregroundStyle(Brand.typeTertiary)
                .lineLimit(1)
                .minimumScaleFactor(0.7)
            Text(verbatim: stage.value)
                .font(.system(size: 19, weight: .bold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(tint)
                .contentTransition(.numericText())
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            GeometryReader { proxy in
                ZStack(alignment: .leading) {
                    Capsule(style: .continuous)
                        .fill(Brand.wash.opacity(0.08))
                    if let fraction = stage.fraction {
                        Capsule(style: .continuous)
                            .fill(stage.isShort ? Brand.warning : Brand.accentChrome)
                            .frame(width: max(3, proxy.size.width * fraction))
                    }
                }
            }
            .frame(height: 3)
            .accessibilityHidden(true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .ignore)
        .accessibilityIdentifier("\(ModelControlIdentifier.runtimeReceipt).\(stage.id)")
        .accessibilityLabel(stage.label)
        .accessibilityValue(stage.value == "--" ? tr("Not measured yet") : stage.value)
    }

    /// Every fallback is a defect to chase, so each is named with its count.
    private var fallbackList: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(tr("Fallbacks").uppercased())
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.4))
                .foregroundStyle(Brand.warning)
            ForEach(readout.fallbacks) { fallback in
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    Text(verbatim: fallback.reason)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(Brand.typeBody)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .textSelection(.enabled)
                    Spacer(minLength: 8)
                    Text(verbatim: fallback.count)
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(Brand.warning)
                }
            }
            if readout.moreFallbacks > 0 {
                Text(tr("and %lld more", readout.moreFallbacks))
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(Brand.typeTertiary)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background {
            RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                .fill(Brand.warning.opacity(0.06))
                .overlay {
                    RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                        .strokeBorder(Brand.warning.opacity(0.22), lineWidth: Brand.hairline)
                }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("\(ModelControlIdentifier.runtimeReceipt).fallbacks")
    }

    private func fact(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label.uppercased())
                .font(.system(size: 9.5, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.2))
                .foregroundStyle(Brand.typeTertiary)
            Text(verbatim: value)
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(Brand.typeBody)
                .lineLimit(1)
        }
        .accessibilityElement(children: .combine)
    }
}
