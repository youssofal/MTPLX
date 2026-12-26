import SwiftUI
import MTPLXAppCore

// MARK: - TuneStep
//
// Runs `mtplx tune` in the background, shows the selected model
// family's candidate checklist and reveals
// the result card with a throughput grid + "Start chatting" CTA.
//
// First-run onboarding waits for an explicit Start tuning click. If
// fan control is missing, the app installs it before running the
// measured candidates.
//   • Completed tune → reveal measured speed in sequence and allow an
//     explicit rerun without substituting old saved numbers.

struct TuneStep: View {
    @ObservedObject var orchestrator: OnboardingOrchestrator
    /// Set when the finished setup could not be written to disk. The step
    /// stays open with the reason, and its button saves again.
    var saveFailure: String? = nil
    let onFinish: () -> Void
    @State private var hasAutoStarted: Bool = false
    /// The Metal engine serves the picked model on this Mac: the V3 badge
    /// beside its name. The hardware is read again once the runtime is
    /// installed, so on a clean Mac this is the first card that can show it.
    @State private var servedByNativeEngine = false

    var body: some View {
        OnboardingStepContainer(
            title: title,
            subtitle: subtitle,
            stepIndex: OnboardingStep.tune.index,
            stepCount: OnboardingStep.allCases.count,
            onBack: orchestrator.isTuning ? nil : { orchestrator.returnToModelPick() },
            primary: { primaryButton },
            content: {
                VStack(alignment: .leading, spacing: 12) {
                    if let saveFailure {
                        saveFailureBanner(saveFailure)
                    }
                    content
                }
            }
        )
        .onAppear { onAppearStart() }
        .task(id: orchestrator.state.hardware) {
            let state = orchestrator.state
            servedByNativeEngine = state.resolvedModel.map { state.hardware?.nativeEngineServes($0) ?? false } ?? false
        }
    }

    private var title: String {
        if !supportsTune || orchestrator.tuneResult != nil {
            return tr("You're set")
        }
        return tr("Tuning for your Mac")
    }

    private var subtitle: String? {
        if !supportsTune {
            return nil
        }
        if let status = orchestrator.tuneStatusMessage {
            return status
        }
        if orchestrator.tuneResult != nil {
            return nil
        }
        return tr("Finding the fastest setting for your Mac.")
    }

    @ViewBuilder
    private var primaryButton: some View {
        if !supportsTune || orchestrator.tuneResult != nil {
            // After a failed save the same button saves again: the setup
            // is still in memory, so nothing is downloaded or tuned twice.
            OnboardingPrimaryButton(saveFailure == nil ? tr("Open Dashboard") : tr("Save and open Dashboard")) {
                onFinish()
            }
            .accessibilityIdentifier("onboarding.finish")
        } else if orchestrator.isTuning {
            OnboardingPrimaryButton(tr("Stop")) { orchestrator.cancelTune() }
        } else if orchestrator.tuneFailure != nil {
            OnboardingPrimaryButton(tr("Retry")) { orchestrator.startTune() }
        } else {
            OnboardingPrimaryButton(tr("Start tuning")) { orchestrator.startTune() }
        }
    }

    @ViewBuilder
    private var content: some View {
        if !supportsTune {
            defaultsConfiguredCard
        } else if let result = orchestrator.tuneResult {
            resultCard(result)
        } else {
            checklistView
        }
    }

    private var defaultsConfiguredCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 28, weight: .semibold))
                .foregroundStyle(Brand.success)
            Text(tr("%@ is ready.", modelFamilyLabel))
                .font(.system(.title3, design: .rounded).weight(.semibold))
                .foregroundStyle(Brand.typeHi)
            Text(tr("MTPLX picks the draft settings for this model."))
                .font(.system(size: 13))
                .foregroundStyle(Brand.typeSecondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 12)
            HStack(spacing: 6) {
                pillTag(modelTag)
                if servedByNativeEngine {
                    V3Badge()
                }
                Spacer()
            }
        }
        .onAppear {
            orchestrator.skipTuneForModelDefaults()
        }
    }

    // MARK: - Per-candidate checklist

    private var checklistView: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let status = orchestrator.tuneStatusMessage {
                tuneStatusBanner(status)
            }
            ForEach(orchestrator.tuneCandidates, id: \.self) { candidate in
                candidateRow(for: candidate)
            }
            if let failure = orchestrator.tuneFailure {
                failureBanner(failure)
            }
            Spacer(minLength: 0)
            VStack(alignment: .leading, spacing: 8) {
                Text(tr("Takes a few minutes. Your fans will spin up for accurate timing."))
                    .font(.caption2)
                    .foregroundStyle(Brand.typeTertiary)
                if !orchestrator.isTuning {
                    Button {
                        orchestrator.skipTuneWithSafeDefault()
                    } label: {
                        Text(tr("Skip for now"))
                            .font(.caption.weight(.medium))
                            .foregroundStyle(Brand.typeSecondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(tr("Skip tuning and use a safe default"))
                }
            }
        }
    }

    @ViewBuilder
    private func candidateRow(for candidate: TuneCandidate) -> some View {
        let landed = orchestrator.tuneCandidatesLanded[candidate]
        let isRunning = orchestrator.isTuning
            && orchestrator.tuneStatusMessage == nil
            && landed == nil
            && previousCandidatesDone(before: candidate)
        HStack(spacing: 14) {
            statusIcon(landed: landed != nil, isRunning: isRunning)
            VStack(alignment: .leading, spacing: 2) {
                Text(candidate.displayLabel)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Brand.typeHi)
            }
            Spacer()
            if let landed {
                Text(formatTokS(landed.tokS))
                    .font(.system(size: 13, weight: .semibold, design: .monospaced))
                    .foregroundStyle(Brand.typeBody)
                    .monospacedDigit()
            } else if isRunning {
                Text(tr("running…"))
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(Brand.typeSecondary)
            } else {
                Text("--")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(Brand.typeTertiary)
            }
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Brand.cardSurface)
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Brand.separator, lineWidth: 0.5)
                )
        )
    }

    private func statusIcon(landed: Bool, isRunning: Bool) -> some View {
        Group {
            if landed {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 16, weight: .medium))
                    .foregroundStyle(Brand.success)
            } else if isRunning {
                ProgressView().controlSize(.small)
            } else {
                Image(systemName: "circle.dotted")
                    .font(.system(size: 16, weight: .medium))
                    .foregroundStyle(Brand.typeTertiary)
            }
        }
        .frame(width: 20, height: 20)
    }

    private func previousCandidatesDone(before candidate: TuneCandidate) -> Bool {
        let all = orchestrator.tuneCandidates
        guard let i = all.firstIndex(of: candidate), i > 0 else { return true }
        for j in 0..<i {
            if orchestrator.tuneCandidatesLanded[all[j]] == nil { return false }
        }
        return true
    }

    // MARK: - Result card

    private func resultCard(_ result: TuneResult) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text(headlineForResult(result))
                    .font(.system(.title3, design: .rounded).weight(.semibold))
                    .foregroundStyle(Brand.typeHi)
                Spacer(minLength: 10)
                if supportsTune {
                    rerunButton(isSafeDefault(result) ? tr("Run tuning") : tr("Rerun"))
                }
            }
            Text(result.bestDepth == 0 && result.allCandidates.isEmpty
                ? tr("MTPLX picks the draft settings for this model.")
                : tr("Ready. Open the dashboard to save this setup."))
                .font(.system(size: 13))
                .foregroundStyle(Brand.typeSecondary)
            if isSafeDefault(result) {
                Text(tr("You can run tuning later for measured speed."))
                    .font(.system(size: 12))
                    .foregroundStyle(Brand.typeTertiary)
            }
            if !result.allCandidates.isEmpty {
                TuneThroughputGrid(result: result)
            }
            Spacer(minLength: 12)
            tpsReveal(for: result)
            Spacer(minLength: 12)
            centeredResultTags(for: result)
        }
    }

    private func rerunButton(_ title: String) -> some View {
        Button {
            orchestrator.startTune()
        } label: {
            Label(title, systemImage: "arrow.clockwise")
                .font(.caption.weight(.semibold))
                .foregroundStyle(Brand.typeSecondary)
                .padding(.horizontal, 9)
                .padding(.vertical, 5)
                .background(
                    Capsule(style: .continuous)
                        .fill(Brand.cardSurface)
                        .overlay(
                            Capsule(style: .continuous)
                                .stroke(Brand.separator, lineWidth: 0.5)
                        )
                )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title == "Run tuning" ? tr("Run tuning") : tr("Rerun tuning"))
    }

    private func centeredResultTags(for result: TuneResult) -> some View {
        HStack(spacing: 6) {
            Spacer(minLength: 0)
            pillTag(modelTag)
            if servedByNativeEngine {
                V3Badge()
            }
            pillTag(depthTag(for: result))
            if let chip = orchestrator.state.hardware?.chipName {
                pillTag(chip)
            }
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, alignment: .center)
    }

    private func tuneAnimationID(for result: TuneResult) -> String {
        [
            String(format: "%.3f", result.bestTokS),
            String(format: "%.3f", result.bestMultiplierVsAR),
            result.bestCandidate.rawValue,
            result.allCandidates
                .map { "\($0.candidate.rawValue):\(String(format: "%.3f", $0.tokS))" }
                .joined(separator: "|")
        ].joined(separator: "::")
    }

    // MARK: - TPS reveal (the dopamine moment)

    @ViewBuilder
    private func tpsReveal(for result: TuneResult) -> some View {
        let arRow = result.allCandidates.first { $0.candidate == .ar }
        let bestRow = result.allCandidates.first { $0.candidate == result.bestCandidate }
        let arTokS = arRow?.tokS ?? 0
        let bestTokS = bestRow?.tokS ?? result.bestTokS
        let showReveal = arTokS > 0 && bestTokS > 0 && result.bestMultiplierVsAR > 1.0

        if showReveal {
            TuneResultReveal(
                beforeTokS: arTokS,
                nowTokS: bestTokS,
                multiplier: result.bestMultiplierVsAR,
                animationID: tuneAnimationID(for: result)
            )
        }
    }

    private func headlineForResult(_ result: TuneResult) -> String {
        if result.bestDepth == 0 && result.allCandidates.isEmpty {
            return tr("Model defaults selected.")
        }
        if isSafeDefault(result) {
            return tr("Safe default selected.")
        }
        if result.bestDepth == 0 {
            return tr("Standard mode is fastest on your Mac.")
        }
        return tr("Found your sweet spot.")
    }

    private func isSafeDefault(_ result: TuneResult) -> Bool {
        result.allCandidates.isEmpty && result.bestTokS <= 0
    }

    private var modelTag: String {
        orchestrator.state.resolvedModel?.shortName
            ?? orchestrator.state.resolvedRepoID
            ?? tr("Model")
    }

    private var supportsTune: Bool {
        orchestrator.state.supportsTune
    }

    private var modelFamilyLabel: String {
        switch orchestrator.state.resolvedModelFamily {
        case "gemma4": return tr("Gemma")
        case "step": return tr("Step")
        case "glm": return tr("GLM")
        case "deepseek": return tr("DeepSeek")
        case "qwen3_5": return tr("Qwen 3.5")
        case "qwen3_6": return tr("Qwen 3.6")
        case "qwen3_8": return tr("Qwen 3.8")
        case "qwen4_exp": return tr("Flash-Next")
        // Qwen 4 35B-A3B, Inkling 2 Mini and any other family: the pack's own name.
        default: return orchestrator.state.resolvedModel?.displayName ?? tr("This model")
        }
    }

    private func depthTag(for result: TuneResult) -> String {
        if result.bestDepth == 0 { return tr("Base") }
        if orchestrator.state.resolvedModelFamily == "gemma4" {
            return tr("Block %lld", result.bestDepth)
        }
        return tr("MTP %lld", result.bestDepth)
    }

    /// Same hairline-outline chip vocabulary as `ModelPickStep.badge`
    /// and `ModelPickerOverlay.statusBadge` - caption2 medium SF Pro,
    /// 7/2 padding, separator stroke, no fill. Monospaced semibold
    /// at 10pt read as a stamp; SF Pro at caption2 reads as the
    /// macOS-native chrome label the result panel needs.
    private func pillTag(_ text: String) -> some View {
        Text(text)
            .font(.caption2.weight(.medium))
            .foregroundStyle(Brand.typeSecondary)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(
                Capsule(style: .continuous)
                    .strokeBorder(Brand.separator, lineWidth: 0.5)
            )
    }

    /// The finished setup could not be written. Says so, says what is safe,
    /// and leaves the button below to save again.
    private func saveFailureBanner(_ reason: String) -> some View {
        noticeBanner(
            title: tr("Couldn't save your setup"),
            // The system's reason first, then what is safe, on its own line.
            message: reason + "\n"
                + tr("Your model and tuning are kept, so nothing is downloaded again. Press the button below to save again.")
        )
        .accessibilityIdentifier("onboarding.save-failure")
    }

    private func failureBanner(_ message: String) -> some View {
        noticeBanner(title: tr("Tuning didn't finish"), message: message)
    }

    private func noticeBanner(title: String, message: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 14))
                .foregroundStyle(Brand.warning)
            VStack(alignment: .leading, spacing: 4) {
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(Brand.typeHi)
                Text(message)
                    .font(.system(size: 11))
                    .foregroundStyle(Brand.typeSecondary)
                    .lineLimit(4)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Brand.warning.opacity(0.10))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Brand.warning.opacity(0.4), lineWidth: 0.5)
                )
        )
    }

    private func tuneStatusBanner(_ message: String) -> some View {
        HStack(alignment: .center, spacing: 10) {
            ProgressView()
                .controlSize(.small)
            Text(message)
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Brand.typeBody)
            Spacer(minLength: 0)
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Brand.cardSurface)
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Brand.separator, lineWidth: 0.5)
                )
        )
    }

    // MARK: - Lifecycle

    private func onAppearStart() {
        guard !hasAutoStarted else { return }
        hasAutoStarted = true
        guard supportsTune else {
            orchestrator.skipTuneForModelDefaults()
            return
        }
    }

    // MARK: - Formatting

    private func formatTokS(_ tokS: Double) -> String {
        if tokS <= 0 { return "--" }
        return tr("%.1f tok/s", tokS)
    }
}

// MARK: - TuneThroughputGrid

private struct TuneThroughputGrid: View {
    let result: TuneResult
    @EnvironmentObject private var themeStore: ThemeStore
    @State private var visibleRows: Int = 0
    @State private var barProgress: Double = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(tr("THROUGHPUT"))
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.0))
                .foregroundStyle(Brand.typeSecondary)
            ForEach(Array(result.allCandidates.enumerated()), id: \.element.candidate) { index, candidate in
                throughputBar(
                    for: candidate,
                    maxTokS: maxTokS,
                    isBest: candidate.candidate == result.bestCandidate,
                    progress: barProgress
                )
                .opacity(index < visibleRows ? 1 : 0)
                .offset(y: index < visibleRows ? 0 : 5)
            }
        }
        .task(id: animationID) {
            await runReveal()
        }
    }

    private var maxTokS: Double {
        max(0.001, result.allCandidates.map(\.tokS).max() ?? 0.001)
    }

    private var animationID: String {
        result.allCandidates
            .map { "\($0.candidate.rawValue):\(String(format: "%.3f", $0.tokS))" }
            .joined(separator: "|")
    }

    @MainActor
    private func runReveal() async {
        visibleRows = 0
        barProgress = 0
        guard !themeStore.reduceMotionPreference else {
            visibleRows = result.allCandidates.count
            barProgress = 1
            return
        }
        for index in result.allCandidates.indices {
            try? await Task.sleep(nanoseconds: 45_000_000)
            guard !Task.isCancelled else { return }
            withAnimation(.spring(response: 0.28, dampingFraction: 0.86)) {
                visibleRows = index + 1
            }
        }
        try? await Task.sleep(nanoseconds: 70_000_000)
        guard !Task.isCancelled else { return }
        withAnimation(.easeOut(duration: 0.7)) {
            barProgress = 1
        }
    }

    private func throughputBar(
        for candidate: TuneCandidateResult,
        maxTokS: Double,
        isBest: Bool,
        progress: Double
    ) -> some View {
        let ratio = max(0, min(1, candidate.tokS / maxTokS)) * max(0, min(1, progress))
        return HStack(spacing: 10) {
            Text(candidate.candidate.compactLabel)
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .foregroundStyle(isBest ? Brand.typeHi : Brand.typeSecondary)
                .frame(width: 42, alignment: .leading)
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Brand.separator.opacity(0.4))
                    Capsule()
                        .fill(isBest ? Brand.success : Brand.accentChrome)
                        .frame(width: max(4, geo.size.width * ratio))
                }
            }
            .frame(height: 6)
            Text(tr("%.1f tok/s", candidate.tokS))
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(isBest ? Brand.typeHi : Brand.typeSecondary)
                .monospacedDigit()
                .frame(width: 78, alignment: .trailing)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(String(
            format: "%@ %.1f tokens per second%@",
            candidate.candidate.displayLabel,
            candidate.tokS,
            isBest ? tr(", selected") : ""
        ))
    }
}

// MARK: - TuneResultReveal

private struct TuneResultReveal: View {
    let beforeTokS: Double
    let nowTokS: Double
    let multiplier: Double
    let animationID: String
    @EnvironmentObject private var themeStore: ThemeStore
    @State private var revealStage: Int = 0
    @State private var animatedBefore: Double = 0
    @State private var animatedNow: Double = 0
    @State private var animatedMultiplier: Double = 1

    var body: some View {
        VStack(spacing: 10) {
            HStack(spacing: 6) {
                metricBefore
                Image(systemName: "arrow.right")
                    .font(.system(size: 16, weight: .heavy))
                    .foregroundStyle(Brand.typeTertiary)
                    .opacity(revealStage >= 2 ? 1 : 0)
                    .offset(towardsTrailing: revealStage >= 2 ? 0 : -5)
                metricNow
            }
            .frame(maxWidth: .infinity, alignment: .center)
            multiplierBlock
                .padding(.top, 6)
        }
        .frame(maxWidth: .infinity)
        .task(id: animationID) {
            await runReveal()
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(String(
            format: "From %.1f tokens per second to %.1f tokens per second, %.2f times faster",
            beforeTokS,
            nowTokS,
            multiplier
        ))
    }

    private var metricBefore: some View {
        VStack(alignment: .trailing, spacing: 2) {
            Text(String(format: "%.1f", animatedBefore))
                .font(.system(size: 22, weight: .medium, design: .rounded))
                .foregroundStyle(Brand.typeSecondary)
                .monospacedDigit()
                .strikethrough(true, color: Brand.typeTertiary.opacity(0.6))
            Text(tr("BEFORE · tok/s"))
                .font(.system(size: 9, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.0))
                .foregroundStyle(Brand.typeTertiary)
        }
        .opacity(revealStage >= 1 ? 1 : 0)
        .offset(y: revealStage >= 1 ? 0 : 6)
    }

    private var metricNow: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(String(format: "%.1f", animatedNow))
                .font(.system(size: 32, weight: .heavy, design: .rounded))
                .foregroundStyle(Brand.typeHi)
                .monospacedDigit()
            Text(tr("NOW · tok/s"))
                .font(.system(size: 9, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.0))
                .foregroundStyle(Brand.typeBody)
        }
        .opacity(revealStage >= 2 ? 1 : 0)
        .offset(y: revealStage >= 2 ? 0 : 8)
    }

    private var multiplierBlock: some View {
        VStack(spacing: 4) {
            Text(tr("%.2f×", animatedMultiplier))
                .font(.system(size: 40, weight: .heavy, design: .rounded))
                .foregroundStyle(Brand.typeHi)
                .monospacedDigit()
                .shadow(color: Brand.typeBody.opacity(0.20), radius: 18, x: 0, y: 6)
            Text(tr("FASTER"))
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.6))
                .foregroundStyle(Brand.typeSecondary)
        }
        .opacity(revealStage >= 3 ? 1 : 0)
        .scaleEffect(revealStage >= 3 ? 1 : 0.94)
    }

    @MainActor
    private func runReveal() async {
        revealStage = 0
        animatedBefore = 0
        animatedNow = beforeTokS
        animatedMultiplier = 1
        guard !themeStore.reduceMotionPreference else {
            revealStage = 3
            animatedBefore = beforeTokS
            animatedNow = nowTokS
            animatedMultiplier = multiplier
            return
        }
        try? await Task.sleep(nanoseconds: 160_000_000)
        guard !Task.isCancelled else { return }
        withAnimation(.spring(response: 0.36, dampingFraction: 0.84)) {
            revealStage = 1
        }
        await tickBefore(to: beforeTokS, duration: 720_000_000)
        try? await Task.sleep(nanoseconds: 620_000_000)
        guard !Task.isCancelled else { return }
        withAnimation(.spring(response: 0.38, dampingFraction: 0.84)) {
            revealStage = 2
        }
        await tickNow(to: nowTokS, duration: 860_000_000)
        try? await Task.sleep(nanoseconds: 720_000_000)
        guard !Task.isCancelled else { return }
        withAnimation(.spring(response: 0.44, dampingFraction: 0.78)) {
            revealStage = 3
        }
        await tickMultiplier(to: multiplier, duration: 900_000_000)
    }

    @MainActor
    private func tickBefore(to target: Double, duration: UInt64) async {
        let start = animatedBefore
        await tickValue(from: start, to: target, duration: duration) { value in
            animatedBefore = value
        }
    }

    @MainActor
    private func tickNow(to target: Double, duration: UInt64) async {
        let start = animatedNow
        await tickValue(from: start, to: target, duration: duration) { value in
            animatedNow = value
        }
    }

    @MainActor
    private func tickMultiplier(to target: Double, duration: UInt64) async {
        let start = animatedMultiplier
        await tickValue(from: start, to: target, duration: duration) { value in
            animatedMultiplier = value
        }
    }

    @MainActor
    private func tickValue(
        from start: Double,
        to target: Double,
        duration: UInt64,
        update: @MainActor (Double) -> Void
    ) async {
        let steps = 34
        let sleep = max(1, duration / UInt64(steps))
        for step in 1...steps {
            try? await Task.sleep(nanoseconds: sleep)
            guard !Task.isCancelled else { return }
            let progress = Double(step) / Double(steps)
            let eased = Self.easeOutCubic(progress)
            update(start + (target - start) * eased)
        }
        update(target)
    }

    private static func easeOutCubic(_ progress: Double) -> Double {
        let t = max(0, min(1, progress))
        let inverse = 1 - t
        return 1 - inverse * inverse * inverse
    }
}
