import SwiftUI
import MTPLXAppCore

// MARK: - PlanStage
//
// Read-only summary of what Forge is about to do, with an Advanced
// disclosure that exposes the recipe knobs (body bits, group size,
// MTP policy, precision) for power users. The default-collapsed pattern keeps
// the page calm; users who want to tune don't have to dig.
//
// Hard rule baked in: setting `mtpPolicy = .requantize` triggers a
// loud warning chip + a checkbox the user has to tick before the
// footer "Start build" pill unlocks. Evidence: mlx-lm PR #990 review
// shows quantising MTP weights collapses MoE acceptance to 5-11%.
// The orchestrator's `state.canAdvance` already enforces the gate;
// the warning chip is the user-visible half.

struct PlanStage: View {
    @EnvironmentObject private var orchestrator: ForgeOrchestrator
    @EnvironmentObject private var backend: MTPLXBackendStore
    @EnvironmentObject private var themeStore: ThemeStore
    @EnvironmentObject private var stopCoordinator: AppStopCoordinator

    @State private var showingAdvanced: Bool = false
    @State private var localRecipe: ForgeRecipe = ForgeRecipe()
    @State private var modelNameEdit: String = ""
    @State private var pendingDaemonConfirm: Bool = false

    private var motionEnabled: Bool {
        !themeStore.reduceMotionPreference
    }

    private var feasibility: ModelFeasibilityVerdict? {
        orchestrator.evaluateFeasibility(modelLibrary: backend.configuration.modelLibrary)
    }

    var body: some View {
        ForgeStageShell(
            title: tr("Review the build"),
            subtitle: tr("Defaults are picked for your Mac. Open Advanced if you want to tweak."),
            step: .plan,
            symbol: "checklist",
            symbolTint: Brand.typeBody,
            onBack: { orchestrator.goBack() }
        ) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    canceledBuildRow
                    sourceRow
                    modelNameRow
                    feasibilityRow
                    diskPreflightRow
                    daemonCoexistenceRow
                    recipeSummaryRow
                    advancedDisclosure
                    if localRecipe.degradesMtp {
                        degradedMtpWarning
                    }
                    Spacer(minLength: 0)
                }
            }
            .onAppear {
                localRecipe = orchestrator.state.recipe
                loadModelNameFromState()
            }
            .onChange(of: orchestrator.state.recipe) { _, newValue in
                if localRecipe != newValue { localRecipe = newValue }
            }
        } footer: {
            ForgePrimaryButton(
                tr("Start build"),
                icon: "hammer.fill",
                isEnabled: orchestrator.state.canAdvance && !modelNameCollisionDetected
            ) {
                attemptStartBuild()
            }
        }
        .confirmationDialog(
            tr("Build a model while one is running?"),
            isPresented: $pendingDaemonConfirm,
            titleVisibility: .visible
        ) {
            Button(tr("Unload the model and build"), role: .destructive) {
                pauseDaemonAndForge()
            }
            Button(tr("Build anyway (memory may run tight)")) {
                syncModelNameToState()
                orchestrator.startBuild(modelLibrary: backend.configuration.modelLibrary)
            }
            Button(tr("Cancel"), role: .cancel) {}
        } message: {
            Text(tr("Building a model and running one share the same memory. Unloading the running model first is safer."))
        }
    }

    // MARK: - Build entry point

    private func attemptStartBuild() {
        syncModelNameToState()
        guard !modelNameCollisionDetected else { return }
        if backend.daemonState.kind == .running {
            pendingDaemonConfirm = true
            return
        }
        orchestrator.startBuild(modelLibrary: backend.configuration.modelLibrary)
    }

    private func pauseDaemonAndForge() {
        Task {
            await stopCoordinator.stopAll(reason: "forge_pause_daemon")
            await MainActor.run {
                syncModelNameToState()
                orchestrator.startBuild(modelLibrary: backend.configuration.modelLibrary)
            }
        }
    }

    // MARK: - Source summary row

    @ViewBuilder
    private var sourceRow: some View {
        if let probe = orchestrator.state.sourceProbe {
            section(title: tr("Source")) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(probe.hfRepo)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(Brand.typeHi)
                    FlowLayout(spacing: 6) {
                        chip(text: sourceFormatLabel(probe.sourceFormat))
                        if probe.hasMtpWeights {
                            chip(text: tr("MTP weights"), systemImage: "rays")
                        }
                        if let bytes = probe.estimatedSizeBytes, bytes > 0 {
                            chip(text: Format.fileSize(bytes))
                        }
                        if let peak = probe.estimatedPeakGiB, peak > 0 {
                            chip(text: String(format: "~%.0f GB peak", peak), systemImage: "memorychip")
                        }
                    }
                }
            }
        }
    }

    // MARK: - Model name

    @ViewBuilder
    private var modelNameRow: some View {
        section(title: tr("Name")) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    TextField(tr("Model name"), text: $modelNameEdit)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(Brand.typeHi)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .background(textFieldBackground(focused: !modelNameEdit.isEmpty))
                        .onChange(of: modelNameEdit) { _, _ in
                            syncModelNameToState()
                        }
                    Text("-MTPLX")
                        .font(.system(size: 11, weight: .heavy, design: .monospaced))
                        .foregroundStyle(Brand.bgOuter)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 7)
                        .background(
                            Capsule(style: .continuous)
                                .fill(Brand.typeBody)
                        )
                        .accessibilityLabel(tr("MTPLX suffix locked"))
                }
                Text(modelPathPreview)
                    .font(.caption2)
                    .foregroundStyle(Brand.typeTertiary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if modelNameCollisionDetected {
                    modelNameCollisionWarning
                }
            }
        }
    }

    @ViewBuilder
    private var modelNameCollisionWarning: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "folder.fill.badge.questionmark")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(Brand.warning)
                .padding(.top, 1)
            VStack(alignment: .leading, spacing: 4) {
                Text(tr("A model with this name already exists"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(Brand.typeHi)
                Text(tr("Pick the next available name so Forge does not collide with an existing build."))
                    .font(.caption2)
                    .foregroundStyle(Brand.typeSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                Button(tr("Use %@", nextAvailableBaseName())) {
                    modelNameEdit = nextAvailableBaseName()
                    syncModelNameToState()
                }
                .font(.caption2)
                .buttonStyle(.plain)
                .foregroundStyle(Brand.accentChrome)
            }
        }
        .padding(12)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Brand.warning.opacity(0.10))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Brand.warning.opacity(0.40), lineWidth: 0.5)
                )
        )
    }

    // MARK: - Hardware feasibility row

    @ViewBuilder
    private var feasibilityRow: some View {
        section(title: tr("Hardware fit")) {
            VStack(alignment: .leading, spacing: 6) {
                if let verdict = feasibility {
                    feasibilityChip(verdict: verdict)
                } else {
                    Text(tr("Detecting hardware…"))
                        .font(.caption)
                        .foregroundStyle(Brand.typeTertiary)
                }
                if let hw = orchestrator.state.hardware {
                    Text(tr("%@ · %lld GB unified memory", hw.chipName, Int(hw.unifiedMemoryGiB)))
                        .font(.caption2)
                        .foregroundStyle(Brand.typeTertiary)
                }
            }
        }
    }

    private func feasibilityChip(verdict: ModelFeasibilityVerdict) -> some View {
        let (text, color, icon): (String, Color, String)
        switch verdict {
        case .recommended:
            text = tr("Recommended for this Mac"); color = Brand.success; icon = "checkmark.circle.fill"
        case .tightFit:
            text = tr("Tight fit: may swap under long context"); color = Brand.warning; icon = "exclamationmark.triangle.fill"
        case .streamsFromSSD(let percent):
            text = tr("Runs partly from the SSD on this Mac, at about %lld%% of full speed.", percent); color = Brand.warning; icon = "internaldrive"
        case .insufficientMemory(let needs):
            text = tr("Insufficient memory: needs ~%.0f GB safely", needs); color = Brand.danger; icon = "xmark.octagon.fill"
        case .insufficientDisk(let needs):
            text = tr("Insufficient disk: needs ~%.0f GB free", needs); color = Brand.danger; icon = "internaldrive"
        }
        return HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(color)
            Text(text)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(Brand.typeHi)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(
            Capsule(style: .continuous)
                .fill(color.opacity(0.10))
                .overlay(
                    Capsule(style: .continuous)
                        .stroke(color.opacity(0.35), lineWidth: 0.5)
                )
        )
    }

    // MARK: - Disk pre-flight + daemon coexistence

    @ViewBuilder
    private var diskPreflightRow: some View {
        if let probe = orchestrator.state.sourceProbe,
           let sizeBytes = probe.estimatedSizeBytes,
           sizeBytes > 0
        {
            let neededGiB = Double(sizeBytes) / 1_073_741_824.0 * 2.5
            let freeGiB = orchestrator.freeDiskGiB(modelLibrary: backend.configuration.modelLibrary)
            if freeGiB < neededGiB {
                bannerCard(
                    icon: "internaldrive",
                    tint: Brand.warning,
                    headline: tr("Need ~%.0f GB free, you have %.0f GB", neededGiB, freeGiB),
                    detail: tr("The build downloads the model and writes a converted copy. Free up disk space or pick a smaller model.")
                )
            }
        }
    }

    /// After Cancel: what the build left on disk and where.
    @ViewBuilder
    private var canceledBuildRow: some View {
        if let leftover = orchestrator.canceledBuildLeftover {
            bannerCard(
                icon: "internaldrive",
                tint: Brand.typeSecondary,
                headline: tr("Build canceled"),
                detail: leftover.detail
            )
        }
    }

    @ViewBuilder
    private var daemonCoexistenceRow: some View {
        if backend.daemonState.kind == .running {
            bannerCard(
                icon: "bolt.fill",
                tint: Brand.accentChrome,
                headline: tr("A model is loaded"),
                detail: tr("Building will share memory with the running model. You can unload it first when you start the build.")
            )
        }
    }

    private func bannerCard(icon: String, tint: Color, headline: String, detail: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(tint)
                .padding(.top, 1)
            VStack(alignment: .leading, spacing: 4) {
                Text(headline)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(Brand.typeHi)
                Text(detail)
                    .font(.caption2)
                    .foregroundStyle(Brand.typeSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(12)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(tint.opacity(0.08))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(tint.opacity(0.30), lineWidth: 0.5)
                )
        )
    }

    private func textFieldBackground(focused: Bool) -> some View {
        RoundedRectangle(cornerRadius: 8, style: .continuous)
            .fill(Brand.bgOuter)
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .stroke(
                        focused ? Brand.accentChrome.opacity(0.6) : Brand.separator,
                        lineWidth: focused ? 0.75 : 0.5
                    )
            )
    }

    // MARK: - Recipe summary

    @ViewBuilder
    private var recipeSummaryRow: some View {
        section(title: tr("Recipe")) {
            // The page subtitle already says these are picked for this Mac.
            FlowLayout(spacing: 6) {
                chip(text: tr("%lld-bit body", localRecipe.bodyBits))
                chip(text: "g\(localRecipe.bodyGroupSize)")
                chip(text: bodyModeChipLabel(localRecipe.bodyMode))
                chip(text: dtypeChipLabel(localRecipe.bodyDtype))
                chip(text: mtpPolicyLabel(localRecipe.mtpPolicy), systemImage: "shield.lefthalf.filled")
            }
        }
    }

    // MARK: - Advanced (collapsed by default)

    @ViewBuilder
    private var advancedDisclosure: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button {
                withAnimation(motionEnabled ? .spring(response: 0.30, dampingFraction: 0.86) : nil) {
                    showingAdvanced.toggle()
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 10, weight: .semibold))
                        .rotationEffect(.degrees(showingAdvanced ? 90 : 0))
                    Text(tr("Advanced"))
                        .font(.system(size: 11, weight: .semibold))
                        .tracking(letterSpacing(0.4))
                }
                .foregroundStyle(Brand.typeSecondary)
                .padding(.vertical, 4)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            if showingAdvanced {
                RecipeAdvancedEditor(
                    recipe: $localRecipe,
                    formats: ForgeRecipe.bodyFormats(
                        forSource: orchestrator.state.sourceProbe?.hfRepo ?? "",
                        modelType: orchestrator.state.sourceProbe?.modelType
                    ),
                    sourceFormat: orchestrator.state.sourceProbe?.sourceFormat ?? .unknown,
                    sourceRepo: orchestrator.state.sourceProbe?.hfRepo ?? "",
                    modelType: orchestrator.state.sourceProbe?.modelType,
                    onChange: { newRecipe in
                        orchestrator.updateRecipe(newRecipe)
                    }
                )
                .transition(.opacity.combined(with: .offset(y: 4)))
            }
        }
    }

    // MARK: - Degraded MTP warning

    @ViewBuilder
    private var degradedMtpWarning: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(Brand.warning)
                .padding(.top, 1)
            VStack(alignment: .leading, spacing: 6) {
                Text(tr("This setting kills the speed boost"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(Brand.typeHi)
                Text(tr("Compressing the draft head drops its accuracy from about 80% to 10%, so the model would not run faster."))
                    .font(.caption2)
                    .foregroundStyle(Brand.typeSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                Toggle(isOn: ackBinding) {
                    Text(tr("I understand, build it anyway"))
                        .font(.caption)
                        .foregroundStyle(Brand.typeSecondary)
                }
                .toggleStyle(.checkbox)
            }
        }
        .padding(12)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Brand.warning.opacity(0.10))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Brand.warning.opacity(0.40), lineWidth: 0.5)
                )
        )
    }

    private var ackBinding: Binding<Bool> {
        Binding(
            get: { orchestrator.state.hasAcknowledgedDegradedMTP },
            set: { newValue in
                if newValue { orchestrator.acknowledgeDegradedMTP() }
            }
        )
    }

    // MARK: - Helpers

    @ViewBuilder
    private func section<C: View>(title: String, @ViewBuilder content: () -> C) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title.uppercased())
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.5))
                .foregroundStyle(Brand.typeTertiary)
            content()
        }
    }

    private func chip(text: String, systemImage: String? = nil) -> some View {
        HStack(spacing: 4) {
            if let systemImage {
                Image(systemName: systemImage)
                    .font(.system(size: 9, weight: .medium))
            }
            Text(text)
                .font(.system(size: 10, weight: .medium))
        }
        .foregroundStyle(Brand.typeSecondary)
        .padding(.horizontal, 7)
        .padding(.vertical, 2)
        .background(
            Capsule(style: .continuous)
                .strokeBorder(Brand.separator, lineWidth: 0.5)
        )
    }

    private func sourceFormatLabel(_ format: ForgeSourceFormat) -> String {
        switch format {
        case .bf16Native: return tr("BF16 native")
        case .mlxAffine: return tr("MLX-affine")
        case .mlxAffineWithMtp: return tr("MLX-affine + MTP")
        case .compressedTensorsAwq: return tr("compressed-tensors AWQ")
        case .compressedTensorsNvfp4: return tr("compressed-tensors NVFP4")
        case .hfSafetensors: return tr("HF Safetensors")
        case .unknown: return tr("Unknown")
        }
    }

    private func mtpPolicyLabel(_ policy: ForgeRecipe.MTPPolicy) -> String {
        switch policy {
        case .keepBf16: return tr("MTP: keep BF16")
        case .extractFromSidecar: return tr("MTP: extract from sidecar")
        case .requantize: return tr("MTP: requantise (degraded)")
        }
    }

    private func bodyModeChipLabel(_ mode: ForgeRecipe.QuantMode) -> String {
        switch mode {
        case .hadamard: return tr("Hadamard")
        case .affine: return tr("Affine")
        }
    }

    private func dtypeChipLabel(_ dtype: ForgeRecipe.BodyDtype) -> String {
        switch dtype {
        case .auto:
            return HardwareInspector.hostPrefersFP16Forge() ? tr("auto fp16") : tr("auto bf16")
        case .bf16: return "bf16"
        case .fp16: return "fp16"
        }
    }

    private func loadModelNameFromState() {
        let base = ForgeBrandInfo.baseName(fromBrandedName: orchestrator.state.brand.brandedName)
        let fallback = orchestrator.state.sourceProbe.map { ForgeBrandInfo.defaultBaseName(sourceRepo: $0.hfRepo) } ?? tr("Model")
        let next = base.isEmpty ? fallback : base
        if modelNameEdit != next {
            modelNameEdit = next
        }
    }

    private var finalBrandedName: String {
        ForgeBrandInfo.resolvedBrandedName(
            userName: modelNameEdit,
            fallbackSourceRepo: orchestrator.state.sourceProbe?.hfRepo
        )
    }

    private func syncModelNameToState() {
        let next = ForgeBrandInfo(brandedName: finalBrandedName)
        if orchestrator.state.brand != next {
            orchestrator.updateBrand(next)
        }
    }

    private var modelPathPreview: String {
        tr("Forge will save %@/", expandedModelPath)
    }

    private var expandedModelPath: String {
        backend.configuration.modelLibrary.primaryDirectory
            .appendingPathComponent(finalBrandedName, isDirectory: true)
            .path
    }

    private var modelNameCollisionDetected: Bool {
        FileManager.default.fileExists(atPath: expandedModelPath)
    }

    private func nextAvailableBaseName() -> String {
        let base = ForgeBrandInfo.sanitizedBaseName(
            modelNameEdit,
            fallback: orchestrator.state.sourceProbe.map { ForgeBrandInfo.defaultBaseName(sourceRepo: $0.hfRepo) } ?? tr("Model")
        )
        for i in 1...20 {
            let candidateBase = "\(base)-\(i)"
            let candidateName = ForgeBrandInfo.resolvedBrandedName(userName: candidateBase)
            let path = backend.configuration.modelLibrary.primaryDirectory
                .appendingPathComponent(candidateName, isDirectory: true)
                .path
            if !FileManager.default.fileExists(atPath: path) {
                return candidateBase
            }
        }
        return "\(base)-new"
    }
}

// MARK: - RecipeAdvancedEditor
//
// The recipe choices as one card in the shape of a Settings group: a row
// per choice with hairlines between them, the label on the leading edge
// and MTPLX's segmented control on the trailing edge, so the four controls
// end on one line. Help text runs the full width under its row. In a
// language whose choices are too wide for that, every row moves its
// control under its label together, and the controls start on one line
// instead.
//
// Every change propagates immediately to the orchestrator so the
// surrounding summary chips + degraded-MTP warning update in sync. The
// segmented control gives the haptic tick itself.

struct RecipeAdvancedEditor: View {
    @Binding var recipe: ForgeRecipe
    /// The body formats this source can be forged to.
    var formats: [ForgeRecipe.BodyFormat] = ForgeRecipe.allBodyFormats
    var sourceFormat: ForgeSourceFormat = .unknown
    var sourceRepo: String = ""
    var modelType: String? = nil
    var onChange: (ForgeRecipe) -> Void

    private let hostPrefersFP16 = HardwareInspector.hostPrefersFP16Forge()

    /// The widths offered, lowest first.
    var bitsOptions: [Int] {
        Array(Set(formats.map(\.bits))).sorted()
    }

    /// The group sizes offered at the width picked.
    var groupSizeOptions: [Int] {
        Array(Set(formats.filter { $0.bits == recipe.bodyBits }.map(\.groupSize))).sorted()
    }

    /// True when the source narrows the formats: the editor says why.
    var isRestricted: Bool {
        formats.count < ForgeRecipe.allBodyFormats.count
    }

    private var isQwen4Exp: Bool {
        ForgeRecipe.isQwen4ExpSource(repo: sourceRepo, modelType: modelType)
    }

    private var isFreshFloat: Bool {
        ForgeRecipe.isFreshFloatSource(sourceFormat)
    }

    private var allowsHadamard: Bool {
        ForgeRecipe.supportsDefaultHadamard(
            format: sourceFormat,
            sourceRepo: sourceRepo,
            modelType: modelType,
            bodyBits: recipe.bodyBits
        )
    }

    private var modeOptions: [(ForgeRecipe.QuantMode, String)] {
        guard allowsHadamard else {
            return [(.affine, tr("Affine"))]
        }
        return [(.hadamard, tr("Hadamard")), (.affine, tr("Affine"))]
    }

    private var modeCaption: String {
        if !isFreshFloat {
            return tr("Pre-quantized sources keep standard affine weights.")
        }
        if recipe.bodyBits >= 8 {
            return tr("8-bit builds use standard affine quantization. Hadamard rotation applies to 4-bit builds only.")
        }
        if isQwen4Exp {
            return tr("Hadamard rotation spreads weight outliers before 4-bit quantization for better accuracy at full native Metal speed.")
        }
        return tr("Affine is the default for this model. Native Metal kernels for rotated non-Qwen4 models arrive in 3.0.1.")
    }

    var body: some View {
        // One arrangement for the whole card, so the four controls share
        // an edge whichever is used.
        ViewThatFits(in: .horizontal) {
            rows(.trailing)
            rows(.stacked)
        }
        .background {
            // The hairline-colored backing shows through the 0.5 pt gaps
            // between rows.
            ZStack {
                Brand.cardSurface
                Brand.separator
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: Brand.Radii.m, style: .continuous)
                .strokeBorder(Brand.separator, lineWidth: Brand.hairline)
        }
    }

    private func rows(_ layout: SettingsRowLayout) -> some View {
        let policies: [(ForgeRecipe.MTPPolicy, String)] = [
            (.keepBf16, tr("Keep BF16")),
            (.extractFromSidecar, tr("From sidecar")),
            (.requantize, tr("Requantise")),
        ]
        let dtypes: [(ForgeRecipe.BodyDtype, String)] = [
            (.auto, hostPrefersFP16 ? tr("Auto (FP16)") : tr("Auto (BF16)")),
            (.bf16, "BF16"),
            (.fp16, "FP16"),
        ]
        return VStack(alignment: .leading, spacing: Brand.hairline) {
            choiceRow(
                tr("Body bits"),
                identifier: "forge.recipe.body-bits",
                segments: bitsOptions.map { .init(id: String($0), value: $0, title: tr("%lld-bit", $0)) },
                selection: bitsBinding,
                layout: layout
            )
            choiceRow(
                tr("Group size"),
                caption: isRestricted
                    ? tr("This model runs on the Metal engine at 4-bit g32, 4-bit g64 and 8-bit g64 only, so those are the formats offered.")
                    : nil,
                identifier: "forge.recipe.group-size",
                segments: groupSizeOptions.map { .init(id: "g\($0)", value: $0, title: "g\($0)") },
                selection: groupBinding,
                layout: layout
            )
            choiceRow(
                tr("Quantization"),
                caption: modeCaption,
                identifier: "forge.recipe.body-mode",
                segments: modeOptions.map { .init(id: $0.0.rawValue, value: $0.0, title: $0.1) },
                selection: modeBinding,
                layout: layout
            )
            choiceRow(
                tr("MTP policy"),
                identifier: "forge.recipe.mtp-policy",
                segments: policies.map { .init(id: $0.0.rawValue, value: $0.0, title: $0.1) },
                selection: policyBinding,
                layout: layout
            )
            choiceRow(
                tr("Precision"),
                caption: tr("Dtype for the non-quantized weights. FP16 prompt-processes faster on M1/M2 Macs, which have no native BF16."),
                identifier: "forge.recipe.precision",
                segments: dtypes.map { .init(id: $0.0.rawValue, value: $0.0, title: $0.1) },
                selection: dtypeBinding,
                layout: layout
            )
        }
    }

    /// One choice, with the type and metrics of a Settings row.
    private func choiceRow<Value: Hashable>(
        _ label: String,
        caption: String? = nil,
        identifier: String,
        segments: [ChromeSegmentedControl<Value>.Segment],
        selection: Binding<Value>,
        layout: SettingsRowLayout
    ) -> some View {
        let control = ChromeSegmentedControl(
            segments: segments,
            selection: selection,
            identifier: identifier,
            label: label,
            size: .compact
        )
        return Group {
            switch layout {
            case .trailing:
                VStack(alignment: .leading, spacing: 8) {
                    HStack(alignment: .center, spacing: 16) {
                        SettingsRowText(label: label, caption: nil)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        control
                    }
                    if let caption {
                        Text(caption)
                            .font(.system(size: 11))
                            .foregroundStyle(Brand.typeTertiary)
                            .fixedSize(horizontal: false, vertical: true)
                            // Help text wraps, so its one-line width must
                            // not be what says the row does not fit.
                            .frame(idealWidth: 0, maxWidth: .infinity, alignment: .leading)
                    }
                }
            case .stacked:
                VStack(alignment: .leading, spacing: 10) {
                    SettingsRowText(label: label, caption: caption)
                    // Three long choices are wider than a narrow window; a
                    // menu is as wide as one of them.
                    ViewThatFits(in: .horizontal) {
                        control
                        Picker(label, selection: selection) {
                            ForEach(segments) { Text($0.title).tag($0.value) }
                        }
                        .labelsHidden()
                        .pickerStyle(.menu)
                        .accessibilityIdentifier(identifier)
                    }
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity, minHeight: 46, alignment: .leading)
        .background(Brand.cardSurface)
    }

    private var bitsBinding: Binding<Int> {
        Binding(
            get: { recipe.bodyBits },
            set: {
                let wasEightOrMore = recipe.bodyBits >= 8
                var next = recipe
                next.bodyBits = $0
                if wasEightOrMore,
                   ForgeRecipe.supportsDefaultHadamard(
                       format: sourceFormat,
                       sourceRepo: sourceRepo,
                       modelType: modelType,
                       bodyBits: $0
                   )
                {
                    next.bodyMode = .hadamard
                    if formats.contains(ForgeRecipe.BodyFormat(bits: $0, groupSize: 32)) {
                        next.bodyGroupSize = 32
                    }
                }
                // A width that is not offered at the group size in place
                // takes one that is, and 8-bit / pre-quantized builds stay affine.
                next = next.constrained(
                    to: formats,
                    sourceFormat: sourceFormat,
                    sourceRepo: sourceRepo,
                    modelType: modelType
                )
                recipe = next
                onChange(next)
            }
        )
    }

    private var groupBinding: Binding<Int> {
        Binding(
            get: { recipe.bodyGroupSize },
            set: {
                var next = recipe
                next.bodyGroupSize = $0
                recipe = next
                onChange(next)
            }
        )
    }

    private var modeBinding: Binding<ForgeRecipe.QuantMode> {
        Binding(
            get: { recipe.bodyMode },
            set: {
                var next = recipe
                next.bodyMode = $0
                next = next.constrained(
                    to: formats,
                    sourceFormat: sourceFormat,
                    sourceRepo: sourceRepo,
                    modelType: modelType
                )
                recipe = next
                onChange(next)
            }
        )
    }

    private var policyBinding: Binding<ForgeRecipe.MTPPolicy> {
        Binding(
            get: { recipe.mtpPolicy },
            set: {
                var next = recipe
                next.mtpPolicy = $0
                recipe = next
                onChange(next)
            }
        )
    }

    private var dtypeBinding: Binding<ForgeRecipe.BodyDtype> {
        Binding(
            get: { recipe.bodyDtype },
            set: {
                var next = recipe
                next.bodyDtype = $0
                recipe = next
                onChange(next)
            }
        )
    }
}
