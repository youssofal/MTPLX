import SwiftUI
import AppKit
import MTPLXAppCore

// MARK: - ModelPickStep
//
// Device-aware recommendation list for first-run onboarding. This is
// intentionally narrower than the global app catalog: onboarding should
// suggest good first choices for this Mac, then provide escape hatches
// for Hugging Face repos and complete local MTPLX folders.

struct ModelPickStep: View {
    @ObservedObject var orchestrator: OnboardingOrchestrator
    @EnvironmentObject private var themeStore: ThemeStore
    @State private var otherInput: String = ""
    @State private var localPathInput: String = ""
    @State private var preparedRows: [PreparedRecommendedModelRow] = []
    @State private var preparedRowsSignature: ModelPickPreparationSignature?
    @State private var prepareRowsTask: Task<Void, Never>?
    @State private var hoveringChoice: ModelPickChoice?
    @FocusState private var otherInputFocused: Bool
    @FocusState private var localPathFocused: Bool

    var body: some View {
        OnboardingStepContainer(
            title: tr("Recommended models"),
            subtitle: subtitleForHardware,
            stepIndex: OnboardingStep.modelPick.index,
            stepCount: OnboardingStep.allCases.count,
            onBack: { orchestrator.goBack() },
            primary: {
                OnboardingPrimaryButton(tr("Next"), isEnabled: orchestrator.state.canAdvance) {
                    orchestrator.goNext()
                }
            },
            content: {
                ScrollViewReader { proxy in
                    ScrollView(showsIndicators: false) {
                        VStack(spacing: 12) {
                            if preparedRows.isEmpty {
                                // A spinner only while the scan runs. A
                                // finished scan with nothing to offer says
                                // why, and the two rows below still work.
                                if preparedRowsSignature == nil {
                                    preparingRowsPlaceholder
                                } else {
                                    noRecommendationsNotice
                                }
                            }
                            ForEach(preparedRows) { row in
                                curatedCard(row)
                            }
                            otherRow(proxy: proxy)
                                .id(ModelPickerScrollID.huggingFace)
                            localRow(proxy: proxy)
                                .id(ModelPickerScrollID.localFolder)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                    }
                }
            }
        )
        .onAppear { prepareRecommendedRows() }
        .onDisappear {
            prepareRowsTask?.cancel()
            prepareRowsTask = nil
        }
        .onChange(of: orchestrator.state.hardware) { _, _ in
            prepareRecommendedRows(force: true)
        }
    }

    // MARK: - Subtitle

    private var subtitleForHardware: String {
        guard let hardware = orchestrator.state.hardware else {
            return tr("Chosen for Apple Silicon and MTPLX speed.")
        }
        switch hardware.tier {
        case .legacyApple:
            return tr("Chosen for %@ with %.0f GB unified memory.", hardware.chipName, hardware.unifiedMemoryGiB)
        case .modernApple:
            return tr("Chosen for %@ with %.0f GB unified memory.", hardware.chipName, hardware.unifiedMemoryGiB)
        case .intel:
            return tr("MTPLX is built for Apple Silicon. Use a local folder if you want to experiment.")
        case .unknown:
            return tr("Chosen for this Mac with %.0f GB unified memory.", hardware.unifiedMemoryGiB)
        }
    }

    // MARK: - Curated recommendations

    private var preparingRowsPlaceholder: some View {
        HStack(spacing: 10) {
            ProgressView()
                .controlSize(.small)
                .scaleEffect(0.72)
            Text(tr("Preparing recommendations"))
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(Brand.typeSecondary)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(Brand.cardSurface)
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(Brand.separator, lineWidth: 0.5)
                )
        )
    }

    /// A finished scan with no model to offer. On an Intel Mac that is the
    /// whole answer, said plainly; anywhere else it points at the two rows
    /// that still work. Never a spinner: nothing is loading.
    private var noRecommendationsNotice: some View {
        let intel = orchestrator.state.hardware?.tier == .intel
        return HStack(alignment: .top, spacing: 10) {
            Image(systemName: intel ? "cpu" : "tray")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(Brand.typeSecondary)
                .padding(.top, 1)
            VStack(alignment: .leading, spacing: 4) {
                Text(intel
                    ? tr("This Mac has an Intel processor")
                    : tr("No recommended model fits this Mac"))
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Brand.typeHi)
                Text(intel
                    ? tr("MTPLX runs on Apple Silicon (M1 or later), so there is no model to recommend here. A model folder you already have can still be opened below.")
                    : tr("Use a Hugging Face repo or a model folder below."))
                    .font(.system(size: 12))
                    .foregroundStyle(Brand.typeSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(Brand.cardSurface)
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(Brand.separator, lineWidth: 0.5)
                )
        )
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("onboarding.model-pick.no-recommendations")
    }

    private func prepareRecommendedRows(force: Bool = false) {
        let hardware = orchestrator.state.hardware
        // The folders the user set, external drives included: a pack that
        // is already on one of them is installed, not a download.
        let library = orchestrator.modelLibrary
        let signature = ModelPickPreparationSignature(hardware: hardware, library: library)
        guard force || preparedRowsSignature != signature else { return }

        prepareRowsTask?.cancel()
        prepareRowsTask = Task { @MainActor in
            let rows = await Task.detached(priority: .userInitiated) {
                Self.makePreparedRows(for: hardware, library: library)
            }.value

            guard !Task.isCancelled else { return }
            var transaction = Transaction()
            transaction.animation = nil
            withTransaction(transaction) {
                preparedRows = rows
                preparedRowsSignature = signature
            }
        }
    }

    nonisolated static func makePreparedRows(
        for hardware: DetectedHardware?,
        library: ModelLibrary
    ) -> [PreparedRecommendedModelRow] {
        let rows = RecommendedModelRow.rows(
            for: MTPLXModelOption.recommendedCatalogIDs(for: hardware)
        )
        let prepared = rows.compactMap { prepare(row: $0, hardware: hardware, library: library) }
        var visible = prepared.filter(\.shouldShow)
        if visible.isEmpty { visible = Array(prepared.prefix(1)) }
        let recommended = catalogRecommendationID(in: visible.map { ($0.id, $0.verdict) })
        for index in visible.indices {
            visible[index].isCatalogRecommendation = visible[index].id == recommended
        }
        return visible
    }

    /// The row that wears "Recommended": the first one, in the catalog's
    /// order for this Mac, that fits with room to spare. It is the catalog's
    /// pick and stays put: selecting another card does not move it, and
    /// having a different pack installed does not take it away.
    nonisolated static func catalogRecommendationID(
        in rows: [(id: String, verdict: ModelFeasibilityVerdict)]
    ) -> String? {
        rows.first { $0.verdict == .recommended }?.id
    }

    private nonisolated static func prepare(
        row: RecommendedModelRow,
        hardware: DetectedHardware?,
        library: ModelLibrary
    ) -> PreparedRecommendedModelRow? {
        guard let model = model(for: row, hardware: hardware) else { return nil }
        let isInstalled = model.isInstalled(in: library)
        let verdict = Self.verdict(for: model, hardware: hardware, isInstalled: isInstalled, library: library)
        let shouldShow: Bool
        if hardware == nil || isInstalled {
            shouldShow = true
        } else {
            switch verdict {
            case .recommended, .tightFit, .streamsFromSSD, .insufficientDisk:
                shouldShow = true
            case .insufficientMemory:
                shouldShow = false
            }
        }
        return PreparedRecommendedModelRow(
            id: model.id,
            choice: row.choice,
            model: model,
            logo: row.logo,
            title: row.title,
            detailLocalizationKey: row.detailLocalizationKey,
            verdict: verdict,
            isInstalled: isInstalled,
            servedByNativeEngine: hardware?.nativeEngineServes(model) ?? false,
            shouldShow: shouldShow,
            isUsable: Self.isUsable(verdict)
        )
    }

    private nonisolated static func verdict(
        for model: MTPLXModelOption,
        hardware: DetectedHardware?,
        isInstalled: Bool,
        library: ModelLibrary
    ) -> ModelFeasibilityVerdict {
        // The download folder's own volume, not the home volume (#466).
        let diskFreeGiB = isInstalled
            ? Double.greatestFiniteMagnitude
            : ModelStoreVolume.freeGiB(forStore: library.primaryDirectory)
        // A paused download only needs its remaining bytes.
        let downloadedBytes = isInstalled
            ? 0
            : ModelDownloader.recursiveSize(
                of: ModelDownloader().cachedModelPath(
                    for: model.hfModelID,
                    cacheRoot: library.primaryDirectory
                )
            )
        return ModelFeasibility().evaluate(
            model: model,
            chipTier: hardware?.tier ?? .unknown,
            ramGiB: hardware?.unifiedMemoryGiB ?? 0,
            diskFreeGiB: diskFreeGiB,
            downloadedBytes: downloadedBytes
        )
    }

    private nonisolated static func model(for row: RecommendedModelRow, hardware: DetectedHardware?) -> MTPLXModelOption? {
        let id: String
        if row.choice == .curatedQwen35FourBSpeedV2 {
            id = hardware?.tier == .legacyApple
                ? "qwen35-4b-optimized-speed-v2-fp16"
                : "qwen35-4b-optimized-speed-v2"
        } else if row.choice == .curatedQwen35NineBSpeed {
            id = hardware?.tier == .legacyApple
                ? "qwen35-9b-optimized-speed-fp16"
                : row.modelID
        } else if row.choice == .curatedSpeed {
            id = hardware?.tier == .legacyApple ? "optimized-speed-fp16" : row.modelID
        } else if row.choice == .curatedQwen4BareSpeed
            || row.choice == .curatedQwen4OptimizedSpeed
            || row.choice == .curatedQwen4OptimizedQuality
            || row.choice == .curatedQwen38OptimizedSpeed
            || row.choice == .curatedQwen38BareSpeed
            || row.choice == .curatedQwen38OptimizedQuality
            || row.choice == .curatedInklingBareSpeed
            || row.choice == .curatedInklingOptimizedSpeed
            || row.choice == .curatedInklingOptimizedQuality
            || row.choice == .curatedNanoOptimizedSpeed
            || row.choice == .curatedNanoBareSpeed
            || row.choice == .curatedNanoOptimizedQuality
        {
            // Qwen 4 35B-A3B, Qwen 3.8, Inkling 2 Mini and Mistral 5 Nano trios: legacy (M1/M2) Macs get the FP16 precision sibling.
            id = hardware?.tier == .legacyApple ? "\(row.modelID)-fp16" : row.modelID
        } else if row.choice == .curatedQwen35BSpeed {
            id = hardware?.tier == .legacyApple
                ? "qwen36-35b-a3b-optimized-speed-fp16"
                : row.modelID
        } else if row.choice == .curatedQwen35BBalance {
            id = hardware?.tier == .legacyApple
                ? "qwen36-35b-a3b-optimized-balance-fp16"
                : row.modelID
        } else if row.choice == .curatedQuality {
            id = hardware?.tier == .legacyApple ? "optimized-quality-fp16" : row.modelID
        } else {
            id = row.modelID
        }
        return MTPLXModelOption.officialCatalog.first { $0.id == id }
    }

    private func curatedCard(_ row: PreparedRecommendedModelRow) -> some View {
        let model = row.model
        let selected = orchestrator.state.pick == row.choice
        let verdict = row.verdict
        let isUsable = row.isUsable
        let hovering = hoveringChoice == row.choice && isUsable

        return Button {
            guard isUsable else { return }
            withAnimation(.spring(response: 0.35, dampingFraction: 0.82)) {
                orchestrator.select(row.choice)
            }
        } label: {
            HStack(alignment: .top, spacing: 14) {
                ProviderLogoMark(kind: row.logo, selected: selected)
                    .frame(width: 38, height: 38)
                    .scaleEffect(selected ? 1.06 : 1.0)
                    .animation(.spring(response: 0.32, dampingFraction: 0.78), value: selected)

                VStack(alignment: .leading, spacing: 7) {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) {
                            titleText(row.title)
                            if row.servedByNativeEngine {
                                V3Badge()
                            }
                            badgeLine(row)
                        }
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                titleText(row.title)
                                if row.servedByNativeEngine {
                                    V3Badge()
                                }
                            }
                            badgeLine(row)
                        }
                    }

                    Text(tr(row.detailLocalizationKey))
                        .font(.system(size: 12))
                        .foregroundStyle(Brand.typeSecondary)
                        .fixedSize(horizontal: false, vertical: true)

                    verdictMessage(verdict, model: model)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(Brand.cardSurface)
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .stroke(selected ? Brand.accentChrome : Brand.separator, lineWidth: selected ? 1.4 : 0.5)
                    )
            )
            .scaleEffect(hovering ? 1.012 : 1.0)
            .shadow(
                color: Brand.shade.opacity(hovering ? 0.22 : 0),
                radius: hovering ? 7 : 0,
                x: 0,
                y: hovering ? 4 : 0
            )
            .opacity(isUsable ? 1.0 : 0.55)
            .contentShape(Rectangle())
            .animation(
                themeStore.reduceMotionPreference ? nil : .spring(response: 0.28, dampingFraction: 0.84),
                value: hovering
            )
        }
        .buttonStyle(.plain)
        .frame(maxWidth: .infinity)
        .disabled(!isUsable)
        .zIndex(hovering ? 1 : 0)
        .onHover { isHovering in
            hoveringChoice = isHovering ? row.choice : nil
        }
    }

    private func titleText(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(Brand.typeHi)
            .lineLimit(2)
            .fixedSize(horizontal: false, vertical: true)
    }

    /// "Recommended" marks the catalog's pick for this Mac and nothing
    /// else. It does not follow the selection, and an installed pack keeps
    /// it: both facts are true at once, so both badges show.
    private func badgeLine(_ row: PreparedRecommendedModelRow) -> some View {
        HStack(spacing: 8) {
            if row.isCatalogRecommendation {
                badge(tr("Recommended"), color: Brand.accentChrome)
            }
            if row.isInstalled {
                badge(tr("Installed"), color: Brand.success)
            }
            badge(Self.formatBytes(row.model.sizeBytes), color: Brand.typeTertiary)
        }
    }

    @ViewBuilder
    private func verdictMessage(_ verdict: ModelFeasibilityVerdict, model: MTPLXModelOption) -> some View {
        if let note = ModelFeasibility.note(for: verdict, model: model) {
            Text(note)
                .font(.caption2)
                .foregroundStyle(Self.noteColor(verdict))
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// Running partly from the SSD is how the model runs here, not a warning.
    private static func noteColor(_ verdict: ModelFeasibilityVerdict) -> Color {
        if case .streamsFromSSD = verdict { return Brand.typeSecondary }
        return isUsable(verdict) ? Brand.warning : Brand.danger
    }

    // MARK: - Hugging Face row

    private func otherRow(proxy: ScrollViewProxy) -> some View {
        let isOther: Bool
        if case .other = orchestrator.state.pick { isOther = true } else { isOther = false }
        let disclosureSpring = Animation.spring(response: 0.42, dampingFraction: 0.82)

        return VStack(alignment: .leading, spacing: 10) {
            disclosureButton(
                title: tr("Use a different model from Hugging Face"),
                detail: tr("Paste any org/repo with MTPLX weights."),
                icon: .huggingFace,
                isExpanded: isOther
            ) {
                withAnimation(themeStore.reduceMotionPreference ? nil : disclosureSpring) {
                    orchestrator.select(isOther ? .none : .other(hfRepo: otherInput))
                }
                if !isOther {
                    reveal(proxy, id: .huggingFace) {
                        otherInputFocused = true
                    }
                }
            }

            if isOther {
                otherExpanded
                    .transition(.asymmetric(
                        insertion: .move(edge: .top)
                            .combined(with: .opacity)
                            .combined(with: .scale(scale: 0.97, anchor: .top)),
                        removal: .opacity.combined(with: .move(edge: .top))
                    ))
            }
        }
        .frame(maxWidth: .infinity)
    }

    private var otherExpanded: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                inputField(
                    placeholder: "org/repo",
                    text: $otherInput,
                    isFocused: otherInputFocused
                )
                .focused($otherInputFocused)
                .onChange(of: otherInput) { _, newValue in
                    orchestrator.select(.other(hfRepo: newValue))
                }
                .onSubmit {
                    if !otherInput.isEmpty {
                        orchestrator.probeOther(repo: otherInput)
                    }
                }

                checkButton(
                    title: orchestrator.isProbingOther ? tr("Checking...") : tr("Check Model"),
                    isBusy: orchestrator.isProbingOther,
                    isEnabled: !otherInput.isEmpty && !orchestrator.isProbingOther
                ) {
                    orchestrator.probeOther(repo: otherInput)
                }
            }

            if let probe = orchestrator.state.otherProbe {
                probeResultRow(probe)
                    .transition(.opacity.combined(with: .offset(y: -2)))
            }
        }
    }

    // MARK: - Local folder row

    private func localRow(proxy: ScrollViewProxy) -> some View {
        let isLocal: Bool
        if case .local = orchestrator.state.pick { isLocal = true } else { isLocal = false }
        let disclosureSpring = Animation.spring(response: 0.42, dampingFraction: 0.82)

        return VStack(alignment: .leading, spacing: 10) {
            disclosureButton(
                title: tr("Use a local model folder"),
                detail: tr("Choose a complete MTPLX model folder on this Mac."),
                icon: .localFolder,
                isExpanded: isLocal
            ) {
                withAnimation(themeStore.reduceMotionPreference ? nil : disclosureSpring) {
                    orchestrator.select(isLocal ? .none : .local(path: localPathInput))
                }
                if !isLocal {
                    reveal(proxy, id: .localFolder) {
                        localPathFocused = true
                    }
                }
            }

            if isLocal {
                localExpanded
                    .transition(.asymmetric(
                        insertion: .move(edge: .top)
                            .combined(with: .opacity)
                            .combined(with: .scale(scale: 0.97, anchor: .top)),
                        removal: .opacity.combined(with: .move(edge: .top))
                    ))
            }
        }
        .frame(maxWidth: .infinity)
    }

    private var localExpanded: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                inputField(
                    placeholder: "/Users/you/.mtplx/models/...",
                    text: $localPathInput,
                    isFocused: localPathFocused
                )
                .focused($localPathFocused)
                .onChange(of: localPathInput) { _, newValue in
                    orchestrator.select(.local(path: newValue))
                }
                .onSubmit {
                    if !localPathInput.isEmpty {
                        orchestrator.probeLocal(path: localPathInput)
                    }
                }

                folderButton { chooseLocalFolder() }

                checkButton(
                    title: tr("Check Folder"),
                    isBusy: false,
                    isEnabled: !localPathInput.isEmpty
                ) {
                    orchestrator.probeLocal(path: localPathInput)
                }
            }

            if let probe = orchestrator.state.localProbe {
                localProbeResultRow(probe)
                    .transition(.opacity.combined(with: .offset(y: -2)))
            }
        }
    }

    /// Native folder picker beside "Check Folder": the chosen folder fills
    /// the field and is probed at once, so the user never types a path.
    private func chooseLocalFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = false
        panel.prompt = tr("Use Folder")
        panel.message = tr("Choose a complete MTPLX model folder on this Mac.")
        if let typed = MTPLXModelOption.localFolderModel(path: localPathInput)?.hfModelID,
           FileManager.default.fileExists(atPath: typed)
        {
            panel.directoryURL = URL(fileURLWithPath: typed, isDirectory: true)
        }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        // Select before probing: selecting a new pick clears the previous
        // verdict, and the field's onChange then re-selects the same pick,
        // which is a no-op that leaves this probe in place.
        orchestrator.select(.local(path: url.path))
        orchestrator.probeLocal(path: url.path)
        localPathInput = url.path
    }

    private func reveal(
        _ proxy: ScrollViewProxy,
        id: ModelPickerScrollID,
        focus: @escaping @MainActor () -> Void
    ) {
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(160))
            focus()
            withAnimation(themeStore.reduceMotionPreference ? nil : .easeOut(duration: 0.22)) {
                proxy.scrollTo(id, anchor: .bottom)
            }
        }
    }

    // MARK: - Shared input rows

    private func disclosureButton(
        title: String,
        detail: String,
        icon: ProviderLogoKind,
        isExpanded: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 12) {
                ProviderLogoMark(kind: icon, selected: isExpanded)
                    .frame(width: 30, height: 30)
                VStack(alignment: .leading, spacing: 3) {
                    Text(title)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(Brand.typeHi)
                    Text(detail)
                        .font(.caption2)
                        .foregroundStyle(Brand.typeSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                Image(systemName: "chevron.down")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Brand.typeTertiary)
                    .rotationEffect(.degrees(isExpanded ? 180 : 0))
                    .animation(.spring(response: 0.42, dampingFraction: 0.82), value: isExpanded)
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(Brand.cardSurface)
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .stroke(isExpanded ? Brand.accentChrome : Brand.separator, lineWidth: isExpanded ? 1.4 : 0.5)
                    )
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func inputField(
        placeholder: String,
        text: Binding<String>,
        isFocused: Bool
    ) -> some View {
        TextField(placeholder, text: text)
            .textFieldStyle(.plain)
            .font(.system(size: 13, design: .monospaced))
            .foregroundStyle(Brand.typeHi)
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(Brand.bgOuter)
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .stroke(
                                isFocused ? Brand.accentChrome : Brand.separator,
                                lineWidth: isFocused ? 1 : 0.5
                            )
                    )
            )
            .animation(
                themeStore.reduceMotionPreference ? nil : .easeOut(duration: 0.15),
                value: isFocused
            )
    }

    private func checkButton(
        title: String,
        isBusy: Bool,
        isEnabled: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 4) {
                if isBusy {
                    ProgressView().controlSize(.mini)
                }
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                    .lineLimit(1)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .foregroundStyle(Brand.typeBody)
            .background(Capsule().stroke(Brand.separator, lineWidth: 0.5))
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .disabled(!isEnabled)
        .opacity(isEnabled ? 1.0 : 0.5)
    }

    /// Icon-only sibling of `checkButton`: same capsule and height, so the
    /// field, the folder and the check read as one row.
    private func folderButton(action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: "folder")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Brand.typeBody)
                .frame(width: 30, height: 30)
                .background(Capsule().stroke(Brand.separator, lineWidth: 0.5))
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help(tr("Choose a model folder"))
    }

    @ViewBuilder
    private func probeResultRow(_ probe: OtherModelProbe) -> some View {
        let (symbol, color) = probeIcon(for: probe.verdict)
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: symbol)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(color)
                    .padding(.top, 2)
                Text(probe.message)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Brand.typeHi)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let diagnostic = probe.diagnostic, !diagnostic.isEmpty {
                Text(diagnostic)
                    .font(.caption2)
                    .foregroundStyle(Brand.typeTertiary)
                    .padding(.leading, 20)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(color.opacity(0.08))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(color.opacity(0.4), lineWidth: 0.5)
                )
        )
    }

    private func localProbeResultRow(_ probe: LocalModelProbe) -> some View {
        let (symbol, color) = localProbeIcon(for: probe.verdict)
        return VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: symbol)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(color)
                    .padding(.top, 2)
                Text(probe.message)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Brand.typeHi)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let diagnostic = probe.diagnostic, !diagnostic.isEmpty {
                Text(diagnostic)
                    .font(.caption2)
                    .foregroundStyle(Brand.typeTertiary)
                    .padding(.leading, 20)
                    .lineLimit(3)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(color.opacity(0.08))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(color.opacity(0.4), lineWidth: 0.5)
                )
        )
    }

    private func probeIcon(for verdict: OtherModelProbe.Verdict) -> (String, Color) {
        switch verdict {
        case .ready: return ("checkmark.circle.fill", Brand.success)
        case .missingSidecar: return ("exclamationmark.triangle.fill", Brand.warning)
        // Nothing is wrong and nothing is known yet: a neutral question,
        // never the amber of a finding.
        case .unverified: return ("questionmark.circle.fill", Brand.typeSecondary)
        // MTP unavailable is informational (the model still runs, AR),
        // so it wears the warning treatment, never the blocked one.
        case .noMTP: return ("info.circle.fill", Brand.warning)
        case .tooLarge: return ("memorychip", Brand.danger)
        case .probeFailed: return ("wifi.exclamationmark", Brand.danger)
        }
    }

    private func localProbeIcon(for verdict: LocalModelProbe.Verdict) -> (String, Color) {
        switch verdict {
        case .ready: return ("checkmark.circle.fill", Brand.success)
        case .notFound: return ("folder.badge.questionmark", Brand.danger)
        case .incomplete: return ("exclamationmark.triangle.fill", Brand.warning)
        }
    }

    // MARK: - Helpers

    private nonisolated static func isUsable(_ verdict: ModelFeasibilityVerdict) -> Bool {
        switch verdict {
        case .recommended, .tightFit, .streamsFromSSD: return true
        case .insufficientMemory, .insufficientDisk: return false
        }
    }

    private nonisolated static func formatBytes(_ bytes: Int64) -> String {
        // Decimal GB, matching the CLI catalog: the 106 GB pack must not
        // read 99 GB here and 106 GB in `mtplx models`.
        let gb = Double(bytes) / 1_000_000_000.0
        return tr("%.0f GB", gb.rounded())
    }

    private func badge(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2.weight(.medium))
            .foregroundStyle(color.opacity(0.9))
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(
                Capsule(style: .continuous)
                    .strokeBorder(color.opacity(0.35), lineWidth: 0.5)
            )
    }
}

private enum ModelPickerScrollID: Hashable {
    case huggingFace
    case localFolder
}

private struct ModelPickPreparationSignature: Equatable {
    let chipName: String?
    let appleSiliconGeneration: String?
    let memoryBytes: Int64?
    let gpuCoreCount: Int?
    let cpuCoreCount: Int?
    /// What the Metal engine serves here: the V3 badge on each card. It
    /// arrives with the scan that follows the runtime install.
    let nativeEngineActive: Bool?
    let nativeEngineArchitectures: [String]?
    let nativeEngineDenseShapes: [[Int]]?
    let library: ModelLibrary

    init(hardware: DetectedHardware?, library: ModelLibrary) {
        chipName = hardware?.chipName
        appleSiliconGeneration = hardware?.appleSiliconGeneration
        memoryBytes = hardware?.unifiedMemoryBytes
        gpuCoreCount = hardware?.gpuCoreCount
        cpuCoreCount = hardware?.cpuCoreCount
        nativeEngineActive = hardware?.nativeEngineActive
        nativeEngineArchitectures = hardware?.nativeEngineArchitectures
        nativeEngineDenseShapes = hardware?.nativeEngineDenseShapes
        self.library = library
    }
}

struct PreparedRecommendedModelRow: Identifiable, Equatable, Sendable {
    let id: String
    let choice: ModelPickChoice
    let model: MTPLXModelOption
    let logo: ProviderLogoKind
    let title: String
    let detailLocalizationKey: String
    let verdict: ModelFeasibilityVerdict
    let isInstalled: Bool
    /// The V3 badge: the Metal engine serves this model on this Mac.
    let servedByNativeEngine: Bool
    let shouldShow: Bool
    let isUsable: Bool
    /// The catalog's pick for this Mac: the one row that wears "Recommended".
    var isCatalogRecommendation = false
}

struct RecommendedModelRow: Identifiable, Sendable {
    var id: String { modelID }
    let choice: ModelPickChoice
    let modelID: String
    let logo: ProviderLogoKind
    let title: String
    let detailLocalizationKey: String

    static func rows(for catalogIDs: [String]) -> [RecommendedModelRow] {
        var seen = Set<ModelPickChoice>()
        return catalogIDs.compactMap(row(for:)).filter { row in
            seen.insert(row.choice).inserted
        }
    }

    static func row(for catalogID: String) -> RecommendedModelRow? {
        switch catalogID {
        case "qwen35-4b-optimized-speed-v2":
            return .qwen4BSpeedV2
        case "qwen35-4b-optimized-speed-v2-fp16":
            return .qwen4BSpeedV2FP16
        case "qwen35-4b-optimized-speed":
            return .qwen4BSpeed
        case "qwen35-4b-optimized-quality":
            return .qwen4BQuality
        case "bonsai-2-27b-optimized-speed":
            return .bonsaiOptimizedSpeed
        case "flash-next-optimized-quality":
            return .flashNextOptimizedQuality
        case "mimo-v26-qwen-9b-optimized-speed":
            return .mimoQwen9BSpeed
        case "qwen35-9b-optimized-speed", "qwen35-9b-optimized-speed-fp16":
            return .qwen9B
        case "qwen4-35b-a3b-bare-speed", "qwen4-35b-a3b-bare-speed-fp16":
            return .qwen4BareSpeed
        case "qwen4-35b-a3b-optimized-speed", "qwen4-35b-a3b-optimized-speed-fp16":
            return .qwen4OptimizedSpeed
        case "qwen4-35b-a3b-optimized-quality", "qwen4-35b-a3b-optimized-quality-fp16":
            return .qwen4OptimizedQuality
        case "qwen38-27b-optimized-speed", "qwen38-27b-optimized-speed-fp16":
            return .qwen38OptimizedSpeed
        case "qwen38-27b-bare-speed", "qwen38-27b-bare-speed-fp16":
            return .qwen38BareSpeed
        case "qwen38-27b-optimized-quality", "qwen38-27b-optimized-quality-fp16":
            return .qwen38OptimizedQuality
        case "flash-next-bare-speed":
            return .flashNextBareSpeed
        case "flash-next-optimized-speed":
            return .flashNextOptimizedSpeed
        case "optimized-speed-v2":
            return .qwen27SpeedV2
        case "optimized-speed", "optimized-speed-fp16":
            return .qwen27Speed
        case "qwen36-35b-a3b-optimized-speed", "qwen36-35b-a3b-optimized-speed-fp16":
            return .qwen35Speed
        case "qwen36-35b-a3b-optimized-balance", "qwen36-35b-a3b-optimized-balance-fp16":
            return .qwen35Balance
        case "optimized-quality", "optimized-quality-fp16":
            return .qwen27Quality
        case "gemma4-optimized-speed":
            return .gemma31
        case "inkling2-mini-bare-speed", "inkling2-mini-bare-speed-fp16":
            return .inklingBareSpeed
        case "inkling2-mini-optimized-speed", "inkling2-mini-optimized-speed-fp16":
            return .inklingOptimizedSpeed
        case "inkling2-mini-optimized-quality", "inkling2-mini-optimized-quality-fp16":
            return .inklingOptimizedQuality
        case "mistral5-nano-optimized-speed", "mistral5-nano-optimized-speed-fp16":
            return .nanoOptimizedSpeed
        case "mistral5-nano-bare-speed", "mistral5-nano-bare-speed-fp16":
            return .nanoBareSpeed
        case "mistral5-nano-optimized-quality", "mistral5-nano-optimized-quality-fp16":
            return .nanoOptimizedQuality
        default:
            return nil
        }
    }

    static let qwen4BSpeedV2 = RecommendedModelRow(
        choice: .curatedQwen35FourBSpeedV2,
        modelID: "qwen35-4b-optimized-speed-v2",
        logo: .qwen,
        title: "Qwen 3.5 4B Optimized Speed V2",
        detailLocalizationKey: "Full BF16 vision and calibrated multi-token prediction."
    )

    static let qwen4BSpeedV2FP16 = RecommendedModelRow(
        choice: .curatedQwen35FourBSpeedV2,
        modelID: "qwen35-4b-optimized-speed-v2-fp16",
        logo: .qwen,
        title: "Qwen 3.5 4B Optimized Speed V2 FP16",
        detailLocalizationKey: "Full FP16 vision and calibrated multi-token prediction. FP16 build for M1 and M2 Macs."
    )

    static let qwen4BSpeed = RecommendedModelRow(
        choice: .curatedQwen35FourBit,
        modelID: "qwen35-4b-optimized-speed",
        logo: .qwen,
        title: "Qwen 3.5 4B Optimized Speed",
        detailLocalizationKey: "4-bit quantization. Fastest fit for smaller Macs."
    )

    static let qwen4BQuality = RecommendedModelRow(
        choice: .curatedQwen35FourBQuality,
        modelID: "qwen35-4b-optimized-quality",
        logo: .qwen,
        title: "Qwen 3.5 4B Optimized Quality",
        detailLocalizationKey: "8-bit quantization. Highest-fidelity 4B; 2x MTP multiplier."
    )

    static let bonsaiOptimizedSpeed = RecommendedModelRow(
        choice: .curatedBonsaiOptimizedSpeed,
        modelID: "bonsai-2-27b-optimized-speed",
        logo: .qwen,
        title: "Bonsai 2 27B Optimized Speed",
        detailLocalizationKey: "Prism ML ternary 27B model with vision and MTP. Compact weights for smaller Macs."
    )

    static let flashNextOptimizedQuality = RecommendedModelRow(
        choice: .curatedFlashNextOptimizedQuality,
        modelID: "flash-next-optimized-quality",
        logo: .qwen,
        title: "Qwen 3.8 Flash-Next Optimized Quality",
        detailLocalizationKey: "8-bit body and MTP head, BF16 structural tensors, and a 4-bit n-gram table. Higher-fidelity Flash-Next build."
    )

    // Xiaomi's Qwen 3.5 9B distill: the Qwen mark, as Bonsai's Qwen-based row
    // uses. No FP16 sibling, so model(for:hardware:) passes it through.
    static let mimoQwen9BSpeed = RecommendedModelRow(
        choice: .curatedMiMoQwen9BOptimizedSpeed,
        modelID: "mimo-v26-qwen-9b-optimized-speed",
        logo: .qwen,
        title: "MiMo V2.6 Qwen 9B Optimized Speed",
        detailLocalizationKey: "6-bit quantization. Xiaomi's agentic coding distill of Qwen 3.5 9B."
    )

    static let qwen9B = RecommendedModelRow(
        choice: .curatedQwen35NineBSpeed,
        modelID: "qwen35-9b-optimized-speed",
        logo: .qwen,
        title: "Qwen 3.5 9B Optimized Speed",
        detailLocalizationKey: "6-bit quantization. Strong small-Mac speed pick."
    )

    static let qwen27Speed = RecommendedModelRow(
        choice: .curatedSpeed,
        modelID: "optimized-speed",
        logo: .qwen,
        title: "Qwen 3.6 27B Optimized Speed",
        detailLocalizationKey: "Smaller 4-bit model. A little faster for short chats."
    )

    // Qwen 4 35B-A3B (MTPLX 3): the catalog's own detail keys, already in every language table.
    static let qwen4BareSpeed = RecommendedModelRow(
        choice: .curatedQwen4BareSpeed,
        modelID: "qwen4-35b-a3b-bare-speed",
        logo: .qwen,
        title: "Qwen 4 35B-A3B Bare Speed",
        detailLocalizationKey: "Quickest burst chat speeds. Lower quality and slower on long coding tasks."
    )

    static let qwen4OptimizedSpeed = RecommendedModelRow(
        choice: .curatedQwen4OptimizedSpeed,
        modelID: "qwen4-35b-a3b-optimized-speed",
        logo: .qwen,
        title: "Qwen 4 35B-A3B Optimized Speed",
        detailLocalizationKey: "4-bit dynamic quant. Great coding speeds and good quality."
    )

    static let qwen4OptimizedQuality = RecommendedModelRow(
        choice: .curatedQwen4OptimizedQuality,
        modelID: "qwen4-35b-a3b-optimized-quality",
        logo: .qwen,
        title: "Qwen 4 35B-A3B Optimized Quality",
        detailLocalizationKey: "8-bit dynamic quant. Good coding speeds, closest to the original weights."
    )

    static let qwen38OptimizedSpeed = RecommendedModelRow(
        choice: .curatedQwen38OptimizedSpeed,
        modelID: "qwen38-27b-optimized-speed",
        logo: .qwen,
        title: "Qwen 3.8 27B Optimized Speed",
        detailLocalizationKey: "4-bit dynamic quant. Great coding speeds and good quality."
    )

    static let qwen38BareSpeed = RecommendedModelRow(
        choice: .curatedQwen38BareSpeed,
        modelID: "qwen38-27b-bare-speed",
        logo: .qwen,
        title: "Qwen 3.8 27B Bare Speed",
        detailLocalizationKey: "Quickest burst chat speeds. Lower quality and slower on long coding tasks."
    )

    static let qwen38OptimizedQuality = RecommendedModelRow(
        choice: .curatedQwen38OptimizedQuality,
        modelID: "qwen38-27b-optimized-quality",
        logo: .qwen,
        title: "Qwen 3.8 27B Optimized Quality",
        detailLocalizationKey: "8-bit dynamic quant. Good coding speeds, closest to the original weights."
    )

    static let flashNextBareSpeed = RecommendedModelRow(
        choice: .curatedFlashNextBareSpeed,
        modelID: "flash-next-bare-speed",
        logo: .qwen,
        title: "Qwen 3.8 Flash-Next Bare Speed",
        detailLocalizationKey: "Flat 4-bit quantization. Quickest Flash-Next speeds for chat and coding."
    )

    static let flashNextOptimizedSpeed = RecommendedModelRow(
        choice: .curatedFlashNextOptimizedSpeed,
        modelID: "flash-next-optimized-speed",
        logo: .qwen,
        title: "Qwen 3.8 Flash-Next Optimized Speed",
        detailLocalizationKey: "Dynamic 4-bit quant with its sensitive parts in 8-bit. Higher quality and slightly slower."
    )

    static let qwen27SpeedV2 = RecommendedModelRow(
        choice: .curatedSpeedV2,
        modelID: "optimized-speed-v2",
        logo: .qwen,
        title: "Qwen 3.6 27B Optimized Speed V2",
        detailLocalizationKey: "Much higher quality for coding. Dynamic 4-bit hybrid quantization keeps hand-tuned sensitive parts at up to 16-bit. Faster on long agent tasks, slightly larger, and a little slower for short chats."
    )

    static let qwen35Speed = RecommendedModelRow(
        choice: .curatedQwen35BSpeed,
        modelID: "qwen36-35b-a3b-optimized-speed",
        logo: .qwen,
        title: "Qwen 3.6 35B-A3B Optimized Speed",
        detailLocalizationKey: "4-bit quantization. Blazingly fast and quite smart."
    )

    static let qwen35Balance = RecommendedModelRow(
        choice: .curatedQwen35BBalance,
        modelID: "qwen36-35b-a3b-optimized-balance",
        logo: .qwen,
        title: "Qwen 3.6 35B-A3B Optimized Balance",
        detailLocalizationKey: "6-bit quantization. Stronger balance of speed and quality."
    )

    static let qwen27Quality = RecommendedModelRow(
        choice: .curatedQuality,
        modelID: "optimized-quality",
        logo: .qwen,
        title: "Qwen 3.6 27B Optimized Quality",
        detailLocalizationKey: "Maximum quality. Moderate speeds."
    )

    static let gemma31 = RecommendedModelRow(
        choice: .curatedGemmaSpeed,
        modelID: "gemma4-optimized-speed",
        logo: .google,
        title: "Gemma 4 31B Optimized Speed",
        detailLocalizationKey: "High quality. Moderate speeds."
    )

    // Inkling 2 Mini: the catalog's own detail keys, already in every language table.
    static let inklingBareSpeed = RecommendedModelRow(
        choice: .curatedInklingBareSpeed,
        modelID: "inkling2-mini-bare-speed",
        logo: .inkling,
        title: "Inkling 2 Mini Bare Speed",
        detailLocalizationKey: "Fastest Inkling 2 Mini: 4-bit attention and output, with vision and speculative decoding."
    )

    static let inklingOptimizedSpeed = RecommendedModelRow(
        choice: .curatedInklingOptimizedSpeed,
        modelID: "inkling2-mini-optimized-speed",
        logo: .inkling,
        title: "Inkling 2 Mini Optimized Speed",
        detailLocalizationKey: "Closer to the original weights: 8-bit attention, with vision and speculative decoding."
    )

    static let inklingOptimizedQuality = RecommendedModelRow(
        choice: .curatedInklingOptimizedQuality,
        modelID: "inkling2-mini-optimized-quality",
        logo: .inkling,
        title: "Inkling 2 Mini Optimized Quality",
        detailLocalizationKey: "Original expert and attention weights, with vision and speculative decoding."
    )

    // Mistral 5 Nano: the catalog's own detail keys, already in every language table.
    static let nanoOptimizedSpeed = RecommendedModelRow(
        choice: .curatedNanoOptimizedSpeed,
        modelID: "mistral5-nano-optimized-speed",
        logo: .mistral,
        title: "Mistral 5 Nano Optimized Speed",
        detailLocalizationKey: "Closer to the original weights: 8-bit attention and Mistral's original experts, with vision and speculative decoding."
    )

    static let nanoBareSpeed = RecommendedModelRow(
        choice: .curatedNanoBareSpeed,
        modelID: "mistral5-nano-bare-speed",
        logo: .mistral,
        title: "Mistral 5 Nano Bare Speed",
        detailLocalizationKey: "Fastest Mistral 5 Nano: 4-bit attention and Mistral's original experts, with vision and speculative decoding."
    )

    static let nanoOptimizedQuality = RecommendedModelRow(
        choice: .curatedNanoOptimizedQuality,
        modelID: "mistral5-nano-optimized-quality",
        logo: .mistral,
        title: "Mistral 5 Nano Optimized Quality",
        detailLocalizationKey: "Mistral's original weights, with vision and speculative decoding."
    )
}

enum ProviderLogoKind: Equatable, Sendable {
    case qwen
    case google
    case inkling
    case mistral
    case huggingFace
    case localFolder
}

private struct ProviderLogoMark: View {
    let kind: ProviderLogoKind
    let selected: Bool

    var body: some View {
        ZStack {
            Circle()
                .fill(selected ? Brand.typeBody : Brand.cardSurface)
                .overlay(
                    Circle()
                        .stroke(selected ? Brand.typeBody.opacity(0.2) : Brand.separator, lineWidth: 0.5)
                )
            content
        }
        .accessibilityHidden(true)
    }

    @ViewBuilder
    private var content: some View {
        switch kind {
        case .qwen:
            qwenMark
        case .google:
            googleMark
        case .inkling:
            // The middle 12 layers run three times a token: a loop, not a vendor logo.
            Image(systemName: "infinity")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(selected ? Brand.bgOuter : Brand.typeBody)
        case .mistral:
            // The mistral is a wind: a neutral symbol, not a vendor logo.
            Image(systemName: "wind")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(selected ? Brand.bgOuter : Brand.typeBody)
        case .huggingFace:
            Image(systemName: "link")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(selected ? Brand.bgOuter : Brand.typeBody)
        case .localFolder:
            Image(systemName: "folder.fill")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(selected ? Brand.bgOuter : Brand.typeBody)
        }
    }

    private var qwenMark: some View {
        Group {
            if let image = Self.cachedQwenIcon {
                (selected ? Brand.bgOuter : Brand.typeBody)
                    .mask {
                        Image(nsImage: image)
                            .resizable()
                            .interpolation(.high)
                            .scaledToFit()
                    }
            } else {
                Image(systemName: "sparkles")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(selected ? Brand.bgOuter : Brand.typeBody)
            }
        }
        .padding(4)
    }

    private var googleMark: some View {
        let tint = selected ? Brand.bgOuter : Brand.typeBody
        let cutout = selected ? Brand.typeBody : Brand.cardSurface
        return ZStack {
            Circle()
                .trim(from: 0.00, to: 0.25)
                .stroke(tint, style: StrokeStyle(lineWidth: 3.2, lineCap: .round))
                .rotationEffect(.degrees(-18))
            Circle()
                .trim(from: 0.25, to: 0.43)
                .stroke(tint, style: StrokeStyle(lineWidth: 3.2, lineCap: .round))
                .rotationEffect(.degrees(-18))
            Circle()
                .trim(from: 0.43, to: 0.63)
                .stroke(tint, style: StrokeStyle(lineWidth: 3.2, lineCap: .round))
                .rotationEffect(.degrees(-18))
            Circle()
                .trim(from: 0.63, to: 0.91)
                .stroke(tint, style: StrokeStyle(lineWidth: 3.2, lineCap: .round))
                .rotationEffect(.degrees(-18))
            Rectangle()
                .fill(tint)
                .frame(width: 10, height: 3.2)
                .offset(x: 5, y: 1)
            Rectangle()
                .fill(cutout)
                .frame(width: 7, height: 8)
                .offset(x: 8, y: -3)
        }
        .frame(width: 19, height: 19)
        // A drawn glyph, not text: keep its strokes where they were
        // composed regardless of the app's layout direction.
        .environment(\.layoutDirection, .leftToRight)
    }

    private static let cachedQwenIcon: NSImage? = {
        let name = "QwenIcon"
        let ext = "png"
        if let url = Bundle.main.url(forResource: name, withExtension: ext),
           let img = NSImage(contentsOf: url) {
            return img
        }
        for bundle in Bundle.allBundles {
            if let url = bundle.url(forResource: name, withExtension: ext),
               let img = NSImage(contentsOf: url) {
                return img
            }
        }
        return nil
    }()
}
