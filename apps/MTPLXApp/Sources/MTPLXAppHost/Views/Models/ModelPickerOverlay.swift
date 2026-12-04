import AppKit
import Combine
import Foundation
import SwiftUI
import MTPLXAppCore

// MARK: - ModelPickerOverlay
//
// Top-left model selector. It mirrors the inference popover language:
// notch, raised surface, monospaced section labels, and row reveal.

struct ModelPickerOverlay: View, Equatable {
    let backend: MTPLXBackendStore
    let configuration: MTPLXAppConfiguration
    let daemonState: DaemonState
    let modelUpdates: [ModelUpdateInfo]
    let modelPackUpdatingRepoID: String?
    let modelPackUpdateStatus: String?
    let modelPackUpdateNeedsRestart: ModelUpdateInfo?

    @EnvironmentObject private var themeStore: ThemeStore

    @Binding var presented: Bool
    private let presentedValue: Bool

    init(
        backend: MTPLXBackendStore,
        configuration: MTPLXAppConfiguration,
        daemonState: DaemonState,
        presented: Binding<Bool>,
        modelUpdates: [ModelUpdateInfo] = [],
        modelPackUpdatingRepoID: String? = nil,
        modelPackUpdateStatus: String? = nil,
        modelPackUpdateNeedsRestart: ModelUpdateInfo? = nil
    ) {
        self.backend = backend
        self.configuration = configuration
        self.daemonState = daemonState
        self.modelUpdates = modelUpdates
        self.modelPackUpdatingRepoID = modelPackUpdatingRepoID
        self.modelPackUpdateStatus = modelPackUpdateStatus
        self.modelPackUpdateNeedsRestart = modelPackUpdateNeedsRestart
        _presented = presented
        presentedValue = presented.wrappedValue
    }

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.presentedValue == rhs.presentedValue
            && lhs.configuration == rhs.configuration
            && lhs.daemonState == rhs.daemonState
            && lhs.modelUpdates == rhs.modelUpdates
            && lhs.modelPackUpdatingRepoID == rhs.modelPackUpdatingRepoID
            && lhs.modelPackUpdateStatus == rhs.modelPackUpdateStatus
            && lhs.modelPackUpdateNeedsRestart == rhs.modelPackUpdateNeedsRestart
    }

    @State private var borderProgress: CGFloat = 0
    @State private var headerVisible: Bool = false
    @State private var rowsVisibleCount: Int = 0
    @State private var applyingModelID: String? = nil
    @State private var errorMessage: String? = nil
    @State private var pendingRemoveID: String?
    @State private var addRowExpanded: Bool = false
    @State private var customRepoInput: String = ""
    /// The input the visible verdict (probe or error) was produced for.
    /// Filling the field from the folder panel changes the input in the
    /// same pass as the verdict; without this, the field's onChange would
    /// clear that verdict as if the user had typed over it.
    @State private var verdictInput: String = ""
    @State private var customProbe: OtherModelProbe? = nil
    @State private var checkingCustomRepo: Bool = false
    @State private var removalCandidate: ModelRemovalCandidate?
    @State private var removingModelID: String?
    @State private var preparedRows: [ModelPickerPreparedOption] = []
    @State private var preparedRowsSignature: ModelPickerCatalogSignature?
    @State private var prepareRowsTask: Task<Void, Never>?
    @State private var detectedHardware: DetectedHardware?
    @State private var hardwareTask: Task<Void, Never>?
    @FocusState private var customRepoFocused: Bool

    // 448: a Flash-Next name with its V3 and Installed badges fits whole
    // (at 420 "Optimized Speed" lost its middle).
    private let popoverWidth: CGFloat = 448
    private let modelListMaxHeight: CGFloat = 340
    private let modelRowEstimatedHeight: CGFloat = 76
    private let cornerRadius: CGFloat = Motion.overlayCornerRadius
    private let topOffset: CGFloat = 50
    private let leadingOffset: CGFloat = 152

    var body: some View {
        ZStack(alignment: .topLeading) {
            backdrop
            if presented {
                let volumes = NSWorkspace.shared.notificationCenter
                popoverColumn
                    .padding(.top, topOffset)
                    .padding(.leading, leadingOffset)
                    .transition(.identity)
                    .onReceive(volumes.publisher(for: NSWorkspace.didMountNotification)
                        .merge(with: volumes.publisher(for: NSWorkspace.didUnmountNotification))
                        .receive(on: RunLoop.main)) { _ in
                        preparePickerRows()
                    }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .allowsHitTesting(presented)
        .onAppear {
            preparePickerRows()
            detectHardwareForCatalog()
        }
        .onDisappear {
            prepareRowsTask?.cancel()
            prepareRowsTask = nil
            hardwareTask?.cancel()
            hardwareTask = nil
        }
        .onChange(of: catalogSignature) { _, _ in
            preparePickerRows()
        }
        .onChange(of: detectedHardware) { _, _ in
            preparePickerRows()
        }
        .onChange(of: presented) { _, isOn in
            if isOn { runEnterChoreography() } else { runExitChoreography() }
        }
        .task(id: presented) {
            // Opening the picker is the natural moment to look for pack
            // updates; the store throttles to one network check per 6 h.
            guard presented else { return }
            await backend.refreshModelUpdates()
        }
        .confirmationDialog(
            tr("Remove this model from MTPLX?"),
            isPresented: removePresented,
            titleVisibility: .visible
        ) {
            Button(tr("Remove from picker"), role: .destructive) {
                if let id = pendingRemoveID {
                    removeFromPicker(id: id)
                }
                pendingRemoveID = nil
            }
            Button(tr("Cancel"), role: .cancel) {
                pendingRemoveID = nil
            }
        } message: {
            Text(tr("This unregisters the model from the picker only — the files on disk stay intact. Delete the folder from Finder if you want to free the space."))
        }
        .alert(item: $removalCandidate) { candidate in
            Alert(
                title: Text(tr("Remove %@?", candidate.displayName)),
                message: Text(removalConfirmationMessage(candidate)),
                primaryButton: .destructive(Text(tr("Remove"))) {
                    removeCachedModel(candidate)
                },
                secondaryButton: .cancel(Text(tr("Cancel")))
            )
        }
    }

    @ViewBuilder
    private var backdrop: some View {
        Color.clear
            .contentShape(Rectangle())
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .onTapGesture { presented = false }
            .opacity(presented ? 1 : 0)
    }

    @ViewBuilder
    private var popoverColumn: some View {
        VStack(alignment: .leading, spacing: 0) {
            notch
            popoverSurface
                .frame(width: popoverWidth)
        }
        .frame(width: popoverWidth, alignment: .leading)
        .opacity(borderProgress)
        .scaleEffect(borderProgress > 0 ? 1 : 0.94, anchor: .topLeading)
    }

    @ViewBuilder
    private var notch: some View {
        ModelPickerNotch()
            .fill(Brand.raisedSurface)
            .frame(width: 12, height: 7)
            .padding(.leading, 22)
            .padding(.bottom, -1)
            .opacity(borderProgress > 0.3 ? 1 : 0)
    }

    @ViewBuilder
    private var popoverSurface: some View {
        let rows = preparedRows
        VStack(alignment: .leading, spacing: 0) {
            header
            if modelPackUpdateNeedsRestart != nil || !availablePackUpdates.isEmpty {
                modelUpdatesBanner
            }
            sectionDivider(precedesRow: 1)
            ScrollView(.vertical, showsIndicators: rows.count > 4) {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(rows.enumerated()), id: \.element.id) { index, row in
                        modelRow(row, visible: rowsVisibleCount > index)
                        if index < rows.count - 1 {
                            sectionDivider(precedesRow: index + 2)
                        }
                    }
                }
                .frame(width: popoverWidth, alignment: .leading)
            }
            .frame(height: modelListHeight(for: rows.count))
            sectionDivider(precedesRow: rows.count + 1)
            addModelRow(visible: rowsVisibleCount > rows.count)
            if let errorMessage {
                errorBar(errorMessage)
            }
        }
        // Clip the content stack to the popover's rounded shape so the
        // edge-to-edge row fills (selection + hover) naturally follow
        // the curve at the top/bottom rows instead of poking past it.
        // Without this, a flat-stripe fill would render rectangular
        // and clash with the popover's outer corners.
        .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        .background(
            ZStack {
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Brand.raisedSurface)
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .trim(from: 0, to: borderProgress)
                    .stroke(Brand.separatorStrong, lineWidth: 0.75)
            }
            .shadow(color: Brand.shade.opacity(0.55), radius: 18, x: 0, y: 10)
        )
    }

    @ViewBuilder
    private var header: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(tr("Model"))
                .font(.system(.callout, design: .rounded).weight(.semibold))
                .foregroundStyle(Brand.typeBody)
            Text(restartHint)
                .font(.caption2)
                .foregroundStyle(Brand.typeTertiary)
        }
        .padding(.horizontal, 14)
        .padding(.top, 10)
        .padding(.bottom, 8)
        .opacity(headerVisible ? 1 : 0)
        .offset(y: headerVisible ? 0 : -6)
    }

    private var availablePackUpdates: [ModelUpdateInfo] {
        modelUpdates.filter { $0.isUpdateAvailable && $0.canUpdateInPlace }
    }

    private func updateSizeText(_ update: ModelUpdateInfo) -> String? {
        guard let bytes = update.updateBytes, bytes > 0 else { return nil }
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        return formatter.string(fromByteCount: bytes)
    }

    /// Sparkle-for-models strip: one row per pack with a newer published
    /// revision, plus the restart affordance once an update has landed for
    /// the pack the running daemon serves.
    @ViewBuilder
    private var modelUpdatesBanner: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let restart = modelPackUpdateNeedsRestart {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(Brand.typeBody)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(tr("%@ updated", restart.shortName))
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Brand.typeBody)
                        Text(tr("Restart MTPLX to load the updated files."))
                            .font(.caption2)
                            .foregroundStyle(Brand.typeTertiary)
                    }
                    Spacer(minLength: 8)
                    Button(tr("Restart")) {
                        Task { await backend.restartToApplyModelUpdate() }
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
            }
            ForEach(availablePackUpdates.prefix(3)) { update in
                HStack(spacing: 8) {
                    Image(systemName: "arrow.down.circle")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(Brand.typeBody)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(
                            updateSizeText(update).map {
                                tr("Update available: %@ (%@)", update.shortName, $0)
                            } ?? tr("Update available: %@", update.shortName)
                        )
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(Brand.typeBody)
                        .lineLimit(1)
                        if let note = update.note, !note.isEmpty {
                            Text(note)
                                .font(.caption2)
                                .foregroundStyle(Brand.typeTertiary)
                                .lineLimit(2)
                        }
                        if modelPackUpdatingRepoID == update.repoID,
                           let status = modelPackUpdateStatus {
                            Text(status)
                                .font(.caption2)
                                .foregroundStyle(Brand.typeTertiary)
                                .lineLimit(1)
                        }
                    }
                    Spacer(minLength: 8)
                    if modelPackUpdatingRepoID == update.repoID {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Button(tr("Update")) {
                            backend.updateModelPack(update)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(modelPackUpdatingRepoID != nil)
                    }
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .frame(width: popoverWidth, alignment: .leading)
        .background(Brand.separatorStrong.opacity(0.18))
    }

    @ViewBuilder
    private func modelRow(_ row: ModelPickerPreparedOption, visible: Bool) -> some View {
        let removalReference = row.installedPath.flatMap {
            backend.cachedModelReference(forInstalledPath: $0)
        }
        let liveEngineActive = backend.daemonState != .running || (backend.health?.effectiveNativeEngineActive == true)
        ModelRowView(
            displayName: row.displayName,
            detail: row.option.localizedDetail,
            isInstalled: row.isInstalled,
            isOnDisconnectedDrive: row.option.isOnDisconnectedDrive,
            servedByNativeEngine: liveEngineActive && (detectedHardware?.nativeEngineServes(row.option) ?? false),
            selected: row.selected,
            applying: applyingModelID == row.id,
            removing: removingModelID == row.id,
            restartRequired: restartRequired,
            disabled: applyingModelID != nil
                || removingModelID != nil
                || checkingCustomRepo
                || isTransitioning,
            visible: visible,
            motionEnabled: motionEnabled,
            action: { select(row) },
            canRemoveFromPicker: row.canRemoveFromPicker,
            removeAction: { pendingRemoveID = row.id },
            removalAction: (!row.selected && removalReference != nil) ? {
                guard let installedPath = row.installedPath,
                      let removalReference
                else { return }
                removalCandidate = ModelRemovalCandidate(
                    modelID: row.id,
                    repoID: removalReference,
                    displayName: row.displayName,
                    installedPath: installedPath,
                    approximateSizeBytes: row.option.sizeBytes
                )
            } : nil
        )
    }

    private func removalConfirmationMessage(_ candidate: ModelRemovalCandidate) -> String {
        var lines = [tr("Deletes the downloaded files at %@.", candidate.installedPath)]
        if candidate.approximateSizeBytes > 0 {
            let formatter = ByteCountFormatter()
            formatter.countStyle = .file
            let size = formatter.string(fromByteCount: candidate.approximateSizeBytes)
            lines.append(tr("This should free about %@.", size))
        }
        lines.append(tr("Can't be undone."))
        return lines.joined(separator: "\n\n")
    }

    private func removeCachedModel(_ candidate: ModelRemovalCandidate) {
        guard removingModelID == nil, applyingModelID == nil, !isTransitioning else { return }
        removingModelID = candidate.modelID
        errorMessage = nil
        Task {
            do {
                _ = try await backend.removeCachedModel(
                    repoID: candidate.repoID,
                    installedPath: candidate.installedPath
                )
                await MainActor.run {
                    removingModelID = nil
                    preparePickerRows()
                }
            } catch {
                await MainActor.run {
                    removingModelID = nil
                    errorMessage = error.localizedDescription
                }
            }
        }
    }

    @ViewBuilder
    private func addModelRow(visible: Bool) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                guard applyingModelID == nil, !checkingCustomRepo, !isTransitioning else { return }
                withAnimation(motionEnabled ? .spring(response: 0.30, dampingFraction: 0.86) : nil) {
                    addRowExpanded.toggle()
                    customProbe = nil
                    errorMessage = nil
                }
                if addRowExpanded {
                    Task { @MainActor in
                        try? await Task.sleep(for: .milliseconds(160))
                        customRepoFocused = true
                    }
                }
            } label: {
                HStack(alignment: .center, spacing: 12) {
                    // Hairline circle + thin plus, same vocabulary as
                    // the chat sidebar's "+ New Chat" affordance. The
                    // previous filled `plus.circle.fill` in
                    // accent-blue stole the eye away from the selection
                    // signal (which is the *only* blue element on the
                    // picker).
                    Image(systemName: "plus")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(addRowExpanded ? Brand.typeBody : Brand.typeSecondary)
                        .frame(width: 22, height: 22)
                        .background(
                            Circle()
                                .fill(Brand.wash.opacity(0.04))
                                .overlay(Circle().stroke(Brand.separator, lineWidth: 0.5))
                        )
                    VStack(alignment: .leading, spacing: 4) {
                        Text(tr("Add a model"))
                            .font(.system(size: 13, weight: .semibold, design: .rounded))
                            .foregroundStyle(Brand.typeBody)
                        Text(tr("Paste a Hugging Face org/repo or choose a model folder on this Mac. Added models stay in this list."))
                            .font(.caption2)
                            .foregroundStyle(Brand.typeTertiary)
                            .lineLimit(2)
                    }
                    Spacer(minLength: 10)
                    Image(systemName: "chevron.down")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Brand.typeTertiary)
                        .rotationEffect(.degrees(addRowExpanded ? 180 : 0))
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 11)
                .contentShape(Rectangle())
                // No expanded-state background tint. The chevron
                // rotation is already a single, clear expand indicator;
                // doubling it with an accent-blue fill made the row
                // look "active" even when the user wasn't interacting
                // with it, and the tint stopped abruptly at the row
                // boundary so the form below felt detached.
            }
            .buttonStyle(.plain)
            .disabled(applyingModelID != nil || checkingCustomRepo || isTransitioning)

            if addRowExpanded {
                // Hairline divider separates the trigger row from the
                // form so the focused text field's stroke can't appear
                // to overlap the subtitle above. Matches the picker's
                // existing `sectionDivider` look (0.5pt Brand.separator)
                // for visual continuity with the rest of the popover.
                Rectangle()
                    .fill(Brand.separator)
                    .frame(height: 0.5)
                    .padding(.horizontal, 14)
                customModelForm
                    .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .opacity(visible ? 1 : 0)
        .offset(y: visible ? 0 : 8)
        .animation(motionEnabled ? .smooth(duration: 0.16) : nil, value: visible)
    }

    @ViewBuilder
    private var customModelForm: some View {
        let canSubmit = !customRepoInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !checkingCustomRepo
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                TextField("org/repo or /path/to/model-folder", text: $customRepoInput)
                    .textFieldStyle(.plain)
                    .focused($customRepoFocused)
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(Brand.typeHi)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(Brand.bgOuter)
                            .overlay(
                                // Softer focus stroke: 0.75pt at 60%
                                // opacity reads as "this field is
                                // active" without looking like a
                                // 1pt hard outline that visually
                                // overlaps the row above.
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .stroke(
                                        customRepoFocused
                                            ? Brand.accentChrome.opacity(0.6)
                                            : Brand.separator,
                                        lineWidth: customRepoFocused ? 0.75 : 0.5
                                    )
                            )
                    )
                    .onChange(of: customRepoInput) { _, newValue in
                        guard newValue != verdictInput else { return }
                        customProbe = nil
                        errorMessage = nil
                    }
                    .onSubmit { checkAndAddCustomModel() }
                // Same fill and radius as the field so the pair reads as
                // one control: the field for typing, the folder for
                // browsing. The panel result runs the same add path as
                // a typed folder.
                Button {
                    chooseLocalFolder()
                } label: {
                    Image(systemName: "folder")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(Brand.typeBody)
                        .frame(width: 30, height: 30)
                        .background(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .fill(Brand.bgOuter)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .stroke(Brand.separator, lineWidth: 0.5)
                                )
                        )
                        .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
                .buttonStyle(.plain)
                .disabled(checkingCustomRepo || applyingModelID != nil || isTransitioning)
                .help(tr("Choose a model folder"))
                Button {
                    checkAndAddCustomModel()
                } label: {
                    HStack(spacing: 5) {
                        if checkingCustomRepo {
                            ProgressView()
                                .controlSize(.mini)
                                .tint(Brand.bgOuter)
                        }
                        Text(checkingCustomRepo ? tr("Checking…") : tr("Check & Add"))
                            .font(.system(size: 12, weight: .semibold))
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .foregroundStyle(canSubmit ? Brand.bgOuter : Brand.typeTertiary)
                    .background(
                        Capsule(style: .continuous)
                            .fill(canSubmit ? AnyShapeStyle(Brand.accentChrome) : AnyShapeStyle(Color.clear))
                            .overlay(
                                Capsule(style: .continuous)
                                    .stroke(
                                        canSubmit ? Color.clear : Brand.separator,
                                        lineWidth: 0.5
                                    )
                            )
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .disabled(!canSubmit)
                .animation(motionEnabled ? .smooth(duration: 0.16) : nil, value: canSubmit)
            }
            if let probe = customProbe {
                CustomModelProbeRow(probe: probe)
            }
        }
        .padding(.horizontal, 14)
        // Generous top + bottom padding so the field's focus stroke
        // has clear air above and below — was the source of the
        // "overlap" complaint when the divider wasn't there to
        // visually separate the trigger row from the form.
        .padding(.top, 12)
        .padding(.bottom, 14)
    }

    @ViewBuilder
    private func errorBar(_ message: String) -> some View {
        Divider().overlay(Brand.separator)
        Text(message)
            .font(.caption2)
            .foregroundStyle(Brand.danger)
            .lineLimit(2)
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
    }

    @ViewBuilder
    private func sectionDivider(precedesRow row: Int) -> some View {
        // Matches LaunchOverlay.rowDivider: the divider appears at the
        // same moment the row immediately below it spawns in, so the
        // stagger animation reads as one cohesive reveal.
        let visible = rowsVisibleCount >= row
        Rectangle()
            .fill(Brand.separator)
            .frame(height: 0.5)
            .scaleEffect(x: visible ? 1 : 0, y: 1, anchor: .leading)
            .opacity(visible ? 1 : 0)
    }

    private func select(_ row: ModelPickerPreparedOption) {
        select(option: row.option, resolvedReference: row.resolvedReference)
    }

    private func select(_ option: MTPLXModelOption) {
        select(option: option, resolvedReference: option.resolvedReference)
    }

    private func select(option: MTPLXModelOption, resolvedReference: String) {
        guard applyingModelID == nil, !isTransitioning else { return }
        errorMessage = nil
        applyingModelID = option.id
        var next = backend.configuration
        let previousModel = next.model
        next.rememberCustomModel(repoID: option.hfModelID)
        next.model = resolvedReference
        Self.normalizeModelScopedDefaults(&next, previousModel: previousModel)
        Task {
            do {
                try await backend.applyConfiguration(next, restartIfRunning: true)
                await MainActor.run {
                    applyingModelID = nil
                    presented = false
                }
            } catch {
                print("MTPLX: model switch failed: \(error)")
                await MainActor.run {
                    applyingModelID = nil
                    errorMessage = tr("Couldn't switch models. Try again.")
                }
            }
        }
    }

    private var removePresented: Binding<Bool> {
        Binding(
            get: { pendingRemoveID != nil },
            set: { if !$0 { pendingRemoveID = nil } }
        )
    }

    private func removeFromPicker(id: String) {
        var next = backend.configuration
        guard next.removeCustomModel(id: id) else { return }
        try? backend.saveSettings(next)
    }

    private func checkAndAddCustomModel() {
        guard !checkingCustomRepo, applyingModelID == nil, !isTransitioning else { return }
        // A path is checked on disk; anything else is a Hugging Face id.
        if MTPLXModelOption.localFolderModel(path: customRepoInput) != nil {
            addLocalFolderModel(input: customRepoInput)
            return
        }
        guard let option = MTPLXModelOption.customHuggingFaceModel(repoID: customRepoInput) else {
            customProbe = nil
            errorMessage = tr("Enter a Hugging Face repo id like org/name.")
            return
        }
        if let existing = preparedRows.first(where: { $0.matches(option.hfModelID) }) {
            select(existing)
            return
        }
        errorMessage = nil
        checkingCustomRepo = true
        let probe = HuggingFaceProbe(endpoint: backend.configuration.hfEndpoint)
        Task {
            let result = await probe.probe(repo: option.hfModelID)
            await MainActor.run {
                checkingCustomRepo = false
                customProbe = result
                switch result.verdict {
                case .ready, .missingSidecar, .noMTP:
                    // MTP unavailable is informational, never a gate
                    // (founder directive 2026-08-26): the engine serves
                    // MTP-less checkpoints autoregressive, so the app adds
                    // them exactly like the CLI runs them.
                    addCustomModel(repoID: result.hfRepo)
                case .probeFailed:
                    break
                }
            }
        }
    }

    private func addCustomModel(repoID: String) {
        guard let option = MTPLXModelOption.customHuggingFaceModel(repoID: repoID) else {
            errorMessage = tr("Enter a Hugging Face repo id like org/name.")
            return
        }
        guard applyingModelID == nil, !isTransitioning else { return }
        applyingModelID = option.id
        errorMessage = nil
        var next = backend.configuration
        let previousModel = next.model
        next.rememberCustomModel(repoID: option.hfModelID)
        next.model = option.resolvedReference
        Self.normalizeModelScopedDefaults(&next, previousModel: previousModel)
        Task {
            do {
                try await backend.applyConfiguration(next, restartIfRunning: true)
                await MainActor.run {
                    applyingModelID = nil
                    customRepoInput = ""
                    customProbe = nil
                    addRowExpanded = false
                    presented = false
                }
            } catch {
                print("MTPLX: add custom model failed: \(error)")
                await MainActor.run {
                    applyingModelID = nil
                    errorMessage = tr("Couldn't add that model. Check the repo and try again.")
                }
            }
        }
    }

    /// Local half of the add form. The folder is checked on disk with the
    /// same completeness contract onboarding applies (never a network
    /// probe), then remembered as a picker row and selected exactly like
    /// a Hugging Face repo — so the next switch back to it is a click.
    private func addLocalFolderModel(input: String) {
        guard let option = MTPLXModelOption.localFolderModel(path: input) else { return }
        guard applyingModelID == nil, !checkingCustomRepo, !isTransitioning else { return }
        customProbe = nil
        verdictInput = input
        let folder = option.hfModelID
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: folder, isDirectory: &isDirectory),
              isDirectory.boolValue
        else {
            errorMessage = tr("That folder doesn't exist on this Mac.")
            return
        }
        guard Self.isValidLocalFolderInstall(at: folder) else {
            errorMessage = tr("That folder is not a complete MTPLX model yet.")
            return
        }
        applyingModelID = option.id
        errorMessage = nil
        var next = backend.configuration
        let previousModel = next.model
        next.rememberLocalFolderModel(path: input)
        next.model = option.resolvedReference
        Self.normalizeModelScopedDefaults(&next, previousModel: previousModel)
        Task {
            do {
                try await backend.applyConfiguration(next, restartIfRunning: true)
                await MainActor.run {
                    applyingModelID = nil
                    customRepoInput = ""
                    customProbe = nil
                    addRowExpanded = false
                    presented = false
                }
            } catch {
                print("MTPLX: add local model folder failed: \(error)")
                await MainActor.run {
                    applyingModelID = nil
                    errorMessage = tr("Couldn't switch models. Try again.")
                }
            }
        }
    }

    /// Native folder picker for the add form. The chosen path lands in
    /// the field (so a rejected folder stays visible and editable) and
    /// goes through `addLocalFolderModel` like a typed path.
    private func chooseLocalFolder() {
        guard !checkingCustomRepo, applyingModelID == nil, !isTransitioning else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = false
        panel.prompt = tr("Use Folder")
        panel.message = tr("Choose a complete MTPLX model folder on this Mac.")
        if let typed = MTPLXModelOption.localFolderModel(path: customRepoInput)?.hfModelID,
           FileManager.default.fileExists(atPath: typed)
        {
            panel.directoryURL = URL(fileURLWithPath: typed, isDirectory: true)
        }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        customRepoInput = url.path
        addLocalFolderModel(input: url.path)
    }

    /// Validates a user-selected local folder against MTPLX completeness rules.
    /// Official repo identity is inferred strictly from on-disk metadata
    /// (`.mtplx-source.json`, `mtplx-pack.json`, `mtplx_runtime.json`) or an
    /// enclosing `models--<owner>--<repo>` HF cache layout — never from a bare
    /// custom folder basename — so custom local folders sharing a catalog
    /// basename are never falsely rejected while partial official packs are
    /// still caught.
    static func isValidLocalFolderInstall(at folder: String) -> Bool {
        MTPLXModelOption.hasCompleteInstall(at: folder)
    }

    static func normalizeModelScopedDefaults(
        _ config: inout MTPLXAppConfiguration,
        previousModel: String? = nil
    ) {
        let family = MTPLXModelOption.modelFamily(for: config.model)
        let canonicalFamily = MTPLXModelOption.liveSettingsModelFamily(forFamily: family)
        let storedFamily = config.liveSettingsModelFamily?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let previousFamily = previousModel.map { MTPLXModelOption.modelFamily(for: $0) }
        let compatibleWithStored = storedFamily.map {
            MTPLXModelOption.settingsFamiliesCompatible(stored: $0, current: family)
        } ?? false
        let compatibleWithPrevious = (storedFamily?.isEmpty ?? true)
            && previousFamily.map {
                $0 != "unknown"
                    && MTPLXModelOption.settingsFamiliesCompatible(stored: $0, current: family)
            } ?? false

        if compatibleWithStored || compatibleWithPrevious {
            if let canonicalFamily {
                config.liveSettingsModelFamily = canonicalFamily
            }
            return
        }

        config.temperature = nil
        config.topP = nil
        config.topK = nil
        config.presencePenalty = nil
        config.reasoning = nil
        config.reasoningEffort = nil
        config.prefillChunkTokens = nil

        config.generationMode = "mtp"
        config.loadMTP = true
        config.liveSettingsModelFamily = canonicalFamily
    }

    private var restartRequired: Bool {
        switch daemonState.kind {
        case .running: return true
        default: return false
        }
    }

    private var isTransitioning: Bool {
        switch daemonState.kind {
        case .starting, .warming, .stopping: return true
        default: return false
        }
    }

    private var restartHint: String {
        if isTransitioning {
            return tr("Wait for startup or shutdown to finish.")
        }
        if restartRequired {
            return tr("Switching models restarts the model server.")
        }
        return tr("This model loads next time you start.")
    }

    private var motionEnabled: Bool {
        !configuration.performanceLock && !themeStore.reduceMotionPreference
    }

    private var catalogSignature: ModelPickerCatalogSignature {
        ModelPickerCatalogSignature(
            currentModel: configuration.model,
            customModels: configuration.customModels,
            hardware: detectedHardware,
            primaryModelDirectory: configuration.primaryModelDirectory,
            additionalModelDirectories: configuration.additionalModelDirectories
        )
    }

    private func modelListHeight(for rowCount: Int) -> CGFloat {
        min(modelListMaxHeight, CGFloat(max(rowCount, 1)) * modelRowEstimatedHeight)
    }

    private func runEnterChoreography() {
        errorMessage = nil
        if preparedRowsSignature == catalogSignature, !preparedRows.isEmpty {
            startEnterChoreography(rowCount: preparedRows.count + 1)
        }
        // A drive can change while the picker is closed. Show cached rows immediately and reconcile them off-main.
        preparePickerRows()
    }

    private func startEnterChoreography(rowCount: Int) {
        OverlayChoreography.runEnter(
            motionEnabled: motionEnabled,
            rowCount: rowCount,
            borderProgress: $borderProgress,
            headerVisible: $headerVisible,
            rowsVisibleCount: $rowsVisibleCount
        )
    }

    private func preparePickerRows() {
        let signature = catalogSignature
        let previous = prepareRowsTask
        previous?.cancel()
        prepareRowsTask = Task { @MainActor in
            // Scanning records the folder index. Finish the older scan before letting a newer one write it.
            await previous?.value
            guard !Task.isCancelled else { return }
            let rows = await Task.detached(priority: .userInitiated) {
                MTPLXModelOption.pickerCatalog(
                    customModels: signature.customModels,
                    currentModel: signature.currentModel,
                    hardware: signature.hardware,
                    modelLibrary: signature.modelLibrary
                )
                .map { option in
                    ModelPickerPreparedOption(
                        option: option,
                        currentModel: signature.currentModel,
                        customModels: signature.customModels
                    )
                }
            }.value

            guard !Task.isCancelled else { return }
            preparedRows = rows
            preparedRowsSignature = signature
            guard presented else { return }
            if headerVisible {
                rowsVisibleCount = rows.count + 1
            } else {
                startEnterChoreography(rowCount: rows.count + 1)
            }
        }
    }

    private func detectHardwareForCatalog() {
        guard hardwareTask == nil, detectedHardware == nil else { return }
        hardwareTask = Task { @MainActor in
            let hardware = await HardwareInspector().detect()
            guard !Task.isCancelled else { return }
            detectedHardware = hardware
            hardwareTask = nil
        }
    }

    private func runExitChoreography() {
        addRowExpanded = false
        customProbe = nil
        checkingCustomRepo = false
        customRepoFocused = false
        OverlayChoreography.runExit(
            motionEnabled: motionEnabled,
            borderProgress: $borderProgress,
            headerVisible: $headerVisible,
            rowsVisibleCount: $rowsVisibleCount
        )
    }
}

private struct ModelPickerCatalogSignature: Equatable, Sendable {
    let currentModel: String
    let customModels: [MTPLXModelOption]
    let hardware: DetectedHardware?
    let primaryModelDirectory: String
    let additionalModelDirectories: [String]

    var modelLibrary: ModelLibrary {
        ModelLibrary(
            primaryDirectory: primaryModelDirectory,
            additionalDirectories: additionalModelDirectories
        )
    }
}

struct ModelPickerPreparedOption: Equatable, Identifiable, Sendable {
    let option: MTPLXModelOption
    let id: String
    let displayName: String
    let isInstalled: Bool
    let selected: Bool
    let resolvedReference: String
    let canRemoveFromPicker: Bool
    let installedPath: String?

    init(option: MTPLXModelOption, currentModel: String, customModels: [MTPLXModelOption]) {
        let installedLocalPath = option.installedLocalPath
        let selected = Self.matches(
            option: option,
            model: currentModel,
            resolvedReference: installedLocalPath ?? option.hfModelID
        )
        let isOfficial = MTPLXModelOption.officialCatalog.contains { $0.id == option.id }
        let isPersistedCustom = !isOfficial && customModels.contains { $0.id == option.id }

        self.option = option
        self.id = option.id
        self.displayName = option.displayName
        self.isInstalled = installedLocalPath != nil
        self.installedPath = installedLocalPath
        self.resolvedReference = installedLocalPath ?? option.hfModelID
        self.selected = selected
        self.canRemoveFromPicker = isPersistedCustom && installedLocalPath == nil && !selected
    }

    func matches(_ model: String) -> Bool {
        Self.matches(option: option, model: model, resolvedReference: resolvedReference)
    }

    private static func matches(
        option: MTPLXModelOption,
        model: String,
        resolvedReference: String
    ) -> Bool {
        option.matches(model, resolvedReference: resolvedReference)
    }
}

private struct ModelRemovalCandidate: Identifiable {
    let modelID: String
    let repoID: String
    let displayName: String
    let installedPath: String
    let approximateSizeBytes: Int64

    var id: String { modelID }
}

// MARK: - ModelRowView
//
// One row in the model picker. Owns its own hover state so the picker
// doesn't have to track which id the cursor is over. The selection fill
// stays flat and full-width, while hover adds the tactile scale/shadow
// the app expects. That keeps the row feeling alive without going back
// to an inner rounded card competing with the popover surface.
//
// Selection signal lives in three quiet places stacked on top of each
// other: a thin tinted full-width fill (Brand.accentChrome at 8%
// opacity), a brighter title colour (Brand.typeHi vs typeBody), and a
// filled blue checkmark on the trailing edge. Hover is an even
// quieter Brand.wash opacity-0.04 stripe that the selection fill
// composites on top of, so hovering the selected row still reads as
// "selected" but with a subtle lift.
//
// Every trailing icon (both checks, the restart arrow, the spinner and
// the trash) is drawn centred in one 28 pt accessory slot that ends on
// the row's 14 pt inset, so all of them share one vertical axis. The
// slot sits inside the select button, which keeps the check part of the
// row's tap target. The trash is a separate button that
// ModelRowRemovalAccessory lays over the same slot.

struct ModelRowView: View {
    /// Side of the trailing accessory slot every row state draws into.
    static let accessorySlot: CGFloat = 28
    /// The row's horizontal inset. The accessory slot ends on it.
    static let horizontalInset: CGFloat = 14

    let displayName: String
    let detail: String
    let isInstalled: Bool
    var isOnDisconnectedDrive = false
    /// The V3 badge: the Metal engine serves this model on this Mac.
    var servedByNativeEngine = false
    let selected: Bool
    let applying: Bool
    let removing: Bool
    let restartRequired: Bool
    let disabled: Bool
    let visible: Bool
    let motionEnabled: Bool
    let action: () -> Void
    let canRemoveFromPicker: Bool
    let removeAction: () -> Void
    let removalAction: (() -> Void)?

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(alignment: servedByNativeEngine ? .center : .firstTextBaseline, spacing: 9) {
                        // .middle: builds of one model differ at the end of
                        // their names (6-bit, a test suffix), which a tail
                        // cut hides. Single-line, untracked text, the same
                        // shape AttachmentCard ships; the macOS 26 layout
                        // spin needs tracking or several lines.
                        Text(displayName)
                            .font(.system(size: 13, weight: .semibold, design: .rounded))
                            .foregroundStyle(selected ? Brand.typeHi : Brand.typeBody)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .help(displayName)
                        if servedByNativeEngine {
                            V3Badge()
                        }
                        statusBadge
                    }
                    Text(detail)
                        .font(.caption2)
                        .foregroundStyle(Brand.typeTertiary)
                        .lineLimit(2)
                }
                Spacer(minLength: 10)
                // The ZStack keeps the slot a single view, so an empty
                // slot still holds its 28 points.
                ZStack { trailingIcon }
                    .frame(width: Self.accessorySlot, height: Self.accessorySlot)
            }
            .contentShape(Rectangle())
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .buttonStyle(.plain)
        .contextMenu {
            if canRemoveFromPicker {
                Button(tr("Remove from picker"), role: .destructive, action: removeAction)
            }
            if let removalAction {
                Button(tr("Remove downloaded files"), role: .destructive, action: removalAction)
            }
        }
        .padding(.horizontal, Self.horizontalInset)
        .padding(.vertical, 11)
        .overlay(alignment: .trailing) {
            if let removalAction {
                ModelRowRemovalAccessory(
                    displayName: displayName,
                    busy: applying || removing,
                    motionEnabled: motionEnabled,
                    action: removalAction
                )
            }
        }
        .contentShape(Rectangle())
        // Two flat full-width fills stacked: hover sits on top of
        // the selection tint so a hovered selected row reads as
        // selected + lifted. No rounded inner card is introduced.
        .background {
            ZStack {
                if selected {
                    Brand.accentChrome.opacity(0.10)
                }
                if hovering {
                    Brand.wash.opacity(0.05)
                }
            }
        }
        .disabled(disabled)
        .opacity(visible ? 1 : 0)
        .offset(y: visible ? 0 : 8)
        .scaleEffect(hovering ? 1.015 : 1.0, anchor: .center)
        .shadow(
            color: Brand.shade.opacity(hovering ? 0.32 : 0),
            radius: hovering ? 6 : 0,
            x: 0,
            y: hovering ? 3 : 0
        )
        .animation(motionEnabled ? .spring(response: 0.24, dampingFraction: 0.85) : nil, value: hovering)
        .animation(motionEnabled ? .smooth(duration: 0.16) : nil, value: selected)
        .onHover { isHovering in
            if isHovering { Haptics.tick(.levelChange) }
            hovering = isHovering
        }
    }

    /// What the accessory slot shows. The spinner comes first. Otherwise
    /// a row with a removable download leaves the slot empty, and
    /// ModelRowRemovalAccessory reveals its trash there on hover.
    @ViewBuilder
    private var trailingIcon: some View {
        if applying || removing {
            ProgressView()
                .controlSize(.small)
                .scaleEffect(0.76)
                .tint(Brand.typeBody)
        } else if selected {
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 15, weight: .semibold))
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(Brand.accentChrome)
        } else if removalAction == nil {
            Image(systemName: restartRequired ? "arrow.clockwise" : "checkmark.circle")
                .font(.system(size: 14, weight: .semibold))
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(Brand.typeTertiary)
        }
    }

    /// Status chip — hairline outline only, no fill. The previous
    /// filled treatment (tinted background + same-tint text) read as
    /// "kid's-sticker duotone" because two saturated layers of the
    /// same colour stacked with no neutral anchor. Outline-only lets
    /// the dark popover surface carry the contrast, the text
    /// supplies the colour, and the chip sits as a quiet pill
    /// instead of a stamped badge. Matches the size/weight
    /// vocabulary of the app-wide `PillBadge`.
    @ViewBuilder
    private var statusBadge: some View {
        let tint = isInstalled ? Brand.accentChrome : Brand.warning
        let label = isInstalled ? tr("Installed") : (isOnDisconnectedDrive ? tr("Not connected") : tr("HF"))
        Text(label)
            .font(.caption2.weight(.medium))
            .foregroundStyle(tint.opacity(0.9))
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(
                Capsule(style: .continuous)
                    .strokeBorder(tint.opacity(0.35), lineWidth: 0.5)
            )
    }
}

// MARK: - ModelRowRemovalAccessory
//
// The "remove download" control of an installed row, and that row's
// trailing hover zone: full row height and 56 pt wide (the accessory
// slot plus the row inset on each side), laid over the row's trailing
// edge. The trash is framed exactly like ModelRowView's accessory slot,
// so it sits on the same axis as the checks in the other rows. It fades
// in only while the pointer is in this zone or the button has keyboard
// focus, and never over the row's spinner. Only the glyph fades: the
// button keeps its accessibility label and its place in the key view
// loop, and the row's context menu offers the same removal.

private struct ModelRowRemovalAccessory: View {
    let displayName: String
    let busy: Bool
    let motionEnabled: Bool
    let action: () -> Void

    @State private var zoneHovered = false
    @FocusState private var focused: Bool

    var body: some View {
        let revealed = !busy && (zoneHovered || focused)
        Button(action: action) {
            Image(systemName: "trash")
                .font(.system(size: 12, weight: .semibold))
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(Brand.danger)
                .opacity(revealed ? 1 : 0)
                .frame(width: ModelRowView.accessorySlot, height: ModelRowView.accessorySlot)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focused($focused)
        .help(tr("Remove downloaded files"))
        .accessibilityLabel(tr("Remove the %@ download", displayName))
        .padding(.horizontal, ModelRowView.horizontalInset)
        .frame(maxHeight: .infinity)
        .contentShape(Rectangle())
        .onHover { zoneHovered = $0 }
        .animation(motionEnabled ? .smooth(duration: 0.16) : nil, value: revealed)
    }
}

private struct CustomModelProbeRow: View {
    let probe: OtherModelProbe

    var body: some View {
        let (symbol, color) = icon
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
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(color.opacity(0.08))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(color.opacity(0.36), lineWidth: 0.5)
                )
        )
    }

    private var icon: (String, Color) {
        switch probe.verdict {
        case .ready:
            return ("checkmark.circle.fill", Brand.success)
        case .missingSidecar:
            return ("exclamationmark.triangle.fill", Brand.warning)
        // MTP unavailable is informational (the model still runs, AR),
        // so it wears the warning treatment, never the blocked one.
        case .noMTP:
            return ("info.circle.fill", Brand.warning)
        case .probeFailed:
            return ("wifi.exclamationmark", Brand.danger)
        }
    }
}

private struct ModelPickerNotch: Shape {
    func path(in rect: CGRect) -> Path {
        var path = Path()
        path.move(to: CGPoint(x: rect.minX, y: rect.maxY))
        path.addLine(to: CGPoint(x: rect.midX, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
        path.closeSubpath()
        return path
    }
}
