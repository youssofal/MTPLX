import AppKit
import Combine
import Foundation
import SwiftUI
import MTPLXAppCore

// MARK: - ModelPickerOverlay
//
// Top-left model selector. It mirrors the inference popover language:
// notch, raised surface, monospaced section labels, and row reveal.
//
// The pencil in the header switches the list into manage mode, where rows
// are reordered (drag one onto another, or the arrows), hidden from the
// normal list, shown again, and deleted. Order and hiding are saved the
// moment they change (`model_order`, `hidden_models`); what is listed and
// in what order is decided by `ModelPickerArrangement`.

struct ModelPickerOverlay: View, Equatable {
    let backend: MTPLXBackendStore
    let configuration: MTPLXAppConfiguration
    let daemonState: DaemonState
    let modelUpdates: [ModelUpdateInfo]
    let modelPackUpdatingRepoID: String?
    let modelPackUpdateStatus: String?
    let modelPackUpdateNeedsRestart: ModelUpdateInfo?
    /// The delta transfer last started into a pack (an update, a repair or
    /// a drafter install): running, or stopped with the reason.
    let modelPackTransfer: ModelPackTransfer?
    let packIntegrityReports: [String: ModelPackIntegrityReport]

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
        modelPackUpdateNeedsRestart: ModelUpdateInfo? = nil,
        modelPackTransfer: ModelPackTransfer? = nil,
        packIntegrityReports: [String: ModelPackIntegrityReport] = [:]
    ) {
        self.backend = backend
        self.configuration = configuration
        self.daemonState = daemonState
        self.modelUpdates = modelUpdates
        self.modelPackUpdatingRepoID = modelPackUpdatingRepoID
        self.modelPackUpdateStatus = modelPackUpdateStatus
        self.modelPackUpdateNeedsRestart = modelPackUpdateNeedsRestart
        self.modelPackTransfer = modelPackTransfer
        self.packIntegrityReports = packIntegrityReports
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
            && lhs.modelPackTransfer == rhs.modelPackTransfer
            && lhs.packIntegrityReports == rhs.packIntegrityReports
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
    /// The Hugging Face check in flight. Editing the field or closing the
    /// menu cancels it, so its answer cannot add a model nobody asked for.
    @State private var customProbeTask: Task<Void, Never>?
    @State private var removalCandidate: ModelRemovalCandidate?
    @State private var removingModelID: String?
    /// Manage mode: the list reorders, hides and deletes instead of picking.
    @State private var managing: Bool = false
    /// The row a dragged row is held over, drawn as the place it would take.
    @State private var dropTargetID: String?
    @State private var preparedRows: [ModelPickerPreparedOption] = []
    @State private var preparedRowsSignature: ModelPickerCatalogSignature?
    /// The managed-download name of each installed row, worked out when
    /// the rows land so that drawing a row reads no folder.
    @State private var removalReferences: [String: String] = [:]
    @State private var prepareRowsTask: Task<Void, Never>?
    /// The catalog a scan is running for, so the same scan is not started
    /// twice (opening the menu and the hardware settling land together).
    @State private var preparingSignature: ModelPickerCatalogSignature?
    @State private var detectedHardware: DetectedHardware?
    /// The update check answers seconds after the first open. Its banner and
    /// drafter lines sit above and between the rows, so an answer that lands
    /// while the list is open waits for the next open: a row never moves
    /// from under the pointer.
    @State private var holdsUpdateAnswer = false
    private var shownUpdates: [ModelUpdateInfo] { holdsUpdateAnswer ? [] : modelUpdates }
    /// The rows on screen are a first list: what the last run found, not
    /// yet checked (the launch after an install or an update).
    @State private var showsFirstList = false
    /// The checked list, when it landed on a menu open over a first list
    /// and holds rows that list did not have. They would push the others
    /// from under the pointer, so they wait here until the menu closes;
    /// the rows on screen take their checked state where they are.
    @State private var checkedRowsForNextOpen: [ModelPickerPreparedOption]?
    /// `mtplx hardware inspect` has answered for this app run.
    @State private var engineHardwareResolved = false
    @State private var hardwareTask: Task<Void, Never>?
    @FocusState private var customRepoFocused: Bool

    // 448: a Flash-Next name with its V3 and Installed badges fits whole
    // (at 420 "Optimized Speed" lost its middle).
    private let popoverWidth: CGFloat = 448
    private let modelListMaxHeight: CGFloat = 340
    private let modelRowEstimatedHeight: CGFloat = 76
    private let managerHiddenHeaderHeight: CGFloat = 30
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
                        // A drive came or went: the same catalog, new folders.
                        preparePickerRows(force: true)
                    }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .allowsHitTesting(presented)
        // The list is prepared in the background as soon as the window is
        // up, so the first click finds it ready. A pack whose files are
        // unchanged since its last check costs a directory listing
        // (`PackCheckMemo`); the Python hardware report still waits for the
        // first open.
        .task {
            if detectedHardware == nil {
                detectedHardware = HardwareInspector.detectLocalHardware()
            }
            preparePickerRows()
        }
        .onDisappear {
            prepareRowsTask?.cancel()
            prepareRowsTask = nil
            hardwareTask?.cancel()
            hardwareTask = nil
        }
        .onChange(of: catalogSignature) { _, _ in
            // Open or closed: the next open shows the new selection at once.
            preparePickerRows()
        }
        .onChange(of: modelPackUpdatingRepoID) { previous, current in
            guard presented, previous != nil, current == nil else { return }
            preparePickerRows(force: true)
        }
        .onChange(of: presented) { _, isOn in
            if isOn {
                detectHardwareForCatalog()
                runEnterChoreography()
            } else {
                runExitChoreography()
                if let rows = checkedRowsForNextOpen {
                    checkedRowsForNextOpen = nil
                    preparedRows = rows
                }
            }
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
            Text(tr("This unregisters the model from the picker only. The files on disk stay intact. Delete the folder from Finder if you want to free the space."))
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
        .overlayReveal(borderProgress, anchor: .topLeading)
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
        let layout = ModelPickerLayout(rows: preparedRows, configuration: configuration)
        let rows = layout.listed
        VStack(alignment: .leading, spacing: 0) {
            header
            if !managing, modelPackUpdateNeedsRestart != nil || !actionablePackChecks.isEmpty {
                modelUpdatesBanner
            }
            sectionDivider(precedesRow: 1)
            if managing {
                managerList(layout)
                    .transition(.opacity)
            } else {
                let sections = ModelPickerSection.sections(rows)
                // One family needs no heading.
                let showsHeaders = sections.count > 1
                let flatItems = ModelPickerListItem.flatten(sections, includeHeaders: showsHeaders)
                // Opens at the model in use, which can be the last of thirty
                // rows, and stays where the user scrolls it from there on.
                ScrollViewReader { list in
                    let openAtModelInUse = {
                        if let row = ModelPickerListItem.inUse(flatItems) { list.scrollTo(row, anchor: .center) }
                    }
                    ScrollView(.vertical, showsIndicators: rows.count > 4) {
                        // Only the rows on screen are built: about five of
                        // thirty. One flat list, each item a single view.
                        LazyVStack(alignment: .leading, spacing: 0) {
                            ForEach(flatItems) { item in
                                switch item {
                                case .header(let group):
                                    ModelFamilyHeader(
                                        title: group.title,
                                        visible: true,
                                        motionEnabled: motionEnabled
                                    )
                                    .frame(width: popoverWidth, alignment: .leading)
                                case .row(let entry, let showDivider):
                                    VStack(alignment: .leading, spacing: 0) {
                                        modelRow(entry.row, visible: true)
                                        if showDivider {
                                            sectionDivider(precedesRow: entry.index + 2)
                                        }
                                    }
                                }
                            }
                        }
                        .frame(width: popoverWidth, alignment: .leading)
                    }
                    .frame(height: modelListHeight(
                        rows: rows.count,
                        headers: showsHeaders ? sections.count : 0,
                        drafterLines: rows.filter { drafterState(for: $0) != nil }.count,
                        memoryLines: rows.filter { memoryNote(for: $0) != nil }.count
                    ))
                    .onAppear(perform: openAtModelInUse)
                    // The first open can come before the rows do.
                    .onChange(of: rows.isEmpty) { openAtModelInUse() }
                }
                if !layout.hidden.isEmpty {
                    // The list's footer: a slim band between two hairlines.
                    sectionDivider(precedesRow: rows.count + 1)
                    hiddenModelsHint(count: layout.hidden.count, visible: rowsVisibleCount > rows.count)
                }
                sectionDivider(precedesRow: rows.count + 1)
                addModelRow(visible: rowsVisibleCount > rows.count)
            }
            if let errorMessage {
                errorBar(errorMessage)
            }
        }
        .animation(motionEnabled ? .smooth(duration: 0.20) : nil, value: managing)
        // Clip the content stack to the popover's rounded shape so the
        // edge-to-edge row fills (selection + hover) naturally follow
        // the curve at the top/bottom rows instead of poking past it.
        // Without this, a flat-stripe fill would render rectangular
        // and clash with the popover's outer corners.
        .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        .overlaySurface(cornerRadius: cornerRadius, borderProgress: borderProgress)
    }

    @ViewBuilder
    private var header: some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(managing ? tr("Manage models") : tr("Model"))
                    .font(.system(.callout, design: .rounded).weight(.semibold))
                    .foregroundStyle(Brand.typeBody)
                Text(managing
                    ? tr("Drag a row onto another to reorder, or use the arrows. Hidden models stay on disk.")
                    : restartHint)
                    .font(.caption2)
                    .foregroundStyle(Brand.typeTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 8)
            ModelManagerToggle(managing: managing, motionEnabled: motionEnabled) {
                setManaging(!managing)
            }
        }
        .padding(.horizontal, 14)
        .padding(.top, 10)
        .padding(.bottom, 8)
        .opacity(headerVisible ? 1 : 0)
        .offset(y: headerVisible ? 0 : -6)
    }

    private func setManaging(_ on: Bool) {
        dropTargetID = nil
        guard on != managing else { return }
        if on {
            // `mtplx models hide|show|order` may have run since the app read
            // settings.json: manage the lists as they are on disk.
            backend.refreshModelArrangementFromDisk()
            // The add form and its verdict belong to the normal list.
            addRowExpanded = false
            customProbe = nil
            customRepoFocused = false
        }
        errorMessage = nil
        managing = on
    }

    /// The normal list's note that some models are out of sight. It opens
    /// manage mode, where every hidden model is listed and can be shown
    /// again, so a hidden model never looks like a deleted one.
    @ViewBuilder
    private func hiddenModelsHint(count: Int, visible: Bool) -> some View {
        HiddenModelsHint(count: count, motionEnabled: motionEnabled) {
            setManaging(true)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 6)
        .frame(width: popoverWidth, alignment: .leading)
        .opacity(visible ? 1 : 0)
        .animation(motionEnabled ? .smooth(duration: 0.16) : nil, value: visible)
    }

    // MARK: - Manage mode

    /// Every model in one list: the listed rows in their order with the
    /// reorder, hide and delete controls, then the hidden rows, dimmed,
    /// under their own heading with the control that shows them again.
    @ViewBuilder
    private func managerList(_ layout: ModelPickerLayout) -> some View {
        let listed = layout.listed
        let hidden = layout.hidden
        let total = listed.count + hidden.count
        ScrollView(.vertical, showsIndicators: total > 6) {
            VStack(alignment: .leading, spacing: 0) {
                ForEach(listed) { row in
                    managerRow(row, layout: layout)
                    if row.id != listed.last?.id {
                        managerDivider
                    }
                }
                if !hidden.isEmpty {
                    managerHiddenHeader(count: hidden.count)
                    ForEach(hidden) { row in
                        managerRow(row, layout: layout)
                        if row.id != hidden.last?.id {
                            managerDivider
                        }
                    }
                }
            }
            .frame(width: popoverWidth, alignment: .leading)
            .animation(
                motionEnabled ? .spring(response: 0.30, dampingFraction: 0.86) : nil,
                value: layout.arrangement
            )
        }
        .frame(height: managerListHeight(listed: listed.count, hidden: hidden.count))
    }

    private var managerDivider: some View {
        Rectangle()
            .fill(Brand.separator)
            .frame(height: 0.5)
    }

    @ViewBuilder
    private func managerHiddenHeader(count: Int) -> some View {
        HStack(spacing: 6) {
            Image(systemName: "eye.slash")
                .font(.system(size: 9, weight: .semibold))
            Text(tr("Hidden").uppercased())
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .tracking(letterSpacing(1.5))
            Text(verbatim: "\(count)")
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .monospacedDigit()
        }
        .foregroundStyle(Brand.typeTertiary)
        .padding(.horizontal, 14)
        .frame(width: popoverWidth, height: managerHiddenHeaderHeight, alignment: .leading)
        .background(Brand.wash.opacity(0.03))
        .overlay(alignment: .top) { managerDivider }
        .overlay(alignment: .bottom) { managerDivider }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isHeader)
    }

    @ViewBuilder
    private func managerRow(_ row: ModelPickerPreparedOption, layout: ModelPickerLayout) -> some View {
        let arrangement = layout.arrangement
        let isHidden = arrangement.isHidden(row.id)
        let busy = applyingModelID != nil || removingModelID != nil || isTransitioning
        let removalReference = removalReferences[row.id]
        ModelManagerRowView(
            displayName: row.displayName,
            isInstalled: row.isInstalled,
            isOnDisconnectedDrive: row.option.isOnDisconnectedDrive,
            inUse: row.selected,
            hidden: isHidden,
            flaggedHidden: arrangement.isFlaggedHidden(row.id),
            canMoveUp: arrangement.canMove(row.id, by: -1),
            canMoveDown: arrangement.canMove(row.id, by: 1),
            removal: managerRemoval(row, removalReference: removalReference),
            removing: removingModelID == row.id,
            dropTargeted: dropTargetID == row.id,
            disabled: busy,
            motionEnabled: motionEnabled,
            moveUp: { moveModel(row.id, by: -1) },
            moveDown: { moveModel(row.id, by: 1) },
            toggleHidden: { setModel(row.id, hidden: !arrangement.isFlaggedHidden(row.id)) }
        )
        // A listed row is dragged onto another listed row to take its
        // place. The dragged id travels with the drag, so a drop is only
        // ever acted on for a row this list really holds.
        .modifier(ModelManagerRowDrag(
            rowID: row.id,
            displayName: row.displayName,
            enabled: !isHidden && !busy,
            dropTargetID: $dropTargetID,
            drop: { dragged in moveModel(dragged, onto: row.id) }
        ))
    }

    private func managerRemoval(
        _ row: ModelPickerPreparedOption,
        removalReference: String?
    ) -> ModelManagerRowView.Removal {
        if let installedPath = row.installedPath, let removalReference {
            // The model in use keeps its files: the same rule the normal
            // list applies by leaving its trash out.
            guard !row.selected else { return .protectedInUse }
            return .download {
                removalCandidate = ModelRemovalCandidate(
                    modelID: row.id,
                    repoID: removalReference,
                    displayName: row.displayName,
                    installedPath: installedPath,
                    approximateSizeBytes: Self.removalSizeBytes(
                        installedPath: installedPath,
                        fallbackSizeBytes: row.option.sizeBytes
                    )
                )
            }
        }
        if row.canRemoveFromPicker {
            return .pickerEntry { pendingRemoveID = row.id }
        }
        return .none
    }

    private func managerListHeight(listed: Int, hidden: Int) -> CGFloat {
        let rows = CGFloat(max(listed + hidden, 1)) * ModelManagerRowView.height
        let header = hidden > 0 ? managerHiddenHeaderHeight : 0
        return min(modelListMaxHeight, rows + header)
    }

    /// The arrangement as it stands, from the same rows and the same saved
    /// lists the list is drawn from.
    private var currentArrangement: ModelPickerArrangement {
        ModelPickerLayout(rows: preparedRows, configuration: backend.configuration).arrangement
    }

    private func moveModel(_ id: String, by offset: Int) {
        let stored = backend.configuration.modelOrder
        guard let order = currentArrangement.modelOrder(moving: id, by: offset, stored: stored) else { return }
        saveModelOrder(order)
    }

    @discardableResult
    private func moveModel(_ id: String, onto target: String) -> Bool {
        let stored = backend.configuration.modelOrder
        guard let order = currentArrangement.modelOrder(moving: id, onto: target, stored: stored) else {
            return false
        }
        saveModelOrder(order)
        return true
    }

    private func saveModelOrder(_ order: [String]) {
        var next = backend.configuration
        guard next.modelOrder != order else { return }
        next.modelOrder = order
        saveArrangement(next)
    }

    private func setModel(_ id: String, hidden: Bool) {
        var next = backend.configuration
        let arrangement = currentArrangement
        if hidden {
            guard let list = arrangement.hiddenModels(hiding: id, stored: next.hiddenModels) else { return }
            next.hiddenModels = list
        } else {
            next.hiddenModels = arrangement.hiddenModels(showing: id, stored: next.hiddenModels)
        }
        guard next.hiddenModels != backend.configuration.hiddenModels else { return }
        saveArrangement(next)
    }

    private func saveArrangement(_ next: MTPLXAppConfiguration) {
        do {
            try backend.saveSettings(next)
            errorMessage = nil
            Haptics.tick(.alignment)
        } catch {
            errorMessage = tr("Couldn't save the model list. Try again.")
        }
    }

    private func localPackReport(for check: ModelUpdateInfo) -> ModelPackIntegrityReport? {
        guard let path = check.path else { return nil }
        let canonical = ModelLibrary.canonicalURL(for: path).path
        guard let report = packIntegrityReports[canonical], !report.isValid else { return nil }
        if report.isOptionalDrafterOnlyFailure, check.optionalDrafter?.available == false {
            return nil
        }
        return report
    }

    private func isRepairNeeded(_ check: ModelUpdateInfo) -> Bool {
        check.isRepairNeeded || localPackReport(for: check) != nil
    }

    /// Packs in the writable folder with something to fetch: a repair (missing
    /// or structurally corrupt files) ahead of an update (a newer revision).
    private var actionablePackChecks: [ModelUpdateInfo] {
        let actionable = shownUpdates.filter {
            ($0.isUpdateAvailable || isRepairNeeded($0)) && $0.canUpdateInPlace
        }
        return actionable.filter { isRepairNeeded($0) }
            + actionable.filter { !isRepairNeeded($0) && $0.isUpdateAvailable }
    }

    private func updateSizeText(_ update: ModelUpdateInfo) -> String? {
        guard let bytes = update.updateBytes, bytes > 0 else { return nil }
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        return formatter.string(fromByteCount: bytes)
    }

    /// The banner row's headline: what the pack needs and how much it costs.
    private func packCheckTitle(_ check: ModelUpdateInfo) -> String {
        let size = updateSizeText(check)
        if check.isRepairNeeded {
            return size.map { tr("Files missing: %@ (%@)", check.shortName, $0) }
                ?? tr("Files missing: %@", check.shortName)
        }
        if localPackReport(for: check) != nil {
            return "\(tr("Needs repair")): \(check.shortName)"
        }
        return size.map { tr("Update available: %@ (%@)", check.shortName, $0) }
            ?? tr("Update available: %@", check.shortName)
    }

    /// The line under the headline. A repair says what it fetches, so it is
    /// never mistaken for downloading the model again.
    private func packCheckDetail(_ check: ModelUpdateInfo) -> String? {
        if check.isRepairNeeded {
            return tr("Fetches only the missing files. The rest of the model stays as it is.")
        }
        if let report = localPackReport(for: check) {
            return report.summary
        }
        guard let note = check.note, !note.isEmpty else { return nil }
        return note
    }

    /// Sparkle-for-models strip: one row per pack with a newer published
    /// revision or with files to repair, plus the restart affordance once
    /// a transfer has landed for the pack the running daemon serves.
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
            ForEach(actionablePackChecks.prefix(3)) { check in
                packCheckRow(check)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .frame(width: popoverWidth, alignment: .leading)
        .background(Brand.separatorStrong.opacity(0.18))
    }

    @ViewBuilder
    private func packCheckRow(_ check: ModelUpdateInfo) -> some View {
        // This pack's own transfer, when the last one started was for it.
        let isDrafterOnlyRepair = !check.isRepairNeeded
            && (localPackReport(for: check)?.isOptionalDrafterOnlyFailure == true)
        let transfer = modelPackTransfer.flatMap {
            $0.packID == check.id
                && (isDrafterOnlyRepair ? $0.kind == .drafter : $0.kind != .drafter)
                ? $0
                : nil
        }
        let running = transfer?.isRunning == true
        // Stop was pressed; the transfer is the running one until it ends.
        let stopping = transfer?.isStopping == true
        let repairNeeded = isRepairNeeded(check)
        HStack(spacing: 8) {
            Image(systemName: repairNeeded ? "wrench.and.screwdriver" : "arrow.down.circle")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Brand.typeBody)
            VStack(alignment: .leading, spacing: 1) {
                Text(packCheckTitle(check))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Brand.typeBody)
                    .lineLimit(1)
                if let failure = transfer?.failure {
                    // Shown only once the CLI has spent its own retries.
                    Text(failure)
                        .font(.caption2)
                        .foregroundStyle(Brand.warning)
                        .lineLimit(2)
                        .help(failure)
                } else if running, let status = stopping ? tr("Stopping…") : modelPackUpdateStatus {
                    Text(status)
                        .font(.caption2)
                        .foregroundStyle(Brand.typeTertiary)
                        .lineLimit(1)
                } else if let detail = packCheckDetail(check) {
                    Text(detail)
                        .font(.caption2)
                        .foregroundStyle(Brand.typeTertiary)
                        .lineLimit(2)
                }
            }
            Spacer(minLength: 8)
            if running {
                ProgressView()
                    .controlSize(.small)
                // A repair or update can be tens of gigabytes: it can be
                // stopped, and what it fetched is kept for the next try.
                if !stopping {
                    PackTransferStopButton(identifier: "model-picker.transfer.stop.\(check.shortName)") {
                        backend.cancelModelPackTransfer()
                    }
                }
            } else {
                Button(packCheckActionTitle(check, failed: transfer?.failure != nil)) {
                    backend.updateModelPack(check)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(modelPackUpdatingRepoID != nil)
                .accessibilityIdentifier(
                    repairNeeded
                        ? "model-picker.repair.\(check.shortName)"
                        : "model-picker.update.\(check.shortName)"
                )
            }
        }
    }

    private func packCheckActionTitle(_ check: ModelUpdateInfo, failed: Bool) -> String {
        if failed { return tr("Try again") }
        return isRepairNeeded(check) ? tr("Repair files") : tr("Update")
    }

    // MARK: - Faster drafter

    /// The engine's check row for a menu row, when the engine listed it.
    private func checkRow(for row: ModelPickerPreparedOption) -> ModelUpdateInfo? {
        shownUpdates.checkRow(installedPath: row.installedPath, repoID: row.option.hfModelID)
    }

    /// What the row's optional faster drafter asks of the user, nil for the
    /// many packs that have none. Only an installed pack can take one.
    private func drafterState(for row: ModelPickerPreparedOption) -> FasterDrafterState? {
        guard row.isInstalled, let check = checkRow(for: row) else { return nil }
        let storeHasCorruptDrafter = check.path.map { path in
            let canonical = ModelLibrary.canonicalURL(for: path).path
            return packIntegrityReports[canonical]?.hasCorruptOptionalDrafter == true
        } ?? false
        return FasterDrafterState.resolve(
            check: check,
            transfer: modelPackTransfer,
            status: modelPackUpdateStatus,
            drafterCorrupt: row.localIntegrityReport?.hasCorruptOptionalDrafter == true
                || storeHasCorruptDrafter
        )
    }

    /// That the row's model runs partly from the SSD, or not at all, on this
    /// Mac with the memory the user lets it use.
    private func memoryNote(for row: ModelPickerPreparedOption) -> ModelMemoryNote? {
        ModelMemoryNote(
            model: row.option,
            ramGiB: detectedHardware?.unifiedMemoryGiB ?? 0,
            limitGB: row.selected ? configuration.memoryLimitGB : configuration.memoryLimitByModel[row.id],
            isExternal: row.isOnExternalDrive
        )
    }

    @ViewBuilder
    private func modelRow(_ row: ModelPickerPreparedOption, visible: Bool) -> some View {
        let removalReference = removalReferences[row.id]
        let liveEngineActive = backend.daemonState != .running || (backend.health?.effectiveNativeEngineActive == true)
        let check = checkRow(for: row)
        ModelRowView(
            displayName: row.displayName,
            detail: row.option.localizedDetail,
            memoryNote: memoryNote(for: row),
            isInstalled: row.isInstalled,
            checking: row.checking,
            isOnDisconnectedDrive: row.option.isOnDisconnectedDrive,
            needsRepair: check?.isRepairNeeded == true || row.needsLocalRepair,
            repairDetail: row.localIntegrityReport?.summary,
            servedByNativeEngine: liveEngineActive && (detectedHardware?.nativeEngineServes(row.nativeEngineClaim) ?? false),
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
                    approximateSizeBytes: Self.removalSizeBytes(
                        installedPath: installedPath,
                        fallbackSizeBytes: row.option.sizeBytes
                    )
                )
            } : nil,
            drafter: drafterState(for: row).map { state in
                ModelRowView.Drafter(
                    state: state,
                    rowID: row.id,
                    canStart: modelPackUpdatingRepoID == nil,
                    install: { if let check { backend.installFasterDrafter(for: check) } },
                    stop: { backend.cancelModelPackTransfer() }
                )
            }
        )
    }

    static func removalSizeBytes(
        installedPath: String,
        fallbackSizeBytes: Int64,
        fileManager: FileManager = .default
    ) -> Int64 {
        let measured = ForgeOrchestrator.directoryAllocatedBytes(
            at: installedPath,
            fileManager: fileManager
        )
        return measured > 0 ? measured : fallbackSizeBytes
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
                        // The check in flight was for the text just edited away.
                        cancelCustomProbe()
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
        // has clear air above and below - was the source of the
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
            .lineLimit(4)
            .fixedSize(horizontal: false, vertical: true)
            .help(message)
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
    }

    static func userFacingSwitchError(_ error: Error, port: Int) -> String {
        let message = MTPLXBackendStore.humanizedStartFailure(error, port: port)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return message.isEmpty ? tr("Couldn't switch models. Try again.") : message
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
        // A model the user picks is one they want listed.
        next.hiddenModels = currentArrangement.hiddenModels(showing: option.id, stored: next.hiddenModels)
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
                let message = Self.userFacingSwitchError(error, port: backend.configuration.port)
                await MainActor.run {
                    applyingModelID = nil
                    errorMessage = message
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
        // A model taken out of the picker leaves no hiding or ordering
        // behind, so adding it again starts it listed.
        let arrangement = currentArrangement
        next.hiddenModels.removeAll { $0 == id || arrangement.rowID(for: $0) == id }
        next.modelOrder.removeAll { $0 == id || arrangement.rowID(for: $0) == id }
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
        customProbeTask?.cancel()
        customProbeTask = Task { @MainActor in
            let result = await probe.probe(repo: option.hfModelID)
            // The check takes seconds. Its answer adds a model and can
            // restart the server, so it counts only while the menu is open
            // and the field still names the repo that was checked.
            guard !Task.isCancelled,
                  Self.acceptsProbeResult(result, input: customRepoInput, presented: presented)
            else { return }
            checkingCustomRepo = false
            customProbe = result
            switch result.verdict {
            case .ready, .missingSidecar, .unverified, .noMTP:
                // MTP unavailable is informational, never a gate
                // (founder directive 2026-08-26): the engine serves
                // MTP-less checkpoints autoregressive, so the app adds
                // them exactly like the CLI runs them. A file list that
                // did not load is no gate either.
                addCustomModel(repoID: result.hfRepo)
            case .tooLarge, .probeFailed:
                break
            }
        }
    }

    /// Whether a finished Hugging Face check may still act: the menu is
    /// open and its field names the repo the check was run for.
    static func acceptsProbeResult(_ result: OtherModelProbe, input: String, presented: Bool) -> Bool {
        presented && result.answers(input)
    }

    private func cancelCustomProbe() {
        customProbeTask?.cancel()
        customProbeTask = nil
        checkingCustomRepo = false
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
        next.hiddenModels = currentArrangement.hiddenModels(showing: option.id, stored: next.hiddenModels)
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
                let message = Self.userFacingSwitchError(error, port: backend.configuration.port)
                await MainActor.run {
                    applyingModelID = nil
                    errorMessage = message
                }
            }
        }
    }

    /// Local half of the add form. The folder is checked on disk with the
    /// same completeness contract onboarding applies (never a network
    /// probe), then remembered as a picker row and selected exactly like
    /// a Hugging Face repo - so the next switch back to it is a click.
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
        next.hiddenModels = currentArrangement.hiddenModels(showing: option.id, stored: next.hiddenModels)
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
                let message = Self.userFacingSwitchError(error, port: backend.configuration.port)
                await MainActor.run {
                    applyingModelID = nil
                    errorMessage = message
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
    /// enclosing `models--<owner>--<repo>` HF cache layout - never from a bare
    /// custom folder basename - so custom local folders sharing a catalog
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

        // Remember the level the family being left was on (none clears it), so
        // a hop through a model with no effort levels gives it back.
        let sourceFamily = (storedFamily?.isEmpty == false ? storedFamily : nil) ?? previousFamily
        if let sourceBucket = reasoningEffortBucket(forFamily: sourceFamily) {
            let level = config.reasoningEffort?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            config.reasoningEffortByFamily[sourceBucket] = level?.isEmpty == false ? level : nil
        }

        config.temperature = nil
        config.topP = nil
        config.topK = nil
        config.presencePenalty = nil
        config.reasoning = nil
        let targetBucket = reasoningEffortBucket(forFamily: family)
        config.reasoningEffort = reasoningEffortKept(
            config.reasoningEffort,
            forFamily: family,
            model: config.model
        ) ?? targetBucket.flatMap { bucket in
            reasoningEffortKept(
                config.reasoningEffortByFamily[bucket],
                forFamily: family,
                model: config.model
            )
        }
        config.prefillChunkTokens = nil

        config.generationMode = "mtp"
        config.loadMTP = true
        // Speculation Off is that same baseline lane, so it goes with it.
        // Left behind, Settings read Auto (the launch drafts again) while
        // Advanced mode still sent `--speculation off`.
        if MTPLXSpeculationMode.normalized(config.speculationMode) == .off {
            config.speculationMode = MTPLXSpeculationMode.auto.rawValue
        }
        config.liveSettingsModelFamily = canonicalFamily
    }

    /// Canonical bucket key for remembering a family's reasoning effort
    /// across hops through models without effort levels (released dense and
    /// MoE Qwen 4 share the same effort ladder).
    private static func reasoningEffortBucket(forFamily family: String?) -> String? {
        guard let raw = family?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !raw.isEmpty, raw != "unknown"
        else { return nil }
        if Qwen4Family.isReleased(raw) {
            return Qwen4Family.dense
        }
        return raw
    }

    /// The saved reasoning effort across a switch of model family. An
    /// effort the user picked is theirs, not the old model's: xhigh on one
    /// Qwen 4 pack stays xhigh on the next. It is cleared only where the new
    /// model offers no such level, so its own default applies.
    static func reasoningEffortKept(_ effort: String?, forFamily family: String, model: String) -> String? {
        guard let level = effort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !level.isEmpty
        else { return nil }
        let offered = InferenceParamsOverlay.fallbackReasoningPolicy(forFamily: family, model: model)
            .effortLevels ?? []
        return offered.contains { $0.lowercased() == level } ? level : nil
    }

    /// What the menu says while the switch picked in it is under way: the old
    /// server saves its chats, then the new model loads. Nil when the menu is
    /// only watching a start or stop it did not ask for.
    static func ownSwitchHint(applying: Bool, daemonState: DaemonStateKind, model: String) -> String? {
        guard applying else { return nil }
        switch daemonState {
        case .stopping: return tr("Saving your chats…")
        case .starting, .warming: return tr("Loading %@…", MTPLXModelOption.displayName(for: model))
        case .stopped, .running, .degraded, .crashed: return nil
        }
    }

    private var restartRequired: Bool {
        switch daemonState.kind {
        case .running, .degraded, .crashed: return true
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
        if let own = Self.ownSwitchHint(
            applying: applyingModelID != nil,
            daemonState: daemonState.kind,
            model: configuration.model
        ) {
            return own
        }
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
            hardware: detectedHardware.map(ModelPickerCatalogSignature.catalogHardware),
            primaryModelDirectory: configuration.primaryModelDirectory,
            additionalModelDirectories: configuration.additionalModelDirectories
        )
    }

    private func modelListHeight(rows rowCount: Int, headers: Int, drafterLines: Int, memoryLines: Int) -> CGFloat {
        min(
            modelListMaxHeight,
            CGFloat(max(rowCount, 1)) * modelRowEstimatedHeight
                + CGFloat(headers) * ModelFamilyHeader.height
                + CGFloat(drafterLines) * ModelRowDrafterLine.height
                + CGFloat(memoryLines) * ModelRowView.memoryLineHeight
        )
    }

    private func runEnterChoreography() {
        errorMessage = nil
        // The picker always opens on the normal list.
        managing = false
        dropTargetID = nil
        holdsUpdateAnswer = modelUpdates.isEmpty
        // The last known list is drawn on the click. What changed since
        // (a drive, a download, the selection) lands when the check below
        // returns; only a list that was never prepared waits for it.
        if !preparedRows.isEmpty {
            startEnterChoreography(rowCount: preparedRows.count + 1)
        }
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

    private func preparePickerRows(force: Bool = false) {
        let signature = catalogSignature
        if !force, preparingSignature == signature { return }
        preparingSignature = signature
        let previous = prepareRowsTask
        previous?.cancel()
        prepareRowsTask = Task { @MainActor in
            defer {
                if preparingSignature == signature { preparingSignature = nil }
            }
            // Scanning records the folder index. Finish the older scan before letting a newer one write it.
            await previous?.value
            guard !Task.isCancelled else { return }
            let downloader = backend.modelDownloader
            if preparedRows.isEmpty,
               let (rows, references) = await Self.pickerRows(signature, downloader: downloader, guessing: true)
            {
                // Nothing is listed yet (the first launch after an install
                // or an update): draw what the last run found, at once.
                // The checked list below takes its place row for row.
                guard !Task.isCancelled else { return }
                show(rows, references: references, signature: signature, firstList: true)
            }
            guard let (rows, references) = await Self.pickerRows(signature, downloader: downloader, guessing: false),
                  !Task.isCancelled
            else { return }
            show(rows, references: references, signature: signature)
            for row in rows {
                if let report = row.localIntegrityReport {
                    backend.setPackIntegrityReport(report, forPath: report.directory)
                } else if let path = row.installedPath {
                    backend.setPackIntegrityReport(nil, forPath: path)
                }
            }
        }
    }

    private func show(
        _ rows: [ModelPickerPreparedOption],
        references: [String: String],
        signature: ModelPickerCatalogSignature,
        firstList: Bool = false
    ) {
        var rows = rows
        checkedRowsForNextOpen = nil
        if presented, showsFirstList, !firstList,
           let kept = Self.rowsKeptInPlace(preparedRows, checked: rows), kept != rows
        {
            checkedRowsForNextOpen = rows
            rows = kept
        }
        showsFirstList = firstList
        // An unchanged list is not written again: nothing redraws.
        if preparedRows != rows { preparedRows = rows }
        if removalReferences != references { removalReferences = references }
        preparedRowsSignature = signature
        guard presented else { return }
        if headerVisible {
            rowsVisibleCount = rows.count + 1
        } else {
            startEnterChoreography(rowCount: rows.count + 1)
        }
    }

    /// The rows on screen in their places, each as the check found it, or
    /// nil when the check dropped one of them: then the list has to change.
    nonisolated static func rowsKeptInPlace(
        _ shown: [ModelPickerPreparedOption],
        checked: [ModelPickerPreparedOption]
    ) -> [ModelPickerPreparedOption]? {
        let byID = Dictionary(checked.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let kept = shown.compactMap { byID[$0.id] }
        return kept.count == shown.count ? kept : nil
    }

    /// The list's rows, read off the main thread. Guessed: each pack as the
    /// last run left it (see `PackCheckMemo.guessing`), nothing kept, and
    /// nil on a Mac with nothing to guess from. Checked: every pack
    /// verified, weight-file headers included, and remembered.
    private nonisolated static func pickerRows(
        _ signature: ModelPickerCatalogSignature,
        downloader: ModelDownloader,
        guessing: Bool
    ) async -> ([ModelPickerPreparedOption], [String: String])? {
        await Task.detached(priority: .userInitiated) { () -> ([ModelPickerPreparedOption], [String: String])? in
            // Asked here: the answer reads the old folder list and looks up
            // each remembered pack on its drive, which may be asleep.
            if guessing, !PackCheckMemo.canGuess { return nil }
            return PackCheckMemo.$guessing.withValue(guessing) {
                let rows = MTPLXModelOption.pickerCatalog(
                    customModels: signature.customModels,
                    currentModel: signature.currentModel,
                    hardware: signature.hardware,
                    modelLibrary: signature.modelLibrary
                )
                .map { option in
                    ModelPickerPreparedOption(
                        option: option,
                        currentModel: signature.currentModel,
                        customModels: signature.customModels,
                        modelLibrary: signature.modelLibrary
                    )
                }
                let cacheRoot = ModelLibrary.canonicalURL(for: signature.primaryModelDirectory)
                var references: [String: String] = [:]
                for row in rows {
                    guard let path = row.installedPath else { continue }
                    references[row.id] = downloader.cachedModelReference(
                        forInstalledPath: path,
                        cacheRoot: cacheRoot
                    )
                }
                if !guessing { PackCheckMemo.save() }
                return (rows, references)
            }
        }.value
    }

    /// Once per app run, on the first open. The chip and memory come from
    /// the system at once, so the list is right from its first frame; the
    /// engine's own report (which packs it serves natively, for the V3
    /// badge) follows from `mtplx hardware inspect` and changes no row.
    private func detectHardwareForCatalog() {
        guard hardwareTask == nil, !engineHardwareResolved else { return }
        if detectedHardware == nil {
            detectedHardware = HardwareInspector.detectLocalHardware()
        }
        hardwareTask = Task { @MainActor in
            let hardware = await HardwareInspector().detect()
            guard !Task.isCancelled else { return }
            detectedHardware = hardware
            engineHardwareResolved = true
            hardwareTask = nil
        }
    }

    private func runExitChoreography() {
        addRowExpanded = false
        customProbe = nil
        cancelCustomProbe()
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

    /// The part of the hardware the catalog depends on: the chip and the
    /// memory. What the Metal engine serves decides a badge, not a row, so
    /// it is left out and its late arrival never rescans the folders.
    static func catalogHardware(_ hardware: DetectedHardware) -> DetectedHardware {
        DetectedHardware(
            chipName: hardware.chipName,
            appleSiliconGeneration: hardware.appleSiliconGeneration,
            modelIdentifier: nil,
            unifiedMemoryBytes: hardware.unifiedMemoryBytes
        )
    }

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
    /// Non-nil when a local folder for this model failed integrity verification
    /// (missing/truncated/corrupt shards, bad JSON, dangling partials, or broken
    /// optional drafter). Surfaces `Needs repair` even offline.
    let localIntegrityReport: ModelPackIntegrityReport?
    var needsLocalRepair: Bool { localIntegrityReport != nil }
    /// A first list after an install or an update: the model's folder is
    /// there and the last run did not know it, so nobody has said yet
    /// whether the pack in it is whole. The checked list says.
    let checking: Bool
    /// Asked only for a model that can run partly from its drive.
    let isOnExternalDrive: Bool
    /// The section the row is listed under.
    let familyGroup: ModelPickerFamilyGroup
    /// What the V3 badge asks of the pack's config, read with the row.
    let nativeEngineClaim: NativeEngineClaim

    init(
        option: MTPLXModelOption,
        currentModel: String,
        customModels: [MTPLXModelOption],
        modelLibrary: ModelLibrary = .default
    ) {
        let trimmedCurrent = currentModel.trimmingCharacters(in: .whitespacesAndNewlines)
        let currentIsLocalPath =
            trimmedCurrent.hasPrefix("/")
            || trimmedCurrent.hasPrefix("~")
            || trimmedCurrent.hasPrefix("file://")
        let installedLocalPath = option.installedLocalPath(in: modelLibrary)
        let rawSelected = Self.matches(
            option: option,
            model: currentModel,
            resolvedReference: installedLocalPath ?? option.hfModelID
        )
        let effectiveInstalledPath: String?
        if rawSelected, currentIsLocalPath, let local = installedLocalPath {
            let currentCanonical = ModelLibrary.canonicalURL(for: trimmedCurrent).path
            let optionCanonical = ModelLibrary.canonicalURL(for: local).path
            effectiveInstalledPath =
                currentCanonical == optionCanonical ? local : currentCanonical
        } else {
            effectiveInstalledPath = installedLocalPath
        }
        let selected = rawSelected
        let isOfficial = MTPLXModelOption.officialCatalog.contains { $0.id == option.id }
        let isPersistedCustom = !isOfficial && customModels.contains { $0.id == option.id }
        let expectedRepoID = MTPLXModelOption.normalizedHuggingFaceRepoID(option.hfModelID)
        let brokenReport: ModelPackIntegrityReport?
        if let effectiveInstalledPath {
            brokenReport = MTPLXModelOption.brokenPackReport(
                at: effectiveInstalledPath,
                expectedRepoID: expectedRepoID
            )
        } else if PackCheckMemo.guessing {
            // A guessed row reports no damage; the checked row does.
            brokenReport = nil
        } else {
            brokenReport = option.localBrokenInstallReport(
                in: modelLibrary,
                verifySafetensorsHeaders: true
            )
        }

        self.option = option
        self.id = option.id
        self.displayName = option.displayName
        self.isInstalled = effectiveInstalledPath != nil
        self.checking = PackCheckMemo.guessing && effectiveInstalledPath == nil && option.hasFolder(in: modelLibrary)
        self.installedPath = effectiveInstalledPath
        self.isOnExternalDrive = option.streamedSpeed != nil
            && effectiveInstalledPath.map(ModelStoreVolume.isExternal) ?? false
        self.localIntegrityReport = brokenReport
        self.resolvedReference = effectiveInstalledPath ?? option.hfModelID
        self.selected = selected
        self.canRemoveFromPicker = isPersistedCustom && installedLocalPath == nil && !selected
        self.nativeEngineClaim = NativeEngineClaim(option)
        self.familyGroup = ModelPickerFamilyGroup.group(
            displayName: option.displayName,
            reference: option.hfModelID
        )
    }

    func matches(_ model: String) -> Bool {
        Self.matches(option: option, model: model, resolvedReference: resolvedReference)
    }

    /// The name the app writes for this row into `hidden_models` and
    /// `model_order`. A folder found in a model library has the id
    /// `local:<path>`, which only the app knows; it is written as the path,
    /// which `mtplx models` knows too. Every other row is written by its
    /// id, nil here.
    var storedName: String? {
        let prefix = "local:"
        guard id.hasPrefix(prefix) else { return nil }
        let path = String(id.dropFirst(prefix.count))
        return path.isEmpty ? nil : path
    }

    /// The names, besides the row's id, that a stored `hidden_models` or
    /// `model_order` entry may know this row by: its Hugging Face repo and,
    /// when it is on disk, its folder and that folder's name. These are the
    /// names `mtplx models` writes for a model outside the catalog. Worked
    /// out from what the row already holds; nothing is read from disk.
    var storedNames: [String] {
        var names = [option.hfModelID]
        if let installedPath {
            names.append(installedPath)
            names.append(URL(fileURLWithPath: installedPath).lastPathComponent)
        }
        return names
    }

    private static func matches(
        option: MTPLXModelOption,
        model: String,
        resolvedReference: String
    ) -> Bool {
        option.matches(model, resolvedReference: resolvedReference)
    }
}

/// The picker's prepared rows split and ordered by the saved arrangement
/// (`model_order`, `hidden_models`). The row marked selected is the model
/// in use, which `ModelPickerArrangement` always keeps listed. A stored
/// entry names a row by its id or by one of `storedNames`, so an entry
/// `mtplx models hide` wrote hides the same model here.
struct ModelPickerLayout: Equatable {
    let arrangement: ModelPickerArrangement
    /// Rows of the normal list, in the user's order.
    let listed: [ModelPickerPreparedOption]
    /// Rows kept out of the normal list. Manage mode lists them.
    let hidden: [ModelPickerPreparedOption]

    init(rows: [ModelPickerPreparedOption], configuration: MTPLXAppConfiguration) {
        self.init(
            rows: rows,
            modelOrder: configuration.modelOrder,
            hiddenModels: configuration.hiddenModels
        )
    }

    init(rows: [ModelPickerPreparedOption], modelOrder: [String], hiddenModels: [String]) {
        let arrangement = ModelPickerArrangement(
            rows: rows.map {
                ModelPickerArrangement.Row(id: $0.id, aliases: $0.storedNames, storedName: $0.storedName)
            },
            active: Set(rows.filter(\.selected).map(\.id)),
            modelOrder: modelOrder,
            hiddenModels: hiddenModels
        )
        let byID = Dictionary(rows.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        self.arrangement = arrangement
        self.listed = arrangement.visible.compactMap { byID[$0] }
        self.hidden = arrangement.hidden.compactMap { byID[$0] }
    }
}

/// The normal list as family sections. Each row keeps its place in the
/// whole list (`index`), which the reveal stagger and the dividers count by.
struct ModelPickerSection: Identifiable, Equatable {
    struct Entry: Identifiable, Equatable {
        let index: Int
        let row: ModelPickerPreparedOption
        var id: String { row.id }
    }

    let group: ModelPickerFamilyGroup
    let entries: [Entry]

    var id: String { group.rawValue }
    var firstIndex: Int { entries.first?.index ?? 0 }
    var lastIndex: Int { entries.last?.index ?? 0 }

    /// Families in the order their first model is listed; the rows are
    /// numbered in the order they are drawn.
    static func sections(_ rows: [ModelPickerPreparedOption]) -> [ModelPickerSection] {
        var next = 0
        return ModelPickerFamilyGroup.sections(rows, group: \.familyGroup).map { section in
            let entries = section.items.map { row -> Entry in
                defer { next += 1 }
                return Entry(index: next, row: row)
            }
            return ModelPickerSection(group: section.group, entries: entries)
        }
    }
}

/// Flat single-pass list items for `ScrollView > VStack > ForEach`, avoiding
/// nested `ForEach` sibling tuples that can leave rows blank inside AppKit's
/// scroll clip view on macOS 27.
enum ModelPickerListItem: Identifiable {
    case header(ModelPickerFamilyGroup)
    case row(ModelPickerSection.Entry, showDivider: Bool)

    var id: String {
        switch self {
        case .header(let group):
            return "header.\(group.rawValue)"
        case .row(let entry, _):
            return "row.\(entry.id)"
        }
    }

    /// The row of the model in use, where the list opens.
    static func inUse(_ items: [ModelPickerListItem]) -> String? {
        items.first { item in
            if case .row(let entry, _) = item { entry.row.selected } else { false }
        }?.id
    }

    static func flatten(
        _ sections: [ModelPickerSection],
        includeHeaders: Bool
    ) -> [ModelPickerListItem] {
        var items: [ModelPickerListItem] = []
        items.reserveCapacity(sections.reduce(0) { $0 + $1.entries.count + (includeHeaders ? 1 : 0) })
        for section in sections {
            if includeHeaders {
                items.append(.header(section.group))
            }
            for entry in section.entries {
                items.append(.row(entry, showDivider: entry.index != section.lastIndex))
            }
        }
        return items
    }
}

/// A family's heading in the model menu: its name in the app's smallest
/// capitals over a faint band, the same voice as the page's other section
/// labels.
private struct ModelFamilyHeader: View {
    static let height: CGFloat = 26

    let title: String
    let visible: Bool
    let motionEnabled: Bool

    var body: some View {
        Text(title.uppercased())
            .font(.system(size: 9.5, weight: .heavy, design: .monospaced))
            .tracking(letterSpacing(1.5))
            .foregroundStyle(Brand.typeTertiary)
            .lineLimit(1)
            .padding(.horizontal, ModelRowView.horizontalInset)
            .frame(maxWidth: .infinity, minHeight: Self.height, maxHeight: Self.height, alignment: .leading)
            .background(Brand.wash.opacity(0.025))
            .overlay(alignment: .bottom) {
                Rectangle()
                    .fill(Brand.separator)
                    .frame(height: Brand.hairline)
            }
            .opacity(visible ? 1 : 0)
            .animation(motionEnabled ? .smooth(duration: 0.16) : nil, value: visible)
            .accessibilityAddTraits(.isHeader)
            .accessibilityLabel(title)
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

    /// The optional faster drafter of the row's pack: its state and the two
    /// things the user can do about it.
    struct Drafter {
        let state: FasterDrafterState
        let rowID: String
        /// False while another pack transfer is running.
        let canStart: Bool
        let install: () -> Void
        let stop: () -> Void
    }

    /// What the memory line adds to a row's height.
    static let memoryLineHeight: CGFloat = 17

    let displayName: String
    let detail: String
    /// Under the description: the model runs partly from the SSD, or this
    /// Mac is too small for it and the row picks nothing.
    var memoryNote: ModelMemoryNote? = nil
    let isInstalled: Bool
    /// The folder is there and its pack has not been verified yet.
    var checking = false
    var isOnDisconnectedDrive = false
    /// The engine found a required file missing or the wrong size. The
    /// chip says so; the strip at the top of the menu repairs it.
    var needsRepair = false
    /// Optional human-readable reason shown on hover over the repair chip.
    var repairDetail: String? = nil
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
    /// Nil for the many packs with no optional drafter: the row is then
    /// exactly as tall as it always was.
    var drafter: Drafter? = nil

    @State private var hovering = false

    /// This Mac is too small for the model.
    private var refused: Bool { memoryNote?.runs == false }

    var body: some View {
        // The select button and, under it, the drafter line. The line is a
        // sibling, never part of the button's label: a button drawn inside
        // another button's label gets no clicks of its own.
        VStack(alignment: .leading, spacing: 0) {
            selectButton
            if let drafter {
                ModelRowDrafterLine(
                    state: drafter.state,
                    rowID: drafter.rowID,
                    canStart: drafter.canStart,
                    install: drafter.install,
                    stop: drafter.stop
                )
                .padding(.horizontal, Self.horizontalInset)
                .padding(.bottom, 10)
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
        // No haptic on hover: sweeping the pointer down the list fired one
        // per row, a buzz that carried no information.
        .onHover { hovering = $0 && !refused }
    }

    private var selectButton: some View {
        Group {
            if refused {
                rowLabel.accessibilityElement(children: .combine)
            } else {
                Button(action: action) { rowLabel }
                    .buttonStyle(.plain)
            }
        }
        .contextMenu {
            if canRemoveFromPicker {
                Button(tr("Remove from picker"), role: .destructive, action: removeAction)
            }
            if let removalAction {
                Button(tr("Remove downloaded files"), role: .destructive, action: removalAction)
            }
        }
        .padding(.horizontal, Self.horizontalInset)
        .padding(.top, 11)
        // The drafter line sits close under the description it belongs to.
        .padding(.bottom, drafter == nil ? 11 : 7)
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
    }

    private var rowLabel: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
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
                // The model is greyed out, never the line that says why.
                .opacity(refused ? 0.5 : 1)
                if let memoryNote {
                    Text(memoryNote.text)
                        .font(.caption2)
                        .foregroundStyle(Brand.typeSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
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

    /// What the accessory slot shows. The spinner comes first. Only the
    /// chosen row wears a check; the arrow says that a pick restarts the
    /// server. A row with a removable download leaves the slot empty, and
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
        } else if restartRequired, removalAction == nil, !refused {
            Image(systemName: "arrow.clockwise")
                .font(.system(size: 14, weight: .semibold))
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(Brand.typeTertiary)
        }
    }

    /// Status chip - hairline outline only, no fill. The previous
    /// filled treatment (tinted background + same-tint text) read as
    /// "kid's-sticker duotone" because two saturated layers of the
    /// same colour stacked with no neutral anchor. Outline-only lets
    /// the dark popover surface carry the contrast, the text
    /// supplies the colour, and the chip sits as a quiet pill
    /// instead of a stamped badge. Matches the size/weight
    /// vocabulary of the app-wide `PillBadge`.
    @ViewBuilder
    private var statusBadge: some View {
        // A pack with files to repair is neither "Installed" nor a plain
        // "HF" download: it is on disk and needs a few files back.
        let tint = checking ? Brand.typeSecondary : (isInstalled && !needsRepair ? Brand.accentChrome : Brand.warning)
        let label = checking
            ? tr("Checking")
            : needsRepair
            ? tr("Needs repair")
            : (isInstalled ? tr("Installed") : (isOnDisconnectedDrive ? tr("Not connected") : tr("HF")))
        Text(label)
            .font(.caption2.weight(.medium))
            .foregroundStyle(tint.opacity(0.9))
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(
                Capsule(style: .continuous)
                    .strokeBorder(tint.opacity(0.35), lineWidth: 0.5)
            )
            .help(needsRepair ? (repairDetail ?? tr("Model files need repair")) : "")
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

// MARK: - ModelManagerToggle
//
// The header's way into and out of manage mode: a pencil on the same
// hairline disc as the "Add a model" plus while the list is the normal one,
// a filled "Done" capsule while it is being managed.

struct ModelManagerToggle: View {
    let managing: Bool
    let motionEnabled: Bool
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            ZStack {
                if managing {
                    HStack(spacing: 4) {
                        Image(systemName: "checkmark")
                            .font(.system(size: 9, weight: .bold))
                        Text(tr("Done"))
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    }
                    .foregroundStyle(Brand.onAccent)
                    .padding(.horizontal, 10)
                    .frame(height: 26)
                    .background(Capsule(style: .continuous).fill(Brand.accentChrome))
                    .transition(.opacity.combined(with: .scale(scale: 0.9)))
                } else {
                    Image(systemName: "pencil")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(hovering ? Brand.typeBody : Brand.typeSecondary)
                        .frame(width: 26, height: 26)
                        .background(
                            Circle()
                                .fill(Brand.wash.opacity(hovering ? 0.08 : 0.04))
                                .overlay(Circle().stroke(Brand.separator, lineWidth: 0.5))
                        )
                        .transition(.opacity.combined(with: .scale(scale: 0.9)))
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .animation(motionEnabled ? .spring(response: 0.26, dampingFraction: 0.86) : nil, value: managing)
        .animation(motionEnabled ? .smooth(duration: 0.14) : nil, value: hovering)
        .help(managing ? tr("Done") : tr("Manage models"))
        .accessibilityLabel(managing ? tr("Done") : tr("Manage models"))
    }
}

// MARK: - HiddenModelsHint
//
// The quiet pill under the normal list when some models are hidden: a
// struck eye and the count, in the tertiary tone on a hairline capsule. It
// is a button, and opens manage mode.

struct HiddenModelsHint: View {
    let count: Int
    let motionEnabled: Bool
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: "eye.slash")
                    .font(.system(size: 9, weight: .semibold))
                Text(tr("%lld hidden", count))
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .tracking(letterSpacing(0.4))
            }
            .foregroundStyle(hovering ? Brand.typeSecondary : Brand.typeTertiary)
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(
                Capsule(style: .continuous)
                    .fill(Brand.wash.opacity(hovering ? 0.07 : 0.04))
                    .overlay(Capsule(style: .continuous).strokeBorder(Brand.separator, lineWidth: 0.5))
            )
            .contentShape(Capsule(style: .continuous))
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .animation(motionEnabled ? .smooth(duration: 0.14) : nil, value: hovering)
        .help(tr("Show hidden models"))
        .accessibilityHint(tr("Show hidden models"))
    }
}

// MARK: - ModelManagerRowView
//
// One row of manage mode. It never switches models: a row here is arranged,
// not picked. Left to right: the grip (the whole row drags), the name over
// the same status chip the normal list shows, then the controls on one fixed
// grid so every eye and every trash share an axis down the list: up, down,
// hide or show, delete. The chip sits under the name, not beside it, so a
// long name keeps the width the controls leave it.
//
// A hidden row keeps its name at half strength under the "Hidden" heading
// and carries a struck eye, which shows it again. The model in use wears the
// selection check; its eye and its trash are disabled and say why.

struct ModelManagerRowView: View {
    static let height: CGFloat = 54
    /// Side of one control in the trailing grid.
    static let controlSide: CGFloat = 24

    /// What the row's delete control does.
    enum Removal {
        /// Nothing to delete: a catalog model that is not downloaded.
        case none
        /// Downloaded files: asks first, then frees the disk space.
        case download(() -> Void)
        /// A model the user added that has no files here: asks first, then
        /// takes it out of the picker.
        case pickerEntry(() -> Void)
        /// The model in use. Its files stay until another model is in use.
        case protectedInUse
    }

    let displayName: String
    let isInstalled: Bool
    var isOnDisconnectedDrive = false
    /// The model the app is set to run: never hidden, never deleted here.
    let inUse: Bool
    /// Out of the normal list right now.
    let hidden: Bool
    /// Named in `hidden_models`. Differs from `hidden` only for the model
    /// in use, which stays listed in spite of a stored entry.
    let flaggedHidden: Bool
    let canMoveUp: Bool
    let canMoveDown: Bool
    let removal: Removal
    let removing: Bool
    /// A dragged row is held over this one.
    var dropTargeted = false
    let disabled: Bool
    let motionEnabled: Bool
    let moveUp: () -> Void
    let moveDown: () -> Void
    let toggleHidden: () -> Void

    @State private var hovering = false

    var body: some View {
        HStack(alignment: .center, spacing: 8) {
            Image(systemName: "line.3.horizontal")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(Brand.typeTertiary)
                .opacity(hidden ? 0 : (hovering ? 1 : 0.55))
                .frame(width: 14)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .center, spacing: 7) {
                    Text(displayName)
                        .font(.system(size: 13, weight: .semibold, design: .rounded))
                        .foregroundStyle(inUse ? Brand.typeHi : Brand.typeBody)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(displayName)
                    if inUse {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 12, weight: .semibold))
                            .symbolRenderingMode(.monochrome)
                            .foregroundStyle(Brand.accentChrome)
                            .help(tr("The model in use always stays in the list."))
                            .accessibilityLabel(tr("The model in use always stays in the list."))
                    }
                }
                statusBadge
            }
            .opacity(hidden ? 0.5 : 1)
            Spacer(minLength: 6)
            controls
        }
        .padding(.horizontal, ModelRowView.horizontalInset)
        .frame(height: Self.height)
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(Rectangle())
        .background {
            ZStack {
                if hovering {
                    Brand.wash.opacity(0.04)
                }
                if dropTargeted {
                    Brand.accentChrome.opacity(0.14)
                }
            }
        }
        .overlay {
            if dropTargeted {
                Rectangle()
                    .strokeBorder(Brand.accentChrome.opacity(0.7), lineWidth: 1)
            }
        }
        .onHover { hovering = $0 }
        .animation(motionEnabled ? .smooth(duration: 0.14) : nil, value: hovering)
        .animation(motionEnabled ? .smooth(duration: 0.14) : nil, value: dropTargeted)
        .animation(motionEnabled ? .smooth(duration: 0.18) : nil, value: hidden)
    }

    @ViewBuilder
    private var controls: some View {
        HStack(spacing: 2) {
            if !hidden {
                ModelManagerIconButton(
                    systemImage: "chevron.up",
                    label: tr("Move %@ up", displayName),
                    disabled: disabled || !canMoveUp,
                    action: moveUp
                )
                ModelManagerIconButton(
                    systemImage: "chevron.down",
                    label: tr("Move %@ down", displayName),
                    disabled: disabled || !canMoveDown,
                    action: moveDown
                )
            }
            visibilityControl
            removalControl
        }
    }

    @ViewBuilder
    private var visibilityControl: some View {
        if flaggedHidden {
            ModelManagerIconButton(
                systemImage: "eye.slash",
                label: tr("Show %@ in the list", displayName),
                disabled: disabled,
                action: toggleHidden
            )
        } else if inUse {
            ModelManagerIconButton(
                systemImage: "eye",
                label: tr("The model in use always stays in the list."),
                disabled: true,
                action: {}
            )
        } else {
            ModelManagerIconButton(
                systemImage: "eye",
                label: tr("Hide %@ from the list", displayName),
                disabled: disabled,
                action: toggleHidden
            )
        }
    }

    @ViewBuilder
    private var removalControl: some View {
        if removing {
            ProgressView()
                .controlSize(.small)
                .scaleEffect(0.7)
                .tint(Brand.typeBody)
                .frame(width: Self.controlSide, height: Self.controlSide)
        } else {
            switch removal {
            case .none:
                // An empty slot, so the eyes of every row stay on one axis.
                Color.clear
                    .frame(width: Self.controlSide, height: Self.controlSide)
                    .accessibilityHidden(true)
            case .download(let action):
                ModelManagerIconButton(
                    systemImage: "trash",
                    tint: Brand.danger,
                    label: tr("Remove the %@ download", displayName),
                    help: tr("Remove downloaded files"),
                    disabled: disabled,
                    action: action
                )
            case .pickerEntry(let action):
                ModelManagerIconButton(
                    systemImage: "minus.circle",
                    label: tr("Remove from picker"),
                    disabled: disabled,
                    action: action
                )
            case .protectedInUse:
                ModelManagerIconButton(
                    systemImage: "trash",
                    label: tr("Switch to another model before removing this download."),
                    disabled: true,
                    action: {}
                )
            }
        }
    }

    /// The normal list's status chip, unchanged.
    @ViewBuilder
    private var statusBadge: some View {
        let tint = isInstalled ? Brand.accentChrome : Brand.warning
        let label = isInstalled ? tr("Installed") : (isOnDisconnectedDrive ? tr("Not connected") : tr("HF"))
        Text(label)
            .font(.caption2.weight(.medium))
            .foregroundStyle(tint.opacity(0.9))
            .lineLimit(1)
            .fixedSize()
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(
                Capsule(style: .continuous)
                    .strokeBorder(tint.opacity(0.35), lineWidth: 0.5)
            )
    }
}

/// One control of a manage-mode row: a 24 pt glyph button with a hover
/// wash. Disabled it stays in place, dimmed, and its help still says why.
private struct ModelManagerIconButton: View {
    let systemImage: String
    var tint: Color = Brand.typeSecondary
    /// Read by VoiceOver, and shown as the tooltip unless `help` is set.
    let label: String
    var help: String? = nil
    var disabled: Bool = false
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: 11, weight: .semibold))
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(tint)
                .frame(width: ModelManagerRowView.controlSide, height: ModelManagerRowView.controlSide)
                .background(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(Brand.wash.opacity(hovering && !disabled ? 0.08 : 0))
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .opacity(disabled ? 0.3 : 1)
        .onHover { hovering = $0 }
        .help(help ?? label)
        .accessibilityLabel(label)
    }
}

/// Drag and drop for a listed manage-mode row: the row drags by its id and
/// accepts another listed row's id, which then takes this row's place. The
/// id arrives with the drop itself, so nothing is moved for a drag that was
/// abandoned or that came from somewhere else.
private struct ModelManagerRowDrag: ViewModifier {
    let rowID: String
    let displayName: String
    let enabled: Bool
    @Binding var dropTargetID: String?
    let drop: (String) -> Bool

    func body(content: Content) -> some View {
        if enabled {
            content
                .draggable(rowID) {
                    Text(displayName)
                        .font(.system(size: 13, weight: .semibold, design: .rounded))
                        .foregroundStyle(Brand.typeHi)
                        .lineLimit(1)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .fill(Brand.raisedSurface)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .strokeBorder(Brand.separatorStrong, lineWidth: 0.75)
                                )
                        )
                }
                .dropDestination(for: String.self) { items, _ in
                    dropTargetID = nil
                    guard let dragged = items.first else { return false }
                    return drop(dragged)
                } isTargeted: { targeted in
                    if targeted {
                        dropTargetID = rowID
                    } else if dropTargetID == rowID {
                        dropTargetID = nil
                    }
                }
        } else {
            content
        }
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
        // Nothing is wrong and nothing is known yet: a neutral question.
        case .unverified:
            return ("questionmark.circle.fill", Brand.typeSecondary)
        // MTP unavailable is informational (the model still runs, AR),
        // so it wears the warning treatment, never the blocked one.
        case .noMTP:
            return ("info.circle.fill", Brand.warning)
        case .tooLarge:
            return ("memorychip", Brand.danger)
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
