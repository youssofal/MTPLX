import Foundation
import Combine
#if canImport(AppKit)
import AppKit
#endif

// MARK: - ForgeOrchestrator
//
// `@MainActor ObservableObject` that owns the pure `ForgeFeatureState`
// value plus every live signal the wizard surfaces (probe / download
// / convert / calibrate / verify / brand / publish progress). Views
// read everything off this single object so SwiftUI invalidation is
// scoped per @Published property, not the whole state tree.
//
// Mirrors the shape of `OnboardingOrchestrator` deliberately -
// service tasks are stored on the orchestrator so `cancelAll()` can
// TERM the subprocesses on view-disappear, and the wizard's stage
// views can be stateless ("read these published properties; never
// own Tasks").
//
// Lives in `MTPLXAppCore` so the orchestrator can be unit-tested
// without the SwiftUI host.

@MainActor
public final class ForgeOrchestrator: ObservableObject {
    // MARK: Published surface

    @Published public private(set) var state: ForgeFeatureState

    // Service-driven signals (one @Published per "section" of the
    // wizard; SwiftUI invalidates only the views that bind them).
    @Published public private(set) var isProbing: Bool
    @Published public private(set) var probeFailure: String?

    @Published public private(set) var convertPhases: [ForgePhase: ForgePhaseProgress]
    @Published public private(set) var downloadProgress: ForgeDownloadProgress?
    @Published public private(set) var verifyRows: [Int: ForgeVerifyRow]
    @Published public private(set) var brandedRuntimeMetadata: MTPLXRuntimeMetadata?
    @Published public private(set) var completedLocalPath: String?
    @Published public private(set) var buildOutcome: ForgeBuildOutcome?
    @Published public private(set) var buildRunDir: String?
    @Published public private(set) var buildFailure: String?
    @Published public private(set) var buildPhase: ForgePhase?
    @Published public private(set) var isBuilding: Bool
    @Published public private(set) var backendUnavailable: Bool

    @Published public private(set) var publishProgress: ForgePhaseProgress?
    @Published public private(set) var publishFailure: String?
    @Published public private(set) var isPublishing: Bool

    /// Orphan run dirs discovered on app launch. The Forge tab
    /// shows a Resume / Discard banner when this is non-empty.
    @Published public private(set) var orphanRuns: [ForgeOrphanRun] = []

    /// What the last canceled build left on disk, for the note on the Plan
    /// stage. Nil until a build is canceled, and once the next one starts.
    @Published public private(set) var canceledBuildLeftover: ForgeCanceledLeftover?

    // MARK: Init

    public init(
        hardwareInspector: HardwareInspector = HardwareInspector(),
        huggingFaceProbe: HuggingFaceProbe = HuggingFaceProbe(),
        forgeBuilder: ForgeBuilder = ForgeBuilder(),
        hfPublisher: HFPublisher = HFPublisher(),
        hfTokenStore: HFTokenStore = HFTokenStore(),
        feasibility: ModelFeasibility = ModelFeasibility(),
        initialState: ForgeFeatureState = ForgeFeatureState()
    ) {
        self.hardwareInspector = hardwareInspector
        self.huggingFaceProbe = huggingFaceProbe
        self.forgeBuilder = forgeBuilder
        self.hfPublisher = hfPublisher
        self.hfTokenStore = hfTokenStore
        self.feasibility = feasibility
        self.state = initialState
        self.isProbing = false
        self.convertPhases = [:]
        self.verifyRows = [:]
        self.buildOutcome = nil
        self.buildRunDir = nil
        self.isBuilding = false
        self.backendUnavailable = false
        self.isPublishing = false
    }

    // MARK: Services (Sendable values, injectable for tests)

    private let hardwareInspector: HardwareInspector
    private let huggingFaceProbe: HuggingFaceProbe
    private let forgeBuilder: ForgeBuilder
    private let hfPublisher: HFPublisher
    private let hfTokenStore: HFTokenStore
    private let feasibility: ModelFeasibility
    private var modelLibrary: ModelLibrary = .default

    // MARK: Task handles (cancel surface)

    private var hardwareTask: Task<Void, Never>?
    private var probeTask: Task<Void, Never>?
    private var buildTask: Task<Void, Never>?
    private var publishTask: Task<Void, Never>?
    /// Where the current build writes its model (`ForgeBuilder.outputFolder`).
    private var buildOutputFolder: URL?
    /// True from build launch until `onWorkerExit` confirms the subprocess is gone.
    private var buildWorkerRunning = false

    // MARK: - Step + sub-mode navigation

    public func goNext() { state.goNext() }
    public func goBack() { state.goBack() }
    public func continueAfterVerify() {
        guard completedLocalPath != nil, !isBuilding, state.hasSpeedWinningVerification else { return }
        state.step = .brand
    }
    public func resetWizard() {
        cancelAll()
        state.resetWizard()
        convertPhases = [:]
        downloadProgress = nil
        verifyRows = [:]
        brandedRuntimeMetadata = nil
        completedLocalPath = nil
        buildOutcome = nil
        buildRunDir = nil
        buildFailure = nil
        buildPhase = nil
        probeFailure = nil
        publishProgress = nil
        publishFailure = nil
        canceledBuildLeftover = nil
        buildWorkerRunning = false
    }

    public func selectSubMode(_ mode: ForgeSubMode) {
        state.selectSubMode(mode)
    }

    // MARK: - Source step

    public func setSourceRepo(_ input: String) {
        state.setSourceRepo(input)
        probeFailure = nil
    }

    public func probeSource() {
        guard let repo = state.resolvedRepoID, !isProbing else { return }
        isProbing = true
        probeFailure = nil
        let probe = huggingFaceProbe
        probeTask?.cancel()
        probeTask = Task { [weak self] in
            let result = await probe.forgeProbe(repo: repo)
            await MainActor.run {
                guard let self else { return }
                self.state.recordProbe(result)
                if result.verdict == .probeFailed {
                    self.probeFailure = result.diagnostic ?? result.message
                }
                self.isProbing = false
            }
        }
    }

    // MARK: - Hardware (read on demand for Plan stage feasibility)

    public func detectHardwareIfNeeded() {
        guard state.hardware == nil else { return }
        let inspector = hardwareInspector
        hardwareTask?.cancel()
        hardwareTask = Task { [weak self] in
            let result = await inspector.detect()
            await MainActor.run {
                self?.state.hardware = result
            }
        }
    }

    public func evaluateFeasibility(
        modelLibrary: ModelLibrary? = nil
    ) -> ModelFeasibilityVerdict? {
        guard let probe = state.sourceProbe, probe.verdict == .forgeable else { return nil }
        let hw = state.hardware
        let chipTier = hw?.tier ?? .unknown
        let ramGiB = hw?.unifiedMemoryGiB ?? 0
        let diskFreeGiB = freeDiskGiB(modelLibrary: modelLibrary)
        // Use the probe's estimates if available, otherwise fall
        // back to a generous default that won't false-positive on
        // small models.
        let sizeBytes = probe.estimatedSizeBytes ?? 0
        let peakGiB = probe.estimatedPeakGiB ?? 0
        let modelOption = MTPLXModelOption(
            id: "forge-feasibility-stub",
            displayName: probe.hfRepo,
            shortName: probe.hfRepo,
            detail: "",
            hfModelID: probe.hfRepo,
            localCandidates: [],
            aliases: [],
            sizeBytes: sizeBytes,
            peakMemoryGiB: peakGiB,
            recommendedFor: []
        )
        return feasibility.evaluate(
            model: modelOption,
            chipTier: chipTier,
            ramGiB: ramGiB,
            diskFreeGiB: diskFreeGiB
        )
    }

    public func freeDiskGiB(modelLibrary: ModelLibrary? = nil) -> Double {
        let library = modelLibrary ?? self.modelLibrary
        return ModelStoreVolume.freeGiB(forStore: library.primaryDirectory)
    }

    // MARK: - Plan step

    public func updateRecipe(_ recipe: ForgeRecipe) {
        state.updateRecipe(recipe)
    }

    public func acknowledgeDegradedMTP() {
        state.acknowledgeDegradedMTP()
    }

    // MARK: - Build (drives convert + calibrate + verify + brand)

    public func startBuild(
        modelLibrary: ModelLibrary? = nil,
        existingConvertedPath: String? = nil
    ) {
        guard !isBuilding else { return }
        guard let probe = state.sourceProbe, probe.verdict == .forgeable else { return }
        guard !(state.recipe.degradesMtp && !state.hasAcknowledgedDegradedMTP) else { return }
        if let modelLibrary {
            self.modelLibrary = modelLibrary
        }
        let reusingExisting = existingConvertedPath.map { !$0.isEmpty } ?? false
        // The one place every build passes: a recipe kept from another
        // source, or restored from an older session, is moved onto a format
        // this source's engine kernels serve.
        let offered = ForgeRecipe.bodyFormats(forSource: probe.hfRepo, modelType: probe.modelType)
        let recipe = state.recipe.constrained(
            to: offered,
            sourceFormat: probe.sourceFormat,
            sourceRepo: probe.hfRepo,
            modelType: probe.modelType
        )
        if recipe != state.recipe {
            state.updateRecipe(recipe)
        }

        // Reset per-build live signals before launching.
        convertPhases = [:]
        downloadProgress = nil
        verifyRows = [:]
        brandedRuntimeMetadata = nil
        completedLocalPath = nil
        buildOutcome = nil
        buildRunDir = nil
        buildFailure = nil
        buildPhase = reusingExisting ? .verify : nil
        backendUnavailable = false
        canceledBuildLeftover = nil
        isBuilding = true

        // Auto-advance the wizard to the convert step for fresh builds, or stay
        // on verify when retrying verification of an existing converted folder.
        if reusingExisting {
            state.step = .verify
        } else if state.step == .plan {
            state.goNext()
        }

        let runID = "mtplx-forge-" + UUID().uuidString.lowercased().prefix(8)
        let outputDir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("mtplx-forge", isDirectory: true)
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

        let brandedName = ForgeBrandInfo.resolvedBrandedName(
            userName: state.brand.brandedName,
            fallbackSourceRepo: probe.hfRepo
        )
        if state.brand.brandedName != brandedName {
            state.brand.brandedName = brandedName
        }

        let request = ForgeBuilder.BuildRequest(
            sourceRepo: probe.hfRepo,
            recipe: state.recipe,
            brandedName: brandedName,
            outputDir: outputDir.path,
            runID: String(runID),
            // Pinned fans only where they can be pinned. On a Mac without
            // fans, or one with no fan helper installed, `--max` made the
            // engine refuse the model after the whole conversion had run.
            maxFans: ForgeBuilder.canPinFans(),
            allowDegradedMtp: state.recipe.degradesMtp,
            modelDirectory: self.modelLibrary.primaryDirectory.path,
            existingConvertedPath: reusingExisting ? existingConvertedPath : nil
        )

        let builder = forgeBuilder
        let outputFolder = ForgeBuilder.outputFolder(for: request)
        buildOutputFolder = outputFolder
        buildWorkerRunning = true
        let workerExited: @Sendable () -> Void = { [weak self] in
            Task { @MainActor [weak self] in
                self?.weighCanceledLeftoverAgain(in: outputFolder)
            }
        }
        buildTask?.cancel()
        buildTask = Task { [weak self] in
            for await event in builder.stream(request, onWorkerExit: workerExited) {
                if Task.isCancelled { break }
                await MainActor.run {
                    self?.handleBuildEvent(event)
                }
            }
        }
    }

    /// Re-verifies the already-converted model directory from the failed
    /// verification outcome without reconverting weights or creating a sibling
    /// directory. Falls back to a fresh build only if no converted directory
    /// exists on disk.
    public func retryVerify(modelLibrary: ModelLibrary? = nil) {
        if let converted = buildOutcome?.convertedPath,
           !converted.isEmpty,
           FileManager.default.fileExists(atPath: converted)
        {
            startBuild(modelLibrary: modelLibrary, existingConvertedPath: converted)
        } else {
            startBuild(modelLibrary: modelLibrary)
        }
    }

    /// Actual allocated size on disk for a single local model directory (regular
    /// files inside `path` only, never summing unrelated sibling or cache folders).
    public nonisolated static func directoryAllocatedBytes(
        at path: String,
        fileManager: FileManager = .default
    ) -> Int64 {
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded, isDirectory: true)
        var isDir: ObjCBool = false
        guard fileManager.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else {
            return 0
        }
        guard let enumerator = fileManager.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .totalFileAllocatedSizeKey, .fileAllocatedSizeKey, .fileSizeKey],
            options: []
        ) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(
                forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .totalFileAllocatedSizeKey, .fileAllocatedSizeKey, .fileSizeKey]
            ) else { continue }
            if values.isSymbolicLink == true { continue }
            if values.isRegularFile == true {
                let bytes = values.totalFileAllocatedSize ?? values.fileAllocatedSize ?? values.fileSize ?? 0
                total += Int64(max(0, bytes))
            }
        }
        return total
    }

    public func cancelBuild() {
        let workerStillRunning = buildWorkerRunning
        // Capture the leftover note BEFORE cancelling `buildTask` so a fast
        // worker exit cannot beat this assignment and drop its post-exit weigh.
        // Cancel used to drop back to the recipe and say nothing, with
        // gigabytes still in the model folder.
        if let buildOutputFolder {
            canceledBuildLeftover = ForgeCanceledLeftover.after(
                download: downloadProgress,
                source: state.sourceProbe?.hfRepo,
                modelFolder: modelLibrary.primaryDirectory.path,
                outputFolder: buildOutputFolder,
                isFinalizing: workerStillRunning
            )
        }
        buildTask?.cancel()
        buildTask = nil
        isBuilding = false
        // The unfinished run is listed, with its Discard, without waiting
        // for the tab to be opened again.
        scanForOrphanRuns()
        // Roll wizard back to the Plan step so the user can adjust
        // recipe + retry; partial files in the run dir survive for
        // an opportunistic resume in the future.
        if [ForgeStep.convert, .calibrate, .verify].contains(state.step) {
            state.step = .plan
        }
    }

    /// The canceled worker wrote until it exited, so the note's size is
    /// read again once it is gone. A later build's note is left alone.
    private func weighCanceledLeftoverAgain(in outputFolder: URL) {
        if buildOutputFolder?.path == outputFolder.path {
            buildWorkerRunning = false
        }
        guard let leftover = canceledBuildLeftover, leftover.outputFolder == outputFolder.path else { return }
        canceledBuildLeftover = leftover.weighedAgain()
    }

    private func handleBuildEvent(_ event: ForgeEvent) {
        switch event {
        case .started(_, _, let destination):
            buildRunDir = destination

        case .downloadProgress(let progress):
            downloadProgress = progress
            buildPhase = .download

        case .phaseProgress(let progress):
            convertPhases[progress.phase] = progress
            buildPhase = progress.phase
            // Auto-advance the wizard step to keep the UI honest
            // about which phase is on-screen.
            switch progress.phase {
            case .download:
                break // handled by downloadProgress
            case .convert:
                if state.step != .calibrate && state.step != .verify {
                    state.step = .convert
                }
            case .calibrate:
                if state.step != .verify {
                    state.step = .calibrate
                }
            case .verify:
                state.step = .verify
            case .brand, .publish:
                break
            }

        case .verifyRowLanded(let row):
            verifyRows[row.depth] = row
            if state.step != .verify { state.step = .verify }

        case .buildOutcome(let outcome):
            buildOutcome = outcome
            for row in outcome.verifyRows {
                verifyRows[row.depth] = row
            }
            if !outcome.isSpeedWin {
                buildFailure = outcome.message
            }
            state.step = .verify

        case .brandStaged(let brandedName, let runtimeMetadataData):
            // Carry the staged metadata so the Brand stage can show
            // the preview card with the actual published shape.
            if let json = try? JSONSerialization.jsonObject(with: runtimeMetadataData) as? [String: Any] {
                brandedRuntimeMetadata = MTPLXRuntimeMetadata.parse(json)
            }
            // Don't overwrite a user-chosen branded name if they
            // edited it on BrandStage; the backend's name is the
            // fallback shape (`<source>-MTPLX-<role>`).
            let userBranded = state.brand.brandedName.trimmingCharacters(in: .whitespacesAndNewlines)
            if userBranded.isEmpty {
                state.brand.brandedName = brandedName
            }

        case .completed(let localPath, let runtimeMetadataData):
            completedLocalPath = localPath
            if let json = try? JSONSerialization.jsonObject(with: runtimeMetadataData) as? [String: Any] {
                brandedRuntimeMetadata = MTPLXRuntimeMetadata.parse(json)
            }
            // Surface verification numbers to the state so BrandStage
            // can render the verification footer + so the Registered
            // celebration card can summarise the multiplier.
            if let json = try? JSONSerialization.jsonObject(with: runtimeMetadataData) as? [String: Any],
               let v = Self.extractForgeVerification(from: json)
            {
                state.recordVerification(v)
            }
            isBuilding = false
            buildPhase = nil
            buildWorkerRunning = false

        case .speedGateFailed(let outcome, let stderrTail):
            buildOutcome = outcome
            for row in outcome.verifyRows {
                verifyRows[row.depth] = row
            }
            completedLocalPath = nil
            brandedRuntimeMetadata = nil
            buildFailure = outcome.message.isEmpty
                ? (stderrTail.isEmpty ? tr("MTP did not accelerate this model.") : stderrTail)
                : outcome.message
            buildPhase = .verify
            isBuilding = false
            buildWorkerRunning = false
            state.step = .verify

        case .failed(let code, let phase, let stderrTail):
            var details = ["Stage \(phase?.rawValue ?? "unknown") · exit code \(code.map { String($0) } ?? "unknown")"]
            if phase == .verify { state.step = .verify }
            if let folder = buildRunDir {
                let log = URL(fileURLWithPath: folder).appendingPathComponent("family-serve.log")
                if phase == .verify, let file = try? FileHandle(forReadingFrom: log) {
                    defer { try? file.close() }
                    let end = (try? file.seekToEnd()) ?? 0
                    try? file.seek(toOffset: end > 65536 ? end - 65536 : 0)
                    let text = String(decoding: (try? file.read(upToCount: 65536)) ?? Data(), as: UTF8.self)
                    if let cause = text.split(separator: "\n").last(where: {
                        $0.contains("Error:") || $0.contains("trust-remote-code-required")
                    }) {
                        details.append(String(cause.prefix(600)))
                    }
                    details.append(log.path)
                } else {
                    details.append(folder)
                }
            }
            if !stderrTail.isEmpty { details.append(String(stderrTail.suffix(1200))) }
            let reason = details.joined(separator: "\n")
            if reason.contains("trust-remote-code-required") {
                details.append("Check native architecture support and provide a compatible tokenizer.json.")
            } else if reason.contains("parameters not in model") {
                details.append("Check the checkpoint layout and PLE shard conversion against the loader.")
            } else {
                details.append("Check the startup log and model compatibility with this MTPLX version.")
            }
            buildFailure = details.joined(separator: "\n")
            buildPhase = phase
            isBuilding = false
            buildWorkerRunning = false

        case .cancelled:
            isBuilding = false
            buildWorkerRunning = false

        case .backendNotAvailable:
            backendUnavailable = true
            buildFailure = tr("Forge is not available in the installed MTPLX. Install or update MTPLX to use it.")
            isBuilding = false
            buildWorkerRunning = false
        }
    }

    /// Extracts a ForgeVerification view from the staged
    /// `runtime_metadata`. The Python agent writes the verification
    /// numbers into the existing `speed_evidence` block (per the
    /// contract - it has a home in the spine, not in the new
    /// `forge_provenance`). We're tolerant of missing fields.
    private static func extractForgeVerification(from runtimeMeta: [String: Any]) -> ForgeVerification? {
        ForgeVerification.fromRuntimeMetadata(runtimeMeta)
    }

    // MARK: - Brand + Registered transitions

    public func updateBrand(_ info: ForgeBrandInfo) {
        state.updateBrand(info)
    }

    public func confirmBrandAndContinue() {
        guard state.hasSpeedWinningVerification else { return }
        state.step = .registered
    }

    // MARK: - Publish

    public func updatePublishOptions(_ options: ForgePublishOptions) {
        state.updatePublish(options)
    }

    public func openPublishStage() {
        guard state.hasSpeedWinningVerification else {
            publishFailure = tr("Forge only publishes models that proved an MTP speed win on this Mac.")
            return
        }
        guard let path = completedLocalPath, !path.isEmpty else {
            publishFailure = tr("No completed forge to publish.")
            return
        }
        publishFailure = nil
        state.step = .publishing
    }

    /// Seed the wizard from an existing local entry (used by the
    /// My Models browser's "Publish to HF" action) and jump straight
    /// into the publish form. Idempotent - repeated invocations are
    /// safe because resetWizard cancels any in-flight tasks. Existing
    /// local models must hydrate verification from mtplx_runtime.json;
    /// otherwise the publish screen would render D0 / 1.00x and reject
    /// an artifact that the My Models card already proved is accelerated.
    public func startPublishForExistingForge(brandedName: String, localPath: String) {
        resetWizard()
        state.brand.brandedName = brandedName.trimmingCharacters(in: .whitespacesAndNewlines)
        completedLocalPath = localPath
        hydrateExistingForgeMetadata(localPath: localPath)
        state.step = .publishing
        selectSubMode(.create)
        if state.hasSpeedWinningVerification {
            publishFailure = nil
        } else {
            publishFailure = tr("Forge only publishes models that proved an MTP speed win on this Mac.")
        }
    }

    private func hydrateExistingForgeMetadata(localPath: String) {
        let runtimePath = URL(fileURLWithPath: localPath)
            .appendingPathComponent("mtplx_runtime.json")
            .path
        guard let metadata = MTPLXRuntimeMetadata.read(at: runtimePath) else { return }
        brandedRuntimeMetadata = metadata
        if let verification = Self.extractForgeVerification(from: metadata.rawJSON) {
            state.recordVerification(verification)
        }
        if let provenance = metadata.forgeProvenance {
            state.sourceProbe = ForgeSourceProbe(
                verdict: .forgeable,
                hfRepo: provenance.sourceRepo,
                sourceFormat: provenance.sourceFormat,
                hasMtpWeights: true,
                message: tr("Loaded from local Forge metadata.")
            )
            state.recipe = provenance.forgeRecipe
        }
    }

    public func startPublish() {
        guard state.hasSpeedWinningVerification else {
            publishFailure = tr("Forge only publishes models that proved an MTP speed win on this Mac.")
            return
        }
        guard let path = completedLocalPath, !path.isEmpty else {
            publishFailure = tr("No completed forge to publish.")
            return
        }
        let trimmedRepo = state.publish.repoName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedRepo.isEmpty else {
            publishFailure = tr("Repository name (owner/name) is required.")
            return
        }
        guard let token = hfTokenStore.load(), !token.isEmpty else {
            publishFailure = tr("Hugging Face token missing. Paste a write token to publish.")
            return
        }
        isPublishing = true
        publishProgress = nil
        publishFailure = nil
        state.step = .publishing

        let runID = "mtplx-forge-publish-" + UUID().uuidString.lowercased().prefix(8)
        let outputDir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("mtplx-forge-publish", isDirectory: true)
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

        let request = HFPublisher.PublishRequest(
            localPath: path,
            repo: trimmedRepo,
            visibility: state.publish.visibility,
            licenseSpdx: state.publish.licenseSPDX,
            readmeBody: state.publish.readmeBody.isEmpty ? nil : state.publish.readmeBody,
            outputDir: outputDir.path,
            runID: String(runID)
        )

        let publisher = hfPublisher
        publishTask?.cancel()
        publishTask = Task { [weak self] in
            for await event in publisher.stream(request, token: token) {
                if Task.isCancelled { break }
                await MainActor.run {
                    self?.handlePublishEvent(event)
                }
            }
        }
    }

    private func handlePublishEvent(_ event: HFPublishEvent) {
        switch event {
        case .started:
            publishProgress = ForgePhaseProgress(phase: .publish, progress: 0, label: tr("uploading"))
        case .progress(let bytes, let total, let mbps):
            let fraction: Double
            if let total, total > 0 {
                fraction = min(1, Double(bytes) / Double(total))
            } else {
                fraction = 0
            }
            publishProgress = ForgePhaseProgress(
                phase: .publish,
                progress: fraction,
                label: mbps > 0 ? String(format: "%.1f MB/s", mbps) : "uploading"
            )
        case .repoCreated:
            // Surface in the progress label so the user knows the
            // server-side creation worked even before the first byte
            // of the upload completes.
            if var current = publishProgress {
                current.label = tr("repo created, uploading")
                publishProgress = current
            }
        case .completed(_, _):
            publishProgress = ForgePhaseProgress(phase: .publish, progress: 1, label: tr("uploaded"), finished: true)
            isPublishing = false
        case .failed(_, let stderrTail):
            publishFailure = stderrTail.isEmpty ? tr("Publish failed.") : stderrTail
            isPublishing = false
        case .cancelled:
            isPublishing = false
        case .backendNotAvailable:
            backendUnavailable = true
            publishFailure = tr("Forge is not available in the installed MTPLX. Install or update MTPLX to publish.")
            isPublishing = false
        }
    }

    public var savedHFToken: String? {
        hfTokenStore.load()
    }

    public func saveHFToken(_ token: String) -> Bool {
        hfTokenStore.save(token)
    }

    public func deleteHFToken() {
        hfTokenStore.delete()
    }

    public func cancelPublish() {
        publishTask?.cancel()
        publishTask = nil
        isPublishing = false
        if state.step == .publishing { state.step = .registered }
    }

    // MARK: - Backend availability

    public func checkBackendAvailability() async {
        let available = await forgeBuilder.backendAvailable()
        await MainActor.run {
            self.backendUnavailable = !available
        }
    }

    // MARK: - Orphan-run detection (resilience step 20)

    /// Scans the canonical forge tmp roots for run dirs that lack a
    /// final `forge.json` - i.e. builds the user (or a crash) abandoned
    /// mid-way. Populates `orphanRuns` so the Forge tab can show a
    /// Resume / Discard banner.
    public func scanForOrphanRuns() {
        let roots = [
            URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("mtplx-forge", isDirectory: true),
            URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("mtplx-forge-publish", isDirectory: true)
        ]
        let fm = FileManager.default
        var found: [ForgeOrphanRun] = []
        for root in roots {
            guard let entries = try? fm.contentsOfDirectory(atPath: root.path) else { continue }
            for name in entries {
                let runDir = root.appendingPathComponent(name, isDirectory: true)
                var isDir: ObjCBool = false
                guard fm.fileExists(atPath: runDir.path, isDirectory: &isDir), isDir.boolValue else { continue }
                let final = runDir.appendingPathComponent("forge.json").path
                if fm.fileExists(atPath: final) { continue }
                let attrs = try? fm.attributesOfItem(atPath: runDir.path)
                let modified = attrs?[.modificationDate] as? Date ?? .distantPast
                let last = ForgeOrphanRun.lastWrittenPhase(in: runDir)
                found.append(ForgeOrphanRun(
                    runID: name,
                    runDir: runDir.path,
                    lastModified: modified,
                    lastWrittenPhase: last
                ))
            }
        }
        // Most-recent first so the Resume banner names the latest one.
        orphanRuns = found.sorted { $0.lastModified > $1.lastModified }
    }

    /// Hard-discards every orphan run dir (recursive delete). Called
    /// when the user picks "Discard all" on the resume banner.
    public func discardOrphanRuns() {
        let fm = FileManager.default
        for run in orphanRuns {
            try? fm.removeItem(atPath: run.runDir)
        }
        orphanRuns = []
    }

    /// Hard-discards a single orphan run dir. The banner's expanded
    /// list calls this per-row so the user can clean up the noise
    /// without losing the rest.
    public func discardOrphanRun(_ run: ForgeOrphanRun) {
        let fm = FileManager.default
        try? fm.removeItem(atPath: run.runDir)
        orphanRuns.removeAll { $0.id == run.id }
    }

    /// Reveals an orphan's run directory in Finder so the user can
    /// inspect the partial artifact (useful while the backend doesn't
    /// support resume - they can at least see what's there).
    public func revealOrphanRun(_ run: ForgeOrphanRun) {
        #if canImport(AppKit)
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: run.runDir)])
        #endif
    }

    // MARK: - Cleanup

    public func cancelAll() {
        hardwareTask?.cancel()
        probeTask?.cancel()
        buildTask?.cancel()
        publishTask?.cancel()
        isProbing = false
        isBuilding = false
        buildWorkerRunning = false
        isPublishing = false
    }
}

// MARK: - ForgeCanceledLeftover

public struct ForgeCanceledLeftover: Equatable, Sendable {
    /// The folder the build was writing the new model to.
    public let outputFolder: String
    /// Disk space the unfinished model takes there. Nil when the build had
    /// not made the folder yet.
    public let outputBytes: Int64?
    /// Bytes of the source this build downloaded into `modelFolder`. Nil
    /// when it downloaded none: the source is the user's own folder, or a
    /// copy that was on this Mac already, which a shared Hugging Face cache
    /// may hold. The note said 113.68 GB of such a copy "stays in" the
    /// model folder and never named the 6.9 GB the build did write.
    public let sourceDownloadedBytes: Int64?
    /// The model folder a downloaded source is kept in.
    public let modelFolder: String
    /// True while the canceled build worker is still exiting and flushing
    /// dirty mmap pages (so a header-only 4 KB pre-exit read is not shown as final).
    public let isFinalizing: Bool

    public init(
        outputFolder: String,
        outputBytes: Int64?,
        sourceDownloadedBytes: Int64?,
        modelFolder: String,
        isFinalizing: Bool = false
    ) {
        self.outputFolder = outputFolder
        self.outputBytes = outputBytes
        self.sourceDownloadedBytes = sourceDownloadedBytes
        self.modelFolder = modelFolder
        self.isFinalizing = isFinalizing
    }

    /// What a build canceled at this point left behind.
    static func after(
        download: ForgeDownloadProgress?,
        source: String?,
        modelFolder: String,
        outputFolder: URL,
        isFinalizing: Bool = false
    ) -> ForgeCanceledLeftover {
        let ownCopy = source.flatMap(MTPLXModelOption.canonicalFolderPath) != nil
            || download?.isCopyAlreadyOnDisk == true
        let downloaded = download?.bytesOnDisk ?? 0
        return ForgeCanceledLeftover(
            outputFolder: outputFolder.path,
            outputBytes: allocatedBytes(in: outputFolder),
            sourceDownloadedBytes: ownCopy || downloaded <= 0 ? nil : downloaded,
            modelFolder: modelFolder,
            isFinalizing: isFinalizing
        )
    }

    /// The same note with the unfinished model's size read from disk again
    /// after the worker has exited.
    func weighedAgain() -> ForgeCanceledLeftover {
        ForgeCanceledLeftover(
            outputFolder: outputFolder,
            outputBytes: Self.allocatedBytes(in: URL(fileURLWithPath: outputFolder, isDirectory: true)),
            sourceDownloadedBytes: sourceDownloadedBytes,
            modelFolder: modelFolder,
            isFinalizing: false
        )
    }

    /// What the build left and where, for the note on the Plan stage.
    public var detail: String {
        func size(_ bytes: Int64) -> String {
            ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
        }
        func shown(_ folder: String) -> String {
            (folder as NSString).abbreviatingWithTildeInPath
        }
        var lines: [String] = []
        if let outputBytes {
            // While the worker is still exiting, an unflushed mmap file (such
            // as ngram-table.partial) can report only its 4 KB header block on
            // APFS until exit flushes dirty pages; hold off quoting a tiny size
            // until `weighedAgain()` runs after worker exit.
            if isFinalizing && outputBytes <= 65_536 {
                lines.append(tr(
                    "The unfinished model is in %@. Sizing it once the build stops.",
                    shown(outputFolder)
                ))
            } else {
                lines.append(tr(
                    "The unfinished model, %@, is in %@. Delete that folder if you no longer want it.",
                    size(outputBytes), shown(outputFolder)
                ))
            }
        }
        if let sourceDownloadedBytes {
            lines.append(tr(
                "%@ already downloaded stays in %@, so the next build reuses it. Delete it there if you no longer want it.",
                size(sourceDownloadedBytes), shown(modelFolder)
            ))
        }
        return lines.isEmpty ? tr("It left no model files on this Mac.") : lines.joined(separator: "\n")
    }

    /// Disk space the files under `folder` take; nil when there is no such
    /// folder. Allocated space, not length: the n-gram table is created at
    /// its full length and filled in, so a canceled one reads tens of GB
    /// long with a few GB on disk.
    static func allocatedBytes(in folder: URL) -> Int64? {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: folder.path, isDirectory: &isDirectory),
              isDirectory.boolValue else { return nil }
        let keys: Set<URLResourceKey> = [
            .isRegularFileKey,
            .totalFileAllocatedSizeKey,
            .fileAllocatedSizeKey,
            .fileSizeKey,
        ]
        guard let files = FileManager.default.enumerator(
            at: folder,
            includingPropertiesForKeys: Array(keys),
            options: []
        ) else {
            return 0
        }
        var total: Int64 = 0
        for case let file as URL in files {
            let values = try? file.resourceValues(forKeys: keys)
            if values?.isRegularFile == true {
                let bytes = values?.totalFileAllocatedSize
                    ?? values?.fileAllocatedSize
                    ?? values?.fileSize
                    ?? 0
                total += Int64(bytes)
            }
        }
        return total
    }
}

// MARK: - ForgeOrphanRun

public struct ForgeOrphanRun: Identifiable, Equatable, Sendable {
    public var id: String { runDir }
    public var runID: String
    public var runDir: String
    public var lastModified: Date
    public var lastWrittenPhase: ForgePhase?

    public init(runID: String, runDir: String, lastModified: Date, lastWrittenPhase: ForgePhase? = nil) {
        self.runID = runID
        self.runDir = runDir
        self.lastModified = lastModified
        self.lastWrittenPhase = lastWrittenPhase
    }

    /// Mirrors ForgeBuilder.lastWrittenPhase. Public here so the
    /// resume banner can surface "died during Calibrate" instead of
    /// a generic "abandoned" message.
    static func lastWrittenPhase(in runDir: URL) -> ForgePhase? {
        let fm = FileManager.default
        var best: (ForgePhase, Date)?
        for phase in ForgePhase.allCases {
            let path = runDir.appendingPathComponent(phase.rawValue + ".json").path
            if let attrs = try? fm.attributesOfItem(atPath: path),
               let modified = attrs[.modificationDate] as? Date
            {
                if best == nil || modified > best!.1 {
                    best = (phase, modified)
                }
            }
        }
        return best?.0
    }
}

// MARK: - Sampler parse helper

extension MTPLXForgeProvenance {
    /// Parses the `sampler` sub-dict (shape `{ temperature, top_p,
    /// top_k }`) from an arbitrary runtime metadata blob.
    static func parseSampler(_ value: Any?) -> ForgeSampler {
        guard let dict = value as? [String: Any] else { return ForgeSampler() }
        let temperature = (dict["temperature"] as? Double) ?? 0.6
        let topP = (dict["top_p"] as? Double) ?? 0.95
        let topK = (dict["top_k"] as? Int) ?? 20
        return ForgeSampler(temperature: temperature, topP: topP, topK: topK)
    }
}
