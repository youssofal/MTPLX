import XCTest

@testable import MTPLXAppCore

/// Small truths the first-run wizard and the model cards must keep:
/// the memory a card asks for is the memory the model needs, and a setup
/// that could not be saved is not treated as saved.
final class OnboardingPolishTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    private var speed: MTPLXModelOption {
        MTPLXModelOption.officialCatalog.first { $0.id == "optimized-speed" }!
    }

    // MARK: Memory wording

    func testMemoryFiguresAreTheMinimumAndTheComfortableOne() {
        let memory = ModelFeasibility.memoryRequirementGiB(for: speed)
        XCTAssertEqual(memory.minimum, speed.peakMemoryGiB)
        XCTAssertEqual(memory.comfortable, speed.peakMemoryGiB * ModelFeasibility.memorySafetyFactor)
        XCTAssertLessThan(memory.minimum, memory.comfortable)
    }

    func testACardNeverCallsTheComfortableFigureTheMinimum() throws {
        // The pack loads at its peak (17 GB here) and is comfortable at 1.5x.
        // The card used to say "Needs at least 26 GB of memory." about a
        // pack a 24 GB Mac runs.
        let verdict = ModelFeasibility().evaluate(
            model: speed,
            chipTier: .modernApple,
            ramGiB: 16,
            diskFreeGiB: 500
        )
        let note = try XCTUnwrap(ModelFeasibility.note(for: verdict, model: speed))
        let minimum = String(format: "%.0f", speed.peakMemoryGiB)
        let comfortable = String(format: "%.0f", speed.peakMemoryGiB * 1.5)

        XCTAssertEqual(note, "Needs \(minimum) GB of memory to load and \(comfortable) GB to run comfortably.")
        XCTAssertFalse(note.contains("at least \(comfortable)"), note)

        // The Mac in between gets the same comfortable figure, as headroom.
        let tight = ModelFeasibility().evaluate(model: speed, chipTier: .modernApple, ramGiB: 24, diskFreeGiB: 500)
        XCTAssertEqual(tight, .tightFit)
        XCTAssertEqual(
            ModelFeasibility.note(for: tight, model: speed),
            "Runs on this Mac with little room for long chats. \(comfortable) GB or more is comfortable."
        )
    }

    func testAModelThatFitsHasNoNoteAndDiskKeepsItsOwn() {
        XCTAssertNil(ModelFeasibility.note(for: .recommended, model: speed))
        XCTAssertEqual(
            ModelFeasibility.note(for: .insufficientDisk(needsGiB: 22), model: speed),
            "Needs at least 22 GB of free disk space."
        )
    }

    func testVerdictsStillMirrorTheCLI() {
        // `mtplx/model_catalog.py` reports the same `needs_gib`; only the
        // card's sentence changed.
        let verdict = ModelFeasibility().evaluate(model: speed, chipTier: .legacyApple, ramGiB: 8, diskFreeGiB: 500)
        XCTAssertEqual(verdict, .insufficientMemory(needsGiB: speed.peakMemoryGiB * 1.5))
    }

    // MARK: Completion save

    @MainActor
    func testASetupThatCannotBeSavedIsReportedAndSavedOnRetry() throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-onboarding-save-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: folder.path)
            try? FileManager.default.removeItem(at: folder)
        }
        let settingsURL = folder.appendingPathComponent("settings.json")
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/Old"),
            settingsStore: MTPLXSettingsStore(settingsURL: settingsURL)
        )
        var setup = store.configuration
        setup.model = "/models/Youssofal--Chosen"
        setup.onboardingCompletedAt = Date(timeIntervalSince1970: 1_800_000_000)

        // The settings folder cannot be written (a full or locked disk).
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: folder.path)
        let failed = store.completeOnboarding(setup)

        guard case .saveFailed(let reason) = failed else {
            return XCTFail("a save that did not happen was reported as \(failed)")
        }
        XCTAssertFalse(reason.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: settingsURL.path))
        // The setup is still in force for this session: nothing to redo.
        XCTAssertEqual(store.configuration.model, "/models/Youssofal--Chosen")
        XCTAssertNotNil(store.configuration.onboardingCompletedAt)

        // The same call is the retry.
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: folder.path)
        XCTAssertEqual(store.completeOnboarding(setup), .saved)
        let saved = try MTPLXSettingsStore(settingsURL: settingsURL).load()
        XCTAssertEqual(saved.model, "/models/Youssofal--Chosen")
        XCTAssertNotNil(saved.onboardingCompletedAt)
    }
}
