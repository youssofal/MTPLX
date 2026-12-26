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

    /// No card names a size Macs do not come in (117 GB stood on
    /// Flash-Next's card on a 96 GB Mac), and the Mac that has more room is
    /// larger than the one it is said on.
    func testEveryCardNamesASizeMacsComeIn() throws {
        let sizes = [8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512]
        for model in MTPLXModelOption.officialCatalog {
            for verdict in [ModelFeasibilityVerdict.tightFit, .insufficientMemory(needsGiB: 0)] {
                let note = try XCTUnwrap(ModelFeasibility.note(for: verdict, model: model))
                let size = try XCTUnwrap(note.split(separator: " ").compactMap { Int($0) }.first, note)
                XCTAssertTrue(sizes.contains(size), "\(model.id): \(note)")
                for mac in sizes where verdict == .tightFit && ModelFeasibility.memoryVerdict(for: model, ramGiB: Double(mac)) == .tightFit {
                    XCTAssertGreaterThan(size, mac, "\(model.id) on \(mac) GB: \(note)")
                }
            }
        }
        let flash = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "flash-next-bare-speed" })
        XCTAssertEqual(ModelFeasibility.note(for: .tightFit, model: flash), "Runs on this Mac with little room for long chats. 128 GB or more is comfortable.")
    }

    func testACardNamesTheSmallestMacThatRunsTheModel() throws {
        // The pack loads at its peak (17 GB here) and is comfortable at 1.5x.
        // The card used to say "Needs at least 26 GB of memory." about a
        // pack an 18 GB Mac loads.
        let verdict = ModelFeasibility().evaluate(
            model: speed,
            chipTier: .modernApple,
            ramGiB: 16,
            diskFreeGiB: 500
        )
        let note = try XCTUnwrap(ModelFeasibility.note(for: verdict, model: speed))

        XCTAssertEqual(note, "Needs a Mac with 18 GB of memory or more.")

        // The Mac in between is told the next size with room for long chats,
        // one that can be bought: it used to read "26 GB or more".
        let tight = ModelFeasibility().evaluate(model: speed, chipTier: .modernApple, ramGiB: 24, diskFreeGiB: 500)
        XCTAssertEqual(tight, .tightFit)
        XCTAssertEqual(
            ModelFeasibility.note(for: tight, model: speed),
            "Runs on this Mac with little room for long chats. 32 GB or more is comfortable."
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
