import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The model menu and Settings > Model offer a pack's optional faster
/// drafter from one state and one button; the onboarding cards keep
/// "Recommended" on the catalog's pick; and a Hugging Face check may only
/// act on the repo that is still in the field.
@MainActor
final class FasterDrafterAndPickerPolishTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    // MARK: Identifiers (the names QA scripts address)

    func testDrafterIdentifiersAreStable() {
        XCTAssertEqual(FasterDrafterIdentifier.settings, "settings.model.install-drafter")
        XCTAssertEqual(FasterDrafterIdentifier.settingsStatus, "settings.model.install-drafter.status")
        XCTAssertEqual(
            FasterDrafterIdentifier.picker("inkling2-mini-optimized-speed"),
            "model-picker.install-drafter.inkling2-mini-optimized-speed"
        )
        XCTAssertEqual(
            FasterDrafterIdentifier.pickerStatus("inkling2-mini-optimized-speed"),
            "model-picker.install-drafter.inkling2-mini-optimized-speed.status"
        )
        XCTAssertEqual(
            FasterDrafterIdentifier.stop(FasterDrafterIdentifier.settings),
            "settings.model.install-drafter.stop"
        )
        XCTAssertEqual(
            FasterDrafterIdentifier.stop(FasterDrafterIdentifier.picker("inkling2-mini-optimized-speed")),
            "model-picker.install-drafter.inkling2-mini-optimized-speed.stop"
        )
        XCTAssertEqual(DownloadRetryLine.identifier, "download.retrying")
    }

    // MARK: Settings > Model

    func testFasterDrafterSitsDirectlyUnderTheMode() throws {
        let items = SettingsGroupID.modelMode.items
        let mode = try XCTUnwrap(items.firstIndex(of: .computeMode))
        XCTAssertEqual(items[mode + 1], .fasterDrafter, "the drafter belongs beside the mode it serves")
        XCTAssertEqual(SettingsItem.fasterDrafter.label, "Faster drafter")
        XCTAssertEqual(SettingsItem.fasterDrafter.section, .model)
    }

    func testFasterDrafterIsFoundByTheWordsAUserWouldType() {
        for query in ["drafter", "faster drafter", "dflash", "download drafter", "s-mode drafter"] {
            XCTAssertTrue(SettingsSearch(query: query).matches(SettingsItem.fasterDrafter), query)
        }
        XCTAssertFalse(SettingsSearch(query: "fan").matches(SettingsItem.fasterDrafter))
    }

    func testSettingsCaptionSaysWhatIsDownloadedAndWhatIsLeftAlone() {
        let offer = FasterDrafterSettingsWording.caption(.available(size: "990 MB"))
        XCTAssertTrue(offer.contains("S-Mode draft faster"), offer)
        XCTAssertTrue(offer.contains("only the drafter (990 MB)"), offer)
        XCTAssertTrue(offer.contains("not downloaded again"), offer)
        XCTAssertTrue(offer.contains("Default mode stays exact and does not use it"), offer)

        let failed = FasterDrafterSettingsWording.caption(.failed(reason: "The server answered 503."))
        XCTAssertTrue(failed.hasPrefix("The drafter download stopped. The server answered 503."), failed)
        XCTAssertTrue(failed.contains("trying again resumes"), failed)

        // Stop was pressed and the download is still ending: no failure, the same promise.
        XCTAssertEqual(
            FasterDrafterSettingsWording.caption(.stopping),
            "What it fetched is kept, so trying again resumes."
        )

        let installed = FasterDrafterSettingsWording.caption(.installed)
        XCTAssertTrue(installed.hasPrefix("Installed."), installed)
        XCTAssertTrue(installed.contains("Default mode stays exact"), installed)

        let readOnly = FasterDrafterSettingsWording.caption(.readOnly(command: "mtplx models --install-drafter '/x'"))
        XCTAssertTrue(readOnly.contains("add it from Terminal"), readOnly)
    }

    // MARK: Model menu row

    private func row(drafter: FasterDrafterState? = nil, needsRepair: Bool = false) -> ModelRowView {
        ModelRowView(
            displayName: "Inkling 2 Mini Optimized Speed",
            detail: "Closer to the original weights: 8-bit attention, with vision and speculative decoding.",
            isInstalled: true,
            needsRepair: needsRepair,
            selected: false,
            applying: false,
            removing: false,
            restartRequired: false,
            disabled: false,
            visible: true,
            motionEnabled: false,
            action: {},
            canRemoveFromPicker: false,
            removeAction: {},
            removalAction: nil,
            drafter: drafter.map {
                ModelRowView.Drafter(
                    state: $0,
                    rowID: "inkling2-mini-optimized-speed",
                    canStart: true,
                    install: {},
                    stop: {}
                )
            }
        )
    }

    private func renderedHeight(_ view: some View) throws -> CGFloat {
        let renderer = ImageRenderer(content: view.frame(width: 448))
        renderer.scale = 2
        let image = try XCTUnwrap(renderer.cgImage, "ImageRenderer produced no image")
        return CGFloat(image.height) / 2
    }

    func testARowWithoutADrafterIsExactlyAsTallAsBefore() throws {
        // 11 pt above and below a title line and a two-line description:
        // the drafter line must cost nothing where there is no drafter.
        let plain = try renderedHeight(row())
        let repair = try renderedHeight(row(needsRepair: true))
        XCTAssertEqual(plain, repair, accuracy: 0.5, "the repair chip replaces the Installed chip, same size")
    }

    func testEveryDrafterStateAddsOneLineUnderTheDescription() throws {
        let plain = try renderedHeight(row())
        let states: [FasterDrafterState] = [
            .available(size: "990 MB"),
            .installing(status: "42% · 12.4 MB/s"),
            .installing(status: "Reconnecting (retry 2 of 8)…"),
            .stopping,
            .failed(reason: "The download could not reach Hugging Face. Check the network connection and try again."),
            .installed,
            .readOnly(command: "mtplx models --install-drafter '/Volumes/Models/Youssofal--Inkling'"),
        ]
        for state in states {
            let height = try renderedHeight(row(drafter: state))
            XCTAssertGreaterThan(height, plain + 12, "\(state): no line was drawn")
            XCTAssertLessThan(height, plain + ModelRowDrafterLine.height + 14, "\(state): the line is taller than the list allows for")
        }
    }

    // MARK: Hugging Face check in the menu

    func testALateCheckOnlyActsOnTheRepoStillInTheField() {
        let verdict = OtherModelProbe(verdict: .ready, hfRepo: "Foo/Bar", message: "OK")
        XCTAssertTrue(ModelPickerOverlay.acceptsProbeResult(verdict, input: "Foo/Bar", presented: true))
        XCTAssertTrue(ModelPickerOverlay.acceptsProbeResult(verdict, input: "https://huggingface.co/Foo/Bar", presented: true))
        XCTAssertFalse(
            ModelPickerOverlay.acceptsProbeResult(verdict, input: "Foo/Other", presented: true),
            "the field was edited: adding Foo/Bar now would switch to a model nobody asked for"
        )
        XCTAssertFalse(
            ModelPickerOverlay.acceptsProbeResult(verdict, input: "Foo/Bar", presented: false),
            "the menu was closed: nothing may be added or restarted behind it"
        )
        XCTAssertFalse(ModelPickerOverlay.acceptsProbeResult(verdict, input: "", presented: true))
    }

    // MARK: Onboarding cards

    func testRecommendedMarksTheCatalogsFirstSafeFitAndNothingElse() {
        XCTAssertEqual(
            ModelPickStep.catalogRecommendationID(in: [
                (id: "first-pick", verdict: .recommended),
                (id: "smaller-sibling", verdict: .recommended),
            ]),
            "first-pick"
        )
        // A first row that is only a tight fit does not wear the badge;
        // the first row that fits with room does.
        XCTAssertEqual(
            ModelPickStep.catalogRecommendationID(in: [
                (id: "tight", verdict: .tightFit),
                (id: "blocked", verdict: .insufficientDisk(needsGiB: 40)),
                (id: "fits", verdict: .recommended),
            ]),
            "fits"
        )
        XCTAssertNil(ModelPickStep.catalogRecommendationID(in: [(id: "tight", verdict: .tightFit)]))
        XCTAssertNil(ModelPickStep.catalogRecommendationID(in: []))
    }

    func testPreparedRowsCarryAtMostOneRecommendationInCatalogOrder() throws {
        let library = ModelLibrary(
            primaryDirectory: FileManager.default.temporaryDirectory
                .appendingPathComponent("mtplx-pick-rows-\(UUID().uuidString)", isDirectory: true).path
        )
        for gigabytes in [16, 32, 64, 128, 512] as [Int64] {
            let hardware = DetectedHardware(
                chipName: "Apple M4",
                appleSiliconGeneration: "m4",
                unifiedMemoryBytes: gigabytes * 1_073_741_824
            )
            let rows = ModelPickStep.makePreparedRows(for: hardware, library: library)
            XCTAssertFalse(rows.isEmpty, "\(gigabytes) GB")
            let marked = rows.filter(\.isCatalogRecommendation)
            XCTAssertLessThanOrEqual(marked.count, 1, "\(gigabytes) GB: \(marked.map(\.id))")
            XCTAssertEqual(
                marked.first?.id,
                rows.first { $0.verdict == .recommended }?.id,
                "\(gigabytes) GB: the badge is not on the first row that fits"
            )
        }
    }

    func testAnIntelMacGetsNoCardsToSpinOver() {
        let intel = DetectedHardware(
            chipName: "Intel Core i9",
            appleSiliconGeneration: "intel",
            unifiedMemoryBytes: 32 * 1_073_741_824
        )
        XCTAssertEqual(intel.tier, .intel)
        let library = ModelLibrary(primaryDirectory: FileManager.default.temporaryDirectory.path)
        // An empty finished list is what the step now explains instead of
        // showing "Preparing recommendations" forever.
        XCTAssertTrue(ModelPickStep.makePreparedRows(for: intel, library: library).isEmpty)
    }
}
