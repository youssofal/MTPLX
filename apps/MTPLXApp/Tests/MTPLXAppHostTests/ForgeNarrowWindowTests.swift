import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The app's narrowest window has 420 points. A page that makes itself wider
/// pushes the top bar and the tabs out on both sides.
@MainActor
final class ForgeNarrowWindowTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("forge-narrow-\(UUID().uuidString)")
        let pack = root.appendingPathComponent("models/Tof-Inkling-2-Mini-Optimized-Speed")
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        try Data(#"{"recipe":"speed","source":"thinkingmachines/Inkling-2-Mini"}"#.utf8)
            .write(to: pack.appendingPathComponent("mtplx-pack.json"))
        for file in ["config.json", "tokenizer.json"] {
            try Data("{}".utf8).write(to: pack.appendingPathComponent(file))
        }
        for file in ["model.safetensors", "mtp.safetensors"] {
            try Data(count: 1_024).write(to: pack.appendingPathComponent(file))
        }
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: root)
    }

    /// The size `page` takes in a window of `width` points.
    private func size<Page: View>(of page: Page, in width: CGFloat) -> CGSize {
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(primaryModelDirectory: root.appendingPathComponent("models").path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        )
        let host = NSHostingController(
            rootView: page
                .environmentObject(backend)
                .environmentObject(ForgeOrchestrator())
                .environmentObject(AppRouter())
                .environmentObject(ThemeStore())
                .environmentObject(AppStopCoordinator())
        )
        let window = NSWindow(contentViewController: host)
        window.setContentSize(CGSize(width: width, height: 700))
        host.view.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.1))
        defer { window.close() }
        return host.sizeThatFits(in: CGSize(width: width, height: 700))
    }

    /// The size a part of a page takes; it has nothing to load, so no window.
    private func size<Part: View>(ofPart part: Part, in width: CGFloat) -> CGSize {
        NSHostingController(rootView: part).sizeThatFits(in: CGSize(width: width, height: 700))
    }

    /// Runs `check` once in every language the app speaks.
    private func inEveryLanguage(_ check: (String) throws -> Void) rethrows {
        let previous = L10n.language
        defer { L10n.activate(previous) }
        for language in AppLanguage.allCases {
            L10n.activate(language)
            try check(language.code)
        }
    }

    func testAStepOfTheWizardFits() {
        let step = ForgeStageShell(title: "Choose a model", step: .source) {
            Text(String(repeating: "Paste a Hugging Face link. ", count: 12))
        }
        XCTAssertLessThanOrEqual(size(of: step, in: 420).width, 420)
    }

    func testTheListOfOnesOwnModelsFits() {
        XCTAssertLessThanOrEqual(size(of: ForgeMineView(), in: 420).width, 420)
        XCTAssertLessThanOrEqual(size(of: ForgeMineView(), in: 731).width, 731)
    }

    /// The card leaves its content 340 points in the narrowest window. Three
    /// long choices in a row were wider than that in seven languages.
    func testTheRecipeFitsInEveryLanguage() {
        inEveryLanguage { language in
            let editor = RecipeAdvancedEditor(recipe: .constant(ForgeRecipe()), onChange: { _ in })
            XCTAssertLessThanOrEqual(size(ofPart: editor, in: 340).width, 340, language)
        }
    }

    /// "112.4" stood there as "112." over "4", and "tok/s" under its number.
    func testNoNumberBreaksInTwo() {
        let measured = ForgeVerification(
            arTokS: 68.13, tokSByDepth: [1: 98.42, 2: 112.41, 3: 104.27],
            acceptanceByDepth: [1: [0.86], 2: [0.86, 0.71], 3: [0.86, 0.71, 0.58]],
            bestDepth: 2, multiplierVsAr: 1.65, verifiedOnHardware: "Apple M5 Max", sampler: ForgeSampler()
        )
        let data = AcceptanceRevealData.from(measured)
        var slower = data
        slower.rows = data.rows.map { .init(id: $0.id, label: "D1", tokS: 9.1, meanAcceptance: $0.meanAcceptance) }
        inEveryLanguage { language in
            let hero = AcceptanceRevealTPSPanel(data: data)
            XCTAssertEqual(size(ofPart: hero, in: 308).height, size(ofPart: hero, in: 900).height, language)
            XCTAssertEqual(
                size(ofPart: AcceptanceBarGrid(data: data), in: 900).height,
                size(ofPart: AcceptanceBarGrid(data: slower), in: 900).height, language
            )
        }
    }

    func testTheRuntimeFileShowsItsNumbers() throws {
        let json = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(#"{"depth":1,"base":0,"times":1.0,"rate":0.861,"local":true}"#.utf8)
        ) as? [String: Any])
        let shown = json.mapValues(RuntimeMetadataTable.text(of:))
        XCTAssertEqual(shown, ["depth": "1", "base": "0", "times": "1", "rate": "0.861", "local": "true"])
    }
}
