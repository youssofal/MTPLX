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

    /// How wide `page` makes itself in a window of `width` points.
    private func width<Page: View>(of page: Page, in width: CGFloat) -> CGFloat {
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(primaryModelDirectory: root.appendingPathComponent("models").path),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        )
        let host = NSHostingController(
            rootView: page
                .environmentObject(backend)
                .environmentObject(ForgeOrchestrator())
                .environmentObject(AppRouter())
        )
        let window = NSWindow(contentViewController: host)
        window.setContentSize(CGSize(width: width, height: 700))
        host.view.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        defer { window.close() }
        return host.sizeThatFits(in: CGSize(width: width, height: 700)).width
    }

    func testAStepOfTheWizardFits() {
        let step = ForgeStageShell(title: "Choose a model", step: .source) {
            Text(String(repeating: "Paste a Hugging Face link. ", count: 12))
        }
        XCTAssertLessThanOrEqual(width(of: step, in: 420), 420)
    }

    func testTheListOfOnesOwnModelsFits() {
        XCTAssertLessThanOrEqual(width(of: ForgeMineView(), in: 420), 420)
        XCTAssertLessThanOrEqual(width(of: ForgeMineView(), in: 731), 731)
    }
}
