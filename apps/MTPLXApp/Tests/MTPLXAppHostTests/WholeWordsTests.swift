import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// Nothing in the Start menu and in the settings sidebar is cut off, in any language.
@MainActor
final class WholeWordsTests: XCTestCase {
    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    /// A row gives its sentence 236 points and three lines. Hermes' was cut in
    /// English, Codex' and DeepSeek Harness' in French.
    func testTheStartMenusSentencesFitTheirThreeLines() {
        let sentences = [
            "Chat right here with web search and file uploads.",
            "Chat in your browser.",
            "Use Pi in the terminal.",
            "Use OpenCode in the terminal, powered by MTPLX.",
            "Use OpenCode Desktop, powered by MTPLX.",
            "Use Hermes in the terminal, powered by MTPLX.",
            "Use Hermes Desktop, powered by MTPLX.",
            "Opens a separate copy of the Claude app (experimental), powered by MTPLX.",
            "Use Claude Code in the terminal, powered by MTPLX.",
            "Opens a separate copy of the Codex app with its own history, powered by MTPLX.",
            "Use Codex in the terminal, powered by MTPLX.",
            "Starts DeepSeek Harness from the terminal and opens it in your browser, powered by MTPLX, telemetry off.",
            "Use DeepSeek Harness in your browser, powered by MTPLX, telemetry off.",
            "Run AIME 2026.",
            "Connect Cursor, Cline, or any compatible app.",
        ]
        let font = NSFont.preferredFont(forTextStyle: .caption2)
        for language in AppLanguage.allCases {
            L10n.activate(language)
            for sentence in sentences {
                let text = tr(sentence)
                if language != .english { XCTAssertNotEqual(text, sentence, "\(language.rawValue): not translated") }
                XCTAssertLessThanOrEqual(lines(text, font, width: 236), 3, "\(language.rawValue): \(text)")
            }
        }
    }

    /// The sidebar has 108 points for a word and shrinks it to three quarters
    /// at most. "Refroidissement" ended in three dots.
    func testTheSettingsSidebarsWordsFit() {
        let look: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedSystemFont(ofSize: 12, weight: .semibold), .kern: 0.4]
        for language in AppLanguage.allCases {
            L10n.activate(language)
            for section in SettingsSection.allCases {
                let width = (section.title as NSString).size(withAttributes: look).width
                XCTAssertLessThanOrEqual(width * 0.75, 108, "\(language.rawValue): \(section.title)")
            }
        }
    }

    /// In a window 700 points wide a tile of the Live page has 79 points for
    /// its heading. "MIN/MAX SUR 5 MIN" was cut in one of 860 already. The
    /// tile shrinks a word a little further than this asks (0.55): Arabic
    /// comes out wider on the screen than it measures here.
    func testTheLiveTilesHeadingsFitANarrowWindow() {
        let small = NSFont.monospacedSystemFont(ofSize: 10 * 0.6, weight: .heavy)
        for language in AppLanguage.allCases {
            L10n.activate(language)
            for heading in ["Context", "Cached", "Memory", "5-min Min/Max", "Avg Prefill"] {
                let text = tr(heading).uppercased() as NSString
                XCTAssertLessThanOrEqual(text.size(withAttributes: [.font: small]).width, 79, "\(language.rawValue): \(text)")
            }
        }
    }

    /// Hindi and Arabic letters join: a spaced-out heading pulled its words
    /// apart. Whoever spaces out translated words asks `letterSpacing`.
    func testSpacedHeadingsKeepJoinedLettersTogether() throws {
        for language in AppLanguage.allCases {
            L10n.activate(language)
            XCTAssertEqual(letterSpacing(1.5), language == .hindi || language == .arabic ? 0 : 1.5, language.rawValue)
        }
        let views = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Sources/MTPLXAppHost")
        var asked = 0
        for case let file as URL in try XCTUnwrap(FileManager.default.enumerator(at: views, includingPropertiesForKeys: nil))
        where file.pathExtension == "swift" {
            let lines = try String(contentsOf: file, encoding: .utf8).components(separatedBy: "\n")
            for (row, line) in lines.enumerated() where line.contains(".tracking(") {
                if line.contains("letterSpacing(") { asked += 1; continue }
                let words = lines[max(0, row - 14)..<row].last { $0.contains("Text(") } ?? ""
                XCTAssertFalse(words.contains("tr("), "\(file.lastPathComponent):\(row + 1) spaces out translated words")
            }
        }
        XCTAssertGreaterThan(asked, 80)
    }

    /// "Predeterminado" and "По умолчанию" were cut beside the mode's knob,
    /// and three keys of that width made the model controls wider than their
    /// frame. A name has 64 points there and shrinks to four fifths; three
    /// equal keys share 312, each with 24 around its word.
    func testTheModelControlsShortChoicesFit() {
        func width(_ text: String, _ font: NSFont) -> CGFloat { (text as NSString).size(withAttributes: [.font: font]).width }
        for language in AppLanguage.allCases {
            L10n.activate(language)
            for mode in MTPLXComputeMode.allCases {
                XCTAssertLessThanOrEqual(width(mode.title, .systemFont(ofSize: 12.5, weight: .semibold)) * 0.8, 64, "\(language.rawValue): \(mode.title)")
            }
            for choices in [[tr("Auto"), tr("On"), tr("Off")], [MTPLXFanMode.default, .smart, .max].map(\.title)] {
                let widest = choices.map { width($0, .systemFont(ofSize: 13)) }.max() ?? 0
                XCTAssertLessThanOrEqual((widest + 24) * 3, 312, "\(language.rawValue): \(choices)")
            }
        }
    }

    /// Ten rows are taller than a small window. They scroll there, or "Other"
    /// could not be reached; in a window with room nothing scrolls.
    func testTheStartMenuScrollsInASmallWindow() async throws {
        let small = try await scrollViews(height: 540)
        let large = try await scrollViews(height: 900)
        XCTAssertEqual(large, 0)
        XCTAssertEqual(small, 1)
    }

    private struct OpenMenu: View {
        let backend: MTPLXBackendStore
        @State private var presented = false

        var body: some View {
            LaunchOverlay(backend: backend, configuration: backend.configuration, presented: $presented)
                .onAppear { presented = true }
        }
    }

    private func scrollViews(height: CGFloat) async throws -> Int {
        let settings = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).json")
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(),
            settingsStore: MTPLXSettingsStore(settingsURL: settings),
            localFanRestorer: { true },
            localFanAutoVerifier: { true }
        )
        let host = NSHostingView(rootView: OpenMenu(backend: backend).environmentObject(ThemeStore()).environmentObject(AppRouter()))
        let window = NSWindow(contentRect: CGRect(x: -4000, y: -4000, width: 1040, height: height), styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        defer {
            window.contentView = nil
            window.close()
        }
        host.layoutSubtreeIfNeeded()
        try await Task.sleep(nanoseconds: 200_000_000)
        host.layoutSubtreeIfNeeded()
        func count(_ view: NSView) -> Int { (view is NSScrollView ? 1 : 0) + view.subviews.map(count).reduce(0, +) }
        return count(host)
    }

    private func lines(_ text: String, _ font: NSFont, width: CGFloat) -> Int {
        let one = ("X" as NSString).size(withAttributes: [.font: font]).height
        let all = (text as NSString).boundingRect(
            with: CGSize(width: width, height: .greatestFiniteMagnitude),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: [.font: font]
        ).height
        return Int((all / one).rounded())
    }
}
