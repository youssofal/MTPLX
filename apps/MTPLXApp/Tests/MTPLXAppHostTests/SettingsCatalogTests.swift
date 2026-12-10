import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The Settings page reads every row's label, help and place from one
/// catalog, and search runs over the same catalog. These pin the catalog's
/// shape and the search a user relies on to find a setting by any word.
final class SettingsCatalogTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    override func tearDown() {
        L10n.activate(.english)
        super.tearDown()
    }

    func testEverySectionHasGroupsAndEveryGroupHasRows() {
        for section in SettingsSection.allCases {
            XCTAssertFalse(section.groups.isEmpty, "\(section) has no groups")
            XCTAssertFalse(section.title.isEmpty)
            XCTAssertFalse(section.subtitle.isEmpty)
        }
        for group in SettingsGroupID.allCases {
            XCTAssertFalse(group.items.isEmpty, "\(group) has no rows")
            XCTAssertFalse(group.title.isEmpty)
        }
    }

    func testEveryRowHasALabelAndItsGroupBelongsToItsSection() {
        for item in SettingsItem.allCases {
            XCTAssertFalse(item.label.isEmpty, "\(item) has no label")
            XCTAssertEqual(item.section, item.group.section)
            // A row this release does not offer (a client of MTPLX 3) is in no section or group.
            XCTAssertEqual(item.section.items.contains(item), item.isOffered, "\(item)")
            XCTAssertEqual(item.group.items.contains(item), item.isOffered, "\(item)")
        }
    }

    func testTheOpeningsOfMTPLX3ClientsAreShown() {
        // Claude Code, Codex and DeepSeek Harness arrive in MTPLX 3 (LaunchTarget.v3AgentClients, on).
        XCTAssertTrue(LaunchTarget.v3AgentClients)
        for item in [SettingsItem.claudeCodeOpensIn, .codexOpensIn, .deepseekHarnessOpensIn] {
            XCTAssertTrue(item.isOffered, "\(item)")
            XCTAssertEqual(item.group, .openIn, "\(item)")
            XCTAssertFalse(item.label.isEmpty, "\(item)")
        }
        XCTAssertEqual(
            SettingsGroupID.openIn.items,
            [.piOpensIn, .openCodeOpensIn, .hermesOpensIn, .claudeCodeOpensIn, .codexOpensIn, .deepseekHarnessOpensIn]
        )
        // Each follows its Start target, so the switch still hides them together.
        XCTAssertFalse(LaunchTarget.claudeCode.isOffered(v3AgentClients: false))
        XCTAssertFalse(LaunchTarget.codex.isOffered(v3AgentClients: false))
        XCTAssertFalse(LaunchTarget.deepseekHarness.isOffered(v3AgentClients: false))
    }

    func testDeadExperimentalMTPCohortsToggleIsHiddenFromSettings() {
        XCTAssertFalse(SettingsItem.mtpCohorts.isOffered)
        XCTAssertFalse(SettingsGroupID.batching.items.contains(.mtpCohorts))
        XCTAssertFalse(SettingsSection.performance.items.contains(.mtpCohorts))
        let search = SettingsSearch(query: "cohorts")
        XCTAssertFalse(search.matches(SettingsGroupID.batching))
        XCTAssertFalse(search.hasMatches(.performance))
    }

    func testOverdriveIsACoolingTierAndItsReadingSitsUnderTheFanControl() {
        XCTAssertTrue(SettingsItem.overdriveMode.isOffered)
        XCTAssertEqual(SettingsItem.overdriveMode.section, .cooling)
        XCTAssertEqual(SettingsItem.overdriveMode.group, .fans)
        // Overdrive is the top tier of the fan control (Default | Smart |
        // Max | Overdrive); its row is what the engine reports back. The
        // Model page keeps the mode, its drafter and the n-gram table.
        XCTAssertEqual(SettingsGroupID.modelMode.items, [.computeMode, .fasterDrafter, .ngramTable])
        XCTAssertEqual(SettingsItem.overdriveMode.label, "Overdrive")
        XCTAssertEqual(SettingsGroupID.fans.items, [.fanMode, .overdriveMode, .thermalPolling])
        XCTAssertEqual(SettingsSection.cooling.items, [.fanMode, .overdriveMode, .thermalPolling])
    }

    func testOverdriveHelpSaysWhatItDoesAndClaimsNoGPUClock() throws {
        let caption = try XCTUnwrap(SettingsItem.overdriveMode.caption)
        XCTAssertTrue(caption.contains("Pins fans at full speed"), caption)
        XCTAssertTrue(caption.contains("High Power Mode on AC and battery"), caption)
        XCTAssertFalse(caption.contains("on AC power"), caption)
        XCTAssertTrue(caption.contains("Works the same on Default and S-Mode"), caption)
        XCTAssertTrue(caption.contains("macOS still manages GPU clocks"), caption)
        XCTAssertTrue(caption.contains("Applies when MTPLX restarts"), caption)
        // Overdrive manages fans and power. It states honestly that macOS still
        // manages GPU clocks, and never claims to set, lock, or overclock them.
        let wording = [caption] + MTPLXOverdriveMode.allCases.map(\.help)
        for text in wording {
            let lowered = text.lowercased()
            for claim in ["mhz", "tier", "overclock", "sets the clock", "holds the clock", "locks the", "locked"] {
                XCTAssertFalse(lowered.contains(claim), "\(claim) in: \(text)")
            }
        }
        XCTAssertEqual(MTPLXOverdriveMode.off.help, "Apple's own cooling and power. Nothing is changed.")
        XCTAssertTrue(MTPLXOverdriveMode.max.help.contains("High Power Mode on AC and battery"))
        XCTAssertTrue(MTPLXOverdriveMode.max.help.contains("macOS still manages GPU clocks"))
        XCTAssertFalse(MTPLXOverdriveMode.max.help.contains("Steps back on its own"))
    }

    func testOverdriveIsFoundByTheWordsAUserWouldType() {
        for query in ["overdrive", "Overdrive", "fan", "fans", "thermal", "heat", "high power", "cooling"] {
            XCTAssertTrue(SettingsSearch(query: query).matches(.overdriveMode), query)
        }
        for query in ["mhz", "overclock"] {
            XCTAssertFalse(SettingsSearch(query: query).matches(.overdriveMode), query)
        }
        let search = SettingsSearch(query: "overdrive")
        XCTAssertTrue(search.hasMatches(.cooling))
        XCTAssertTrue(search.matches(SettingsGroupID.fans))
        XCTAssertTrue(search.matches(.fanMode), "the control that picks Overdrive")
        XCTAssertFalse(search.matches(.thermalPolling), "the search lands on Overdrive, not on every row beside it")
        XCTAssertFalse(search.matches(.computeMode))
        for section in SettingsSection.allCases where section != .cooling {
            XCTAssertFalse(search.hasMatches(section), "\(section)")
        }
        // "thermal" finds every row that is about heat.
        XCTAssertTrue(SettingsSearch(query: "thermal").matches(.fanMode))
        XCTAssertTrue(SettingsSearch(query: "thermal").matches(.thermalPolling))
    }

    func testModelControlLabelsAreTranslated() {
        L10n.activate(.german)
        XCTAssertEqual(SettingsItem.overdriveMode.label, "Overdrive")
        XCTAssertEqual(SettingsGroupID.advancedModel.title, "Erweiterte Einstellungen")
        XCTAssertEqual(SettingsItem.ngramTable.label, "N-Gramm-Tabelle")
        XCTAssertTrue(SettingsSearch(query: "N-Gramm-Tabelle").matches(.ngramTable))
        L10n.activate(.english)
    }

    func testEmptySearchShowsEverything() {
        let search = SettingsSearch(query: "   ")
        XCTAssertFalse(search.isActive)
        XCTAssertTrue(SettingsItem.allCases.allSatisfy(search.matches))
    }

    func testSearchFindsSettingsByLabelKeywordAndGroup() {
        XCTAssertTrue(SettingsSearch(query: "port").matches(.hostPort))
        XCTAssertTrue(SettingsSearch(query: "PORT").matches(.hostPort), "case-insensitive")
        XCTAssertTrue(SettingsSearch(query: "swap").matches(.allowSwap))
        XCTAssertTrue(SettingsSearch(query: "ssd").matches(.ssdMaxSize))
        XCTAssertTrue(SettingsSearch(query: "fan").matches(.fanMode))
        // Group and section titles count: "Persistent Cache (SSD)".
        XCTAssertTrue(SettingsSearch(query: "persistent").matches(.ssdFolder))
        // Every word must match somewhere in the row.
        XCTAssertTrue(SettingsSearch(query: "ssd size").matches(.ssdMaxSize))
        XCTAssertFalse(SettingsSearch(query: "ssd size").matches(.ramTotalCap))
        XCTAssertFalse(SettingsSearch(query: "zzzz").matches(.hostPort))
    }

    func testSidebarAndGroupVisibilityFollowTheSearch() {
        let search = SettingsSearch(query: "port")
        XCTAssertTrue(search.hasMatches(.clients))
        XCTAssertFalse(search.hasMatches(.cooling))
        XCTAssertTrue(search.matches(SettingsGroupID.connection))
        let none = SettingsSearch(query: "zzzz")
        for section in SettingsSection.allCases {
            XCTAssertFalse(none.hasMatches(section))
        }
        XCTAssertFalse(none.matches(SettingsGroupID.connection))
        let all = SettingsSearch(query: "")
        XCTAssertTrue(SettingsSection.allCases.allSatisfy(all.hasMatches))
    }

    func testSearchForAHiddenCacheRowShowsThePolicyThatRevealsIt() {
        // The SSD size row shows only once the SSD cache is on; its policy
        // row must show for the same search, or the group would be empty.
        let search = SettingsSearch(query: "ssd size")
        XCTAssertTrue(search.matches(.ssdMaxSize))
        XCTAssertTrue(search.matches(.ssdPolicy))
        XCTAssertFalse(search.matches(.ramPolicy))
        XCTAssertTrue(SettingsSearch(query: "entries").matches(.ramPolicy))
    }

    func testSearchWorksInTheActiveLanguage() {
        L10n.activate(.german)
        // "Speicherlimit" is the German label of Memory limit.
        XCTAssertTrue(SettingsSearch(query: "Speicherlimit").matches(.memoryLimit))
    }

    func testSettingsLeavesTheBottomBarButKeepsItsShortcutCase() {
        XCTAssertFalse(AppTab.barTabs.contains(.settings))
        XCTAssertTrue(AppTab.allCases.contains(.settings))
        XCTAssertEqual(AppTab.barTabs, [.live, .activity, .system, .forge])
    }

    @MainActor
    func testGearOpensSettingsAndTakesYouBackWhereYouWere() {
        let router = AppRouter()
        let previousSection = router.settingsSection
        let previousTab = router.selection
        defer {
            router.settingsSection = previousSection
            router.selection = previousTab
        }
        router.select(.system)
        router.toggleSettings()
        XCTAssertEqual(router.selection, .settings)
        router.toggleSettings()
        XCTAssertEqual(router.selection, .system)
        router.openSettings(section: .cooling)
        XCTAssertEqual(router.selection, .settings)
        XCTAssertEqual(router.settingsSection, .cooling)
    }

    @MainActor
    func testNextAndPreviousTabCycleTheDashboardsOnly() {
        let router = AppRouter()
        let previousTab = router.selection
        defer { router.selection = previousTab }
        router.select(.forge)
        router.nextTab()
        XCTAssertEqual(router.selection, .live, "wraps past Forge without stopping at Settings")
        router.previousTab()
        XCTAssertEqual(router.selection, .forge)
        // From Settings, the step starts at the dashboard Settings came from.
        router.select(.activity)
        router.openSettings()
        router.nextTab()
        XCTAssertEqual(router.selection, .system)
    }

    /// A footer naming a command in backticks shows the command, set in
    /// code style, and never the backticks themselves.
    func testFooterDrawsCommandsInCodeStyleWithoutBackticks() {
        let footer = SettingsGroup<EmptyView>.inlineMarkdown("Run `mtplx clients` to see them.")
        XCTAssertEqual(String(footer.characters), "Run mtplx clients to see them.")
        let code = footer.runs.filter { $0.inlinePresentationIntent == .code }
        XCTAssertEqual(code.map { String(footer[$0.range].characters) }, ["mtplx clients"])
        // Plain text stays exactly as written.
        let plain = "To stop or restart the model, use the play button in the top bar."
        XCTAssertEqual(String(SettingsGroup<EmptyView>.inlineMarkdown(plain).characters), plain)
    }
}
