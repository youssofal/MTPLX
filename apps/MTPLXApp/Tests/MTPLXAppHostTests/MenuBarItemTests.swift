import Combine
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The menu bar item (#692): what its switch announces, its default, and
/// what its readout shows.
final class MenuBarItemTests: XCTestCase {
    private static let key = "mtplx.app.menuBarItem"
    private var savedSwitch: Any?

    override func setUp() {
        super.setUp()
        savedSwitch = UserDefaults.standard.object(forKey: Self.key)
    }

    override func tearDown() {
        if let savedSwitch {
            UserDefaults.standard.set(savedSwitch, forKey: Self.key)
        } else {
            UserDefaults.standard.removeObject(forKey: Self.key)
        }
        super.tearDown()
    }

    /// Why the Scene's binding to the switch writes only on a change
    /// (`MTPLXApp.menuBarItemInserted`): ThemeStore announces a write even
    /// of the value it already holds (five announcements for this one write
    /// when first run, 16 November), and the Scene observes ThemeStore.
    @MainActor
    func testThemeStoreAnnouncesAWriteOfTheValueItHolds() {
        let store = ThemeStore()
        var announcements = 0
        let subscription = store.objectWillChange.sink { _ in announcements += 1 }
        store.showMenuBarItem = store.showMenuBarItem
        subscription.cancel()
        XCTAssertGreaterThan(announcements, 0)
    }

    /// Off until it costs nothing during a decode (Theme.swift says why).
    @MainActor
    func testTheItemIsOffForANewUser() {
        UserDefaults.standard.removeObject(forKey: Self.key)
        XCTAssertFalse(ThemeStore().showMenuBarItem)
    }

    /// The number beside the glyph means "decoding now": a running engine
    /// with a live reading while a request in flight has tokens out. A held
    /// reading, the engine's own warm-up (no request in flight), a stopping
    /// engine or a reading that is not a speed shows the glyph alone.
    @MainActor
    func testTheReadoutShowsASpeedOnlyWhileARunningEngineDecodes() {
        XCTAssertEqual(
            MenuBarReadout.reading(decode: .live(85.4), state: .running, decoding: true),
            MenuBarReadout.Reading(state: .running, decodeTokS: 85)
        )
        XCTAssertNil(MenuBarReadout.reading(decode: .live(31), state: .running, decoding: false).decodeTokS)
        XCTAssertNil(
            MenuBarReadout.reading(
                decode: .held(value: 85.4, completedAt: Date()), state: .running, decoding: true
            ).decodeTokS
        )
        XCTAssertNil(MenuBarReadout.reading(decode: .absent, state: .running, decoding: true).decodeTokS)
        XCTAssertNil(MenuBarReadout.reading(decode: .live(0.2), state: .running, decoding: true).decodeTokS)
        XCTAssertNil(MenuBarReadout.reading(decode: .live(.nan), state: .running, decoding: true).decodeTokS)
        XCTAssertEqual(
            MenuBarReadout.reading(decode: .live(85.4), state: .stopping, decoding: true),
            MenuBarReadout.Reading(state: .stopping, decodeTokS: nil)
        )
        XCTAssertEqual(MenuBarReadout.reading(decode: .absent, state: .stopped, decoding: false).state, .stopped)
    }
}
