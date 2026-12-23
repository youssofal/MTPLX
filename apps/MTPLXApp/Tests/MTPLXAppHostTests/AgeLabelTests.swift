import XCTest
@testable import MTPLXAppHost

@MainActor
final class AgeLabelTests: XCTestCase {
    /// "12s ago" counts by itself, and only for someone: no tick with no
    /// label on screen, none while the app cannot be seen.
    func testTheClockTicksOnlyWhileALabelIsOnScreenAndTheAppCanBeSeen() {
        let clock = AgeClock()
        var visible = true
        clock.appIsVisible = { visible }
        XCTAssertFalse(clock.isTicking)

        clock.readerAppeared()
        clock.readerAppeared()
        XCTAssertTrue(clock.isTicking)

        visible = false
        clock.retime()
        XCTAssertFalse(clock.isTicking, "minimized, hidden or covered")
        visible = true
        clock.retime()
        XCTAssertTrue(clock.isTicking)

        clock.readerDisappeared()
        XCTAssertTrue(clock.isTicking, "one label is still on screen")
        clock.readerDisappeared()
        XCTAssertFalse(clock.isTicking)
    }

    func testATickMovesTheClock() {
        let clock = AgeClock()
        clock.appIsVisible = { true }
        let before = clock.now
        clock.readerAppeared()
        let ticked = expectation(description: "the clock moved")
        let watch = clock.$now.dropFirst().sink { now in
            if now > before { ticked.fulfill() }
        }
        wait(for: [ticked], timeout: 3)
        watch.cancel()
        clock.readerDisappeared()
    }
}
