import AppKit
import SwiftUI

// MARK: - AgeLabel
//
// "12s ago" beside a session. An idle engine announces a snapshot only once
// in 15 seconds, so a label drawn with its page would step in fifteens.
// The label keeps time itself: one shared clock ticks once a second, only
// while a label that reads it is on screen and the app can be seen
// (not minimized, hidden or fully covered), and a tick wakes the labels and
// nothing else.

struct AgeLabel: View {
    /// When the thing was last used, in seconds since 1970.
    let since: Double
    @ObservedObject private var clock = AgeClock.shared

    var body: some View {
        Text(Format.relative(from: max(0, clock.now.timeIntervalSince1970 - since)))
            .onAppear { clock.readerAppeared() }
            .onDisappear { clock.readerDisappeared() }
    }
}

@MainActor
final class AgeClock: ObservableObject {
    static let shared = AgeClock()

    @Published private(set) var now = Date()
    private(set) var isTicking = false
    private var readers = 0
    private var timer: Timer?
    private var occlusion: NSObjectProtocol?
    /// Whether the app can be seen. Replaced in tests, which have no window.
    var appIsVisible: () -> Bool = { NSApp?.occlusionState.contains(.visible) ?? false }

    func readerAppeared() {
        readers += 1
        retime()
    }

    func readerDisappeared() {
        readers = max(0, readers - 1)
        retime()
    }

    /// Start or stop the tick to match who is looking.
    func retime() {
        if occlusion == nil {
            occlusion = NotificationCenter.default.addObserver(
                forName: NSApplication.didChangeOcclusionStateNotification,
                object: nil,
                queue: .main
            ) { [weak self] _ in
                MainActor.assumeIsolated { self?.retime() }
            }
        }
        let wanted = readers > 0 && appIsVisible()
        guard wanted != isTicking else { return }
        isTicking = wanted
        timer?.invalidate()
        timer = nil
        guard wanted else { return }
        now = Date()
        let timer = Timer(timeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.now = Date() }
        }
        timer.tolerance = 0.1
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }
}
