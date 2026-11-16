import Combine
import SwiftUI
import MTPLXAppCore

// MARK: - MenuBarReadout
//
// What the menu bar shows: the engine's state as the glyph, and the live
// decode speed while a request decodes. The label observes only this, never
// the backend store, which publishes several times a second during a
// decode: the reading changes at most once a second, only when the shown
// number or state changes, and not at all while nothing decodes, so the
// status item costs nothing on an idle Mac and one small redraw a second
// during a decode.

@MainActor
final class MenuBarReadout: ObservableObject {
    struct Reading: Equatable {
        var state: DaemonStateKind
        /// Whole tokens per second of a decode in progress; nil otherwise.
        var decodeTokS: Int?
    }

    @Published private(set) var reading = Reading(state: .stopped, decodeTokS: nil)
    private var subscription: AnyCancellable?

    func attach(to backend: MTPLXBackendStore) {
        guard subscription == nil else { return }
        subscription = backend.$headlineDecode
            .combineLatest(backend.$daemonState, backend.$inFlight)
            .map { decode, state, inFlight in
                Self.reading(
                    decode: decode,
                    state: state,
                    decoding: inFlight.contains { $0.hasDecodeProgress }
                )
            }
            .removeDuplicates()
            .throttle(for: .seconds(1), scheduler: RunLoop.main, latest: true)
            .sink { [weak self] reading in
                guard let self, self.reading != reading else { return }
                self.reading = reading
            }
    }

    /// The number in the menu bar means "decoding now": a running engine,
    /// a live reading, and a user's request in flight with tokens out (the
    /// same gate as the gauges, so the engine's own warm-up reading never
    /// shows). A held reading, the last turn's speed, is not shown.
    static func reading(decode: HeadlineDecodeReading, state: DaemonState, decoding: Bool) -> Reading {
        let kind = state.kind
        guard kind == .running, decoding, case .live(let value) = decode, value.isFinite, value >= 0.5 else {
            return Reading(state: kind, decodeTokS: nil)
        }
        return Reading(state: kind, decodeTokS: Int(value.rounded()))
    }
}

// MARK: - MenuBarLabel
//
// The status item: a glyph whose shape tracks the engine (running, starting,
// degraded, stopped; menu bar icons are template-rendered, so state reads
// from the shape, not the colour), and the decode speed beside it while a
// request decodes.

struct MenuBarLabel: View {
    @ObservedObject var readout: MenuBarReadout

    var body: some View {
        let reading = readout.reading
        Group {
            if let tokS = reading.decodeTokS {
                Label {
                    Text(tr("%@ tok/s", String(tokS)))
                        .monospacedDigit()
                } icon: {
                    Image(systemName: Self.iconName(reading.state))
                }
                .labelStyle(.titleAndIcon)
            } else {
                Image(systemName: Self.iconName(reading.state))
            }
        }
        .accessibilityLabel(tr("MTPLX — %@", reading.state.label))
    }

    static func iconName(_ state: DaemonStateKind) -> String {
        switch state {
        case .running:
            return "bolt.fill"
        case .starting, .warming, .stopping:
            return "bolt"
        case .degraded, .crashed:
            return "bolt.trianglebadge.exclamationmark"
        case .stopped:
            return "bolt.slash.fill"
        }
    }
}
