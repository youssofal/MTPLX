import SwiftUI
import MTPLXAppCore

// MARK: - MenuBarMiniGauge
//
// The speed in the menu bar's quick controls: the live decode speed in large
// digits while a request decodes, a dash otherwise (the header beside it says
// what the engine is doing). Same reading as the status item
// (`MenuBarReadout.reading`), so the two never disagree. It was the Live
// tab's dial drawn at 96 points, which that dial was never laid out for: its
// scale labels ran over the number, and its scale and peak marker followed an
// older version of the dial.

struct MenuBarMiniGauge: View {
    @EnvironmentObject private var backend: MTPLXBackendStore

    var body: some View {
        let reading = MenuBarReadout.reading(
            decode: backend.headlineDecode,
            state: backend.daemonState,
            decoding: backend.inFlight.contains { $0.hasDecodeProgress }
        )
        VStack(spacing: 2) {
            Text(reading.decodeTokS.map { String($0) } ?? "—")
                .font(.system(size: 34, weight: .heavy, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(Brand.textHighlight.opacity(reading.decodeTokS == nil ? 0.35 : 1))
            Text(tr("tok/s"))
                .font(.system(size: 10, weight: .heavy, design: .monospaced))
                .tracking(1.5)
                .foregroundStyle(Brand.textHighlight.opacity(0.6))
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }
}
