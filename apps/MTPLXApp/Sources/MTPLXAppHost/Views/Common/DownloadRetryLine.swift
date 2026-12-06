import SwiftUI
import MTPLXAppCore

// MARK: - DownloadRetryLine
//
// What a download shows while the CLI waits to try a dropped transfer
// again: a turning arrow and a countdown, in the quiet secondary tone. It
// takes the place of the speed and the ETA and never wears the warning or
// danger color: nothing has failed, nothing was lost, and there is nothing
// to press. The bytes already on disk stay, and the transfer resumes from
// them. Only when the CLI has spent every retry does the view above this
// one show a failure.

struct DownloadRetryLine: View {
    static let identifier = "download.retrying"

    let retry: DownloadRetry

    var body: some View {
        // The CLI sends one event per retry; the clock here only counts
        // the announced wait down between them.
        TimelineView(.periodic(from: .now, by: 1)) { context in
            Label(retry.statusLine(at: context.date), systemImage: "arrow.triangle.2.circlepath")
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(Brand.typeSecondary)
                .monospacedDigit()
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityIdentifier(Self.identifier)
    }
}
