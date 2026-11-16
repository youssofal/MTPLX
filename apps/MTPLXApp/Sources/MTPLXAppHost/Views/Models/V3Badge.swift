import MTPLXAppCore
import SwiftUI

/// The boxed red "V3" on a model card: MTPLX's Metal engine serves this
/// model on this Mac (`DetectedHardware.nativeEngineServes`, from the checks
/// the engine itself makes before it serves).
struct V3Badge: View {
    var body: some View {
        Text(verbatim: "V3")
            .font(.system(size: 9, weight: .heavy, design: .rounded))
            .tracking(0.4)
            .foregroundStyle(Brand.danger)
            .padding(.horizontal, 4)
            .padding(.vertical, 1)
            .overlay(
                RoundedRectangle(cornerRadius: 3, style: .continuous)
                    .strokeBorder(Brand.danger, lineWidth: 1)
            )
            .fixedSize()
            .help(tr("MTPLX's Metal engine serves this model on this Mac."))
            .accessibilityLabel(tr("Served by the V3 Metal engine"))
    }
}
