import MTPLXAppCore
import SwiftUI

/// The boxed red "V3" on a model card: MTPLX's Metal engine serves this
/// model on this Mac (`DetectedHardware.nativeEngineServes`, from the checks
/// the engine itself makes before it serves).
struct V3Badge: View {
    var body: some View {
        Text(verbatim: "V3")
            .font(.system(size: 10, weight: .black, design: .rounded))
            .offset(x: 0.5) // Center the visible glyphs within their unequal side bearings.
            .frame(width: 25, height: 15)
            .overlay {
                RoundedRectangle(cornerRadius: 3, style: .continuous)
                    .strokeBorder(lineWidth: 1.5)
            }
            .foregroundStyle(Brand.nativeEngineBadge)
            .help(tr("MTPLX's Metal engine serves this model on this Mac."))
            .accessibilityLabel(tr("Served by the V3 Metal engine"))
    }
}
