import AppKit
import MTPLXAppCore
import SwiftUI

struct ClientMark: View {
    let target: LaunchTarget
    var size: CGFloat = 18
    var tint: Color = Brand.typeBody

    var body: some View {
        Image(nsImage: ClientMarkImages.templateImage(for: target, size: size))
            .renderingMode(.template)
            .foregroundStyle(tint)
            .frame(width: size, height: size)
            .accessibilityHidden(true)
    }
}

/// A plain SF Symbol at the marks' size, weight and tint: terminals in
/// Settings' Where clients open, and any row that is not a client.
struct ClientSymbol: View {
    let systemImage: String
    var size: CGFloat = 16
    var tint: Color = Brand.typeBody

    var body: some View {
        Image(systemName: systemImage)
            .font(.system(size: size * 0.8, weight: .regular))
            .symbolRenderingMode(.monochrome)
            .foregroundStyle(tint)
            .frame(width: size, height: size)
            .accessibilityHidden(true)
    }
}

/// SwiftUI rows and AppKit menus share the same monochrome artwork.
@MainActor
enum ClientMarkImages {
    private static var templates: [LaunchTarget: [CGFloat: NSImage]] = [:]

    static func artworkURL(for target: LaunchTarget) -> URL? {
        let name: String
        switch target {
        case .pi: name = "PiMark"
        case .openCode: name = "OpenCodeMark"
        case .hermes: name = "HermesLogo"
        case .claudeCode: name = "ClaudeMark"
        case .codex: name = "ChatGPTMark"
        case .deepseekHarness: name = "DeepSeekMark"
        default: return nil
        }
        return Bundle.main.url(forResource: name, withExtension: "png")
            ?? Bundle.module.url(forResource: name, withExtension: "png")
    }

    static func templateImage(for target: LaunchTarget, size: CGFloat = 16) -> NSImage {
        if let cached = templates[target]?[size] { return cached }
        let frame = NSSize(width: size, height: size)
        let image: NSImage
        if let url = artworkURL(for: target), let artwork = NSImage(contentsOf: url) {
            let height = target == .openCode ? size * 15 / 16 : size
            let scale = height / max(artwork.size.width, artwork.size.height)
            let fitted = NSSize(width: artwork.size.width * scale, height: artwork.size.height * scale)
            image = NSImage(size: frame, flipped: false) { bounds in
                let rect = NSRect(x: bounds.midX - fitted.width / 2, y: bounds.midY - fitted.height / 2,
                                  width: fitted.width, height: fitted.height)
                artwork.draw(in: rect)
                return true
            }
        } else {
            let symbol = NSImage(systemSymbolName: target.systemImage, accessibilityDescription: nil)
            image = symbol?.withSymbolConfiguration(.init(pointSize: size * 0.8, weight: .regular))
                ?? symbol ?? NSImage(size: frame)
        }
        image.isTemplate = true
        templates[target, default: [:]][size] = image
        return image
    }
}
