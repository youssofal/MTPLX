import AppKit
import MTPLXAppCore
import SwiftUI

/// The icon an installed app ships, read from its bundle on disk at run
/// time. MTPLX never carries another company's artwork: a client or a
/// terminal shows its own icon when it is installed and a plain symbol when
/// it is not. Views ask from the main actor, which owns both caches.
@MainActor
enum InstalledAppIcons {
    private static let icons = NSCache<NSString, NSImage>()

    /// The bundle id of a launch target's own desktop app.
    static func bundleIdentifier(for target: LaunchTarget) -> String? {
        switch target {
        case .openCode: return "ai.opencode.desktop"
        case .hermes: return HermesIntegration.desktopBundleIdentifier
        case .codex: return CodexDesktopIntegration.bundleIdentifier
        case .claudeCode: return ClaudeDesktopIntegration.bundleIdentifier
        default: return nil
        }
    }

    private static var paths: [LaunchTarget: (path: String?, at: Date)] = [:]

    /// Where a launch target's own desktop app is installed, if it is.
    /// Asked of LaunchServices at most every 30 s per target, since rows
    /// redraw on every hover.
    static func appPath(for target: LaunchTarget, now: Date = Date()) -> String? {
        guard let bundleID = bundleIdentifier(for: target) else { return nil }
        if let known = paths[target], now.timeIntervalSince(known.at) < 30 {
            return known.path
        }
        let path = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleID)?.path
        paths[target] = (path, now)
        return path
    }

    /// The app's icon at `points` (it carries every resolution), or nil
    /// when nothing is at `path`.
    static func icon(atPath path: String, points: CGFloat) -> NSImage? {
        let key = "\(points)|\(path)" as NSString
        if let cached = icons.object(forKey: key) { return cached }
        guard FileManager.default.fileExists(atPath: path),
              let image = NSWorkspace.shared.icon(forFile: path).copy() as? NSImage
        else { return nil }
        image.size = NSSize(width: points, height: points)
        icons.setObject(image, forKey: key)
        return image
    }
}

/// An installed app's own icon, or `symbol` when it is not installed.
struct AppIconImage: View {
    let path: String?
    let symbol: String
    var size: CGFloat = 16
    var symbolTint: Color = Brand.typeSecondary

    var body: some View {
        if let path, let image = InstalledAppIcons.icon(atPath: path, points: size) {
            Image(nsImage: image)
                .frame(width: size, height: size)
                .accessibilityHidden(true)
        } else {
            Image(systemName: symbol)
                .font(.system(size: size * 0.8, weight: .regular))
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(symbolTint)
                .frame(width: size, height: size)
                .accessibilityHidden(true)
        }
    }
}
