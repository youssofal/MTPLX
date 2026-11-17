import AppKit
import MTPLXAppCore
import SwiftUI

// MARK: - ClientMark
//
// Every client row (the Start menu, the launch popover, Settings' Where
// clients open, handoff notices) shows its client as one glyph in MTPLX's
// own style: a single-colour outline at one stroke weight, tinted like the
// text beside it (near-white on jet, ink on cream). No other company's
// artwork and no brand colour is drawn: each client's mark is redrawn here
// as a few strokes, so Claude Code reads as its spark, Codex as its knot,
// OpenCode as its framed square, Hermes as its bobbed head, DeepSeek
// Harness as its whale, and the targets that are MTPLX's own (Chat, Web UI,
// Benchmark, Other) and Pi keep their SF Symbol, drawn in the same tint and
// weight.

struct ClientMark: View {
    let target: LaunchTarget
    var size: CGFloat = 18
    var tint: Color = Brand.typeBody

    var body: some View {
        Group {
            if let shape = ClientMarkShape(target: target) {
                shape.stroke(
                    tint,
                    style: StrokeStyle(
                        lineWidth: ClientMarkShape.lineWidth(for: size),
                        lineCap: .round,
                        lineJoin: .round
                    )
                )
            } else {
                Image(systemName: target.systemImage)
                    .font(.system(size: size * 0.8, weight: .regular))
                    .symbolRenderingMode(.monochrome)
                    .foregroundStyle(tint)
            }
        }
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

// MARK: - ClientMarkShape
//
// The drawn marks, in a unit square (y down) scaled into the frame. Strokes
// only, round caps and joins, so every mark carries the same weight as an
// SF Symbol at regular weight beside it.

enum ClientMarkShape: Shape {
    case claudeSpark
    case knot
    case framedSquare
    case bobbedHead
    case whale

    init?(target: LaunchTarget) {
        switch target {
        case .claudeCode: self = .claudeSpark
        case .codex: self = .knot
        case .openCode: self = .framedSquare
        case .hermes: self = .bobbedHead
        case .deepseekHarness: self = .whale
        default: return nil
        }
    }

    /// The stroke an SF Symbol of regular weight has at this point size.
    static func lineWidth(for size: CGFloat) -> CGFloat {
        max(1, (size * 7.5).rounded() / 100)
    }

    func path(in rect: CGRect) -> Path {
        let side = min(rect.width, rect.height)
        let origin = CGPoint(x: rect.midX - side / 2, y: rect.midY - side / 2)
        let unit = UnitCanvas(origin: origin, side: side)
        switch self {
        case .claudeSpark: return Self.spark(unit)
        case .knot: return Self.knot(unit)
        case .framedSquare: return Self.framedSquare(unit)
        case .bobbedHead: return Self.bob(unit)
        case .whale: return Self.whale(unit)
        }
    }

    /// A whale swimming left with its tail raised behind it, like the
    /// DeepSeek mark.
    private static func whale(_ u: UnitCanvas) -> Path {
        var path = Path()
        // Back: from the snout over the head to the root of the tail.
        path.move(to: u.point(0.06, 0.62))
        path.addCurve(
            to: u.point(0.66, 0.52),
            control1: u.point(0.08, 0.30),
            control2: u.point(0.48, 0.26)
        )
        // The tail stalk curling up over the back...
        path.addCurve(
            to: u.point(0.80, 0.18),
            control1: u.point(0.74, 0.46),
            control2: u.point(0.80, 0.30)
        )
        // ...into two broad flukes.
        path.move(to: u.point(0.80, 0.18))
        path.addQuadCurve(to: u.point(0.66, 0.08), control: u.point(0.70, 0.18))
        path.move(to: u.point(0.80, 0.18))
        path.addQuadCurve(to: u.point(0.95, 0.12), control: u.point(0.90, 0.20))
        // Belly: from the tail root, round under the body, to the snout.
        path.move(to: u.point(0.66, 0.52))
        path.addCurve(
            to: u.point(0.06, 0.62),
            control1: u.point(0.62, 0.88),
            control2: u.point(0.16, 0.90)
        )
        // Mouth and eye.
        path.move(to: u.point(0.07, 0.66))
        path.addQuadCurve(to: u.point(0.30, 0.68), control: u.point(0.18, 0.72))
        path.addEllipse(in: u.rect(CGRect(x: 0.25, y: 0.48, width: 0.06, height: 0.06)))
        return path
    }

    /// Rays of uneven length from one centre, like the Claude spark.
    private static func spark(_ u: UnitCanvas) -> Path {
        let lengths: [CGFloat] = [0.46, 0.37, 0.44, 0.34, 0.46, 0.39, 0.43, 0.35, 0.45, 0.38, 0.42]
        let jitter: [CGFloat] = [0, 4, -3, 2, -4, 3, -2, 4, -3, 2, -1]
        var path = Path()
        for (index, length) in lengths.enumerated() {
            let degrees = -90 + CGFloat(index) * 360 / CGFloat(lengths.count) + jitter[index]
            let angle = degrees * .pi / 180
            let direction = CGPoint(x: cos(angle), y: sin(angle))
            path.move(to: u.point(0.5 + direction.x * 0.07, 0.5 + direction.y * 0.07))
            path.addLine(to: u.point(0.5 + direction.x * length, 0.5 + direction.y * length))
        }
        return path
    }

    /// Six rounded links turning around a hexagonal centre, like the Codex
    /// knot.
    private static func knot(_ u: UnitCanvas) -> Path {
        var path = Path()
        let offset: CGFloat = 0.165  // each link's axis passes this far from the centre
        let halfWidth: CGFloat = 0.085
        let inner: CGFloat = -0.07    // where a link starts along its axis
        let outer: CGFloat = 0.29     // where it ends
        for index in 0..<6 {
            let angle = (CGFloat(index) * 60 - 90) * .pi / 180
            let along = CGPoint(x: cos(angle), y: sin(angle))
            let across = CGPoint(x: -along.y, y: along.x)
            let start = CGPoint(x: 0.5 + across.x * offset + along.x * inner,
                                y: 0.5 + across.y * offset + along.y * inner)
            let end = CGPoint(x: 0.5 + across.x * offset + along.x * outer,
                              y: 0.5 + across.y * offset + along.y * outer)
            path.addPath(u.capsule(from: start, to: end, radius: halfWidth))
        }
        return path
    }

    /// A 4:5 frame around an open window whose lower part is set off, like
    /// the OpenCode mark.
    private static func framedSquare(_ u: UnitCanvas) -> Path {
        var path = Path()
        let outer = CGRect(x: 0.20, y: 0.125, width: 0.60, height: 0.75)
        let border: CGFloat = 0.15
        let window = outer.insetBy(dx: border, dy: border)
        path.addRect(u.rect(outer))
        path.addRect(u.rect(window))
        let split = window.minY + window.height / 3
        path.move(to: u.point(window.minX, split))
        path.addLine(to: u.point(window.maxX, split))
        return path
    }

    /// A face under a bob of hair with a straight fringe, like the Hermes
    /// Agent mark.
    private static func bob(_ u: UnitCanvas) -> Path {
        var path = Path()
        // The hair: up from the left shoulder, over the crown, down to the
        // right shoulder, each end turned in.
        path.move(to: u.point(0.27, 0.84))
        path.addLine(to: u.point(0.15, 0.86))
        path.addCurve(
            to: u.point(0.50, 0.10),
            control1: u.point(0.06, 0.52),
            control2: u.point(0.18, 0.10)
        )
        path.addCurve(
            to: u.point(0.85, 0.86),
            control1: u.point(0.82, 0.10),
            control2: u.point(0.94, 0.52)
        )
        path.addLine(to: u.point(0.73, 0.84))
        // The fringe.
        path.move(to: u.point(0.27, 0.40))
        path.addQuadCurve(to: u.point(0.73, 0.40), control: u.point(0.50, 0.33))
        // The face below it, down to the chin.
        path.move(to: u.point(0.31, 0.42))
        path.addCurve(
            to: u.point(0.69, 0.42),
            control1: u.point(0.32, 0.88),
            control2: u.point(0.68, 0.88)
        )
        return path
    }
}

// MARK: - Menu images
//
// A menu (Settings' Where clients open is a pop-up button) draws only
// images, so the marks also come as template images: macOS tints a
// template like the menu's own text, white on a dark menu and black on a
// light one.

extension ClientMarkShape {
    @MainActor private static var templates: [String: NSImage] = [:]

    /// `target`'s mark as a template image, or its SF Symbol when it has
    /// no drawn mark.
    @MainActor
    static func templateImage(for target: LaunchTarget, size: CGFloat = 16) -> NSImage {
        let key = "\(target.rawValue)|\(size)"
        if let image = templates[key] { return image }
        let image: NSImage
        if let shape = ClientMarkShape(target: target) {
            image = NSImage(size: NSSize(width: size, height: size), flipped: true) { rect in
                guard let context = NSGraphicsContext.current?.cgContext else { return false }
                context.addPath(shape.path(in: rect).cgPath)
                context.setLineWidth(lineWidth(for: size))
                context.setLineCap(.round)
                context.setLineJoin(.round)
                context.setStrokeColor(NSColor.black.cgColor)
                context.strokePath()
                return true
            }
        } else {
            let symbol = NSImage(systemSymbolName: target.systemImage, accessibilityDescription: nil)
                ?? NSImage(size: NSSize(width: size, height: size))
            image = symbol.withSymbolConfiguration(.init(pointSize: size * 0.8, weight: .regular)) ?? symbol
        }
        image.isTemplate = true
        templates[key] = image
        return image
    }
}

/// Maps the marks' unit square onto the frame.
private struct UnitCanvas {
    let origin: CGPoint
    let side: CGFloat

    func point(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
        CGPoint(x: origin.x + x * side, y: origin.y + y * side)
    }

    func rect(_ unit: CGRect) -> CGRect {
        CGRect(
            x: origin.x + unit.minX * side,
            y: origin.y + unit.minY * side,
            width: unit.width * side,
            height: unit.height * side
        )
    }

    /// A capsule whose axis runs from `start` to `end` (unit coordinates).
    func capsule(from start: CGPoint, to end: CGPoint, radius: CGFloat) -> Path {
        let dx = end.x - start.x
        let dy = end.y - start.y
        let length = (dx * dx + dy * dy).squareRoot()
        let angle = atan2(dy, dx)
        let shape = Path(
            roundedRect: CGRect(x: -radius, y: -radius, width: length + 2 * radius, height: 2 * radius),
            cornerRadius: radius
        )
        let transform = CGAffineTransform(translationX: origin.x + start.x * side, y: origin.y + start.y * side)
            .rotated(by: angle)
            .scaledBy(x: side, y: side)
        return shape.applying(transform)
    }
}
