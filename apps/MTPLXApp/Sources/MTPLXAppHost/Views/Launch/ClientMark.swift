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
// as a few strokes, so Claude Code reads as its spark, Codex as its blossom,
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

    /// The Claude spark as an outline: one closed line around eight rays of
    /// uneven length, open in the middle. (Eleven stroked rays meeting at the
    /// centre read as a solid burst, heavier than the line marks beside it.)
    private static func spark(_ u: UnitCanvas) -> Path {
        let tips: [CGFloat] = [0.45, 0.40, 0.44, 0.39, 0.45, 0.41, 0.43, 0.39]
        let jitter: [CGFloat] = [0, 5, -4, 3, -5, 4, -3, 2]  // degrees off the even spacing
        let valley: CGFloat = 0.18
        let count = tips.count
        func angle(_ index: Int) -> CGFloat {
            (-90 + CGFloat(index) * 360 / CGFloat(count) + jitter[index % count]) * .pi / 180
        }
        var path = Path()
        for index in 0..<count {
            let tip = angle(index)
            let between = (tip + angle(index + 1)) / 2
            let tipPoint = u.point(0.5 + cos(tip) * tips[index], 0.5 + sin(tip) * tips[index])
            if index == 0 {
                path.move(to: tipPoint)
            } else {
                path.addLine(to: tipPoint)
            }
            path.addLine(to: u.point(0.5 + cos(between) * valley, 0.5 + sin(between) * valley))
        }
        path.closeSubpath()
        return path
    }

    /// The Codex blossom as an outline: one line around six round petals
    /// overlapping in a ring. (Six stroked links filled in at menu sizes and
    /// read as a solid shape.)
    private static func knot(_ u: UnitCanvas) -> Path {
        let ring: CGFloat = 0.25   // petal centres' distance from the middle
        let petal: CGFloat = 0.15  // petal radius
        // Where neighbouring petals cross on the outside, as an angle from a
        // petal's own centre: the outline runs from one crossing to the next.
        let crossing = ring * cos(.pi / 6) + sqrt(petal * petal - pow(ring * sin(.pi / 6), 2))
        let span = atan2(crossing * sin(.pi / 6), crossing * cos(.pi / 6) - ring)
        let steps = 18
        var path = Path()
        for index in 0..<6 {
            let direction = (CGFloat(index) * 60 - 90) * .pi / 180
            let centre = CGPoint(x: 0.5 + cos(direction) * ring, y: 0.5 + sin(direction) * ring)
            for step in 0...steps {
                let a = direction - span + 2 * span * CGFloat(step) / CGFloat(steps)
                let point = u.point(centre.x + cos(a) * petal, centre.y + sin(a) * petal)
                if index == 0 && step == 0 {
                    path.move(to: point)
                } else {
                    path.addLine(to: point)
                }
            }
        }
        path.closeSubpath()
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
}
