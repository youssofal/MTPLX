import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The client marks: every launch target has a one-colour glyph drawn in
/// MTPLX's style, inside its frame, and the menu copies are templates (so
/// macOS gives them the menu's own text colour, never a colour of theirs).
final class ClientMarkTests: XCTestCase {
    /// The clients the app draws a mark for; the rest keep an SF Symbol.
    func testEveryThirdPartyClientHasADrawnMark() {
        let drawn = LaunchTarget.allCases.filter { ClientMarkShape(target: $0) != nil }
        XCTAssertEqual(Set(drawn), [.claudeCode, .codex, .openCode, .hermes, .deepseekHarness])
        for target in LaunchTarget.allCases where ClientMarkShape(target: target) == nil {
            XCTAssertNotNil(
                NSImage(systemSymbolName: target.systemImage, accessibilityDescription: nil),
                "\(target) has neither a drawn mark nor an SF Symbol"
            )
        }
    }

    /// Each mark fills its frame without spilling out of it once stroked,
    /// at the sizes the rows use.
    func testMarksStayInsideTheirFrame() {
        for target in LaunchTarget.allCases {
            guard let shape = ClientMarkShape(target: target) else { continue }
            for size: CGFloat in [14, 16, 18, 22] {
                let frame = CGRect(x: 0, y: 0, width: size, height: size)
                let bounds = shape.path(in: frame).boundingRect
                let half = ClientMarkShape.lineWidth(for: size) / 2
                XCTAssertFalse(bounds.isEmpty, "\(target) draws nothing")
                XCTAssertGreaterThanOrEqual(bounds.minX - half, -0.01, "\(target) at \(size)")
                XCTAssertGreaterThanOrEqual(bounds.minY - half, -0.01, "\(target) at \(size)")
                XCTAssertLessThanOrEqual(bounds.maxX + half, size + 0.01, "\(target) at \(size)")
                XCTAssertLessThanOrEqual(bounds.maxY + half, size + 0.01, "\(target) at \(size)")
                // Big enough to read beside an SF Symbol of the same size.
                XCTAssertGreaterThan(max(bounds.width, bounds.height), size * 0.6, "\(target) at \(size)")
            }
        }
    }

    /// Menus draw images only: the copies there are templates, tinted by
    /// macOS like the menu's text, for every target.
    @MainActor
    func testMenuImagesAreTemplates() {
        for target in LaunchTarget.allCases {
            let image = ClientMarkShape.templateImage(for: target)
            XCTAssertTrue(image.isTemplate, "\(target)")
            XCTAssertGreaterThan(image.size.width, 0, "\(target)")
        }
    }

    /// The marks are drawn in one colour: rendered white on black, every
    /// pixel is a grey (no hue), and some pixels are lit.
    @MainActor
    func testMarksRenderInOneColour() throws {
        for target in LaunchTarget.allCases {
            let bitmap = try XCTUnwrap(Self.render(target, size: 36, tint: .white, background: .black))
            var lit = 0
            for y in 0..<bitmap.pixelsHigh {
                for x in 0..<bitmap.pixelsWide {
                    guard let colour = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { continue }
                    let spread = max(colour.redComponent, colour.greenComponent, colour.blueComponent)
                        - min(colour.redComponent, colour.greenComponent, colour.blueComponent)
                    XCTAssertLessThan(spread, 0.02, "\(target) has a coloured pixel at \(x),\(y)")
                    if colour.redComponent > 0.5 { lit += 1 }
                }
            }
            XCTAssertGreaterThan(lit, 20, "\(target) drew too little")
        }
    }

    /// Writes every mark at 18 and 36 points on the dark and light floors
    /// to `MTPLX_MARKS_OUT` for a person to look at; skipped without it.
    @MainActor
    func testWriteMarksForReview() throws {
        guard let folder = ProcessInfo.processInfo.environment["MTPLX_MARKS_OUT"] else {
            throw XCTSkip("set MTPLX_MARKS_OUT to write the review sheet")
        }
        let sheet = HStack(spacing: 0) {
            ForEach([ColorScheme.dark, .light], id: \.self) { scheme in
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(LaunchTarget.allCases) { target in
                        HStack(spacing: 10) {
                            ClientMark(target: target, size: 18)
                            ClientMark(target: target, size: 36)
                            Text(target.title).foregroundStyle(Brand.typeBody)
                        }
                    }
                }
                .padding(16)
                .background(Brand.cardSurface)
                .environment(\.colorScheme, scheme)
            }
        }
        let renderer = ImageRenderer(content: sheet)
        renderer.scale = 2
        let image = try XCTUnwrap(renderer.nsImage)
        let data = try XCTUnwrap(
            NSBitmapImageRep(data: try XCTUnwrap(image.tiffRepresentation))?
                .representation(using: .png, properties: [:])
        )
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        try data.write(to: URL(fileURLWithPath: folder).appendingPathComponent("client-marks.png"))
    }

    @MainActor
    private static func render(
        _ target: LaunchTarget, size: CGFloat, tint: Color, background: Color
    ) -> NSBitmapImageRep? {
        let view = ClientMark(target: target, size: size, tint: tint)
            .padding(2)
            .background(background)
        let renderer = ImageRenderer(content: view)
        renderer.scale = 1
        guard let cgImage = renderer.cgImage else { return nil }
        return NSBitmapImageRep(cgImage: cgImage)
    }
}
