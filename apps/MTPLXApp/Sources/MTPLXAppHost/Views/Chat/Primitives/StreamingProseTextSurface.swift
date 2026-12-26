import AppKit
import Combine
import QuartzCore
import SwiftUI
import MTPLXAppCore

// MARK: - StreamingProseTextSurface
//
// Single-surface AppKit TextKit renderer for live streaming Markdown prose.
// Mirrors `StreamingCodeTextViewport` so contiguous prose lines render inside
// one lightweight layer-backed NSView fed directly by `StreamingRichRenderModel
// .perRevision`, rather than publishing dozens of `.plain` SwiftUI `Text` views
// on every 8.3 ms display tick.
//
// Key invariants:
//   - Incremental prefix diffing + frozen-merge reconciliation: only the newly
//     changed tail block formats and mutates `NSTextStorage`.
//   - Height stability: `invalidateIntrinsicContentSize()` fires ONLY when the
//     laid-out wrapped height actually changes (line wrap or newline), never on
//     mid-line character appends - zero SwiftUI transcript relayouts mid-line.
//   - Bounded chunking (handled by `StreamingRichRenderModel`): each surface
//     caps at ~64–100 logical lines so CALayer backing stores stay compact and
//     TextKit layout/draw cost stays flat O(1) even on 5,000-line answers.

private extension NSAttributedString.Key {
    static let mtplxBlockquoteDepth = NSAttributedString.Key("com.mtplx.streaming.blockquoteDepth")
    static let mtplxHorizontalRule = NSAttributedString.Key("com.mtplx.streaming.horizontalRule")
}

// MARK: - StreamingProseMarkdownFormatter

/// Fast, single-pass, regex-free Markdown line formatter for live streaming
/// prose. Only styles matched inline delimiters (`**bold**`, `*italic*`,
/// `` `code` ``, `~~strike~~`, `[label](url)`) so unclosed streaming prefixes
/// never flicker while characters arrive at 120 Hz.
@MainActor
enum StreamingProseMarkdownFormatter {
    private static let typeHiColor = BrandPalette.nsColor(\.typeHi)
    private static let typeSecondaryColor = BrandPalette.nsColor(\.typeSecondary)
    private static let accentChromeColor = BrandPalette.nsColor(\.accentChrome)
    static let separatorStrongColor = BrandPalette.nsColor(\.separatorStrong)
    private static let inlineCodeBackgroundColor = NSColor(name: nil) { appearance in
        BrandPalette.palette(for: appearance).wash.nsColor.withAlphaComponent(0.06)
    }

    private static let bodyFont = NSFont.systemFont(ofSize: 14, weight: .regular)
    private static let bodyBoldFont = NSFont.systemFont(ofSize: 14, weight: .semibold)
    private static let bodyItalicFont = NSFontManager.shared.convert(bodyFont, toHaveTrait: .italicFontMask)
    private static let bodyBoldItalicFont = NSFontManager.shared.convert(bodyBoldFont, toHaveTrait: .italicFontMask)
    private static let inlineCodeFont = NSFont.monospacedSystemFont(ofSize: 13, weight: .regular)
    private static let bulletMarkerFont = NSFont.systemFont(ofSize: 14, weight: .bold)
    private static let orderedMarkerFont = NSFont.monospacedSystemFont(ofSize: 14, weight: .semibold)
    private static let blankFont = NSFont.systemFont(ofSize: 6, weight: .regular)
    private static let ruleFont = NSFont.systemFont(ofSize: 10, weight: .regular)

    private static let headingFonts: [NSFont] = [
        NSFont.systemFont(ofSize: 21, weight: .heavy),
        NSFont.systemFont(ofSize: 17, weight: .heavy),
        NSFont.systemFont(ofSize: 15, weight: .bold),
        NSFont.systemFont(ofSize: 14, weight: .bold),
    ]

    private static let headingItalicFonts: [NSFont] = headingFonts.map {
        NSFontManager.shared.convert($0, toHaveTrait: .italicFontMask)
    }

    static let separatorNewline = NSAttributedString(
        string: "\n",
        attributes: [
            .font: NSFont.systemFont(ofSize: 6, weight: .regular),
            .foregroundColor: typeHiColor,
        ]
    )

    private static let bodyParagraphStyle: NSParagraphStyle = {
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 3
        style.paragraphSpacing = 3
        return style
    }()

    static let bodyBaseAttributes: [NSAttributedString.Key: Any] = [
        .font: bodyFont,
        .foregroundColor: typeHiColor,
        .paragraphStyle: bodyParagraphStyle,
    ]

    private static let blankParagraphStyle: NSParagraphStyle = {
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 0
        style.paragraphSpacing = 2
        return style
    }()

    private static let ruleParagraphStyle: NSParagraphStyle = {
        let style = NSMutableParagraphStyle()
        style.paragraphSpacingBefore = 6
        style.paragraphSpacing = 6
        return style
    }()

    private static let headingParagraphStyles: [NSParagraphStyle] = [
        makeHeadingStyle(before: 10, after: 3),
        makeHeadingStyle(before: 8, after: 2),
        makeHeadingStyle(before: 6, after: 2),
        makeHeadingStyle(before: 5, after: 2),
    ]

    private static let cachedBulletListStyles: [NSParagraphStyle] = (0...4).map {
        makeListStyle(indentDepth: $0, markerWidth: bulletMarkerWidth)
    }

    private static let cachedShortOrderedListStyles: [NSParagraphStyle] = (0...4).map {
        makeListStyle(indentDepth: $0, markerWidth: orderedMarkerWidth("1."))
    }

    private static let cachedQuoteStyles: [NSParagraphStyle] = (1...3).map {
        makeQuoteStyle(depth: $0)
    }

    nonisolated(unsafe) private static let finalizedLineCache: NSCache<NSString, NSAttributedString> = {
        let cache = NSCache<NSString, NSAttributedString>()
        cache.countLimit = 1_024
        return cache
    }()

    nonisolated static func clearCache() {
        finalizedLineCache.removeAllObjects()
    }

    private static func makeHeadingStyle(before: CGFloat, after: CGFloat) -> NSParagraphStyle {
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 2
        style.paragraphSpacingBefore = before
        style.paragraphSpacing = after
        return style
    }

    /// Where a list's words start, here and in the finished answer, so
    /// that nothing moves when an answer ends.
    nonisolated static let listIndent: CGFloat = 14
    nonisolated static let bulletMarkerWidth: CGFloat = 16
    nonisolated static func orderedMarkerWidth(_ marker: String) -> CGFloat {
        marker.count <= 2 ? 26 : CGFloat(marker.count * 9 + 10)
    }

    private static func makeListStyle(indentDepth: Int, markerWidth: CGFloat) -> NSParagraphStyle {
        let baseIndent = CGFloat(indentDepth) * listIndent
        let head = baseIndent + markerWidth
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 3
        style.paragraphSpacing = 3
        style.firstLineHeadIndent = baseIndent
        style.headIndent = head
        style.tabStops = [NSTextTab(textAlignment: .left, location: head)]
        return style
    }

    private static func makeQuoteStyle(depth: Int) -> NSParagraphStyle {
        let indent = CGFloat(depth) * 12
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 3
        style.paragraphSpacing = 3
        style.firstLineHeadIndent = indent
        style.headIndent = indent
        return style
    }

    /// Formats a document block (single logical line or `\n`-joined merged
    /// segment). Every logical line formats identically whether single or
    /// merged, so `reconcileFrozenMerges` stays byte-exact without touching
    /// `NSTextStorage`.
    static func formatBlock(_ text: String, finalized: Bool) -> NSAttributedString {
        guard text.contains("\n") else {
            return formatLine(text, finalized: finalized)
        }
        let result = NSMutableAttributedString()
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        for (index, rawLine) in lines.enumerated() {
            if index > 0 {
                result.append(separatorNewline)
            }
            result.append(formatLine(String(rawLine), finalized: finalized))
        }
        return result
    }

    /// Formats a document block as literal plain text for Performance mode,
    /// skipping Markdown delimiter scanning and syntax styling while keeping
    /// merged-segment UTF-16 lengths exact for frozen-merge reconciliation.
    static func formatPlainBlock(_ text: String) -> NSAttributedString {
        guard text.contains("\n") else {
            return formatPlainLine(text)
        }
        let result = NSMutableAttributedString()
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        for (index, rawLine) in lines.enumerated() {
            if index > 0 {
                result.append(separatorNewline)
            }
            result.append(formatPlainLine(String(rawLine)))
        }
        return result
    }

    private static func formatPlainLine(_ rawLine: String) -> NSAttributedString {
        if rawLine.isEmpty {
            return NSAttributedString(
                string: " ",
                attributes: [
                    .font: blankFont,
                    .foregroundColor: typeHiColor,
                    .paragraphStyle: blankParagraphStyle,
                ]
            )
        }
        return NSAttributedString(
            string: rawLine,
            attributes: [
                .font: bodyFont,
                .foregroundColor: typeHiColor,
                .paragraphStyle: bodyParagraphStyle,
            ]
        )
    }

    static func formatLine(_ rawLine: String, finalized: Bool) -> NSAttributedString {
        if finalized, let cached = finalizedLineCache.object(forKey: rawLine as NSString) {
            return cached
        }
        let formatted = buildLine(rawLine)
        if finalized {
            finalizedLineCache.setObject(formatted, forKey: rawLine as NSString)
        }
        return formatted
    }

    /// True when `rawLine` is guaranteed to format identically to
    /// `NSAttributedString(string: rawLine, attributes: bodyBaseAttributes)`
    /// (single line, no block-level Markdown prefix, no inline Markdown/math
    /// delimiters). Enables true tail-only `NSTextStorage` delta appends on
    /// mid-line 120 Hz ticks without re-formatting or replacing the line.
    /// True when appending `delta` onto `existingLine` can safely inherit the
    /// final attribute run of `existingLine` in `NSTextStorage` without
    /// re-parsing or replacing the whole line. Covers plain paragraphs AND
    /// already-opened Markdown lines (headings, bullets, numbered lists,
    /// blockquotes, lines with already-closed `**bold**` / `` `code` ``) while
    /// falling back to full line re-format whenever `delta` carries any inline
    /// syntax delimiter or `existingLine` has an unclosed inline marker.
    static func canAppendPlainDelta(to existingLine: String, delta: String) -> Bool {
        guard !existingLine.isEmpty, !delta.isEmpty else { return false }
        for byte in delta.utf8 {
            if byte == 0x0A || byte == 0x0D
                || byte == 0x2A || byte == 0x5F || byte == 0x60 || byte == 0x7E
                || byte == 0x5B || byte == 0x5D || byte == 0x28 || byte == 0x29
                || byte == 0x5C || byte == 0x24 || byte == 0x3C
            {
                return false
            }
        }
        if isSimplePlainBodyLine(existingLine) {
            return true
        }
        // Reject lines with newlines or trailing whitespace-only / rule / marker-only prefixes.
        guard !existingLine.contains("\n"), !existingLine.contains("\r") else { return false }
        let trimmed = existingLine.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty, !isHorizontalRule(trimmed) else { return false }
        let leadingTrimmed = String(existingLine.drop(while: { $0 == " " || $0 == "\t" }))
        // Ensure a block prefix already has body text (so tail attributes are body/heading text, not a marker or space).
        let bodySlice: String
        if let heading = parseHeading(leadingTrimmed) {
            guard !heading.text.isEmpty else { return false }
            bodySlice = heading.text
        } else if let quote = parseBlockquote(trimmed) {
            guard !quote.text.isEmpty else { return false }
            bodySlice = quote.text
        } else if let bullet = parseBullet(leadingTrimmed) {
            guard !bullet.isEmpty else { return false }
            bodySlice = bullet
        } else if let ordered = parseOrdered(leadingTrimmed) {
            guard !ordered.text.isEmpty else { return false }
            bodySlice = ordered.text
        } else {
            // Avoid mistaking a partial prefix ("#", "-", "1.") before space arrives.
            if let first = leadingTrimmed.first,
               (first == "#" || first == ">" || first == "-" || first == "*" || first == "+" || first == "_" || first.isNumber),
               !leadingTrimmed.contains(" ")
            {
                return false
            }
            bodySlice = existingLine
        }
        // Bail out if bodySlice has any unclosed inline delimiter, active math/escape,
        // or trailing whitespace (CommonMark strips trailing spaces when formatting a line,
        // so appending a non-space delta onto a markdown-formatted trailing-space line would
        // drop that space).
        var inBacktick = false
        var inSingleStar = false
        var inDoubleStar = false
        var inSingleUnderscore = false
        var inDoubleUnderscore = false
        var inStrike = false
        var openBrackets = 0
        var dollarCount = 0
        var escaped = false
        let bytes = Array(bodySlice.utf8)
        guard let existingLast = existingLine.utf8.last,
              let lastByte = bytes.last else { return false }
        if existingLast == 0x20 || existingLast == 0x09 || lastByte == 0x20 || lastByte == 0x09 {
            return false
        }
        // Don't inherit inline code / bold / italic / link styling if the
        // previous character literally closed a delimiter (``, **, *, _, ~, ), ]),
        // because the next plain character needs base body/heading attributes.
        if lastByte == 0x60 || lastByte == 0x2A || lastByte == 0x5F || lastByte == 0x7E || lastByte == 0x29 || lastByte == 0x5D {
            return false
        }
        var idx = 0
        while idx < bytes.count {
            let byte = bytes[idx]
            if escaped {
                escaped = false
                idx += 1
                continue
            }
            if byte == 0x5C { // '\'
                escaped = true
                idx += 1
                continue
            }
            if byte == 0x60 { // '`'
                inBacktick.toggle()
                idx += 1
                continue
            }
            if inBacktick {
                idx += 1
                continue
            }
            if byte == 0x2A { // '*'
                var run = 0
                while idx < bytes.count && bytes[idx] == 0x2A { run += 1; idx += 1 }
                if run >= 3 { inDoubleStar.toggle(); inSingleStar.toggle() }
                else if run == 2 { inDoubleStar.toggle() }
                else { inSingleStar.toggle() }
                continue
            }
            if byte == 0x5F { // '_'
                var run = 0
                while idx < bytes.count && bytes[idx] == 0x5F { run += 1; idx += 1 }
                if run >= 3 { inDoubleUnderscore.toggle(); inSingleUnderscore.toggle() }
                else if run == 2 { inDoubleUnderscore.toggle() }
                else { inSingleUnderscore.toggle() }
                continue
            }
            if byte == 0x7E { // '~'
                var run = 0
                while idx < bytes.count && bytes[idx] == 0x7E { run += 1; idx += 1 }
                if run >= 2 { inStrike.toggle() }
                continue
            }
            if byte == 0x5B { openBrackets += 1 }
            else if byte == 0x5D { openBrackets = max(0, openBrackets - 1) }
            else if byte == 0x24 { dollarCount += 1 }
            idx += 1
        }
        if escaped || inBacktick || inSingleStar || inDoubleStar || inSingleUnderscore || inDoubleUnderscore || inStrike || openBrackets > 0 || (dollarCount & 1) != 0 {
            return false
        }
        return true
    }

    static func isSimplePlainBodyLine(_ rawLine: String) -> Bool {
        guard !rawLine.isEmpty else { return false }
        var sawNonSpace = false
        for byte in rawLine.utf8 {
            if byte == 0x0A || byte == 0x0D { return false }
            if !sawNonSpace {
                if byte == 0x20 || byte == 0x09 { continue }
                sawNonSpace = true
                // Reject block-level line starters: '#', '>', '-', '*', '+', '_', '0'...'9'
                if byte == 0x23 || byte == 0x3E || byte == 0x2D || byte == 0x2A
                    || byte == 0x2B || byte == 0x5F || (byte >= 0x30 && byte <= 0x39)
                {
                    return false
                }
            }
            // Reject inline Markdown / math triggers: '*', '_', '`', '~', '[', '\\', '$'
            if byte == 0x2A || byte == 0x5F || byte == 0x60 || byte == 0x7E
                || byte == 0x5B || byte == 0x5C || byte == 0x24
            {
                return false
            }
        }
        return sawNonSpace
    }

    private static func buildLine(_ rawLine: String) -> NSAttributedString {
        let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty {
            return NSAttributedString(
                string: " ",
                attributes: [
                    .font: blankFont,
                    .foregroundColor: typeHiColor,
                    .paragraphStyle: blankParagraphStyle,
                ]
            )
        }

        if isHorizontalRule(trimmed) {
            return NSAttributedString(
                string: " ",
                attributes: [
                    .font: ruleFont,
                    .foregroundColor: separatorStrongColor,
                    .paragraphStyle: ruleParagraphStyle,
                    .mtplxHorizontalRule: true,
                ]
            )
        }

        // Preserve trailing whitespace after leading-indent trim so live
        // prefixes like "## ", "- ", and "1. " immediately lock into their
        // final heading/list font, indent, and height before the first body
        // letter arrives (eliminating the two-stage prefix snap flicker).
        let leadingTrimmed = String(rawLine.drop(while: { $0 == " " || $0 == "\t" }))

        if let heading = parseHeading(leadingTrimmed) {
            let levelIdx = min(max(heading.level - 1, 0), headingFonts.count - 1)
            let font = headingFonts[levelIdx]
            let italicFont = headingItalicFonts[levelIdx]
            let style = headingParagraphStyles[levelIdx]
            if heading.text.isEmpty {
                return NSAttributedString(
                    string: " ",
                    attributes: [
                        .font: font,
                        .foregroundColor: typeHiColor,
                        .paragraphStyle: style,
                    ]
                )
            }
            return formatInline(
                heading.text,
                baseFont: font,
                boldFont: font,
                italicFont: italicFont,
                boldItalicFont: italicFont,
                foreground: typeHiColor,
                paragraphStyle: style,
                extraAttributes: [:]
            )
        }

        if let quote = parseBlockquote(trimmed) {
            let style = cachedQuoteStyles[min(max(quote.depth - 1, 0), cachedQuoteStyles.count - 1)]
            let extra: [NSAttributedString.Key: Any] = [.mtplxBlockquoteDepth: quote.depth]
            if quote.text.isEmpty {
                var attrs: [NSAttributedString.Key: Any] = [
                    .font: bodyFont,
                    .foregroundColor: typeSecondaryColor,
                    .paragraphStyle: style,
                ]
                attrs[.mtplxBlockquoteDepth] = quote.depth
                return NSAttributedString(string: " ", attributes: attrs)
            }
            return formatInline(
                quote.text,
                baseFont: bodyFont,
                boldFont: bodyBoldFont,
                italicFont: bodyItalicFont,
                boldItalicFont: bodyBoldItalicFont,
                foreground: typeSecondaryColor,
                paragraphStyle: style,
                extraAttributes: extra
            )
        }

        let indentDepth = indentDepth(of: rawLine)

        if let bulletText = parseBullet(leadingTrimmed) {
            let style = cachedBulletListStyles[indentDepth]
            let output = NSMutableAttributedString(
                string: "•\t",
                attributes: [
                    .font: bulletMarkerFont,
                    .foregroundColor: typeSecondaryColor,
                    .paragraphStyle: style,
                ]
            )
            if !bulletText.isEmpty {
                output.append(formatInline(
                    bulletText,
                    baseFont: bodyFont,
                    boldFont: bodyBoldFont,
                    italicFont: bodyItalicFont,
                    boldItalicFont: bodyBoldItalicFont,
                    foreground: typeHiColor,
                    paragraphStyle: style,
                    extraAttributes: [:]
                ))
            }
            return output
        }

        if let ordered = parseOrdered(leadingTrimmed) {
            let style: NSParagraphStyle
            if ordered.marker.count <= 2 {
                style = cachedShortOrderedListStyles[indentDepth]
            } else {
                style = makeListStyle(indentDepth: indentDepth, markerWidth: orderedMarkerWidth(ordered.marker))
            }
            let output = NSMutableAttributedString(
                string: "\(ordered.marker)\t",
                attributes: [
                    .font: orderedMarkerFont,
                    .foregroundColor: typeSecondaryColor,
                    .paragraphStyle: style,
                ]
            )
            if !ordered.text.isEmpty {
                output.append(formatInline(
                    ordered.text,
                    baseFont: bodyFont,
                    boldFont: bodyBoldFont,
                    italicFont: bodyItalicFont,
                    boldItalicFont: bodyBoldItalicFont,
                    foreground: typeHiColor,
                    paragraphStyle: style,
                    extraAttributes: [:]
                ))
            }
            return output
        }

        return formatInline(
            rawLine,
            baseFont: bodyFont,
            boldFont: bodyBoldFont,
            italicFont: bodyItalicFont,
            boldItalicFont: bodyBoldItalicFont,
            foreground: typeHiColor,
            paragraphStyle: bodyParagraphStyle,
            extraAttributes: [:]
        )
    }

    // MARK: Block-level line parsers
    //
    // The finished answer (`AssistantProseLine`) asks the first three as
    // well, so it looks like the one that was being written.

    nonisolated static func indentDepth(of line: String) -> Int {
        var count = 0
        for ch in line {
            if ch == " " { count += 1 }
            else if ch == "\t" { count += 2 }
            else { break }
        }
        return min(count / 2, 4)
    }

    nonisolated static func isHorizontalRule(_ trimmed: String) -> Bool {
        guard trimmed.count >= 3 else { return false }
        var marker: Character?
        var markerCount = 0
        for ch in trimmed {
            if ch == " " || ch == "\t" { continue }
            guard ch == "-" || ch == "*" || ch == "_" else { return false }
            if let existing = marker {
                guard existing == ch else { return false }
            } else {
                marker = ch
            }
            markerCount += 1
        }
        return markerCount >= 3
    }

    private static func parseHeading(_ leadingTrimmed: String) -> (level: Int, text: String)? {
        var cursor = leadingTrimmed.startIndex
        var level = 0
        while cursor < leadingTrimmed.endIndex, leadingTrimmed[cursor] == "#", level < 6 {
            level += 1
            cursor = leadingTrimmed.index(after: cursor)
        }
        guard level > 0, cursor < leadingTrimmed.endIndex, leadingTrimmed[cursor].isWhitespace else {
            return nil
        }
        let rest = leadingTrimmed[cursor...].trimmingCharacters(in: .whitespaces)
        if rest.isEmpty {
            return (level, "")
        }
        let body = rest.trimmingCharacters(in: CharacterSet(charactersIn: "#").union(.whitespaces))
        return body.isEmpty ? nil : (level, body)
    }

    nonisolated static func parseBlockquote(_ trimmed: String) -> (depth: Int, text: String)? {
        guard trimmed.hasPrefix(">") else { return nil }
        var cursor = trimmed.startIndex
        var depth = 0
        while cursor < trimmed.endIndex, trimmed[cursor] == ">", depth < 3 {
            depth += 1
            cursor = trimmed.index(after: cursor)
            while cursor < trimmed.endIndex, trimmed[cursor] == " " {
                cursor = trimmed.index(after: cursor)
            }
        }
        let rest = String(trimmed[cursor...]).trimmingCharacters(in: .whitespaces)
        return (depth, rest)
    }

    private static func parseBullet(_ leadingTrimmed: String) -> String? {
        guard let first = leadingTrimmed.first,
              first == "-" || first == "*" || first == "+",
              leadingTrimmed.count >= 2 else { return nil }
        let after = leadingTrimmed.index(after: leadingTrimmed.startIndex)
        guard leadingTrimmed[after].isWhitespace else { return nil }
        let body = leadingTrimmed[after...].trimmingCharacters(in: .whitespaces)
        return body
    }

    private static func parseOrdered(_ leadingTrimmed: String) -> (marker: String, text: String)? {
        var cursor = leadingTrimmed.startIndex
        while cursor < leadingTrimmed.endIndex, leadingTrimmed[cursor].isNumber {
            cursor = leadingTrimmed.index(after: cursor)
        }
        guard cursor > leadingTrimmed.startIndex,
              cursor < leadingTrimmed.endIndex,
              leadingTrimmed[cursor] == "." || leadingTrimmed[cursor] == ")" else { return nil }
        let after = leadingTrimmed.index(after: cursor)
        guard after < leadingTrimmed.endIndex, leadingTrimmed[after].isWhitespace else { return nil }
        let marker = String(leadingTrimmed[leadingTrimmed.startIndex...cursor])
        let body = leadingTrimmed[after...].trimmingCharacters(in: .whitespaces)
        return (marker, body)
    }

    // MARK: Inline Markdown scanner

    private static func withReadableInlineMath(_ text: String) -> String {
        guard text.contains("$") || text.contains("\\(") else { return text }
        let runs = StreamingDocumentStore.mathRuns(in: text)
        guard runs.contains(where: { $0.kind != .text }) else { return text }
        return runs.map { run in
            run.kind == .text
                ? run.text
                : StreamingMathTextFormatter.readableText(from: run.text)
        }.joined()
    }

    private static func formatInline(
        _ rawText: String,
        baseFont: NSFont,
        boldFont: NSFont,
        italicFont: NSFont,
        boldItalicFont: NSFont,
        foreground: NSColor,
        paragraphStyle: NSParagraphStyle,
        extraAttributes: [NSAttributedString.Key: Any]
    ) -> NSAttributedString {
        let text = withReadableInlineMath(rawText)
        var baseAttrs: [NSAttributedString.Key: Any] = [
            .font: baseFont,
            .foregroundColor: foreground,
            .paragraphStyle: paragraphStyle,
        ]
        for (k, v) in extraAttributes { baseAttrs[k] = v }

        // Fast path: pure ASCII/plain line with no inline markdown triggers.
        var hasSpecial = false
        for byte in text.utf8 {
            if byte == 0x2A || byte == 0x5F || byte == 0x60 || byte == 0x7E
                || byte == 0x5B || byte == 0x5C {
                hasSpecial = true
                break
            }
        }
        if !hasSpecial {
            return NSAttributedString(string: text, attributes: baseAttrs)
        }

        let output = NSMutableAttributedString()
        var plainBuffer = ""
        let chars = Array(text)
        let n = chars.count
        var i = 0

        func flushPlain() {
            guard !plainBuffer.isEmpty else { return }
            output.append(NSAttributedString(string: plainBuffer, attributes: baseAttrs))
            plainBuffer.removeAll(keepingCapacity: true)
        }

        while i < n {
            let ch = chars[i]

            // Backslash escape for markdown punctuation.
            if ch == "\\", i + 1 < n {
                let next = chars[i + 1]
                if next == "*" || next == "_" || next == "`" || next == "~"
                    || next == "[" || next == "]" || next == "\\" {
                    plainBuffer.append(next)
                    i += 2
                    continue
                }
            }

            // Inline code: `...`
            if ch == "`" {
                if let close = findClosingBacktick(in: chars, from: i + 1) {
                    if close > i + 1 {
                        flushPlain()
                        let codeText = String(chars[(i + 1)..<close])
                        var codeAttrs = baseAttrs
                        codeAttrs[.font] = inlineCodeFont
                        codeAttrs[.backgroundColor] = inlineCodeBackgroundColor
                        output.append(NSAttributedString(string: codeText, attributes: codeAttrs))
                        i = close + 1
                        continue
                    }
                }
                plainBuffer.append(ch)
                i += 1
                continue
            }

            // Markdown link: [label](url)
            if ch == "[" {
                if let link = parseInlineLink(in: chars, from: i) {
                    flushPlain()
                    var linkAttrs = baseAttrs
                    linkAttrs[.foregroundColor] = accentChromeColor
                    linkAttrs[.underlineStyle] = NSUnderlineStyle.single.rawValue
                    output.append(NSAttributedString(string: link.label, attributes: linkAttrs))
                    i = link.nextIndex
                    continue
                }
                plainBuffer.append(ch)
                i += 1
                continue
            }

            // Strikethrough: ~~...~~
            if ch == "~", i + 1 < n, chars[i + 1] == "~" {
                if let close = findClosingDouble(chars, marker: "~", from: i + 2) {
                    flushPlain()
                    let inner = String(chars[(i + 2)..<close])
                    var strikeAttrs = baseAttrs
                    strikeAttrs[.strikethroughStyle] = NSUnderlineStyle.single.rawValue
                    output.append(NSAttributedString(string: inner, attributes: strikeAttrs))
                    i = close + 2
                    continue
                }
                plainBuffer.append(ch)
                plainBuffer.append(ch)
                i += 2
                continue
            }

            // Bold-italic / Bold / Italic: ***, **, *, ___, __, _
            if ch == "*" || ch == "_" {
                let isUnderscore = ch == "_"
                let prevIsWord = i > 0 && isWordChar(chars[i - 1])
                if !isUnderscore || !prevIsWord {
                    // ***...*** or ___...___
                    if i + 2 < n, chars[i + 1] == ch, chars[i + 2] == ch {
                        if let close = findClosingTriple(chars, marker: ch, from: i + 3, requireWordBoundaryAfter: isUnderscore) {
                            flushPlain()
                            let inner = String(chars[(i + 3)..<close])
                            var biAttrs = baseAttrs
                            biAttrs[.font] = boldItalicFont
                            output.append(NSAttributedString(string: inner, attributes: biAttrs))
                            i = close + 3
                            continue
                        }
                        plainBuffer.append(ch)
                        plainBuffer.append(ch)
                        plainBuffer.append(ch)
                        i += 3
                        continue
                    }
                    // **...** or __...__
                    if i + 1 < n, chars[i + 1] == ch {
                        if let close = findClosingDouble(chars, marker: ch, from: i + 2, requireWordBoundaryAfter: isUnderscore) {
                            flushPlain()
                            let inner = String(chars[(i + 2)..<close])
                            var boldAttrs = baseAttrs
                            boldAttrs[.font] = boldFont
                            output.append(NSAttributedString(string: inner, attributes: boldAttrs))
                            i = close + 2
                            continue
                        }
                        // Emit both delimiters literally so an in-flight `**word*`
                        // never lets the second `*` pair with the trailing `*` as italic.
                        plainBuffer.append(ch)
                        plainBuffer.append(ch)
                        i += 2
                        continue
                    }
                    // *...* or _..._
                    if let close = findClosingSingle(chars, marker: ch, from: i + 1, requireWordBoundaryAfter: isUnderscore) {
                        flushPlain()
                        let inner = String(chars[(i + 1)..<close])
                        var italicAttrs = baseAttrs
                        italicAttrs[.font] = italicFont
                        output.append(NSAttributedString(string: inner, attributes: italicAttrs))
                        i = close + 1
                        continue
                    }
                }
                plainBuffer.append(ch)
                i += 1
                continue
            }

            plainBuffer.append(ch)
            i += 1
        }

        flushPlain()
        return output.length > 0 ? output : NSAttributedString(string: " ", attributes: baseAttrs)
    }

    private static func isWordChar(_ ch: Character) -> Bool {
        ch.isLetter || ch.isNumber
    }

    private static func findClosingBacktick(in chars: [Character], from start: Int) -> Int? {
        var j = start
        while j < chars.count {
            if chars[j] == "`" { return j }
            j += 1
        }
        return nil
    }

    private static func findClosingSingle(
        _ chars: [Character],
        marker: Character,
        from start: Int,
        requireWordBoundaryAfter: Bool
    ) -> Int? {
        guard start < chars.count, !chars[start].isWhitespace, chars[start] != marker else { return nil }
        var j = start
        while j < chars.count {
            if chars[j] == "\\", j + 1 < chars.count {
                j += 2
                continue
            }
            if chars[j] == marker, j > start, !chars[j - 1].isWhitespace {
                let nextIsSame = j + 1 < chars.count && chars[j + 1] == marker
                let nextIsWord = j + 1 < chars.count && isWordChar(chars[j + 1])
                if !nextIsSame && (!requireWordBoundaryAfter || !nextIsWord) {
                    return j
                }
            }
            j += 1
        }
        return nil
    }

    private static func findClosingDouble(
        _ chars: [Character],
        marker: Character,
        from start: Int,
        requireWordBoundaryAfter: Bool = false
    ) -> Int? {
        guard start < chars.count, !chars[start].isWhitespace else { return nil }
        var j = start
        while j + 1 < chars.count {
            if chars[j] == "\\", j + 1 < chars.count {
                j += 2
                continue
            }
            if chars[j] == marker, chars[j + 1] == marker, j > start, !chars[j - 1].isWhitespace {
                let nextIsWord = j + 2 < chars.count && isWordChar(chars[j + 2])
                if !requireWordBoundaryAfter || !nextIsWord {
                    return j
                }
            }
            j += 1
        }
        return nil
    }

    private static func findClosingTriple(
        _ chars: [Character],
        marker: Character,
        from start: Int,
        requireWordBoundaryAfter: Bool
    ) -> Int? {
        guard start < chars.count, !chars[start].isWhitespace else { return nil }
        var j = start
        while j + 2 < chars.count {
            if chars[j] == marker, chars[j + 1] == marker, chars[j + 2] == marker,
               j > start, !chars[j - 1].isWhitespace {
                let nextIsWord = j + 3 < chars.count && isWordChar(chars[j + 3])
                if !requireWordBoundaryAfter || !nextIsWord {
                    return j
                }
            }
            j += 1
        }
        return nil
    }

    private static func parseInlineLink(
        in chars: [Character],
        from openBracket: Int
    ) -> (label: String, nextIndex: Int)? {
        let n = chars.count
        var j = openBracket + 1
        while j < n, chars[j] != "]" {
            if chars[j] == "[" { return nil }
            j += 1
        }
        guard j > openBracket + 1, j + 2 < n, chars[j + 1] == "(" else { return nil }
        var k = j + 2
        while k < n, chars[k] != ")" {
            if chars[k].isWhitespace { return nil }
            k += 1
        }
        guard k > j + 2, k < n else { return nil }
        let label = String(chars[(openBracket + 1)..<j])
        return (label, k + 1)
    }
}

// MARK: - StreamingProseNSView

/// Synchronous fixed-height horizontal band layer owned by `StreamingProseNSView`.
///
/// Growing a single full-chunk `NSView` backing layer on every newline forces
/// Core Animation to discard and reallocate a multi-megabyte Retina IOSurface
/// and re-rasterize all 1..64 lines on the CPU main thread (blowing past the
/// 8.33 ms 120 Hz frame budget). Tiling the chunk into fixed 256 pt bands means
/// earlier bands keep the exact same frame and GPU texture untouched while a
/// newline only repaints the active tail band.
private final class StreamingProseBandLayer: StreamingStaticLayer {
    weak var owner: StreamingProseNSView?
    var bandIndex: Int = 0

    override func draw(in ctx: CGContext) {
        guard let owner else { return }
        let localBounds = bounds
        guard localBounds.width > 0, localBounds.height > 0 else { return }
        let index = bandIndex
        nonisolated(unsafe) let context = ctx
        MainActor.assumeIsolated {
            owner.drawBand(index: index, localBounds: localBounds, in: context)
        }
    }
}

/// Auto-sizing AppKit TextKit surface for one bounded prose chunk.
///
/// Key smoothness invariants:
///   - `wantsUpdateLayer == true` with `StreamingStaticLayer` backing layer:
///     the container allocates ZERO backing IOSurface of its own and suppresses
///     all implicit Core Animation `bounds`/`position`/`contents` actions.
///   - Fixed-height 256 pt synchronous `StreamingProseBandLayer` sublayers:
///     growing on `\n` NEVER reallocates or redraws earlier bands.
///   - Cached `(measuredWidth, layoutHeightDirty)`: `sizeThatFits` and `layout`
///     read `measuredHeight` in O(1) without repeating TextKit layout passes.
///   - Invalidates intrinsic content size ONLY when wrapped height changes.
@MainActor
final class StreamingProseNSView: NSView {
    static let bandHeight: CGFloat = 256
    /// Points of margin around a dirty line for ascenders, descenders and
    /// decorations that reach past its line fragment.
    private static let dirtyRectSlack: CGFloat = 4

    let textStorage = NSTextStorage()
    private let layoutManager = NSLayoutManager()
    private let textContainer = NSTextContainer(size: NSSize(width: 1, height: CGFloat.greatestFiniteMagnitude))
    private var bandLayers: [StreamingProseBandLayer] = []
    private var measuredWidth: CGFloat = 0
    private var layoutHeightDirty: Bool = true
    private var needsFullBandSync: Bool = true
    /// Top Y of the tail visual line after the most recent layout pass so a
    /// subsequent edit that word-wraps across a 256 pt band boundary still
    /// invalidates the previous line's band and clears its stale glyphs.
    private var lastTailLineTopY: CGFloat?

    private(set) var measuredHeight: CGFloat = 1
    /// Test-visible counter of `invalidateIntrinsicContentSize()` calls so
    /// regression tests can prove zero SwiftUI relayouts mid-line.
    private(set) var intrinsicSizeInvalidationCount = 0
    /// Test-visible counter of TextKit `computeLaidOutHeight()` executions so
    /// tests verify `sizeThatFits` + `layout` do not repeat layout per newline.
    private(set) var layoutMeasurementCount = 0
    /// Test-visible per-band invalidation counts so tests prove newlines at
    /// line 50+ never dirty or re-upload earlier bands (bands 0..2).
    private(set) var bandInvalidationCounts: [Int: Int] = [:]
    /// Test-visible band-local rect of the most recent partial invalidation,
    /// so tests prove a tail edit re-rasterizes its own lines and not the
    /// empty remainder of the 256 pt band.
    private(set) var lastPartialBandDirtyRect: CGRect?
    /// The sub-pixel shift applied to the band sublayers (see
    /// `snapBandsToDevicePixels`). Zero whenever the view already sits on
    /// whole device pixels, which is every layout on a 2x panel.
    private(set) var devicePixelSnapOffset: CGSize = .zero

    var bandCount: Int { bandLayers.count }

    override var isFlipped: Bool { true }
    override var wantsUpdateLayer: Bool { true }

    override var intrinsicContentSize: NSSize {
        NSSize(width: NSView.noIntrinsicMetric, height: max(1, measuredHeight))
    }

    override func makeBackingLayer() -> CALayer {
        let layer = StreamingStaticLayer()
        layer.masksToBounds = false
        return layer
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layerContentsPlacement = .topLeft
        // The bands hold the text. Under any other policy AppKit draws the
        // view once into its own layer when it first appears, whatever
        // `wantsUpdateLayer` says, and never again: that copy stayed under
        // the bands at 1x, so everything written before a chat was opened
        // read bold and smeared until the answer ended.
        layerContentsRedrawPolicy = .never
        layer?.masksToBounds = false
        textContainer.lineFragmentPadding = 0
        textContainer.lineBreakMode = .byWordWrapping
        textContainer.widthTracksTextView = false
        textContainer.heightTracksTextView = false
        layoutManager.allowsNonContiguousLayout = false
        layoutManager.addTextContainer(textContainer)
        textStorage.addLayoutManager(layoutManager)
        if frameRect.width > 1 {
            textContainer.containerSize = NSSize(width: frameRect.width, height: .greatestFiniteMagnitude)
            measuredWidth = frameRect.width
        }
        setAccessibilityElement(true)
        setAccessibilityRole(.staticText)
    }

    override func isAccessibilityElement() -> Bool { true }

    override func accessibilityRole() -> NSAccessibility.Role? { .staticText }

    override func accessibilityValue() -> Any? { textStorage.string }

    override func accessibilityNumberOfCharacters() -> Int { textStorage.length }

    override func accessibilityString(for range: NSRange) -> String? {
        let text = textStorage.string as NSString
        guard range.location >= 0, NSMaxRange(range) <= text.length else { return nil }
        return text.substring(with: range)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func updateLayer() {
        // Container layer hosts fixed-height band sublayers and owns no
        // backing texture of its own.
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateBandBackingScale()
        snapBandsToDevicePixels()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateBandBackingScale()
        snapBandsToDevicePixels()
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        invalidateAllBands()
    }

    override func layout() {
        super.layout()
        if bounds.width > 1 {
            updateWidthAndMeasureIfNeeded(bounds.width, notifyIntrinsicSize: true)
        }
        snapBandsToDevicePixels()
    }

    func fittingHeight(forWidth width: CGFloat) -> CGFloat {
        let clamped = max(1, width)
        updateWidthAndMeasureIfNeeded(clamped, notifyIntrinsicSize: false)
        return max(1, measuredHeight)
    }

    /// Captures the pre-edit visual top Y for an impending edit at
    /// `editedCharacterLocation` while TextKit still holds the pre-edit layout,
    /// so a word wrapping across a 256 pt band boundary still invalidates its
    /// previous line's band.
    func capturePreEditTopY(forEditAt editedCharacterLocation: Int) -> CGFloat? {
        guard !needsFullBandSync,
              textStorage.length > 0,
              effectiveContainerWidth > 1,
              abs(textContainer.containerSize.width - effectiveContainerWidth) < 0.5
        else {
            return nil
        }
        guard editedCharacterLocation > 0 else { return 0 }
        let probeLoc = min(editedCharacterLocation - 1, textStorage.length - 1)
        return dirtyTopYForCharacterLocation(probeLoc)
    }

    func textDidChange(editedCharacterLocation: Int, previousLineTopY: CGFloat? = nil) {
        layoutHeightDirty = true
        let activeWidth = effectiveContainerWidth
        guard activeWidth > 1 else {
            needsFullBandSync = true
            return
        }
        if abs(textContainer.containerSize.width - activeWidth) >= 0.5 {
            textContainer.containerSize = NSSize(width: activeWidth, height: .greatestFiniteMagnitude)
            if textStorage.length > 0 {
                layoutManager.invalidateLayout(
                    forCharacterRange: NSRange(location: 0, length: textStorage.length),
                    actualCharacterRange: nil
                )
            }
            needsFullBandSync = true
        }

        let oldLineTopY = previousLineTopY ?? lastTailLineTopY
        let previousHeight = measuredHeight
        let nextHeight = computeLaidOutHeight()
        measuredWidth = activeWidth
        layoutHeightDirty = false

        let dirtyTopY: CGFloat
        let forceAll = needsFullBandSync || editedCharacterLocation <= 0 || textStorage.length == 0
        if forceAll {
            dirtyTopY = 0
        } else {
            let newLineTopY: CGFloat
            if editedCharacterLocation >= max(0, textStorage.length - 64), let tailTopY = lastTailLineTopY {
                // `computeLaidOutHeight()` just measured the tail line fragment;
                // reuse its top Y for single-line tail appends instead of
                // running a second `ensureLayout` + `glyphRange` query.
                newLineTopY = tailTopY
            } else {
                newLineTopY = dirtyTopYForCharacterLocation(editedCharacterLocation)
            }
            if let oldLineTopY {
                dirtyTopY = min(oldLineTopY, newLineTopY)
            } else {
                dirtyTopY = newLineTopY
            }
        }
        needsFullBandSync = false

        // Nothing is drawn below the text, so the dirty rect ends where the
        // text does (the taller of before and after, so a reformat that
        // shrinks still clears its old lines). A one-line tail edit uploads
        // that line, not the rest of its 256 pt band.
        syncBandLayers(
            width: activeWidth,
            height: nextHeight,
            dirtyFromY: dirtyTopY,
            dirtyToY: max(previousHeight, nextHeight) + Self.dirtyRectSlack,
            forceRedrawAll: forceAll
        )
        snapBandsToDevicePixels()

        if abs(nextHeight - previousHeight) >= 0.5 {
            measuredHeight = nextHeight
            intrinsicSizeInvalidationCount += 1
            invalidateIntrinsicContentSize()
        }
    }

    /// Direct AppKit draw entry point (used by headless unit tests that call
    /// `surface.draw(...)` into an `NSImage`). Live display cycles use the
    /// tiled `StreamingProseBandLayer` sublayers via `wantsUpdateLayer == true`.
    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard textStorage.length > 0 else { return }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current?.cgContext.clip(to: bounds)
        renderDocumentRect(dirtyRect, viewWidth: bounds.width)
        NSGraphicsContext.restoreGraphicsState()
    }

    fileprivate func drawBand(index: Int, localBounds: CGRect, in ctx: CGContext) {
        guard textStorage.length > 0 else { return }
        let bandOriginY = CGFloat(index) * Self.bandHeight
        let clipRect = ctx.boundingBoxOfClipPath.intersection(localBounds)
        let drawLocalRect = (clipRect.isNull || clipRect.isEmpty) ? localBounds : clipRect
        let docDirtyRect = NSRect(
            x: drawLocalRect.origin.x,
            y: bandOriginY + drawLocalRect.origin.y,
            width: drawLocalRect.width,
            height: drawLocalRect.height
        )
        effectiveAppearance.performAsCurrentDrawingAppearance {
            let previous = NSGraphicsContext.current
            let nsContext = NSGraphicsContext(cgContext: ctx, flipped: true)
            NSGraphicsContext.current = nsContext
            defer { NSGraphicsContext.current = previous }

            ctx.saveGState()
            // A raw layer context does not inherit AppKit's text defaults.
            // Without these the live glyphs lose font smoothing in the
            // non-opaque band and read thinner and greyer than the settled
            // text that replaces them.
            ctx.setAllowsAntialiasing(true)
            ctx.setShouldAntialias(true)
            ctx.setAllowsFontSmoothing(true)
            ctx.setShouldSmoothFonts(true)
            ctx.clip(to: drawLocalRect)
            ctx.translateBy(x: 0, y: -bandOriginY)
            renderDocumentRect(docDirtyRect, viewWidth: localBounds.width)
            ctx.restoreGState()
        }
    }

    /// Test helper: flushes every band layer's Core Animation backing store
    /// synchronously through the real `CALayer.display()` pipeline.
    func displayAllBandsForTesting() {
        for band in bandLayers {
            band.display()
        }
    }

    private func renderDocumentRect(_ docDirtyRect: NSRect, viewWidth: CGFloat) {
        UIStreamPerfProbe.renderTimed(.draw, size: textStorage.length) {
            if layoutManager.firstUnlaidCharacterIndex() < textStorage.length {
                layoutManager.ensureLayout(for: textContainer)
            }
            let glyphRange = layoutManager.glyphRange(
                forBoundingRect: docDirtyRect,
                in: textContainer
            )
            guard glyphRange.length > 0 else { return }
            layoutManager.drawBackground(forGlyphRange: glyphRange, at: .zero)
            layoutManager.drawGlyphs(forGlyphRange: glyphRange, at: .zero)
            drawDecorations(forGlyphRange: glyphRange, viewWidth: viewWidth)
        }
    }

    private func drawDecorations(forGlyphRange glyphRange: NSRange, viewWidth: CGFloat) {
        let charRange = layoutManager.characterRange(forGlyphRange: glyphRange, actualGlyphRange: nil)
        guard charRange.length > 0 else { return }

        // Blockquote vertical accent bars.
        textStorage.enumerateAttribute(.mtplxBlockquoteDepth, in: charRange, options: []) { value, range, _ in
            guard let depth = value as? Int, depth > 0 else { return }
            let attrGlyphs = layoutManager.glyphRange(forCharacterRange: range, actualCharacterRange: nil)
            StreamingProseMarkdownFormatter.separatorStrongColor.setFill()
            layoutManager.enumerateLineFragments(forGlyphRange: attrGlyphs) { lineRect, _, _, _, _ in
                for level in 1...depth {
                    let barRect = NSRect(
                        x: CGFloat(level - 1) * 12 + 2,
                        y: lineRect.minY + 1,
                        width: 2,
                        height: max(2, lineRect.height - 2)
                    )
                    barRect.fill()
                }
            }
        }

        // Horizontal rules.
        textStorage.enumerateAttribute(.mtplxHorizontalRule, in: charRange, options: []) { value, range, _ in
            guard (value as? Bool) == true else { return }
            let attrGlyphs = layoutManager.glyphRange(forCharacterRange: range, actualCharacterRange: nil)
            StreamingProseMarkdownFormatter.separatorStrongColor.setFill()
            layoutManager.enumerateLineFragments(forGlyphRange: attrGlyphs) { lineRect, _, _, _, _ in
                let ruleRect = NSRect(
                    x: 0,
                    y: floor(lineRect.midY),
                    width: viewWidth,
                    height: 1
                )
                ruleRect.fill()
            }
        }
    }

    private var effectiveContainerWidth: CGFloat {
        if bounds.width > 1 { return bounds.width }
        if textContainer.containerSize.width > 1 { return textContainer.containerSize.width }
        return measuredWidth
    }

    private var currentBackingScale: CGFloat {
        StreamingStaticLayer.backingScale(for: self)
    }

    // The bands and their host are `StreamingStaticLayer`s: no change to
    // them ever animates, so nothing below opens a transaction to switch
    // animation off. One opened on a reveal tick is the outermost, and its
    // commit sent the window's whole layer tree to the window server in the
    // middle of the tick, before the pass that grows the bubble sent it
    // again: two commits and two composites for every frame of text.
    private func updateBandBackingScale() {
        let scale = currentBackingScale
        for band in bandLayers where abs(band.contentsScale - scale) >= 0.01 {
            band.contentsScale = scale
            band.setNeedsDisplay()
            bandInvalidationCounts[band.bandIndex, default: 0] += 1
        }
    }

    /// The shift that moves a point at `windowOrigin` onto the nearest
    /// whole device pixel, in this flipped view's coordinates (window y
    /// runs up, the view's runs down).
    static func devicePixelSnapOffset(windowOrigin: NSPoint, scale: CGFloat) -> CGSize {
        guard scale > 0 else { return .zero }
        func remainder(_ value: CGFloat) -> CGFloat {
            let pixels = value * scale
            let shift = (pixels.rounded() - pixels) / scale
            // Float noise on an aligned origin is not a shift.
            return abs(shift) < 0.001 ? 0 : shift
        }
        return CGSize(width: remainder(windowOrigin.x), height: -remainder(windowOrigin.y))
    }

    /// Core Animation bilinear-filters a bitmap layer whose origin falls
    /// between device pixels, which softens every glyph in it. The bands are
    /// integral in this view, but the view's own origin in the window need
    /// not be (a centered column on a 1x display sits on a half point), so
    /// the remainder is taken out with one sublayer translation. It moves
    /// no layout and costs nothing once applied.
    private func snapBandsToDevicePixels() {
        guard let window, let layer else { return }
        let offset = Self.devicePixelSnapOffset(
            windowOrigin: convert(NSPoint.zero, to: nil),
            scale: window.backingScaleFactor
        )
        guard offset != devicePixelSnapOffset else { return }
        devicePixelSnapOffset = offset
        layer.sublayerTransform = CATransform3DMakeTranslation(offset.width, offset.height, 0)
    }

    private func invalidateAllBands() {
        for band in bandLayers {
            band.setNeedsDisplay()
            bandInvalidationCounts[band.bandIndex, default: 0] += 1
        }
    }

    private func syncBandLayers(
        width: CGFloat,
        height: CGFloat,
        dirtyFromY: CGFloat,
        dirtyToY: CGFloat = .greatestFiniteMagnitude,
        forceRedrawAll: Bool
    ) {
        guard width > 1, let hostLayer = layer else { return }
        let neededCount = textStorage.length == 0
            ? 0
            : max(1, Int(ceil(max(1, height) / Self.bandHeight)))
        let scale = currentBackingScale

        // Remove excess trailing bands if chunk shrank (e.g. 64-line split).
        if bandLayers.count > neededCount {
            for index in neededCount..<bandLayers.count {
                bandLayers[index].removeFromSuperlayer()
            }
            bandLayers.removeSubrange(neededCount..<bandLayers.count)
        }

        // Update existing bands - untouched prefix bands keep their exact
        // frame and GPU backing texture without reallocation or redraw.
        let existingCount = bandLayers.count
        for index in 0..<existingCount {
            let band = bandLayers[index]
            let bandTopY = CGFloat(index) * Self.bandHeight
            let bandBottomY = bandTopY + Self.bandHeight
            let widthChanged = abs(band.frame.width - width) >= 0.5
            let scaleChanged = abs(band.contentsScale - scale) >= 0.01
            if widthChanged {
                band.frame = CGRect(x: 0, y: bandTopY, width: width, height: Self.bandHeight)
            }
            if scaleChanged {
                band.contentsScale = scale
            }
            if forceRedrawAll || widthChanged || scaleChanged {
                band.setNeedsDisplay()
                bandInvalidationCounts[index, default: 0] += 1
            } else if bandBottomY > dirtyFromY, bandTopY < dirtyToY {
                let localTop = max(0, dirtyFromY - bandTopY)
                let localBottom = min(Self.bandHeight, dirtyToY - bandTopY)
                let dirty = CGRect(
                    x: 0,
                    y: localTop,
                    width: width,
                    height: max(1, localBottom - localTop)
                )
                band.setNeedsDisplay(dirty)
                lastPartialBandDirtyRect = dirty
                bandInvalidationCounts[index, default: 0] += 1
            }
        }

        // Append newly uncovered trailing bands.
        if existingCount < neededCount {
            for index in existingCount..<neededCount {
                let band = StreamingProseBandLayer()
                band.owner = self
                band.bandIndex = index
                // Leave `isGeometryFlipped = false` so the band inherits
                // AppKit's flipped host coordinate system without double-flipping
                // (`band.contentsAreFlipped() == true` in both flipped and
                // unflipped superviews).
                band.isOpaque = false
                band.drawsAsynchronously = false
                band.needsDisplayOnBoundsChange = false
                band.contentsScale = scale
                band.contentsGravity = .topLeft
                band.frame = CGRect(
                    x: 0,
                    y: CGFloat(index) * Self.bandHeight,
                    width: width,
                    height: Self.bandHeight
                )
                hostLayer.addSublayer(band)
                band.setNeedsDisplay()
                bandLayers.append(band)
                bandInvalidationCounts[index, default: 0] += 1
            }
        }
    }

    private func updateWidthAndMeasureIfNeeded(_ width: CGFloat, notifyIntrinsicSize: Bool) {
        let targetSize = NSSize(width: width, height: .greatestFiniteMagnitude)
        let widthChanged = abs(textContainer.containerSize.width - targetSize.width) >= 0.5
        if !widthChanged && !layoutHeightDirty && abs(measuredWidth - width) < 0.5 {
            if needsFullBandSync || (textStorage.length > 0 && bandLayers.isEmpty) {
                needsFullBandSync = false
                syncBandLayers(width: width, height: measuredHeight, dirtyFromY: 0, forceRedrawAll: true)
            }
            return
        }
        if widthChanged {
            textContainer.containerSize = targetSize
            if textStorage.length > 0 {
                layoutManager.invalidateLayout(
                    forCharacterRange: NSRange(location: 0, length: textStorage.length),
                    actualCharacterRange: nil
                )
            }
        }
        let nextHeight = computeLaidOutHeight()
        measuredWidth = width
        layoutHeightDirty = false
        let heightChanged = abs(nextHeight - measuredHeight) >= 0.5
        if heightChanged {
            measuredHeight = nextHeight
            if notifyIntrinsicSize {
                intrinsicSizeInvalidationCount += 1
                invalidateIntrinsicContentSize()
            }
        }
        if widthChanged || heightChanged || needsFullBandSync || (textStorage.length > 0 && bandLayers.isEmpty) {
            needsFullBandSync = false
            syncBandLayers(
                width: width,
                height: measuredHeight,
                dirtyFromY: 0,
                forceRedrawAll: widthChanged || bandLayers.isEmpty
            )
        }
    }

    private func computeLaidOutHeight() -> CGFloat {
        layoutMeasurementCount += 1
        guard textStorage.length > 0 else {
            lastTailLineTopY = nil
            return 1
        }
        let lastRange = NSRange(location: textStorage.length - 1, length: 1)
        layoutManager.ensureLayout(forCharacterRange: lastRange)
        let glyphRange = layoutManager.glyphRange(forCharacterRange: lastRange, actualCharacterRange: nil)
        var height: CGFloat = 0
        if glyphRange.length > 0 {
            let usedRect = layoutManager.lineFragmentRect(
                forGlyphAt: NSMaxRange(glyphRange) - 1,
                effectiveRange: nil
            )
            height = usedRect.maxY
            lastTailLineTopY = max(0, floor(usedRect.minY) - Self.dirtyRectSlack)
        } else {
            lastTailLineTopY = nil
        }
        if layoutManager.extraLineFragmentTextContainer === textContainer {
            height = max(height, layoutManager.extraLineFragmentRect.maxY)
        }
        return max(1, ceil(height))
    }

    private func dirtyTopYForCharacterLocation(_ location: Int) -> CGFloat {
        guard textStorage.length > 0, location > 0 else { return 0 }
        let safeLoc = min(location, textStorage.length - 1)
        let charRange = NSRange(location: safeLoc, length: 1)
        layoutManager.ensureLayout(forCharacterRange: charRange)
        let glyphRange = layoutManager.glyphRange(forCharacterRange: charRange, actualCharacterRange: nil)
        guard glyphRange.length > 0 else { return 0 }
        let lineRect = layoutManager.lineFragmentRect(forGlyphAt: glyphRange.location, effectiveRange: nil)
        return max(0, floor(lineRect.minY) - Self.dirtyRectSlack)
    }
}

// MARK: - StreamingProseTextSurface (NSViewRepresentable)

struct StreamingProseTextSurface: NSViewRepresentable {
    let renderModel: StreamingRichRenderModel
    let proseID: Int
    var plainTextOnly: Bool = false

    @MainActor
    final class Coordinator {
        struct AppliedBlock {
            let id: Int
            let text: String
            let finalized: Bool
            let renderedUTF16Length: Int
            /// Cumulative UTF-16 offset immediately after this block in `textStorage`
            /// so prefix-offset lookups stay O(1) per 120 Hz tick.
            let endUTF16: Int
        }

        weak var surface: StreamingProseNSView?
        var renderModel: StreamingRichRenderModel?
        var proseID: Int?
        var plainTextOnly: Bool = false
        var applied: [AppliedBlock] = []
        /// Test-visible count of block-refresh deliveries received by this chunk
        /// coordinator, used to verify frozen chunks incur zero per-tick visits.
        private(set) var refreshCount: Int = 0
        /// Test-visible count of pure tail-delta appends that avoided replacing
        /// the whole active line in `NSTextStorage`.
        fileprivate(set) var tailDeltaAppendCount: Int = 0

        func attach(
            renderModel: StreamingRichRenderModel,
            proseID: Int,
            plainTextOnly: Bool = false,
            surface: StreamingProseNSView
        ) {
            let surfaceChanged = self.surface !== surface
            self.surface = surface
            let sameSource = self.renderModel === renderModel
                && self.proseID == proseID
                && self.plainTextOnly == plainTextOnly
            if !sameSource || surfaceChanged {
                if let oldModel = self.renderModel, let oldID = self.proseID {
                    oldModel.unregisterProseSubscriber(id: oldID, owner: self)
                }
                self.renderModel = renderModel
                self.proseID = proseID
                self.plainTextOnly = plainTextOnly
                applied.removeAll(keepingCapacity: true)
                renderModel.registerProseSubscriber(id: proseID, owner: self) { [weak self] blocks in
                    self?.refresh(blocks: blocks)
                }
                if let blocks = renderModel.proseBlocks(for: proseID) {
                    refresh(blocks: blocks)
                }
            } else if !renderModel.isProseFrozen(id: proseID),
                      let blocks = renderModel.proseBlocks(for: proseID)
            {
                refresh(blocks: blocks)
            }
        }

        private func refresh(blocks: [StreamingDocumentBlock]) {
            guard let surface else { return }
            refreshCount += 1
            UIStreamPerfProbe.renderTimed(.applyRender, size: blocks.count) {
                StreamingProseTextSurface.apply(
                    blocks: blocks,
                    to: surface,
                    coordinator: self,
                    plainTextOnly: plainTextOnly
                )
            }
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> StreamingProseNSView {
        let surface = StreamingProseNSView(frame: .zero)
        context.coordinator.attach(
            renderModel: renderModel,
            proseID: proseID,
            plainTextOnly: plainTextOnly,
            surface: surface
        )
        return surface
    }

    func updateNSView(_ surface: StreamingProseNSView, context: Context) {
        context.coordinator.attach(
            renderModel: renderModel,
            proseID: proseID,
            plainTextOnly: plainTextOnly,
            surface: surface
        )
    }

    func sizeThatFits(
        _ proposal: ProposedViewSize,
        nsView: StreamingProseNSView,
        context: Context
    ) -> CGSize? {
        let width = proposal.width ?? nsView.bounds.width
        guard width.isFinite, width > 1 else {
            return CGSize(width: max(1, proposal.width ?? 1), height: max(1, nsView.measuredHeight))
        }
        let height = nsView.fittingHeight(forWidth: width)
        return CGSize(width: width, height: height)
    }

    /// Incrementally applies `blocks` into `surface.textStorage`. Frozen
    /// prefix blocks and coalesced line-segment merges skip formatting and
    /// TextKit mutation entirely; pure tail-character appends append ONLY the
    /// delta at the end of `NSTextStorage`; only changed trailing lines format.
    @MainActor
    static func apply(
        blocks: [StreamingDocumentBlock],
        to surface: StreamingProseNSView,
        coordinator: Coordinator,
        plainTextOnly: Bool = false
    ) {
        reconcileFrozenMerges(blocks: blocks, coordinator: coordinator)

        var common = 0
        let pairCount = min(coordinator.applied.count, blocks.count)
        while common < pairCount {
            let old = coordinator.applied[common]
            let new = blocks[common]
            guard old.id == new.id, old.text == new.text else { break }
            common += 1
        }

        if common == coordinator.applied.count, common == blocks.count {
            return
        }

        let storage = surface.textStorage

        // Fast path: mid-line tail-only character append on a simple plain body
        // line OR an already-styled Markdown line (heading, list, quote, closed
        // bold/code) when the incoming delta contains no syntax delimiters.
        // Appends ONLY the newly arrived UTF-16 delta at `storage.length` without
        // re-formatting or invalidating existing glyphs of the active line.
        if blocks.count == coordinator.applied.count,
           common == blocks.count - 1
        {
            let oldTail = coordinator.applied[common]
            let newTail = blocks[common]
            if oldTail.id == newTail.id,
               !oldTail.text.isEmpty,
               newTail.text.count > oldTail.text.count,
               newTail.text.hasPrefix(oldTail.text),
               oldTail.endUTF16 == storage.length,
               storage.length > 0,
               !oldTail.text.contains("\n"),
               !newTail.text.contains("\n")
            {
                let delta = String(newTail.text.dropFirst(oldTail.text.count))
                let canTailAppend = plainTextOnly
                    || StreamingProseMarkdownFormatter.canAppendPlainDelta(to: oldTail.text, delta: delta)
                if canTailAppend {
                    let editLocation = storage.length
                    let tailAttributes: [NSAttributedString.Key: Any] = plainTextOnly
                        ? StreamingProseMarkdownFormatter.bodyBaseAttributes
                        : storage.attributes(at: editLocation - 1, effectiveRange: nil)
                    let attrDelta = NSAttributedString(
                        string: delta,
                        attributes: tailAttributes
                    )
                    let oldLineTopY = surface.capturePreEditTopY(forEditAt: editLocation)
                    storage.beginEditing()
                    storage.replaceCharacters(
                        in: NSRange(location: editLocation, length: 0),
                        with: attrDelta
                    )
                    storage.endEditing()
                    coordinator.applied[common] = Coordinator.AppliedBlock(
                        id: newTail.id,
                        text: newTail.text,
                        finalized: newTail.finalized,
                        renderedUTF16Length: oldTail.renderedUTF16Length + attrDelta.length,
                        endUTF16: oldTail.endUTF16 + attrDelta.length
                    )
                    coordinator.tailDeltaAppendCount += 1
                    surface.textDidChange(
                        editedCharacterLocation: editLocation,
                        previousLineTopY: oldLineTopY
                    )
                    return
                }
            }
        }

        let unchangedUTF16 = common > 0 ? coordinator.applied[common - 1].endUTF16 : 0

        let suffix = NSMutableAttributedString()
        var nextApplied = Array(coordinator.applied.prefix(common))
        nextApplied.reserveCapacity(blocks.count)
        var runningEndUTF16 = unchangedUTF16

        for index in common..<blocks.count {
            let block = blocks[index]
            let hasSeparator = index > 0
            if hasSeparator {
                suffix.append(StreamingProseMarkdownFormatter.separatorNewline)
            }
            let formatted = plainTextOnly
                ? StreamingProseMarkdownFormatter.formatPlainBlock(block.text)
                : StreamingProseMarkdownFormatter.formatBlock(
                    block.text,
                    finalized: block.finalized
                )
            suffix.append(formatted)
            let blockUTF16 = (hasSeparator ? 1 : 0) + formatted.length
            runningEndUTF16 += blockUTF16
            nextApplied.append(Coordinator.AppliedBlock(
                id: block.id,
                text: block.text,
                finalized: block.finalized,
                renderedUTF16Length: blockUTF16,
                endUTF16: runningEndUTF16
            ))
        }

        let replaceLocation = min(unchangedUTF16, storage.length)
        let replaceLength = max(0, storage.length - replaceLocation)
        let oldLineTopY = surface.capturePreEditTopY(forEditAt: replaceLocation)
        storage.beginEditing()
        storage.replaceCharacters(
            in: NSRange(location: replaceLocation, length: replaceLength),
            with: suffix
        )
        storage.endEditing()
        coordinator.applied = nextApplied
        surface.textDidChange(
            editedCharacterLocation: replaceLocation,
            previousLineTopY: oldLineTopY
        )
    }

    /// Collapses coordinator metadata when `StreamingDocumentStore` folds a
    /// contiguous run of frozen lines into one multiline segment block.
    /// Because each line formats identically whether single or merged, the
    /// storage is already exact and needs zero mutation or redraw.
    @MainActor
    private static func reconcileFrozenMerges(
        blocks: [StreamingDocumentBlock],
        coordinator: Coordinator
    ) {
        guard !coordinator.applied.isEmpty, !blocks.isEmpty else { return }

        let old = coordinator.applied
        var normalized: [Coordinator.AppliedBlock] = []
        normalized.reserveCapacity(blocks.count)
        var oldIndex = 0
        var newIndex = 0

        while oldIndex < old.count, newIndex < blocks.count {
            let previous = old[oldIndex]
            let current = blocks[newIndex]

            if previous.id == current.id, previous.text == current.text {
                normalized.append(previous)
                oldIndex += 1
                newIndex += 1
                continue
            }

            guard previous.id == current.id, current.text.contains("\n") else { break }

            var mergedText = ""
            var mergedUTF16Length = 0
            var scan = oldIndex
            var matched = false
            while scan < old.count {
                if scan > oldIndex {
                    mergedText.append("\n")
                }
                mergedText.append(old[scan].text)
                mergedUTF16Length += old[scan].renderedUTF16Length

                if mergedText == current.text {
                    normalized.append(Coordinator.AppliedBlock(
                        id: current.id,
                        text: current.text,
                        finalized: current.finalized,
                        renderedUTF16Length: mergedUTF16Length,
                        endUTF16: old[scan].endUTF16
                    ))
                    oldIndex = scan + 1
                    newIndex += 1
                    matched = true
                    break
                }
                guard current.text.hasPrefix(mergedText) else { break }
                scan += 1
            }
            guard matched else { break }
        }

        guard oldIndex > 0 else { return }
        normalized.append(contentsOf: old[oldIndex...])
        coordinator.applied = normalized
    }
}
