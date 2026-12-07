import Foundation

// Legacy text-level inverse text normalization (applyITN), used only as a
// fallback for modes that produce no token output (e.g. plain CTC).  The
// runtime's real ITN is token-driven and lives in AppleTantor.swift /
// AppleTantorAssets.swift.
//
// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

// Inverse text normalization matching the observable behaviour of the Apple
// dictation asset's post-processing for the patterns present in the corpus:
//   - percentages: 百分之四 -> 4%
//   - currency:    五百元   -> ¥500
//   - myriads:     十七万   -> 170,000 ; 七千万 -> 70,000,000
//   - large unit:  七千亿   -> 7000亿  (亿 is kept as a unit)
//   - decimals:    二十一点零八亿 -> 21.08亿
//   - years:       二零一二 -> 2012
// It deliberately leaves bare compounds such as 一二线 untouched, matching the
// runtime output.

private let chineseDigits: [Character: Int] = [
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
]

private let numeralCharacters = Set(
    "零〇一二三四五六七八九两十百千万亿点"
)

private func chineseInteger(_ text: String) -> Int? {
    var total = 0
    var section = 0
    var number = 0
    var saw = false
    var digitRun = false
    for ch in text {
        if let digit = chineseDigits[ch] {
            // Bare digit sequences (二零一二) are read digit by digit.
            number = digitRun ? number * 10 + digit : digit
            digitRun = true
            saw = true
        } else if ch == "十" {
            digitRun = false
            section += (number == 0 ? 1 : number) * 10
            number = 0
            saw = true
        } else if ch == "百" {
            digitRun = false
            section += (number == 0 ? 1 : number) * 100
            number = 0
            saw = true
        } else if ch == "千" {
            digitRun = false
            section += (number == 0 ? 1 : number) * 1000
            number = 0
            saw = true
        } else if ch == "万" {
            digitRun = false
            section += number
            total += section * 10_000
            section = 0
            number = 0
            saw = true
        } else if ch == "亿" {
            digitRun = false
            section += number
            total += section * 100_000_000
            section = 0
            number = 0
            saw = true
        } else {
            return nil
        }
    }
    return saw ? total + section + number : nil
}

/// Integer in Arabic digits with thousands separators, matching the asset's
/// formatting (e.g. 170,000; 70,000,000).
private func grouped(_ value: Int) -> String {
    // The runtime only inserts separators for values of 10,000 and above
    // (2000 and 2012 stay unseparated; 170,000 becomes 170,000).
    if value < 10_000 { return String(value) }
    let digits = String(value)
    var result = ""
    for (index, ch) in digits.enumerated() {
        if index > 0 && (digits.count - index) % 3 == 0 {
            result.append(",")
        }
        result.append(ch)
    }
    return result
}

private func plain(_ value: Int) -> String { String(value) }

private func chineseDecimal(_ text: String) -> String? {
    let parts = text.split(separator: "点", omittingEmptySubsequences: false)
    guard parts.count == 2 else { return nil }
    guard let integer = chineseInteger(String(parts[0])),
          let fraction = chineseInteger(String(parts[1])) else { return nil }
    var fractionText = String(fraction)
    // Preserve leading zeros of the fractional part.
    let expected = parts[1].count
    while fractionText.count < expected {
        fractionText = "0" + fractionText
    }
    return "\(integer).\(fractionText)"
}

private func isSingleDigit(_ ch: Character) -> Bool {
    "零〇一二三四五六七八九两".contains(ch)
}

private func containsMagnitude(_ run: String) -> Bool {
    run.contains { "十百千万亿".contains($0) }
}

/// Converts a run of Chinese numerals to digits, preserving a trailing 亿 unit
/// (the runtime keeps it) while absorbing 万 and smaller units.
///
/// Captured runtime behaviour (aishell oracle partials): a bare digit+亿
/// (七亿) is left untouched, a stray leading digit before a structured
/// number stays (三四千 -> 三4000), and a stray trailing digit after one
/// stays (十二五 -> 12五).
private func convertNumeralRun(_ run: String) -> String? {
    let chars = Array(run)
    if appleASRCachedEnvironment["ITN_DEBUG"] != nil {
        FileHandle.standardError.write(Data("run=[\(run)]\n".utf8))
    }
    // Digit-string (year-like) runs have no magnitude units: 二零一二 -> 2012.
    if !containsMagnitude(run) {
        if chars.count == 1 {
            return chineseDigit(chars[0]).map(String.init) ?? String(chars[0])
        }
        var digits = ""
        for ch in chars {
            guard let value = chineseDigit(ch) else { return nil }
            digits += String(value)
        }
        return digits
    }
    // A bare digit + 亿 (七亿) is left in Chinese (captured 0073 七亿元).
    if run.hasSuffix("亿"), chars.count == 2, isSingleDigit(chars[0]) {
        return nil
    }
    // Runs with units: split at digit-digit boundaries.  A valid Chinese
    // number never places two bare digits next to each other (三千四百 is
    // unit-separated), so a digit following a digit starts a new number:
    //   三四千  -> 三 | 四千      (captured 三4000)
    //   十二五  -> 十二 | 五      (captured 12五)
    //   五百九十三二万 -> 五百九十三 | 二万  (captured 593 20,000)
    var pieces: [String] = []
    var current = ""
    var previousWasDigit = false
    var afterPoint = false
    for ch in chars {
        if ch == "点" {
            afterPoint = true
            current.append(ch)
            previousWasDigit = false
            continue
        }
        let digit = isSingleDigit(ch)
        if digit, previousWasDigit, !afterPoint {
            pieces.append(current)
            current = ""
        }
        current.append(ch)
        previousWasDigit = digit
    }
    if !current.isEmpty { pieces.append(current) }
    let converted = pieces.map { piece -> String in
        let pieceChars = Array(piece)
        if pieceChars.count == 1, isSingleDigit(pieceChars[0]) {
            return piece
        }
        // A digit+亿 piece produced by the split is expanded to full digits
        // (captured: 一两亿 -> 一200,000,000), while un-split 亿 runs keep the
        // unit form (一百六十七亿 -> 167亿, 七千亿 -> 7000亿).
        if pieceChars.count == 2, isSingleDigit(pieceChars[0]),
           pieceChars[1] == "亿",
           let value = chineseDigit(pieceChars[0]) {
            return grouped(value * 100_000_000)
        }
        return convertStructured(piece) ?? piece
    }
    // Consecutive converted numeric pieces are separated by a space
    // (captured 593 20,000); kept Chinese digits join directly (三4000).
    var result = ""
    for (index, piece) in converted.enumerated() {
        if index > 0 {
            let bothNumeric = piece.first?.isASCII == true
                && result.last?.isASCII == true
            if bothNumeric { result += " " }
        }
        result += piece
    }
    return result
}

private func chineseDigit(_ ch: Character) -> Int? {
    switch ch {
    case "零", "〇": return 0
    case "一": return 1
    case "二", "两": return 2
    case "三": return 3
    case "四": return 4
    case "五": return 5
    case "六": return 6
    case "七": return 7
    case "八": return 8
    case "九": return 9
    default: return nil
    }
}

private func convertStructured(_ run: String) -> String? {
    if run.contains("点") {
        if run.hasSuffix("亿") {
            let body = String(run.dropLast())
            guard let value = chineseDecimal(body) else { return nil }
            return value + "亿"
        }
        return chineseDecimal(run)
    }
    if run.hasSuffix("亿") {
        let body = String(run.dropLast())
        guard !body.isEmpty, let value = chineseInteger(body) else {
            return nil
        }
        return plain(value) + "亿"
    }
    // chineseInteger already applies 万/亿 scaling internally.
    guard let value = chineseInteger(run) else { return nil }
    return grouped(value)
}

private func replacingRuns(
    in text: String,
    transform: (String) -> String?
) -> String {
    var result = ""
    var run = ""
    func flush() {
        if run.isEmpty { return }
        if let converted = transform(run) {
            result += converted
        } else {
            result += run
        }
        run = ""
    }
    for ch in text {
        if numeralCharacters.contains(ch) {
            run.append(ch)
        } else {
            flush()
            result.append(ch)
        }
    }
    flush()
    return result
}

func applyITN(_ text: String) -> String {
    var value = text
    // 百分之X -> X%
    if let regex = try? NSRegularExpression(
        pattern: "百分之([零〇一二三四五六七八九两十百千万点]+)"
    ) {
        let range = NSRange(value.startIndex..., in: value)
        var replacements: [(Range<String.Index>, String)] = []
        regex.enumerateMatches(in: value, range: range) { match, _, _ in
            guard let match, let runRange = Range(match.range(at: 1), in: value),
                  let converted = convertNumeralRun(String(value[runRange]))
            else { return }
            let percent = converted.hasSuffix("亿")
                ? converted : converted
            replacements.append((Range(match.range, in: value)!, percent + "%"))
        }
        for (range, replacement) in replacements.reversed() {
            value.replaceSubrange(range, with: replacement)
        }
    }
    // X元 -> ¥X
    var currency = ""
    var index = value.startIndex
    while index < value.endIndex {
        let ch = value[index]
        if numeralCharacters.contains(ch) {
            var end = index
            while end < value.endIndex, numeralCharacters.contains(value[end]) {
                end = value.index(after: end)
            }
            let run = String(value[index..<end])
            if end < value.endIndex, value[end] == "元",
               !run.hasSuffix("亿") {   // captured: 七千亿元 keeps 亿 (no ¥)
                if let converted = convertNumeralRun(run) {
                    var body = converted.replacingOccurrences(
                        of: "亿",
                        with: ""
                    )
                    // A stray leading digit before a structured number stays
                    // outside the currency marker (三四千元 -> 三¥4000).
                    var prefix = ""
                    var rest = Substring(body)
                    while let first = rest.first,
                          !("0123456789".contains(first)) {
                        prefix.append(first)
                        rest = rest.dropFirst()
                    }
                    body = String(rest)
                    currency += prefix + "¥" + body
                    index = value.index(after: end)
                    continue
                }
            }
            currency += run
            index = end
            continue
        }
        currency.append(ch)
        index = value.index(after: index)
    }
    value = currency
    // Remaining numeral runs, with the runtime's conservation rules:
    //   - runs carrying units (十百千万亿点) convert when followed by a
    //     measure word, or when they end in 万/亿;
    //   - bare four-digit sequences are years;
    //   - short bare compounds such as 一线 / 二线 are left untouched.
    let measureWords: Set<Character> = [
        "元", "年", "秒", "天", "人", "家", "套", "个", "岁", "名",
        "倍", "成", "万", "亿", "点", "辆", "次", "条", "项", "所",
    ]
    let unitCharacters = Set("十百千万亿点")
    var general = ""
    var cursor = value.startIndex
    while cursor < value.endIndex {
        let ch = value[cursor]
        if numeralCharacters.contains(ch) {
            var end = cursor
            while end < value.endIndex, numeralCharacters.contains(value[end]) {
                end = value.index(after: end)
            }
            let run = String(value[cursor..<end])
            let next: Character? = end < value.endIndex ? value[end] : nil
            let hasUnit = run.contains { unitCharacters.contains($0) }
            let bareDigits = run.allSatisfy { chineseDigits[$0] != nil }
            let isYear = bareDigits && run.count == 4
            // Bare digit compounds (一线/一家/零三) stay untouched except
            // four-digit years and counts before 秒/天 (一秒->1秒, 五天->5天),
            // matching the runtime text for the corpus.
            // The asset converts bare digits before 秒 (一秒 -> 1秒) but
            // keeps 天 as Chinese (五天 stays 五天); verified against the
            // captured simulator hypotheses.
            let bareMeasures: Set<Character> = ["秒"]
            let shouldConvert = hasUnit
                ? (run.hasSuffix("万") || run.hasSuffix("亿")
                    || (run.count >= 3
                        && isSingleDigit(run.last!)
                        && containsMagnitude(String(run.dropLast())))
                    || (next.map { measureWords.contains($0) } ?? false))
                : (isYear
                    || (next.map { bareMeasures.contains($0) } ?? false))
            if shouldConvert, let converted = convertNumeralRun(run) {
                general += converted
            } else {
                general += run
            }
            cursor = end
            continue
        }
        general.append(ch)
        cursor = value.index(after: cursor)
    }
    value = general
    // Four-character year sequences followed by 年.
    if let regex = try? NSRegularExpression(
        pattern: "([零〇一二三四五六七八九]{4})年"
    ) {
        let range = NSRange(value.startIndex..., in: value)
        var replacements: [(Range<String.Index>, String)] = []
        regex.enumerateMatches(in: value, range: range) { match, _, _ in
            guard let match, let runRange = Range(match.range(at: 1), in: value)
            else { return }
            let run = String(value[runRange])
            var digits = ""
            for ch in run {
                if let d = chineseDigits[ch] { digits += String(d) }
            }
            replacements.append((Range(match.range, in: value)!, digits + "年"))
        }
        for (range, replacement) in replacements.reversed() {
            value.replaceSubrange(range, with: replacement)
        }
    }
    return value
}
