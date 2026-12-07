import Foundation

// Fusion realigner: re-scores decoder candidate paths with the asset
// pronunciation lexicon and Kaldi fusion transition model (AppleLexicon,
// KaldiFusionTransitionModel, AppleFusionRealigner).  It computes alignment
// costs only; it does not rewrite the winning word sequence.
//
// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

struct KaldiTransitionRecord {
    let transition: Int
    let hmmState: Int
    let pdf: Int
}

struct KaldiFusionTransitionModel {
    let records: [Int: [KaldiTransitionRecord]]
    let logProbabilities: [Int: [Int: Float]]

    static func read(_ url: URL) throws -> KaldiFusionTransitionModel {
        let text = try String(contentsOf: url, encoding: .utf8)
        let triples = try taggedSection("Triples", in: text)
        let logProbText = try taggedSection("LogProbs", in: text)
        var grouped: [Int: [KaldiTransitionRecord]] = [:]
        for line in triples.split(whereSeparator: \.isNewline).dropFirst() {
            let fields = line.split(whereSeparator: \.isWhitespace)
            guard fields.count == 3,
                  let transition = Int(fields[0]),
                  let state = Int(fields[1]),
                  let pdf = Int(fields[2]) else {
                continue
            }
            grouped[transition, default: []].append(
                KaldiTransitionRecord(
                    transition: transition,
                    hmmState: state,
                    pdf: pdf
                )
            )
        }
        guard !grouped.isEmpty else {
            throw FSTError.invalid("empty fusion transition model")
        }
        let values = logProbText
            .replacingOccurrences(of: "[", with: " ")
            .replacingOccurrences(of: "]", with: " ")
            .split(whereSeparator: \.isWhitespace)
            .compactMap { Float($0) }
        var probabilities: [Int: [Int: Float]] = [:]
        var cursor = 0
        for transition in grouped.keys.sorted() {
            guard let records = grouped[transition] else { continue }
            guard cursor + records.count <= values.count else {
                throw FSTError.invalid("truncated fusion LogProbs")
            }
            for (index, record) in records.enumerated() {
                probabilities[transition, default: [:]][record.hmmState]
                    = values[cursor + index]
            }
            cursor += records.count
        }
        return KaldiFusionTransitionModel(
            records: grouped,
            logProbabilities: probabilities
        )
    }

    private static func taggedSection(
        _ tag: String,
        in text: String
    ) throws -> Substring {
        guard let opening = text.range(of: "<\(tag)>"),
              let closing = text.range(
                of: "</\(tag)>",
                range: opening.upperBound..<text.endIndex
              ) else {
            throw FSTError.invalid("missing \(tag) in fusion model")
        }
        return text[opening.upperBound..<closing.lowerBound]
    }
}

struct LexiconEntry {
    let word: String
    let pronunciations: [[String]]
}

/// Word → pronunciation table over the QSR-LEX-V00 payload.
///
/// The 13 MB file parses eagerly in ~0.6-0.8s (≈380k entries × ~2.7
/// pronunciations of String allocation), but the realigner only ever
/// looks up the ~10² words of the rescore lattice.  The build therefore
/// scans the payload once to index word → entry (strings only, no
/// pronunciation parsing) and parses an entry's pronunciations lazily on
/// first lookup — bit-identical lookups, ~90% less parse work.
struct AppleLexicon {
    private let data: [UInt8]
    private let payloadStart: Int
    private let offsets: [Int]
    private let wordToIndex: [String: Int]
    // Reference-boxed memo so lookups work through a `let` lexicon (the
    // index pass runs on the init thread; lookups are single-threaded
    // during the rescore stage, after the init join).
    private let parsedBox = ParsedEntryBox()

    private final class ParsedEntryBox {
        var parsed: [Int: LexiconEntry] = [:]
    }

    /// Dictionary-style lookup (same call sites previously used
    /// `entries[word]`); parses the entry on first access.
    subscript(word: String) -> LexiconEntry? {
        guard let index = wordToIndex[word] else { return nil }
        if let cached = parsedBox.parsed[index] { return cached }
        guard let entry = AppleLexicon.parseEntry(
            data, payloadStart: payloadStart,
            offset: offsets[index]) else { return nil }
        parsedBox.parsed[index] = entry
        return entry
    }

    private static func zeroTerminated(
        _ data: [UInt8], from: Int
    ) -> Int? {
        var index = from
        while index < data.count {
            if data[index] == 0 { return index }
            index += 1
        }
        return nil
    }

    /// Full entry parse at `offset` (relative to payloadStart): the NUL-
    /// terminated word, a UInt32 pronunciation count, then that many
    /// NUL-terminated whitespace-separated pronunciation strings.
    private static func parseEntry(
        _ data: [UInt8], payloadStart: Int, offset: Int
    ) -> LexiconEntry? {
        let base = payloadStart + offset
        guard base < data.count,
              let wordStop = zeroTerminated(data, from: base) else {
            return nil
        }
        let word = String(
            decoding: data[base..<wordStop], as: UTF8.self)
        var position = wordStop + 1 - payloadStart
        let countBase = payloadStart + position
        guard countBase + 4 <= data.count else { return nil }
        let pronunciationCount = Int(readUInt32(data, countBase))
        position += 4
        var pronunciations: [[String]] = []
        pronunciations.reserveCapacity(pronunciationCount)
        for _ in 0..<pronunciationCount {
            let start = payloadStart + position
            guard start < data.count,
                  let stop = zeroTerminated(data, from: start) else {
                return nil
            }
            pronunciations.append(splitTokens(data, start..<stop))
            position = stop + 1 - payloadStart
        }
        return LexiconEntry(word: word, pronunciations: pronunciations)
    }

    /// `string.split(whereSeparator: \.isWhitespace).map(String.init)`
    /// over a raw byte range — the pronunciation strings are ASCII phone
    /// symbols, so a byte scan splits on exactly the same whitespace.
    private static func splitTokens(
        _ data: [UInt8], _ range: Range<Int>
    ) -> [String] {
        var tokens: [String] = []
        var index = range.lowerBound
        var tokenStart = -1
        while index < range.upperBound {
            let byte = data[index]
            let isWhitespace = byte == 0x20
                || (byte >= 0x09 && byte <= 0x0D)
            if isWhitespace {
                if tokenStart >= 0 {
                    tokens.append(String(
                        decoding: data[tokenStart..<index],
                        as: UTF8.self))
                    tokenStart = -1
                }
            } else if tokenStart < 0 {
                tokenStart = index
            }
            index += 1
        }
        if tokenStart >= 0 {
            tokens.append(String(
                decoding: data[tokenStart..<range.upperBound],
                as: UTF8.self))
        }
        return tokens
    }

    static func read(_ url: URL) throws -> AppleLexicon {
        let rawData = try Data(contentsOf: url, options: [.mappedIfSafe])
        guard rawData.count >= 20,
              rawData.prefix(11) == Data("QSR-LEX-V00".utf8) else {
            throw FSTError.invalid("unsupported lexicon.map")
        }
        let data = [UInt8](rawData)
        let count = Int(readUInt32(data, 12))
        let tableEnd = 16 + count * 4
        guard count > 0, tableEnd + 8 <= data.count else {
            throw FSTError.invalid("invalid lexicon offset table")
        }
        var offsets: [Int] = []
        offsets.reserveCapacity(count)
        for index in 0..<count {
            offsets.append(Int(readUInt32(data, 16 + index * 4)))
        }
        let payloadStart = tableEnd + 8
        // Index pass: word strings only (NUL scans past each entry's
        // pronunciation block keep the position bookkeeping without
        // materializing any pronunciation).
        var wordToIndex: [String: Int] = [:]
        wordToIndex.reserveCapacity(count)
        for index in 0..<count {
            let base = payloadStart + offsets[index]
            guard base < data.count,
                  let wordStop = zeroTerminated(data, from: base) else {
                throw FSTError.invalid("unterminated lexicon string")
            }
            let word = String(
                decoding: data[base..<wordStop], as: UTF8.self)
            var position = wordStop + 1 - payloadStart
            let countBase = payloadStart + position
            guard countBase + 4 <= data.count else {
                throw FSTError.invalid("truncated lexicon entry \(word)")
            }
            let pronunciationCount = Int(readUInt32(data, countBase))
            position += 4
            for _ in 0..<pronunciationCount {
                let start = payloadStart + position
                guard start < data.count,
                      let stop = zeroTerminated(data, from: start) else {
                    throw FSTError.invalid(
                        "unterminated lexicon string")
                }
                position = stop + 1 - payloadStart
            }
            wordToIndex[word] = index
        }
        return AppleLexicon(
            data: data,
            payloadStart: payloadStart,
            offsets: offsets,
            wordToIndex: wordToIndex
        )
    }
}

func readLexiconWords(_ url: URL) throws -> [String] {
    let data = try Data(contentsOf: url, options: [.mappedIfSafe])
    guard data.count >= 20,
          data.prefix(11) == Data("QSR-LEX-V00".utf8) else {
        throw FSTError.invalid("unsupported lexicon.map")
    }
    let count = Int(readUInt32(data, 12))
    let tableEnd = 16 + count * 4
    guard count > 0, tableEnd + 8 <= data.count else {
        throw FSTError.invalid("invalid lexicon offset table")
    }
    var offsets: [Int] = []
    offsets.reserveCapacity(count)
    for index in 0..<count {
        offsets.append(Int(readUInt32(data, 16 + index * 4)))
    }
    let payload = data.subdata(in: (tableEnd + 8)..<data.count)
    func string(_ position: Int) -> String {
        guard position < payload.count,
              let stop = payload[position...].firstIndex(of: 0) else {
            return ""
        }
        return String(data: payload[position..<stop], encoding: .utf8) ?? ""
    }
    return offsets.map(string)
}

struct RealignedCandidate {
    let text: String
    let cost: Float
    let originalCost: Float
    let alignmentCost: Float
    let transitionCost: Float
    let transitions: [Int]
    let positions: [Int]
}

/// Exact fusion-realign scores for one word sequence (captured and verified
/// bit-close on aishell_0039/0146 against the runtime's realigned lattice,
/// traces/cutoff-0039fp.jsonl / cutoff-0146fp.jsonl):
///   w1 = forwardArcCost*(#A+#D) + selfLoopCost*#C + wordCost*(N+1)
///   w2 = amScale * sum_rows -(phone_act[row,pdf] - lnPrior[pdf])
/// with forwardArcCost = 0.7625680 (1.1*ln2 + 1.06e-4), selfLoopCost =
/// 0.2*ln2, wordCost = 0.6933588 (ln2 + 2.12e-4).  The alignment Viterbi
/// runs over floor((padded-6)/3)+1 rows (padded = fbank frames + 20
/// trailing-silence frames), with an optional `sil` phone at the utterance
/// start/end and at every word junction; each lexicon phone occupies
/// 2..n consecutive rows (A row, self-loop rows, D row) or is skipped via
/// the B arc at forwardArcCost.
struct FusionScores {
    let w1: Float
    let w2: Float
}

final class AppleFusionRealigner {
    let transitionModel: KaldiFusionTransitionModel
    let lexicon: AppleLexicon
    let phoneIDs: [String: Int]
    let wordBoundary: [Int: String]
    let silenceLabels: Set<Int>
    let unpronounced: Set<Int>
    let classCounts: [Float]
    let amScale: Float
    let preAlignedScale: Float
    let postAlignedScale: Float
    let wordMap: AppleWordMap
    private(set) var diagnostics: [String: Any] = [:]

    // Runtime constants measured from the captured realigned lattice.
    private static let forwardArcCost: Float = 0.7625680
    private static let selfLoopCost: Float = 0.2 * 0.6931471805599453
    private static let wordCost: Float = 0.6933588

    init(asset: URL, wordMap: AppleWordMap) throws {
        self.wordMap = wordMap
        transitionModel = try KaldiFusionTransitionModel.read(
            asset.appendingPathComponent("AM-Conformer/am-fusion/final.mdl")
        )
        lexicon = try AppleLexicon.read(
            asset.appendingPathComponent("graph/production/lexicon.map")
        )
        phoneIDs = try readIndexedSymbols(
            asset.appendingPathComponent("AM-Conformer/am-fusion/phones.txt")
        )
        wordBoundary = try readWordBoundaryKinds(
            asset: asset,
            path: "AM-Conformer/word_boundary.int"
        )
        silenceLabels = Set(
            try String(
                contentsOf: asset.appendingPathComponent(
                    "AM-Conformer/am-fusion/silence.csl"
                ),
                encoding: .utf8
            ).split { $0 == ":" || $0.isWhitespace }
                .compactMap { Int($0) }
        )
        unpronounced = Set(
            try readLines(
                asset.appendingPathComponent(
                    "graph/production/unpronounced-words.txt"
                )
            ).compactMap { Int($0.split(whereSeparator: \.isWhitespace).first ?? "") }
        )
        let countText = try String(
            contentsOf: asset.appendingPathComponent(
                "AM-Conformer/am-fusion/ali_train_pdf.counts"
            ),
            encoding: .utf8
        )
        classCounts = countText
            .trimmingCharacters(in: CharacterSet(charactersIn: "[] \n"))
            .split(whereSeparator: \.isWhitespace)
            .compactMap { Float($0) }
        amScale = 0.5
        preAlignedScale = 0.8
        postAlignedScale = 0.2
    }

    struct WordAlignment {
        let word: String
        let wordID: Int
        let outputSymbol: Int
        let transitionCost: Float
        let emissionCost: Float
        let startFrame: Int
        let endFrame: Int
    }

    /// Per-word alignment for one word sequence: runs the same Viterbi as
    /// realign() but returns the per-word (transition, emission) split that
    /// the runtime's SimpleFstLmRescorer::computeLmScore stage produces
    /// (captured stage-3 lattice arcs in traces/cutoff-0092lat.jsonl).
    func alignWords(
        lmWords: [Int],
        outputSymbols: [Int],
        tokenLogits: [[Float]]
    ) -> [WordAlignment]? {
        // Filter output symbols to word arcs (non-zero labels); each scored
        // word has exactly one non-zero output symbol.
        let wordSymbols = outputSymbols.filter { $0 > 0 }
        var wordSpans: [(word: String, id: Int, symbol: Int,
                          transitions: [Int])] = []
        for (index, wordID) in lmWords.enumerated() {
            let symbol = index < wordSymbols.count
                ? wordSymbols[index] : 0
            // Lexicon keys keep the full wordmap entry name (e.g.
            // "一\number"), while displayText strips the \suffix ("一").
            // Try the full symbol text first, then the display text.
            var word: String? = nil
            if symbol > 0, symbol < wordMap.symbols.count {
                let fullName = wordMap.symbols[symbol]
                if lexicon[fullName] != nil {
                    word = fullName
                }
            }
            if word == nil {
                word = wordMap.displayText(word: wordID)
            }
            guard let wordText = word else {
                wordSpans.append(("", wordID, symbol, []))
                continue
            }
            guard let entry = lexicon[wordText],
                  let pronunciation = entry.pronunciations.first else {
                wordSpans.append((wordText, wordID, symbol, []))
                continue
            }
            var transitions: [Int] = []
            for (position, phone) in pronunciation.enumerated() {
                let suffix: String
                if pronunciation.count == 1 {
                    suffix = "S"
                } else if position == 0 {
                    suffix = "B"
                } else if position + 1 == pronunciation.count {
                    suffix = "E"
                } else {
                    suffix = "I"
                }
                if let id = phoneIDs["\(phone)_\(suffix)"],
                   transitionModel.records[id] != nil {
                    transitions.append(id)
                }
            }
            wordSpans.append((wordText, wordID, symbol, transitions))
        }
        let allTransitions = wordSpans.flatMap { $0.transitions }
        guard !allTransitions.isEmpty else { return nil }
        // The Viterbi uses the prior-included emission (good alignment);
        // the per-word scoring below subtracts the uniform prior
        // (log(classCounts) per frame) so the multi-stage ranking is not
        // biased against words that happen to span more frames.
        let emissions = emissionCosts(
            transitions: allTransitions,
            logits: tokenLogits,
            includePrior: true
        )
        guard let (positions, _) = align(emissions) else { return nil }
        // positions[frame] = the global transition column that frame is
        // assigned to (a monotonic non-decreasing sequence covering every
        // frame, starting at 0 and ending at width-1).  Build the
        // per-transition frame list from the Viterbi path, then split by
        // word.
        var framesByTransition: [Int: [Int]] = [:]
        for frame in 0..<positions.count {
            let column = positions[frame]
            if column >= 0, column < allTransitions.count {
                framesByTransition[column, default: []].append(frame)
            }
        }
        let priorPerFrame: Float = classCounts.first != nil
            ? log(max(classCounts[0], 1.0e-8)) : 0
        var result: [WordAlignment] = []
        var cursor = 0
        for span in wordSpans {
            let count = span.transitions.count
            var transitionCost: Float = 0
            var emissionCost: Float = 0
            var frameCount = 0
            var startFrame = tokenLogits.count
            var endFrame = -1
            for offset in 0..<count {
                let transition = span.transitions[offset]
                if let values = transitionModel.logProbabilities[transition],
                   let best = values.values.min() {
                    transitionCost += best
                }
                let globalIndex = cursor + offset
                for frame in framesByTransition[globalIndex] ?? [] {
                    emissionCost += emissions[frame][globalIndex]
                    frameCount += 1
                    startFrame = min(startFrame, frame)
                    endFrame = max(endFrame, frame)
                }
            }
            // Strip the uniform prior so the ranking emission is purely the
            // acoustic match, eliminating the per-frame-count bias that
            // penalises words spanning more frames (native stage-3 w1 has
            // no such constant).  APPLE_ASR_MS3_KEEP_PRIOR restores the
            // prior-included form for A/B.
            if appleASRCachedEnvironment[
                "APPLE_ASR_MS3_KEEP_PRIOR"] == nil {
                emissionCost -= Float(frameCount) * priorPerFrame
            }
            if endFrame < 0 {
                let previousEnd = cursor == 0
                    ? -1 : (framesByTransition[cursor - 1]?.last ?? -1)
                startFrame = previousEnd + 1
                endFrame = startFrame
            }
            result.append(WordAlignment(
                word: span.word,
                wordID: span.id,
                outputSymbol: span.symbol,
                transitionCost: transitionCost,
                emissionCost: emissionCost,
                startFrame: startFrame,
                endFrame: endFrame
            ))
            cursor += count
        }
        return result
    }

    /// Exact fusion realign for one word sequence (see FusionScores).
    // MARK: - Realign word re-segmentation (NOTES §3.16, en6-verified
    // 2026-11-24)

    // The runtime re-segments every realign candidate before the fusion DP:
    // getInfoFromLinearLattice (0x571320) scans the candidate's concatenated
    // tid stream (arc strings + the final-state string, values >= 1): a word
    // is created at each non-blank, non-self-loop tid whose FIRST-PASS phone
    // is a WordBoundary "begin" phone — Word.start = the tid ordinal,
    // Word.end = next begin's ordinal - 1 (last word: tids.size - 1),
    // Word.vecA = the word's phone ids.  The merge bits then mark word k
    // (0-based, k >= 1) mergeable into k-1 iff ids match, both vecA are
    // single equal phones, and phone(tids[Word[k-1].end]) != blank — i.e.
    // empty-span "ghost" words whose boundary ordinal carries a real phone.
    // The mergeable word's arc is eps-ified and absorbed by RemoveEpsLocal
    // into its predecessor (weights summed, tid strings concatenated), so
    // the path total is preserved and only the word sequence changes.
    // en6: the 4/5/6-five candidates all re-segment to the audio-true
    // 3-five sequence ("555-1234"); zh has no consecutive repeated words, so
    // the scan's merge bits are all clear and the operation is the identity.

    /// One scanned word: symbol id, tid-ordinal span, first-pass phones.
    private struct RealignWordSpan {
        var symbol: Int
        var start: Int
        var end: Int
        var phones: [Int]
    }

    /// Indices of `symbols` surviving re-segmentation (mergeable seconds of
    /// consecutive duplicate words drop into their predecessors).  Returns
    /// nil whenever the scan cannot be lined up with the symbol sequence —
    /// callers then keep the original sequence (the runtime-equivalent of a
    /// merge-free path).
    func resegmentWordIndices(symbols: [Int], tids: [Int]) -> [Int]? {
        guard !symbols.isEmpty else { return nil }
        // The runtime walk collects arc-string tids then the final-state
        // string, keeping values >= 1; ordinals index this filtered stream.
        let stream = tids.filter { $0 >= 1 }
        var spans: [RealignWordSpan] = []
        for (ordinal, tid) in stream.enumerated() {
            // First-pass tmodel: phone p occupies tids 2p-1 (self-loop) and
            // 2p (exit), so phone = (tid+1)/2 and odd tids are self-loops.
            let phone = (tid + 1) / 2
            if phone == 1 { continue }
            if tid & 1 == 1 { continue }
            if wordBoundary[phone] == "begin" {
                if !spans.isEmpty { spans[spans.count - 1].end = ordinal - 1 }
                spans.append(RealignWordSpan(
                    symbol: 0, start: ordinal, end: -1, phones: []))
            } else if spans.isEmpty {
                spans.append(RealignWordSpan(
                    symbol: 0, start: ordinal, end: -1, phones: []))
            }
            spans[spans.count - 1].phones.append(phone)
        }
        guard !spans.isEmpty else { return nil }
        spans[spans.count - 1].end = stream.count - 1
        guard spans.count == symbols.count else { return nil }
        for index in spans.indices {
            spans[index].symbol = symbols[index]
        }
        var keep = Array(symbols.indices)
        for k in 1..<spans.count {
            let previous = spans[k - 1]
            let current = spans[k]
            guard previous.symbol == current.symbol,
                previous.phones.count == 1, current.phones.count == 1,
                previous.phones[0] == current.phones[0],
                previous.end >= 0, previous.end < stream.count,
                (stream[previous.end] + 1) / 2 != 1
            else { continue }
            // Mergeable: word k's arc joins word k-1's arc.
            keep[k] = -1
        }
        let kept = keep.filter { $0 >= 0 }
        return kept.isEmpty ? nil : kept
    }

    /// `lmWords` are LM word ids WITHOUT the BOS entry; `outputSymbols`
    /// are the lattice output symbols in path order (word arcs positive).
    /// `phoneLogits` holds the local phone_act rows; `totalRows` is the
    /// runtime realign row count (floor((padded-6)/3)+1).  The returned
    /// total is the realigned path's w1+w2.
    func evaluateExactTotal(
        lmWords: [Int],
        outputSymbols: [Int],
        phoneLogits: [[Float]],
        totalRows: Int
    ) -> Float? {
        guard let firstRow = phoneLogits.first, !lmWords.isEmpty,
              totalRows >= phoneLogits.count, totalRows > 0 else {
            return nil
        }
        let pdfCount = firstRow.count
        var rows = phoneLogits
        let silPhone = phoneIDs["sil"].flatMap { transitionModel.records[$0]?.first?.pdf }
        if totalRows > phoneLogits.count, let silPDF = silPhone, silPDF < pdfCount {
            for _ in phoneLogits.count..<totalRows {
                var row = [Float](repeating: -26.0, count: pdfCount)
                row[silPDF] = 0.0
                rows.append(row)
            }
        }
        guard rows.count == totalRows else { return nil }

        let totalCount = classCounts.reduce(0, +)
        var lnPrior = [Float](repeating: 0, count: pdfCount)
        for pdf in 0..<pdfCount where pdf < classCounts.count {
            lnPrior[pdf] = log(max(classCounts[pdf], 1.0e-8) / totalCount)
        }
        let forward = Self.forwardArcCost
        let selfLoop = Self.selfLoopCost
        let silPDF = silPhone ?? (pdfCount - 1)
        let scale = amScale

        // Word pronunciations as pdf sequences (BIES variants).
        let wordSymbols = outputSymbols.filter { $0 > 0 }
        var pronunciations: [[[Int]]] = []
        for (index, wordID) in lmWords.enumerated() {
            var word: String? = nil
            if index < wordSymbols.count, wordSymbols[index] < wordMap.symbols.count {
                let fullName = wordMap.symbols[wordSymbols[index]]
                if lexicon[fullName] != nil {
                    word = fullName
                }
            }
            if word == nil {
                word = wordMap.displayText(word: wordID)
            }
            guard let wordText = word,
                  let entry = lexicon[wordText] else {
                pronunciations.append([])
                continue
            }
            var prons: [[Int]] = []
            for pronunciation in entry.pronunciations {
                let suffixes: [String] = pronunciation.count == 1
                    ? ["S"]
                    : ["B"] + Array(repeating: "I", count: pronunciation.count - 2) + ["E"]
                var pdfs: [Int] = []
                for (position, phone) in pronunciation.enumerated() {
                    var pid = phoneIDs["\(phone)_\(suffixes[position])"]
                    if pid == nil || transitionModel.records[pid!] == nil {
                        pid = phoneIDs[phone]
                    }
                    if let pid, let pdf = transitionModel.records[pid]?.first?.pdf {
                        pdfs.append(pdf)
                    }
                }
                if !pdfs.isEmpty {
                    prons.append(pdfs)
                }
            }
            pronunciations.append(prons)
        }

        let infinity = Float.infinity
        var dp = [Float](repeating: infinity, count: totalRows + 1)
        dp[0] = 0

        // Optional sil before each word (leading for the first, junction
        // otherwise): consume 0 rows (skip) or count >= 1 rows (the
        // squeezed one-row unit costs 2F-S, same formula at count=1).
        func applySil(_ source: [Float]) -> [Float] {
            var result = source
            for row in 0...totalRows where source[row] < infinity {
                guard totalRows - row >= 1 else { continue }
                var total = source[row]
                    + scale * (lnPrior[silPDF] - rows[row][silPDF])
                for count in 1...(totalRows - row) {
                    if count > 1 {
                        total += scale * (lnPrior[silPDF]
                            - rows[row + count - 1][silPDF])
                    }
                    let cost = total + 2 * forward + Float(count - 2) * selfLoop
                    if result[row + count] > cost {
                        result[row + count] = cost
                    }
                }
            }
            return result
        }

        for prons in pronunciations {
            let starts = applySil(dp)
            if prons.isEmpty {
                dp = starts
                continue
            }
            var ends = [Float](repeating: infinity, count: totalRows + 1)
            for pdfs in prons {
                var current = starts
                for pdf in pdfs {
                    var next = [Float](repeating: infinity, count: totalRows + 1)
                    for row in 0...totalRows where current[row] < infinity {
                        // Phones are NOT skippable: the runtime's realign
                        // HMM squeezes a phone to one row instead (captured
                        // on 0164: 是否's F/OU3 units are single [X.C] tids
                        // with unit cost 2F-S), so count starts at 1.
                        guard totalRows - row >= 1 else { continue }
                        var total = current[row]
                            + scale * (lnPrior[pdf] - rows[row][pdf])
                        for count in 1...(totalRows - row) {
                            if count > 1 {
                                total += scale * (lnPrior[pdf]
                                    - rows[row + count - 1][pdf])
                            }
                            let cost = total + 2 * forward
                                + Float(count - 2) * selfLoop
                            if next[row + count] > cost {
                                next[row + count] = cost
                            }
                        }
                    }
                    current = next
                }
                for row in 0...totalRows where current[row] < ends[row] {
                    ends[row] = current[row]
                }
            }
            dp = ends
        }

        // Trailing sil must reach exactly totalRows.
        let finished = applySil(dp)
        guard finished[totalRows] < infinity else { return nil }
        return finished[totalRows] + Self.wordCost * Float(lmWords.count + 1)
    }

    func realign(
        _ candidates: [TLGCandidate],
        tokenLogits: [[Float]],
        tokens: [String]
    ) -> [RealignedCandidate] {
        var result: [RealignedCandidate] = []
        var lmWordCount = 0
        var displayedWordCount = 0
        var lexiconWordCount = 0
        var pronunciationCount = 0
        var phoneCount = 0
        var transitionCount = 0
        var unresolved: [String] = []
        var missingPronunciations: [String] = []
        for candidate in candidates.prefix(32) {
            lmWordCount += candidate.lmWords.count
            var transitions: [Int] = []
            for wordID in candidate.lmWords {
                guard let word = wordMap.displayText(word: wordID) else {
                    continue
                }
                displayedWordCount += 1
                guard let entry = lexicon[word] else {
                    if unresolved.count < 20 { unresolved.append(word) }
                    continue
                }
                lexiconWordCount += 1
                guard let pronunciation = entry.pronunciations.first else {
                    if missingPronunciations.count < 20 {
                        missingPronunciations.append(word)
                    }
                    continue
                }
                pronunciationCount += 1
                for (position, phone) in pronunciation.enumerated() {
                    phoneCount += 1
                    let suffix: String
                    if pronunciation.count == 1 {
                        suffix = "S"
                    } else if position == 0 {
                        suffix = "B"
                    } else if position + 1 == pronunciation.count {
                        suffix = "E"
                    } else {
                        suffix = "I"
                    }
                    if let id = phoneIDs["\(phone)_\(suffix)"],
                       transitionModel.records[id] != nil {
                        transitions.append(id)
                    }
                }
            }
            transitionCount += transitions.count
            guard !transitions.isEmpty else { continue }
            let emissions = emissionCosts(
                transitions: transitions,
                logits: tokenLogits
            )
            guard let (positions, emissionCost) = align(emissions) else {
                continue
            }
            var transitionCost: Float = 0
            for transition in transitions {
                if let values = transitionModel.logProbabilities[transition],
                   let best = values.values.min() {
                    transitionCost += best
                }
            }
            let alignedCost = preAlignedScale * emissionCost * amScale
                + postAlignedScale * transitionCost
                + candidate.cost
            result.append(
                RealignedCandidate(
                    text: candidate.text,
                    cost: alignedCost,
                    originalCost: candidate.cost,
                    alignmentCost: emissionCost,
                    transitionCost: transitionCost,
                    transitions: transitions,
                    positions: positions
                )
            )
        }
        diagnostics = [
            "lm_words": lmWordCount,
            "displayed_words": displayedWordCount,
            "lexicon_words": lexiconWordCount,
            "pronunciations": pronunciationCount,
            "phones": phoneCount,
            "transitions": transitionCount,
            "aligned_candidates": result.count,
            "unresolved_words": unresolved,
            "missing_pronunciations": missingPronunciations,
        ]
        return result.sorted { $0.cost < $1.cost }
    }

    private func candidateTransitions(
        _ candidate: TLGCandidate,
        tokens: [String]
    ) -> [Int] {
        var transitions: [Int] = []
        for wordID in candidate.lmWords {
            guard let word = wordMap.displayText(word: wordID) else {
                continue
            }
            guard let entry = lexicon[word],
                  let pronunciation = entry.pronunciations.first else {
                continue
            }
            for phone in pronunciation {
                if let id = phoneIDs[phone],
                   transitionModel.records[id] != nil {
                    transitions.append(id)
                }
            }
        }
        return transitions
    }

    private func displayToken(_ token: String) -> String {
        var text = token
        if text.hasSuffix("_B") || text.hasSuffix("_I")
            || text.hasSuffix("_E") || text.hasSuffix("_S") {
            text.removeLast(2)
        }
        if text.hasPrefix("▁") { text.removeFirst() }
        if let slash = text.firstIndex(of: "\\") {
            text = String(text[..<slash])
        }
        if ["<eps>", "<blank>", "<pad>", "<s>", "</s>", "<unk>"].contains(text) {
            return ""
        }
        return text
    }

    private func emissionCosts(
        transitions: [Int],
        logits: [[Float]],
        includePrior: Bool = true
    ) -> [[Float]] {
        guard transitions.first != nil else {
            return []
        }
        return logits.map { frame in
            transitions.map { transition in
                let pdf = transitionModel.records[transition]?.first?.pdf ?? 0
                let safePDF = min(max(pdf, 0), frame.count - 1)
                let prior = includePrior && safePDF < classCounts.count
                    ? log(max(classCounts[safePDF], 1.0e-8))
                    : 0
                return -frame[safePDF] + prior
            }
        }
    }

    private func align(
        _ emissions: [[Float]]
    ) -> ([Int], Float)? {
        guard let first = emissions.first, !first.isEmpty else { return nil }
        let width = first.count
        var previous = [Float](repeating: .infinity, count: width)
        previous[0] = first[0]
        var back: [[Bool]] = []
        back.reserveCapacity(emissions.count)
        for frame in 1..<emissions.count {
            var current = [Float](repeating: .infinity, count: width)
            var choices = [Bool](repeating: false, count: width)
            for column in 0..<width {
                let stay = previous[column]
                let advance = column > 0 ? previous[column - 1] : .infinity
                if advance < stay {
                    current[column] = advance + emissions[frame][column]
                    choices[column] = true
                } else {
                    current[column] = stay + emissions[frame][column]
                }
            }
            previous = current
            back.append(choices)
        }
        // Force the path to consume every transition: the runtime's
        // alignment spans the full utterance with the last phone absorbing
        // any trailing frames (captured 二 = 21 frames, slen=21).
        let end = width - 1
        guard previous[end].isFinite else { return nil }
        var positions = [Int](repeating: 0, count: emissions.count)
        positions[positions.count - 1] = end
        for frame in stride(
            from: emissions.count - 1,
            through: 1,
            by: -1
        ) {
            positions[frame - 1] = back[frame - 1][positions[frame]]
                ? positions[frame] - 1
                : positions[frame]
        }
        return (positions, previous[end])
    }
}

private func readUInt32(_ data: Data, _ offset: Int) -> UInt32 {
    data.withUnsafeBytes {
        UInt32(littleEndian: $0.loadUnaligned(
            fromByteOffset: offset,
            as: UInt32.self
        ))
    }
}

private func readUInt32(_ data: [UInt8], _ offset: Int) -> UInt32 {
    guard offset + 4 <= data.count else { return 0 }
    return UInt32(data[offset])
        | (UInt32(data[offset + 1]) << 8)
        | (UInt32(data[offset + 2]) << 16)
        | (UInt32(data[offset + 3]) << 24)
}

func readIndexedSymbols(_ url: URL) throws -> [String: Int] {
    var result: [String: Int] = [:]
    for line in try readLines(url) {
        let fields = line.split(whereSeparator: \.isWhitespace)
        guard fields.count >= 2, let value = Int(fields.last!) else { continue }
        result[String(fields.dropLast().joined(separator: " "))] = value
    }
    return result
}
