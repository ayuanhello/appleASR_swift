import CoreML
import Foundation

// Tantor ITN + neural punctuation: token classification with the asset nnet,
// label application via the asset action FSTs (TantorITN), and punctuation
// prediction (TantorPunctuator).  Everything is driven by resources parsed in
// AppleTantorAssets.swift -- no hard-coded rules.
//
// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

// Tantor ITN inference: feature construction, the per-token classifier nnet,
// and the label-driven rewriting.  All parameters come from the asset parsed
// by AppleTantorAssets.swift.

enum TantorNnetError: Error {
    case invalid(String)
}

struct TantorClassifier {
    let nnet: TantorNnet

    func wordMultiVector(wordId: Int, featureIds: [Int]) throws -> [Float] {
        guard case .wordMultiVec(let multi) = nnet.components.first else {
            throw TantorNnetError.invalid("nnet lacks word-multivec")
        }
        let wordDimension = multi.embedDimensions[0]
        let featureDimension = multi.embedDimensions[1]
        var wordVector = [Float](
            repeating: 0,
            count: wordDimension
        )
        if wordId >= 0,
           (wordId + 1) * wordDimension <= multi.wordEmbedding.count {
            let base = wordId * wordDimension
            for index in 0..<wordDimension {
                wordVector[index] = multi.wordEmbedding[base + index]
            }
        }
        var featureVector = [Float](
            repeating: 0,
            count: featureDimension
        )
        for feature in featureIds where feature >= 0 {
            let base = feature * featureDimension
            guard base + featureDimension <= multi.featureEmbedding.count
            else { continue }
            for index in 0..<featureDimension {
                featureVector[index] += multi.featureEmbedding[base + index]
            }
        }
        guard multi.featureTransforms.count >= 2 else {
            throw TantorNnetError.invalid("missing feature transforms")
        }
        let wordProjection = multi.featureTransforms[0].apply(wordVector)
        let featureProjection = multi.featureTransforms[1].apply(
            featureVector
        )
        var result = [Float](
            repeating: 0,
            count: max(wordProjection.count, featureProjection.count)
        )
        for index in 0..<result.count {
            if index < wordProjection.count {
                result[index] += wordProjection[index]
            }
            if index < featureProjection.count {
                result[index] += featureProjection[index]
            }
        }
        return result
    }

    /// Runs the classifier over all rows and returns per-row argmax labels.
    func classify(rows: [(wordId: Int, features: [Int])]) throws
        -> [Int] {
        let hidden = try hiddenRows(rows: rows)
        guard nnet.components.count >= 5,
              case .affine(let firstAffine) = nnet.components[2],
              case .affine(let outputAffine) = nnet.components[4] else {
            throw TantorNnetError.invalid("unexpected nnet layout")
        }
        var labels: [Int] = []
        labels.reserveCapacity(hidden.count)
        for row in hidden {
            let projected = firstAffine.apply(row).map { tanh($0) }
            let scores = outputAffine.apply(projected)
            var best = 0
            var bestScore = -Float.infinity
            for (index, score) in scores.enumerated()
            where score > bestScore {
                bestScore = score
                best = index
            }
            labels.append(best)
        }
        return labels
    }

    /// Hidden representation after the bidirectional LSTM (input to the first
    /// affine transform), exposed for ground-truth comparison.
    func hiddenRows(rows: [(wordId: Int, features: [Int])]) throws
        -> [[Float]] {
        guard nnet.components.count >= 5,
              case .bidirectional(let bidir) = nnet.components[1],
              case .affine = nnet.components[2],
              case .tanh = nnet.components[3],
              case .affine = nnet.components[4] else {
            throw TantorNnetError.invalid("unexpected nnet layout")
        }
        var inputs: [[Float]] = []
        inputs.reserveCapacity(rows.count)
        for row in rows {
            inputs.append(try wordMultiVector(
                wordId: row.wordId,
                featureIds: row.features
            ))
        }
        let forward = runLSTM(bidir.forward, input: inputs)
        let backward = Array(
            runLSTM(bidir.backward, input: Array(inputs.reversed()))
                .reversed()
        )
        var hidden: [[Float]] = []
        hidden.reserveCapacity(inputs.count)
        for index in 0..<inputs.count {
            var row = forward[index]
            row.append(contentsOf: backward[index])
            hidden.append(row)
        }
        return hidden
    }

    private func runLSTM(
        _ layer: TantorLSTMLayer,
        input: [[Float]]
    ) -> [[Float]] {
        let cells = layer.numCells
        // Gate blocks are stored in input/forget/output/cell order; verified
        // bit-for-bit against the captured LstmComponent intermediates
        // (hiddenDiff <= 1e-6 for every utterance row).
        let inputBlock = 0
        let forgetBlock = 1
        let outputBlock = 2
        let cellBlock = 3
        var cellState = [Float](repeating: 0, count: cells)
        var hiddenState = [Float](repeating: 0, count: cells)
        var outputs: [[Float]] = []
        outputs.reserveCapacity(input.count)
        for row in input {
            var gates = [Float](repeating: 0, count: 4 * cells)
            for gateRow in 0..<(4 * cells) {
                var sum = layer.bias[gateRow]
                let base = gateRow * layer.inputDimension
                for index in 0..<layer.inputDimension
                where index < row.count {
                    sum += layer.inputWeights[base + index] * row[index]
                }
                let recurrentBase = gateRow * cells
                for index in 0..<cells {
                    sum += layer.recurrentWeights[recurrentBase + index]
                        * hiddenState[index]
                }
                gates[gateRow] = sum
            }
            let usePeephole = layer.peepholeWeights.count >= 3 * cells
            if usePeephole {
                // Input and forget gates use the previous cell state.
                for gate in [inputBlock, forgetBlock] {
                    let position = gate == inputBlock ? 0 : 1
                    for index in 0..<cells {
                        gates[gate * cells + index] +=
                            layer.peepholeWeights[position * cells + index]
                            * cellState[index]
                    }
                }
            }
            for index in 0..<cells {
                gates[inputBlock * cells + index] = sigmoid(
                    gates[inputBlock * cells + index]
                )
                gates[forgetBlock * cells + index] = sigmoid(
                    gates[forgetBlock * cells + index]
                )
                gates[cellBlock * cells + index] = tanh(
                    gates[cellBlock * cells + index]
                )
            }
            var newCell = [Float](repeating: 0, count: cells)
            for index in 0..<cells {
                let inputGate = gates[inputBlock * cells + index]
                let forgetGate = gates[forgetBlock * cells + index]
                let cellGate = gates[cellBlock * cells + index]
                var value = forgetGate * cellState[index]
                    + inputGate * cellGate
                if layer.outputCellValues {
                    value = tanh(value)
                }
                newCell[index] = value
            }
            // The output gate's peephole contribution uses the updated cell.
            if usePeephole {
                for index in 0..<cells {
                    gates[outputBlock * cells + index] +=
                        layer.peepholeWeights[2 * cells + index]
                        * newCell[index]
                }
            }
            var output = [Float](repeating: 0, count: cells)
            for index in 0..<cells {
                let outputGate = sigmoid(gates[outputBlock * cells + index])
                output[index] = outputGate * tanh(newCell[index])
            }
            cellState = newCell
            hiddenState = output
            outputs.append(output)
        }
        return outputs
    }

    private func sigmoid(_ value: Float) -> Float {
        1 / (1 + exp(-value))
    }
}

/// Feature construction for one token: column 0 is the source-vocabulary id,
/// columns 1... are the regex features (double-regex match on the word and
/// the following word) followed by the token feature table entries.  This
/// mirrors InverseTextNormalizer::getFeatures exactly; unused columns are
/// filled with -1.
final class TantorFeatureExtractor {
    private let tables: TantorFeatureTables
    private let vocab: TantorVocab
    private struct RegexPair {
        let feature: Int
        let first: NSRegularExpression
        let second: NSRegularExpression
    }
    private let regexes: [RegexPair]

    init(
        tables: TantorFeatureTables,
        vocab: TantorVocab,
        regexFeatures: [(id: Int, pattern: String, replacement: String)]
    ) throws {
        self.tables = tables
        self.vocab = vocab
        var compiled: [RegexPair] = []
        for entry in regexFeatures {
            guard let first = try? NSRegularExpression(
                pattern: entry.pattern
            ), let second = try? NSRegularExpression(
                pattern: entry.replacement
            ) else { continue }
            compiled.append(RegexPair(
                feature: entry.id,
                first: first,
                second: second
            ))
        }
        regexes = compiled
    }

    private func isMatch(_ regex: NSRegularExpression, _ word: String) -> Bool
    {
        // The runtime matches each pattern against the WHOLE token
        // (en_US capture: feature 8's bare `[A-Z]+` does not fire on
        // "Lincoln"/"President", impossible under substring search).
        // The zh patterns carry their own .* wrappers, so full-match is
        // behavior-identical there.
        let range = NSRange(word.startIndex..., in: word)
        guard let match = regex.firstMatch(in: word, range: range),
              match.range.location == 0,
              match.range.length == range.length
        else { return false }
        return true
    }

    /// Returns (wordId, features) with features in column order after the
    /// word id.  The token may carry a backslash tag ("一\number"): the
    /// vocabulary row id is the full tagged string (the runtime looks the
    /// tagged form up in the source vocabulary — capture-verified:
    /// traces/punc-aishell0001.jsonl, row id 152) while the regex and
    /// token-table features are computed on the bare word part (the
    /// captured row carries table entry "一 15^66", not a regex match on
    /// the tagged string).
    func row(for token: String, followingWord: String = "") -> (Int, [Int]) {
        let word = TantorAssets.bareWord(token)
        let tag = TantorAssets.tag(token)
        let wordId = vocab.indices[token] ?? 0
        var features: [Int] = []
        // The feature table's 3rd column is a pattern over the token's
        // backslash TAG (not the following word); ".*" matches any/empty
        // tag so only the class-bearing rows (en feature 9) change.
        for pair in regexes
        where isMatch(pair.first, word)
            && isMatch(pair.second, tag) {
            features.append(pair.feature)
        }
        if regexes.isEmpty, startsWithCapitalLetter(word) {
            features.append(1)
        }
        if let tableFeatures = tables.tokenFeatures[word] {
            features.append(contentsOf: tableFeatures)
        }
        if features.isEmpty {
            features.append(tables.featureIDs["featUNK"] ?? 0)
        }
        return (wordId, features)
    }

    private func startsWithCapitalLetter(_ word: String) -> Bool {
        guard let first = word.unicodeScalars.first else { return false }
        return CharacterSet.uppercaseLetters.contains(first)
    }
}

/// Applies the byte-level action FSTs from label_info to a token.  This is
/// the composition pipeline used by quasar::ComposeFstTokenTransform
/// (compose, shortest path, project outputs, remove epsilons) restricted to
/// a linear input token, which is what the tokenizer produces.
final class TantorLabelApplier {
    private let labels: [Int: TantorLabelEntry]
    private let bank: TantorActionFSTBank

    init(labels: [TantorLabelEntry], bank: TantorActionFSTBank) {
        var table: [Int: TantorLabelEntry] = [:]
        for entry in labels { table[entry.id] = entry }
        self.labels = table
        self.bank = bank
    }

    func actions(for label: Int) -> [String] {
        labels[label]?.actions ?? []
    }

    /// Applies the rewrite FSTs of the label to the word.  Spacing actions and
    /// the builtin default rewrites are handled by the caller (they do not
    /// change the byte string here: `spaceApply*` adjusts token spacing and
    /// `rewriteApplyDefault` is the builtin identity rewrite).
    /// `capitalizesAfterPunc` gates the after-punctuation capitalize/uppercase
    /// rewrites (rewriteApply*Punc.fst): the runtime applies them only when
    /// the preceding token ends with a sentence-ending punctuation (en_US:
    /// label-7 'delivered' after 'Lincoln' renders identity, 'she' after
    /// 'project.' capitalizes — en9/enlong1 oracles).
    func rewrite(
        _ word: String, label: Int, capitalizesAfterPunc: Bool = true
    ) -> String {
        var bytes = Array(word.utf8)
        for action in actions(for: label) {
            if action.hasPrefix("spaceApply") {
                continue
            }
            if action == "rewriteApplyDefault.fst" {
                // The runtime's builtin default rewrite replaces the
                // compound-word underscore with a space (en_US capture:
                // applyLabel sees 'New_York_City' at label 3 while the
                // rendered text is 'New York City').  zh tokens never carry
                // underscores, so this is a no-op for the verified suites.
                for index in bytes.indices where bytes[index] == 0x5F {
                    bytes[index] = 0x20
                }
                continue
            }
            if !capitalizesAfterPunc,
               action == "rewriteApplyCapitalizePunc.fst"
                || action == "rewriteApplyUppercasePunc.fst" {
                continue
            }
            guard let fst = bank.fst(named: action),
                  let output = fst.apply(to: bytes) else {
                continue
            }
            bytes = output
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func spaces(_ label: Int) -> (removeBefore: Bool, insertBefore: Bool) {
        var removeBefore = false
        var insertBefore = false
        for action in actions(for: label) {
            if action == "spaceApplyRemoveBefore.fst" { removeBefore = true }
            if action == "spaceApplyDefault.fst" { insertBefore = true }
        }
        if let entry = labels[label],
           entry.name.split(separator: "_").contains("SpaceInsertBefore") {
            insertBefore = true
        }
        return (removeBefore, insertBefore)
    }
}

extension Character {
    /// CJK ideographs and CJK punctuation are tokenised per character by the
    /// runtime's ITN front-end (captured in traces/itn-0137.jsonl).
    var isCJK: Bool {
        guard let scalar = unicodeScalars.first, unicodeScalars.count == 1
        else { return false }
        switch scalar.value {
        case 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF,
             0xFF00...0xFFEF, 0x3000...0x303F:
            return true
        default:
            return false
        }
    }
}

/// Full tantor ITN driver: chunking, per-token classification, label-driven
/// rewriting and text assembly.  Token boundaries come from the decoder; all
/// rules (feature table, labels, action FSTs, chunking) come from the asset.
final class TantorITN {
    let config: TantorITNConfig
    let extractor: TantorFeatureExtractor
    let classifier: TantorClassifier
    let applier: TantorLabelApplier
    private let labelsByID: [Int: TantorLabelEntry]
    private let bosID: Int
    // The runtime tokenises the pre-ITN text by longest match against the
    // source vocabulary (multi-character entries like 百分之 stay one token);
    // unmatched CJK characters become single-character tokens.
    private var vocabIndices: [String: Int] = [:]
    private var vocabMaxLength = 1

    init(asset: URL) throws {
        config = try TantorITNConfig.load(asset: asset)
        let vocab = try TantorAssets.loadVocab(config.sourceVocab)
        let tables = try TantorAssets.loadFeatureTables(config.featureIDFile)
        extractor = try TantorFeatureExtractor(
            tables: tables,
            vocab: vocab,
            regexFeatures: try TantorAssets.loadRegexFeatures(
                config.doubleRegexFeatFile)
        )
        let nnet = try TantorNnet.load(url: config.nnetFile)
        classifier = TantorClassifier(nnet: nnet)
        let labels = try TantorAssets.loadLabels(config.labelTSV)
        var table: [Int: TantorLabelEntry] = [:]
        for entry in labels { table[entry.id] = entry }
        labelsByID = table
        applier = TantorLabelApplier(
            labels: labels,
            bank: TantorActionFSTBank(directory: config.actionFSTDirectory)
        )
        bosID = vocab.indices["<s>"] ?? 1
        vocabIndices = vocab.indices
        vocabMaxLength = vocab.words.map(\.count).max() ?? 1
    }

    func normalize(tokens inputTokens: [String]) throws -> String {
        assemble(try normalizeTokens(tokens: inputTokens))
    }

    /// Post-ITN token list (one output token per input token, with the
    /// label-driven spacing baked in) — the punctuation stage consumes this
    /// stream positionally.  Returns (tokens, origins) where origins[j] is
    /// the PRE-ITN token index whose punctuation label applies to the
    /// post-ITN token j: identity for unmerged tokens, the span END index
    /// for entity-merged tokens (capture-verified on aishell_0183: the
    /// [百分之,四,十,六]→46% merge inherits 六's comma label; aishell_0100:
    /// [七,千,万]→70,000,000 inherits 万's label).
    func normalizeTokensWithOrigins(
        tokens inputTokens: [String]
    ) throws -> (tokens: [String], origins: [Int]) {
        // The runtime's ITN classifier consumes character-level tokens for CJK
        // text: traces/itn-0137.jsonl captured 26 inference inputs (2x52x49
        // feature matrices) for a 23-character transcript.  Word-level tokens
        // miss the per-character feature table entries (e.g. 一 -> label 4
        // RewriteCardinalDigit).  APPLE_ASR_ITN_WORDS restores word tokens.
        // The runtime's ITN consumes the decoder's token stream verbatim:
        // its applyLabel stream carries multi-character tokens that are absent
        // from the ITN vocabulary (十一, 电脑病毒, 亿美元), and the same word
        // appears as one token in one nbest hypothesis and as characters in
        // another — the decomposition comes from the winning path's arcs, not
        // from a tokenizer.  APPLE_ASR_ITN_CHARS re-enables character
        // splitting for A/B.
        let tokens: [String]
        if appleASRCachedEnvironment["APPLE_ASR_ITN_CHARS"] == nil {
            tokens = inputTokens
        } else {
            // Runtime tokenisation: decoder words that exist in the ITN
            // source vocabulary stay whole (e.g. 百分之 -> percent entity);
            // words missing from it are split at character granularity, which
            // is what the captured inference inputs show (one 2x49 feature
            // matrix per Chinese character).
            var split: [String] = []
            for token in inputTokens {
                if vocabIndices[token] != nil {
                    split.append(token)
                    continue
                }
                let characters = Array(token)
                var latin = ""
                for character in characters {
                    if character.isCJK {
                        if !latin.isEmpty {
                            split.append(latin)
                            latin = ""
                        }
                        split.append(String(character))
                    } else {
                        latin.append(character)
                    }
                }
                if !latin.isEmpty { split.append(latin) }
            }
            tokens = split.isEmpty ? inputTokens : split
        }
        guard !tokens.isEmpty else { return ([], []) }
        let length = config.chunkLength
        let overlap = config.chunkOverlap
        if tokens.count <= length {
            let chunk = try runChunk(tokens)
            return (chunk.tokens, chunk.origins)
        }
        var assembled: [String] = []
        var assembledOrigins: [Int] = []
        var index = 0
        let step = max(1, length - overlap)
        while index < tokens.count {
            let end = min(tokens.count, index + length)
            let chunk = Array(tokens[index..<end])
            let result = try runChunk(chunk)
            // Skip the overlap part that the previous chunk already emitted.
            var skip = 0
            if index > 0 {
                skip = min(overlap, assembled.count, result.tokens.count)
            }
            for position in skip..<result.tokens.count {
                assembled.append(result.tokens[position])
                // Origins are chunk-local; offset them to global pre-ITN
                // indices.
                let local = position < result.origins.count
                    ? result.origins[position] : position
                assembledOrigins.append(index + local)
            }
            if end == tokens.count { break }
            index += step
        }
        return (assembled, assembledOrigins)
    }

    /// Convenience wrapper without the origin mapping.
    func normalizeTokens(tokens inputTokens: [String]) throws -> [String] {
        try normalizeTokensWithOrigins(tokens: inputTokens).tokens
    }

    struct ChunkResult {
        let tokens: [String]
        let origins: [Int]
        var text: String { TantorITN.assemble(tokens) }
    }

    func runChunk(_ tokens: [String]) throws -> ChunkResult {
        var rows: [(wordId: Int, features: [Int])] = []
        rows.append((bosID, []))
        for (position, token) in tokens.enumerated() {
            let following = position + 1 < tokens.count
                ? tokens[position + 1] : ""
            rows.append(extractor.row(for: token,
                                      followingWord: following))
        }
        if appleASRCachedEnvironment["APPLE_ASR_ITN_ROWS"] != nil {
            FileHandle.standardError.write(Data(
                ("itnrow " + rows.map { "\($0.wordId):\($0.features.map(String.init).joined(separator: "^"))" }
                    .joined(separator: " ") + "\n").utf8))
        }
        let labels = try classifier.classify(rows: rows)
        var values: [String] = []
        var origins: [Int] = []
        var tokenSlots: [(String, String)] = []
        values.reserveCapacity(tokens.count)
        origins.reserveCapacity(tokens.count)
        tokenSlots.reserveCapacity(tokens.count)
        for (position, token) in tokens.enumerated() {
            let label = position + 1 < labels.count ? labels[position + 1] : 0
            // Action FSTs rewrite the bare word; the backslash tag never
            // reaches the output stream.
            var value = applier.rewrite(
                TantorAssets.bareWord(token), label: label)
            let spaces = applier.spaces(label)
            let insertBefore = spaces.insertBefore && !spaces.removeBefore
            if insertBefore { value = " " + value }
            if appleASRCachedEnvironment["APPLE_ASR_ITN_DEBUG"]
                    != nil {
                let name = labelsByID[label]?.name ?? "?"
                FileHandle.standardError.write(Data(
                    "itn \(token) -> \(value) label=\(label) \(name)\n".utf8))
            }
            values.append(value)
            origins.append(position)
            let slots = (labelsByID[label]?.name ?? "")
                .split(separator: "_", omittingEmptySubsequences: false)
                .map(String.init)
            tokenSlots.append((
                entityName(slots.count > 4 ? slots[4] : "Default"),
                entityName(slots.count > 5 ? slots[5] : "Default")
            ))
        }
        // Entity spans: a token whose label marks an entity start begins a span
        // that ends at the matching MarkEnd label.  The runtime applies the
        // asset's entity action FST (post_info.tsv) to the span text and
        // replaces the span with the rewritten string.
        var index = 0
        var pendingStart: (index: Int, entity: String)? = nil
        while index < values.count {
            let slot = tokenSlots[index]
            let startEntity = slot.0
            let endEntity = slot.1
            if startEntity != "Default" {
                pendingStart = (index, startEntity)
            }
            if endEntity != "Default", let mark = pendingStart,
               mark.entity == endEntity, mark.index <= index {
                let spanTokens = Array(values[mark.index...index])
                // assemble() strips the first span member's leading space
                // (EN SpaceInsertBefore, e.g. " 2" in [twenty five dollars]);
                // the merged token re-inherits it so the currency entity
                // renders " $25" (oracle en2: "and $25").  zh spans never
                // carry leading spaces, so the rewrite is a no-op there.
                let spanLeadingSpace = spanTokens.first?.hasPrefix(" ") == true
                let span = assemble(spanTokens)
                if let fst = entityFSTs[endEntity],
                   let output = fst.apply(to: Array(span.utf8)) {
                    var rewritten = String(decoding: output, as: UTF8.self)
                    if spanLeadingSpace, !rewritten.hasPrefix(" ") {
                        rewritten = " " + rewritten
                    }
                    if appleASRCachedEnvironment[
                        "APPLE_ASR_ITN_DEBUG"] != nil {
                        FileHandle.standardError.write(Data(
                            "itn entity \(endEntity) [\(span)] -> [\(rewritten)]\n".utf8))
                    }
                    values.replaceSubrange(
                        mark.index...index,
                        with: [rewritten]
                    )
                    // The merged token inherits the punctuation label of
                    // the span's LAST pre-ITN token (capture-verified:
                    // aishell_0183 [百分之,四,十,六]→46% carries 六's
                    // comma label; aishell_0100 [七,千,万]→70,000,000
                    // carries 万's label).
                    origins.replaceSubrange(
                        mark.index...index,
                        with: [origins[index]]
                    )
                    tokenSlots.replaceSubrange(
                        mark.index...index,
                        with: [("Default", "Default")]
                    )
                    index = mark.index
                }
                pendingStart = nil
            }
            index += 1
        }
        return ChunkResult(tokens: values, origins: origins)
    }

    private func entityName(_ slot: String) -> String {
        if slot.hasPrefix("MarkStart") {
            return String(slot.dropFirst("MarkStart".count))
        }
        if slot.hasPrefix("MarkEnd") {
            return String(slot.dropFirst("MarkEnd".count))
        }
        return "Default"
    }

    private lazy var entityFSTs: [String: TantorFST] = {
        var table: [String: TantorFST] = [:]
        let bank = TantorActionFSTBank(directory: config.actionFSTDirectory)
        if let entities = try? TantorAssets.loadEntityActions(config.entityTSV) {
            for (entity, file) in entities {
                if let fst = bank.fst(named: file) {
                    table[entity] = fst
                }
            }
        }
        return table
    }()

    /// Joins tokens exactly as the runtime's token stream renders: the first
    /// token never carries a leading space, and a token's leading-space flag
    /// is honored verbatim otherwise.
    private func assemble(_ tokens: [String]) -> String {
        TantorITN.assemble(tokens)
    }

    static func assemble(_ tokens: [String]) -> String {
        var text = ""
        for (position, token) in tokens.enumerated() {
            if position == 0 {
                text += token.hasPrefix(" ")
                    ? String(token.dropFirst()) : token
            } else {
                text += token
            }
        }
        return text
    }
}

// MARK: - Neural punctuation stage (TP/tantor/hybrid_coreml/punc)

/// The runtime's auto-punctuation layer (mini.json
/// text-proc.itn2.default.punctuation): a per-token classifier over the
/// PRE-ITN decoder tokens whose labels append punctuation to the POST-ITN
/// tokens.  Everything below is capture-verified on the simulator
/// (traces/punc-C7_726.jsonl + punc-C22_624.jsonl, 2026-11-22):
///
/// - The nnet is the compiled CoreML model `punc_model.mlmodelc`
///   (input_1 [1,53,49] float + keras_learning_phase [1]=0, output
///   `punc_label/Reshape_1` [1,53,16] = per-row probabilities; the
///   softmax is baked into the graph).
/// - Row layout (53 fixed rows): row 0 = <s>, rows 1..n = tokens,
///   row n+1 = </s>, rows n+2..52 = <PAD> padding.  Column 0 = the token
///   id (the source.vocab index: <PAD>=0, <unk>=1, <s>=2, </s>=3, words
///   at their vocab index), columns 1..48 = feature ids (-1 padded).
/// - Feature ids: the regex features (double-regex on word + following
///   word, from the parent itn2 regex file) followed by the punc
///   feature_ids token-table entries; an empty list becomes [featUNK]=
///   [0]; BOS/EOS rows carry [0]; PAD rows carry none.  Tokens may carry
///   a backslash tag (一\number): the row id is the TAGGED vocabulary
///   entry (id 152, not the bare 一 at 77 — capture-verified on
///   traces/punc-aishell0001.jsonl, where the tagged row flips label 5
///   from p=0.586 below the threshold to p=0.805 above it) while the
///   features use the bare word part.
/// - Labels: argmax per token row; labels with an entry in
///   label_threshold.tsv whose probability is below the threshold
///   (commas: 0.75) fall back to the default label 4 (no punctuation).
/// - Label actions (label_info.tsv) apply the action FSTs to the
///   POST-ITN token (appendApplyComma.fst appends U+FF0C etc.).
/// - The utterance-final formal punctuation '。' (special-formal-puncs)
///   is stripped (removeTrailingFormalAutoPunctuation).
final class TantorPunctuator {
    private let model: MLModel
    private let vocab: TantorVocab
    private let tables: TantorFeatureTables
    private let applier: TantorLabelApplier
    private let thresholds: [Int: Float]
    private let bosID: Int
    private let eosID: Int
    private let unkID: Int
    private let padID = 0
    private let featUNK: Int
    private let chunkLength: Int
    private let chunkOverlap: Int
    // special-formal-puncs (zh ['。'], en_US ['.']): candidates for the
    // utterance-final strip, and end-of-sentence-puncs (['。','?'] /
    // ['.','?']): both drive the trailing-strip condition and the
    // after-punctuation capitalize gate.
    private let specialFormalPuncs: [String]
    private let endOfSentencePuncs: [String]
    // Row/column counts come from the compiled model's metadata (zh 53x49,
    // en_US 53x32).
    private let rowCount: Int
    private let columnCount: Int
    private struct RegexPair {
        let feature: Int
        let first: NSRegularExpression
        let second: NSRegularExpression
    }
    private let regexes: [RegexPair]
    private let debugEnabled = appleASRCachedEnvironment[
        "APPLE_ASR_PUNCT_DEBUG"] != nil

    init(asset: URL) throws {
        let data = try Data(
            contentsOf: asset.appendingPathComponent("mini.json"))
        guard let root = try JSONSerialization.jsonObject(with: data)
                as? [String: Any],
              let textProc = root["text-proc"] as? [String: Any],
              let itn2 = textProc["itn2"] as? [String: Any],
              let stage = itn2["default"] as? [String: Any],
              let punc = stage["punctuation"] as? [String: Any] else {
            throw FSTError.invalid("mini.json lacks itn2.default.punctuation")
        }
        func url(_ table: [String: Any], _ name: String) throws -> URL {
            guard let value = table[name] as? String else {
                throw FSTError.invalid("punctuation config missing \(name)")
            }
            return asset.appendingPathComponent(value)
        }
        let modelURL = try url(punc, "nnet-file")
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        model = try MLModel(contentsOf: modelURL, configuration: configuration)
        // The compiled model's metadata.json carries the real input shape:
        // zh [1,53,49], en_US [1,53,32].  A fixed 49 made the en_US
        // inference throw (dimension 2 must be 32).
        var rows = 53
        var columns = 49
        if let metadataData = try? Data(
            contentsOf: modelURL.appendingPathComponent("metadata.json")),
           let metadata = try? JSONSerialization.jsonObject(
               with: metadataData) as? [[String: Any]] {
            outer: for item in metadata {
                guard let schema =
                    item["inputSchema"] as? [[String: Any]] else { continue }
                for entry in schema {
                    guard (entry["name"] as? String) == "input_1" else {
                        continue
                    }
                    var dimensions: [Int] = []
                    if let shape = entry["shape"] as? [Any] {
                        dimensions = shape.compactMap {
                            ($0 as? NSNumber)?.intValue ?? Int("\($0)")
                        }
                    } else if let shape = entry["shape"] as? String {
                        dimensions = shape
                            .trimmingCharacters(
                                in: CharacterSet(charactersIn: "[]"))
                            .split(separator: ",")
                            .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
                    }
                    if dimensions.count >= 3,
                       dimensions[1] > 0, dimensions[2] > 0 {
                        rows = dimensions[1]
                        columns = dimensions[2]
                        break outer
                    }
                }
            }
        }
        rowCount = rows
        columnCount = columns
        specialFormalPuncs = (punc["special-formal-puncs"] as? [String])
            ?? ["。"]
        endOfSentencePuncs = (punc["end-of-sentence-puncs"] as? [String])
            ?? ["。", "?"]
        vocab = try TantorAssets.loadVocab(try url(punc, "source-vocab-file"))
        tables = try TantorAssets.loadFeatureTables(
            try url(punc, "cluster-id-file"))
        let labels = try TantorAssets.loadLabels(
            try url(punc, "label-tsv-file"))
        applier = TantorLabelApplier(
            labels: labels,
            bank: TantorActionFSTBank(
                directory: try url(punc, "action-fst-directory"))
        )
        var thresholdTable: [Int: Float] = [:]
        if let thresholdData = try? String(
            contentsOf: try url(punc, "label-threshold-tsv-file"),
            encoding: .utf8) {
            for line in thresholdData.split(separator: "\n") {
                let fields = line.split(separator: "\t")
                guard fields.count >= 2,
                      let label = Int(fields[0]),
                      let threshold = Float(fields[1]) else { continue }
                thresholdTable[label] = threshold
            }
        }
        thresholds = thresholdTable
        bosID = vocab.indices["<s>"] ?? 2
        eosID = vocab.indices["</s>"] ?? 3
        unkID = vocab.indices["<unk>"] ?? 1
        featUNK = tables.featureIDs["featUNK"] ?? 0
        chunkLength = (stage["chunk-length"] as? NSNumber)?.intValue ?? 51
        chunkOverlap = (stage["chunk-overlap"] as? NSNumber)?.intValue ?? 5
        var compiled: [RegexPair] = []
        if let regexFeatures = try? TantorAssets.loadRegexFeatures(
            try url(stage, "double-regex-feat-file")) {
            for entry in regexFeatures {
                guard let first = try? NSRegularExpression(
                    pattern: entry.pattern),
                    let second = try? NSRegularExpression(
                        pattern: entry.replacement) else { continue }
                compiled.append(RegexPair(
                    feature: entry.id, first: first, second: second))
            }
        }
        regexes = compiled
    }

    private func isMatch(
        _ regex: NSRegularExpression, _ word: String
    ) -> Bool {
        // Full-string semantics, same as the ITN extractor (en_US capture:
        // the runtime never fires bare `[A-Z]+` on mixed-case words).
        let range = NSRange(word.startIndex..., in: word)
        guard let match = regex.firstMatch(in: word, range: range),
              match.range.location == 0,
              match.range.length == range.length
        else { return false }
        return true
    }

    /// Feature ids for one token row: the double-regex matches (word and
    /// following word) followed by the token-table entries; empty lists
    /// collapse to [featUNK] — the captured runtime matrices show exactly
    /// this for plain CJK words ([0]) and table words like 三 ([15]).
    private func features(word: String, tag: String) -> [Int] {
        var result: [Int] = []
        // 3rd column matches the token's backslash TAG, not the following
        // word (LibriSpeech 4970 feature 9: single-char "I\pronoun").
        for pair in regexes
        where isMatch(pair.first, word) && isMatch(pair.second, tag) {
            result.append(pair.feature)
        }
        if regexes.isEmpty, startsWithCapitalLetter(word) {
            result.append(1)
        }
        if let tableFeatures = tables.tokenFeatures[word] {
            result.append(contentsOf: tableFeatures)
        }
        if result.isEmpty {
            result.append(featUNK)
        }
        return result
    }

    private func startsWithCapitalLetter(_ word: String) -> Bool {
        guard let first = word.unicodeScalars.first else { return false }
        return CharacterSet.uppercaseLetters.contains(first)
    }

    /// Runs the classifier over one chunk and returns the per-token raw
    /// argmax label with its probability.  The threshold gate is NOT applied
    /// here: the runtime's captured label arrays are pre-threshold argmax
    /// (traces/punc-long3.jsonl chunk #55: 水 label 5 at p=0.748 < 0.75)
    /// and the gate runs after the chunk merge on the winning chunk's
    /// probability.
    private func chunkLabels(
        _ tokens: [String]
    ) throws -> [(label: Int, probability: Float)] {
        precondition(tokens.count <= rowCount - 2)
        var ids: [Int] = [bosID]
        var featureRows: [[Int]] = [[featUNK]]
        for token in tokens {
            // The vocabulary row id is the full tagged token (一\number ->
            // id 152); the word part drives the regex, the tag part drives
            // the class column (feature 9).
            ids.append(vocab.indices[token] ?? unkID)
            featureRows.append(features(
                word: TantorAssets.bareWord(token),
                tag: TantorAssets.tag(token)))
        }
        ids.append(eosID)
        featureRows.append([featUNK])
        if appleASRCachedEnvironment["APPLE_ASR_PUNC_ROWS"] != nil {
            let described = zip(ids, featureRows).map {
                "\($0):\($1.map(String.init).joined(separator: "^"))"
            }
            FileHandle.standardError.write(Data(
                ("puncrow " + described.joined(separator: " ") + "\n").utf8))
        }
        while ids.count < rowCount {
            ids.append(padID)
            featureRows.append([])
        }
        let input = try MLMultiArray(
            shape: [1, NSNumber(value: rowCount),
                    NSNumber(value: columnCount)],
            dataType: .float32)
        for row in 0..<rowCount {
            input[row * columnCount] = NSNumber(value: Float(ids[row]))
            let features = featureRows[row]
            for column in 0..<(columnCount - 1) {
                let value: Float = column < features.count
                    ? Float(features[column]) : -1
                input[row * columnCount + 1 + column] = NSNumber(value: value)
            }
        }
        let phase = try MLMultiArray(shape: [1], dataType: .float32)
        phase[0] = 0
        let prediction = try model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "input_1": MLFeatureValue(multiArray: input),
                "keras_learning_phase": MLFeatureValue(multiArray: phase),
            ])
        )
        guard let output = prediction.featureValue(
            for: "punc_label/Reshape_1"
        )?.multiArrayValue else {
            throw TantorNnetError.invalid("punc model output missing")
        }
        let labels = output.shape.count > 2
            ? output.shape[2].intValue : 16
        var result: [(Int, Float)] = []
        result.reserveCapacity(tokens.count)
        for (position, _) in tokens.enumerated() {
            let row = position + 1
            var best = 0
            var bestProbability: Float = -1
            for label in 0..<labels {
                let value = Float(truncating: output[
                    [NSNumber(value: 0), NSNumber(value: row),
                     NSNumber(value: label)]
                ])
                if value > bestProbability {
                    bestProbability = value
                    best = label
                }
            }
            if debugEnabled {
                FileHandle.standardError.write(Data(
                    ("punc \(tokens[position]) label \(best) "
                        + "p=\(bestProbability)\n").utf8))
            }
            result.append((best, bestProbability))
        }
        return result
    }

    /// Threshold gate (label_threshold.tsv): comma-class labels (5/10/13/15)
    /// need p >= 0.75; below the threshold the token keeps the default label
    /// 4 (no punctuation).  Applied to the MERGED label using the winning
    /// chunk's probability (capture-verified on traces/punc-long3.jsonl).
    private func gated(
        _ entry: (label: Int, probability: Float)
    ) -> Int {
        var label = entry.label
        if let threshold = thresholds[label],
           entry.probability < threshold {
            if debugEnabled {
                FileHandle.standardError.write(Data(
                    ("punc label \(label) p=\(entry.probability) < "
                        + "\(threshold) -> default\n").utf8))
            }
            label = 4
        }
        return label
    }

    /// Applies the predicted punctuation to the post-ITN tokens.  The
    /// classifier runs on the PRE-ITN tokens (captured matrices show 三/千,
    /// not 3/000) and `origins[j]` maps each post-ITN token j to the pre-ITN
    /// position whose label applies to it (identity except for entity-merged
    /// tokens, which carry their span's last member's label).
    func punctuate(
        preITN: [String], postITN: [String], origins: [Int]? = nil
    ) throws -> [String] {
        guard !preITN.isEmpty else { return postITN }
        var values: [String] = []
        values.reserveCapacity(postITN.count)
        let chunkLimit = rowCount - 2
        // Per-pre-ITN-token raw entries.  Chunks are classified in order and
        // a later chunk OVERWRITES the overlap region (chunk-length=51,
        // chunk-overlap=5; chunk 2 = tokens 46..N): capture-verified on
        // traces/punc-long3.jsonl — token 和 has chunk-1 label 6 (p=0.54,
        // threshold 0.0 ⇒ would render 。) but the runtime output keeps
        // chunk-2's label 4; the label arrays are raw argmax and the
        // threshold gate runs after the merge on the winning chunk's
        // probability.
        var entries = [(label: Int, probability: Float)](
            repeating: (4, 1), count: preITN.count)
        if preITN.count <= chunkLimit {
            let labels = try chunkLabels(preITN)
            for (position, entry) in labels.enumerated()
            where position < entries.count {
                entries[position] = entry
            }
        } else {
            let step = max(1, chunkLimit - chunkOverlap)
            var index = 0
            while index < preITN.count {
                let end = min(preITN.count, index + chunkLimit)
                let chunk = Array(preITN[index..<end])
                let labels = try chunkLabels(chunk)
                for (position, entry) in labels.enumerated() {
                    let tokenIndex = index + position
                    if tokenIndex < entries.count {
                        entries[tokenIndex] = entry
                    }
                }
                if end == preITN.count { break }
                index += step
            }
        }
        var previousEndsWithSentencePunc = false
        for (index, token) in postITN.enumerated() {
            let source = origins != nil && index < origins!.count
                ? origins![index] : index
            let entry = source >= 0 && source < entries.count
                ? entries[source] : (4, 1)
            let value = applyLabel(
                gated(entry), to: token,
                capitalizesAfterPunc: previousEndsWithSentencePunc)
            values.append(value)
            if debugEnabled {
                FileHandle.standardError.write(Data(
                    ("puncval [\(token)] -> [\(value)] label "
                        + "\(gated(entry))\n").utf8))
            }
            previousEndsWithSentencePunc = endOfSentencePuncs.contains {
                value.hasSuffix($0)
            }
        }
        // Sentence-start capitalization normalization (captured enstresslong1:
        // "224556990. no no no" -> "224556990. No no no", while "Mr. never"
        // stays lowercase).  The runtime capitalizes the first letter of a
        // token that follows a REAL sentence-ending punctuation — one the
        // punc model APPENDED, not an intrinsic abbreviation period — even
        // when that token's punc label was thresholded down to default.  Only
        // the first "no" (after "0.") capitalizes; the later "no"s follow a
        // non-terminal token and stay lowercase, so this is a context rule,
        // not a label action.  Idempotent where the label already capitalized.
        for i in 1..<values.count {
            let previous = values[i - 1]
            let original = postITN[i - 1]
            let appendedSentenceEnd = endOfSentencePuncs.contains {
                previous.hasSuffix($0) && !original.hasSuffix($0)
            }
            guard appendedSentenceEnd,
                  let first = values[i].firstIndex(where: { $0.isLetter })
            else { continue }
            var value = values[i]
            value.replaceSubrange(
                first...first,
                with: String(value[first]).uppercased())
            values[i] = value
        }
        // removeTrailingFormalAutoPunctuation: the utterance-final formal
        // punctuation strips — unless the text already carries an earlier
        // sentence-ending punctuation, in which case the trailing one stays
        // (enlong1 oracle keeps "...overnight." while en4/en6/en7/en9 strip
        // their sentence-final '.'; zh corpora never carry mid-text 。, so
        // the previous unconditional strip is preserved for them).
        if var last = values.last {
            for punc in specialFormalPuncs where last.hasSuffix(punc) {
                // "Earlier sentence-end" = an earlier token that the punc
                // model APPENDED a sentence-end punctuation to, i.e. a real
                // sentence boundary — not an intrinsic abbreviation period
                // like the "." inside "Mr." (LibriSpeech 8455: runtime strips
                // the auto "Brown." even though "Mr." precedes it).  Detect
                // "appended" as: the transformed value ends with a sentence
                // punc the ORIGINAL token did not carry.
                let earlierHasSentenceEnd = (0..<max(0, postITN.count - 1))
                    .contains { i in
                        let value = values[i]
                        let original = postITN[i]
                        return endOfSentencePuncs.contains {
                            value.hasSuffix($0) && !original.hasSuffix($0)
                        }
                    }
                if !earlierHasSentenceEnd {
                    last.removeLast(punc.count)
                    values[values.count - 1] = last
                }
                break
            }
        }
        return values
    }

    private func applyLabel(
        _ label: Int, to token: String, capitalizesAfterPunc: Bool
    ) -> String {
        var value = applier.rewrite(
            token, label: label, capitalizesAfterPunc: capitalizesAfterPunc)
        let spaces = applier.spaces(label)
        if spaces.insertBefore && !spaces.removeBefore {
            value = " " + value
        }
        return value
    }
}
