import Foundation

// Parser for the asset's tantor ITN ("itn2") resources.  Everything the ITN
// stage needs is read here from the asset itself: label table, action FSTs,
// feature tables, vocabulary, trie relabel vector and the Kaldi nnet.
// No behaviour lives here — just faithful decoding of the Apple resources.

struct TantorITNConfig {
    let root: URL
    let labelTSV: URL
    let entityTSV: URL
    let compoundWordFile: URL
    let featureIDFile: URL
    let sourceVocab: URL
    let marisaTrie: URL
    let marisaRelabel: URL
    let marisaTokenFile: URL
    let wordSenseFile: URL
    let alignRightTokensFile: URL
    let doubleRegexFeatFile: URL
    let supplementConfig: URL
    let nnetFile: URL
    let actionFSTDirectory: URL
    let maxNumFeats: Int
    let chunkLength: Int
    let chunkOverlap: Int
    let tokenBoundaryID: Int

    static func load(asset: URL) throws -> TantorITNConfig {
        let data = try Data(
            contentsOf: asset.appendingPathComponent("mini.json")
        )
        guard let root = try JSONSerialization.jsonObject(with: data)
                as? [String: Any],
              let textProc = root["text-proc"] as? [String: Any],
              let itn2 = textProc["itn2"] as? [String: Any],
              let stage = itn2["default"] as? [String: Any] else {
            throw FSTError.invalid("mini.json has no text-proc.itn2.default")
        }
        func field(_ name: String) throws -> String {
            guard let value = stage[name] as? String else {
                throw FSTError.invalid("itn2.default missing \(name)")
            }
            return value
        }
        func url(_ name: String) throws -> URL {
            try asset.appendingPathComponent(field(name))
        }
        func integer(_ name: String) throws -> Int {
            if let value = stage[name] as? NSNumber {
                return value.intValue
            }
            if let value = stage[name] as? String, let parsed = Int(value) {
                return parsed
            }
            throw FSTError.invalid("itn2.default missing \(name)")
        }
        return TantorITNConfig(
            root: asset,
            labelTSV: try url("label-tsv-file"),
            entityTSV: try url("entity-tsv-file"),
            compoundWordFile: try url("compound-word-file"),
            featureIDFile: try url("cluster-id-file"),
            sourceVocab: try url("source-vocab-file"),
            marisaTrie: try url("vocab-marisa-trie-file"),
            marisaRelabel: try url("marisa-relabel-file"),
            marisaTokenFile: try url("marisa-token-file"),
            wordSenseFile: try url("word-sense-file"),
            alignRightTokensFile: try url("align-right-preitn-tokens-file"),
            doubleRegexFeatFile: try url("double-regex-feat-file"),
            supplementConfig: try url("supplement-config-file"),
            nnetFile: try url("nnet-file"),
            actionFSTDirectory: try url("action-fst-directory"),
            maxNumFeats: try integer("max-num-feats"),
            chunkLength: try integer("chunk-length"),
            chunkOverlap: try integer("chunk-overlap"),
            tokenBoundaryID: try integer("token-boundary-id")
        )
    }
}

// MARK: - Kaldi binary stream cursor

/// Reads the Kaldi text/binary stream format used by the nnet and vocab files:
/// space-separated tokens, basic types prefixed with their byte width, bools as
/// 'T'/'F' characters, and matrices (`FM`/`FN`, rows, cols, stride, zero-padded
/// to a 16-byte boundary, raw float data) / vectors (`FV`, count, data).
struct KaldiBinaryCursor {
    let bytes: [UInt8]
    var offset = 0

    init(data: Data) {
        bytes = [UInt8](data)
    }

    var isAtEnd: Bool { offset >= bytes.count }

    mutating func skipWhitespace() {
        while offset < bytes.count {
            let byte = bytes[offset]
            if byte == 0x20 || byte == 0x0A || byte == 0x0D || byte == 0x09 {
                offset += 1
            } else {
                break
            }
        }
    }

    mutating func token() -> String? {
        skipWhitespace()
        guard offset < bytes.count else { return nil }
        let start = offset
        while offset < bytes.count {
            let byte = bytes[offset]
            if byte == 0x20 || byte == 0x0A || byte == 0x0D || byte == 0x09 {
                break
            }
            offset += 1
        }
        return String(
            decoding: bytes[start..<offset],
            as: UTF8.self
        )
    }

    mutating func peekCharacter() -> Character? {
        skipWhitespace()
        guard offset < bytes.count else { return nil }
        return Character(UnicodeScalar(bytes[offset]))
    }

    mutating func boolCharacter() -> Bool? {
        guard let character = peekCharacter() else { return nil }
        guard character == "T" || character == "F" else { return nil }
        offset += 1
        return character == "T"
    }

    mutating func readPrefixedBytes() -> [UInt8]? {
        skipWhitespace()
        guard offset < bytes.count else { return nil }
        let width = Int(bytes[offset])
        offset += 1
        guard width > 0, width <= 8, offset + width <= bytes.count else {
            return nil
        }
        let value = Array(bytes[offset..<(offset + width)])
        offset += width
        return value
    }

    mutating func int32() -> Int? {
        guard let raw = readPrefixedBytes(), raw.count == 4 else {
            return nil
        }
        let value = UInt32(raw[0])
            | (UInt32(raw[1]) << 8)
            | (UInt32(raw[2]) << 16)
            | (UInt32(raw[3]) << 24)
        return Int(Int32(bitPattern: value))
    }

    mutating func float32() -> Float? {
        guard let raw = readPrefixedBytes(), raw.count == 4 else {
            return nil
        }
        let bits = UInt32(raw[0])
            | (UInt32(raw[1]) << 8)
            | (UInt32(raw[2]) << 16)
            | (UInt32(raw[3]) << 24)
        return Float(bitPattern: bits)
    }

    mutating func align16() {
        while offset % 16 != 0 { offset += 1 }
    }

    mutating func readFloats(_ count: Int) -> [Float]? {
        guard count >= 0, offset + count * 4 <= bytes.count else {
            return nil
        }
        var result = [Float](repeating: 0, count: count)
        bytes.withUnsafeBufferPointer { buffer in
            result.withUnsafeMutableBufferPointer { out in
                for index in 0..<count {
                    let base = offset + index * 4
                    let bits = UInt32(buffer[base])
                        | (UInt32(buffer[base + 1]) << 8)
                        | (UInt32(buffer[base + 2]) << 16)
                        | (UInt32(buffer[base + 3]) << 24)
                    out[index] = Float(bitPattern: bits)
                }
            }
        }
        offset += count * 4
        return result
    }

    struct Matrix {
        let rows: Int
        let columns: Int
        let stride: Int
        let weights: [Float]
    }

    mutating func matrix() -> Matrix? {
        guard let marker = token(), marker == "FM" || marker == "FN" else {
            return nil
        }
        guard let rows = int32(), let columns = int32(),
              let stride = int32(), rows >= 0, columns >= 0,
              stride >= columns, stride >= 0 else {
            return nil
        }
        align16()
        guard let weights = readFloats(rows * stride) else { return nil }
        return Matrix(
            rows: rows,
            columns: columns,
            stride: stride,
            weights: weights
        )
    }

    struct Vector {
        let values: [Float]
    }

    mutating func vector() -> Vector? {
        guard let marker = token(), marker == "FV" else { return nil }
        guard let count = int32(), count >= 0 else { return nil }
        guard let values = readFloats(count) else { return nil }
        return Vector(values: values)
    }
}

// MARK: - nnet component model

struct TantorAffine {
    let outputDimension: Int
    let inputDimension: Int
    let weights: [Float]   // outputDimension x inputDimension
    let bias: [Float]
    let hasSoftmax: Bool

    func apply(_ input: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: outputDimension)
        for row in 0..<outputDimension {
            var sum = row < bias.count ? bias[row] : 0
            let base = row * inputDimension
            for column in 0..<inputDimension where column < input.count {
                sum += weights[base + column] * input[column]
            }
            out[row] = sum
        }
        return out
    }
}

struct TantorLSTMLayer {
    enum Gate: Int {
        case input = 0, forget, output, cell
    }

    let numCells: Int
    let inputDimension: Int
    let noPeep: Bool
    let outputCellValues: Bool
    // input weights: 4*numCells x inputDimension
    let inputWeights: [Float]
    // recurrent weights: 4*numCells x numCells
    let recurrentWeights: [Float]
    // peephole: 3 x numCells (input, forget, output gates) when present
    let peepholeWeights: [Float]
    let bias: [Float]
    let projection: TantorAffine?

    func gateRow(_ gate: Gate, unit: Int) -> Int {
        gate.rawValue * numCells + unit
    }
}

struct TantorWordMultiVec {
    let numGroups: Int
    let numTables: Int
    let vocabSizes: [Int]
    let maxItems: [Int]
    let embedDimensions: [Int]
    let assignedTable: [Int]
    let useTransform: Bool
    // Tables are stored rows x (embed dimension).
    let wordEmbedding: [Float]  // vocabSizes[0] x embedDimensions[0]
    let featureEmbedding: [Float]  // vocabSizes[1] x embedDimensions[1]
    let featureTransforms: [TantorAffine]
}

struct TantorBidirectional {
    let forward: TantorLSTMLayer
    let backward: TantorLSTMLayer
}

enum TantorNnetComponent {
    case wordMultiVec(TantorWordMultiVec)
    case bidirectional(TantorBidirectional)
    case lstm(TantorLSTMLayer)
    case affine(TantorAffine)
    case tanh(input: Int, output: Int)
}

struct TantorNnet {
    let components: [TantorNnetComponent]
    let outputDimension: Int

    static func load(url: URL) throws -> TantorNnet {
        let data = try Data(contentsOf: url)
        var cursor = KaldiBinaryCursor(data: data)
        guard var header = cursor.token() else {
            throw FSTError.invalid("empty nnet file")
        }
        if header.hasPrefix("\0B") {
            header.removeFirst(2)
        }
        guard header == "<Nnet>" else {
            throw FSTError.invalid("nnet header \(header)")
        }
        var components: [TantorNnetComponent] = []
        while let component = try parseComponent(&cursor) {
            components.append(component)
            if let next = cursorTokenPeek(&cursor), next == "</Nnet>" {
                _ = cursor.token()
                break
            }
        }
        guard !components.isEmpty else {
            throw FSTError.invalid("nnet has no components")
        }
        var output = 0
        for component in components {
            switch component {
            case .affine(let affine): output = affine.outputDimension
            case .tanh(_, let out): output = out
            case .wordMultiVec(let multi): output = multi.embedDimensions.last ?? 0
            case .bidirectional(let bidir):
                output = 2 * (bidir.forward.projection?.outputDimension
                              ?? bidir.forward.numCells)
            case .lstm(let layer):
                output = layer.projection?.outputDimension ?? layer.numCells
            }
        }
        return TantorNnet(components: components, outputDimension: output)
    }

    private static func cursorTokenPeek(
        _ cursor: inout KaldiBinaryCursor
    ) -> String? {
        let saved = cursor.offset
        let token = cursor.token()
        cursor.offset = saved
        return token
    }

    private static func parseComponent(
        _ cursor: inout KaldiBinaryCursor
    ) throws -> TantorNnetComponent? {
        let saved = cursor.offset
        guard let type = cursor.token() else { return nil }
        if type == "</Nnet>" || type.hasPrefix("</") {
            cursor.offset = saved
            return nil
        }
        guard type.hasPrefix("<") else {
            cursor.offset = saved
            return nil
        }
        guard let firstDimension = cursor.int32(),
              let secondDimension = cursor.int32() else {
            throw FSTError.invalid("nnet component \(type) has no dimensions")
        }
        switch type {
        case "<WordMultiVecComponent>":
            return .wordMultiVec(try parseWordMultiVec(
                &cursor,
                firstDimension: firstDimension,
                secondDimension: secondDimension
            ))
        case "<BidirectionalRecurrentComponent>":
            return .bidirectional(try parseBidirectional(
                &cursor,
                firstDimension: firstDimension,
                secondDimension: secondDimension
            ))
        case "<LstmComponent>":
            return .lstm(try parseLstm(
                &cursor,
                firstDimension: firstDimension,
                secondDimension: secondDimension
            ))
        case "<AffineTransform>":
            return .affine(try parseAffine(
                &cursor,
                outputDimension: firstDimension,
                inputDimension: secondDimension
            ))
        case "<Tanh>":
            return .tanh(
                input: secondDimension,
                output: firstDimension
            )
        default:
            throw FSTError.invalid("unsupported nnet component \(type)")
        }
    }

    private static func parseWordMultiVec(
        _ cursor: inout KaldiBinaryCursor,
        firstDimension: Int,
        secondDimension: Int
    ) throws -> TantorWordMultiVec {
        var numGroups = 0
        var numTables = 0
        var vocabSizes: [Int] = []
        var maxItems: [Int] = []
        var embedDimensions: [Int] = []
        var assignedTable: [Int] = []
        var useTransform = false
        while true {
            let saved = cursor.offset
            guard let token = cursor.token(), token.hasPrefix("<"),
                  !token.hasPrefix("</") else {
                cursor.offset = saved
                break
            }
            switch token {
            case "<NumGroups>":
                numGroups = cursor.int32() ?? 0
            case "<NumTables>":
                numTables = cursor.int32() ?? 0
            case "<VocabSizes>":
                vocabSizes = parseIntList(cursor.token() ?? "")
            case "<MaxItems>":
                maxItems = parseIntList(cursor.token() ?? "")
            case "<EmbedDimensions>":
                embedDimensions = parseIntList(cursor.token() ?? "")
            case "<AssignedTable>":
                assignedTable = parseIntList(cursor.token() ?? "")
            case "<LearnRateCoef>":
                _ = cursor.float32()
            case "<GradientNormType>":
                _ = cursor.token()
            case "<MaxGrad>":
                _ = cursor.float32()
            case "<UseTransform>":
                if let value = cursor.boolCharacter() {
                    useTransform = value
                } else {
                    _ = cursor.token()
                }
            default:
                cursor.offset = saved
                break
            }
            if cursor.offset == saved { break }
        }
        let wordTable = cursor.matrix().map {
            $0.weights
        } ?? []
        let featureTable = cursor.matrix().map {
            $0.weights
        } ?? []
        guard let closing = cursor.token(), closing == "</Component>" else {
            throw FSTError.invalid("word-multivec missing </Component>")
        }
        var transforms: [TantorAffine] = []
        while let token = cursorTokenPeek(&cursor), token == "<FeatureTransform>" {
            _ = cursor.token()
            guard let component = try parseComponent(&cursor) else {
                throw FSTError.invalid("word-multivec missing transform")
            }
            guard case .affine(let affine) = component else {
                throw FSTError.invalid("word-multivec transform is not affine")
            }
            transforms.append(affine)
            guard let close = cursor.token(), close == "</Component>" else {
                throw FSTError.invalid("word-multivec transform close")
            }
        }
        return TantorWordMultiVec(
            numGroups: numGroups,
            numTables: numTables,
            vocabSizes: vocabSizes,
            maxItems: maxItems,
            embedDimensions: embedDimensions,
            assignedTable: assignedTable,
            useTransform: useTransform,
            wordEmbedding: wordTable,
            featureEmbedding: featureTable,
            featureTransforms: transforms
        )
    }

    private static func parseAffine(
        _ cursor: inout KaldiBinaryCursor,
        outputDimension: Int,
        inputDimension: Int
    ) throws -> TantorAffine {
        var hasSoftmax = false
        while true {
            let saved = cursor.offset
            guard let token = cursor.token(), token.hasPrefix("<"),
                  !token.hasPrefix("</") else {
                cursor.offset = saved
                break
            }
            switch token {
            case "<LearnRateCoef>", "<BiasLearnRateCoef>",
                 "<MaxNorm>", "<MaxGrad>":
                _ = cursor.float32()
            case "<GradientNormType>":
                _ = cursor.token()
            case "<Softmax>":
                hasSoftmax = true
            default:
                cursor.offset = saved
                break
            }
            if cursor.offset == saved { break }
        }
        guard let matrix = cursor.matrix(), let bias = cursor.vector() else {
            throw FSTError.invalid("affine transform has no parameters")
        }
        return TantorAffine(
            outputDimension: outputDimension,
            inputDimension: inputDimension,
            weights: matrix.weights,
            bias: bias.values,
            hasSoftmax: hasSoftmax
        )
    }

    private static func parseLstmConfigs(
        _ cursor: inout KaldiBinaryCursor
    ) throws -> (numCells: Int, noPeep: Bool, outputCellValues: Bool) {
        var numCells = 0
        var noPeep = false
        var outputCellValues = false
        while true {
            let saved = cursor.offset
            guard let token = cursor.token(), token.hasPrefix("<"),
                  !token.hasPrefix("</") else {
                cursor.offset = saved
                break
            }
            switch token {
            case "<NumCells>":
                numCells = cursor.int32() ?? 0
            case "<LearnRateCoef>", "<ProjectionLearnRateCoef>",
                 "<MaxNorm>", "<MaxGrad>", "<MaxCell>":
                _ = cursor.float32()
            case "<GradientNormType>":
                _ = cursor.token()
            case "<NoPeep>":
                noPeep = true
            case "<OutputCellValues>":
                outputCellValues = true
            default:
                cursor.offset = saved
                break
            }
            if cursor.offset == saved { break }
        }
        return (numCells, noPeep, outputCellValues)
    }

    private static func parseLstm(
        _ cursor: inout KaldiBinaryCursor,
        firstDimension: Int,
        secondDimension: Int
    ) throws -> TantorLSTMLayer {
        let configs = try parseLstmConfigs(&cursor)
        guard let inputMatrix = cursor.matrix(),
              let recurrentMatrix = cursor.matrix() else {
            throw FSTError.invalid("lstm missing weights")
        }
        var peephole: [Float] = []
        if !configs.noPeep {
            guard let matrix = cursor.matrix() else {
                throw FSTError.invalid("lstm missing peephole weights")
            }
            peephole = matrix.weights
        }
        guard let bias = cursor.vector() else {
            throw FSTError.invalid("lstm missing bias")
        }
        // Optional projection weights are stored as a plain matrix; a token
        // beginning the next component ("<...>") means there is none.
        var projection: TantorAffine? = nil
        if let token = cursorTokenPeek(&cursor),
           token == "FM" || token == "FN" {
            guard let matrix = cursor.matrix() else {
                throw FSTError.invalid("lstm missing projection")
            }
            projection = TantorAffine(
                outputDimension: matrix.rows,
                inputDimension: matrix.columns,
                weights: matrix.weights,
                bias: [Float](repeating: 0, count: matrix.rows),
                hasSoftmax: false
            )
        }
        return TantorLSTMLayer(
            numCells: configs.numCells,
            inputDimension: secondDimension,
            noPeep: configs.noPeep,
            outputCellValues: configs.outputCellValues,
            inputWeights: inputMatrix.weights,
            recurrentWeights: recurrentMatrix.weights,
            peepholeWeights: peephole,
            bias: bias.values,
            projection: projection
        )
    }

    private static func parseBidirectional(
        _ cursor: inout KaldiBinaryCursor,
        firstDimension: Int,
        secondDimension: Int
    ) throws -> TantorBidirectional {
        // <RecurrentComponentType> <LstmComponent> </Component>
        while true {
            let saved = cursor.offset
            guard let token = cursor.token(), token.hasPrefix("<"),
                  !token.hasPrefix("</") else {
                cursor.offset = saved
                break
            }
            if token == "<RecurrentComponentType>" {
                _ = cursor.token()
            } else {
                cursor.offset = saved
                break
            }
        }
        guard let close = cursor.token(), close == "</Component>" else {
            throw FSTError.invalid("bidirectional config close")
        }
        guard let component = try parseComponent(&cursor),
              case .lstm(let forward) = component else {
            throw FSTError.invalid("bidirectional missing forward lstm")
        }
        guard let separator = cursor.token(),
              separator == "</Component>" else {
            throw FSTError.invalid("bidirectional direction close")
        }
        guard let second = try parseComponent(&cursor),
              case .lstm(let backward) = second else {
            throw FSTError.invalid("bidirectional missing backward lstm")
        }
        return TantorBidirectional(forward: forward, backward: backward)
    }

    private static func parseIntList(_ text: String) -> [Int] {
        text.split(separator: ",").compactMap {
            Int($0.trimmingCharacters(in: .whitespaces))
        }
    }
}

// MARK: - Text resources

struct TantorLabelEntry {
    let id: Int
    let name: String
    let actions: [String]
}

struct TantorFeatureTables {
    var featureIDs: [String: Int] = [:]
    var tokenFeatures: [String: [Int]] = [:]
    var maxFeatureID = 0
}

struct TantorVocab {
    let words: [String]
    let probabilities: [Double]
    let indices: [String: Int]
}

enum TantorAssets {
    static func readTSV(_ url: URL) throws -> [[String]] {
        let text = try String(contentsOf: url, encoding: .utf8)
        return text.split(whereSeparator: \.isNewline).map { line in
            line.split(separator: "\t", omittingEmptySubsequences: false)
                .map(String.init)
        }
    }

    static func loadLabels(_ url: URL) throws -> [TantorLabelEntry] {
        try readTSV(url).compactMap { fields in
            guard fields.count >= 3, let id = Int(fields[0]) else {
                return nil
            }
            let actions = fields[2].split(separator: ",")
                .map {
                    $0.trimmingCharacters(in: .whitespaces)
                }
                .filter { !$0.isEmpty }
            return TantorLabelEntry(id: id, name: fields[1], actions: actions)
        }
    }

    /// post_info.tsv: entity label -> action FST file.
    static func loadEntityActions(_ url: URL) throws -> [(String, String)] {
        try readTSV(url).compactMap { fields in
            guard fields.count >= 2 else { return nil }
            return (fields[0], fields[1])
        }
    }

    /// multi_config.tsv: spaced form -> joined form.
    static func loadCompoundWords(_ url: URL) throws -> [(String, String)] {
        try readTSV(url).compactMap { fields in
            guard fields.count >= 2 else { return nil }
            return (fields[0], fields[1])
        }
    }

    /// regex_features.tsv: feature id, regex, replacement.
    static func loadRegexFeatures(
        _ url: URL
    ) throws -> [(id: Int, pattern: String, replacement: String)] {
        try readTSV(url).compactMap { fields in
            guard fields.count >= 3, let id = Int(fields[0]) else {
                return nil
            }
            return (id, fields[1], fields[2])
        }
    }

    static func loadWordList(_ url: URL) throws -> [String] {
        try String(contentsOf: url, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
            .map {
                $0.trimmingCharacters(in: .whitespaces)
            }
            .filter { !$0.isEmpty }
    }

    /// cluster-id-file: a feature symbol table followed by a feature token
    /// table ("word featureId[^featureId...]").
    static func loadFeatureTables(_ url: URL) throws -> TantorFeatureTables {
        let text = try String(contentsOf: url, encoding: .utf8)
        var tables = TantorFeatureTables()
        enum Section { case none, symbols, tokens }
        var section = Section.none
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = String(rawLine)
            if line.hasPrefix("###") {
                if line.contains("Feature symbol table") {
                    section = .symbols
                } else if line.contains("Feature token table") {
                    section = .tokens
                }
                continue
            }
            let fields = line.split(whereSeparator: {
                $0 == " " || $0 == "\t"
            })
            switch section {
            case .symbols:
                guard fields.count >= 2, let id = Int(fields[1]) else {
                    continue
                }
                tables.featureIDs[String(fields[0])] = id
                tables.maxFeatureID = max(tables.maxFeatureID, id)
            case .tokens:
                guard fields.count >= 2 else { continue }
                var ids: [Int] = []
                for piece in fields[1...] {
                    ids.append(contentsOf: piece.split(separator: "^")
                        .compactMap { Int($0) })
                }
                guard !ids.isEmpty else { continue }
                tables.tokenFeatures[String(fields[0])] = ids
                for id in ids {
                    tables.maxFeatureID = max(tables.maxFeatureID, id)
                }
            case .none:
                continue
            }
        }
        return tables
    }

    /// source-vocab-file: Kaldi graph vocabulary.
    static func loadVocab(_ url: URL) throws -> TantorVocab {
        let data = try Data(contentsOf: url)
        var cursor = KaldiBinaryCursor(data: data)
        guard var header = cursor.token() else {
            throw FSTError.invalid("empty vocab file")
        }
        if header.hasPrefix("\0B") {
            header.removeFirst(2)
        }
        guard header == "<VocabSize>", let size = cursor.int32() else {
            throw FSTError.invalid("vocab header \(header)")
        }
        let markers: Set<String> = [
            "<UnknownWord>", "<BeginOfSentenceWord>",
            "<EndOfSentenceWord>", "<PaddingWord>",
        ]
        var words: [String] = []
        var probabilities: [Double] = []
        words.reserveCapacity(size)
        probabilities.reserveCapacity(size)
        while words.count < size, let token = cursor.token() {
            var word = token
            if markers.contains(word) {
                guard let symbol = cursor.token() else { break }
                word = symbol
                continue
            }
            if word.isEmpty { continue }
            guard let raw = cursor.readPrefixedBytes(), raw.count == 8 else {
                throw FSTError.invalid("vocab value for \(word)")
            }
            var bits: UInt64 = 0
            for index in 0..<8 {
                bits |= UInt64(raw[index]) << (8 * index)
            }
            words.append(word)
            probabilities.append(Double(bitPattern: bits))
        }
        guard words.count == size else {
            throw FSTError.invalid(
                "vocab has \(words.count) of \(size) words"
            )
        }
        var indices: [String: Int] = [:]
        indices.reserveCapacity(size)
        for (index, word) in words.enumerated() {
            indices[word] = index
        }
        return TantorVocab(
            words: words,
            probabilities: probabilities,
            indices: indices
        )
    }

    /// The bare word part of a classifier token: everything before the first
    /// backslash ("一\number" -> "一").  The runtime carries the backslash tag
    /// as classifier-only metadata (the vocabulary row id uses the full
    /// tagged string); features, action FSTs and the output stream use the
    /// bare word (capture-verified: traces/punc-aishell0001.jsonl).
    static func bareWord(_ token: String) -> String {
        guard let slash = token.firstIndex(of: "\\") else {
            return token
        }
        return String(token[..<slash])
    }

    /// The backslash tag of a vocabulary token ("I\pronoun" -> "pronoun"),
    /// or "" when untagged.  The regex-feature table's third column is a
    /// pattern over THIS tag, not over the following word (LibriSpeech 4970:
    /// feature 9 `((letter)|(uppercase-letter)|(pronoun))` fires on single
    /// char "I\pronoun"; the following word "have" is untagged, so a
    /// following-word match would never fire it).
    static func tag(_ token: String) -> String {
        guard let slash = token.firstIndex(of: "\\") else {
            return ""
        }
        return String(token[token.index(after: slash)...])
    }

    /// marisa-relabel-file: trie key id -> vocabulary index (26418 entries).
    static func loadTrieRelabel(_ url: URL) throws -> [Int] {        let data = try Data(contentsOf: url)
        var cursor = KaldiBinaryCursor(data: data)
        // Binary Kaldi files start with the "\0B" marker.
        let bytes = [UInt8](data)
        if bytes.count >= 2, bytes[0] == 0x00, bytes[1] == 0x42 {
            cursor.offset = 2
        } else {
            _ = cursor.token()
        }
        guard let count = cursor.int32(), count >= 0,
              cursor.offset + count * 4 <= bytes.count else {
            throw FSTError.invalid("marisa relabel header")
        }
        var values: [Int] = []
        values.reserveCapacity(count)
        for index in 0..<count {
            let base = cursor.offset + index * 4
            let value = UInt32(bytes[base])
                | (UInt32(bytes[base + 1]) << 8)
                | (UInt32(bytes[base + 2]) << 16)
                | (UInt32(bytes[base + 3]) << 24)
            values.append(Int(Int32(bitPattern: value)))
        }
        return values
    }
}

// MARK: - FST resources

/// OpenFST `vector` file with `standard` (tropical) arcs.
struct TantorFST {
    struct Arc {
        let input: Int
        let output: Int
        let weight: Float
        let nextState: Int
    }
    struct State {
        var arcs: [Arc] = []
        var finalWeight: Float = .infinity
    }

    let startState: Int
    var states: [State]

    static func load(url: URL) throws -> TantorFST {
        let data = try Data(contentsOf: url)
        let bytes = [UInt8](data)
        var offset = 0
        func readUInt32() -> UInt32? {
            guard offset + 4 <= bytes.count else { return nil }
            let value = UInt32(bytes[offset])
                | (UInt32(bytes[offset + 1]) << 8)
                | (UInt32(bytes[offset + 2]) << 16)
                | (UInt32(bytes[offset + 3]) << 24)
            offset += 4
            return value
        }
        func readUInt64() -> UInt64? {
            guard let low = readUInt32(), let high = readUInt32() else {
                return nil
            }
            return UInt64(low) | (UInt64(high) << 32)
        }
        func readInt32() -> Int? {
            readUInt32().map { Int(Int32(bitPattern: $0)) }
        }
        func readInt64() -> Int? {
            readUInt64().map { Int(Int64(bitPattern: $0)) }
        }
        func readFloat() -> Float? {
            readUInt32().map { Float(bitPattern: $0) }
        }
        func readString() -> String? {
            guard let length = readUInt32(), length <= UInt32(bytes.count),
                  offset + Int(length) <= bytes.count else {
                return nil
            }
            let value = String(
                decoding: bytes[offset..<(offset + Int(length))],
                as: UTF8.self
            )
            offset += Int(length)
            return value
        }
        guard let magic = readUInt32(), magic == 0x7EB2_FDD6 else {
            throw FSTError.invalid("bad FST magic")
        }
        let fstKind = readString() ?? ""
        guard readString() == "standard" else {
            throw FSTError.invalid("unsupported FST kind")
        }
        guard let version = readInt32() else {
            throw FSTError.invalid("FST missing version")
        }
        guard readInt32() != nil else {
            throw FSTError.invalid("FST missing flags")
        }
        guard readUInt64() != nil else {
            throw FSTError.invalid("FST missing properties")
        }
        guard let start = readInt64(), let stateCount = readInt64(),
              stateCount >= 0 else {
            throw FSTError.invalid("FST missing header")
        }
        _ = version
        if fstKind == "vector" {
            // The vector header carries a third int64 (total arc count)
            // before the per-state records.
            guard readInt64() != nil else {
                throw FSTError.invalid("FST missing header")
            }
            var parsed: [State] = []
            parsed.reserveCapacity(stateCount)
            for _ in 0..<stateCount {
                guard let finalWeight = readFloat(), let arcCount = readInt64(),
                      arcCount >= 0 else {
                    throw FSTError.invalid("FST truncated state")
                }
                var state = State()
                state.finalWeight = finalWeight
                state.arcs.reserveCapacity(arcCount)
                for _ in 0..<arcCount {
                    guard let input = readInt32(), let output = readInt32(),
                          let weight = readFloat(),
                          let next = readInt32() else {
                        throw FSTError.invalid("FST truncated arc")
                    }
                    state.arcs.append(Arc(
                        input: input,
                        output: output,
                        weight: weight,
                        nextState: next
                    ))
                }
                parsed.append(state)
            }
            return TantorFST(startState: start, states: parsed)
        }
        // Const FST (OpenFst aligned v1 / unaligned v2): the header carries
        // the total arc count; version 1 pads each array to 16-byte
        // boundaries; states are 20-byte records {final, pos, narcs,
        // nieps, noeps} and the arcs live in one shared array indexed by
        // pos (verified against TP/postitn_hammer00.fst: 334 states /
        // 46631 arcs, pos/narcs fully consistent, file size exact).
        guard fstKind == "const" else {
            throw FSTError.invalid("unsupported FST kind \(fstKind)")
        }
        guard let totalArcs = readInt64(), totalArcs >= 0 else {
            throw FSTError.invalid("const FST missing arc count")
        }
        let aligned = version == 1
        func align16() {
            if aligned {
                offset = (offset + 15) / 16 * 16
            }
        }
        align16()
        var records: [(Float, Int, Int)] = []
        records.reserveCapacity(stateCount)
        for _ in 0..<stateCount {
            guard let finalWeight = readFloat(), let pos = readInt32(),
                  let narcs = readInt32(),
                  readInt32() != nil, readInt32() != nil,
                  pos >= 0, narcs >= 0 else {
                throw FSTError.invalid("const FST truncated state")
            }
            records.append((finalWeight, pos, narcs))
        }
        align16()
        var arcs: [Arc] = []
        arcs.reserveCapacity(totalArcs)
        for _ in 0..<totalArcs {
            guard let input = readInt32(), let output = readInt32(),
                  let weight = readFloat(),
                  let next = readInt32() else {
                throw FSTError.invalid("const FST truncated arc")
            }
            arcs.append(Arc(
                input: input,
                output: output,
                weight: weight,
                nextState: next
            ))
        }
        var parsed: [State] = []
        parsed.reserveCapacity(stateCount)
        for (finalWeight, pos, narcs) in records {
            guard pos + narcs <= arcs.count else {
                throw FSTError.invalid("const FST bad arc window")
            }
            var state = State()
            state.finalWeight = finalWeight
            state.arcs = Array(arcs[pos..<(pos + narcs)])
            parsed.append(state)
        }
        return TantorFST(startState: start, states: parsed)
    }

    func actions(from state: Int) -> [Arc] { states[state].arcs }
    func finalWeight(of state: Int) -> Float { states[state].finalWeight }

    /// Best-path composition with a linear byte input: returns the projected
    /// output bytes of the minimum-weight path, or nil if no path exists.
    func apply(to input: [UInt8]) -> [UInt8]? {
        struct Node: Hashable {
            let position: Int
            let state: Int
        }
        struct Entry {
            let cost: Float
            let node: Node
            let output: [UInt8]
        }
        let start = Node(position: 0, state: startState)
        var best: [Node: Float] = [start: 0]
        var previous: [Node: (Node, [UInt8])] = [:]
        var queue: [Entry] = [Entry(cost: 0, node: start, output: [])]
        while !queue.isEmpty {
            queue.sort { $0.cost < $1.cost }
            let entry = queue.removeFirst()
            guard entry.cost <= (best[entry.node] ?? .infinity) else {
                continue
            }
            guard entry.node.state >= 0,
                  entry.node.state < states.count else { continue }
            if entry.node.position == input.count {
                let final = states[entry.node.state].finalWeight
                if final < .infinity {
                    var bytes: [UInt8] = []
                    var node = entry.node
                    while let step = previous[node] {
                        bytes.insert(contentsOf: step.1, at: 0)
                        node = step.0
                    }
                    return bytes
                }
            }
            for arc in states[entry.node.state].arcs {
                var position = entry.node.position
                var outputBytes: [UInt8] = []
                if arc.input != 0 {
                    guard position < input.count,
                          Int(input[position]) == arc.input else {
                        continue
                    }
                    position += 1
                }
                if arc.output != 0 {
                    outputBytes.append(UInt8(truncatingIfNeeded: arc.output))
                }
                let next = Node(position: position, state: arc.nextState)
                let cost = entry.cost + arc.weight
                if cost < (best[next] ?? .infinity) {
                    best[next] = cost
                    previous[next] = (entry.node, outputBytes)
                    queue.append(Entry(cost: cost, node: next, output: []))
                }
            }
        }
        return nil
    }
}

/// Lazily-loaded action FSTs.  The asset records two action names that have no
/// file (`rewriteApplyDefault`, `spaceApplyDefault`); the runtime supplies those
/// from its built-in default token transforms, so they stay as identity actions
/// here.
final class TantorActionFSTBank {
    private let directory: URL
    private var cache: [String: TantorFST] = [:]
    private var missing: Set<String> = []

    init(directory: URL) {
        self.directory = directory
    }

    func fst(named name: String) -> TantorFST? {
        if let cached = cache[name] { return cached }
        if missing.contains(name) { return nil }
        let url = directory.appendingPathComponent(name)
        guard let fst = try? TantorFST.load(url: url) else {
            missing.insert(name)
            return nil
        }
        cache[name] = fst
        return fst
    }
}
