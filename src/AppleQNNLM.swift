import CoreML
import Foundation

// QNN neural language model used for first-pass scoring / rescoring.
// AppleQNNLM parses the asset word map (AppleWordMap) and runs the context
// (FOFE + MLP) and output (embedding-dot) programs; all weights and id tables
// come from the asset.  Behaviour mirrors the runtime's LM GetArc/context
// scoring (see NOTES.md for the captured GetArc evidence).
//
// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

private struct BinaryReader {
    let data: Data
    var offset: Int = 0

    mutating func uint32() throws -> UInt32 {
        guard offset + 4 <= data.count else {
            throw QNNLMError.invalidFormat("truncated uint32")
        }
        let value = data.withUnsafeBytes {
            $0.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
        }
        offset += 4
        return UInt32(littleEndian: value)
    }

    mutating func bytes(_ count: Int) throws -> Data {
        guard offset + count <= data.count else {
            throw QNNLMError.invalidFormat("truncated byte range")
        }
        defer { offset += count }
        return data.subdata(in: offset..<(offset + count))
    }
}

enum QNNLMError: Error, CustomStringConvertible {
    case invalidFormat(String)
    case symbolNotFound(String)

    var description: String {
        switch self {
        case .invalidFormat(let message):
            return "QNNLM invalid resource: \(message)"
        case .symbolNotFound(let symbol):
            return "QNNLM symbol not found: \(symbol)"
        }
    }
}

/// Lazily-built full symbol index: the eager [String: Int] build over the
/// 371k-symbol table cost ~0.1s of startup; production lookups are the
/// constant "</s>" (resolved eagerly during the parse) and rare fallbacks,
/// so the full index is only materialized on demand.
final class LazySymbolIDIndex {
    private var cache: [String: Int]?
    private let lock = NSLock()

    func id(_ name: String, symbols: [String]) -> Int? {
        lock.lock()
        let existing = cache
        lock.unlock()
        if let existing { return existing[name] }
        var built: [String: Int] = [:]
        built.reserveCapacity(symbols.count)
        for (index, symbol) in symbols.enumerated() {
            if built[symbol] == nil { built[symbol] = index }
        }
        lock.lock()
        cache = cache ?? built
        let result = cache
        lock.unlock()
        return result?[name]
    }
}

struct AppleWordMap {
    let symbolToWord: [UInt32]
    let wordToSymbol: [UInt32]
    let contextSize: Int
    // OOV arc bias: RecurrentNeuralDeterministicFst adds [this+0x20] to
    // -logp when NnlmDecoderWord reports word 1.  Runtime reads (lldb,
    // tools/RnnBiasProbe.py): zh 12.068968772888184, en_US
    // 13.372969627380371 — both equal Float32(ln(#symbolToWord entries
    // mapping to the word-1 sentinel)): zh ln(174376), en ln(642402).
    let oovBias: Float
    let symbols: [String]
    private let constantSymbolIDs: [String: Int]
    private let lazyIndex = LazySymbolIDIndex()
    let wordIDs: [String: Int]
    let segments: [String: Int]
    let maximumSegmentLength: Int

    /// Symbol-table index lookup.  The production hot paths query the
    /// constant entries only ("</s>" at the final-cost sites); anything
    /// else falls back to the lazily-built full index.
    func symbolID(_ name: String) -> Int? {
        if let id = constantSymbolIDs[name] { return id }
        return lazyIndex.id(name, symbols: symbols)
    }

    init(asset: URL) throws {
        let qnnRoot = asset.appendingPathComponent("qnnlm")
        let wordMapURL = qnnRoot.appendingPathComponent(
            "unified_iOS_fofeClassDependent.mil/"
                + "unified_functions.bnns.mil.wordmap"
        )
        let wordMap = try Data(contentsOf: wordMapURL)
        func find(_ marker: String) throws -> Int {
            guard let range = wordMap.range(of: Data(marker.utf8)) else {
                throw QNNLMError.invalidFormat("missing \(marker)")
            }
            return range.upperBound
        }
        func array(_ marker: String) throws -> [UInt32] {
            var reader = BinaryReader(
                data: wordMap,
                offset: try find(marker) + 2
            )
            let count = Int(try reader.uint32())
            guard count > 0, count < 4_000_000 else {
                throw QNNLMError.invalidFormat("invalid \(marker) count")
            }
            var result: [UInt32] = []
            result.reserveCapacity(count)
            for _ in 0..<count { result.append(try reader.uint32()) }
            return result
        }
        var contextReader = BinaryReader(
            data: wordMap,
            offset: try find("<ContextSize>") + 2
        )
        contextSize = Int(try contextReader.uint32())
        symbolToWord = try array("<SymbolToWord>")
        wordToSymbol = try array("<WordToSymbol>")
        oovBias = Float(
            log(Double(symbolToWord.filter { $0 == 1 }.count)))
        guard contextSize > 0,
              symbolToWord.count >= wordToSymbol.count else {
            throw QNNLMError.invalidFormat(
                "wordmap dimensions \(symbolToWord.count)/"
                    + "\(wordToSymbol.count), resource context=\(contextSize)"
            )
        }
        let symbolData = try Data(
            contentsOf: qnnRoot.appendingPathComponent("words.symmap")
        )
        guard symbolData.count >= 16,
              symbolData.prefix(12) == Data("QSR_SYM_V000".utf8) else {
            throw QNNLMError.invalidFormat("unsupported words.symmap")
        }
        var symbolReader = BinaryReader(data: symbolData, offset: 12)
        let symbolCount = Int(try symbolReader.uint32())
        guard symbolCount >= symbolToWord.count else {
            throw QNNLMError.invalidFormat(
                "words.symmap count \(symbolCount) < "
                    + "SymbolToWord count \(symbolToWord.count)"
            )
        }
        var offsets: [Int] = []
        offsets.reserveCapacity(symbolCount)
        for _ in 0..<symbolCount {
            offsets.append(Int(try symbolReader.uint32()))
        }
        let stringsStart = symbolReader.offset
        var mutableSymbols: [String] = []
        mutableSymbols.reserveCapacity(symbolCount)
        var constantIDs: [String: Int] = [:]
        for index in 0..<symbolCount {
            let start = stringsStart + offsets[index]
            let end = index + 1 < symbolCount
                ? stringsStart + offsets[index + 1]
                : symbolData.count
            guard start >= stringsStart, start <= end, end <= symbolData.count else {
                throw QNNLMError.invalidFormat("invalid symbol \(index)")
            }
            let raw = symbolData[start..<end]
            let nul = raw.firstIndex(of: 0) ?? raw.endIndex
            // Decode the NUL-terminated slice in place: String(decoding:)
            // avoids the per-symbol Data copy + Foundation bridging of
            // String(data:encoding:) (742k entries on en_US).
            let symbol = String(decoding: raw[..<nul], as: UTF8.self)
            mutableSymbols.append(symbol)
            if constantIDs[symbol] == nil,
               symbol == "</s>" || symbol == "<s>" {
                constantIDs[symbol] = index
            }
        }
        symbols = mutableSymbols
        constantSymbolIDs = constantIDs
        var mutableWordIDs: [String: Int] = [:]
        mutableWordIDs.reserveCapacity(wordToSymbol.count)
        for word in 1..<wordToSymbol.count {
            let symbol = Int(wordToSymbol[word])
            guard symbol < mutableSymbols.count else { continue }
            let text = mutableSymbols[symbol]
            if mutableWordIDs[text] == nil {
                mutableWordIDs[text] = word
            }
        }
        wordIDs = mutableWordIDs
        var mutableSegments: [String: Int] = [:]
        var maximumLength = 1
        for (text, word) in mutableWordIDs where word > 0 {
            guard !text.isEmpty else { continue }
            mutableSegments[text] = mutableSegments[text] ?? word
            maximumLength = max(maximumLength, text.count)
            if let slash = text.firstIndex(of: "\\") {
                let base = String(text[..<slash])
                if !base.isEmpty {
                    mutableSegments[base] = mutableSegments[base] ?? word
                    maximumLength = max(maximumLength, base.count)
                }
            }
        }
        segments = mutableSegments
        maximumSegmentLength = maximumLength
    }

    func wordID(symbol: String) -> Int? {
        guard let symbolID = symbolID(symbol),
              symbolID < symbolToWord.count else {
            return nil
        }
        let word = Int(symbolToWord[symbolID])
        guard word > 0, word < wordToSymbol.count,
              Int(wordToSymbol[word]) == symbolID else {
            return nil
        }
        return word
    }

    /// Direct symbol-index resolution (the symbol table has no duplicate
    /// strings — verified over all 374,376 entries — so the caller's own
    /// index equals the string's first index).  O(1), no index build.
    func wordID(symbolIndex: Int) -> Int? {
        guard symbolIndex >= 0, symbolIndex < symbolToWord.count else {
            return nil
        }
        let word = Int(symbolToWord[symbolIndex])
        guard word > 0, word < wordToSymbol.count,
              Int(wordToSymbol[word]) == symbolIndex else {
            return nil
        }
        return word
    }

    /// wordID(displaySymbol:) with the caller's symbol index available:
    /// identical resolution order, but the final symbol-table fallback is
    /// O(1) instead of building the lazy string index.
    func wordID(displaySymbol symbol: String, symbolIndex: Int) -> Int? {
        var normalized = symbol
        if normalized.hasPrefix("/") { normalized.removeFirst() }
        if normalized.hasSuffix("/") { normalized.removeLast() }
        if normalized.hasPrefix("▁") { normalized.removeFirst() }
        if normalized.hasSuffix("_B") || normalized.hasSuffix("_I") {
            normalized.removeLast(2)
        }
        if let slash = normalized.firstIndex(of: "\\") {
            normalized = String(normalized[..<slash])
        }
        if let plain = wordIDs[normalized] { return plain }
        if normalized.count >= 2 {
            let first = String(normalized.first!)
            if let word = wordIDs[first] { return word }
            let last = String(normalized.last!)
            if let word = wordIDs[last] { return word }
        }
        return wordID(symbolIndex: symbolIndex)
    }

    func wordID(displaySymbol symbol: String) -> Int? {
        var normalized = symbol
        if normalized.hasPrefix("/") { normalized.removeFirst() }
        if normalized.hasSuffix("/") { normalized.removeLast() }
        if normalized.hasPrefix("▁") { normalized.removeFirst() }
        if normalized.hasSuffix("_B") || normalized.hasSuffix("_I") {
            normalized.removeLast(2)
        }
        if let slash = normalized.firstIndex(of: "\\") {
            normalized = String(normalized[..<slash])
        }
        if let plain = wordIDs[normalized] { return plain }
        // Multi-character words whose exact string is outside the character
        // based LM vocabulary: the runtime's word for 身身/胜胜负负/善善恶恶 is
        // the leading character's word (captured msg_output units at the
        // first speech frames are 身/胜/善 …).
        if normalized.count >= 2 {
            let first = String(normalized.first!)
            if let word = wordIDs[first] { return word }
            let last = String(normalized.last!)
            if let word = wordIDs[last] { return word }
        }
        return wordID(symbol: symbol)
    }

    func displayText(word: Int) -> String? {
        guard word > 0, word < wordToSymbol.count else { return nil }
        let symbol = Int(wordToSymbol[word])
        guard symbol >= 0, symbol < symbols.count else { return nil }
        var text = symbols[symbol]
        if text.hasPrefix("/") { text.removeFirst() }
        if text.hasSuffix("/") { text.removeLast() }
        if text.hasPrefix("▁") { text.removeFirst() }
        if text.hasSuffix("_B") || text.hasSuffix("_I")
            || text.hasSuffix("_S") || text.hasSuffix("_E") {
            text.removeLast(2)
        }
        if let slash = text.firstIndex(of: "\\") {
            text = String(text[..<slash])
        }
        // Multi-word compound symbols render with spaces (en_US oracle:
        // New_York_City -> "New York City").  The BIES suffixes above are
        // stripped first; zh's verified suites never emit such symbols.
        if text.contains("_") {
            text = text.replacingOccurrences(of: "_", with: " ")
        }
        return text.isEmpty ? nil : text
    }

    func segment(_ text: String) -> [Int] {
        let characters = Array(text)
        var result: [Int] = []
        var position = 0
        while position < characters.count {
            let limit = min(
                maximumSegmentLength,
                characters.count - position
            )
            var matched = false
            if limit > 0 {
                for length in stride(from: limit, through: 1, by: -1) {
                    let candidate = String(
                        characters[position..<(position + length)]
                    )
                    if let word = segments[candidate], word > 0 {
                        result.append(word)
                        position += length
                        matched = true
                        break
                    }
                }
            }
            if !matched { position += 1 }
        }
        return result
    }
}

final class NSLockProtectedCache<Key: Hashable, Value> {
    private var storage: [Key: Value] = [:]
    private let lock = NSLock()

    func value(for key: Key, _ make: () throws -> Value) rethrows -> Value {
        lock.lock()
        defer { lock.unlock() }
        if let cached = storage[key] {
            return cached
        }
        let made = try make()
        storage[key] = made
        return made
    }
}

final class AppleQNNLM {
    let wordMap: AppleWordMap
    let contextSize: Int
    private let contextModel: MLModel?
    private let outputModel: MLModel?
    private let bnnsQNN: BNNSQNN?
    private let qnnPrintWord: Int? = appleASRCachedEnvironment[
        "APPLE_ASR_QNN_PRINT"].flatMap { Int($0) }
    private struct ScoreKey: Hashable {
        let context: Int64
        let word: Int
    }
    private var penultimateCache: [Int64: [Float]] = [:]
    private var scoreCache: [ScoreKey: Float] = [:]
    private var cacheOrder: [ScoreKey] = []
    private let cacheLimit: Int
    private(set) var scoreCalls = 0
    private(set) var scoreCacheHits = 0
    private(set) var contextCalls = 0
    private(set) var contextCacheHits = 0
    private(set) var modelScoreCalls = 0
    private(set) var modelContextCalls = 0

    init(
        asset: URL,
        models: URL,
        contextSize: Int = 3,
        cacheLimit: Int = 262_144
    ) throws {
        wordMap = try AppleQNNLM.sharedWordMap(for: asset)
        self.contextSize = contextSize
        // The BNNS QNN path reproduces the runtime bit for bit (verified
        // score-for-score); CoreML is only a fallback.  Skip loading the
        // two CoreML models when BNNS is active — loading them costs
        // ~0.3s per process and they are never touched on that path.
        // The compiled BNNS graph is cached per asset path: the pipeline
        // constructs two QNN LMs (first pass ctx-4 and rescore ctx-8) and
        // compiling the same MIL twice dominates model-load time.
        if appleASRCachedEnvironment["APPLE_QNN_COREML"] == nil,
           let compiled = try? AppleQNNLM.sharedBNNS(for: asset) {
            bnnsQNN = compiled
            contextModel = nil
            outputModel = nil
        } else {
            bnnsQNN = nil
            let configuration = MLModelConfiguration()
            configuration.computeUnits = .cpuOnly
            contextModel = try MLModel(
                contentsOf: models.appendingPathComponent(
                    "apple-qnn-context3.mlmodelc"
                ),
                configuration: configuration
            )
            outputModel = try MLModel(
                contentsOf: models.appendingPathComponent(
                    "apple-qnn-output.mlmodelc"
                ),
                configuration: configuration
            )
        }
        self.cacheLimit = cacheLimit
    }

    private static let sharedWordMapCache =
        NSLockProtectedCache<URL, AppleWordMap>()
    private static let sharedBNNSCache =
        NSLockProtectedCache<URL, BNNSQNN>()

    private static func sharedWordMap(for asset: URL) throws -> AppleWordMap {
        try sharedWordMapCache.value(for: asset) {
            try AppleWordMap(asset: asset)
        }
    }

    /// Public accessor so the pipeline shares the cached word map instead
    /// of re-parsing the 13 MB words.symmap for the realigner and decoder.
    static func sharedWordMapValue(for asset: URL) throws -> AppleWordMap {
        try sharedWordMap(for: asset)
    }

    private static func sharedBNNS(for asset: URL) throws -> BNNSQNN {
        try sharedBNNSCache.value(for: asset) {
            try BNNSQNN(
                milURL: asset.appendingPathComponent(
                    "qnnlm/unified_iOS_fofeClassDependent.mil/"
                        + "unified_functions.bnns.mil"
                )
            )
        }
    }

    /// Pre-compiles the shared BNNS QNN graph so the first AppleQNNLM
    /// construction (which only reads the cached graph) no longer serializes
    /// behind the word map parse.
    static func prewarmSharedBNNS(for asset: URL) throws -> BNNSQNN {
        try sharedBNNS(for: asset)
    }

    private func contextKey(_ context: [Int]) -> Int64 {
        // Collision-free hash: the previous (key << 21) packing silently
        // overflowed Int64 beyond three words, so contexts sharing their
        // last three words collided in the score cache and returned wrong
        // QNN values (measured on aishell_0039: 全面 scored 4.4805 for the
        // [2,7665,6942,5687,7041,622] context after the [2,183814,252,
        // 5687,7041,622] entry poisoned the key).
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for word in context {
            hash ^= UInt64(bitPattern: Int64(word))
            hash = hash &* 0x0000_0100_0000_01b3
        }
        return Int64(bitPattern: hash)
    }

    private func normalizedContext(_ context: [Int]) -> [Int] {
        // The runtime feeds QNNI_context as the exact history id sequence
        // (captured msg_context calls carry e.g. [2], [2,12533]; the MIL input
        // is DynamicShapedInput).  Zero-padding to contextSize produced a
        // different penultimate and a constant ~0.16 LM cost offset.
        Array(context.suffix(contextSize))
    }

    private func penultimate(_ context: [Int]) throws -> [Float] {
        let normalized = normalizedContext(context)
        let key = contextKey(normalized)
        contextCalls += 1
        if let cached = penultimateCache[key] {
            contextCacheHits += 1
            return cached
        }
        if let bnns = bnnsQNN {
            // The runtime feeds the QNN with the short context (captured
            // BNNSTensor shape [1]: the RNN state word, e.g. BOS=2).
            let values = context.map { Float($0) }
            let result = try bnns.penultimate(context: values)
            penultimateCache[key] = result
            return result
        }
        let input = try MLMultiArray(
            shape: [NSNumber(value: normalized.count)],
            dataType: .float32
        )
        let pointer = input.dataPointer.bindMemory(
            to: Float.self,
            capacity: normalized.count
        )
        for index in normalized.indices {
            pointer[index] = Float(normalized[index])
        }
        guard let contextModel else {
            throw QNNLMError.invalidFormat("QNN context model unavailable")
        }
        let prediction = try contextModel.prediction(
            from: MLDictionaryFeatureProvider(
                dictionary: ["QNNI_context": MLFeatureValue(multiArray: input)]
            )
        )
        modelContextCalls += 1
        guard let result = prediction.featureValue(
            for: "QNNO_penultimate"
        )?.multiArrayValue else {
            throw QNNLMError.invalidFormat("QNN context output missing")
        }
        let source = result.dataPointer.bindMemory(
            to: Float.self, capacity: 256)
        var values = [Float](repeating: 0, count: 256)
        for index in 0..<256 { values[index] = source[index] }
        penultimateCache[key] = values
        return values
    }

    func score(context: [Int], word: Int) throws -> Float {
        // Word 0 is the RNN's end-of-sentence unit (symbolToWord["</s>"]),
        // queried by the decoder's LM Final path.
        guard word >= 0 else { return 0 }
        let scoresDebug = qnnPrintWord
        if let want = scoresDebug, word == want {
            fputs("QNNSCORE word=\(word) ctx=\(context) "
                + "ctxSize=\(contextSize)\n", stderr)
        }
        let normalized = normalizedContext(context)
        let key = ScoreKey(context: contextKey(normalized), word: word)
        scoreCalls += 1
        if let cached = scoreCache[key] {
            scoreCacheHits += 1
            return cached
        }
        if let bnns = bnnsQNN {
            let pen = try penultimate(normalized)
            let score = try bnns.score(penultimate: pen, unit: Float(word))
            if let want = scoresDebug, word == want {
                fputs("QNNSCORE-B word=\(word) ctxSize=\(contextSize) "
                    + "ctx=\(context) score=\(score)\n", stderr)
            }
            scoreCache[key] = score
            cacheOrder.append(key)
            modelScoreCalls += 1
            return score
        }
        let unit = try MLMultiArray(
            shape: [1],
            dataType: .float32
        )
        unit.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] = Float(word)
        let penValues = try penultimate(normalized)
        let penArray = try MLMultiArray(shape: [1, 256], dataType: .float32)
        penArray.dataPointer.bindMemory(
            to: Float.self, capacity: 256
        ).update(from: penValues, count: 256)
        guard let outputModel else {
            throw QNNLMError.invalidFormat("QNN output model unavailable")
        }
        let prediction = try outputModel.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "QNNI_penultimate": MLFeatureValue(
                    multiArray: penArray
                ),
                "QNNI_unit": MLFeatureValue(multiArray: unit),
            ])
        )
        modelScoreCalls += 1
        guard let output = prediction.featureValue(
            for: "QNNO_score"
        )?.multiArrayValue else {
            throw QNNLMError.invalidFormat("QNN output missing")
        }
        let result = Float(truncating: output[0])
        scoreCache[key] = result
        cacheOrder.append(key)
        if cacheOrder.count > cacheLimit {
            let removeCount = cacheOrder.count - cacheLimit
            for oldKey in cacheOrder.prefix(removeCount) {
                scoreCache.removeValue(forKey: oldKey)
            }
            cacheOrder.removeFirst(removeCount)
        }
        return result
    }

    func score(displaySymbols: [String], words: [Int]) throws -> Float {
        var context: [Int] = []
        var total: Float = 0
        for (index, symbol) in displaySymbols.enumerated() {
            let word = index < words.count
                ? words[index]
                : (wordMap.wordID(displaySymbol: symbol) ?? 0)
            guard word > 0 else { continue }
            total += try score(context: context, word: word)
            context.append(word)
        }
        return total
    }
}
