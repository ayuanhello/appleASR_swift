import AVFAudio
import Accelerate
import CoreML
import CryptoKit
import Foundation

// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

// Native macOS implementation of the extracted MobileAsset speech pipeline.
// CoreML executes the VAD, Conformer and QNNLM functions.  The audio frontend,
// cache scheduling, CTC search and resource-driven text stages stay in Swift.

struct Options {
    var wav: URL
    var asset: URL
    var models: URL
    var mode = "ctc"
    var json = false
    var featuresOutput: URL?
    var pcmOutput: URL?
    var debugFbank = false
    var idsOutput: URL?
    var traceOutput: URL?
    var candidates = 5
    var lmWeight: Float?
    var beam: Float?
    var latticeBeam: Float?
    var topK = 12
    var tlgTraceOutput: URL?
    var computeUnits: MLComputeUnits = .cpuOnly
    var compiledModels: URL?
    var traceTopK: Int?
    var trailingSilence: Int?
    var recordCapMultiplier = 8
    var maxActive: Int?
    var maxFrames: Int?
    var lmOracle: URL?
    var logitsOutput: URL?
    var decodableOracle: URL?
    var amBackend = "coreml"
    var phoneDetCheck: URL?
    var phoneDetDump: URL?
}

func parseOptions() throws -> Options {
    let args = CommandLine.arguments
    guard args.count >= 2 else {
        fputs(
            "usage: AppleASR WAV [--asset-data DIR] [--coreml-models DIR] "
                + "[--mode ctc|quality] [--json] [--features-output FILE] "
                + "[--pcm-output FILE] [--debug-fbank] [--ids-output FILE] "
                + "[--trace-output FILE] [--candidates N] [--lm-weight F] "
                + "[--beam F] [--top-k N] [--tlg-trace FILE] "
                + "[--lattice-beam F] "
                + "[--max-frames N] "
                + "[--compute-units cpu|all] [--compiled-models DIR]\n",
            stderr
        )
        exit(2)
    }
    let root = URL(fileURLWithPath: args[0])
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    var result = Options(
        wav: URL(fileURLWithPath: args[1]),
        asset: root.appendingPathComponent(
            "models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData"
        ),
        models: root.appendingPathComponent(
            "models/CoreML-zh_CN/compiled"
        )
    )
    var index = 2
    while index < args.count {
        let key = args[index]
        func value() -> String {
            guard index + 1 < args.count else {
                fputs("missing value for \(key)\n", stderr)
                exit(2)
            }
            index += 1
            return args[index]
        }
        switch key {
        case "--asset-data":
            result.asset = URL(fileURLWithPath: value())
        case "--coreml-models":
            result.models = URL(fileURLWithPath: value())
        case "--mode":
            result.mode = value()
        case "--json":
            result.json = true
        case "--features-output":
            result.featuresOutput = URL(fileURLWithPath: value())
        case "--pcm-output":
            result.pcmOutput = URL(fileURLWithPath: value())
        case "--debug-fbank":
            result.debugFbank = true
        case "--ids-output":
            result.idsOutput = URL(fileURLWithPath: value())
        case "--trace-output":
            result.traceOutput = URL(fileURLWithPath: value())
        case "--candidates":
            result.candidates = Int(value()) ?? 5
        case "--lm-weight":
            result.lmWeight = Float(value())
        case "--beam":
            result.beam = Float(value())
        case "--lattice-beam":
            result.latticeBeam = Float(value())
        case "--top-k":
            result.topK = Int(value()) ?? 12
        case "--tlg-trace":
            result.tlgTraceOutput = URL(fileURLWithPath: value())
        case "--compute-units":
            switch value().lowercased() {
            case "cpu":
                result.computeUnits = .cpuOnly
            case "gpu":
                result.computeUnits = .cpuAndGPU
            case "ane":
                result.computeUnits = .cpuAndNeuralEngine
            case "all":
                result.computeUnits = .all
            default:
                fputs("expected --compute-units cpu|gpu|ane|all\n", stderr)
                exit(2)
            }
        case "--compiled-models":
            result.compiledModels = URL(fileURLWithPath: value())
        case "--trace-top-k":
            result.traceTopK = Int(value())
        case "--trailing-silence":
            result.trailingSilence = Int(value())
        case "--record-cap-multiplier":
            result.recordCapMultiplier = Int(value()) ?? 8
        case "--max-active":
            result.maxActive = Int(value())
        case "--max-frames":
            result.maxFrames = Int(value())
        case "--lm-oracle":
            result.lmOracle = URL(fileURLWithPath: value())
        case "--logits-output":
            result.logitsOutput = URL(fileURLWithPath: value())
        case "--am":
            result.amBackend = value().lowercased()
        case "--decodable-oracle":
            result.decodableOracle = URL(fileURLWithPath: value())
        case "--phone-det-check":
            result.phoneDetCheck = URL(fileURLWithPath: value())
        case "--phone-det-dump":
            result.phoneDetDump = URL(fileURLWithPath: value())
        default:
            fputs("unknown option: \(key)\n", stderr)
            exit(2)
        }
        index += 1
    }
    return result
}

func jsonFiniteValue(_ value: Any) -> Any {
    if let number = value as? Float {
        return number.isFinite ? number : String(describing: number)
    }
    if let number = value as? Double {
        return number.isFinite ? number : String(describing: number)
    }
    if let array = value as? [Any] {
        return array.map(jsonFiniteValue)
    }
    if let dictionary = value as? [String: Any] {
        return dictionary.mapValues(jsonFiniteValue)
    }
    return value
}

struct PCMAudio {
    let samples: [Int16]
    let sampleRate: Int
}

func readPCM(_ url: URL) throws -> PCMAudio {
    let bytes = [UInt8](try Data(contentsOf: url))
    func u16(_ offset: Int) -> Int {
        Int(bytes[offset]) | (Int(bytes[offset + 1]) << 8)
    }
    func u32(_ offset: Int) -> Int {
        Int(bytes[offset])
            | (Int(bytes[offset + 1]) << 8)
            | (Int(bytes[offset + 2]) << 16)
            | (Int(bytes[offset + 3]) << 24)
    }
    guard bytes.count >= 44,
          String(bytes: bytes[0..<4], encoding: .ascii) == "RIFF",
          String(bytes: bytes[8..<12], encoding: .ascii) == "WAVE" else {
        throw NSError(
            domain: "AppleASR",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "Invalid WAV header"]
        )
    }
    var position = 12
    var channels = 0
    var sampleRate = 0
    var bits = 0
    var pcmRange: Range<Int>?
    while position + 8 <= bytes.count {
        let name = String(bytes: bytes[position..<(position + 4)], encoding: .ascii) ?? ""
        let size = u32(position + 4)
        let start = position + 8
        guard size >= 0, start + size <= bytes.count else { break }
        if name == "fmt " && size >= 16 {
            let format = u16(start)
            channels = u16(start + 2)
            sampleRate = u32(start + 4)
            bits = u16(start + 14)
            guard format == 1 else {
                throw NSError(domain: "AppleASR", code: 2, userInfo: [
                    NSLocalizedDescriptionKey: "Expected PCM WAV"
                ])
            }
        } else if name == "data" {
            pcmRange = start..<(start + size)
        }
        position = start + size + (size & 1)
    }
    guard channels == 1, sampleRate == 16_000, bits == 16,
          let pcmRange, pcmRange.count >= 2 else {
        throw NSError(
            domain: "AppleASR",
            code: 3,
            userInfo: [NSLocalizedDescriptionKey: "Expected mono 16-bit 16 kHz PCM"]
        )
    }
    var samples = [Int16](repeating: 0, count: pcmRange.count / 2)
    for index in samples.indices {
        let offset = pcmRange.lowerBound + index * 2
        samples[index] = Int16(bitPattern: UInt16(u16(offset)))
    }
    return PCMAudio(samples: samples, sampleRate: sampleRate)
}

func mel(_ frequency: Double) -> Double {
    2595.0 * log10(1.0 + frequency / 700.0)
}

func fbank(_ pcm: PCMAudio, debug: Bool = false) -> [[Float]] {
    // Kaldi-faithful C frontend (src/kaldi_fbank.c): split-radix FFT,
    // povey window, double-accumulated DC removal and mel sums, dither with
    // the captured Park-Miller RNG.  Compiled with clang like the runtime's
    // Kaldi so its arithmetic matches bit for bit.
    let options = KaldiFbankOptions()
    let frontend = kaldi_fbank_create()
    kaldi_fbank_reset()
    let frameCount = pcm.samples.count < options.windowSize
        ? 0
        : (pcm.samples.count - options.windowSize) / options.shift + 1
    var result: [[Float]] = []
    result.reserveCapacity(frameCount)
    var buffer = [Float](repeating: 0, count: options.numBins)
    pcm.samples.withUnsafeBufferPointer { samples in
        for frame in 0..<frameCount {
            buffer.withUnsafeMutableBufferPointer { out in
                kaldi_fbank_frame(frontend, samples.baseAddress!,
                                  Int32(pcm.samples.count),
                                  Int32(frame * options.shift),
                                  out.baseAddress!)
            }
            result.append(buffer)
        }
    }
    if debug {
        if let first = result.first {
            fputs("fbank frames=\(result.count) bins=\(first.count) "
                  + "frame0=\(first.prefix(4))\n", stderr)
        }
    }
    return result
}

// Oracle LM transitions captured from the simulator's
// BackoffDeterministicOnDemandFst::GetArc (state, label) -> (weight, nextstate).
func loadLMForacle(_ url: URL) throws -> [Int64: (Float, Int)] {
    let text = try String(contentsOf: url, encoding: .utf8)
    var result: [Int64: (Float, Int)] = [:]
    for line in text.split(whereSeparator: \.isNewline) {
        guard let data = line.data(using: .utf8),
              let object = try JSONSerialization.jsonObject(with: data)
                as? [String: Any],
              let state = object["state"] as? Int,
              let label = object["label"] as? Int,
              let nextstate = object["nextstate"] as? Int,
              let weight = object["weight"] as? Int,
              (object["ok"] as? Int ?? 0) != 0 else {
            continue
        }
        let bits = UInt32(truncatingIfNeeded: weight)
        let value = Float(bitPattern: bits)
        // The captured x1 register holds a packed compose state; the Backoff
        // component receives only w1 (low 32 bits) as its state argument.
        let stateValue = state & 0xFFFF_FFFF
        let key = (Int64(stateValue) << 32)
            | Int64(UInt32(truncatingIfNeeded: label))
        if result[key] == nil {
            result[key] = (value, nextstate)
        }
    }
    return result
}

func loadDecodableOracle(_ url: URL) throws -> [[Float]] {
    var frames: [Int: [Float]] = [:]
    let text = try String(contentsOf: url, encoding: .utf8)
    for line in text.split(whereSeparator: \.isNewline) {
        guard let data = line.data(using: .utf8),
              let object = try JSONSerialization.jsonObject(with: data)
                as? [String: Any],
              let frame = object["frame"] as? Int, frame >= 0,
              let encoded = object["scores"] as? String,
              let payload = Data(base64Encoded: encoded),
              payload.count % 4 == 0 else { continue }
        let values = payload.withUnsafeBytes { buffer in
            Array(buffer.bindMemory(to: Float.self))
        }
        if frames[frame] == nil { frames[frame] = values }
    }
    let maximum = frames.keys.max() ?? -1
    guard maximum >= 0 else { return [] }
    return (0...maximum).map { frames[$0] ?? [] }
}

func readUnitSymbols(_ url: URL) throws -> [String] {
    let lines = try readLines(url)
    var indexed: [Int: String] = [:]
    for line in lines {
        let fields = line.split(
            maxSplits: 1,
            omittingEmptySubsequences: true,
            whereSeparator: \.isWhitespace
        )
        guard fields.count == 2 else {
            continue
        }
        // MobileAsset units.txt is "SYMBOL ID".  Accept the inverse order too
        // so the loader follows the file rather than assuming a fixed layout.
        if let index = Int(fields[1]) {
            indexed[index] = String(fields[0])
        } else if let index = Int(fields[0]) {
            indexed[index] = String(fields[1])
        }
    }
    guard let maximum = indexed.keys.max(), maximum >= 0 else {
        throw NSError(domain: "AppleASR", code: 6, userInfo: [
            NSLocalizedDescriptionKey: "units.txt has no indexed symbols"
        ])
    }
    return (0...maximum).map { indexed[$0] ?? "" }
}

func multiArray(_ values: [Float], _ shape: [Int], _ dtype: MLMultiArrayDataType) throws -> MLMultiArray {
    let array = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: dtype)
    let pointer = array.dataPointer.bindMemory(to: Float.self, capacity: values.count)
    for index in values.indices { pointer[index] = values[index] }
    return array
}

func zeroArray(_ shape: [Int], _ fill: Float = 0) throws -> MLMultiArray {
    let array = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float32)
    let pointer = array.dataPointer.bindMemory(to: Float.self, capacity: array.count)
    for index in 0..<array.count { pointer[index] = fill }
    return array
}

final class NativeModels {
    let vad: MLModel
    // Loaded only for non-BNNS AM backends: the BNNS path never runs the
    // CoreML encoder, and its load costs ~0.1s of process startup.
    let encoder: MLModel?
    let milEncoder: MILProgram?
    let bnnsAM: BNNSAcousticModel?
    var milStates: [String: MILTensor] = [:]
    /// Fine-grained encode diagnostics (encode_vad / encode_am seconds).
    var encodeTiming: [String: Double] = [:]
    /// Deferred VAD join state (encodeWithTrace(deferVadJoin: true)): the
    /// background VAD chain's results are collected on the first
    /// joinVadScores() call, keeping the VAD off the encode critical path.
    private final class VadShared {
        let lock = NSLock()
        var scores: [[Float]] = []
        var error: (any Error)?
    }
    private var pendingVad: (
        group: DispatchGroup, shared: VadShared
    )?
    private var pendingVadStartedAt: Double = 0
    private var joinedVadScores: [[Float]]?

    func joinVadScores() throws -> [[Float]] {
        if let joinedVadScores { return joinedVadScores }
        guard let pending = pendingVad else { return [] }
        pending.group.wait()
        pending.shared.lock.lock()
        let scores = pending.shared.scores
        let error = pending.shared.error
        pending.shared.lock.unlock()
        encodeTiming["encode_vad"] =
            ProcessInfo.processInfo.systemUptime - pendingVadStartedAt
        if let error { throw error }
        joinedVadScores = scores
        if appleASRCachedEnvironment["APPLE_ASR_VAD_DUMP"] != nil {
            for chunkVad in scores {
                fputs("VADC "
                    + chunkVad.map { String(format: "%.6f", $0) }
                        .joined(separator: ",") + "\n", stderr)
            }
        }
        return scores
    }
    let silence: [Float]
    let trailingSilenceFrames: Int
    var vadStates: [String: MLMultiArray]
    var encoderStates: [String: MLMultiArray]

    init(
        root: URL,
        asset: URL,
        computeUnits: MLComputeUnits = .cpuOnly,
        trailingSilenceFrames: Int = 20,
        amBackend: String = "coreml"
    ) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        func load(_ name: String) throws -> MLModel {
            let compiled = root.appendingPathComponent("\(name).mlmodelc")
            if FileManager.default.fileExists(atPath: compiled.path) {
                return try MLModel(
                    contentsOf: compiled, configuration: configuration
                )
            }
            let package = root.appendingPathComponent("\(name).mlpackage")
            let modelURL = try MLModel.compileModel(at: package)
            return try MLModel(
                contentsOf: modelURL, configuration: configuration
            )
        }
        // The VAD (CoreML) and the AM (BNNS graph compile) are independent
        // files; load them concurrently so models_load is the max of the
        // two instead of their sum.
        let loadLock = NSLock()
        var firstLoadError: Error?
        func captureLoadError(_ error: Error) {
            loadLock.lock()
            defer { loadLock.unlock() }
            if firstLoadError == nil { firstLoadError = error }
        }
        var loadedVad: MLModel?
        var loadedEncoder: MLModel?
        var loadedAM: BNNSAcousticModel?
        let loadGroup = DispatchGroup()
        loadGroup.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            defer { loadGroup.leave() }
            do { loadedVad = try load("apple-vad") }
            catch { captureLoadError(error) }
            guard amBackend != "bnns" else { return }
            do { loadedEncoder = try load("apple-encoder") }
            catch { captureLoadError(error) }
        }
        if amBackend == "bnns" {
            loadGroup.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { loadGroup.leave() }
                do {
                    loadedAM = try BNNSAcousticModel(
                        milURL: asset.appendingPathComponent(
                            "AM-Conformer/espresso/encoder/model.mil"
                        )
                    )
                } catch { captureLoadError(error) }
            }
        }
        loadGroup.wait()
        if let firstLoadError { throw firstLoadError }
        guard let vad = loadedVad else {
            throw NSError(domain: "AppleASR", code: 6, userInfo: [
                NSLocalizedDescriptionKey: "apple-vad model missing"
            ])
        }
        self.vad = vad
        encoder = loadedEncoder
        bnnsAM = loadedAM
        if amBackend == "mil" {
            milEncoder = try MILProgram(
                url: asset.appendingPathComponent(
                    "AM-Conformer/espresso/encoder/model.mil"
                )
            )
        } else {
            milEncoder = nil
        }
        self.trailingSilenceFrames = trailingSilenceFrames
        let silenceText = try String(
            contentsOf: asset.appendingPathComponent(
                "AM-Conformer/silence-fbank.txt"
            ),
            encoding: .utf8
        ).trimmingCharacters(in: CharacterSet(charactersIn: "[] \n"))
        silence = silenceText.split(whereSeparator: \.isWhitespace).map {
            Float($0) ?? 0
        }
        guard silence.count == 80 else {
            throw NSError(domain: "AppleASR", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "silence-fbank.txt must have 80 values"
            ])
        }
        vadStates = [:]
        encoderStates = [:]
        let vadShapes: [String: [Int]] = [
            "input_cache_0": [1, 80, 1, 2],
            "input_cache_1": [1, 256, 1, 10],
            "input_cache_2": [1, 128, 1, 10],
            "input_cache_3": [1, 128, 1, 10],
            "input_cache_4": [1, 128, 1, 10],
        ]
        for (name, shape) in vadShapes { vadStates[name] = try zeroArray(shape) }
        let encoderShapes: [String: [Int]] = [
            "ph_att_key_cache_in": [2, 128, 8, 64],
            "ph_att_value_cache_in": [2, 64, 8, 128],
            "ph_cnn_cache_in": [2, 512, 1, 7],
            "ph_masks_in": [1, 1, 128],
            "ph_offset_in": [128],
            "wp_att_key_cache_in": [2, 128, 8, 64],
            "wp_att_value_cache_in": [12, 64, 8, 128],
            "wp_cnn_cache_in": [12, 512, 1, 7],
            "wp_ctx_emb": [1, 1000, 64],
            "wp_ctx_emb_mask": [1, 1, 1000],
            "wp_masks_in": [1, 1, 128],
            "wp_offset_in": [128],
        ]
        for (name, shape) in encoderShapes { encoderStates[name] = try zeroArray(shape) }
        for name in ["ph_masks_in", "wp_masks_in", "wp_ctx_emb_mask"] {
            encoderStates[name] = try zeroArray(encoderShapes[name]!, 1)
        }
    }

    func reset() throws {
        let vadShapes: [String: [Int]] = [
            "input_cache_0": [1, 80, 1, 2],
            "input_cache_1": [1, 256, 1, 10],
            "input_cache_2": [1, 128, 1, 10],
            "input_cache_3": [1, 128, 1, 10],
            "input_cache_4": [1, 128, 1, 10],
        ]
        for (name, shape) in vadShapes { vadStates[name] = try zeroArray(shape) }
        let encoderShapes: [String: [Int]] = [
            "ph_att_key_cache_in": [2, 128, 8, 64],
            "ph_att_value_cache_in": [2, 64, 8, 128],
            "ph_cnn_cache_in": [2, 512, 1, 7],
            "ph_masks_in": [1, 1, 128],
            "ph_offset_in": [128],
            "wp_att_key_cache_in": [2, 128, 8, 64],
            "wp_att_value_cache_in": [12, 64, 8, 128],
            "wp_cnn_cache_in": [12, 512, 1, 7],
            "wp_ctx_emb": [1, 1000, 64],
            "wp_ctx_emb_mask": [1, 1, 1000],
            "wp_masks_in": [1, 1, 128],
            "wp_offset_in": [128],
        ]
        for (name, shape) in encoderShapes { encoderStates[name] = try zeroArray(shape) }
        for name in ["ph_masks_in", "wp_masks_in", "wp_ctx_emb_mask"] {
            encoderStates[name] = try zeroArray(encoderShapes[name]!, 1)
        }
    }

    func runMILChunk(_ featValues: [Float]) throws -> [String: MILTensor] {
        guard let program = milEncoder else { return [:] }
        let engine = MILEngine(program: program)
        for input in program.inputs {
            var data: [Float]
            if input.name == "feat" {
                data = featValues
            } else if let state = milStates[input.name] {
                data = state.data
            } else if input.name.contains("mask") {
                data = [Float](repeating: 1,
                               count: input.shape.reduce(1, *))
            } else {
                data = [Float](repeating: 0,
                               count: input.shape.reduce(1, *))
            }
            engine.setInput(input.name, MILTensor(dtype: input.dtype,
                                                  shape: input.shape,
                                                  data: data))
        }
        let outputs = try engine.run()
        for input in program.inputs where input.name.hasSuffix("_in") {
            let base = String(input.name.dropLast(3))
            if let value = outputs[base + "_out"] {
                milStates[input.name] = value
            }
        }
        return outputs
    }

    struct EncodeTrace {
        let logits: [[Float]]
        let phoneLogits: [[Float]]
        let chunkStarts: [Int]
        let vadScores: [[Float]]
        let chunkTokenIds: [[Int]]
        let chunkTokenScores: [[Float]]
    }

    func encode(_ features: [[Float]]) throws -> [[Float]] {
        try encodeWithTrace(features).logits
    }

    func encodeWithTrace(
        _ features: [[Float]], deferVadJoin: Bool = false
    ) throws -> EncodeTrace {
        var padded = features
        for _ in 0..<max(0, trailingSilenceFrames) {
            padded.append(silence)
        }
        // The runtime's decodable row counts are formulas on the padded
        // length: wordpiece N = floor((padded-6)/6)+1, phone R =
        // floor((padded-6)/3)+1 (captured: 0039 decodes 125 frames = the
        // ①-output tid sums; 0164 = 90; realign rows 250/180).  The
        // streaming AM only emits 4/8 rows per 24-frame window, so the
        // wrapper extends the silence padding and issues one extra flush
        // window whose tail is silence; rows past the formula are dropped
        // (verified on 0039: with the padding extended to 38 frames the
        // local tail acoustics match the runtime's raw-lattice tail arcs
        // frame by frame, including the flush-window rows 123-124).
        let baseCount = padded.count
        let decodeRows = max(0, (baseCount - 6) / 6 + 1)
        let realignRows = max(0, (baseCount - 6) / 3 + 1)
        let neededChunks = max((decodeRows + 3) / 4, (realignRows + 7) / 8)
        if neededChunks > 0 {
            let minPadded = 29 + 24 * (neededChunks - 1)
            if padded.count < minPadded {
                for _ in padded.count..<minPadded {
                    padded.append(silence)
                }
            }
        }
        var output: [[Float]] = []
        var phoneOutput: [[Float]] = []
        var vadScores: [[Float]] = []
        var chunkTokenIds: [[Int]] = []
        var chunkTokenScores: [[Float]] = []
        let starts = Array(stride(from: 0, to: max(1, padded.count - 29 + 1), by: 24))
        // The runtime's wrapper only issues full 29-frame windows at the
        // 24-frame stride; there is no extra final partial chunk.
        if appleASRCachedEnvironment["APPLE_ASR_VAD_DUMP"] != nil {
            fputs("VAD frames=\(padded.count) starts=\(starts)\n", stderr)
        }

        var chunkFeatures: [[Float]] = []
        chunkFeatures.reserveCapacity(starts.count)
        for start in starts {
            let end = start + 29
            var values: [Float] = []
            values.reserveCapacity(29 * 80)
            for row in padded[start..<end] { values.append(contentsOf: row) }
            chunkFeatures.append(values)
        }
        // The VAD (CoreML) and the AM (BNNS/MIL/CoreML) are independent
        // streaming chains over the same chunks; run them concurrently —
        // each chain stays sequential internally, so the call sequences
        // and numerics are unchanged; the wall time drops by the smaller
        // chain (the VAD).
        let vadStartedAt = ProcessInfo.processInfo.systemUptime
        let vadShared = VadShared()
        let vadGroup = DispatchGroup()
        vadGroup.enter()
        DispatchQueue(label: "applevad", qos: .userInitiated).async {
            [self] in
            defer { vadGroup.leave() }
            var localStates = vadStates
            var localScores: [[Float]] = []
            localScores.reserveCapacity(chunkFeatures.count)
            do {
                for values in chunkFeatures {
                    var vadInputs: [String: MLFeatureValue] =
                        localStates.mapValues(MLFeatureValue.init(multiArray:))
                    vadInputs["input"] = MLFeatureValue(
                        multiArray: try multiArray(
                            values, [1, 29, 80, 1], .float32)
                    )
                    let vadPrediction = try vad.prediction(
                        from: MLDictionaryFeatureProvider(dictionary: vadInputs)
                    )
                    var chunkVad = [Float](repeating: 0, count: 29)
                    if let vadOutput = vadPrediction.featureValue(
                        for: "output")?.multiArrayValue {
                        for index in 0..<min(29, vadOutput.count) {
                            chunkVad[index] = Float(truncating: vadOutput[index])
                        }
                    }
                    localScores.append(chunkVad)
                    for index in 0..<5 {
                        if let value = vadPrediction.featureValue(
                            for: "output_cache_\(index)"
                        )?.multiArrayValue {
                            localStates["input_cache_\(index)"] = value
                        }
                    }
                }
            } catch {
                vadShared.lock.lock()
                vadShared.error = error
                vadShared.lock.unlock()
                return
            }
            vadShared.lock.lock()
            vadStates = localStates
            vadShared.scores = localScores
            vadShared.lock.unlock()
        }
        let amStartedAt = ProcessInfo.processInfo.systemUptime
        for values in chunkFeatures {
            if let bnnsAM {
                let rows = try bnnsAM.run(
                    feat: values, wordpieceLimit: decodeRows,
                    phoneLimit: realignRows)
                phoneOutput.append(contentsOf: bnnsAM.lastPhoneRows)
                var chunkIds: [Int] = []
                var chunkScores: [Float] = []
                for rowValues in rows {
                    output.append(rowValues)
                    var best = 0
                    var bestScore = rowValues[0] * 2 - 8
                    for index in 1..<rowValues.count {
                        let score = rowValues[index] * 2
                        if score > bestScore {
                            best = index
                            bestScore = score
                        }
                    }
                    chunkIds.append(best)
                    chunkScores.append(bestScore)
                }
                chunkTokenIds.append(chunkIds)
                chunkTokenScores.append(chunkScores)
                continue
            }
            if milEncoder != nil {
                let outputs = try runMILChunk(values)
                guard let wordpiece = outputs["wordpiece_act"],
                      wordpiece.shape.count == 3 else {
                    throw NSError(domain: "AppleASR", code: 6,
                                  userInfo: [NSLocalizedDescriptionKey:
                                    "MIL wordpiece_act missing"])
                }
                let rows = wordpiece.shape[1]
                let columns = wordpiece.shape[2]
                var chunkIds: [Int] = []
                var chunkScores: [Float] = []
                for row in 0..<rows {
                    let rowValues = Array(wordpiece.data[row * columns
                        ..< (row + 1) * columns])
                    output.append(rowValues)
                    var best = 0
                    var bestScore = rowValues[0] * 2 - 8
                    for index in 1..<rowValues.count {
                        let score = rowValues[index] * 2
                        if score > bestScore {
                            best = index
                            bestScore = score
                        }
                    }
                    chunkIds.append(best)
                    chunkScores.append(bestScore)
                }
                chunkTokenIds.append(chunkIds)
                chunkTokenScores.append(chunkScores)
                continue
            }
            let feat = try multiArray(values, [1, 29, 80], .float32)
            guard let encoder else {
                throw NSError(domain: "AppleASR", code: 7, userInfo: [
                    NSLocalizedDescriptionKey:
                        "CoreML encoder required for non-BNNS AM backends"
                ])
            }
            var inputs: [String: MLFeatureValue] = encoderStates.mapValues(MLFeatureValue.init(multiArray:))
            inputs["feat"] = MLFeatureValue(multiArray: feat)
            let prediction = try encoder.prediction(
                from: MLDictionaryFeatureProvider(dictionary: inputs)
            )
            guard let wordpiece = prediction.featureValue(for: "wordpiece_act")?.multiArrayValue,
                  let phoneArray = prediction.featureValue(for: "phone_act")?.multiArrayValue,
                  wordpiece.shape.count == 3 else {
                throw NSError(domain: "AppleASR", code: 4, userInfo: [NSLocalizedDescriptionKey: "encoder outputs missing"])
            }
            if phoneArray.shape.count == 3 {
                for row in 0..<phoneArray.shape[1].intValue {
                    var phoneRow: [Float] = []
                    for column in 0..<phoneArray.shape[2].intValue {
                        let indices = [NSNumber(value: 0), NSNumber(value: row), NSNumber(value: column)]
                        phoneRow.append(Float(truncating: phoneArray[indices]))
                    }
                    phoneOutput.append(phoneRow)
                }
            }
            let rows = wordpiece.shape[1].intValue
            var chunkIds: [Int] = []
            var chunkScores: [Float] = []
            for row in 0..<rows {
                var rowValues: [Float] = []
                for column in 0..<wordpiece.shape[2].intValue {
                    let indices = [NSNumber(value: 0), NSNumber(value: row), NSNumber(value: column)]
                    rowValues.append(Float(truncating: wordpiece[indices]))
                }
                output.append(rowValues)
                var best = 0
                var bestScore = rowValues[0] * 2 - 8
                for index in 1..<rowValues.count {
                    let score = rowValues[index] * 2
                    if score > bestScore {
                        best = index
                        bestScore = score
                    }
                }
                chunkIds.append(best)
                chunkScores.append(bestScore)
            }
            chunkTokenIds.append(chunkIds)
            chunkTokenScores.append(chunkScores)
            for name in [
                "wp_att_key_cache", "wp_att_value_cache", "wp_cnn_cache",
                "wp_masks", "wp_offset", "ph_att_key_cache",
                "ph_att_value_cache", "ph_cnn_cache", "ph_masks", "ph_offset",
            ] {
                if let value = prediction.featureValue(for: "\(name)_out")?.multiArrayValue {
                    encoderStates["\(name)_in"] = value
                }
            }
        }
        let amFinishedAt = ProcessInfo.processInfo.systemUptime
        encodeTiming["encode_am"] = amFinishedAt - amStartedAt
        if deferVadJoin {
            // Keep the VAD chain off the encode critical path: the caller
            // collects it via joinVadScores() (the segmentation gate only
            // reads posteriors at potential fire points, by which time the
            // background chain has long finished).
            pendingVadStartedAt = vadStartedAt
            pendingVad = (group: vadGroup, shared: vadShared)
            vadScores = []
        } else {
            vadGroup.wait()
            let vadFinishedAt = ProcessInfo.processInfo.systemUptime
            encodeTiming["encode_vad"] = vadFinishedAt - vadStartedAt
            vadShared.lock.lock()
            let scores = vadShared.scores
            let error = vadShared.error
            vadShared.lock.unlock()
            if let error { throw error }
            vadScores = scores
            if appleASRCachedEnvironment["APPLE_ASR_VAD_DUMP"] != nil {
                for (index, chunkVad) in vadScores.enumerated() {
                    fputs("VADC start=\(starts[index]) "
                        + chunkVad.map { String(format: "%.6f", $0) }
                            .joined(separator: ",") + "\n", stderr)
                }
            }
        }
        // The wrapper exposes exactly the formula's rows: N wordpiece rows
        // and R phone rows, dropping whatever the flush window produced
        // beyond that (captured 0039: 128 produced -> 125 decoded; the
        // runtime's raw-lattice tail arcs match the local rows 123-124).
        var decoded = output
        if decoded.count > decodeRows {
            decoded.removeLast(decoded.count - decodeRows)
        }
        var decodedPhone = phoneOutput
        if decodedPhone.count > realignRows {
            decodedPhone.removeLast(decodedPhone.count - realignRows)
        }
        return EncodeTrace(
            logits: decoded,
            phoneLogits: decodedPhone,
            chunkStarts: starts,
            vadScores: vadScores,
            chunkTokenIds: chunkTokenIds,
            chunkTokenScores: chunkTokenScores
        )
    }
}

func displayUnit(_ unit: String) -> String? {
    var value = unit
    if value.hasPrefix("▁") { value.removeFirst() }
    for suffix in ["_B", "_I", "_E", "_S"] where value.hasSuffix(suffix) {
        value.removeLast(2)
        break
    }
    if let slash = value.firstIndex(of: "\\") { value = String(value[..<slash]) }
    if ["<blank>", "<pad>", "<s>", "</s>", "<unk>", ""].contains(value) {
        return nil
    }
    return value
}

func ctcText(
    _ logits: [[Float]],
    units: [String],
    blankBias: Float = 8
) -> String {
    var pieces: [String] = []
    var previous = -1
    for row in logits {
        guard !row.isEmpty else { continue }
        var best = 0
        // The encoder activation is calibrated in the same way as the
        // simulator: AM scale 2 followed by an 8-logit blank bias.
        let blank = row[0] * 2 - blankBias
        var bestScore = blank
        for index in 1..<row.count where row[index] * 2 > bestScore {
            best = index
            bestScore = row[index] * 2
        }
        if best == 0 || best == previous { previous = best; continue }
        if let piece = displayUnit(units[best]) { pieces.append(piece) }
        previous = best
    }
    return pieces.joined()
}

@main
struct AppleASR {
    static func main() throws {
        let options = try parseOptions()
        // Determinize self-test: replay tools/phone_det.py on a captured
        // raw lattice (CUTOFF_RAWLAT) without touching audio or models.
        if let checkPath = options.phoneDetCheck {
            try runPhoneDetSelfTest(
                input: checkPath, output: options.phoneDetDump)
            return
        }
        // Parallel asset initialization: the word map, fusion realigner
        // (13 MB lexicon.map), decoder FSTs and the first-pass QNN LM are
        // pure file parses independent of the audio path, so they overlap
        // models_load + encode instead of serializing after them
        // (~1.5s of the previous critical path).  APPLE_ASR_SERIAL_INIT=1
        // restores the sequential order for A/B comparison.
        final class ParallelInitState {
            var wordMap: AppleWordMap?
            var realigner: AppleFusionRealigner?
            var lm: AppleQNNLM?
            var configured: AppleDecoderConfig?
            var graph: QuantizedFST?
            var lmGraphs: [QuantizedFST]?
            var transitionUnits: [Int?]?
            var tokens: [String]?
            var units: [String]?
            var tantor: TantorITN?
            var punctuator: TantorPunctuator?
            var postITNHammers: [TantorFST] = []
            var decoder: TLGDecoder?
            private let lock = NSLock()
            private var firstError: Error?
            func capture(_ error: Error) {
                lock.lock()
                defer { lock.unlock() }
                if firstError == nil { firstError = error }
            }
            func thrownError() throws {
                lock.lock()
                defer { lock.unlock() }
                if let firstError { throw firstError }
            }
        }
        let initState = ParallelInitState()
        let initGroup = DispatchGroup()
        // decoderReady: wordmap + config + FST assets + first-pass LM +
        // decoder construction — everything the first decode pass needs.
        let decoderReady = DispatchGroup()
        // lateAssets: realigner (13 MB lexicon) + ITN normalizer — only
        // needed at the rescore/ITN stages, so the decode must NOT wait
        // for them.
        let lateAssets = DispatchGroup()
        let wordMapGroup = DispatchGroup()
        let configGroup = DispatchGroup()
        let assetsGroup = DispatchGroup()
        let lmGroup = DispatchGroup()
        func launchInitTask(
            _ group: DispatchGroup? = nil, _ body: @escaping () throws -> Void
        ) {
            if let group { group.enter() }
            initGroup.enter()
            // userInitiated keeps the parses on performance cores (utility
            // QoS pins to efficiency cores on Apple Silicon and stretches
            // the 0.1s lexicon index pass to ~1s).  The bg work is now
            // small enough (lazy lexicon + lazy display cache) not to
            // disturb the BNNS encode.
            DispatchQueue.global(qos: .userInitiated).async {
                defer {
                    initGroup.leave()
                    if let group { group.leave() }
                }
                do { try body() } catch { initState.capture(error) }
            }
        }
        /// Task whose completion the first decode pass waits on.
        func launchDecoderReadyTask(
            _ group: DispatchGroup? = nil,
            _ body: @escaping () throws -> Void
        ) {
            decoderReady.enter()
            launchInitTask(group) {
                defer { decoderReady.leave() }
                try body()
            }
        }
        /// Task the decode does NOT wait on (joined before rescore/ITN).
        func launchLateAssetTask(
            _ body: @escaping () throws -> Void
        ) {
            lateAssets.enter()
            launchInitTask {
                defer { lateAssets.leave() }
                try body()
            }
        }
        let serialInit = appleASRCachedEnvironment[
            "APPLE_ASR_SERIAL_INIT"] == "1"
        /// Per-task init timings (seconds), merged into phase_timing.
        var initTaskTimings: [String: Double] = [:]
        let initTimingsLock = NSLock()
        func timedInitTask(
            _ name: String,
            _ body: () throws -> Void
        ) rethrows {
            let startedAt = ProcessInfo.processInfo.systemUptime
            defer {
                initTimingsLock.lock()
                initTaskTimings[name, default: 0] +=
                    ProcessInfo.processInfo.systemUptime - startedAt
                initTimingsLock.unlock()
            }
            try body()
        }
        func namedDecoderReadyTask(
            _ name: String, _ body: @escaping () throws -> Void
        ) {
            launchDecoderReadyTask { try timedInitTask(name, body) }
        }
        if !serialInit {
            // The QNN BNNS graph compile is independent of the word map;
            // warming it at t=0 lets it run beside the wordmap parse
            // instead of chaining after it.
            namedDecoderReadyTask("init_qnn_prewarm") {
                _ = try? AppleQNNLM.prewarmSharedBNNS(for: options.asset)
            }
            launchDecoderReadyTask(wordMapGroup) {
                try timedInitTask("init_wordmap") {
                    initState.wordMap = try AppleQNNLM.sharedWordMapValue(
                        for: options.asset)
                }
            }
            launchDecoderReadyTask(configGroup) {
                try timedInitTask("init_config") {
                    initState.configured = try AppleDecoderConfig.dictation(
                        asset: options.asset)
                }
            }
            launchDecoderReadyTask(assetsGroup) {
                try timedInitTask("init_fsts") {
                configGroup.wait()
                try initState.thrownError()
                initState.graph = try QuantizedFST(
                    url: options.asset.appendingPathComponent(
                        "graph/production/"
                            + "TLG.squeezed_quantized_transducer.fst"
                    ))
                let configuredBigG = initState.configured?.bigGFiles ?? []
                let bigGFiles: [String]
                if !configuredBigG.isEmpty {
                    // en_US: [Gneg] + the config's big-G lanes; the mix-mode
                    // decoder interpolates them with the main lane.
                    bigGFiles = [
                        "graph/production/Gneg.squeezed_quantized_acceptor.fst",
                    ] + configuredBigG
                } else if appleASRCachedEnvironment["APPLE_ASR_BIGG_FILES"]
                    == "stage" {
                    bigGFiles = [
                        "graph/production/ngasr_enum-bigG.squeezed_quantized_acceptor.fst",
                        "graph/production/1shot_datapatch-bigG.squeezed_quantized_acceptor.fst",
                    ]
                } else {
                    bigGFiles = [
                        "graph/production/Gneg.squeezed_quantized_acceptor.fst",
                        "graph/production/Gneg.squeezed_quantized_acceptor.fst",
                    ]
                }
                // The calibrated default loads the SAME Gneg twice; share
                // one instance (QuantizedFST is read-only/deterministic, so
                // the shared internal caches are transparent) instead of
                // paying the 3.6 MB parse twice.
                if bigGFiles[0] == bigGFiles[1] {
                    let gneg = try QuantizedFST(
                        url: options.asset.appendingPathComponent(
                            bigGFiles[0]))
                    initState.lmGraphs = [gneg, gneg]
                } else {
                    initState.lmGraphs = try bigGFiles.map {
                        try QuantizedFST(
                            url: options.asset.appendingPathComponent($0))
                    }
                }
                initState.transitionUnits = try readTransitionUnits(
                    asset: options.asset)
                initState.tokens = try readTokenSymbols(
                    options.asset.appendingPathComponent(
                        "AM-Conformer/tokens.txt"))
                initState.units = try readUnitSymbols(
                    options.asset.appendingPathComponent(
                        "AM-Conformer/units.txt"))
                }
            }
            // The ITN normalizer is asset-only and was previously built
            // after the decode; loading it under the audio pipeline removes
            // it from the tail latency.  A load failure falls back to the
            // text heuristic (the sequential path's `try?` semantics).
            launchLateAssetTask {
                initState.tantor = try? TantorITN(asset: options.asset)
            }
            // The neural punctuation stage (punc_model.mlmodelc + its
            // tables): also a late asset — consumed right after ITN.
            launchLateAssetTask {
                do {
                    initState.punctuator = try TantorPunctuator(
                        asset: options.asset)
                } catch {
                    // Distinguish a genuinely missing punctuation stage (zh
                    // assets have it; a load failure means a text-layer bug)
                    // from a silent fallback.
                    fputs("punctuator load failed: \(error)\n", stderr)
                }
            }
            // Post-ITN hammers (mini.json text-proc.post-itn-hammer
            // rule-fst): byte-level rewrite FSTs applied to the assembled
            // text (converts the action-FST ASCII ',' to the fullwidth '，'
            // in CJK context, keeps digit-grouping commas; const-FST
            // format).  The rule-fst LIST is asset-specific (zh =
            // [00, 01]; en_US default = [00, 02, 03, 04] — hammer01 is the
            // en_CA British-spelling normalizer (color→colour) and must NOT
            // run for en_US: LibriSpeech 1284/8224/6930 read "colour/
            // valour/cosier" until this was read from mini.json).
            launchLateAssetTask {
                var rules = [
                    "./TP/postitn_hammer00.fst",
                    "./TP/postitn_hammer01.fst",
                ]
                if let data = try? Data(contentsOf: options.asset
                    .appendingPathComponent("mini.json")),
                    let root = (try? JSONSerialization.jsonObject(
                        with: data)) as? [String: Any],
                    let textProc = root["text-proc"] as? [String: Any],
                    let postItn = textProc["post-itn-hammer"]
                        as? [String: Any],
                    let preset = postItn["default"] as? [String: Any],
                    let configured = preset["rule-fst"] as? [String],
                    !configured.isEmpty {
                    rules = configured
                }
                initState.postITNHammers = rules.compactMap {
                    try? TantorFST.load(
                        url: options.asset.appendingPathComponent($0))
                }
            }
            // The realigner only needs the word map; it is a late asset
            // (consumed at the rescore stage) so the decode never waits
            // for the 13 MB lexicon parse.
            launchLateAssetTask {
                wordMapGroup.wait()
                try initState.thrownError()
                guard let wordMap = initState.wordMap else { return }
                initState.realigner = try AppleFusionRealigner(
                    asset: options.asset,
                    wordMap: wordMap
                )
            }
            // The first-pass QNN LM needs the word map (cached under the
            // same lock the parse holds) and the decoder config for its
            // context size.
            launchDecoderReadyTask(lmGroup) {
                try timedInitTask("init_qnn_lm") {
                    wordMapGroup.wait()
                    configGroup.wait()
                    try initState.thrownError()
                guard let configured = initState.configured,
                      options.lmOracle == nil else { return }
                let lmWeight = options.lmWeight ?? configured.lmWeight
                guard lmWeight != 0 else { return }
                initState.lm = try AppleQNNLM(
                    asset: options.asset,
                    models: options.models,
                    contextSize: Int(appleASRCachedEnvironment[
                        "APPLE_ASR_LM_CONTEXT"
                    ] ?? "") ?? (configured.contextSize + 1)
                )
                }
            }
            // The decoder build (displayCache over the whole symbol table,
            // lexical word symbols, boundary tables) depends on the word
            // map, the FST assets and the LM; chain it behind them so it
            // overlaps models_load + encode.
            launchDecoderReadyTask {
                try timedInitTask("init_decoder") {
                    wordMapGroup.wait()
                    assetsGroup.wait()
                    lmGroup.wait()
                try initState.thrownError()
                guard let configured = initState.configured,
                      let graph = initState.graph,
                      let lmGraphs = initState.lmGraphs,
                      let tokens = initState.tokens,
                      let wordMap = initState.wordMap
                else { return }
                let lmWeight = options.lmWeight ?? configured.lmWeight
                let decoder = TLGDecoder(
                    graph: graph,
                    lmGraphs: lmGraphs,
                    // Lane weights apply in the two-lane interpolate mode
                    // (APPLE_ASR_LM_LANES>=2) and in the en_US big-G mix
                    // (lmGraphs.count >= 3): [1.0] + config big-g weights.
                    lmGraphWeights: configured.bigGFiles.isEmpty
                        ? [0.05, 0.05]
                        : [1.0] + configured.bigGWeights,
                    tokens: tokens,
                    symbols: wordMap.symbols,
                    lm: initState.lm,
                    lmWeight: lmWeight,
                    beam: options.beam ?? configured.beam,
                    maxActive: options.maxActive ?? configured.maxActive,
                    minActive: configured.minActiveV2,
                    beamDelta: configured.beamDelta,
                    latticeBeam: options.latticeBeam
                        ?? configured.latticeBeam,
                    pruneInterval: configured.pruneInterval,
                    pruneScale: configured.pruneScale,
                    topK: options.topK,
                    lmOracle: try options.lmOracle.map(loadLMForacle),
                    lmeTemplateSymbols: configured.lmeTemplates
                )
                decoder.setWordBoundaryKinds(
                    try readWordBoundaryKinds(
                        asset: options.asset,
                        path: "AM-Conformer/word_boundary.int"
                    )
                )
                initState.decoder = decoder
                }
            }
        }
        let started = ProcessInfo.processInfo.systemUptime
        var phaseTiming: [String: Double] = [:]
        var phaseMarkedTotal: Double = 0
        func mark(_ name: String) {
            let now = ProcessInfo.processInfo.systemUptime
            phaseTiming[name, default: 0] += now - started
                - phaseMarkedTotal
            phaseMarkedTotal = now - started
        }
        func phase(_ name: String, _ body: () throws -> Void) rethrows {
            let phaseStarted = ProcessInfo.processInfo.systemUptime
            defer {
                phaseTiming[name, default: 0] +=
                    ProcessInfo.processInfo.systemUptime - phaseStarted
            }
            try body()
        }
        let pcm = try readPCM(options.wav)
        if let output = options.pcmOutput {
            let littleEndian = pcm.samples.map { UInt16(bitPattern: $0).littleEndian }
            let data = littleEndian.withUnsafeBytes { Data($0) }
            try data.write(to: output)
        }
        mark("pcm")
        let features = fbank(pcm, debug: options.debugFbank)
        if let output = options.featuresOutput {
            let littleEndian = features.flatMap { $0 }.map { $0.bitPattern.littleEndian }
            let data = littleEndian.withUnsafeBytes { Data($0) }
            try data.write(to: output)
        }
        mark("fbank")
        let models = try NativeModels(
            root: options.compiledModels ?? options.models,
            asset: options.asset,
            computeUnits: options.computeUnits,
            trailingSilenceFrames: options.trailingSilence ?? 20,
            amBackend: options.amBackend
        )
        mark("models_load")
        let segmentsEnabledForEncode =
            appleASRCachedEnvironment["APPLE_ASR_SEGMENTS"] != "0"
        let encoded = try models.encodeWithTrace(
            features, deferVadJoin: segmentsEnabledForEncode)
        mark("encode")
        for (key, value) in models.encodeTiming {
            phaseTiming[key, default: 0] = value
        }
        let logits = encoded.logits
        if let pdfList = appleASRCachedEnvironment[
            "APPLE_ASR_PHONE_DUMP"
        ]?.split(separator: ",").compactMap({ Int($0) }),
           !pdfList.isEmpty {
            let countText = try String(
                contentsOf: options.asset.appendingPathComponent(
                    "AM-Conformer/am-fusion/ali_train_pdf.counts"
                ),
                encoding: .utf8
            )
            let counts = countText
                .trimmingCharacters(in: CharacterSet(charactersIn: "[] \n"))
                .split(whereSeparator: \.isWhitespace)
                .compactMap { Float($0) }
            fputs("phone_frames=\(encoded.phoneLogits.count) "
                + "counts=\(counts.count)\n", stderr)
            for pdf in pdfList where pdf >= 0 {
                let prior = pdf < counts.count
                    ? log(max(counts[pdf], 1.0e-8)) : 0
                fputs("pdf \(pdf) prior=\(prior)\n", stderr)
            }
            for frame in 0..<encoded.phoneLogits.count {
                let row = encoded.phoneLogits[frame]
                if pdfList.isEmpty || pdfList == [-1] {
                    fputs("ph \(frame) "
                        + row.map { String($0) }.joined(separator: " ")
                        + "\n", stderr)
                } else {
                    var parts: [String] = []
                    for pdf in pdfList where pdf < row.count {
                        parts.append("\(row[pdf])")
                    }
                    fputs("ph \(frame) \(parts.joined(separator: " "))\n",
                          stderr)
                }
            }
        }
        // Create the fusion realigner and wordmap once per process; the
        // lexicon.map is 13 MB and re-parsing it per rescore call dominates
        // the multi-stage pipeline's runtime.  In serial mode everything is
        // built here; with the parallel init only the decoder chain gates
        // the first decode pass and the lexicon/ITN parses join later.
        let serialRealigner: AppleFusionRealigner?
        if serialInit {
            let processWordMap = try AppleQNNLM.sharedWordMapValue(
                for: options.asset)
            mark("wordmap")
            serialRealigner = try AppleFusionRealigner(
                asset: options.asset,
                wordMap: processWordMap
            )
            mark("realigner_init")
        } else {
            // Only the decoder chain gates the first decode pass; the
            // 13 MB lexicon parse (realigner) and the ITN assets are
            // joined after the decode instead.
            decoderReady.wait()
            try initState.thrownError()
            serialRealigner = nil
            for (key, value) in initTaskTimings {
                phaseTiming[key, default: 0] = value
            }
            mark("init_join")
        }
        if let output = options.logitsOutput {
            let littleEndian = logits.flatMap { $0 }.map {
                $0.bitPattern.littleEndian
            }
            let data = littleEndian.withUnsafeBytes { Data($0) }
            try data.write(to: output)
        }
        if let output = options.idsOutput {
            let ids = logits.map { row -> Int in
                var best = 0
                var score = row[0] * 2 - 8
                for index in 1..<row.count where row[index] * 2 > score {
                    best = index
                    score = row[index] * 2
                }
                return best
            }
            try Data(ids.map { "\($0)\n" }.joined().utf8).write(to: output)
        }
        let units = try initState.units
            ?? readUnitSymbols(
                options.asset.appendingPathComponent("AM-Conformer/units.txt")
            )
        var text = ctcText(logits, units: units)
        var preITNTokens: [String] = []
        var tlgCandidates: [[String: Any]] = []
        var tlgSeconds: Double?
        var tlgTiming: [String: Double] = [:]
        var decoderConfig: AppleDecoderConfig?
        var lmDiagnostics: [String: Int] = [:]
        var realignDiagnostics: [String: Any] = [:]
        if options.mode == "tlg" || options.mode == "quality" {
            let tlgStarted = ProcessInfo.processInfo.systemUptime
            let configured = try initState.configured
                ?? AppleDecoderConfig.dictation(asset: options.asset)
            decoderConfig = configured
            let graph = try initState.graph
                ?? QuantizedFST(
                    url: options.asset.appendingPathComponent(
                        "graph/production/TLG.squeezed_quantized_transducer.fst"
                    )
                )
            // Verified first-pass LM (traces/rnntrace-0010.jsonl +
            // scales2-0092 compose capture): the runtime decodes with
            // Compose(Backoff(Gneg), LeftContext(QNN-ctx3)) at component
            // scales (1.0, 1.0) — compose weight = Gneg arc + RNN arc
            // exactly (e.g. 275092: -10.849278 + 12.484375 = 1.635098).
            // The default single-lane path below scores lmGraphs[0] (Gneg)
            // at full weight plus the QNN term, which matches that
            // structure; the ngasr_enum/1shot_datapatch pair stays an
            // A/B experiment (APPLE_ASR_BIGG_FILES=stage).  en_US assets
            // declare big-g-fst-file-list: the loader prepends Gneg and the
            // decoder runs the capture-verified probability-space mix.
            let bigGFiles: [String]
            if !configured.bigGFiles.isEmpty {
                bigGFiles = [
                    "graph/production/Gneg.squeezed_quantized_acceptor.fst",
                ] + configured.bigGFiles
            } else if appleASRCachedEnvironment["APPLE_ASR_BIGG_FILES"]
                == "stage" {
                bigGFiles = [
                    "graph/production/ngasr_enum-bigG.squeezed_quantized_acceptor.fst",
                    "graph/production/1shot_datapatch-bigG.squeezed_quantized_acceptor.fst",
                ]
            } else {
                // The runtime's word-lane composition could not yet be
                // reproduced from the asset FSTs (ngasr_enum reads
                // 11.695651 where the runtime composes 12.484375 for word
                // 275092), so the calibrated Gneg pair stays in service
                // until that lane is captured precisely.
                bigGFiles = [
                    "graph/production/Gneg.squeezed_quantized_acceptor.fst",
                    "graph/production/Gneg.squeezed_quantized_acceptor.fst",
                ]
            }
            let lmGraphs = try initState.lmGraphs
                ?? {
                    // Same-instance sharing for the duplicated Gneg pair
                    // (see the parallel init task).
                    if bigGFiles[0] == bigGFiles[1] {
                        let gneg = try QuantizedFST(
                            url: options.asset.appendingPathComponent(
                                bigGFiles[0]))
                        return [gneg, gneg]
                    }
                    return try bigGFiles.map {
                        try QuantizedFST(
                            url: options.asset.appendingPathComponent($0))
                    }
                }()
            let transitionUnits = try initState.transitionUnits
                ?? readTransitionUnits(asset: options.asset)
            // en_US matrix-scaled-mapped ilabel-score-file (internal LM
            // subtraction): per-label offsets applied before the -12 clip
            // and 2.0 scale.  zh_CN has no key, so the array stays empty
            // and the decodable path is byte-identical to the zh build.
            var ilabelOffsets: [Float] = []
            if configured.ilabelScoresActive,
               !configured.ilabelScoresFile.isEmpty {
                var relative = configured.ilabelScoresFile
                if relative.hasPrefix("./") {
                    relative = String(relative.dropFirst(2))
                }
                let text = try String(
                    contentsOf: options.asset.appendingPathComponent(relative),
                    encoding: .utf8
                )
                ilabelOffsets = text.split(whereSeparator: {
                    $0 == " " || $0 == "\n" || $0 == "\t" || $0 == ","
                        || $0 == "[" || $0 == "]"
                }).compactMap { Float($0) }
            }
            let acoustic = TransitionAcousticMap(
                unitLogits: logits,
                transitionUnits: transitionUnits,
                graphLabels: graph.inputLabels(),
                labelToPdfMap: options.models.appendingPathComponent(
                    "label_pdf_map.i32"
                ),
                ilabelOffsets: ilabelOffsets,
                oracleScores: try options.decodableOracle.map(
                    loadDecodableOracle
                )
            )
            let tokens = try initState.tokens
                ?? readTokenSymbols(
                    options.asset.appendingPathComponent(
                        "AM-Conformer/tokens.txt")
                )
            let lm: AppleQNNLM?
            let lmWeight = options.lmWeight ?? configured.lmWeight
            if lmWeight != 0 && options.lmOracle == nil {
                // The runtime's first-pass RNN state keeps a 4-entry context
                // window ([BOS] + up to 3 words; captured on aishell_0039:
                // the runtime scores 更 with ctx [7665,6942,5687,6891] =
                // suffix(4) of [BOS]+words, and QNNLMProbe reproduces the
                // captured weight 5.5234375 bit-exactly only with that
                // context).  The config's rnnlm-max-context-size (3) counts
                // the words after BOS, so the window is config+1 — the same
                // +1 rule as the rescore stage's verified 7+1 window.
                lm = try initState.lm
                    ?? AppleQNNLM(
                        asset: options.asset,
                        models: options.models,
                        contextSize: Int(appleASRCachedEnvironment[
                            "APPLE_ASR_LM_CONTEXT"
                        ] ?? "") ?? (configured.contextSize + 1)
                    )
            } else {
                lm = nil
            }
            // The decoder's construction (displayCache over the full symbol
            // table, lexical word symbols, boundary tables) runs under the
            // parallel init when possible; the sequential fallback stays
            // for APPLE_ASR_SERIAL_INIT=1.
            let decoder: TLGDecoder
            if let prebuilt = initState.decoder {
                decoder = prebuilt
                decoder.traceEnabled = options.tlgTraceOutput != nil
                decoder.recordCapMultiplier = options.recordCapMultiplier
            } else {
                decoder = TLGDecoder(
                    graph: graph,
                    lmGraphs: lmGraphs,
                    // Lane weights apply only in the two-lane interpolate mode
                    // (APPLE_ASR_LM_LANES>=2) and in the en_US big-G mix
                    // (lmGraphs.count >= 3); the default single-lane path
                    // scores lmGraphs[0] (Gneg) at full weight 1.0 plus the QNN
                    // term, which is the verified runtime structure: compose
                    // weight = Gneg + RNN at scales (1.0, 1.0) (traces/
                    // rnntrace-0010.jsonl, e.g. 275092 = -10.849278 + 12.484375,
                    // and the RNN component is reproduced bit-exactly by the
                    // in-simulator BNNSQNN replica).
                    lmGraphWeights: configured.bigGFiles.isEmpty
                        ? [0.05, 0.05]
                        : [1.0] + configured.bigGWeights,
                    tokens: tokens,
                    symbols: try AppleQNNLM.sharedWordMapValue(
                        for: options.asset).symbols,
                    lm: lm,
                    lmWeight: lmWeight,
                    beam: options.beam ?? configured.beam,
                    maxActive: options.maxActive ?? configured.maxActive,
                    minActive: configured.minActiveV2,
                    beamDelta: configured.beamDelta,
                    latticeBeam: options.latticeBeam ?? configured.latticeBeam,
                    pruneInterval: configured.pruneInterval,
                    pruneScale: configured.pruneScale,
                    topK: options.topK,
                    lmOracle: try options.lmOracle.map(loadLMForacle),
                    lmeTemplateSymbols: configured.lmeTemplates
                )
                decoder.traceEnabled = options.tlgTraceOutput != nil
                decoder.recordCapMultiplier = options.recordCapMultiplier
                decoder.setWordBoundaryKinds(
                    try readWordBoundaryKinds(
                        asset: options.asset,
                        path: "AM-Conformer/word_boundary.int"
                    )
                )
            }
            // === Long-audio utterance segmentation (§3.13) ===
            // The runtime cuts long audio inside decodeNextFrames: every
            // AM row BasicEndPointer::evalEndPoint(wordCount, silFrames,
            // totalFrames) runs; silFrames >= inter-utt-sil (30, scaled to
            // 30*250/totalFrames beyond max-utt-length 250) fires the
            // endpoint and the segment runs to the end of its 4-row AM
            // window batch (fire@202 → 204 = ceil(202/4)*4; fire@192 is a
            // batch end → 192).  Segments chain independently; the texts
            // concatenate and ITN/punctuation runs over the joined pre-ITN
            // token stream.  APPLE_ASR_SEGMENTS=0 disables (single pass).
            let totalRows = min(
                logits.count, options.maxFrames ?? logits.count)
            let segmentationEnabled =
                appleASRCachedEnvironment["APPLE_ASR_SEGMENTS"] != "0"
            // The lexicon parse ran under the decode; join the realigner
            // (and the ITN assets) here, before the segment loop.
            let processRealigner: AppleFusionRealigner
            if let serialRealigner {
                processRealigner = serialRealigner
            } else {
                lateAssets.wait()
                try initState.thrownError()
                guard let realigner = initState.realigner else {
                    throw NSError(
                        domain: "AppleASR", code: 10,
                        userInfo: [NSLocalizedDescriptionKey:
                            "parallel realigner init missing"])
                }
                processRealigner = realigner
                mark("late_assets_join")
            }
            let rescoreEnabled =
                appleASRCachedEnvironment["APPLE_ASR_RESCORE"] == "1"
                && lmWeight != 0 && options.lmOracle == nil
            let rescoreWindow = configured.rescoreContextSize + 1
            let rescoreModel: AppleQNNLM? = rescoreEnabled
                ? try AppleQNNLM(
                    asset: options.asset,
                    models: options.models,
                    contextSize: rescoreWindow
                )
                : nil
            let beamOverride = appleASRCachedEnvironment[
                "APPLE_ASR_RESCORE_FIRSTBEAM"
            ].flatMap { Float($0) }
            let stageGrammar: [QuantizedFST]? =
                appleASRCachedEnvironment[
                    "APPLE_ASR_RESCORE_STAGE"
                ] == "1" ? try [
                    "graph/production/ngasr_enum-bigG.squeezed_quantized_acceptor.fst",
                    "graph/production/1shot_datapatch-bigG.squeezed_quantized_acceptor.fst",
                ].map {
                    try QuantizedFST(
                        url: options.asset.appendingPathComponent($0))
                } : nil
            // Per-fbank-frame silence posteriors (apple-vad output),
            // flattened chunk-overlap-first.  The runtime's
            // BasicEndPointer gates the endpoint on the moving average of
            // the per-row silence posterior (>= 0.2); the row posterior
            // rides on the row's last fbank frame here.  The VAD chain
            // runs on its own background thread and is only joined at the
            // first potential fire point (sil >= threshold) — single-pass
            // audio never touches it.
            var flatVad: [Float] = []
            var flatVadReady = false
            func ensureFlatVad() {
                guard !flatVadReady else { return }
                flatVadReady = true
                let scores = (try? models.joinVadScores()) ?? []
                for (chunkIndex, chunk) in scores.enumerated() {
                    let start = chunkIndex * 24
                    for (offset, value) in chunk.enumerated() {
                        let index = start + offset
                        if index < flatVad.count { continue }
                        while flatVad.count < index {
                            flatVad.append(0)
                        }
                        flatVad.append(value)
                    }
                }
            }
            // GLOBAL row → posterior: segment-local rows must add the
            // cursor offset (the VAD posteriors span the whole audio).
            func globalRowPosterior(_ globalRow: Int) -> Float {
                let index = 6 * globalRow - 1
                guard index >= 0, index < flatVad.count else { return 1 }
                return flatVad[index]
            }
            var segmentTexts: [String] = []
            var preITNAll: [String] = []
            var lastCandidates: [TLGCandidate] = []
            var segmentCursor = 0
            segmentLoop: while segmentCursor < totalRows {
                let rowsAvailable = totalRows - segmentCursor
                let segAcoustic: TransitionAcousticMap
                if segmentationEnabled && segmentCursor > 0 {
                    segAcoustic = TransitionAcousticMap(
                        sharing: acoustic,
                        rows: acoustic.unitLogits[
                            segmentCursor..<totalRows])
                } else {
                    segAcoustic = acoustic
                }
                var fireRow: Int? = nil
                // Moving-average window over GLOBAL row indices (the
                // runtime's per-segment BasicEndPointer instance restarts
                // the window each segment).
                var posteriorRows: [Int] = []
                let cursorBase = segmentCursor
                let onFrame: ((Int, Int) -> Bool)? = segmentationEnabled
                    ? { row, sil in
                        posteriorRows.append(cursorBase + row)
                        if posteriorRows.count > 30 {
                            posteriorRows.removeFirst(
                                posteriorRows.count - 30)
                        }
                        // BasicEndPointer::evalEndPoint: threshold =
                        // inter_utt_sil (30) while totalFrames <
                        // max_utt_length (250), else 30*250/totalFrames
                        // (integer division); the endpoint also needs the
                        // moving average of the silence posterior >= 0.2.
                        let threshold: Int = row < 250
                            ? 30 : (30 * 250) / row
                        if fireRow == nil && sil >= threshold {
                            ensureFlatVad()
                            var gate = true
                            if !posteriorRows.isEmpty {
                                var sum: Float = 0
                                for globalRow in posteriorRows {
                                    sum += globalRowPosterior(globalRow)
                                }
                                gate = sum
                                    / Float(posteriorRows.count) >= 0.2
                            }
                            if gate { fireRow = row }
                        }
                        if let fired = fireRow {
                            // Drain to the end of the 4-row AM window batch
                            // containing the fire (runtime: fire@202 ends
                            // the segment at 204; fire@192 ends at 192).
                            let batchEnd = (fired + 3) / 4 * 4
                            if row >= batchEnd { return false }
                        }
                        return true
                    }
                    : nil
                let segCandidates = try decoder.decode(
                    acoustic: segAcoustic,
                    frames: rowsAvailable,
                    onFrame: onFrame
                )
                lastCandidates = segCandidates
                let processed: Int
                if let fired = fireRow {
                    processed = min((fired + 3) / 4 * 4, rowsAvailable)
                } else {
                    processed = rowsAvailable
                }
                var segText = segCandidates.first?.text ?? ""
                var segTokens = segCandidates.first?.tokens ?? []
                if rescoreEnabled, let rescoreModel {
                    // Phone rows for the segment: wordpiece row w spans
                    // fbank [6(w-1), 6w) at the 3-frame phone subsample =
                    // phone rows [2*cursor, 2*(cursor+processed)); the
                    // final segment additionally owns the flush tail rows.
                    let phoneStart = 2 * segmentCursor
                    let phoneEnd = fireRow != nil
                        ? min(2 * (segmentCursor + processed),
                              encoded.phoneLogits.count)
                        : encoded.phoneLogits.count
                    let segPhoneLogits = Array(
                        encoded.phoneLogits[
                            phoneStart..<max(phoneStart, phoneEnd)])
                    let realignRows: Int
                    if fireRow != nil {
                        realignRows = max(1, 2 * processed)
                    } else {
                        realignRows = max(1, segPhoneLogits.count)
                    }
                    if let rescored = try decoder.rescoreWithTokens(
                        using: rescoreModel,
                        amFactor: Float(appleASRCachedEnvironment[
                            "APPLE_ASR_RESCORE_AM"
                        ] ?? "") ?? (configured.rescoreAmScale / 2.0),
                        contextSize: rescoreWindow,
                        firstPassBeam: beamOverride
                            ?? configured.rescoreLatticeBeam,
                        stageGrammar: stageGrammar,
                        realigner: processRealigner,
                        tokenLogits: segPhoneLogits,
                        realignTotalRows: realignRows,
                        realignBeam: configured.rescoreLatticeBeam
                    ) {
                        segText = rescored.0
                        segTokens = rescored.1
                    }
                }
                if !segText.isEmpty || !segTokens.isEmpty {
                    segmentTexts.append(segText)
                    preITNAll.append(contentsOf: segTokens)
                }
                segmentCursor += processed
                if fireRow == nil { break segmentLoop }
            }
            mark("decode")
            if !segmentTexts.isEmpty {
                text = segmentTexts.joined()
            }
            preITNTokens = preITNAll
            let candidates = lastCandidates
            if let output = options.tlgTraceOutput {
                let traceDirectory = output.deletingLastPathComponent()
                let lmTraceOutput = traceDirectory.appendingPathComponent(
                    output.deletingPathExtension().lastPathComponent
                        + "-lm.json"
                )
                let lmTraceData = try JSONSerialization.data(
                    withJSONObject: jsonFiniteValue(decoder.lmTrace),
                    options: [.prettyPrinted, .sortedKeys]
                )
                try lmTraceData.write(to: lmTraceOutput)
                let data = try JSONSerialization.data(
                    withJSONObject: jsonFiniteValue(decoder.frameTrace),
                    options: [.prettyPrinted, .sortedKeys]
                )
                // The acoustic trace below also writes `output`; keep the
                // decoder's per-frame frontier record in a sibling file.
                let framesOutput = traceDirectory.appendingPathComponent(
                    output.deletingPathExtension().lastPathComponent
                        + "-frames.json"
                )
                try data.write(to: framesOutput)
            }
            if let best = candidates.first, segmentTexts.isEmpty {
                text = best.text
                preITNTokens = best.tokens
            }
            let realignStarted = ProcessInfo.processInfo.systemUptime
            let realigned = processRealigner.realign(
                candidates,
                tokenLogits: logits,
                tokens: tokens
            )
            phaseTiming["realign_candidates", default: 0] +=
                ProcessInfo.processInfo.systemUptime - realignStarted
            realignDiagnostics = processRealigner.diagnostics
            // The runtime's final text is the winning decoder path; the
            // realigner only computes alignment costs, so do not let it
            // rewrite the word sequence.
            if let lm {
                lmDiagnostics = [
                    "score_calls": lm.scoreCalls,
                    "score_cache_hits": lm.scoreCacheHits,
                    "context_calls": lm.contextCalls,
                    "context_cache_hits": lm.contextCacheHits,
                    "model_score_calls": lm.modelScoreCalls,
                    "model_context_calls": lm.modelContextCalls,
                ]
            }
            tlgTiming = decoder.timing
            tlgCandidates = candidates.prefix(options.candidates).map {
                [
                    "text": $0.text,
                    "cost": jsonFloat($0.cost),
                    "acoustic_cost": jsonFloat($0.acousticCost),
                    "graph_cost": jsonFloat($0.graphCost),
                    "lm_cost": jsonFloat($0.lmCost),
                    "final_state": $0.finalState,
                    "lm_words": $0.lmWords,
                    "output_symbols": $0.outputSymbols,
                    "labels": $0.labels,
                ] as [String: Any]
            }
            if !realigned.isEmpty {
                tlgCandidates.append([
                    "stage": "realign",
                    "candidates": realigned.prefix(options.candidates).map {
                        [
                            "text": $0.text,
                            "cost": jsonFloat($0.cost),
                            "original_cost": jsonFloat($0.originalCost),
                            "alignment_cost": jsonFloat($0.alignmentCost),
                            "transition_cost": jsonFloat($0.transitionCost),
                            "transitions": $0.transitions,
                        ] as [String: Any]
                    },
                ])
            }
            tlgSeconds = ProcessInfo.processInfo.systemUptime - tlgStarted
            mark("tlg")
        }
        if let output = options.traceOutput {
            let featureValues = features.flatMap { $0 }
            let pcmData = pcm.samples.withUnsafeBytes { Data($0) }
            let probeTokenIDs = [109, 629, 1665, 1044, 1027, 299, 659, 1028]
            let frameTopTokens: [[String: Any]] = options.traceTopK.map { count in
                logits.enumerated().map {
                frame, row in
                let ranked = row.indices.sorted {
                    if row[$0] == row[$1] { return $0 < $1 }
                    return row[$0] > row[$1]
                }.prefix(max(1, count))
                return [
                    "frame": frame,
                    "tokens": ranked.map { token -> [String: Any] in
                        [
                            "id": token,
                            "name": token < units.count ? units[token] : "",
                            "logit": row[token],
                        ]
                    },
                    "probe_scores": Dictionary<String, Float>(
                        uniqueKeysWithValues: probeTokenIDs.compactMap { token in
                            guard token < row.count else { return nil }
                            return (
                                token < units.count ? units[token] : String(token),
                                row[token]
                            )
                        }
                    ),
                ]
                }
            } ?? []
            let trace: [String: Any] = [
                "wav": options.wav.path,
                "pcm_sha256": SHA256.hash(data: pcmData)
                    .map { String(format: "%02x", $0) }.joined(),
                "pcm_samples": pcm.samples.count,
                "fbank_frames": features.count,
                "fbank_bins": features.first?.count ?? 0,
                "fbank_matrix": features.map {
                    $0.map { jsonFloat($0) }
                },
                "fbank_min": featureValues.min() ?? 0,
                "fbank_max": featureValues.max() ?? 0,
                "chunk_starts": encoded.chunkStarts,
                "vad_scores": encoded.vadScores,
                "chunk_token_ids": encoded.chunkTokenIds,
                "chunk_token_scores": encoded.chunkTokenScores,
                "token_names": encoded.chunkTokenIds.map {
                    $0.map { $0 >= 0 && $0 < units.count ? units[$0] : "<out-of-range>" }
                },
                "frame_top_tokens": frameTopTokens,
                "output_frames": logits.count,
                "text": text,
            ]
            let data = try JSONSerialization.data(
                withJSONObject: trace,
                options: [.prettyPrinted, .sortedKeys]
            )
            try data.write(to: output)
        }
        // The runtime's ITN stage is token-driven: it classifies the decoder's
        // pre-ITN tokens with the asset nnet and applies the asset action FSTs.
        // The legacy text heuristic is only a fallback for modes without
        // tokens (e.g. plain CTC).  With the parallel init the TantorITN
        // asset loaded under the audio pipeline.
        //
        // The neural punctuation stage then runs on the PRE-ITN tokens and
        // appends the predicted punctuation to the POST-ITN tokens (the
        // runtime's itn2.default.punctuation layer; the simulator's
        // longDictation preset enables it by default — captured and verified
        // on traces/punc-*.jsonl, 2026-11-22).  APPLE_ASR_PUNCT=0 disables.
        if !preITNTokens.isEmpty {
            let tantor = initState.tantor
                ?? (try? TantorITN(asset: options.asset))
            mark("tantor_ready")
            if let tantor,
               let (postITNTokens, origins) = try? tantor
                   .normalizeTokensWithOrigins(tokens: preITNTokens) {
                var outputTokens = postITNTokens
                if appleASRCachedEnvironment["APPLE_ASR_PUNCT"] != "0" {
                    let punctuator = initState.punctuator
                        ?? (try? TantorPunctuator(asset: options.asset))
                    if let punctuator {
                        do {
                            outputTokens = try punctuator.punctuate(
                                preITN: preITNTokens,
                                postITN: postITNTokens,
                                origins: origins)
                        } catch {
                            fputs("punctuate failed: \(error)\n", stderr)
                        }
                    }
                }
                text = TantorITN.assemble(outputTokens)
                // post-itn-hammer: byte-level rewrite FSTs over the
                // assembled text (fullwidth punctuation in CJK context).
                for hammer in initState.postITNHammers {
                    if let rewritten = hammer.apply(to: Array(text.utf8)) {
                        text = String(decoding: rewritten, as: UTF8.self)
                    }
                }
            } else {
                text = applyITN(text)
            }
            mark("itn_normalize")
        } else {
            text = applyITN(text)
        }
        let elapsed = ProcessInfo.processInfo.systemUptime - started
        if options.json {
            let output: [String: Any] = [
                "text": text,
                "raw_text": text,
                "mode": options.mode,
                "frames": logits.count,
                "seconds": elapsed,
                "asset": options.asset.path,
                "models": options.models.path,
            ]
            var report = output
            report["tlg_seconds"] = tlgSeconds
            report["phase_timing"] = phaseTiming
            report["tlg_timing"] = tlgTiming
            report["lm_diagnostics"] = lmDiagnostics
            report["realign_diagnostics"] = realignDiagnostics
            if let decoderConfig {
                report["decoder_config"] = [
                    "beam": decoderConfig.beam,
                    "max_active": decoderConfig.maxActive,
                    "min_active_v2": decoderConfig.minActiveV2,
                    "beam_delta": decoderConfig.beamDelta,
                    "lattice_beam": decoderConfig.latticeBeam,
                    "prune_interval": decoderConfig.pruneInterval,
                    "prune_scale": decoderConfig.pruneScale,
                    "lm_weight": decoderConfig.lmWeight,
                    "context_size": decoderConfig.contextSize,
                    "empty_hyp_cost": decoderConfig.emptyHypCost,
                ]
            }
            report["tlg_candidates"] = tlgCandidates
            FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: report))
        } else {
            print(text)
            print(String(format: "frames=%d seconds=%.3f", logits.count, elapsed))
        }
    }
}
