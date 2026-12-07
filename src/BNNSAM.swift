import Accelerate
import Foundation

// BNNS-backed executor for the Conformer acoustic model.
// Feeds fbank frames through the asset's BNNS/MIL graph to produce token
// logits, mirroring the simulator's on-device acoustic front end.
//
// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

// Runs the asset's acoustic model (AM-Conformer/espresso/encoder/model.mil)
// through Apple's BNNS Graph engine -- exactly the
// `kaldi::quasar::BNNSGraphNetworkPlan` path the simulator's speech service
// uses.  The runtime feeds the model with per-chunk position offsets and
// validity masks captured from `BNNSGraphContextExecute`
// (ph_offset = 8k+i, wp_offset = 4k+i, ph masks valid in the last 8(k+1) of
// 128 slots, wp masks in the last 4(k+1), wp_ctx_emb_mask[0] = 1); both the
// offsets/masks and the engine are required for bit-level agreement.

final class BNNSAcousticModel {
    struct Argument {
        let name: String
        let size: Int
    }

    private let graph: bnns_graph_t
    private let context: bnns_graph_context_t
    private let arguments: [Argument]
    private var buffers: [UnsafeMutablePointer<Float>]
    private var argumentsRaw: [bnns_graph_argument_t]
    private let workspace: UnsafeMutableRawPointer?
    private let workspaceSize: Int
    private var index: [String: Int] = [:]
    private var chunk = 0
    let wordpieceVocab: Int
    let wordpieceRows: Int
    let phoneVocab: Int
    let phoneRows: Int

    /// Extracts every argument's element count from the model's MIL source.
    /// Inputs appear in the `func main(...) -> (...)` signature; outputs are
    /// `tensor<fp32, [dims]> name = cast(...)` assignments feeding the
    /// return list.  EN assets add wp_h_cache/wp_c_cache states and an
    /// ep_act head, and their vocab sizes differ (6000/51 vs 8143/158).
    static func argumentSizes(fromMil text: String)
            -> [String: (size: Int, dims: [Int])] {
        var shapes: [String: (Int, [Int])] = [:]
        func record(_ dims: [Int], _ name: String) {
            if name.hasPrefix("cast_") || name.hasPrefix("var_")
                    || name.hasPrefix("op_") {
                return
            }
            let size = dims.reduce(1, *)
            shapes[name] = (size, dims)
        }
        let tensorPattern = try? NSRegularExpression(
            pattern: "tensor<fp\\d+,\\s*\\[([0-9,\\s]+)\\]>\\s*([A-Za-z_][A-Za-z0-9_]*)")
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        if let tensorPattern {
            for match in tensorPattern.matches(in: text, range: range) {
                guard let dimsRange = Range(match.range(at: 1), in: text),
                      let nameRange = Range(match.range(at: 2), in: text)
                else { continue }
                let dims = text[dimsRange]
                    .split(separator: ",")
                    .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
                guard !dims.isEmpty, dims.allSatisfy({ $0 > 0 }) else { continue }
                record(dims, String(text[nameRange]))
            }
        }
        return shapes
    }

    init(milURL: URL) throws {
        let options = BNNSGraphCompileOptionsMakeDefault()
        BNNSGraphCompileOptionsSetOptimizationPreference(
            options, BNNSGraphOptimizationPreferencePerformance
        )
        // Deterministic reductions: the multithreaded kernels accumulate in a
        // nondeterministic order, which makes the decoded text vary between
        // processes (observed on aishell_0153/0160).  The runtime's execution
        // is single-threaded and reproducible.
        BNNSGraphCompileOptionsSetTargetSingleThread(options, true)
        // The runtime's BNNSGraphNetworkConfig::CompiledBNNSGraph applies the
        // upconvert mode and predefined optimizations from its config
        // (disassembly 0x62aa60); expose them for A/B against the captured
        // AM outputs.
        let environment = appleASRCachedEnvironment
        var upconvert: UInt32 = 0xFFFF_FFFF
        if let text = environment["APPLE_AM_UPCONVERT"] {
            if text.hasPrefix("0x") {
                upconvert = UInt32(text.dropFirst(2), radix: 16)
                    ?? 0xFFFF_FFFF
            } else {
                upconvert = UInt32(text) ?? 0xFFFF_FFFF
            }
        }
        let predefined = environment["APPLE_AM_PREDEF"]
            .flatMap { Int32($0) } ?? -1
        if upconvert != 0xFFFF_FFFF || predefined >= 0 {
            qnn_options_set_extra(options, upconvert, predefined)
        }
        graph = BNNSGraphCompileFromFile(milURL.path, nil, options)
        guard graph.data != nil else {
            throw NSError(domain: "BNNSAM", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "cannot compile \(milURL.path)"
            ])
        }
        context = BNNSGraphContextMake(graph)
        guard context.data != nil else {
            throw NSError(domain: "BNNSAM", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "cannot create BNNS context"
            ])
        }
        let graphValue = graph
        let count = BNNSGraphGetArgumentCount(graphValue, nil)
        var names = [UnsafePointer<CChar>?](repeating: nil, count: count)
        names.withUnsafeMutableBufferPointer { pointer in
            _ = BNNSGraphGetArgumentNames(graphValue, nil, count,
                                          pointer.baseAddress!)
        }
        let milText = (try? String(
            contentsOf: milURL, encoding: .utf8)) ?? ""
        let milShapes = Self.argumentSizes(fromMil: milText)
        var parsed: [Argument] = []
        for position in 0..<count {
            guard let namePointer = names[position] else {
                throw NSError(domain: "BNNSAM", code: 3, userInfo: [
                    NSLocalizedDescriptionKey: "unnamed argument \(position)"
                ])
            }
            let name = String(cString: namePointer)
            // MIL-parsed sizes are authoritative for both assets (verified
            // identical to the former zh hardcodes); the static table stays
            // as a defensive fallback so the zh path can only ever resolve
            // its original capture-verified sizes.
            guard let size = milShapes[name]?.size
                    ?? Self.size(for: name) else {
                throw NSError(domain: "BNNSAM", code: 4, userInfo: [
                    NSLocalizedDescriptionKey: "unknown argument \(name)"
                ])
            }
            parsed.append(Argument(name: name, size: size))
        }
        arguments = parsed
        wordpieceVocab = milShapes["wordpiece_act"]?.dims.count == 3
            ? milShapes["wordpiece_act"]!.dims[2] : 8_143
        wordpieceRows = milShapes["wordpiece_act"]?.dims.count == 3
            ? milShapes["wordpiece_act"]!.dims[1] : 4
        phoneVocab = milShapes["phone_act"]?.dims.count == 3
            ? milShapes["phone_act"]!.dims[2] : 158
        phoneRows = milShapes["phone_act"]?.dims.count == 3
            ? milShapes["phone_act"]!.dims[1] : 8
        var storage: [UnsafeMutablePointer<Float>] = []
        var raw: [bnns_graph_argument_t] = []
        for argument in parsed {
            let pointer = UnsafeMutablePointer<Float>.allocate(
                capacity: max(1, argument.size)
            )
            pointer.initialize(repeating: 0, count: max(1, argument.size))
            storage.append(pointer)
            var entry = bnns_graph_argument_t()
            entry.data_ptr = UnsafeMutableRawPointer(pointer)
            entry.data_ptr_size = max(1, argument.size)
                * MemoryLayout<Float>.stride
            raw.append(entry)
        }
        buffers = storage
        argumentsRaw = raw
        for (position, argument) in parsed.enumerated() {
            index[argument.name] = position
        }
        workspaceSize = Int(BNNSGraphContextGetWorkspaceSize(context, nil))
        workspace = workspaceSize > 0
            ? UnsafeMutableRawPointer.allocate(byteCount: workspaceSize,
                                               alignment: 64)
            : nil
        BNNSGraphContextSetArgumentType(context,
                                        BNNSGraphArgumentTypePointer)
    }

    deinit {
        BNNSGraphContextDestroy(context)
        for pointer in buffers { pointer.deallocate() }
        workspace?.deallocate()
    }

    private static func size(for name: String) -> Int? {
        if name == "feat" { return 29 * 80 }
        if name == "wp_ctx_emb" { return 1000 * 64 }
        if name == "wp_ctx_emb_mask" { return 1000 }
        if name == "wordpiece_act" { return 4 * 8_143 }
        if name == "phone_act" { return 8 * 158 }
        if name == "encoder_out" { return 4 * 512 }
        if name.contains("masks_in") || name.contains("masks_out") {
            return 128
        }
        if name.contains("offset_in") || name.contains("offset_out") {
            return 128
        }
        if name.contains("att_key_cache") {
            return 2 * 128 * 8 * 64
        }
        if name.contains("att_value_cache") {
            return name.contains("ph_") ? 2 * 64 * 8 * 128
                : 12 * 64 * 8 * 128
        }
        if name.contains("cnn_cache") {
            return name.contains("ph_") ? 2 * 512 * 1 * 7
                : 12 * 512 * 1 * 7
        }
        return nil
    }

    func reset() { chunk = 0 }

    private(set) var lastPhoneRows: [[Float]] = []

    /// Runs one 29-frame chunk and returns the wordpiece scores
    /// (4x8143 for the zh asset, wordpieceRows x wordpieceVocab otherwise).
    ///
    /// `wordpieceLimit` / `phoneLimit` are the decoder's total row counts
    /// (N = wordpiece / decodeRows, R = phone / realignRows).  The runtime
    /// clamps the streaming validity masks to these totals: `wp_masks`
    /// valid = min(4·(k+1), N), `ph_masks` valid = min(8·(k+1), R) (captured
    /// on enstress6 chunk 8: wp sum 35 = N, ph sum 70 = R, whereas the raw
    /// 4·9 / 8·9 would be 36 / 72).  Without the clamp the final flush chunk
    /// masks padding positions in, corrupting its attention and dropping the
    /// last word when content sits on the boundary (enstress6/11).
    func run(feat: [Float], wordpieceLimit: Int = .max,
             phoneLimit: Int = .max) throws -> [[Float]] {
        guard let featIndex = index["feat"], feat.count == 29 * 80 else {
            throw NSError(domain: "BNNSAM", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "bad feat"
            ])
        }
        buffers[featIndex].update(from: feat, count: feat.count)
        if let position = index["ph_offset_in"] {
            for i in 0..<128 {
                buffers[position][i] = Float(8 * chunk + i)
            }
        }
        if let position = index["wp_offset_in"] {
            for i in 0..<128 {
                buffers[position][i] = Float(4 * chunk + i)
            }
        }
        if let position = index["ph_masks_in"] {
            // Runtime places the mask starting at 128-full_period and fills
            // min(full_period, R) entries; the clamp leaves trailing zeros
            // (captured enstress6 chunk 8: start 56, 70 ones -> 56..125,
            // then 0 at 126/127).  Chunks whose full_period fits the limit
            // are last-aligned either way.
            let full = 8 * (chunk + 1)
            fill(Mask.self, buffer: buffers[position],
                 start: 128 - full, count: min(full, phoneLimit))
        }
        if let position = index["wp_masks_in"] {
            // Likewise: start 128-full_period, min(full_period, N) ones
            // (chunk 8: start 128-36=92, 35 ones -> 92..126, 0 at 127).
            let full = 4 * (chunk + 1)
            fill(Mask.self, buffer: buffers[position],
                 start: 128 - full, count: min(full, wordpieceLimit))
        }
        if let position = index["wp_ctx_emb_mask"] {
            buffers[position].update(repeating: 0, count: 1000)
            buffers[position][0] = 1
        }
        if appleASRCachedEnvironment["APPLE_ASR_AM_INPUT_DUMP"] != nil {
            // Per-chunk checksum of every graph INPUT (bit-pattern sum) so the
            // local cache/feature inputs can be diffed against the runtime's
            // bnnsx capture arg-by-arg, chunk-by-chunk.
            var line = "AMD \(chunk)"
            for (i, arg) in arguments.enumerated() {
                // Same reduction as the lldb capture's `cs`: sum of every
                // element's float bit pattern (wrapping UInt32).  The trace
                // reports `size` in bytes, so sum all `arg.size` elements.
                let n = arg.size
                var s: UInt32 = 0
                let buf = buffers[i]
                for j in 0..<n { s = s &+ buf[j].bitPattern }
                line += " \(i):\(arg.size * 4):\(s):\(arg.name)"
            }
            fputs(line + "\n", stderr)
        }
        let status = argumentsRaw.withUnsafeMutableBufferPointer { raw in
            buffers.withUnsafeMutableBufferPointer { _ in
                BNNSGraphContextExecute(context, nil, raw.count,
                                        raw.baseAddress!, workspaceSize,
                                        workspace?.assumingMemoryBound(
                                            to: CChar.self))
            }
        }
        guard status == 0 else {
            throw NSError(domain: "BNNSAM", code: 6, userInfo: [
                NSLocalizedDescriptionKey: "BNNS execute \(status)"
            ])
        }
        if appleASRCachedEnvironment["APPLE_ASR_AM_INPUT_DUMP"] != nil {
            var line = "AMDO \(chunk)"
            for (i, arg) in arguments.enumerated() {
                let n = arg.size
                var s: UInt32 = 0
                let buf = buffers[i]
                for j in 0..<n { s = s &+ buf[j].bitPattern }
                let first = (0..<min(8, n)).map { buf[$0] }
                line += " \(i):\(arg.size * 4):\(s):\(arg.name)"
                line += ":" + first.map { String(format: "%.5f", $0) }
                    .joined(separator: ",")
            }
            fputs(line + "\n", stderr)
        }
        chunk += 1
        // Feed streaming caches into the next chunk's inputs.
        for (position, argument) in arguments.enumerated()
            where argument.name.hasSuffix("_cache_out") {
            let inputName = String(argument.name.dropLast(4)) + "_in"
            if let target = index[inputName] {
                buffers[target].update(from: buffers[position],
                                       count: argument.size)
            }
        }
        guard let wordpiece = index["wordpiece_act"] else { return [] }
        var rows: [[Float]] = []
        for row in 0..<wordpieceRows {
            rows.append(Array(UnsafeBufferPointer(
                start: buffers[wordpiece] + row * wordpieceVocab,
                count: wordpieceVocab
            )))
        }
        if let phoneIndex = index["phone_act"] {
            let phoneRowCount = phoneRows
            let phoneVocabCount = phoneVocab
            var collectedPhoneRows: [[Float]] = []
            for row in 0..<phoneRowCount {
                collectedPhoneRows.append(Array(UnsafeBufferPointer(
                    start: buffers[phoneIndex] + row * phoneVocabCount,
                    count: phoneVocabCount
                )))
            }
            lastPhoneRows = collectedPhoneRows
        }
        return rows
    }

    private enum Mask { case marker }
    private func fill(_ marker: Mask.Type, buffer: UnsafeMutablePointer<Float>,
                      valid: Int) {
        buffer.update(repeating: 0, count: 128)
        for i in (128 - valid)..<128 { buffer[i] = 1 }
    }
    /// Runtime mask layout: ones in [start, start+count) (clamped to 128),
    /// not last-aligned.  Used when the validity count is clamped below the
    /// period, which leaves trailing zeros past the final fill.
    private func fill(_ marker: Mask.Type, buffer: UnsafeMutablePointer<Float>,
                      start: Int, count: Int) {
        buffer.update(repeating: 0, count: 128)
        let lower = max(0, start)
        let upper = min(128, start + count)
        if lower < upper {
            for i in lower..<upper { buffer[i] = 1 }
        }
    }
}
