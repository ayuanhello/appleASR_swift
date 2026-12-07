import Foundation

// Runs the asset's Espresso encoder MIL directly (no CoreML conversion) and
// writes the raw acoustic outputs.  Used both to validate the Swift MIL
// interpreter against captured simulator scores and to decode with the
// runtime's exact acoustic path.
//
//   MILEvaluatorProbe MODEL_DIR FEATURES.f32 START PREFIX [SILENCE]
//
// FEATURES.f32 is a row-major float32 matrix (80 columns).  START is a chunk
// start frame, or "all" to run the full utterance with the same chunk
// scheduling as AppleASR (29-frame chunks, stride 24, 20 trailing silence
// frames) and carry the streaming caches between chunks.

@main
struct MILEvaluatorProbe {
    static func main() throws {
        let arguments = CommandLine.arguments
        guard arguments.count >= 5 else {
            fputs("usage: MILEvaluatorProbe MODEL_DIR FEATURES START PREFIX "
                  + "[SILENCE]\n", stderr)
            exit(2)
        }
        let modelDir = URL(fileURLWithPath: arguments[1])
        let featuresURL = URL(fileURLWithPath: arguments[2])
        let startArg = arguments[3]
        let prefix = arguments[4]
        var silence: [Float] = []
        if arguments.count >= 6 {
            let text = try String(contentsOfFile: arguments[5], encoding: .utf8)
                .trimmingCharacters(in: CharacterSet(charactersIn: "[] \n"))
            silence = text.split(whereSeparator: \.isWhitespace).map {
                Float($0) ?? 0
            }
        }
        let milURL = modelDir.appendingPathComponent("model.mil")
        let program = try MILProgram(url: milURL)
        let raw = try Data(contentsOf: featuresURL)
        let values = raw.withUnsafeBytes { buffer in
            Array(buffer.bindMemory(to: Float.self))
        }
        let columns = 80
        let frames = values.count / columns
        fputs("features frames=\(frames)\n", stderr)
        var padded = values
        if !silence.isEmpty {
            for _ in 0..<20 { padded.append(contentsOf: silence) }
        }
        let paddedFrames = padded.count / columns

        func chunk(_ start: Int) -> [Float] {
            var chunk: [Float] = []
            for frame in start..<(start + 29) {
                if frame < paddedFrames {
                    chunk.append(contentsOf: padded[frame * columns
                        ..< (frame + 1) * columns])
                } else {
                    chunk.append(contentsOf: [Float](repeating: 0,
                                                     count: columns))
                }
            }
            return chunk
        }

        _ = MILEngine(program: program)
        _ = [
            "ph_att_key_cache", "ph_att_value_cache", "ph_cnn_cache",
            "ph_masks", "ph_offset",
            "wp_att_key_cache", "wp_att_value_cache", "wp_cnn_cache",
            "wp_masks", "wp_offset",
        ]
        var states: [String: MILTensor] = [:]
        var phOffset = 0
        var wpOffset = 0
        for input in program.inputs {
            if input.name.hasSuffix("_cache_in") || input.name == "wp_ctx_emb"
                || input.name == "ph_masks_in" || input.name == "wp_masks_in"
                || input.name == "wp_ctx_emb_mask" || input.name.hasSuffix(
                    "_offset_in") {
                states[input.name] = MILTensor(
                    dtype: input.dtype, shape: input.shape,
                    data: [Float](repeating: 0,
                                  count: input.shape.reduce(1, *))
                )
            }
        }

        var rows: [[Float]] = []
        let runAll = startArg == "all"
        var starts: [Int] = []
        if runAll {
            let env = ProcessInfo.processInfo.environment
            let step = max(1, Int(env["MIL_STRIDE"] ?? "24") ?? 24)
            var positions = Array(stride(from: 0,
                                         to: max(1, paddedFrames - 29 + 1),
                                         by: step))
            if let limit = Int(env["MIL_CHUNKS"] ?? ""), limit > 0 {
                positions = Array(positions.prefix(limit))
            }
            starts = positions
        } else {
            starts = [Int(startArg) ?? 0]
        }
        let resetCaches = ProcessInfo.processInfo.environment[
            "MIL_RESET_CACHES"] != nil
        for start in starts {
            if resetCaches && start != starts.first {
                for (name, value) in states {
                    if name.hasSuffix("_cache_in") {
                        states[name] = MILTensor(dtype: value.dtype,
                                                 shape: value.shape,
                                                 data: [Float](
                                                    repeating: 0,
                                                    count: value.data.count))
                    }
                }
            }
            let engine = MILEngine(program: program)
            for input in program.inputs {
                var data: [Float]
                if input.name == "feat" {
                    data = chunk(start)
                } else if input.name == "ph_offset_in" {
                    let extra = Float(ProcessInfo.processInfo.environment[
                        "MIL_PH_OFFSET"] ?? "") ?? Float(phOffset)
                    data = (0..<input.shape[0]).map { extra + Float($0) }
                } else if input.name == "wp_offset_in" {
                    data = (0..<input.shape[0]).map { Float(wpOffset + $0) }
                } else if input.name == "wp_ctx_emb_mask" {
                    data = [Float](repeating: 0,
                                   count: input.shape.reduce(1, *))
                    data[0] = 1
                } else if let state = states[input.name] {
                    data = state.data
                } else {
                    data = [Float](repeating: 1,
                                   count: input.shape.reduce(1, *))
                }
                engine.setInput(input.name, MILTensor(dtype: input.dtype,
                                                      shape: input.shape,
                                                      data: data))
            }
            let started = Date()
            let outputs = try engine.run()
            if ProcessInfo.processInfo.environment["MIL_PROGRESS"] != nil {
                fputs(String(format: "chunk %d run %.2fs\n", start,
                             Date().timeIntervalSince(started)), stderr)
            }
            for input in program.inputs {
                let base = input.name.replacingOccurrences(
                    of: "_in", with: "")
                if let value = outputs[base + "_out"] {
                    states[input.name] = value
                }
            }
            if let wordpiece = outputs["wordpiece_act"] {
                let dim = wordpiece.shape.last ?? 8143
                let count = wordpiece.data.count / dim
                for row in 0..<count {
                    rows.append(Array(wordpiece.data[row * dim
                        ..< (row + 1) * dim]))
                }
            }
            phOffset += 8
            wpOffset += 4
        }

        if let first = rows.first {
            let flat = rows.flatMap { $0 }
            let bits = flat.map { $0.bitPattern.littleEndian }
            try bits.withUnsafeBytes { Data($0) }.write(
                to: URL(fileURLWithPath: "\(prefix)-logits.f32"))
            fputs("wrote \(rows.count)x\(first.count) rows\n", stderr)
            // Decodable-oracle JSONL: one record per AM row, 16384 floats.
            var lines = ""
            for (index, row) in rows.enumerated() {
                var paddedRow = row
                paddedRow.append(contentsOf: [Float](repeating: -12344,
                                                     count: 16384 - row.count))
                let payload = paddedRow.map { $0.bitPattern.littleEndian }
                let base64 = payload.withUnsafeBytes {
                    Data($0).base64EncodedString()
                }
                lines += "{\"frame\": \(index), \"scores\": \"\(base64)\"}\n"
            }
            try lines.write(toFile: "\(prefix)-dec.jsonl", atomically: true,
                            encoding: .utf8)
        }
    }
}
