import Foundation

// Computes frames with the Kaldi-faithful frontend and writes raw float32
// (80 columns), matching AppleASR --features-output.

@main
struct FbankProbe {
    static func main() throws {
        guard CommandLine.arguments.count >= 3 else {
            fputs("usage: FbankProbe WAV OUT.f32 [FRAMES]\n", stderr)
            exit(2)
        }
        let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
        // Minimal RIFF PCM16 parser.
        var offset = 12
        var samples: [Int16] = []
        var found = false
        while offset + 8 <= data.count {
            let id = String(bytes: data[offset..<(offset + 4)], encoding: .ascii) ?? ""
            let size = Int(data.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: offset + 4, as: UInt32.self)
            })
            if id == "data" {
                let raw = data[(offset + 8)..<(offset + 8 + size)]
                samples = raw.withUnsafeBytes { buffer in
                    let pointer = buffer.bindMemory(to: Int16.self)
                    return Array(pointer)
                }
                found = true
                break
            }
            offset += 8 + size + (size & 1)
        }
        guard found else { throw NSError(domain: "fbank", code: 1) }
        let options = KaldiFbankOptions()
        let fbank = KaldiFbank(options: options)
        let frames = samples.count < options.windowSize ? 0
            : (samples.count - options.windowSize) / options.shift + 1
        let limit = CommandLine.arguments.count >= 4
            ? min(frames, Int(CommandLine.arguments[3]) ?? frames) : frames
        var output: [Float] = []
        output.reserveCapacity(limit * options.numBins)
        for frame in 0..<limit {
            output.append(contentsOf: fbank.frame(samples, start: frame * options.shift))
        }
        let bits = output.map { $0.bitPattern.littleEndian }
        try bits.withUnsafeBytes { Data($0) }.write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
        fputs("frames=\(limit) bins=\(options.numBins)\n", stderr)
    }
}
