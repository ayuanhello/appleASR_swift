import Foundation

@main
struct FbankCProbe {
    static func main() throws {
        let arguments = CommandLine.arguments
        guard arguments.count >= 3 else { exit(2) }
        let data = try Data(contentsOf: URL(fileURLWithPath: arguments[1]))
        var offset = 12
        var samples: [Int16] = []
        while offset + 8 <= data.count {
            let id = String(bytes: data[offset..<(offset + 4)], encoding: .ascii) ?? ""
            let size = Int(data.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: offset + 4, as: UInt32.self)
            })
            if id == "data" {
                let raw = data[(offset + 8)..<(offset + 8 + size)]
                samples = raw.withUnsafeBytes { buffer in
                    Array(buffer.bindMemory(to: Int16.self))
                }
                break
            }
            offset += 8 + size + (size & 1)
        }
        if let path = ProcessInfo.processInfo.environment["MEL_FROM_POWER"],
           arguments.count >= 3 {
            let powerData = try Data(contentsOf: URL(fileURLWithPath: path))
            let power = powerData.withUnsafeBytes { buffer in
                Array(buffer.bindMemory(to: Float.self))
            }
            let fb = kaldi_fbank_create()
            var out = [Float](repeating: 0, count: 80)
            power.withUnsafeBufferPointer { p in
                out.withUnsafeMutableBufferPointer { o in
                    kaldi_fbank_mel_from_power(fb, p.baseAddress!, o.baseAddress!)
                }
            }
            let bits = out.map { $0.bitPattern.littleEndian }
            try bits.withUnsafeBytes { Data($0) }.write(to: URL(fileURLWithPath: arguments[2]))
            exit(0)
        }
        let fb = kaldi_fbank_create()
        kaldi_fbank_reset()
        let frames = samples.count < 400 ? 0 : (samples.count - 400) / 160 + 1
        let limit = arguments.count >= 4 ? min(frames, Int(arguments[3]) ?? frames) : frames
        var out = [Float](repeating: 0, count: limit * 80)
        samples.withUnsafeBufferPointer { buf in
            out.withUnsafeMutableBufferPointer { o in
                for frame in 0..<limit {
                    kaldi_fbank_frame(fb, buf.baseAddress!, Int32(samples.count),
                                      Int32(frame * 160), o.baseAddress! + frame * 80)
                }
            }
        }
        let bits = out.map { $0.bitPattern.littleEndian }
        try bits.withUnsafeBytes { Data($0) }.write(to: URL(fileURLWithPath: arguments[2]))
        fputs("frames=\(limit)\n", stderr)
    }
}
