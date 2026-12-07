import Foundation

@main
struct HammerProbe {
    static func main() throws {

// Probe: apply the post-ITN hammer FSTs to a text and print the result.
// Reads text lines from stdin; prints hammer00 → hammer01 outputs.
let asset = URL(fileURLWithPath: CommandLine.arguments[1])
let hammer00 = try TantorFST.load(
    url: asset.appendingPathComponent("TP/postitn_hammer00.fst"))
let hammer01 = try TantorFST.load(
    url: asset.appendingPathComponent("TP/postitn_hammer01.fst"))
while let line = readLine() {
    let bytes = Array(line.utf8)
    let out0 = hammer00.apply(to: bytes)
    let out1 = out0.flatMap { hammer01.apply(to: $0) } ?? out0
    print("in : \(line)")
    print("h00 : \(out0.map { String(decoding: $0, as: UTF8.self) } ?? "<fail>")")
    print("h00+h01: \(out1.map { String(decoding: $0, as: UTF8.self) } ?? "<fail>")")
}

    }
}
