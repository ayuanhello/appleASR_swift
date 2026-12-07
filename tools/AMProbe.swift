import Foundation

// Runs our BNNSAM on one 29x80 feature window (raw float32) so its outputs
// can be compared with the simulator's captured BNNS execute buffers.
@main struct AMProbe {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count > 1 else {
            print("usage: AMProbe <feat.bin>")
            return
        }
        let model = args[1]
        let data = try Data(contentsOf: URL(fileURLWithPath: args.count > 2
            ? args[2] : "/tmp/feat_chunk0.bin"))
        var feat = [Float](repeating: 0, count: data.count / 4)
        data.withUnsafeBytes { buffer in
            feat = Array(buffer.bindMemory(to: Float.self))
        }
        let am = try BNNSAcousticModel(milURL: URL(fileURLWithPath: model))
        let rows = try am.run(feat: feat)
        print("rows=\(rows.count) cols=\(rows.first?.count ?? 0)")
        for (index, row) in rows.enumerated() {
            print("row\(index) first8=", row.prefix(8).map { round($0 * 1e6) / 1e6 })
        }
    }
}
