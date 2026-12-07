import Foundation

// Compares the runtime's captured QNN msg_output scores (penultimate + unit
// -> score, dumped by tools/CutoffTrace.py `qnnio` events) with our BNNS
// execution of the same model/function on the identical inputs.  A bit-exact
// match here means our LM score head is a faithful replica; any residual
// error then lives in the penultimate computation (context/FOFE assembly).
@main struct QNNScoreCheck {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count > 2 else {
            print("usage: QNNScoreCheck <mil-path> <qnn_io.json>")
            return
        }
        let mil = URL(fileURLWithPath: args[1])
        let records = try JSONSerialization.jsonObject(
            with: Data(contentsOf: URL(fileURLWithPath: args[2])),
            options: []
        ) as? [[String: Any]] ?? []
        let qnn = try BNNSQNN(milURL: mil)
        var checked = 0
        var exact = 0
        var worst: Double = 0
        for record in records {
            guard let penHex = record["pen"] as? String,
                  let unitValue = record["unit"] as? Double,
                  let scoreValue = record["score"] as? Double else {
                continue
            }
            let penData = try dataFromHex(penHex)
            guard penData.count >= 1024 else { continue }
            let pen = penData.withUnsafeBytes { buffer in
                Array(buffer.bindMemory(to: Float.self).prefix(256))
            }
            let ours = try qnn.score(penultimate: pen, unit: Float(unitValue))
            let delta = abs(Double(ours) - scoreValue)
            checked += 1
            if delta == 0 { exact += 1 }
            if delta > worst { worst = delta }
        }
        print("checked=\(checked) bitexact=\(exact) worst=\(worst)")
        if let unitText = ProcessInfo.processInfo.environment["QNN_UNIT"],
           let unit = Float(unitText), let first = records.first,
           let penHex = first["pen"] as? String {
            let pen = try dataFromHex(penHex).withUnsafeBytes { buffer in
                Array(buffer.bindMemory(to: Float.self).prefix(256))
            }
            let ours = try qnn.score(penultimate: pen, unit: unit)
            print("unit \(unit) score with first pen = \(ours)")
        }
        // Penultimate gate over the captured msg_context id sequences: every
        // runtime penultimate in the trace must be reproduced by one of our
        // msg_context runs for the captured context ids.
        if let ctxRecords = try? JSONSerialization.jsonObject(
            with: Data(contentsOf: URL(fileURLWithPath:
                ProcessInfo.processInfo.environment["QNN_CTX"] ?? "")),
            options: []) as? [[String: Any]] {
            var runtimePens: [[Float]] = []
            for record in records {
                guard let penHex = record["pen"] as? String else { continue }
                let pen = try dataFromHex(penHex).withUnsafeBytes { buffer in
                    Array(buffer.bindMemory(to: Float.self).prefix(256))
                }
                if !runtimePens.contains(where: { $0 == pen }) {
                    runtimePens.append(pen)
                }
            }
            var matched = 0
            var total = 0
            for ctxRecord in ctxRecords {
                guard let ctx = ctxRecord["ctx"] as? [Int] else { continue }
                total += 1
                let ours = try qnn.penultimateFor(
                    context: ctx.map { Float($0) })
                if runtimePens.contains(where: { $0 == ours }) { matched += 1 }
            }
            print("penultimate contexts matched=\(matched)/\(total) "
                + "runtimePens=\(runtimePens.count)")
        }
        // Penultimate gate: the first captured msg_output penultimate belongs
        // to the initial context [2] (the runtime's msg_context calls are
        // [2], [2,3], [2,12533], ... in order).  Compare our msg_context
        // output for [2] against it.
        if let first = records.first,
           let penHex = first["pen"] as? String {
            let target = try dataFromHex(penHex).withUnsafeBytes { buffer in
                Array(buffer.bindMemory(to: Float.self).prefix(256))
            }
            let ours = try qnn.penultimateFor(context: [2])
            var worstPen: Double = 0
            var penExact = 0
            for i in 0..<min(target.count, ours.count) {
                let delta = abs(Double(ours[i]) - Double(target[i]))
                if delta == 0 { penExact += 1 }
                if delta > worstPen { worstPen = delta }
            }
            print("penultimate ctx=[2] exact=\(penExact)/256 worst=\(worstPen)")
        }
    }

    static func dataFromHex(_ hex: String) throws -> Data {
        var data = Data(capacity: hex.count / 2)
        var index = hex.startIndex
        while index < hex.endIndex {
            let next = hex.index(index, offsetBy: 2)
            guard let byte = UInt8(hex[index..<next], radix: 16) else {
                throw NSError(domain: "hex", code: 1)
            }
            data.append(byte)
            index = next
        }
        return data
    }
}
