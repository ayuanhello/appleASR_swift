import Foundation

@main
struct TLGArcs {
    static func main() throws {
        guard CommandLine.arguments.count >= 3 else {
            fputs("usage: TLGArcs TLG state [state...]\n", stderr)
            exit(2)
        }
        let graph = try QuantizedFST(
            url: URL(fileURLWithPath: CommandLine.arguments[1])
        )
        if let rangeIndex = CommandLine.arguments.firstIndex(of: "--syms") {
            let symbols = try AppleQNNLM.sharedWordMapValue(
                for: URL(fileURLWithPath: CommandLine.arguments[1])
                    .deletingLastPathComponent()
                    .deletingLastPathComponent()
                    .deletingLastPathComponent()
            ).symbols
            let args = CommandLine.arguments.dropFirst(rangeIndex + 1)
                .compactMap(Int.init).sorted()
            for id in args {
                print("sym \(id): [\(symbols.count > id ? symbols[id] : "?")]")
            }
            return
        }
        for chunk in CommandLine.arguments.dropFirst(2) {
            guard let state = Int(chunk) else { continue }
            let arcs = try graph.arcs(state: state)
            let epsilon = arcs.filter { $0.inputLabel == 0 }
            print("state \(state): total=\(arcs.count) epsilon=\(epsilon.count) "
                + "emitting=\(arcs.count - epsilon.count)")
            for arc in arcs {
                print("  il=\(arc.inputLabel) ol=\(arc.outputLabel) "
                    + "w=\(arc.weight) dest=\(arc.destination)")
            }
        }
    }
}
