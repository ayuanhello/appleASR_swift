import Foundation

@main
struct FSTClosureProbe {
    static func main() throws {
        guard CommandLine.arguments.count >= 2 else {
            fputs("usage: FSTClosureProbe TLG [STATE]\n", stderr)
            exit(2)
        }
        let graph = try QuantizedFST(
            url: URL(fileURLWithPath: CommandLine.arguments[1])
        )
        let start = CommandLine.arguments.count >= 3
            ? Int(CommandLine.arguments[2]) ?? graph.layout.startState
            : graph.layout.startState
        var entries: [(state: Int, cost: Float, depth: Int)] = []
        var visited: Set<Int> = []
        var serial = 0
        var queue: [(Float, Int, Int, Int)] = [(0, serial, start, 0)]
        while !queue.isEmpty && entries.count < 1000 {
            queue.sort {
                $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1)
            }
            let (cost, _, state, depth) = queue.removeFirst()
            if !visited.insert(state).inserted { continue }
            entries.append((state, cost, depth))
            for arc in graph.arcs(state: state) where arc.inputLabel == 0 {
                if visited.contains(arc.destination) { continue }
                let next = cost + arc.weight
                serial += 1
                queue.append((
                    next,
                    serial,
                    arc.destination,
                    depth + 1
                ))
            }
        }
        let payload = entries.map {
            [
                "state": $0.state,
                "cost": $0.cost,
                "depth": $0.depth,
                "arc_count": graph.arcs(state: $0.state).count,
            ] as [String: Any]
        }
        FileHandle.standardOutput.write(
            try JSONSerialization.data(
                withJSONObject: [
                    "start": start,
                    "count": payload.count,
                    "entries": payload,
                ],
                options: [.prettyPrinted, .sortedKeys]
            )
        )
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}
