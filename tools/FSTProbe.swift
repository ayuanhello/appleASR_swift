import Foundation

@main
struct FSTProbe {
    static func main() throws {
        guard CommandLine.arguments.count >= 2 else {
            fputs("usage: FSTProbe FST\n", stderr)
            exit(2)
        }
        let started = ProcessInfo.processInfo.systemUptime
        let graph = try QuantizedFST(
            url: URL(fileURLWithPath: CommandLine.arguments[1])
        )
        let state = CommandLine.arguments.count >= 3
            ? Int(CommandLine.arguments[2]) ?? graph.layout.startState
            : graph.layout.startState
        let requestedLabels: Set<Int> = {
            guard let index = CommandLine.arguments.firstIndex(of: "--labels")
            else { return [] }
            return Set(
                CommandLine.arguments.dropFirst(index + 1).compactMap(Int.init)
            )
        }()
        if CommandLine.arguments.contains("--arc") {
            let index = CommandLine.arguments.firstIndex(of: "--arc")!
            for chunk in CommandLine.arguments.dropFirst(index + 1) {
                if chunk.hasPrefix("--") { break }
                for pair in chunk.split(separator: ",") {
                let parts = pair.split(separator: ":")
                guard parts.count == 2, let st = Int(parts[0]),
                      let label = Int(parts[1]) else { continue }
                if let a = graph.deterministicArc(state: st, label: label) {
                    print("arc state=\(st) label=\(label) -> "
                        + "dest=\(a.destination) weight=\(a.weight)")
                } else {
                    print("arc state=\(st) label=\(label) -> nil")
                }
                }
            }
            return
        }
        let arcs = graph.arcs(state: state)
        let allLabels = graph.inputLabels()
        let deterministicLabels: [Int] = {
            guard let index = CommandLine.arguments.firstIndex(of: "--det")
            else { return [] }
            return CommandLine.arguments
                .dropFirst(index + 1)
                .compactMap(Int.init)
        }()
        var labelCounts: [String: Int] = [:]
        var outputCounts: [String: Int] = [:]
        for arc in arcs {
            labelCounts[String(arc.inputLabel), default: 0] += 1
            outputCounts[String(arc.outputLabel), default: 0] += 1
        }
        let epsilonDestinations = arcs.filter {
            $0.inputLabel == 0
        }.map { $0.destination }
        let result: [String: Any] = [
            "type": graph.layout.fstType,
            "start_state": graph.layout.startState,
            "queried_state": state,
            "states": graph.layout.numStates,
            "arcs": graph.layout.numArcs,
            "state_offset": graph.layout.stateOffset,
            "arc_offset": graph.layout.arcOffset,
            "final_offset": graph.layout.finalOffset,
            "weight_scale": graph.layout.weightScale,
            "weight_rate": graph.layout.weightRate,
            "weight_bits": graph.layout.weightBits,
            "weight_mask": graph.layout.weightMask,
            "final_states": graph.finals.count,
            "start_arcs": arcs.count,
            "queried_arcs": arcs.count,
            "queried_label_counts": labelCounts,
            "queried_output_counts": outputCounts,
            "requested_label_arcs": arcs.enumerated().compactMap {
                index, arc -> [String: Any]? in
                guard requestedLabels.contains(arc.inputLabel) else { return nil }
                return [
                    "index": index,
                    "input": arc.inputLabel,
                    "output": arc.outputLabel,
                    "destination": arc.destination,
                    "weight": arc.weight,
                ]
            },
            "has_start_blank_arc": arcs.contains {
                $0.inputLabel == 8192
            },
            "epsilon_arcs": arcs.filter { $0.inputLabel == 0 }.count,
            "epsilon_destinations": epsilonDestinations,
            "has_784": allLabels.contains(784),
            "has_785": allLabels.contains(785),
            "has_8168": allLabels.contains(8168),
            "has_8169": allLabels.contains(8169),
            "has_1": allLabels.contains(1),
            "min_input_label": allLabels.min() ?? -1,
            "max_input_label": allLabels.max() ?? -1,
            "all_arcs": (CommandLine.arguments.contains("--all")
                ? arcs.map {
                    [
                        "input": $0.inputLabel,
                        "output": $0.outputLabel,
                        "destination": $0.destination,
                        "weight": $0.weight,
                    ] as [String: Any]
                }
                : []),
            "deterministic_arcs": deterministicLabels.compactMap {
                label -> [String: Any]? in
                guard let arc = graph.deterministicArc(
                    state: state,
                    label: label
                ) else { return nil }
                return [
                    "label": label,
                    "destination": arc.destination,
                    "weight": arc.weight,
                ]
            },
            "load_seconds": ProcessInfo.processInfo.systemUptime - started,
        ]
        FileHandle.standardOutput.write(
            try JSONSerialization.data(
                withJSONObject: result,
                options: [.prettyPrinted, .sortedKeys]
            )
        )
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}
