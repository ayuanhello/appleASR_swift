import Foundation

// Probes QuantizedFST.deterministicArc (the lookup our decoder uses, which
// includes the FST's backoff handling) for specific (state,label) pairs.
// usage: FSTArcProbe <fst> <state:label,state:label,...>
@main struct FSTArcProbe {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count > 2 else {
            print("usage: FSTArcProbe <fst> <state:label,...>")
            return
        }
        let fst = try QuantizedFST(url: URL(fileURLWithPath: args[1]))
        print("states=\(fst.layout.numStates) start=\(fst.layout.startState)")
        for pair in args[2].split(separator: ",") {
            let parts = pair.split(separator: ":")
            guard parts.count == 2, let state = Int(parts[0]),
                  let label = Int(parts[1]) else { continue }
            let arc = fst.deterministicArc(state: state, label: label)
            if let arc {
                print("state=\(state) label=\(label) -> dest=\(arc.destination) "
                      + "weight=\(arc.weight)")
            } else {
                print("state=\(state) label=\(label) -> nil")
            }
        }
    }
}
