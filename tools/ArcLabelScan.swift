import Foundation

// Dumps the TLG's distinct input labels and cross-references them with the
// captured label->pdf map (label_pdf_map.i32) and the final.mdl triples, so the
// arc-label namespace can be compared against both mapping hypotheses.
@main
struct ArcLabelScan {
    static func main() throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard args.count >= 2 else {
            fputs("usage: ArcLabelScan <tlg.fst> <label_pdf_map.i32>\n", stderr)
            exit(2)
        }
        let fst = try QuantizedFST(
            url: URL(fileURLWithPath: args[0])
        )
        let mapData = try Data(contentsOf: URL(fileURLWithPath: args[1]))
        let map = mapData.withUnsafeBytes { buffer in
            Array(buffer.bindMemory(to: Int32.self))
        }
        var labelCount: [Int: Int] = [:]
        for state in 0..<fst.layout.numStates {
            for arc in fst.arcs(state: state) where arc.inputLabel > 0 {
                labelCount[arc.inputLabel, default: 0] += 1
            }
        }
        let labels = labelCount.keys.sorted()
        print("states=\(fst.layout.numStates) distinctLabels=\(labels.count)")
        print("labelMin=\(labels.first ?? -1) labelMax=\(labels.last ?? -1)")
        var pdfs = Set<Int>()
        for label in labels where label < map.count {
            pdfs.insert(Int(map[label]))
        }
        print("distinctPdf=\(pdfs.count) pdfMax=\(pdfs.max() ?? -1)")
        // Show the encoding structure: for each label, the pdf under the
        // captured map vs the transition implied by (l+1)/2 and l%period.
        let maxTransition = 16285
        let period = maxTransition + 1
        var consistent = 0
        var inconsistent = 0
        var shown = 0
        for label in labels {
            guard label < map.count else { continue }
            let pdf = Int(map[label])
            let halfTransition = (label + 1) / 2
            let modTransition = label % period
            let halfOK = halfTransition <= maxTransition
                && pdf >= 0
                && modTransition <= maxTransition
            _ = halfOK
            let halfIsPdfRange = pdf == halfTransition || pdf == halfTransition - 1
                || pdf == halfTransition + 1
            if halfIsPdfRange { consistent += 1 } else { inconsistent += 1 }
            if shown < 0 {
                print("L \(label) pdf=\(pdf) halfT=\(halfTransition) modT=\(modTransition)")
                shown += 1
            }
        }
        print("half-consistent=\(consistent) inconsistent=\(inconsistent)")
        // Distribution: labels that are (even,odd) pairs
        var even = 0
        var odd = 0
        for label in labels {
            if label % 2 == 0 { even += 1 } else { odd += 1 }
        }
        print("evenLabels=\(even) oddLabels=\(odd)")
        // Show first 60 labels with pdf values
        var line = ""
        for label in labels.prefix(60) {
            let pdf = label < map.count ? Int(map[label]) : -999
            line += "\(label)->\(pdf) "
        }
        print(line)
        // Labels around the 一\digit zone
        for label in labels where (label >= 190 && label <= 210)
            || (label >= 395 && label <= 410) || (label >= 545 && label <= 555) {
            let pdf = label < map.count ? Int(map[label]) : -999
            print("zone L=\(label) pdf=\(pdf) count=\(labelCount[label] ?? 0)")
        }
    }
}
