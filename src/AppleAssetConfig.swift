// Parser for the asset's decoder configuration (AppleDecoderConfig): beam,
// lattice-beam, max/min-active, prune interval, lm-weight, context size, big-G
// lane file lists, etc.  Reads the runtime's own config so the decoder uses
// asset-defined values instead of hard-coded constants.
import Foundation

func readLines(_ url: URL) throws -> [String] {
    try String(contentsOf: url, encoding: .utf8)
        .split(whereSeparator: \.isNewline)
        .map(String.init)
}

struct AppleDecoderConfig {
    let beam: Float
    let maxActive: Int
    let minActiveV2: Int
    let beamDelta: Float
    let latticeBeam: Float
    let pruneInterval: Int
    let pruneScale: Float
    let lmWeight: Float
    let contextSize: Int
    let emptyHypCost: Float
    // supported-lme-template-list: the class labels served by the LME
    // component.  The runtime constructs RecurrentNeuralDeterministicFst
    // with exactly this label set and returns no arc (kaldi GetArc -> false)
    // for any label in it, so the QNNLM component drops those arcs.
    let lmeTemplates: [String]
    // lattice-lm-rescore stage (post-search rescoring): am-scale 3.0 and
    // rnnlm-max-context-size 7 in this asset.
    let rescoreAmScale: Float
    let rescoreContextSize: Int
    // Rescoring stage lattice-beam: bounds which first-pass paths take part
    // in rescoring (lattice-lm-rescore config: 5).
    let rescoreLatticeBeam: Float
    // Decoder stage "small-lm-prune-beam-diff" (5.0): the margin subtracted
    // from the acoustic+graph lower bound before an expansion arc is
    // rejected without consulting the LM (ProcessEmitting 0x3f2890).
    let smallLmPruneBeamDiff: Float
    // en_US assets add big-g-fst-file-list/weight-list: additional G lanes
    // interpolated with the main Gneg+QNN lane in probability space
    // (capture-verified: W = -ln(0.94*exp(-(Gneg+QNN))
    //   + 0.01*exp(-vccom) + 0.05*exp(-1shot)), with zh_CN's weight-1 single
    // lane degenerating to the linear Gneg+QNN form).
    let bigGFiles: [String]
    let bigGWeights: [Float]
    // matrix-scaled-mapped ilabel-score-file (internal LM subtraction):
    // per-label offsets added to the raw acoustic score before the -12 clip
    // and 2.0 scale.  en_US only; zh_CN has no such key.
    let ilabelScoresFile: String
    let ilabelScoresActive: Bool

    static func dictation(asset: URL) throws -> AppleDecoderConfig {
        let manifestURL = asset.appendingPathComponent("mini.json")
        let data = try Data(contentsOf: manifestURL)
        guard let root = try JSONSerialization.jsonObject(with: data)
                as? [String: Any],
              let recognizers = root["recognizers"] as? [String: Any],
              let decoders = root["decoders"] as? [String: Any] else {
            throw FSTError.invalid("invalid mini.json")
        }

        let selected = recognizers.compactMap {
            key, value -> (String, String)? in
            let fields = key.split(separator: "::")
                .map {
                    $0.trimmingCharacters(in: .whitespaces)
                }
            guard fields.count >= 2, fields[1] == "Dictation",
                  fields[0].split(separator: "|").contains("16000"),
                  let value = value as? String else { return nil }
            let parts = value.split(separator: "::").map {
                $0.trimmingCharacters(in: .whitespaces)
            }
            guard parts.count >= 3 else { return nil }
            return (key, parts[2])
        }
        // Some assets (en_US) add a `:: true` Dictation variant that maps to
        // the atypical decoder (min-active-v2=120).  The default preset is
        // the plain `:: *` entry (msg-conformer); zh_CN has only that one.
        // Prefer it deterministically over dictionary-iteration order.
        let chosen = selected.first { key, _ in
            let fields = key.split(separator: "::")
                .map { $0.trimmingCharacters(in: .whitespaces) }
            return fields.count >= 5 && fields[4] == "*"
        } ?? selected.first
        guard let chosen,
              let decoderStages = decoders[chosen.1] as? [String: Any],
              let stage = decoderStages["lattice-biglm-lme-faster"]
                as? [String: Any] else {
            throw FSTError.invalid("Dictation decoder missing")
        }

        func number(_ names: [String], _ fallback: Float) -> Float {
            for name in names {
                if let value = stage[name] as? NSNumber {
                    return value.floatValue
                }
                if let value = stage[name] as? String,
                   let parsed = Float(value) {
                    return parsed
                }
            }
            return fallback
        }
        let beam = number(["beam"], 13)
        let maxActive = Int(number(["max-active"], 1000))
        let minActiveV2Raw = Int(number(["min-active-v2"], 0))
        let minActiveLegacy = Int(number(["min-active"], 0))
        let minActiveV2 = minActiveV2Raw == 0
            ? minActiveLegacy
            : minActiveV2Raw
        let beamDelta = number(["beam-delta"], 0.5)
        let latticeBeam = number(["lattice-beam"], 5)
        let smallLmPruneBeamDiff = number(
            ["small-lm-prune-beam-diff"], 5
        )
        let pruneInterval = Int(number(["prune-interval"], 10))
        let pruneScale = number(["prune-scale"], 0.1)
        let lmWeight = number(["big-g-nnet-weight-list"], 0.9)
        let contextSize = Int(
            number(["rnnlm-max-context-size"], 3)
        )
        let emptyHypCost = number(
            ["rnnlm-empty-hyp-cost"],
            3
        )
        let bigGFiles = (stage["big-g-fst-file-list"] as? String ?? "")
            .split(separator: ",")
            .map { String($0.trimmingCharacters(in: .whitespaces)) }
            .filter { !$0.isEmpty }
        let bigGWeights = (stage["big-g-fst-weight-list"] as? String ?? "")
            .split(separator: ",")
            .compactMap { Float($0.trimmingCharacters(in: .whitespaces)) }
        var ilabelScoresFile = ""
        var ilabelScoresActive = false
        if let decodables = root["decodables"] as? [String: Any],
           let conformerMsg = decodables["conformer-msg"] as? [String: Any],
           let scaledMapped = conformerMsg["matrix-scaled-mapped"]
                as? [String: Any] {
            if let file = scaledMapped["ilabel-score-file"] as? String {
                ilabelScoresFile = file
            }
            if let active = scaledMapped["internal-lm-substraction"] as? Bool {
                ilabelScoresActive = active
            }
        }
        let lmeTemplates = (stage["supported-lme-template-list"]
            as? String ?? "")
            .split(separator: ",")
            .map {
                $0.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            .filter { !$0.isEmpty }
        var rescoreScale: Float = 3
        var rescoreContext: Int = 7
        var rescoreBeam: Float = 5
        if let rescore = decoderStages["lattice-lm-rescore"]
            as? [String: Any] {
            if let value = rescore["am-scale"] as? NSNumber {
                rescoreScale = value.floatValue
            }
            if let value = rescore["rnnlm-max-context-size"] as? NSNumber {
                rescoreContext = value.intValue
            }
            if let value = rescore["lattice-beam"] as? NSNumber {
                rescoreBeam = value.floatValue
            }
        }
        return AppleDecoderConfig(
            beam: beam,
            maxActive: maxActive,
            minActiveV2: minActiveV2,
            beamDelta: beamDelta,
            latticeBeam: latticeBeam,
            pruneInterval: pruneInterval,
            pruneScale: pruneScale,
            lmWeight: lmWeight,
            contextSize: contextSize,
            emptyHypCost: emptyHypCost,
            lmeTemplates: lmeTemplates,
            rescoreAmScale: rescoreScale,
            rescoreContextSize: rescoreContext,
            rescoreLatticeBeam: rescoreBeam,
            smallLmPruneBeamDiff: smallLmPruneBeamDiff,
            bigGFiles: bigGFiles,
            bigGWeights: bigGWeights,
            ilabelScoresFile: ilabelScoresFile,
            ilabelScoresActive: ilabelScoresActive
        )
    }
}

func readWordBoundaryKinds(_ url: URL) throws -> [Int: String] {
    let text = try String(contentsOf: url, encoding: .utf8)
    var result: [Int: String] = [:]
    for line in text.split(whereSeparator: \.isNewline) {
        let fields = line.split(whereSeparator: \.isWhitespace)
        guard fields.count >= 2, let label = Int(fields[0]) else {
            continue
        }
        result[label] = String(fields[1])
    }
    return result
}

func readWordBoundaryKinds(
    asset: URL,
    path: String
) throws -> [Int: String] {
    try readWordBoundaryKinds(asset.appendingPathComponent(path))
}
