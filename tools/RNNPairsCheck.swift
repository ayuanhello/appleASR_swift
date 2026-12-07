import Foundation

// Batch-check the runtime's captured RecurrentNeuralDeterministicFst arc
// weights (context, label) -> weight against our BNNS QNN replica.
// Input JSON: [{"ctx":[...], "label":N, "w":F, "next":[...]}]
@main
struct RNNPairsCheck {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            print("usage: RNNPairsCheck <pairs.json> [--asset-data DIR]")
            return
        }
        let root = URL(fileURLWithPath: args[0])
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        var asset = root.appendingPathComponent(
            "models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData"
        )
        var models = root.appendingPathComponent(
            "models/CoreML-zh_CN/compiled"
        )
        if let index = args.firstIndex(of: "--asset-data") {
            asset = URL(fileURLWithPath: args[index + 1])
        }
        if let index = args.firstIndex(of: "--coreml-models") {
            models = URL(fileURLWithPath: args[index + 1])
        }
        let pairs = try JSONSerialization.jsonObject(
            with: Data(contentsOf: URL(fileURLWithPath: args[1]))
        ) as? [[String: Any]] ?? []
        let contextSize = args.dropFirst(2).compactMap { Int($0) }.first ?? 3
        let lm = try AppleQNNLM(
            asset: asset, models: models,
            contextSize: contextSize
        )
        var exact = 0
        var offByOneStep = 0
        var oovBias = 0
        var other = 0
        var maxDiff: Float = 0
        var samples: [(Int, [Int], Float, Float, Int)] = []
        for pair in pairs {
            guard let ctx = pair["ctx"] as? [Int],
                  let label = pair["label"] as? Int,
                  let runtimeWeight = pair["w"] as? Double else { continue }
            let word: Int
            if label < lm.wordMap.symbolToWord.count {
                word = Int(lm.wordMap.symbolToWord[label])
            } else {
                word = 0
            }
            guard word >= 1 else {
                samples.append((label, ctx, Float(runtimeWeight), .nan, -1))
                other += 1
                continue
            }
            let score = try lm.score(context: ctx, word: word)
            let ours = -score
            let diff = ours - Float(runtimeWeight)
            if word == 1 {
                // OOV path: the runtime adds the model's OOV bias
                // (12.068969 = ln(174376)); our replica scores the raw
                // sentinel word without it.
                oovBias += 1
            } else if diff == 0 {
                exact += 1
            } else if abs(diff) <= 0.0078125 * 1.01 {
                offByOneStep += 1
            } else {
                other += 1
            }
            if abs(diff) > abs(maxDiff) { maxDiff = diff }
            if samples.count < 1000 {
                samples.append((label, ctx, Float(runtimeWeight), ours, word))
            }
        }
        print("total=\(pairs.count) exact=\(exact) step=\(offByOneStep) "
            + "oov=\(oovBias) other=\(other) maxDiff=\(maxDiff)")
        let showMismatch = CommandLine.arguments.contains("--show")
        if showMismatch {
            for (label, ctx, runtime, ours, word) in samples
            where ours != runtime {
                print("label=\(label) word=\(word) ctx=\(ctx) "
                    + "runtime=\(runtime) ours=\(ours) "
                    + "diff=\(ours - runtime)")
            }
        }
    }
}
