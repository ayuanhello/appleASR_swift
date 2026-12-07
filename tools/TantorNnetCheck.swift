import Foundation

@main struct TantorNnetCheck {
    struct MatrixView {
        let rows: Int
        let cols: Int
        let stride: Int
        let ints: [Int]
        let floats: [Double]
    }

    static func matrixView(_ object: [String: Any]) -> MatrixView? {
        guard let rows = object["rows"] as? Int,
              let cols = object["cols"] as? Int,
              let stride = object["stride"] as? Int,
              let ints = object["ints"] as? [Int] else { return nil }
        let floats = (object["data"] as? [Double]) ?? []
        return MatrixView(
            rows: rows, cols: cols, stride: stride,
            ints: ints, floats: floats
        )
    }

    static func idValue(_ raw: Int) -> Int {
        Int(Float(bitPattern: UInt32(bitPattern: Int32(truncatingIfNeeded: raw))))
    }

    static func inputs(from matrix: MatrixView) -> [(Int, [Int])] {
        var result: [(Int, [Int])] = []
        for row in 0..<matrix.rows {
            let base = row * matrix.stride
            guard base + matrix.cols <= matrix.ints.count else { break }
            let wordId = idValue(matrix.ints[base])
            var features: [Int] = []
            for column in 1..<matrix.cols {
                let value = idValue(matrix.ints[base + column])
                if value >= 0 { features.append(value) }
            }
            result.append((wordId, features))
        }
        return result
    }

    static func tanhValue(_ value: Float) -> Float {
        (exp(value) - exp(-value)) / (exp(value) + exp(-value))
    }

    static func main() throws {
        let arguments = CommandLine.arguments
        guard arguments.count > 2 else {
            print("usage: TantorNnetCheck <asset> <trace.jsonl>")
            return
        }
        let asset = URL(fileURLWithPath: arguments[1])
        let trace = URL(fileURLWithPath: arguments[2])
        let config = try TantorITNConfig.load(asset: asset)
        let nnet = try TantorNnet.load(url: config.nnetFile)
        let classifier = TantorClassifier(nnet: nnet)
        let vocab = try TantorAssets.loadVocab(config.sourceVocab)
        let extractor = try TantorFeatureExtractor(
            tables: try TantorAssets.loadFeatureTables(config.featureIDFile),
            vocab: vocab,
            regexFeatures: try TantorAssets.loadRegexFeatures(
                config.doubleRegexFeatFile)
        )
        let content = try String(contentsOf: trace, encoding: .utf8)
        var currentInputs: [(Int, [Int])] = []
        var affineCount = 0
        var checked = 0
        var matched = 0
        var featureChecked = 0
        for line in content.split(separator: "\n") {
            guard let data = line.data(using: .utf8),
                  let object = try JSONSerialization.jsonObject(with: data)
                    as? [String: Any],
                  let event = object["event"] as? String else {
                continue
            }
            if event == "inferenceInput",
               let matrix = object["matrix"] as? [String: Any],
               let view = matrixView(matrix) {
                currentInputs = inputs(from: view)
                // Feature-matrix validation.
                if view.rows < 53, view.rows > 0, view.cols <= 64 {
                    var mismatches = 0
                    for row in 0..<view.rows {
                        let word = vocab.words[currentInputs[row].0]
                        let rebuilt = extractor.row(for: word)
                        var expected = [rebuilt.0]
                        expected.append(contentsOf: rebuilt.1)
                        if rebuilt.1.isEmpty { expected.append(0) }
                        let base = row * view.stride
                        var ok = true
                        for column in 0..<view.cols {
                            let captured = idValue(view.ints[base + column])
                            let wanted = column < expected.count
                                ? expected[column] : -1
                            if captured != wanted { ok = false; break }
                        }
                        if !ok { mismatches += 1 }
                    }
                    featureChecked += 1
                    if mismatches > 0 {
                        print("features rows=\(view.rows) mismatched=\(mismatches)")
                    }
                }
                continue
            }
            if event == "affineInput",
               let matrix = object["matrix"] as? [String: Any],
               let view = matrixView(matrix),
               view.rows == currentInputs.count, view.rows > 0,
               view.stride >= 256 {
                let hidden = try classifier.hiddenRows(rows: currentInputs)
                affineCount += 1
                var target = hidden
                if affineCount % 2 == 0,
                   case .affine(let firstAffine) = nnet.components[2] {
                    target = hidden.map {
                        firstAffine.apply($0).map { tanhValue($0) }
                    }
                }
                var worst: Float = 0
                var worstFirst: Float = 0
                var worstSecond: Float = 0
                for row in 0..<view.rows {
                    for column in 0..<min(target[row].count, 256) {
                        let captured = Float(view.floats[row * view.stride
                                                         + column])
                        let diff = abs(target[row][column] - captured)
                        worst = max(worst, diff)
                        if column < 128 { worstFirst = max(worstFirst, diff) }
                        else { worstSecond = max(worstSecond, diff) }
                    }
                }
                print("affineInput rows=\(view.rows) hiddenDiff=\(worst) firstHalf=\(worstFirst) secondHalf=\(worstSecond)")
                if checked == 0 && view.rows >= 2 {
                    let hidden = try classifier.hiddenRows(rows: currentInputs)
                    for row in 0..<2 {
                        let ours = (0..<5).map { hidden[row][$0] }
                        let capt = (0..<5).map {
                            Float(view.floats[row * view.stride + $0])
                        }
                        print("  row\(row) ours=\(ours) capt=\(capt)")
                    }
                }
                continue
            }
            if event == "inference",
               let labels = object["labels"] as? [Int],
               !currentInputs.isEmpty, labels.count >= currentInputs.count {
                let predicted = try classifier.classify(rows: currentInputs)
                checked += 1
                var matches = 0
                var differences: [String] = []
                for row in 0..<currentInputs.count {
                    if predicted[row] == labels[row] {
                        matches += 1
                    } else {
                        differences.append(
                            "row\(row) expected=\(labels[row]) got=\(predicted[row])")
                    }
                }
                print("labels rows=\(currentInputs.count) matches=\(matches)/\(currentInputs.count)")
                if !differences.isEmpty {
                    print("  " + differences.prefix(6).joined(separator: ", "))
                }
                if matches == currentInputs.count { matched += 1 }
                continue
            }
        }
        print("checked=\(checked) fullyMatched=\(matched) featureMatrices=\(featureChecked)")
    }
}
