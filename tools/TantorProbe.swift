import Foundation

@main struct TantorProbe {
    static func main() throws {
        let asset = URL(fileURLWithPath: CommandLine.arguments.count > 1
            ? CommandLine.arguments[1]
            : "models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData")
        let config = try TantorITNConfig.load(asset: asset)
        print("config chunk=\(config.chunkLength)/\(config.chunkOverlap)"
            + " maxFeats=\(config.maxNumFeats)"
            + " tokenBoundary=\(config.tokenBoundaryID)")

        let labels = try TantorAssets.loadLabels(config.labelTSV)
        print("labels=\(labels.count) first=\(labels.first!.id):"
            + "\(labels.first!.name) actions=\(labels.first!.actions)")
        print("labels last=\(labels.last!.id):\(labels.last!.name)")

        let entities = try TantorAssets.loadEntityActions(config.entityTSV)
        print("entity actions=\(entities.count)")
        let compounds = try TantorAssets.loadCompoundWords(config.compoundWordFile)
        print("compound words=\(compounds.count) first=\(compounds.first!)")
        let regexes = try TantorAssets.loadRegexFeatures(config.doubleRegexFeatFile)
        print("regex features=\(regexes.count) ids=\(regexes.map(\.id))")
        let senses = try TantorAssets.loadWordList(config.wordSenseFile)
        print("senses=\(senses.count)")
        let right = try TantorAssets.loadWordList(config.alignRightTokensFile)
        print("align-right tokens=\(right.count) \(right)")

        let featureTables = try TantorAssets.loadFeatureTables(
            config.featureIDFile
        )
        print("feature ids=\(featureTables.featureIDs.count)"
            + " maxID=\(featureTables.maxFeatureID)"
            + " token table=\(featureTables.tokenFeatures.count)")
        print("  ten features=\(featureTables.tokenFeatures["十"] ?? [])")
        print("  yi=\(featureTables.tokenFeatures["一"] ?? [])")
        print("  dian=\(featureTables.tokenFeatures["点"] ?? [])")

        let vocab = try TantorAssets.loadVocab(config.sourceVocab)
        print("vocab=\(vocab.words.count) first=\(vocab.words.prefix(6))")
        for word in ["十", "大", "的", "亿"] {
            if let index = vocab.indices[word] {
                print("  \(word) index=\(index)"
                    + " prob=\(vocab.probabilities[index])")
            }
        }

        if let out = ProcessInfo.processInfo.environment["VOCAB_OUT"] {
            try vocab.words.enumerated().map {
                "\($0.offset)\t\($0.element)\t\(vocab.probabilities[$0.offset])"
            }
                .joined(separator: "\n")
                .write(toFile: out, atomically: true, encoding: .utf8)
        }

        if ProcessInfo.processInfo.environment["TOKENS_OUT"] != nil {
            let keys = featureTables.tokenFeatures.keys.sorted()
            try keys.joined(separator: "\n")
                .write(toFile: ProcessInfo.processInfo.environment[
                    "TOKENS_OUT"]!, atomically: true, encoding: .utf8)
        }

        let relabel = try TantorAssets.loadTrieRelabel(config.marisaRelabel)
        print("marisa relabel=\(relabel.count)"
            + " first=\(relabel.prefix(5))")

        let nnet = try TantorNnet.load(url: config.nnetFile)
        print("nnet components=\(nnet.components.count)"
            + " output=\(nnet.outputDimension)")
        for (index, component) in nnet.components.enumerated() {
            switch component {
            case .wordMultiVec(let multi):
                print("  [\(index)] WordMultiVec groups=\(multi.numGroups)"
                    + " tables=\(multi.numTables)"
                    + " vocab=\(multi.vocabSizes)"
                    + " maxItems=\(multi.maxItems)"
                    + " dims=\(multi.embedDimensions)"
                    + " transform=\(multi.useTransform)"
                    + " wordTable=\(multi.wordEmbedding.count)"
                    + " featTable=\(multi.featureEmbedding.count)"
                    + " transforms=\(multi.featureTransforms.map { "\($0.outputDimension)x\($0.inputDimension)" })")
            case .bidirectional(let bidir):
                for (name, layer) in [("fwd", bidir.forward), ("bwd", bidir.backward)] {
                    print("  [\(index)] Bidi \(name) cells=\(layer.numCells)"
                        + " in=\(layer.inputDimension)"
                        + " noPeep=\(layer.noPeep)"
                        + " iw=\(layer.inputWeights.count)"
                        + " rw=\(layer.recurrentWeights.count)"
                        + " peep=\(layer.peepholeWeights.count)"
                        + " bias=\(layer.bias.count)"
                        + " proj=\(layer.projection.map { "\($0.outputDimension)x\($0.inputDimension)" } ?? "none")")
                }
            case .lstm(let layer):
                print("  [\(index)] Lstm cells=\(layer.numCells)"
                    + " in=\(layer.inputDimension)"
                    + " iw=\(layer.inputWeights.count)"
                    + " rw=\(layer.recurrentWeights.count)"
                    + " peep=\(layer.peepholeWeights.count)"
                    + " bias=\(layer.bias.count)"
                    + " proj=\(layer.projection.map { "\($0.outputDimension)x\($0.inputDimension)" } ?? "none")")
            case .affine(let affine):
                print("  [\(index)] Affine \(affine.outputDimension)x"
                    + "\(affine.inputDimension)"
                    + " softmax=\(affine.hasSoftmax)"
                    + " w=\(affine.weights.count) b=\(affine.bias.count)")
            case .tanh(let input, let output):
                print("  [\(index)] Tanh \(output)x\(input)")
            }
        }

        let applier = TantorLabelApplier(labels: labels,
                                         bank: TantorActionFSTBank(
                                            directory: config.actionFSTDirectory))
        for (word, label) in [("十", 11), ("七", 4), ("万", 9),
                              ("二零一二", 4), ("一百", 16)] {
            print("apply \(word) label \(label) -> \(applier.rewrite(word, label: label))")
        }
        let entityBank = TantorActionFSTBank(
            directory: config.actionFSTDirectory)
        for (name, word) in [
            ("applyPostNoTagPercent.fst", "百分之4"),
            ("applyPostNoTagCurrency.fst", "7万00 ¥"),
            ("applyPostNoTagCurrency.fst", "7万00¥"),
            ("applyPostNoTagCurrency.fst", "4千00 ¥"),
            ("applyPostNoTagCurrency.fst", "4千00¥"),
            ("applyPostNoTagCurrency.fst", "七亿元"),
        ] {
            if let fst = entityBank.fst(named: name) {
                let out = fst.apply(to: Array(word.utf8))
                print("post \(name) \(word) -> \(out.map { String(decoding: $0, as: UTF8.self) } ?? "nil")")
            }
        }
        // FEAT_TEXT=... prints the extractor rows for each character.
        if let text = ProcessInfo.processInfo.environment["FEAT_TEXT"] {
            let extractor = try TantorFeatureExtractor(
                tables: featureTables, vocab: vocab,
                regexFeatures: regexes
            )
            let chars = Array(text).map(String.init)
            for (position, ch) in chars.enumerated() {
                let following = position + 1 < chars.count
                    ? chars[position + 1] : ""
                let row = extractor.row(for: ch, followingWord: following)
                print("feat \(ch) word=\(row.0) "
                    + "features=\(row.1)")
            }
        }

        if let spec = ProcessInfo.processInfo.environment["APPLY_TEST"] {
            for pair in spec.split(separator: ",") {
                let parts = pair.split(separator: ":")
                guard parts.count == 2, let label = Int(parts[1])
                else { continue }
                print("apply \(parts[0]) label \(label) -> "
                    + "\(applier.rewrite(String(parts[0]), label: label))")
            }
            let extractor = try TantorFeatureExtractor(
                tables: featureTables, vocab: vocab,
                regexFeatures: regexes
            )
            for pair in spec.split(separator: ",") {
                let w = String(pair.split(separator: ":")[0])
                let row = extractor.row(for: w)
                print("feat \(w) word=\(row.0) features=\(row.1)")
            }
        }

        let bank = TantorActionFSTBank(directory: config.actionFSTDirectory)
        if let fst = bank.fst(named: "rewriteApplyCardinalDigit.fst") {
            print("cardinal-digit fst states=\(fst.states.count)"
                + " start=\(fst.startState)")
        }
        if let missing = bank.fst(named: "rewriteApplyDefault.fst") {
            print("default fst loaded unexpectedly \(missing.states.count)")
        } else {
            print("rewriteApplyDefault.fst uses builtin default (no file)")
        }
    }
}
