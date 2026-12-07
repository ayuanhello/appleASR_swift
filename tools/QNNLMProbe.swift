import CoreML
import Foundation

@main
struct QNNLMProbe {
    static func main() throws {
        var arguments = Array(CommandLine.arguments.dropFirst())
        guard !arguments.isEmpty else {
            fputs(
                "usage: QNNLMProbe SYMBOL [SYMBOL ...] "
                    + "[--asset-data DIR] [--coreml-models DIR]\n",
                stderr
            )
            exit(2)
        }
        let binary = URL(fileURLWithPath: CommandLine.arguments[0])
        let root = binary.deletingLastPathComponent().deletingLastPathComponent()
        var asset = root.appendingPathComponent(
            "models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData"
        )
        var models = root.appendingPathComponent("models/CoreML-zh_CN/compiled")
        if let index = arguments.firstIndex(of: "--asset-data") {
            asset = URL(fileURLWithPath: arguments[index + 1])
            arguments.removeSubrange(index...(index + 1))
        }
        if let index = arguments.firstIndex(of: "--coreml-models") {
            models = URL(fileURLWithPath: arguments[index + 1])
            arguments.removeSubrange(index...(index + 1))
        }
        var ctxSize = 3
        if let index = arguments.firstIndex(of: "--context-size") {
            ctxSize = Int(arguments[index + 1]) ?? 3
            arguments.removeSubrange(index...(index + 1))
        }
        let lm = try AppleQNNLM(
            asset: asset, models: models, contextSize: ctxSize)
        if let index = arguments.firstIndex(where: {
            $0.hasPrefix("^") || $0.hasPrefix("%")
        }) {
            print("symbols=\(lm.wordMap.symbols.count) "
                + "wordToSymbol=\(lm.wordMap.wordToSymbol.count) "
                + "symbolToWord=\(lm.wordMap.symbolToWord.count)")
            for argument in arguments[index...] {
                if argument.hasPrefix("^"),
                   let value = Int(argument.dropFirst()) {
                    let text = value >= 0 && value < lm.wordMap.symbols.count
                        ? lm.wordMap.symbols[value]
                        : "<out-of-range>"
                    print("symbol[\(value)]=\(text)")
                } else if argument.hasPrefix("%"),
                          let value = Int(argument.dropFirst()) {
                    let symbol = value >= 0
                        && value < lm.wordMap.wordToSymbol.count
                        ? Int(lm.wordMap.wordToSymbol[value])
                        : -1
                    let text = symbol >= 0
                        && symbol < lm.wordMap.symbols.count
                        ? lm.wordMap.symbols[symbol]
                        : "<out-of-range>"
                    print("word[\(value)]->symbol \(symbol)=\(text)")
                }
            }
            return
        }
        if let lookupIndex = arguments.firstIndex(of: "--lookup") {
            for name in arguments[(lookupIndex + 1)...] {
                let symbolID = lm.wordMap.symbolID(name) ?? -1
                var word = -1
                if symbolID >= 0,
                   symbolID < lm.wordMap.symbolToWord.count {
                    word = Int(lm.wordMap.symbolToWord[symbolID])
                }
                print("\(name)\tsymbolID=\(symbolID)\tword=\(word)")
            }
            return
        }
        if let ci = arguments.firstIndex(of: "--context"),
           let wi = arguments.firstIndex(of: "--word"),
           ci + 1 < arguments.count, wi + 1 < arguments.count {
            let context = arguments[ci + 1].split(separator: ",").compactMap {
                Int($0)
            }
            let raw = arguments[wi + 1]
            var word = 0
            if raw.hasPrefix("#"), let value = Int(raw.dropFirst()) {
                word = value
            } else if raw.hasPrefix("@"), let value = Int(raw.dropFirst()),
                      value >= 0, value < lm.wordMap.symbolToWord.count {
                word = Int(lm.wordMap.symbolToWord[value])
            } else {
                word = lm.wordMap.wordID(displaySymbol: raw) ?? 0
            }
            let score = try lm.score(context: context, word: word)
            print(String(format: "context=%@ word=%d logp=%.8f",
                         arguments[ci + 1], word, score))
            return
        }
        let isolated = arguments.contains("--isolated")
        arguments.removeAll { $0 == "--isolated" }
        let words = arguments.map { argument -> Int in
            if argument.hasPrefix("#"), let value = Int(argument.dropFirst()) {
                return value
            }
            if argument.hasPrefix("@"), let value = Int(argument.dropFirst()),
               value >= 0, value < lm.wordMap.symbolToWord.count {
                return Int(lm.wordMap.symbolToWord[value])
            }
            return lm.wordMap.wordID(displaySymbol: argument) ?? 0
        }
        var context: [Int] = []
        var total: Float = 0
        for (index, symbol) in arguments.enumerated() {
            let word = words[index]
            let score = try lm.score(
                context: isolated ? [] : context,
                word: word
            )
            total += score
            print(
                String(
                    format: "%@\tword=%d\tlogp=%.8f",
                    symbol,
                    word,
                    score
                )
            )
            if !isolated, word > 0 { context.append(word) }
        }
        print(String(format: "TOTAL\t%.8f", total))
    }
}
