import Foundation

@main
struct TLGSymbolProbe {
    static func main() throws {
        var arguments = Array(CommandLine.arguments.dropFirst())
        guard !arguments.isEmpty else {
            fputs("usage: TLGSymbolProbe SYMBOL [SYMBOL ...]\n", stderr)
            exit(2)
        }
        let binary = URL(fileURLWithPath: CommandLine.arguments[0])
        let root = binary.deletingLastPathComponent().deletingLastPathComponent()
        var asset = root.appendingPathComponent(
            "models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData"
        )
        if let index = arguments.firstIndex(of: "--asset-data") {
            asset = URL(fileURLWithPath: arguments[index + 1])
            arguments.removeSubrange(index...(index + 1))
        }
        let wordMap = try AppleWordMap(asset: asset)
        let lexiconWords = try readLexiconWords(
            asset.appendingPathComponent("graph/production/lexicon.map")
        )
        for argument in arguments {
            if argument.hasPrefix("sym=") {
                guard let index = Int(argument.dropFirst(4)) else { continue }
                let symbol = index < wordMap.symbols.count
                    ? wordMap.symbols[index]
                    : "<out-of-range>"
                let word = index < wordMap.symbolToWord.count
                    ? Int(wordMap.symbolToWord[index])
                    : 0
                let roundTrip = word > 0
                    && word < wordMap.wordToSymbol.count
                    ? wordMap.displayText(word: word) ?? "<no-word>"
                    : "<no-word>"
                print(
                    "SYM\t\(index)\t\(symbol)\trawWord=\(word)"
                        + "\t\(roundTrip)"
                )
                continue
            }
            if argument.hasPrefix("lex=") {
                guard let index = Int(argument.dropFirst(4)) else { continue }
                let text = index < lexiconWords.count
                    ? lexiconWords[index]
                    : "<out-of-range>"
                print("LEX\t\(index)\t\(text)")
                continue
            }
            if argument.hasPrefix("word=") {
                guard let word = Int(argument.dropFirst(5)) else { continue }
                let display = wordMap.displayText(word: word)
                    ?? "<no-word>"
                print("WORD\t\(word)\t\(display)")
                continue
            }
            if Int(argument) == nil {
                let matches = wordMap.symbols.enumerated().filter {
                    $0.element.contains(argument)
                }
                print("TEXT\t\(argument)\tmatches=\(matches.count)")
                for (symbol, text) in matches.prefix(20) {
                    let word = wordMap.wordID(displaySymbol: text)
                    let display = word.flatMap {
                        wordMap.displayText(word: $0)
                    } ?? "<no-word>"
                    print(
                        "\(symbol)\t\(text)\tword=\(word ?? 0)\t\(display)"
                    )
                }
                continue
            }
            guard let symbol = Int(argument) else { continue }
            let text = symbol < wordMap.symbols.count
                ? wordMap.symbols[symbol]
                : "<out-of-range>"
            let word = wordMap.wordID(displaySymbol: text)
            let display = word.flatMap { wordMap.displayText(word: $0) }
                ?? "<no-word>"
            print("\(symbol)\t\(text)\tword=\(word ?? 0)\t\(display)")
        }
    }
}
