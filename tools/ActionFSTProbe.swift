import Foundation

@main
struct ActionFSTProbe {
    static func main() throws {
        // Probe: apply the ITN/punc action FSTs to tokens from argv and print
        // the rewrite results.  Usage:
        //   ActionFSTProbe <action_fsts_dir> <token> [token ...]
        let dir = URL(fileURLWithPath: CommandLine.arguments[1])
        let files = try FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "fst" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        var bank: [String: TantorFST] = [:]
        for file in files {
            if let fst = try? TantorFST.load(url: file) {
                bank[file.lastPathComponent] = fst
            }
        }
        let onlyFST = ProcessInfo.processInfo.environment["ONLY_FST"]
        FileHandle.standardError.write(Data(
            ("loaded \(bank.count) FSTs from \(dir.path)\n").utf8))
        for argument in CommandLine.arguments.dropFirst(2) {
            print("token: \(argument)")
            let bytes = Array(argument.utf8)
            for (name, fst) in bank {
                if let output = fst.apply(to: bytes) {
                    let text = String(decoding: output, as: UTF8.self)
                    if text != argument {
                        print("  \(name): \(argument) -> \(text)")
                    }
                }
            }
            if let target = onlyFST, let fst = bank[target] {
                if let output = fst.apply(to: bytes) {
                    print("  [\(target)]: \(argument) -> "
                        + String(decoding: output, as: UTF8.self))
                } else {
                    print("  [\(target)]: \(argument) -> <no path>")
                }
            }
        }
    }
}
