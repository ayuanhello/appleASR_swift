import Foundation

struct LocalTrace: Decodable {
    let text: String
    let wav: String
    let pcmSHA256: String
    let pcmSamples: Int
    let fbankFrames: Int
    let fbankBins: Int
    let chunkStarts: [Int]
    let outputFrames: Int
    let tokenNames: [[String]]

    enum CodingKeys: String, CodingKey {
        case text
        case wav
        case pcmSHA256 = "pcm_sha256"
        case pcmSamples = "pcm_samples"
        case fbankFrames = "fbank_frames"
        case fbankBins = "fbank_bins"
        case chunkStarts = "chunk_starts"
        case outputFrames = "output_frames"
        case tokenNames = "token_names"
    }
}

struct OracleEvent: Decodable {
    let text: String
    let alternatives: [String]
    let rangeStart: Double
    let rangeDuration: Double
    let finalizationTime: Double
}

struct OracleRecord: Decodable {
    let name: String
    let reference: String
    let hypothesis: String
    let events: [OracleEvent]
    let pcmSHA256: String
    let pcmSamples: Int
}

struct OracleReport: Decodable {
    let records: [OracleRecord]
}

struct Comparison: Codable {
    let sample: String
    let exact: Bool
    let localText: String
    let simulatorText: String
    let reference: String
    let commonPrefixCharacters: Int
    let firstLocalEventText: String?
    let firstSimulatorEventText: String?
    let localTokenCount: Int
    let simulatorEventCount: Int
    let simulatorFinalizationTimes: [Double]
    let simulatorAlternatives: [String]
    let samePCM: Bool
    let localPCMSHA256: String
    let simulatorPCMSHA256: String
    let localAcousticStageDifference: String
}

func load<T: Decodable>(_ type: T.Type, _ path: String) throws -> T {
    try JSONDecoder().decode(T.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
}

func commonPrefix(_ left: String, _ right: String) -> Int {
    var count = 0
    for (a, b) in zip(left, right) {
        if a != b { break }
        count += 1
    }
    return count
}

@main
struct CompareTrace {
    static func main() throws {
        let arguments = CommandLine.arguments
        guard arguments.count >= 3 else {
            fputs(
                "usage: CompareTrace LOCAL_TRACE.json SIMULATOR_ORACLE.json "
                    + "[--simulator-sample NAME] [--output FILE]\n",
                stderr
            )
            exit(2)
        }
        let local = try load(LocalTrace.self, arguments[1])
        let oracle = try load(OracleReport.self, arguments[2])
        let requested = arguments.firstIndex(of: "--simulator-sample").flatMap {
            index in
            arguments.indices.contains(index + 1) ? arguments[index + 1] : nil
        }
        let localName = URL(fileURLWithPath: local.wav)
            .deletingPathExtension()
            .lastPathComponent
        let sample = requested ?? localName
        guard let simulator = oracle.records.first(where: {
            $0.name == sample
        }) else {
            fatalError("sample \(sample) is absent from simulator report")
        }
        let firstEvent = simulator.events.first {
            $0.finalizationTime == 0 && !$0.text.isEmpty
        }
        let finalTimes = simulator.events
            .filter { $0.finalizationTime > 0 }
            .map(\.finalizationTime)
        let alternatives = Array(
            Set(simulator.events.flatMap(\.alternatives))
        ).sorted()
        let comparison = Comparison(
            sample: sample,
            exact: local.text == simulator.hypothesis,
            localText: local.text,
            simulatorText: simulator.hypothesis,
            reference: simulator.reference,
            commonPrefixCharacters: commonPrefix(
                local.text,
                simulator.hypothesis
            ),
            firstLocalEventText: local.text.isEmpty ? nil : local.text,
            firstSimulatorEventText: firstEvent?.text,
            localTokenCount: local.tokenNames.flatMap { $0 }.filter {
                !$0.hasPrefix("<")
            }.count,
            simulatorEventCount: simulator.events.count,
            simulatorFinalizationTimes: finalTimes,
            simulatorAlternatives: alternatives,
            samePCM: local.pcmSHA256 == simulator.pcmSHA256
                && local.pcmSamples == simulator.pcmSamples,
            localPCMSHA256: local.pcmSHA256,
            simulatorPCMSHA256: simulator.pcmSHA256,
            localAcousticStageDifference:
                "Local trace contains exact fbank shape, chunk starts, VAD and "
                + "per-chunk token ids. Simulator acoustic tensors are compared "
                + "independently by feeding the same .mlmodelc inputs."
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(comparison)
        if let index = arguments.firstIndex(of: "--output"),
           arguments.indices.contains(index + 1) {
            try data.write(to: URL(fileURLWithPath: arguments[index + 1]))
        }
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}
