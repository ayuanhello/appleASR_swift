import AVFAudio
import CryptoKit
import Foundation
import Speech

struct OracleEvent: Codable {
    let text: String
    let alternatives: [String]
    let rangeStart: Double
    let rangeDuration: Double
    let finalizationTime: Double
    let observedSeconds: Double
}

struct OracleRecord: Codable {
    let name: String
    let reference: String
    let hypothesis: String
    let events: [OracleEvent]
    let pcmSHA256: String
    let pcmSamples: Int
    let seconds: Double
    let error: String?
}

struct OracleReport: Codable {
    let device: String
    let preset: String
    let audioFormat: String
    let reportingOptions: [String]
    let attributeOptions: [String]
    let loadSeconds: Double
    let totalSeconds: Double
    let records: [OracleRecord]
}

func references(_ url: URL) throws -> [(String, String)] {
    try String(contentsOf: url, encoding: .utf8)
        .split(whereSeparator: \.isNewline)
        .dropFirst()
        .compactMap { line -> (String, String)? in
            let fields = line.split(
                separator: "\t",
                maxSplits: 3,
                omittingEmptySubsequences: false
            )
            guard fields.count == 4 else { return nil }
            return (
                String(fields[0]),
                fields[3].split(whereSeparator: \.isWhitespace).joined()
            )
        }
}

func convertedAudio(
    _ source: URL,
    format: AVAudioFormat
) throws -> (URL, [Int16], String) {
    let input = try AVAudioFile(forReading: source)
    let inputBuffer = AVAudioPCMBuffer(
        pcmFormat: input.processingFormat,
        frameCapacity: AVAudioFrameCount(input.length)
    )!
    try input.read(into: inputBuffer)
    let ratio = format.sampleRate / input.processingFormat.sampleRate
    let output = AVAudioPCMBuffer(
        pcmFormat: format,
        frameCapacity: AVAudioFrameCount(Double(input.length) * ratio + 1024)
    )!
    let converter = AVAudioConverter(
        from: input.processingFormat,
        to: format
    )!
    var supplied = false
    var conversionError: NSError?
    let status = converter.convert(
        to: output,
        error: &conversionError
    ) { _, inputStatus in
        if supplied {
            inputStatus.pointee = .endOfStream
            return nil
        }
        supplied = true
        inputStatus.pointee = .haveData
        return inputBuffer
    }
    if let conversionError { throw conversionError }
    guard status == .haveData || status == .inputRanDry,
          let samples = output.int16ChannelData?[0] else {
        throw NSError(
            domain: "SimulatorOracle",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "audio conversion failed"]
        )
    }
    let path = URL(fileURLWithPath: "/tmp/simulator-oracle-\(UUID().uuidString).caf")
    let file = try AVAudioFile(
        forWriting: path,
        settings: format.settings,
        commonFormat: format.commonFormat,
        interleaved: format.isInterleaved
    )
    try file.write(from: output)
    let pcm = Array(
        UnsafeBufferPointer(start: samples, count: Int(output.frameLength))
    )
    let hash = SHA256.hash(data: pcm.withUnsafeBytes { Data($0) })
        .map { String(format: "%02x", $0) }
        .joined()
    return (path, pcm, hash)
}

func transcribe(
    _ audio: URL,
    audioFormat: AVAudioFormat,
    locale: Locale,
    reportingOptions: Set<DictationTranscriber.ReportingOption>,
    attributeOptions: Set<DictationTranscriber.ResultAttributeOption>
) async throws -> (String, [OracleEvent], String, Int) {
    var preset = DictationTranscriber.Preset.longDictation
    preset.transcriptionOptions.remove(.punctuation)
    preset.reportingOptions.formUnion(reportingOptions)
    preset.attributeOptions.formUnion(attributeOptions)
    let transcriber = DictationTranscriber(
        locale: locale,
        contentHints: preset.contentHints,
        transcriptionOptions: preset.transcriptionOptions,
        reportingOptions: preset.reportingOptions,
        attributeOptions: preset.attributeOptions
    )
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let convertedAudioData = try convertedAudio(audio, format: audioFormat)
    let converted = convertedAudioData.0
    defer { try? FileManager.default.removeItem(at: converted) }
    let started = Date()
    let task = Task {
        var events: [OracleEvent] = []
        for try await result in transcriber.results {
            events.append(
                OracleEvent(
                    text: String(result.text.characters),
                    alternatives: result.alternatives.map {
                        String($0.characters)
                    },
                    rangeStart: result.range.start.seconds,
                    rangeDuration: result.range.duration.seconds,
                    finalizationTime: result.resultsFinalizationTime.seconds,
                    observedSeconds: Date().timeIntervalSince(started)
                )
            )
        }
        return events
    }
    _ = try await analyzer.analyzeSequence(
        from: try AVAudioFile(forReading: converted)
    )
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    let events = try await task.value
    let final = events.filter { $0.finalizationTime > 0 }
    let hypothesis = (final.isEmpty ? events : final)
        .map(\.text)
        .joined()
    return (
        hypothesis,
        events,
        convertedAudioData.2,
        convertedAudioData.1.count
    )
}

@main
struct SimulatorOracle {
    static func main() async throws {
        let arguments = CommandLine.arguments
        guard arguments.count >= 2 else {
            fputs(
                "usage: SimulatorOracle AUDIO_DIRECTORY [--limit N] "
                    + "[--output FILE] [--frequent-finalization]\n",
                stderr
            )
            exit(2)
        }
        let directory = URL(fileURLWithPath: arguments[1], isDirectory: true)
        let limit = arguments.firstIndex(of: "--limit").flatMap { index in
            arguments.indices.contains(index + 1)
                ? Int(arguments[index + 1])
                : nil
        }
        let outputPath = arguments.firstIndex(of: "--output").flatMap { index in
            arguments.indices.contains(index + 1)
                ? arguments[index + 1]
                : nil
        }
        let frequent = arguments.contains("--frequent-finalization")
        let all = try references(directory.appendingPathComponent("reference.tsv"))
        let selected = limit.map { Array(all.prefix(max(0, $0))) } ?? all
        guard let locale = await DictationTranscriber.supportedLocale(
            equivalentTo: Locale(identifier: "zh-CN")
        ) else {
            fatalError("zh-CN is unavailable")
        }
        let probe = DictationTranscriber(locale: locale, preset: .longDictation)
        let started = Date()
        guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(
            compatibleWith: [probe]
        ) else {
            fatalError("no compatible audio format")
        }
        let loadSeconds = Date().timeIntervalSince(started)
        var reportingOptions: Set<DictationTranscriber.ReportingOption> = [
            .volatileResults,
            .alternativeTranscriptions,
        ]
        if frequent { reportingOptions.insert(.frequentFinalization) }
        let attributeOptions: Set<DictationTranscriber.ResultAttributeOption> = [
            .audioTimeRange,
            .transcriptionConfidence,
        ]
        var records: [OracleRecord] = []
        let totalStarted = Date()
        for (index, item) in selected.enumerated() {
            let sampleStarted = Date()
            do {
                let result = try await transcribe(
                    directory.appendingPathComponent("\(item.0).wav"),
                    audioFormat: format,
                    locale: locale,
                    reportingOptions: reportingOptions,
                    attributeOptions: attributeOptions
                )
                records.append(
                    OracleRecord(
                        name: item.0,
                        reference: item.1,
                        hypothesis: result.0,
                        events: result.1,
                        pcmSHA256: result.2,
                        pcmSamples: result.3,
                        seconds: Date().timeIntervalSince(sampleStarted),
                        error: nil
                    )
                )
                print(
                    "[\(index + 1)/\(selected.count)] \(item.0) "
                        + String(format: "%.3fs ", Date().timeIntervalSince(sampleStarted))
                        + result.0
                )
            } catch {
                records.append(
                    OracleRecord(
                        name: item.0,
                        reference: item.1,
                        hypothesis: "",
                        events: [],
                        pcmSHA256: "",
                        pcmSamples: 0,
                        seconds: Date().timeIntervalSince(sampleStarted),
                        error: String(describing: error)
                    )
                )
            }
            fflush(stdout)
        }
        let report = OracleReport(
            device: "iOS Simulator Apple Speech / Core ML",
            preset: "longDictation",
            audioFormat: format.description,
            reportingOptions: reportingOptions.map(String.init(describing:)).sorted(),
            attributeOptions: attributeOptions.map(String.init(describing:)).sorted(),
            loadSeconds: loadSeconds,
            totalSeconds: Date().timeIntervalSince(totalStarted),
            records: records
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        try data.write(
            to: URL(
                fileURLWithPath: outputPath
                    ?? directory.appendingPathComponent("simulator-oracle.json").path
            )
        )
    }
}
