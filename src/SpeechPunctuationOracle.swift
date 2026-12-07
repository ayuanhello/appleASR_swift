import AVFAudio
import Foundation
import Speech

@main
struct SpeechPunctuationOracle {
    static func main() async throws {
        let arguments = CommandLine.arguments
        guard arguments.count >= 2 else {
            fputs("usage: SpeechPunctuationOracle AUDIO [with|without]\n", stderr)
            exit(2)
        }
        let punctuationEnabled = arguments.count < 3 || arguments[2] != "without"
        guard let locale = await DictationTranscriber.supportedLocale(
            equivalentTo: Locale(identifier: "zh-CN")
        ) else {
            fatalError("zh-CN is not supported")
        }

        var options = DictationTranscriber.Preset.longDictation
        print("preset punctuation=\(options.transcriptionOptions.contains(.punctuation))")
        if punctuationEnabled {
            options.transcriptionOptions.insert(.punctuation)
        } else {
            options.transcriptionOptions.remove(.punctuation)
        }
        print("requested punctuation=\(options.transcriptionOptions.contains(.punctuation))")

        let transcriber = DictationTranscriber(
            locale: locale,
            contentHints: options.contentHints,
            transcriptionOptions: options.transcriptionOptions,
            reportingOptions: options.reportingOptions,
            attributeOptions: options.attributeOptions
        )
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(
            compatibleWith: [transcriber]
        ) else {
            fatalError("No compatible audio format")
        }

        let source = try AVAudioFile(
            forReading: URL(fileURLWithPath: arguments[1])
        )
        let sourceFormat = source.processingFormat
        let sourceBuffer = AVAudioPCMBuffer(
            pcmFormat: sourceFormat,
            frameCapacity: AVAudioFrameCount(source.length)
        )!
        try source.read(into: sourceBuffer)

        let rate = format.sampleRate / sourceFormat.sampleRate
        let targetBuffer = AVAudioPCMBuffer(
            pcmFormat: format,
            frameCapacity: AVAudioFrameCount(
                Double(source.length) * rate + 1024
            )
        )!
        let converter = AVAudioConverter(
            from: sourceFormat,
            to: format
        )!
        var supplied = false
        var conversionError: NSError?
        let status = converter.convert(
            to: targetBuffer,
            error: &conversionError
        ) { _, inputStatus in
            if supplied {
                inputStatus.pointee = .endOfStream
                return nil
            }
            supplied = true
            inputStatus.pointee = .haveData
            return sourceBuffer
        }
        if let conversionError {
            throw conversionError
        }
        guard status == .haveData || status == .inputRanDry else {
            fatalError("Audio conversion failed: \(status.rawValue)")
        }

        let targetURL = URL(
            fileURLWithPath: "/tmp/speech-punctuation-oracle.caf"
        )
        let target = try AVAudioFile(
            forWriting: targetURL,
            settings: format.settings,
            commonFormat: format.commonFormat,
            interleaved: format.isInterleaved
        )
        try target.write(from: targetBuffer)

        let results = Task {
            for try await result in transcriber.results {
                print("TEXT=\(String(result.text.characters))")
                for (index, alternative) in result.alternatives.enumerated() {
                    print("ALT[\(index)]=\(String(alternative.characters))")
                }
            }
        }
        try await analyzer.analyzeSequence(
            from: try AVAudioFile(forReading: targetURL)
        )
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        try await results.value
    }
}
