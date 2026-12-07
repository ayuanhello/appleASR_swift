import Foundation
import Speech

@main
struct DownloadSpeechModel {
    static func main() async throws {
        let locale = Locale(identifier: "zh-CN")
        guard let dictationLocale = await DictationTranscriber.supportedLocale(
            equivalentTo: locale
        ) else {
            fatalError("zh-CN dictation assets are unavailable")
        }

        let dictation = DictationTranscriber(
            locale: dictationLocale,
            preset: .longDictation
        )
        let modules: [any SpeechModule] = [dictation]

        let analyzer = SpeechAnalyzer(modules: modules)
        _ = analyzer
        let status = await AssetInventory.status(forModules: modules)
        print("Current asset status: \(status)")

        if let request = try await AssetInventory.assetInstallationRequest(
            supporting: modules
        ) {
            try await request.downloadAndInstall()
        }

        print("Speech assets are installed")
    }
}
