import AVFAudio
import Foundation
import Speech

@main
struct InstallSpeechAsset {
    static func main() async throws {
        let args = CommandLine.arguments.dropFirst()
        let tag = args.first ?? "en-US"
        guard let loc = await DictationTranscriber.supportedLocale(
            equivalentTo: Locale(identifier: tag)
        ) else {
            print("\(tag) unsupported"); return
        }
        let t = DictationTranscriber(locale: loc, preset: .longDictation)
        let inst = await SpeechTranscriber.installedLocales.map { $0.identifier }
        print("installed locales: \(inst)")
        print("target \(loc.identifier) installed: \(inst.contains(loc.identifier))")
        let st = await AssetInventory.status(forModules: [t])
        print("asset status: \(st)")
        if let req = try await AssetInventory.assetInstallationRequest(
            supporting: [t]
        ) {
            print("requesting download+install ...")
            try await req.downloadAndInstall()
            print("installed")
        } else {
            print("no assetInstallationRequest (already installed?)")
        }
        let f = await SpeechAnalyzer.bestAvailableAudioFormat(
            compatibleWith: [t]
        )
        print("format: \(f != nil ? "OK" : "nil")")
    }
}
