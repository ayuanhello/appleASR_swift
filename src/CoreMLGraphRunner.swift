// Generic runner for CoreML MIL graphs described by a small JSON manifest
// (input/output specs).  Used by the probe tools to execute an arbitrary
// compiled model and capture its tensors for stage-by-stage comparison.
import CoreML
import Foundation

struct InputSpec: Decodable {
    let name: String
    let shape: [Int]
    let dtype: String
    let path: String
}

struct Request: Decodable {
    let model: String
    let inputs: [InputSpec]
    let outputNames: [String]?
    let repeats: Int?
    let computeUnits: String?
    let functionName: String?
}

struct OutputSpec: Encodable {
    let name: String
    let shape: [Int]
    let dtype: String
    let path: String
}

struct ResultManifest: Encodable {
    let loadSeconds: Double
    let predictSeconds: Double
    let repeats: Int
    let outputs: [OutputSpec]
}

func dataType(_ name: String) throws -> MLMultiArrayDataType {
    switch name.lowercased() {
    case "float16", "fp16":
        return .float16
    case "float32", "fp32":
        return .float32
    case "double", "fp64":
        return .double
    case "int32":
        return .int32
    case "int8":
        if #available(macOS 26.0, *) {
            return .int8
        }
        throw NSError(
            domain: "CoreMLGraphRunner",
            code: 1,
            userInfo: [
                NSLocalizedDescriptionKey: "int8 MLMultiArray needs macOS 26"
            ]
        )
    case "int64":
        return .int32
    default:
        throw NSError(
            domain: "CoreMLGraphRunner",
            code: 1,
            userInfo: [
                NSLocalizedDescriptionKey: "Unsupported dtype \(name)"
            ]
        )
    }
}

func dataTypeName(_ type: MLMultiArrayDataType) -> String {
    switch type {
    case .float16:
        return "float16"
    case .float32:
        return "float32"
    case .double:
        return "double"
    case .int32:
        return "int32"
    case .int8:
        if #available(macOS 26.0, *) {
            return "int8"
        }
        return "unknown"
    @unknown default:
        return "unknown"
    }
}

func bytesPerElement(_ type: MLMultiArrayDataType) -> Int {
    switch type {
    case .float16:
        return 2
    case .float32, .int32:
        return 4
    case .int8:
        if #available(macOS 26.0, *) {
            return 1
        }
        return 0
    case .double:
        return 8
    @unknown default:
        return 0
    }
}

func makeMultiArray(_ spec: InputSpec) throws -> MLMultiArray {
    let type = try dataType(spec.dtype)
    let array = try MLMultiArray(
        shape: spec.shape.map(NSNumber.init),
        dataType: type
    )
    let expected = array.count * bytesPerElement(type)
    let bytes = try Data(contentsOf: URL(fileURLWithPath: spec.path))
    guard bytes.count == expected else {
        throw NSError(
            domain: "CoreMLGraphRunner",
            code: 2,
            userInfo: [
                NSLocalizedDescriptionKey:
                    "\(spec.name): expected \(expected) bytes, got \(bytes.count)"
            ]
        )
    }
    bytes.withUnsafeBytes { source in
        array.dataPointer.copyMemory(
            from: source.baseAddress!,
            byteCount: expected
        )
    }
    return array
}

func writeOutput(
    _ value: MLFeatureValue,
    _ name: String,
    directory: URL
) throws -> OutputSpec? {
    guard let array = value.multiArrayValue else {
        return nil
    }
    let byteCount = array.count * bytesPerElement(array.dataType)
    let data = Data(
        bytes: array.dataPointer,
        count: byteCount
    )
    let url = directory.appendingPathComponent("\(name).bin")
    try data.write(to: url)
    return OutputSpec(
        name: name,
        shape: array.shape.map(\.intValue),
        dtype: dataTypeName(array.dataType),
        path: url.path
    )
}

@main
struct CoreMLGraphRunner {
    static func main() throws {
        guard CommandLine.arguments.count == 3 else {
            fputs(
                "usage: CoreMLGraphRunner REQUEST.json OUTPUT_DIRECTORY\n",
                stderr
            )
            exit(2)
        }
        let request = try JSONDecoder().decode(
            Request.self,
            from: Data(
                contentsOf: URL(
                    fileURLWithPath: CommandLine.arguments[1]
                )
            )
        )
        let outputDirectory = URL(
            fileURLWithPath: CommandLine.arguments[2],
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: outputDirectory,
            withIntermediateDirectories: true
        )

        let modelURL = URL(fileURLWithPath: request.model)
        let compiledURL: URL
        if modelURL.pathExtension == "mlpackage" {
            compiledURL = try MLModel.compileModel(at: modelURL)
        } else {
            compiledURL = modelURL
        }
        let configuration = MLModelConfiguration()
        switch request.computeUnits?.lowercased() ?? "cpu_only" {
        case "all":
            configuration.computeUnits = .all
        case "cpu_and_gpu":
            configuration.computeUnits = .cpuAndGPU
        case "cpu_and_ne":
            configuration.computeUnits = .cpuAndNeuralEngine
        default:
            configuration.computeUnits = .cpuOnly
        }
        configuration.functionName = request.functionName

        let loadStarted = ProcessInfo.processInfo.systemUptime
        let model = try MLModel(
            contentsOf: compiledURL,
            configuration: configuration
        )
        let loadSeconds = ProcessInfo.processInfo.systemUptime - loadStarted

        var features: [String: MLFeatureValue] = [:]
        for spec in request.inputs {
            features[spec.name] = MLFeatureValue(
                multiArray: try makeMultiArray(spec)
            )
        }
        let provider = try MLDictionaryFeatureProvider(
            dictionary: features
        )
        let repeats = max(1, request.repeats ?? 1)
        var prediction: MLFeatureProvider!
        let predictStarted = ProcessInfo.processInfo.systemUptime
        for _ in 0..<repeats {
            prediction = try model.prediction(from: provider)
        }
        let predictSeconds = ProcessInfo.processInfo.systemUptime - predictStarted

        let requested = request.outputNames.map(Set.init)
            ?? Set(model.modelDescription.outputDescriptionsByName.keys)
        var outputs: [OutputSpec] = []
        for name in requested.sorted() {
            guard let value = prediction.featureValue(for: name) else {
                continue
            }
            if let output = try writeOutput(
                value,
                name,
                directory: outputDirectory
            ) {
                outputs.append(output)
            }
        }
        let manifest = ResultManifest(
            loadSeconds: loadSeconds,
            predictSeconds: predictSeconds,
            repeats: repeats,
            outputs: outputs
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(
            to: outputDirectory.appendingPathComponent("manifest.json")
        )
        print(
            "loaded=\(String(format: "%.4f", loadSeconds))s "
                + "predicted=\(String(format: "%.4f", predictSeconds))s "
                + "outputs=\(outputs.count)"
        )
    }
}
