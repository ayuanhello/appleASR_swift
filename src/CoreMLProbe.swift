import CoreML
import Darwin
import Foundation

let packageRoot = URL(fileURLWithPath: CommandLine.arguments[0])
    .deletingLastPathComponent()
    .deletingLastPathComponent()
let assetRoot = packageRoot.appendingPathComponent(
    "models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData"
)

final class AsyncResult<Value>: @unchecked Sendable {
    var value: Value?
    var error: Error?
}

func awaitAsync<Value>(
    _ operation: @escaping () async throws -> Value
) throws -> Value {
    let semaphore = DispatchSemaphore(value: 0)
    let box = AsyncResult<Value>()
    Task {
        do {
            box.value = try await operation()
        } catch {
            box.error = error
        }
        semaphore.signal()
    }
    semaphore.wait()
    if let error = box.error {
        throw error
    }
    guard let value = box.value else {
        throw NSError(
            domain: "CoreMLProbe",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "Async operation returned no value"]
        )
    }
    return value
}

func residentMemoryBytes() -> UInt64 {
    var info = mach_task_basic_info()
    var count = mach_msg_type_number_t(
        MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size
    )
    let status = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(
                mach_task_self_,
                task_flavor_t(MACH_TASK_BASIC_INFO),
                $0,
                &count
            )
        }
    }
    return status == KERN_SUCCESS ? UInt64(info.resident_size) : 0
}

func describe(_ description: MLModelDescription) {
    for name in description.inputDescriptionsByName.keys.sorted() {
        let input = description.inputDescriptionsByName[name]!
        if let constraint = input.multiArrayConstraint {
            let shape = constraint.shape.map(String.init).joined(separator: ",")
            print(
                "  input  \(name): MultiArray shape=[\(shape)] "
                    + "dataType=\(constraint.dataType.rawValue)"
            )
        } else {
            print("  input  \(name): type=\(input.type.rawValue)")
        }
    }
    for name in description.outputDescriptionsByName.keys.sorted() {
        let output = description.outputDescriptionsByName[name]!
        if let constraint = output.multiArrayConstraint {
            let shape = constraint.shape.map(String.init).joined(separator: ",")
            print(
                "  output \(name): MultiArray shape=[\(shape)] "
                    + "dataType=\(constraint.dataType.rawValue)"
            )
        } else {
            print("  output \(name): type=\(output.type.rawValue)")
        }
    }
}

func makeInputs(_ model: MLModel) throws -> [String: MLFeatureValue] {
    var inputs: [String: MLFeatureValue] = [:]
    for name in model.modelDescription.inputDescriptionsByName.keys.sorted() {
        let description = model.modelDescription.inputDescriptionsByName[name]!
        guard let constraint = description.multiArrayConstraint else {
            continue
        }
        let shape = constraint.shape.map { value in
            let dimension = value.intValue
            return NSNumber(value: dimension > 0 ? dimension : 1)
        }
        let array = try MLMultiArray(shape: shape, dataType: constraint.dataType)
        for index in 0..<array.count {
            switch constraint.dataType {
            case .double:
                array[index] = NSNumber(value: 0.0)
            case .int32:
                array[index] = NSNumber(value: 0)
            default:
                array[index] = NSNumber(value: Float(0))
            }
        }
        inputs[name] = MLFeatureValue(multiArray: array)
    }
    return inputs
}

func inspectModel(_ url: URL) throws {
    print("\nMODEL \(url.path)")
    let before = residentMemoryBytes()
    let loadURL: URL
    if url.pathExtension == "mlpackage" {
        loadURL = try MLModel.compileModel(at: url)
    } else {
        loadURL = url
    }
    let asset = try awaitAsync {
        try MLModelAsset(url: loadURL)
    }
    let functionNames = try awaitAsync {
        try await asset.functionNames
    }
    print("  functions=\(functionNames.isEmpty ? ["<default>"] : functionNames)")

    let names: [String?] = functionNames.isEmpty ? [nil] : functionNames.map(Optional.some)
    for functionName in names {
        let suffix = functionName.map { " [\($0)]" } ?? ""
        do {
            let structure = try awaitAsync {
                try await MLModelStructure.load(contentsOf: loadURL)
            }
            switch structure {
            case .neuralNetwork(let network):
                print("  structure=neuralNetwork layers=\(network.layers.count)\(suffix)")
            case .program(let program):
                let functionNames = program.functions.keys.sorted()
                print("  structure=program functions=\(functionNames)\(suffix)")
            case .pipeline(let pipeline):
                print("  structure=pipeline submodels=\(pipeline.subModelNames)\(suffix)")
            case .unsupported:
                print("  structure=unsupported\(suffix)")
            @unknown default:
                print("  structure=unknown\(suffix)")
            }
        } catch {
            print("  structure query failed\(suffix): \(error)")
        }

        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        configuration.functionName = functionName
        let loadStarted = ProcessInfo.processInfo.systemUptime
        let model = try MLModel(
            contentsOf: loadURL,
            configuration: configuration
        )
        let loadSeconds = ProcessInfo.processInfo.systemUptime - loadStarted
        let afterLoad = residentMemoryBytes()
        print(
            "  loaded\(suffix) time=\(String(format: "%.3f", loadSeconds))s "
                + "rss=\(afterLoad) bytes"
        )
        describe(model.modelDescription)

        let inputs = try makeInputs(model)
        let predictStarted = ProcessInfo.processInfo.systemUptime
        let prediction = try model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: inputs)
        )
        let predictSeconds = ProcessInfo.processInfo.systemUptime - predictStarted
        print(
            "  predicted\(suffix) time=\(String(format: "%.3f", predictSeconds))s "
                + "rss=\(residentMemoryBytes()) bytes"
        )
        for name in prediction.featureNames.sorted() {
            guard let output = prediction.featureValue(for: name) else {
                continue
            }
            if let array = output.multiArrayValue {
                var finite = true
                var minimum = Float.infinity
                var maximum = -Float.infinity
                var absoluteSum = 0.0
                for index in 0..<array.count {
                    let value = Float(truncating: array[index])
                    finite = finite && value.isFinite
                    minimum = min(minimum, value)
                    maximum = max(maximum, value)
                    absoluteSum += Double(abs(value))
                }
                let shape = array.shape.map(String.init).joined(separator: ",")
                let prefix = (0..<min(5, array.count)).map {
                    String(describing: array[$0])
                }
                print(
                    "  result \(name): shape=[\(shape)] finite=\(finite) "
                        + "min=\(minimum) max=\(maximum) "
                        + "absSum=\(String(format: "%.6g", absoluteSum)) "
                        + "values=\(prefix)"
                )
            } else {
                print("  result \(name): \(output)")
            }
        }
    }
    print("  rss delta after model=\(residentMemoryBytes() - before) bytes")
}

let defaultModels = [
    "TP/tantor/hybrid_coreml/punc/punc_model.mlmodelc",
    "euclid/grapheme-encoder/grapheme-postitn.mlmodelc",
    "euclid/phoneme-encoder/phoneme.mlmodelc",
    "qnnlm/unified_iOS_fofeClassDependent.mil/msg_fofe.mlmodelc",
]
let modelPaths: [String]
if CommandLine.arguments.count > 1 {
    modelPaths = Array(CommandLine.arguments.dropFirst())
} else {
    modelPaths = defaultModels
}

var failures = 0
for path in modelPaths {
    let url: URL
    if path.hasPrefix("/") {
        url = URL(fileURLWithPath: path)
    } else {
        url = assetRoot.appendingPathComponent(path)
    }
    print("\n==== \(url.lastPathComponent) ====")
    do {
        try inspectModel(url)
    } catch {
        failures += 1
        print("FAILED: \(error)")
    }
}
print("\nprocess peak rss(dynamic)=\(residentMemoryBytes()) bytes")
if failures > 0 {
    exit(EXIT_FAILURE)
}
