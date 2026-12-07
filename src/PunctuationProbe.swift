import CoreML
import Foundation

struct Request: Decodable {
    let model: String
    let tokens: [Int]
    let features: [[Int]]
    let tokenPosition: String?
}

struct Response: Encodable {
    let logits: [[Float]]
    let shape: [Int]
    let strides: [Int]
}

let data = FileHandle.standardInput.readDataToEndOfFile()
let request = try JSONDecoder().decode(Request.self, from: data)
guard !request.tokens.isEmpty, request.tokens.count <= 53 else {
    throw NSError(
        domain: "PunctuationProbe",
        code: 1,
        userInfo: [NSLocalizedDescriptionKey: "Expected non-empty chunk <= 53 tokens"]
    )
}
guard !request.features.isEmpty else {
    throw NSError(
        domain: "PunctuationProbe",
        code: 2,
        userInfo: [NSLocalizedDescriptionKey: "Feature matrix is empty"]
    )
}
guard request.tokens.count == request.features.count else {
    throw NSError(
        domain: "PunctuationProbe",
        code: 5,
        userInfo: [NSLocalizedDescriptionKey: "Token and feature counts differ"]
    )
}

let width = request.features[0].count
let tokenCount = request.features.count
guard width == 48 else {
    throw NSError(
        domain: "PunctuationProbe",
        code: 3,
        userInfo: [NSLocalizedDescriptionKey: "Expected 48 feature columns"]
    )
}

let tokenShape: [NSNumber] = [
    1, NSNumber(value: request.tokens.count), 1
]
let featureShape: [NSNumber] = [
    1, NSNumber(value: tokenCount), NSNumber(value: width)
]
let tokenArray = try MLMultiArray(
    shape: tokenShape,
    dataType: .float32
)
let featureArray = try MLMultiArray(
    shape: featureShape,
    dataType: .float32
)
for index in request.tokens.indices {
    tokenArray[index] = NSNumber(value: Float(request.tokens[index]))
}
for row in 0..<tokenCount {
    for column in 0..<width {
        let offset = row * width + column
        featureArray[offset] = NSNumber(
            value: Float(request.features[row][column])
        )
    }
}

let input = try MLMultiArray(shape: [1, 53, 49], dataType: .float32)
for row in 0..<53 {
    let tokenColumn = request.tokenPosition == "last" ? 48 : 0
    let featureOffset = request.tokenPosition == "last" ? 0 : 1
    input[row * 49 + tokenColumn] = NSNumber(
        value: row < request.tokens.count
            ? Float(request.tokens[row])
            : 0
    )
    for column in 0..<48 {
        input[row * 49 + column + featureOffset] = NSNumber(
            value: row < tokenCount
                ? Float(request.features[row][column])
                : 0
        )
    }
}
let phase = try MLMultiArray(shape: [1], dataType: .float32)
phase[0] = NSNumber(value: Float(0))

let configuration = MLModelConfiguration()
configuration.computeUnits = .cpuOnly
let model = try MLModel(
    contentsOf: URL(fileURLWithPath: request.model),
    configuration: configuration
)
let prediction = try model.prediction(
    from: MLDictionaryFeatureProvider(dictionary: [
        "input_1": MLFeatureValue(multiArray: input),
        "keras_learning_phase": MLFeatureValue(multiArray: phase),
    ])
)
guard
    let output = prediction.featureValue(
        for: "punc_label/Reshape_1"
    )?.multiArrayValue
else {
    throw NSError(
        domain: "PunctuationProbe",
        code: 4,
        userInfo: [NSLocalizedDescriptionKey: "Missing punc output"]
    )
}
let labels = output.shape.count > 2 ? output.shape[2].intValue : 16
// The compiled network always returns 53 rows: 51 usable token rows plus
// the two boundary rows reserved by Apple's chunk-length contract.  Do not
// clamp this to the number of populated request rows, otherwise the second
// boundary/context row is silently discarded before the caller can select
// the native output slice.
let rows = min(53, output.count / max(1, labels))
var logits: [[Float]] = []
logits.reserveCapacity(rows)
for row in 0..<rows {
    var values: [Float] = []
    values.reserveCapacity(labels)
    for label in 0..<labels {
        let indices = [NSNumber(value: 0), NSNumber(value: row), NSNumber(value: label)]
        values.append(
            Float(truncating: output[indices])
        )
    }
    logits.append(values)
}
FileHandle.standardOutput.write(
    try JSONEncoder().encode(
        Response(
            logits: logits,
            shape: output.shape.map(\.intValue),
            strides: output.strides.map(\.intValue)
        )
    )
)
