import CoreML
import Foundation

struct Req: Decodable {
    let model: String
    let tokens: [Int]
    let features: [[Int]]
}

struct Out: Encodable {
    let name: String
    let shape: [Int]
    let data: [Float]
}

struct Resp: Encodable {
    let outputs: [Out]
}

let data = FileHandle.standardInput.readDataToEndOfFile()
let req = try JSONDecoder().decode(Req.self, from: data)
let tokenCount = req.tokens.count
let width = req.features.first?.count ?? 48
let input = try MLMultiArray(shape: [1, 53, 49], dataType: .float32)
for row in 0..<53 {
    input[row * 49 + 0] = NSNumber(value: row < tokenCount ? Float(req.tokens[row]) : 0)
    for column in 0..<48 {
        input[row * 49 + 1 + column] = NSNumber(
            value: row < tokenCount ? Float(req.features[row][column]) : 0
        )
    }
}
let phase = try MLMultiArray(shape: [1], dataType: .float32)
phase[0] = 0
let cfg = MLModelConfiguration()
cfg.computeUnits = .cpuOnly
let model = try MLModel(contentsOf: URL(fileURLWithPath: req.model), configuration: cfg)
let pred = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: [
    "input_1": MLFeatureValue(multiArray: input),
    "keras_learning_phase": MLFeatureValue(multiArray: phase),
]))
var outs: [Out] = []
for name in pred.featureNames.sorted() {
    guard let arr = pred.featureValue(for: name)?.multiArrayValue else { continue }
    let shape = arr.shape.map { $0.intValue }
    var vals: [Float] = []
    vals.reserveCapacity(arr.count)
    for i in 0..<arr.count { vals.append(Float(truncating: arr[i])) }
    outs.append(Out(name: name, shape: shape, data: vals))
}
let enc = JSONEncoder()
FileHandle.standardOutput.write(try enc.encode(Resp(outputs: outs)))
