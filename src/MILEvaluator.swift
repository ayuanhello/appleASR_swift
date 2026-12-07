import Foundation

// Evaluator for Apple MIL programs (the .mil graphs the runtime executes via
// Espresso/CoreML).  MILProgram parses a program; MILEngine executes its ops in
// Swift.  Used to reproduce the VAD / Conformer / QNNLM graphs op-by-op when a
// CoreML/BNNS path is not bit-identical to the simulator.
//
// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

// Minimal interpreter for the Espresso MIL programs shipped in the speech
// asset (e.g. AM-Conformer/espresso/encoder/model.mil).  The simulator runs
// these programs directly; executing the same program with the same weight
// blobs is the only way to reproduce its acoustic model numerically.
//
// Design notes:
//  - Tensors keep an fp16/fp32/int8/int32/bool dtype tag.  Math is done in
//    Float (fp32) and fp16-typed outputs are rounded through Float16 exactly
//    like the runtime's fp16 intermediate buffers.
//  - Weight blobs live in weight.bin records: a 64-byte header (magic
//    0xDEADBEEF, kind, byte size) followed by the payload.

enum MILDType: String {
    case fp16, fp32, int8, int32, bool, string
}

struct MILTensor {
    var dtype: MILDType
    var shape: [Int]
    var data: [Float]

    var count: Int { data.count }

    init(dtype: MILDType, shape: [Int], data: [Float]) {
        self.dtype = dtype
        self.shape = shape
        if dtype == .fp16 {
            self.data = data.map { Float(Float16($0)) }
        } else {
            self.data = data
        }
    }
}

enum MILValue {
    case tensor(MILTensor)
    case string(String)
    case ints([Int])
    case bools([Bool])
    case float(Float)
    case int(Int)
    case bool(Bool)
}

enum MILError: Error, CustomStringConvertible {
    case parse(String)
    case eval(String)
    var description: String {
        switch self {
        case .parse(let message): return "MIL parse: \(message)"
        case .eval(let message): return "MIL eval: \(message)"
        }
    }
}

struct MILArgument {
    let key: String
    let value: MILArgumentValue
}

enum MILArgumentValue {
    case ref(String)
    case tuple([String])
    case tensor(dtype: MILDType, shape: [Int], literal: [Float]?,
                blob: (path: String, offset: Int)?, string: String?)
    case intScalar(Int)
    case floatScalar(Float, MILDType)
    case boolScalar(Bool)
    case stringScalar(String)
    case ints([Int])
    case bools([Bool])
    case string(String)
}

struct MILStatement {
    let outputs: [(name: String, dtype: MILDType, shape: [Int])]
    let op: String
    let args: [MILArgument]
}

final class MILProgram {
    let inputs: [(name: String, dtype: MILDType, shape: [Int])]
    let statements: [MILStatement]
    let returnNames: [String]
    let baseDirectory: URL

    init(url: URL) throws {
        baseDirectory = url.deletingLastPathComponent()
        let text = try String(contentsOf: url, encoding: .utf8)
        let parser = MILParser(text: text)
        let program = try parser.parse()
        inputs = program.inputs
        statements = program.statements
        returnNames = program.returns
    }
}

private struct MILParser {
    let text: String

    struct Parsed {
        let inputs: [(name: String, dtype: MILDType, shape: [Int])]
        let statements: [MILStatement]
        let returns: [String]
    }

    func parse() throws -> Parsed {
        guard let funcRange = text.range(of: "func main<") else {
            throw MILError.parse("missing function declaration")
        }
        guard let arrow = text.range(of: "} -> (") else {
            throw MILError.parse("missing function body")
        }
        guard let braceStart = topLevelCharacter("{",
                                                 in: text,
                                                 from: funcRange.lowerBound)
        else {
            throw MILError.parse("missing function body brace")
        }
        let headerText = String(text[funcRange.lowerBound..<braceStart])
        guard let parenOpen = headerText.firstIndex(of: "("),
              let parenClose = matching(headerText, from: parenOpen,
                                        open: "(", close: ")") else {
            throw MILError.parse("missing parameter list")
        }
        let parameterText = String(
            headerText[headerText.index(after: parenOpen)..<parenClose])
        let inputs = try parseDeclarations(parameterText)
        let bodyStart = text.index(after: braceStart)
        let body = String(text[bodyStart..<arrow.lowerBound])
        var statements: [MILStatement] = []
        for raw in splitTopLevel(body, separator: ";") {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            statements.append(try parseStatement(trimmed))
        }
        var returns: [String] = []
        let returnText = text[arrow.upperBound...]
        if let close = returnText.firstIndex(of: ")") {
            returns = returnText[returnText.startIndex..<close]
                .split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) }
        }
        return Parsed(inputs: inputs, statements: statements,
                      returns: returns)
    }

    func parseDeclarations(
        _ text: String
    ) throws -> [(name: String, dtype: MILDType, shape: [Int])] {
        var result: [(String, MILDType, [Int])] = []
        for piece in splitTopLevel(text, separator: ",") {
            let item = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            if item.isEmpty { continue }
            guard let type = parseTypePrefix(item) else {
                throw MILError.parse("bad declaration \(item)")
            }
            result.append(type)
        }
        return result
    }

    /// Parses `tensor<dtype, [shape]> name`.
    func parseTypePrefix(
        _ text: String
    ) -> (name: String, dtype: MILDType, shape: [Int])? {
        guard text.hasPrefix("tensor<") else { return nil }
        guard let close = matching(text, from: text.index(text.startIndex,
                                                         offsetBy: 6),
                                   open: "<", close: ">") else { return nil }
        let inner = String(
            text[text.index(text.startIndex, offsetBy: 7)..<close])
        guard let comma = inner.firstIndex(of: ",") else { return nil }
        let dtypeName = inner[..<comma].trimmingCharacters(in: .whitespaces)
        guard let dtype = MILDType(rawValue: dtypeName) else { return nil }
        let shapeText = inner[inner.index(after: comma)...]
            .trimmingCharacters(in: .whitespaces)
        let shape = parseIntList(shapeText)
        let rest = text[text.index(after: close)...]
            .trimmingCharacters(in: .whitespaces)
        return (rest, dtype, shape)
    }

    func parseStatement(_ text: String) throws -> MILStatement {
        guard let equals = topLevelIndex(of: "=", in: text) else {
            throw MILError.parse("missing = in \(text.prefix(80))")
        }
        let lhs = String(text[..<equals])
            .trimmingCharacters(in: .whitespaces)
        let rhs = String(text[text.index(after: equals)...])
            .trimmingCharacters(in: .whitespaces)
        var outputs: [(String, MILDType, [Int])] = []
        for piece in splitTopLevel(lhs, separator: ",") {
            let item = piece.trimmingCharacters(in: .whitespaces)
            guard let decl = parseTypePrefix(item) else {
                throw MILError.parse("bad lhs \(item)")
            }
            outputs.append(decl)
        }
        guard let parenOpen = rhs.firstIndex(of: "(") else {
            throw MILError.parse("missing op call in \(rhs.prefix(80))")
        }
        let op = String(rhs[..<parenOpen])
            .trimmingCharacters(in: .whitespaces)
        guard let parenClose = matching(rhs, from: parenOpen,
                                        open: "(", close: ")") else {
            throw MILError.parse("unbalanced args for \(op)")
        }
        var argsText = String(rhs[rhs.index(after: parenOpen)..<parenClose])
        let remainder = rhs[rhs.index(after: parenClose)...]
            .trimmingCharacters(in: .whitespaces)
        if remainder.hasPrefix("["), remainder.hasSuffix("]") {
            let bracket = remainder.dropFirst().dropLast()
            if argsText.trimmingCharacters(in: .whitespaces).isEmpty {
                argsText = String(bracket)
            }
        }
        var args: [MILArgument] = []
        for piece in splitTopLevel(argsText, separator: ",") {
            let item = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            if item.isEmpty { continue }
            guard let eq = topLevelIndex(of: "=", in: item) else { continue }
            let key = String(item[..<eq])
                .trimmingCharacters(in: .whitespaces)
            let value = String(item[item.index(after: eq)...])
                .trimmingCharacters(in: .whitespaces)
            args.append(MILArgument(key: key, value: parseValue(value)))
        }
        return MILStatement(outputs: outputs, op: op, args: args)
    }

    func parseValue(_ text: String) -> MILArgumentValue {
        if text.hasPrefix("tensor<") {
            return parseTensorLiteral(text)
        }
        if text.hasPrefix("(") {
            let inner = String(text.dropFirst().dropLast())
            let refs = splitTopLevel(inner, separator: ",").map {
                $0.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            return .tuple(refs)
        }
        if text.hasPrefix("\"") {
            return .stringScalar(String(text.dropFirst().dropLast()))
        }
        if let int = Int(text) { return .intScalar(int) }
        if let double = Double(text) { return .floatScalar(Float(double), .fp32) }
        if text == "true" { return .boolScalar(true) }
        if text == "false" { return .boolScalar(false) }
        return .ref(text)
    }

    func parseTensorLiteral(_ text: String) -> MILArgumentValue {
        guard text.hasPrefix("tensor<"),
              let typeClose = matching(text, from:
                text.index(text.startIndex, offsetBy: 6), open: "<",
                                       close: ">") else {
            return .tensor(dtype: .fp32, shape: [], literal: [], blob: nil,
                           string: nil)
        }
        let inner = String(
            text[text.index(text.startIndex, offsetBy: 7)..<typeClose])
        let parts = inner.split(separator: ",", maxSplits: 1,
                                omittingEmptySubsequences: false)
        let dtypeName = parts[0].trimmingCharacters(in: .whitespaces)
        let dtype = MILDType(rawValue: dtypeName) ?? .fp32
        let shapeText = parts.count > 1
            ? parts[1].trimmingCharacters(in: .whitespaces) : "[]"
        let shape = parseIntList(shapeText)
        let payload = text[text.index(after: typeClose)...]
            .trimmingCharacters(in: .whitespaces)
        guard payload.hasPrefix("("), payload.hasSuffix(")") else {
            return .tensor(dtype: dtype, shape: shape, literal: nil,
                           blob: nil, string: nil)
        }
        let content = String(payload.dropFirst().dropLast())
        if content.hasPrefix("BLOBFILE") {
            var path = ""
            var offset = 0
            if let pathRange = content.range(of: "\"") {
                let after = content[pathRange.upperBound...]
                if let end = after.firstIndex(of: "\"") {
                    path = String(after[..<end])
                }
            }
            if let offsetRange = content.range(of: "offset = tensor<uint64, []>(") {
                let rest = content[offsetRange.upperBound...]
                if let end = rest.firstIndex(of: ")") {
                    offset = Int(rest[..<end]) ?? 0
                }
            }
            return .tensor(dtype: dtype, shape: shape, literal: nil,
                           blob: (path, offset), string: nil)
        }
        if content.hasPrefix("\"") {
            return .tensor(dtype: dtype, shape: shape, literal: nil,
                           blob: nil, string: String(content.dropFirst()
                               .dropLast()))
        }
        if dtype == .bool {
            let values = content.trimmingCharacters(
                in: CharacterSet(charactersIn: "[] "))
                .split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) == "true" }
            return .bools(values)
        }
        let list = content.trimmingCharacters(
            in: CharacterSet(charactersIn: "[] "))
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
        if dtype == .string {
            return .string(list.first.map {
                String($0.dropFirst().dropLast())
            } ?? "")
        }
        if dtype == .int32 || dtype == .int8 {
            return .ints(list.compactMap { Int($0) })
        }
        let floats = list.compactMap { Float($0) }
        if shape.isEmpty {
            return .floatScalar(floats.first ?? 0, dtype)
        }
        return .tensor(dtype: dtype, shape: shape, literal: floats,
                       blob: nil, string: nil)
    }
}

// MARK: - Parsing helpers

private func topLevelCharacter(
    _ target: Character, in text: String, from start: String.Index
) -> String.Index? {
    var depth = 0
    var inString = false
    var index = start
    while index < text.endIndex {
        let ch = text[index]
        if ch == "\"" { inString.toggle() }
        if !inString {
            if ch == "(" || ch == "[" || ch == "<" { depth += 1 }
            if ch == ")" || ch == "]" || ch == ">" { depth -= 1 }
            if ch == "{" && depth == 0 { return index }
        }
        index = text.index(after: index)
    }
    return nil
}

private func matching(
    _ text: String, from start: String.Index, open: Character, close: Character
) -> String.Index? {
    var depth = 0
    var index = start
    var inString = false
    while index < text.endIndex {
        let ch = text[index]
        if ch == "\"" { inString.toggle() }
        if !inString {
            if ch == open { depth += 1 }
            if ch == close {
                depth -= 1
                if depth == 0 { return index }
            }
        }
        index = text.index(after: index)
    }
    return nil
}

private func splitTopLevel(
    _ text: String, separator: Character
) -> [String] {
    var result: [String] = []
    var current = ""
    var depth = 0
    var inString = false
    var index = text.startIndex
    while index < text.endIndex {
        let ch = text[index]
        if ch == "\"" { inString.toggle() }
        if !inString {
            if ch == "(" || ch == "[" || ch == "{" || ch == "<" { depth += 1 }
            if ch == ")" || ch == "]" || ch == "}" || ch == ">" { depth -= 1 }
            if ch == separator && depth == 0 {
                result.append(current)
                current = ""
                index = text.index(after: index)
                continue
            }
        }
        current.append(ch)
        index = text.index(after: index)
    }
    if !current.trimmingCharacters(in: .whitespaces).isEmpty {
        result.append(current)
    }
    return result
}

private func topLevelIndex(of target: Character, in text: String)
    -> String.Index? {
    var depth = 0
    var inString = false
    var index = text.startIndex
    while index < text.endIndex {
        let ch = text[index]
        if ch == "\"" { inString.toggle() }
        if !inString {
            if ch == "(" || ch == "[" || ch == "{" || ch == "<" { depth += 1 }
            if ch == ")" || ch == "]" || ch == "}" || ch == ">" { depth -= 1 }
            if ch == target && depth == 0 { return index }
        }
        index = text.index(after: index)
    }
    return nil
}

private func parseIntList(_ text: String) -> [Int] {
    let trimmed = text.trimmingCharacters(
        in: CharacterSet(charactersIn: "[] ")
    )
    if trimmed.isEmpty { return [] }
    return trimmed.split(separator: ",").compactMap {
        Int($0.trimmingCharacters(in: .whitespaces))
    }
}

// MARK: - Engine

final class MILEngine {
    let program: MILProgram
    private var values: [String: MILValue] = [:]
    private var blobCache: [String: Data] = [:]
    static var sharedBlobs: [String: Data] = [:]
    static let sharedLock = NSLock()
    private var useCounts: [String: Int] = [:]
    private var softmaxInputs: [String: (tensor: MILTensor, axis: Int)] = [:]
    private let locked = NSLock()

    init(program: MILProgram) {
        self.program = program
        for statement in program.statements {
            for argument in statement.args {
                switch argument.value {
                case .ref(let name):
                    useCounts[name, default: 0] += 1
                case .tuple(let names):
                    for name in names { useCounts[name, default: 0] += 1 }
                default:
                    break
                }
            }
        }
    }

    func setInput(_ name: String, _ tensor: MILTensor) {
        values[name] = .tensor(tensor)
    }

    func run() throws -> [String: MILTensor] {
        let trace = appleASRCachedEnvironment["MIL_TRACE"] != nil
        for statement in program.statements {
            if trace {
                fputs("\(statement.op) \(statement.outputs.first?.name ?? "?")\n",
                      stderr)
            }
            let results = try evaluate(statement)
            for (index, output) in statement.outputs.enumerated() {
                guard index < results.count else { break }
                values[output.name] = .tensor(results[index])
                if let dump = appleASRCachedEnvironment[
                    "MIL_DUMP"], dump.split(separator: ",").map(String.init)
                    .contains(output.name) {
                    let tensor = results[index]
                    let minimum = tensor.data.min() ?? 0
                    let maximum = tensor.data.max() ?? 0
                    fputs(String(format: "DUMP %@ shape=%@ min=%.5f max=%.5f "
                                 + "mean=%.5f\n", output.name,
                                 tensor.shape.map(String.init)
                                    .joined(separator: "x"),
                                 minimum, maximum,
                                 tensor.data.reduce(0, +)
                                    / Float(max(1, tensor.data.count))),
                          stderr)
                    if let dir = appleASRCachedEnvironment[
                        "MIL_DUMP_DIR"] {
                        let bits = tensor.data.map { $0.bitPattern
                            .littleEndian }
                        try? bits.withUnsafeBytes { Data($0) }.write(
                            to: URL(fileURLWithPath: dir)
                                .appendingPathComponent("\(output.name).f32"))
                    }
                }
            }
            if statement.op == "softmax", statement.outputs.count == 1,
               let inputArg = statement.args.first(where: { $0.key == "x" }),
               case .ref(let inputName) = inputArg.value,
               let axisArg = statement.args.first(where: {
                   $0.key == "axis"
               }), case .ref(let axisName) = axisArg.value,
               let inputTensor = try? tensor(inputName),
               let axis = try? int(axisName) {
                softmaxInputs[statement.outputs[0].name] =
                    (inputTensor, axis)
            }
            for argument in statement.args {
                switch argument.value {
                case .ref(let name):
                    release(name)
                case .tuple(let names):
                    for name in names { release(name) }
                default:
                    break
                }
            }
        }
        var output: [String: MILTensor] = [:]
        for name in program.returnNames {
            if case .tensor(let tensor)? = values[name] {
                output[name] = tensor
            }
        }
        return output
    }

    private func release(_ name: String) {
        guard let remaining = useCounts[name] else { return }
        if remaining <= 1 {
            useCounts[name] = 0
            values[name] = nil
        } else {
            useCounts[name] = remaining - 1
        }
    }

    // MARK: values

    private func tensor(_ name: String) throws -> MILTensor {
        if case .tensor(let tensor)? = values[name] { return tensor }
        throw MILError.eval("missing tensor \(name)")
    }

    private func ints(_ name: String) throws -> [Int] {
        switch values[name] {
        case .ints(let values)?: return values
        case .int(let value)?: return [value]
        case .tensor(let tensor)?: return tensor.data.map { Int($0) }
        default: throw MILError.eval("missing ints \(name)")
        }
    }

    private func int(_ name: String) throws -> Int {
        switch values[name] {
        case .int(let value)?: return value
        case .ints(let values)?:
            guard let first = values.first else {
                throw MILError.eval("empty ints \(name)")
            }
            return first
        case .tensor(let tensor)?:
            guard let first = tensor.data.first else {
                throw MILError.eval("empty tensor \(name)")
            }
            return Int(first)
        default: throw MILError.eval("missing int \(name)")
        }
    }

    private func scalar(_ name: String) throws -> Float {
        switch values[name] {
        case .float(let value)?: return value
        case .tensor(let tensor)?:
            guard let first = tensor.data.first else {
                throw MILError.eval("empty scalar \(name)")
            }
            return first
        default: throw MILError.eval("missing scalar \(name)")
        }
    }

    private func strings(_ name: String) throws -> String {
        switch values[name] {
        case .string(let value)?: return value
        case .tensor(let tensor)?:
            throw MILError.eval("tensor not string \(name) \(tensor.dtype)")
        default: throw MILError.eval("missing string \(name)")
        }
    }

    private func bools(_ name: String) throws -> [Bool] {
        switch values[name] {
        case .bools(let values)?: return values
        case .bool(let value)?: return [value]
        default: throw MILError.eval("missing bools \(name)")
        }
    }

    private func boolValue(_ name: String) throws -> Bool {
        switch values[name] {
        case .bool(let value)?: return value
        case .bools(let values)?:
            return values.first ?? false
        case .int(let value)?: return value != 0
        default: throw MILError.eval("missing bool \(name)")
        }
    }

    private func argValue(_ argument: MILArgumentValue) throws -> MILValue {
        switch argument {
        case .ref(let name):
            guard let value = values[name] else {
                throw MILError.eval("unknown reference \(name)")
            }
            return value
        case .tuple(let names):
            throw MILError.eval("tuple in scalar context \(names)")
        case .tensor(let dtype, let shape, let literal, let blob, let string):
            if let string {
                return .string(string)
            }
            if let blob {
                return .tensor(try loadBlob(path: blob.path,
                                            offset: blob.offset,
                                            dtype: dtype, shape: shape))
            }
            let data = literal ?? []
            return .tensor(MILTensor(dtype: dtype, shape: shape, data: data))
        case .intScalar(let value):
            return .int(value)
        case .floatScalar(let value, _):
            return .float(value)
        case .boolScalar(let value):
            return .bool(value)
        case .stringScalar(let value):
            return .string(value)
        case .ints(let values):
            return .ints(values)
        case .bools(let values):
            return .bools(values)
        case .string(let value):
            return .string(value)
        }
    }

    private func loadBlob(path: String, offset: Int, dtype: MILDType,
                          shape: [Int]) throws -> MILTensor {
        let relative = path.replacingOccurrences(of: "@model_path/", with: "")
        let url = program.baseDirectory.appendingPathComponent(relative)
        let key = url.path
        let data: Data
        if let cached = blobCache[key] {
            data = cached
        } else {
            MILEngine.sharedLock.lock()
            let shared = MILEngine.sharedBlobs[key]
            MILEngine.sharedLock.unlock()
            if let shared {
                blobCache[key] = shared
                data = shared
            } else {
                data = try Data(contentsOf: url)
                blobCache[key] = data
                MILEngine.sharedLock.lock()
                MILEngine.sharedBlobs[key] = data
                MILEngine.sharedLock.unlock()
            }
        }
        let count = shape.reduce(1, *)
        let payloadStart = offset + 64
        var result = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) in
            let base = buffer.baseAddress!.advanced(by: payloadStart)
            switch dtype {
            case .int8:
                let pointer = base.assumingMemoryBound(to: Int8.self)
                for index in 0..<count {
                    result[index] = Float(pointer[index])
                }
            case .fp16:
                let pointer = base.assumingMemoryBound(to: UInt16.self)
                for index in 0..<count {
                    result[index] = Float(Float16(bitPattern: pointer[index]))
                }
            case .fp32:
                let pointer = base.assumingMemoryBound(to: Float.self)
                for index in 0..<count { result[index] = pointer[index] }
            default:
                break
            }
        }
        return MILTensor(dtype: dtype, shape: shape, data: result)
    }

    // MARK: statement evaluation

    private func evaluate(_ statement: MILStatement) throws -> [MILTensor] {
        let op = statement.op
        func argument(_ key: String) -> MILArgument? {
            statement.args.first { $0.key == key }
        }
        func tensorArg(_ key: String) throws -> MILTensor {
            guard let value = argument(key) else {
                throw MILError.eval("\(op): missing \(key)")
            }
            switch try argValue(value.value) {
            case .tensor(let tensor): return tensor
            case .float(let scalar):
                return MILTensor(dtype: .fp32, shape: [], data: [scalar])
            case .int(let scalar):
                return MILTensor(dtype: .int32, shape: [], data: [Float(scalar)])
            case .ints(let ints):
                return MILTensor(dtype: .int32, shape: [ints.count],
                                 data: ints.map { Float($0) })
            case .bools(let bools):
                return MILTensor(dtype: .bool, shape: [bools.count],
                                 data: bools.map { $0 ? 1 : 0 })
            default: throw MILError.eval("\(op): \(key) not tensor")
            }
        }
        func nameArg(_ key: String) throws -> String {
            guard case .ref(let name) = argument(key)?.value else {
                throw MILError.eval("\(op): \(key) not a name")
            }
            return name
        }
        func intsArg(_ key: String) throws -> [Int] {
            guard let value = argument(key) else {
                throw MILError.eval("\(op): missing \(key)")
            }
            switch try argValue(value.value) {
            case .ints(let ints): return ints
            case .int(let value): return [value]
            case .tensor(let tensor): return tensor.data.map { Int($0) }
            default: throw MILError.eval("\(op): \(key) not ints")
            }
        }
        func intArg(_ key: String) throws -> Int {
            guard let value = argument(key) else {
                throw MILError.eval("\(op): missing \(key)")
            }
            switch try argValue(value.value) {
            case .int(let value): return value
            case .ints(let values): return values.first ?? 0
            case .tensor(let tensor): return Int(tensor.data.first ?? 0)
            default: throw MILError.eval("\(op): \(key) not int")
            }
        }
        func scalarArg(_ key: String) throws -> Float {
            guard let value = argument(key) else {
                throw MILError.eval("\(op): missing \(key)")
            }
            switch try argValue(value.value) {
            case .float(let value): return value
            case .tensor(let tensor):
                return tensor.data.first ?? 0
            case .int(let value): return Float(value)
            default: throw MILError.eval("\(op): \(key) not scalar")
            }
        }
        func boolArg(_ key: String) throws -> Bool {
            guard let value = argument(key) else {
                throw MILError.eval("\(op): missing \(key)")
            }
            switch try argValue(value.value) {
            case .bool(let value): return value
            case .bools(let values): return values.first ?? false
            case .int(let value): return value != 0
            default: throw MILError.eval("\(op): \(key) not bool")
            }
        }
        func stringArg(_ key: String) throws -> String {
            guard let value = argument(key) else {
                throw MILError.eval("\(op): missing \(key)")
            }
            switch try argValue(value.value) {
            case .string(let value): return value
            case .tensor(let tensor) where tensor.dtype == .string:
                return ""
            default: throw MILError.eval("\(op): \(key) not string")
            }
        }
        func tupleArg(_ key: String) throws -> [MILTensor] {
            guard let value = argument(key) else {
                throw MILError.eval("\(op): missing \(key)")
            }
            guard case .tuple(let names) = value.value else {
                throw MILError.eval("\(op): \(key) not tuple")
            }
            return try names.map { try tensor($0) }
        }

        let outputDType = statement.outputs.first?.dtype ?? .fp32
        let outputShape = statement.outputs.first?.shape ?? []

        switch op {
        case "const":
            guard let value = argument("val") else {
                let name = statement.outputs.first?.name ?? "?"
                let keys = statement.args.map { $0.key }
                    .joined(separator: ",")
                throw MILError.eval("const without val: \(name) keys=\(keys)")
            }
            switch try argValue(value.value) {
            case .string(let string):
                values[statement.outputs[0].name] = .string(string)
                return []
            case .ints(let ints):
                values[statement.outputs[0].name] = .ints(ints)
                return []
            case .bools(let bools):
                values[statement.outputs[0].name] = .bools(bools)
                return []
            case .int(let value):
                values[statement.outputs[0].name] = .int(value)
                return []
            case .float(let value):
                values[statement.outputs[0].name] = .float(value)
                return []
            case .bool(let value):
                values[statement.outputs[0].name] = .bool(value)
                return []
            case .tensor(let tensor):
                return [tensor]
            }
        case "cast":
            let x = try tensorArg("x")
            let dtype = try stringArg("dtype")
            let target = MILDType(rawValue: dtype) ?? .fp32
            return [MILTensor(dtype: target, shape: x.shape, data: x.data)]
        case "add", "sub", "mul":
            let a = try tensorArg("x")
            let b = try tensorArg("y")
            let (left, right, shape) = try broadcastPair(a, b)
            var data = [Float](repeating: 0, count: left.data.count)
            for index in data.indices {
                switch op {
                case "add": data[index] = left.data[index] + right.data[index]
                case "sub": data[index] = left.data[index] - right.data[index]
                default: data[index] = left.data[index] * right.data[index]
                }
            }
            return [MILTensor(dtype: outputDType, shape: shape, data: data)]
        case "abs":
            let x = try tensorArg("x")
            return [MILTensor(dtype: outputDType, shape: x.shape,
                              data: x.data.map { abs($0) })]
        case "relu":
            let x = try tensorArg("x")
            return [MILTensor(dtype: outputDType, shape: x.shape,
                              data: x.data.map { max(0, $0) })]
        case "sigmoid":
            let x = try tensorArg("x")
            return [MILTensor(dtype: outputDType, shape: x.shape,
                              data: x.data.map { 1 / (1 + expf(-$0)) })]
        case "silu":
            let x = try tensorArg("x")
            return [MILTensor(dtype: outputDType, shape: x.shape,
                              data: x.data.map { $0 / (1 + expf(-$0)) })]
        case "sin":
            let x = try tensorArg("x")
            return [MILTensor(dtype: outputDType, shape: x.shape,
                              data: x.data.map { sinf($0) })]
        case "log":
            let x = try tensorArg("x")
            let epsilon = try scalarArg("epsilon")
            if let inputArg = argument("x"),
               case .ref(let inputName) = inputArg.value,
               let fusion = softmaxInputs[inputName] {
                let logits = fusion.tensor
                let axis = fusion.axis < 0
                    ? fusion.axis + logits.shape.count : fusion.axis
                let axisStride = stridesFor(logits.shape)[axis]
                let axisCount = logits.shape[axis]
                let total = logits.data.count
                var output = [Float](repeating: 0, count: total)
                for flat in 0..<total
                    where (flat / axisStride) % axisCount == 0 {
                    var maximum = -Float.greatestFiniteMagnitude
                    for step in 0..<axisCount {
                        maximum = max(maximum,
                                      logits.data[flat + step * axisStride])
                    }
                    var sum: Float = 0
                    for step in 0..<axisCount {
                        var value = expf(logits.data[flat + step * axisStride]
                            - maximum)
                        if fp16Softmax { value = Float(Float16(value)) }
                        sum += value
                        if fp16Softmax { sum = Float(Float16(sum)) }
                    }
                    let logSum = maximum + logf(sum + epsilon)
                    for step in 0..<axisCount {
                        output[flat + step * axisStride] =
                            logits.data[flat + step * axisStride] - logSum
                    }
                }
                return [MILTensor(dtype: outputDType, shape: x.shape,
                                  data: output)]
            }
            return [MILTensor(dtype: outputDType, shape: x.shape,
                              data: x.data.map { logf($0 + epsilon) })]
        case "rsqrt":
            let x = try tensorArg("x")
            let epsilon = try scalarArg("epsilon")
            return [MILTensor(dtype: outputDType, shape: x.shape,
                              data: x.data.map { 1 / sqrtf($0 + epsilon) })]
        case "clip":
            let x = try tensorArg("x")
            let alpha = try scalarArg("alpha")
            let beta = try scalarArg("beta")
            return [MILTensor(dtype: outputDType, shape: x.shape,
                              data: x.data.map { min(max($0, alpha), beta) })]
        case "softmax":
            let x = try tensorArg("x")
            let axis = try intArg("axis")
            return [try softmax(x, axis: axis, dtype: outputDType)]
        case "reduce_sum":
            let x = try tensorArg("x")
            let axes = try intsArg("axes")
            let keep = try boolArg("keep_dims")
            return [try reduceSum(x, axes: axes, keep: keep,
                                  dtype: outputDType)]
        case "transpose":
            let x = try tensorArg("x")
            let perm = try intsArg("perm")
            return [try transpose(x, perm: perm, dtype: outputDType)]
        case "reshape":
            let x = try tensorArg("x")
            let shape = try intsArg("shape")
            let resolved = try resolveShape(shape, count: x.data.count)
            return [MILTensor(dtype: outputDType, shape: resolved,
                              data: x.data)]
        case "expand_dims":
            let x = try tensorArg("x")
            let axes = try intsArg("axes")
            return [try expandDims(x, axes: axes, dtype: outputDType)]
        case "squeeze":
            let x = try tensorArg("x")
            let axes = try intsArg("axes")
            return [try squeeze(x, axes: axes, dtype: outputDType)]
        case "slice_by_index":
            let x = try tensorArg("x")
            let begin = try intsArg("begin")
            return [try slice(x, begin: begin, expected: outputShape,
                              dtype: outputDType)]
        case "split":
            let x = try tensorArg("x")
            let axis = try intArg("axis")
            let sizes = try intsArg("split_sizes")
            return try split(x, axis: axis, sizes: sizes)
        case "concat":
            let parts = try tupleArg("values")
            let axis = try intArg("axis")
            let interleave = try boolArg("interleave")
            return [try concat(parts, axis: axis, interleave: interleave,
                               dtype: outputDType)]
        case "linear":
            let x = try tensorArg("x")
            let weight = try tensorArg("weight")
            let bias = try tensorArg("bias")
            return [try linear(x, weight: weight, bias: bias,
                               dtype: outputDType)]
        case "conv":
            let x = try tensorArg("x")
            let weight = try tensorArg("weight")
            let bias = try tensorArg("bias")
            let strides = try intsArg("strides")
            let dilations = try intsArg("dilations")
            let groups = try intArg("groups")
            let pad = try intsArg("pad")
            let padType = try stringArg("pad_type")
            return [try convolution(x, weight: weight, bias: bias,
                                    strides: strides, dilations: dilations,
                                    groups: groups, pad: pad,
                                    padType: padType, dtype: outputDType)]
        case "batch_norm":
            let x = try tensorArg("x")
            let gamma = try tensorArg("gamma")
            let beta = try tensorArg("beta")
            let mean = try tensorArg("mean")
            let variance = try tensorArg("variance")
            let epsilon = try scalarArg("epsilon")
            return [try batchNorm(x, gamma: gamma, beta: beta, mean: mean,
                                  variance: variance, epsilon: epsilon,
                                  dtype: outputDType)]
        case "einsum":
            let equation = try stringArg("equation")
            let operands = try tupleArg("values")
            return [try einsum(equation, operands, dtype: outputDType)]
        case "constexpr_affine_dequantize":
            let data = try tensorArg("quantized_data")
            let scale = try tensorArg("scale")
            let zero = try tensorArg("zero_point")
            let axis = try intArg("axis")
            return [try dequantize(data, scale: scale, zero: zero,
                                   axis: axis, dtype: outputDType)]
        default:
            throw MILError.eval("unsupported op \(op)")
        }
    }

    private func intsArgBool(_ key: String, _ statement: MILStatement)
        throws -> [Bool] {
        guard let argument = statement.args.first(where: { $0.key == key })
        else { throw MILError.eval("missing \(key)") }
        switch argument.value {
        case .ref(let name): return try bools(name)
        case .boolScalar(let value): return [value]
        default: return [false]
        }
    }

    private func resolveShape(_ shape: [Int], count: Int) throws -> [Int] {
        var result = shape
        if let index = result.firstIndex(where: { $0 < 0 }) {
            var product = 1
            for (offset, value) in result.enumerated() where offset != index {
                product *= value
            }
            result[index] = product == 0 ? 0 : count / product
        }
        return result
    }

    // MARK: tensor math

    private func broadcastPair(
        _ a: MILTensor, _ b: MILTensor
    ) throws -> (MILTensor, MILTensor, [Int]) {
        let rank = max(a.shape.count, b.shape.count)
        var shapeA = [Int](repeating: 1, count: rank - a.shape.count) + a.shape
        var shapeB = [Int](repeating: 1, count: rank - b.shape.count) + b.shape
        var result = [Int](repeating: 1, count: rank)
        for index in 0..<rank {
            if shapeA[index] == shapeB[index] {
                result[index] = shapeA[index]
            } else if shapeA[index] == 1 {
                result[index] = shapeB[index]
                shapeA[index] = shapeB[index]
            } else if shapeB[index] == 1 {
                result[index] = shapeA[index]
                shapeB[index] = shapeA[index]
            } else {
                throw MILError.eval("broadcast mismatch \(a.shape) \(b.shape)")
            }
        }
        let left = try broadcast(a, to: shapeA)
        let right = try broadcast(b, to: shapeB)
        return (left, right, result)
    }

    private func broadcast(_ tensor: MILTensor, to shape: [Int])
        throws -> MILTensor {
        if tensor.shape == shape { return tensor }
        let rank = shape.count
        let padded = [Int](repeating: 1, count: rank - tensor.shape.count)
            + tensor.shape
        var strides = [Int](repeating: 0, count: rank)
        var stride = 1
        for index in (0..<rank).reversed() {
            strides[index] = stride
            stride *= padded[index]
        }
        var output = [Float](repeating: 0, count: shape.reduce(1, *))
        let outputStrides = stridesFor(shape)
        for flat in 0..<output.count {
            var remainder = flat
            var source = 0
            for index in 0..<rank {
                let coordinate = remainder / outputStrides[index]
                remainder %= outputStrides[index]
                let sourceCoordinate = padded[index] == 1 ? 0 : coordinate
                source += sourceCoordinate * strides[index]
            }
            output[flat] = tensor.data[source]
        }
        return MILTensor(dtype: tensor.dtype, shape: shape, data: output)
    }

    private func stridesFor(_ shape: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: shape.count)
        var stride = 1
        for index in (0..<shape.count).reversed() {
            strides[index] = stride
            stride *= shape[index]
        }
        return strides
    }

    private var fp16Softmax: Bool {
        appleASRCachedEnvironment["MIL_SOFTMAX_FP16"] != nil
    }

    private func softmax(_ x: MILTensor, axis: Int,
                         dtype: MILDType) throws -> MILTensor {
        let normalized = axis < 0 ? axis + x.shape.count : axis
        guard normalized >= 0 && normalized < x.shape.count else {
            throw MILError.eval("softmax axis out of range")
        }
        let axisStride = stridesFor(x.shape)[normalized]
        let axisCount = x.shape[normalized]
        let total = x.data.count
        var data = [Float](repeating: 0, count: total)
        for flat in 0..<total where (flat / axisStride) % axisCount == 0 {
            var maximum = -Float.greatestFiniteMagnitude
            for step in 0..<axisCount {
                maximum = max(maximum, x.data[flat + step * axisStride])
            }
            var sum: Float = 0
            for step in 0..<axisCount {
                var value = expf(x.data[flat + step * axisStride] - maximum)
                if fp16Softmax { value = Float(Float16(value)) }
                data[flat + step * axisStride] = value
                sum += value
                if fp16Softmax { sum = Float(Float16(sum)) }
            }
            for step in 0..<axisCount {
                data[flat + step * axisStride] /= sum
            }
        }
        return MILTensor(dtype: dtype, shape: x.shape, data: data)
    }

    private func reduceSum(_ x: MILTensor, axes: [Int], keep: Bool,
                           dtype: MILDType) throws -> MILTensor {
        let rank = x.shape.count
        let normalized = Set(axes.map { $0 < 0 ? $0 + rank : $0 })
        if appleASRCachedEnvironment["MIL_TRACE"] != nil {
            fputs("  reduce_sum x=\(x.shape) axes=\(axes) keep=\(keep)\n",
                  stderr)
        }
        var outputShape: [Int] = []
        for index in 0..<rank {
            if normalized.contains(index) {
                if keep { outputShape.append(1) }
            } else {
                outputShape.append(x.shape[index])
            }
        }
        let inStrides = stridesFor(x.shape)
        let outShape = outputShape.isEmpty ? [1] : outputShape
        let outStrides = stridesFor(outShape)
        var output = [Float](repeating: 0, count: outShape.reduce(1, *))
        for flat in 0..<x.data.count {
            var remainder = flat
            var target = 0
            var outAxis = 0
            for index in 0..<rank {
                let coordinate = remainder / inStrides[index]
                remainder %= inStrides[index]
                if normalized.contains(index) {
                    if keep { outAxis += 1 }
                } else {
                    target += coordinate * outStrides[outAxis]
                    outAxis += 1
                }
            }
            output[target] += x.data[flat]
        }
        if appleASRCachedEnvironment["MIL_TRACE"] != nil {
            fputs("  reduce_sum done out=\(outShape)\n", stderr)
        }
        return MILTensor(dtype: dtype, shape: outShape, data: output)
    }

    private func transpose(_ x: MILTensor, perm: [Int],
                           dtype: MILDType) throws -> MILTensor {
        guard perm.count == x.shape.count,
              Set(perm) == Set(0..<perm.count) else {
            throw MILError.eval("bad perm \(perm) for \(x.shape)")
        }
        let outputShape = perm.map { x.shape[$0] }
        let inStrides = stridesFor(x.shape)
        let outStrides = stridesFor(outputShape)
        var output = [Float](repeating: 0, count: x.data.count)
        for flat in 0..<x.data.count {
            var remainder = flat
            var source = 0
            for axis in 0..<perm.count {
                let coordinate = remainder / outStrides[axis]
                remainder %= outStrides[axis]
                source += coordinate * inStrides[perm[axis]]
            }
            output[flat] = x.data[source]
        }
        return MILTensor(dtype: dtype, shape: outputShape, data: output)
    }

    private func expandDims(_ x: MILTensor, axes: [Int],
                            dtype: MILDType) throws -> MILTensor {
        var shape = x.shape
        let outRank = shape.count + axes.count
        let normalized = axes.map { $0 < 0 ? $0 + outRank : $0 }.sorted()
        for axis in normalized {
            shape.insert(1, at: axis)
        }
        return MILTensor(dtype: dtype, shape: shape, data: x.data)
    }

    private func squeeze(_ x: MILTensor, axes: [Int],
                         dtype: MILDType) throws -> MILTensor {
        let rank = x.shape.count
        let normalized = Set(axes.map { $0 < 0 ? $0 + rank : $0 })
        var shape: [Int] = []
        for index in 0..<rank where !normalized.contains(index) {
            shape.append(x.shape[index])
        }
        if shape.isEmpty { shape = [1] }
        return MILTensor(dtype: dtype, shape: shape, data: x.data)
    }

    private func slice(_ x: MILTensor, begin: [Int], expected: [Int],
                       dtype: MILDType) throws -> MILTensor {
        let rank = x.shape.count
        var starts = [Int](repeating: 0, count: rank)
        for index in 0..<min(rank, begin.count) {
            var value = begin[index]
            if value < 0 { value += x.shape[index] }
            starts[index] = max(0, min(value, x.shape[index]))
        }
        var lengths = [Int](repeating: 1, count: rank)
        for index in 0..<rank {
            if index < expected.count && expected[index] > 0 {
                lengths[index] = expected[index]
            } else {
                lengths[index] = x.shape[index] - starts[index]
            }
        }
        let inStrides = stridesFor(x.shape)
        let outStrides = stridesFor(lengths)
        var output = [Float](repeating: 0, count: lengths.reduce(1, *))
        for flat in 0..<output.count {
            var remainder = flat
            var source = 0
            for axis in 0..<rank {
                let coordinate = remainder / outStrides[axis]
                remainder %= outStrides[axis]
                source += (starts[axis] + coordinate) * inStrides[axis]
            }
            output[flat] = x.data[source]
        }
        return MILTensor(dtype: dtype, shape: lengths, data: output)
    }

    private func split(_ x: MILTensor, axis: Int,
                       sizes: [Int]) throws -> [MILTensor] {
        let normalized = axis < 0 ? axis + x.shape.count : axis
        let strides = stridesFor(x.shape)
        var pieces: [MILTensor] = []
        var start = 0
        for size in sizes {
            var shape = x.shape
            shape[normalized] = size
            var output = [Float](repeating: 0, count: shape.reduce(1, *))
            let outStrides = stridesFor(shape)
            for flat in 0..<output.count {
                var remainder = flat
                var source = 0
                for index in 0..<shape.count {
                    let coordinate = remainder / outStrides[index]
                    remainder %= outStrides[index]
                    let sourceCoordinate = index == normalized
                        ? coordinate + start : coordinate
                    source += sourceCoordinate * strides[index]
                }
                output[flat] = x.data[source]
            }
            pieces.append(MILTensor(dtype: x.dtype, shape: shape,
                                    data: output))
            start += size
        }
        return pieces
    }

    private func concat(_ parts: [MILTensor], axis: Int, interleave: Bool,
                        dtype: MILDType) throws -> MILTensor {
        guard !parts.isEmpty else { throw MILError.eval("concat empty") }
        let normalized = axis < 0 ? axis + parts[0].shape.count : axis
        var shape = parts[0].shape
        shape[normalized] = parts.reduce(0) { $0 + $1.shape[normalized] }
        let outStrides = stridesFor(shape)
        var output = [Float](repeating: 0, count: shape.reduce(1, *))
        var offset = 0
        for part in parts {
            let inStrides = stridesFor(part.shape)
            for flat in 0..<part.data.count {
                var remainder = flat
                var target = 0
                for index in 0..<part.shape.count {
                    let coordinate = remainder / inStrides[index]
                    remainder %= inStrides[index]
                    let targetCoordinate = index == normalized
                        ? coordinate + offset : coordinate
                    target += targetCoordinate * outStrides[index]
                }
                output[target] = part.data[flat]
            }
            offset += part.shape[normalized]
        }
        _ = interleave
        return MILTensor(dtype: dtype, shape: shape, data: output)
    }

    private func linear(_ x: MILTensor, weight: MILTensor, bias: MILTensor,
                        dtype: MILDType) throws -> MILTensor {
        guard x.shape.count >= 1, weight.shape.count == 2 else {
            throw MILError.eval("linear shapes \(x.shape) \(weight.shape)")
        }
        let input = x.shape.last!
        let outputSize = weight.shape[0]
        guard weight.shape[1] == input else {
            throw MILError.eval("linear weight \(weight.shape) vs \(input)")
        }
        var outShape = x.shape
        outShape[outShape.count - 1] = outputSize
        var output = [Float](repeating: 0, count: outShape.reduce(1, *))
        let rows = x.data.count / input
        for row in 0..<rows {
            for outIndex in 0..<outputSize {
                var sum: Float = bias.data.count > outIndex
                    ? bias.data[outIndex] : 0
                for column in 0..<input {
                    sum += x.data[row * input + column]
                        * weight.data[outIndex * input + column]
                }
                output[row * outputSize + outIndex] = sum
            }
        }
        return MILTensor(dtype: dtype, shape: outShape, data: output)
    }

    private func convolution(
        _ x: MILTensor, weight: MILTensor, bias: MILTensor,
        strides: [Int], dilations: [Int], groups: Int, pad: [Int],
        padType: String, dtype: MILDType
    ) throws -> MILTensor {
        guard x.shape.count == 4, weight.shape.count == 4 else {
            throw MILError.eval("conv shapes \(x.shape) \(weight.shape)")
        }
        let n = x.shape[0]
        let inChannels = x.shape[1]
        let inputHeight = x.shape[2]
        let inputWidth = x.shape[3]
        let outChannels = weight.shape[0]
        let kernelChannels = weight.shape[1]
        let kernelHeight = weight.shape[2]
        let kernelWidth = weight.shape[3]
        let strideHeight = strides.count > 0 ? strides[0] : 1
        let strideWidth = strides.count > 1 ? strides[1] : 1
        let dilationHeight = dilations.count > 0 ? dilations[0] : 1
        let dilationWidth = dilations.count > 1 ? dilations[1] : 1
        var padTop = 0
        var padBottom = 0
        var padLeft = 0
        var padRight = 0
        if padType == "custom", pad.count == 4 {
            padTop = pad[0]
            padBottom = pad[1]
            padLeft = pad[2]
            padRight = pad[3]
        } else if padType == "same" {
            let effectiveHeight = (kernelHeight - 1) * dilationHeight + 1
            let effectiveWidth = (kernelWidth - 1) * dilationWidth + 1
            padTop = (effectiveHeight - 1) / 2
            padBottom = effectiveHeight - 1 - padTop
            padLeft = (effectiveWidth - 1) / 2
            padRight = effectiveWidth - 1 - padLeft
        }
        let outputHeight = (inputHeight + padTop + padBottom
            - dilationHeight * (kernelHeight - 1) - 1) / strideHeight + 1
        let outputWidth = (inputWidth + padLeft + padRight
            - dilationWidth * (kernelWidth - 1) - 1) / strideWidth + 1
        let groupSize = max(1, outChannels / max(1, groups))
        let channelsPerGroup = inChannels / max(1, groups)
        var output = [Float](repeating: 0,
                             count: n * outChannels * outputHeight
                                * outputWidth)
        let inStrides = stridesFor(x.shape)
        let weightStrides = stridesFor(weight.shape)
        for batch in 0..<n {
            for outChannel in 0..<outChannels {
                let group = outChannel / max(1, groupSize)
                for outY in 0..<outputHeight {
                    for outX in 0..<outputWidth {
                        var sum: Float = bias.data.count > outChannel
                            ? bias.data[outChannel] : 0
                        for kernelChannel in 0..<kernelChannels {
                            let inChannel = group * channelsPerGroup
                                + kernelChannel
                            for kernelY in 0..<kernelHeight {
                                let inY = outY * strideHeight
                                    + kernelY * dilationHeight - padTop
                                if inY < 0 || inY >= inputHeight { continue }
                                for kernelX in 0..<kernelWidth {
                                    let inX = outX * strideWidth
                                        + kernelX * dilationWidth - padLeft
                                    if inX < 0 || inX >= inputWidth {
                                        continue
                                    }
                                    let inputIndex = batch * inStrides[0]
                                        + inChannel * inStrides[1]
                                        + inY * inStrides[2]
                                        + inX * inStrides[3]
                                    let weightIndex = outChannel
                                        * weightStrides[0]
                                        + kernelChannel * weightStrides[1]
                                        + kernelY * weightStrides[2]
                                        + kernelX * weightStrides[3]
                                    sum += x.data[inputIndex]
                                        * weight.data[weightIndex]
                                }
                            }
                        }
                        let index = ((batch * outChannels + outChannel)
                            * outputHeight + outY) * outputWidth + outX
                        output[index] = sum
                    }
                }
            }
        }
        return MILTensor(dtype: dtype,
                         shape: [n, outChannels, outputHeight, outputWidth],
                         data: output)
    }

    private func batchNorm(
        _ x: MILTensor, gamma: MILTensor, beta: MILTensor, mean: MILTensor,
        variance: MILTensor, epsilon: Float, dtype: MILDType
    ) throws -> MILTensor {
        guard x.shape.count >= 2 else {
            throw MILError.eval("batch_norm rank")
        }
        let channels = x.shape[1]
        var output = x.data
        let spatial = x.data.count / (x.shape[0] * channels)
        for batch in 0..<x.shape[0] {
            for channel in 0..<channels {
                let scale = gamma.data[channel]
                    / sqrtf(variance.data[channel] + epsilon)
                let center = beta.data[channel] - mean.data[channel] * scale
                for index in 0..<spatial {
                    let position = (batch * channels + channel) * spatial
                        + index
                    output[position] = output[position] * scale + center
                }
            }
        }
        return MILTensor(dtype: dtype, shape: x.shape, data: output)
    }

    private func einsum(_ equation: String, _ operands: [MILTensor],
                        dtype: MILDType) throws -> MILTensor {
        let sides = equation.replacingOccurrences(of: " ", with: "")
            .components(separatedBy: "->")
        guard sides.count == 2 else {
            throw MILError.eval("einsum \(equation)")
        }
        let inputSpecs = sides[0].split(separator: ",").map(String.init)
        guard inputSpecs.count == operands.count else {
            throw MILError.eval("einsum operand count")
        }
        var sizes: [Character: Int] = [:]
        var operandMaps: [[Int]] = []
        for (operand, spec) in zip(operands, inputSpecs) {
            guard spec.count == operand.shape.count else {
                throw MILError.eval("einsum rank \(spec) \(operand.shape)")
            }
            var map: [Int] = []
            for (letter, dimension) in zip(spec, operand.shape) {
                if let existing = sizes[letter] {
                    if existing != dimension {
                        throw MILError.eval("einsum dim mismatch \(letter)")
                    }
                } else {
                    sizes[letter] = dimension
                }
                map.append(dimension)
            }
            operandMaps.append(map)
        }
        let outputSpec = sides[1]
        var outputShape: [Int] = []
        for letter in outputSpec {
            guard let size = sizes[letter] else {
                throw MILError.eval("einsum output letter \(letter)")
            }
            outputShape.append(size)
        }
        var sumLetters = Set<Character>()
        for spec in inputSpecs { for letter in spec { sumLetters.insert(letter) } }
        for letter in outputSpec { sumLetters.remove(letter) }
        let sumOrder = Array(sumLetters)
        let sumSizes = sumOrder.map { sizes[$0]! }
        let outputStrides = stridesFor(outputShape.isEmpty ? [1]
                                       : outputShape)
        var output = [Float](repeating: 0,
                             count: max(1, outputShape.reduce(1, *)))
        var operandStrides: [[Int]] = []
        for operand in operands {
            operandStrides.append(stridesFor(operand.shape))
        }
        let inputSpecsArray = inputSpecs.map { Array($0) }
        let outputSpecArray = Array(outputSpec)
        var sumCoordinates = [Int](repeating: 0, count: sumOrder.count)
        let totalSum = sumSizes.reduce(1, *)
        for _ in 0..<max(1, totalSum) {
            var indexMap: [Character: Int] = [:]
            for (index, letter) in sumOrder.enumerated() {
                indexMap[letter] = sumCoordinates[index]
            }
            var outputIndex = 0
            for (axis, letter) in outputSpecArray.enumerated() {
                outputIndex += (indexMap[letter] ?? 0) * outputStrides[axis]
            }
            var product: Float = 1
            for (operandIndex, spec) in inputSpecsArray.enumerated() {
                var source = 0
                for (axis, letter) in spec.enumerated() {
                    source += (indexMap[letter] ?? 0)
                        * operandStrides[operandIndex][axis]
                }
                product *= operands[operandIndex].data[source]
            }
            output[outputIndex] += product
            var position = sumCoordinates.count - 1
            while position >= 0 {
                sumCoordinates[position] += 1
                if sumCoordinates[position] < sumSizes[position] { break }
                sumCoordinates[position] = 0
                position -= 1
            }
        }
        return MILTensor(dtype: dtype,
                         shape: outputShape.isEmpty ? [1] : outputShape,
                         data: output)
    }

    private func dequantize(_ data: MILTensor, scale: MILTensor,
                            zero: MILTensor, axis: Int,
                            dtype: MILDType) throws -> MILTensor {
        var output = data.data
        let channels = data.shape[axis]
        let channelStride = stridesFor(data.shape)[axis]
        let perChannel = axis == 0
        for index in output.indices {
            let channel: Int
            if perChannel {
                channel = (index / channelStride) % channels
            } else {
                channel = 0
            }
            let scaleValue = scale.data.count > channel
                ? scale.data[channel] : scale.data.first ?? 1
            let zeroValue = zero.data.count > channel
                ? zero.data[channel] : zero.data.first ?? 0
            output[index] = (output[index] - zeroValue) * scaleValue
        }
        // Keep dequantized weights at full precision (the runtime multiplies
        // int8 weights by their per-channel scale without an extra fp16
        // rounding step).
        return MILTensor(dtype: .fp32, shape: data.shape, data: output)
    }
}
