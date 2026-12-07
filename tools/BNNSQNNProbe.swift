import Accelerate
import CoreML
import Foundation

// Runs the asset's QNNLM BNNS program (qnnlm/unified_iOS_fofeClassDependent.mil/
// unified_functions.bnns.mil) with the same functions the runtime's
// lattice-lm-rescore decoder uses (msg_context / msg_output).

func tensorSet(_ tensor: inout BNNSTensor, _ dims: [Int]) {
    tensor.rank = UInt8(dims.count)
    withUnsafeMutablePointer(to: &tensor.shape) { sp in
        let shp = UnsafeMutableRawPointer(sp).assumingMemoryBound(to: Int.self)
        withUnsafeMutablePointer(to: &tensor.stride) { tp in
            let stp = UnsafeMutableRawPointer(tp)
                .assumingMemoryBound(to: Int.self)
            var step = 1
            for d in Swift.stride(from: dims.count - 1, through: 0, by: -1) {
                shp[d] = dims[d]
                stp[d] = step
                step *= dims[d]
            }
        }
    }
}

@main
struct BNNSQNNProbe {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count >= 2 else { exit(2) }
        let mil = URL(fileURLWithPath: args[1])
        let options = BNNSGraphCompileOptionsMakeDefault()
        fputs("BNNSDataTypeFloat32 raw=\(BNNSDataTypeFloat32.rawValue)\n", stderr)
        if ProcessInfo.processInfo.environment["QNN_SINGLETHREAD"] != nil {
            BNNSGraphCompileOptionsSetTargetSingleThread(options, true)
        }
        let graph = BNNSGraphCompileFromFile(mil.path, nil, options)
        guard graph.data != nil else { fputs("compile failed\n", stderr); exit(1) }
        let functions = BNNSGraphGetFunctionCount(graph)
        var names = [UnsafePointer<CChar>?](repeating: nil, count: functions)
        names.withUnsafeMutableBufferPointer { buf in
            _ = BNNSGraphGetFunctionNames(graph, functions, buf.baseAddress!)
        }
        // Execute msg_context / msg_output with a test context.
        let context = BNNSGraphContextMake(graph)
        if context.data != nil {
            BNNSGraphContextSetArgumentType(context,
                                            ProcessInfo.processInfo.environment["QNN_TENSOR"] != nil
                                            ? BNNSGraphArgumentTypeTensor
                                            : BNNSGraphArgumentTypePointer)
            func run(function: String, inputs: [String: [Float]],
                     outputName: String, outputCount: Int,
                     shapes: [String: [Int]]) throws -> [Float] {
                let context = BNNSGraphContextMake(graph)
                BNNSGraphContextSetArgumentType(context,
                    (function == "msg_context"
                     && ProcessInfo.processInfo.environment["QNN_PTR"] == nil)
                        ? BNNSGraphArgumentTypeTensor
                        : BNNSGraphArgumentTypePointer)
                let count = BNNSGraphGetArgumentCount(graph, function)
                var argn = [UnsafePointer<CChar>?](repeating: nil, count: count)
                argn.withUnsafeMutableBufferPointer { buf in
                    _ = BNNSGraphGetArgumentNames(graph, function, count,
                                                  buf.baseAddress!)
                }
                if !shapes.isEmpty {
                    var shapeStructs = [bnns_graph_shape_t](repeating: bnns_graph_shape_t(rank: 0, shape: nil), count: count)
                    var allocated: [UnsafeMutablePointer<UInt64>] = []
                    for j in 0..<count {
                        let name = String(cString: argn[j]!)
                        guard let dims = shapes[name] else { continue }
                        let pointer = UnsafeMutablePointer<UInt64>.allocate(
                            capacity: dims.count)
                        for (i, d) in dims.enumerated() { pointer[i] = UInt64(d) }
                        allocated.append(pointer)
                        shapeStructs[j].rank = dims.count
                        shapeStructs[j].shape = pointer
                    }
                    let dynStatus = BNNSGraphContextSetDynamicShapes(
                        context, function, count, &shapeStructs)
                    fputs("dyn shapes status \(dynStatus) for \(function)\n",
                          stderr)
                    for pointer in allocated { pointer.deallocate() }
                }
                var rawBuffers: [UnsafeMutablePointer<Float>] = []
                var counts: [Int] = []
                var raws: [bnns_graph_argument_t] = []
                let tensorPtr = UnsafeMutablePointer<BNNSTensor>.allocate(
                    capacity: count)
                tensorPtr.initialize(repeating: BNNSTensor(), count: count)
                let useTensor = function == "msg_context"
                    && ProcessInfo.processInfo.environment["QNN_PTR"] == nil
                for j in 0..<count {
                    let name = String(cString: argn[j]!)
                    let values = inputs[name] ?? [Float](repeating: 0,
                                                        count: name == outputName
                                                            ? outputCount : 256)
                    let pointer = UnsafeMutablePointer<Float>.allocate(
                        capacity: values.count)
                    pointer.initialize(from: values, count: values.count)
                    rawBuffers.append(pointer)
                    counts.append(values.count)
                    var entry = bnns_graph_argument_t()
                    entry.data_ptr_size = values.count * 4
                    entry.data_ptr = UnsafeMutableRawPointer(pointer)
                    raws.append(entry)
                    var tensor = BNNSTensor()
                    tensor.data_type = BNNSDataType(rawValue: 0x00010020)
                    tensor.rank = 1
                    tensor.shape = (0, 0, 0, 0, 0, 0, 0, 0)
                    tensor.stride = (0, 0, 0, 0, 0, 0, 0, 0)
                    tensor.data_size_in_bytes = values.count * 4
                    tensor.data = UnsafeMutableRawPointer(pointer)
                    tensorPtr[j] = tensor
                }
                if useTensor {
                    for j in 0..<count {
                        let name = String(cString: argn[j]!)
                        if name == outputName {
                            if ProcessInfo.processInfo.environment["QNN_OUTRANK1"] != nil {
                                tensorSet(&tensorPtr[j], [1])
                            } else {
                                tensorPtr[j].rank = 0
                            }
                        } else {
                            let len = (shapes[name]?.first)
                                ?? (Int(ProcessInfo.processInfo.environment["QNN_CTXLEN"] ?? "") ?? 1)
                            tensorSet(&tensorPtr[j], [len])
                        }
                        raws[j].tensor = tensorPtr + j
                    }
                }
                let ws = ProcessInfo.processInfo.environment["QNN_NOWS"] != nil
                    ? 0
                    : Int(BNNSGraphContextGetWorkspaceSize(context, function))
                fputs("ws \(ws) for \(function)\n", stderr)
                let workspace = ws > 0 ? malloc(ws) : nil
                let status = raws.withUnsafeMutableBufferPointer { r in
                    BNNSGraphContextExecute(context, function, r.count,
                                            r.baseAddress!, ws,
                                            ws > 0 ? workspace?
                                                .assumingMemoryBound(to: CChar.self) : nil)
                }
                free(workspace)
                guard status == 0 else { throw NSError(domain: "qnn", code: Int(status)) }
                var result: [Float] = []
                for j in 0..<count {
                    if String(cString: argn[j]!) == outputName {
                        result = Array(UnsafeBufferPointer(start: rawBuffers[j],
                                                           count: counts[j]))
                    }
                }
                for pointer in rawBuffers { pointer.deallocate() }
                return result
            }
            fputs("ctx used \(ProcessInfo.processInfo.environment["QNN_CTX"] ?? "2") env=\(ProcessInfo.processInfo.environment["QNN_CTX"] != nil)\n", stderr)
            let pen = try run(function: "msg_context",
                              inputs: ["QNNI_context": (ProcessInfo.processInfo.environment["QNN_CTX"] ?? "2").split(separator: ",").compactMap { Float($0) }],
                              outputName: "QNNO_penultimate", outputCount: 256,
                              shapes: ["QNNI_context": [(ProcessInfo.processInfo.environment["QNN_CTX"] ?? "2").split(separator: ",").count]])
            fputs("bnns penultimate[:4] \(pen.prefix(4))\n", stderr)
            if let path = ProcessInfo.processInfo.environment["PEN_OUT"] {
                let bits = pen.map { $0.bitPattern.littleEndian }
                try? bits.withUnsafeBytes { Data($0) }
                    .write(to: URL(fileURLWithPath: path))
            }
            var penInput = pen
            if let path = ProcessInfo.processInfo.environment["QNN_PEN"] {
                let data = try Data(contentsOf: URL(fileURLWithPath: path))
                penInput = data.withUnsafeBytes { b in
                    Array(b.bindMemory(to: Float.self))
                }
            }
            let unitValue = Float(ProcessInfo.processInfo.environment["QNN_UNIT"] ?? "") ?? 867
            let sc = try run(function: "msg_output",
                             inputs: ["QNNI_penultimate": penInput,
                                      "QNNI_unit": [unitValue]],
                             outputName: "QNNO_score", outputCount: 1,
                             shapes: [:])
            fputs("bnns score \(sc)\n", stderr)
        }
        for i in 0..<functions {
            guard let p = names[i] else { continue }
            let name = String(cString: p)
            let count = BNNSGraphGetArgumentCount(graph, name)
            var argn = [UnsafePointer<CChar>?](repeating: nil, count: count)
            argn.withUnsafeMutableBufferPointer { buf in
                _ = BNNSGraphGetArgumentNames(graph, name, count, buf.baseAddress!)
            }
            fputs("function \(name) args=\(count)\n", stderr)
            for j in 0..<count {
                if let q = argn[j] {
                    fputs("   \(String(cString: q))\n", stderr)
                }
            }
        }
    }
}
