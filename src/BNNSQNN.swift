import Accelerate
import Foundation

// BNNS-backed executor for the QNN language-model graphs.
// Runs the context (FOFE + MLP) and output (embedding dot) programs through
// BNNS so the LM numerics match the simulator's on-device path.
//
// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

// Executes the asset's QNNLM BNNS program
// (qnnlm/unified_iOS_fofeClassDependent.mil/unified_functions.bnns.mil),
// the same functions the runtime's lattice-bm-lme decoder uses:
//   msg_context(QNNI_context) -> QNNO_penultimate
//   msg_output(QNNI_penultimate, QNNI_unit) -> QNNO_score
// Captured call convention: msg_context takes BNNSTensor arguments (Float32,
// rank 1, shape [1], one FOFE word) with a rank-0 output placeholder;
// msg_output takes pointer arguments (score 1 f32, penultimate 256 f32,
// unit 1 f32).  The runtime passes no workspace (BNNS allocates its own).

@_silgen_name("BNNSGraphContextExecute_v2")
private func BNNSGraphContextExecute_v2(
    _ context: bnns_graph_context_t,
    _ function: UnsafePointer<CChar>,
    _ count: Int,
    _ args: UnsafeMutablePointer<bnns_graph_argument_t>,
    _ workspace_size: Int,
    _ workspace: UnsafeMutableRawPointer?
) -> Int32

final class BNNSQNN {
    private let graph: bnns_graph_t

    init(milURL: URL) throws {
        let options = BNNSGraphCompileOptionsMakeDefault()
        // The runtime compiles this graph single-threaded (verified: with
        // this option our msg_context output is bit-identical to the
        // captured QNNO_penultimate, 256/256 values).
        let environment = appleASRCachedEnvironment
        if environment["APPLE_QNN_ST"] != "0" {
            BNNSGraphCompileOptionsSetTargetSingleThread(options, true)
        }
        if environment["APPLE_QNN_OPT"] != "default" {
            BNNSGraphCompileOptionsSetOptimizationPreference(
                options, BNNSGraphOptimizationPreferencePerformance)
        }
        // The runtime's BNNSGraphNetworkConfig::CompiledBNNSGraph sets these
        // (disassembly 0x62aa60): TargetSingleThread(config), GenerateDebug
        // Info(config), PredefinedOptimizations(config+0x74), and
        // UpconvertMode(0x80010020) when the device is not fp32-compute.
        do {
            // Swift's Int32(_:radix: 0) and Int32(UInt32) trap on overflow;
            // parse explicitly and keep the upconvert mode as UInt32.
            var upconvert: UInt32 = 0xFFFF_FFFF
            if let text = environment["APPLE_QNN_UPCONVERT"] {
                if text.hasPrefix("0x") {
                    upconvert = UInt32(text.dropFirst(2), radix: 16)
                        ?? 0xFFFF_FFFF
                } else {
                    upconvert = UInt32(text) ?? 0xFFFF_FFFF
                }
            }
            let predefined = environment["APPLE_QNN_PREDEF"]
                .flatMap { Int32($0) } ?? -1
            if upconvert != 0xFFFF_FFFF || predefined >= 0 {
                qnn_options_set_extra(options, upconvert, predefined)
            }
        }
        graph = BNNSGraphCompileFromFile(milURL.path, nil, options)
        guard graph.data != nil else {
            throw NSError(domain: "BNNSQNN", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "cannot compile \(milURL.path)"
            ])
        }
    }

    private let outTensorEnvValue = ProcessInfo.processInfo
        .environment["APPLE_QNN_OUT_TENSOR"]
    private let useV2Value = ProcessInfo.processInfo
        .environment["APPLE_QNN_V2"] == "1"
    private let workspaceSizeOverride = ProcessInfo.processInfo
        .environment["APPLE_QNN_WS_SIZE"].flatMap { Int($0) }
    private let workspaceDebug = ProcessInfo.processInfo
        .environment["APPLE_QNN_WS_DEBUG"] != nil
    private let penF16 = ProcessInfo.processInfo
        .environment["APPLE_QNN_PEN_F16"] != nil
    private var contexts: [String: bnns_graph_context_t] = [:]
    private var shapePointers: [String: [UnsafeMutablePointer<UInt64>]] = [:]

    // Fast-path runners: one reusable graph context per function with
    // preallocated argument buffers (the runtime keeps one context per
    // compiled function and re-executes it; per-call
    // BNNSGraphContextMake/Destroy dominated QNN scoring at ~19k calls per
    // utterance).  Numerics are validated bit-exact against the captured
    // RNN pairs (traces/rnn-pairs-0010-first.json) and gate200.
    private final class FunctionRunner {
        let context: bnns_graph_context_t
        let names: [String]
        var args: [bnns_graph_argument_t]
        let buffers: [UnsafeMutablePointer<Float>]
        let sizes: [Int]
        let tensorMode: Bool
        var tensors: UnsafeMutablePointer<BNNSTensor>?
        let workspaceSize: Int
        let workspace: UnsafeMutableRawPointer?
        let useV2: Bool

        // Mirrors the legacy run() argument layout for the two production
        // functions.  scoreFunction (pointer mode): QNNI_penultimate 256,
        // QNNI_unit 1, QNNO_score 1.  penultFunction (tensor mode, dynamic
        // input shape [contextLength]): QNNI_context contextLength,
        // QNNO_penultimate 256 (rank-0 output).
        init?(owner: BNNSQNN, function: String, outputName: String,
              outputCount: Int, tensorMode: Bool, contextLength: Int = 1,
              useV2Execute: Bool = false, workspaceBytes: Int? = nil) {
            let made = BNNSGraphContextMake(owner.graph)
            guard made.data != nil else { return nil }
            context = made
            self.tensorMode = tensorMode
            useV2 = useV2Execute
            BNNSGraphContextSetArgumentType(
                context,
                tensorMode ? BNNSGraphArgumentTypeTensor
                           : BNNSGraphArgumentTypePointer)
            let count = BNNSGraphGetArgumentCount(owner.graph, function)
            var argn = [UnsafePointer<CChar>?](repeating: nil, count: count)
            argn.withUnsafeMutableBufferPointer { buf in
                _ = BNNSGraphGetArgumentNames(
                    owner.graph, function, count, buf.baseAddress!)
            }
            names = argn.map { String(cString: $0!) }
            var args = [bnns_graph_argument_t](
                repeating: bnns_graph_argument_t(), count: count)
            var buffers: [UnsafeMutablePointer<Float>] = []
            var sizes: [Int] = []
            let tensorBuffer = UnsafeMutablePointer<BNNSTensor>.allocate(
                capacity: max(count, 1))
            tensorBuffer.initialize(
                repeating: BNNSTensor(), count: max(count, 1))
            for j in 0..<count {
                let name = names[j]
                let size: Int
                if name == outputName {
                    size = outputCount
                } else if name.lowercased().contains("penultimate") {
                    size = 256
                } else if name == "QNNI_context" {
                    size = contextLength
                } else {
                    size = 1
                }
                let pointer = UnsafeMutablePointer<Float>.allocate(
                    capacity: size)
                pointer.initialize(repeating: 0, count: size)
                buffers.append(pointer)
                sizes.append(size)
                args[j].data_ptr = UnsafeMutableRawPointer(pointer)
                args[j].data_ptr_size = size * 4
                var tensor = BNNSTensor()
                tensor.data_type = BNNSDataType.float
                tensor.rank = 0
                tensor.shape = (0, 0, 0, 0, 0, 0, 0, 0)
                tensor.stride = (0, 0, 0, 0, 0, 0, 0, 0)
                tensor.data = UnsafeMutableRawPointer(pointer)
                tensor.data_size_in_bytes = size * 4
                if tensorMode && !(function == "msg_context"
                                   && name == outputName) {
                    if function == "msg_context" {
                        owner.setShape(&tensor, [contextLength])
                    } else if name.lowercased().contains("penultimate") {
                        owner.setShape(&tensor, [1, 256])
                    } else {
                        owner.setShape(&tensor, [1])
                    }
                }
                tensorBuffer[j] = tensor
            }
            if tensorMode {
                for j in 0..<count {
                    args[j].tensor = tensorBuffer + j
                }
            }
            self.args = args
            self.buffers = buffers
            self.sizes = sizes
            self.tensors = tensorMode ? tensorBuffer : nil
            if !tensorMode {
                tensorBuffer.deallocate()
            }
            var workspaceSize = BNNSGraphContextGetWorkspaceSize(
                context, function)
            if let value = owner.workspaceSizeOverride {
                workspaceSize = value
            }
            if let bytes = workspaceBytes {
                workspaceSize = max(workspaceSize, bytes)
            }
            self.workspaceSize = workspaceSize
            workspace = workspaceSize > 0
                ? UnsafeMutableRawPointer.allocate(
                    byteCount: workspaceSize, alignment: 64)
                : nil
            if let workspace {
                memset(workspace, 0, workspaceSize)
            }
        }

        deinit {
            for pointer in buffers { pointer.deallocate() }
            tensors?.deallocate()
            workspace?.deallocate()
            BNNSGraphContextDestroy(context)
        }

        func execute(_ function: String) -> Int32 {
            args.withUnsafeMutableBufferPointer { r in
                if useV2 {
                    return BNNSGraphContextExecute_v2(
                        context, function, r.count, r.baseAddress!,
                        workspaceSize, workspace)
                }
                return BNNSGraphContextExecute(
                    context, function, r.count, r.baseAddress!,
                    workspaceSize, workspace)
            }
        }
    }

    private var scoreRunner: FunctionRunner?

    private func scoreRunnerFast(
        penultimate: [Float], unit: Float
    ) throws -> Float {
        if scoreRunner == nil {
            // BNNSGraphContextExecute (v1) rejects the workspace size its
            // own BNNSGraphContextGetWorkspaceSize reports (status -1), so
            // the legacy path effectively always runs on the nil-workspace
            // fallback.  The runtime's captured convention is
            // BNNSGraphContextExecute_v2 with a 0xc000 workspace
            // (tools/QNNReuseTest: reused context + v2 + 0xc000 re-executes
            // indefinitely and returns the same score as the fallback).
            scoreRunner = FunctionRunner(
                owner: self, function: scoreFunction,
                outputName: "QNNO_score", outputCount: 1,
                tensorMode: false, useV2Execute: true,
                workspaceBytes: 0xc000)
        }
        guard let runner = scoreRunner else {
            throw NSError(domain: "BNNSQNN", code: 2)
        }
        for j in 0..<runner.names.count {
            switch runner.names[j] {
            case "QNNI_penultimate":
                runner.buffers[j].update(
                    from: penultimate, count: min(256, runner.sizes[j]))
            case "QNNI_unit":
                runner.buffers[j][0] = unit
            default:
                break
            }
        }
        let status = runner.execute(scoreFunction)
        guard status == 0 else {
            // Fall back to the per-call legacy path (fresh context +
            // nil workspace) if the reused-context v2 form is rejected.
            scoreRunner = nil
            let result = try run(function: scoreFunction,
                                 inputs: ["QNNI_penultimate": penultimate,
                                          "QNNI_unit": [unit]],
                                 outputName: "QNNO_score", outputCount: 1,
                                 contextLength: 1)
            return result.first ?? 0
        }
        for j in 0..<runner.names.count
        where runner.names[j] == "QNNO_score" {
            return runner.buffers[j][0]
        }
        return 0
    }

    private func run(function: String, inputs: [String: [Float]],
                     outputName: String, outputCount: Int,
                     contextLength: Int) throws -> [Float] {
        // BNNSGraphContextMake is expensive; the runtime creates one context
        // per compiled function and executes on it repeatedly.  Reuse it.
        // Runtime value (not a compile-time constant) so the reuse branches
        // below stay live; defaults to off, matching the original behaviour.
        let reuseContext =
            appleASRCachedEnvironment["APPLE_QNN_CONTEXT_REUSE"] == "1"
        let context: bnns_graph_context_t
        if reuseContext, let cached = contexts[function] {
            context = cached
        } else {
            let made = BNNSGraphContextMake(graph)
            guard made.data != nil else {
                throw NSError(domain: "BNNSQNN", code: 2)
            }
            if reuseContext { contexts[function] = made }
            context = made
        }
        let outTensorEnv = outTensorEnvValue
        let forceTensorOutput = outTensorEnv == "1" || outTensorEnv == "4"
        let tensorMode = function == "msg_context"
            || (forceTensorOutput && function != "msg_context")
        BNNSGraphContextSetArgumentType(
            context,
            tensorMode ? BNNSGraphArgumentTypeTensor
                       : BNNSGraphArgumentTypePointer
        )
        let count = BNNSGraphGetArgumentCount(graph, function)
        var argn = [UnsafePointer<CChar>?](repeating: nil, count: count)
        argn.withUnsafeMutableBufferPointer { buf in
            _ = BNNSGraphGetArgumentNames(graph, function, count,
                                          buf.baseAddress!)
        }
        var raws = [bnns_graph_argument_t](repeating: bnns_graph_argument_t(),
                                           count: count)
        let tensorBuffer = UnsafeMutablePointer<BNNSTensor>.allocate(
            capacity: count)
        tensorBuffer.initialize(repeating: BNNSTensor(), count: count)
        var buffers: [UnsafeMutablePointer<Float>] = []
        var sizes: [Int] = []
        for j in 0..<count {
            let name = String(cString: argn[j]!)
            let values = inputs[name] ?? [Float](repeating: 0,
                                                 count: name == outputName
                                                    ? outputCount : 256)
            let pointer = UnsafeMutablePointer<Float>.allocate(
                capacity: values.count)
            pointer.initialize(from: values, count: values.count)
            buffers.append(pointer)
            sizes.append(values.count)
            raws[j].data_ptr = UnsafeMutableRawPointer(pointer)
            raws[j].data_ptr_size = values.count * 4
            var tensor = BNNSTensor()
            tensor.data_type = BNNSDataType.float
            tensor.rank = 0
            tensor.shape = (0, 0, 0, 0, 0, 0, 0, 0)
            tensor.stride = (0, 0, 0, 0, 0, 0, 0, 0)
            tensor.data = UnsafeMutableRawPointer(pointer)
            tensor.data_size_in_bytes = values.count * 4
            if tensorMode && (name != outputName
                              || function != "msg_context") {
                if function == "msg_context" {
                    setShape(&tensor, [contextLength])
                } else if outTensorEnv == "4" {
                    if name.lowercased().contains("penultimate") {
                        setShape(&tensor, [1, 256, 1, 1])
                    } else {
                        setShape(&tensor, [1, 1, 1, 1])
                    }
                } else if name.lowercased().contains("penultimate") {
                    setShape(&tensor, [1, 256])
                } else if name == outputName {
                    setShape(&tensor, [1])
                } else {
                    setShape(&tensor, [1])
                }
            }
            tensorBuffer[j] = tensor
        }
        if tensorMode {
            for j in 0..<count {
                raws[j].tensor = tensorBuffer + j
            }
        }
        if function == "msg_context" {
            var shapes = [bnns_graph_shape_t](repeating: bnns_graph_shape_t(
                rank: 0, shape: nil), count: count)
            var allocated = shapePointers[function]
                ?? [UnsafeMutablePointer<UInt64>]()
            if allocated.count != count {
                for pointer in allocated { pointer.deallocate() }
                allocated = (0..<count).map { _ in
                    UnsafeMutablePointer<UInt64>.allocate(capacity: 1)
                }
                shapePointers[function] = allocated
            }
            for j in 0..<count {
                let name = String(cString: argn[j]!)
                guard name != outputName else { continue }
                allocated[j][0] = UInt64(contextLength)
                shapes[j].rank = 1
                shapes[j].shape = allocated[j]
            }
            _ = BNNSGraphContextSetDynamicShapes(context, function, count,
                                                 &shapes)
        }
        let useV2 = useV2Value
        // The runtime provides a workspace of the size reported by
        // BNNSGraphContextGetWorkspaceSize_v2 (captured 0xc000 for
        // msg_output); different workspace/kernel paths change the last
        // bits of fp16 accumulations.
        var workspaceSize = BNNSGraphContextGetWorkspaceSize(
            context, function)
        if let value = workspaceSizeOverride {
            workspaceSize = value
        }
        if workspaceDebug {
            FileHandle.standardError.write(
                Data("ws \(function) size=\(workspaceSize)\n".utf8))
        }
        let workspace = workspaceSize > 0
            ? UnsafeMutableRawPointer.allocate(byteCount: workspaceSize,
                                               alignment: 64)
            : nil
        defer { workspace?.deallocate() }
        var status = raws.withUnsafeMutableBufferPointer { r in
            if useV2 {
                return BNNSGraphContextExecute_v2(context, function, r.count,
                                                  r.baseAddress!,
                                                  workspaceSize, workspace)
            }
            return BNNSGraphContextExecute(context, function, r.count,
                                           r.baseAddress!,
                                           workspaceSize, workspace)
        }
        if status != 0 && workspaceSize > 0 {
            // Fall back to BNNS-allocated workspace if the preallocated one is
            // incompatible (the runtime uses allocation callbacks instead).
            workspaceSize = 0
            status = raws.withUnsafeMutableBufferPointer { r in
                BNNSGraphContextExecute(context, function, r.count,
                                        r.baseAddress!, 0, nil)
            }
        }
        guard status == 0 else {
            throw NSError(domain: "BNNSQNN", code: Int(status), userInfo: [
                NSLocalizedDescriptionKey: "execute \(function) failed"
            ])
        }
        var result: [Float] = []
        for j in 0..<count where String(cString: argn[j]!) == outputName {
            result = Array(UnsafeBufferPointer(start: buffers[j],
                                               count: sizes[j]))
        }
        for pointer in buffers { pointer.deallocate() }
        tensorBuffer.deallocate()
        BNNSGraphContextDestroy(context)
        return result
    }

    private func setShape(_ tensor: inout BNNSTensor, _ dims: [Int]) {
        tensor.rank = UInt8(dims.count)
        withUnsafeMutablePointer(to: &tensor.shape) { sp in
            let shape = UnsafeMutableRawPointer(sp)
                .assumingMemoryBound(to: Int.self)
            withUnsafeMutablePointer(to: &tensor.stride) { tp in
                let stride = UnsafeMutableRawPointer(tp)
                    .assumingMemoryBound(to: Int.self)
                var step = 1
                for d in Swift.stride(from: dims.count - 1, through: 0, by: -1) {
                    shape[d] = dims[d]
                    stride[d] = step
                    step *= dims[d]
                }
            }
        }
    }

    private let penultFunction: String =
        appleASRCachedEnvironment["APPLE_QNN_PENULT_FN"] ?? "msg_context"

    private let scoreFunction: String =
        appleASRCachedEnvironment["APPLE_QNN_SCORE_FN"] ?? "msg_output"

    func penultimate(context: [Float]) throws -> [Float] {
        // msg_context stays on the per-call legacy path: the reused-context
        // + dynamic-shape fast form intermittently corrupts the heap in the
        // full decoder (see penultimateFast).  It only runs ~1.2k times per
        // utterance, so the per-call cost is negligible.
        return try run(function: penultFunction,
                inputs: ["QNNI_context": context],
                outputName: "QNNO_penultimate", outputCount: 256,
                contextLength: context.count)
    }

    // Runs the msg_context function for a raw context id sequence and returns
    // the 256-value QNNO_penultimate.  Used to gate our FOFE/context assembly
    // against the runtime's captured penultimate matrices.
    func penultimateFor(context: [Float]) throws -> [Float] {
        var ctx = context
        if penF16 {
            ctx = context.map { Float(Float16($0)) }
        }
        return try run(function: "msg_context",
                       inputs: ["QNNI_context": ctx],
                       outputName: "QNNO_penultimate",
                       outputCount: 256,
                       contextLength: max(1, context.count))
    }

    func score(penultimate: [Float], unit: Float) throws -> Float {
        // Fast path: reused context, pointer-mode arguments (default
        // configuration only; env-overridden debug paths stay on run()).
        if outTensorEnvValue == nil && !penF16 {
            return try scoreRunnerFast(penultimate: penultimate, unit: unit)
        }
        var pen = penultimate
        if penF16 {
            pen = penultimate.map { Float(Float16($0)) }
        }
        let result = try run(function: scoreFunction,
                             inputs: ["QNNI_penultimate": pen,
                                      "QNNI_unit": [unit]],
                             outputName: "QNNO_score", outputCount: 1,
                             contextLength: 1)
        return result.first ?? 0
    }
}
