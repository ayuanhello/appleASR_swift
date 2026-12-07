import Accelerate
import Foundation

@_silgen_name("BNNSGraphContextExecute_v2")
func BExecuteV2(
    _ context: bnns_graph_context_t,
    _ function: UnsafePointer<CChar>,
    _ count: Int,
    _ args: UnsafeMutablePointer<bnns_graph_argument_t>,
    _ workspace_size: Int,
    _ workspace: UnsafeMutableRawPointer?
) -> Int32

@main
enum QNNReuseTest {
    static func main() {
        let root = CommandLine.arguments.count > 1
            ? CommandLine.arguments[1]
            : "/Users/a0000/test/1106/zh-cn-offline-asr"
        let mil = root
            + "/models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData/qnnlm/"
            + "unified_iOS_fofeClassDependent.mil/unified_functions.bnns.mil"
        let options = BNNSGraphCompileOptionsMakeDefault()
        BNNSGraphCompileOptionsSetTargetSingleThread(options, true)
        let graph = BNNSGraphCompileFromFile(mil, nil, options)
        precondition(graph.data != nil, "compile failed")

        func say(_ s: String) {
            print(s)
            fflush(stdout)
        }
        say("compiled")
        let fn = "msg_output"
        let context = BNNSGraphContextMake(graph)
        precondition(context.data != nil)
        _ = BNNSGraphContextSetArgumentType(context, BNNSGraphArgumentTypePointer)
        let count = BNNSGraphGetArgumentCount(graph, fn)
        var argn = [UnsafePointer<CChar>?](repeating: nil, count: count)
        _ = BNNSGraphGetArgumentNames(graph, fn, count, &argn)
        var names: [String] = []
        var buffers: [UnsafeMutablePointer<Float>] = []
        var raws = [bnns_graph_argument_t](
            repeating: bnns_graph_argument_t(), count: count)
        for j in 0..<count {
            let name = String(cString: argn[j]!)
            names.append(name)
            let size = name == "QNNO_score" ? 1
                : (name.lowercased().contains("penultimate") ? 256 : 1)
            let pointer = UnsafeMutablePointer<Float>.allocate(capacity: size)
            pointer.initialize(repeating: 0, count: size)
            buffers.append(pointer)
            raws[j].data_ptr = UnsafeMutableRawPointer(pointer)
            raws[j].data_ptr_size = size * 4
            say("arg \(j): \(name) size=\(size)")
        }
        let wsSize = BNNSGraphContextGetWorkspaceSize(context, fn)
        let ws = wsSize > 0
            ? UnsafeMutableRawPointer.allocate(
                byteCount: wsSize, alignment: 64)
            : nil
        say("workspace=\(wsSize)")

        func runOnce(_ tag: String, context: bnns_graph_context_t) {
            for j in 0..<count where names[j] == "QNNI_penultimate" {
                for i in 0..<256 { buffers[j][i] = Float(i % 7) * 0.01 }
            }
            for j in 0..<count where names[j] == "QNNI_unit" {
                buffers[j][0] = 4218
            }
            var status: Int32 = 0
            raws.withUnsafeMutableBufferPointer { r in
                status = BNNSGraphContextExecute(
                    context, fn, r.count, r.baseAddress!, wsSize, ws)
            }
            var score: Float = -999
            for j in 0..<count where names[j] == "QNNO_score" {
                score = buffers[j][0]
            }
            say("\(tag): status=\(status) score=\(score)")
        }

        runOnce("exec1(same ctx)", context: context)
        runOnce("exec2(same ctx)", context: context)
        runOnce("exec3(same ctx)", context: context)
        BNNSGraphContextDestroy(context)

        for i in 1...2 {
            let fresh = BNNSGraphContextMake(graph)
            _ = BNNSGraphContextSetArgumentType(fresh, BNNSGraphArgumentTypePointer)
            var fr = raws
            for j in 0..<count {
                fr[j].data_ptr = UnsafeMutableRawPointer(buffers[j])
            }
            var status: Int32 = 0
            fr.withUnsafeMutableBufferPointer { r in
                status = BNNSGraphContextExecute(fresh, fn, r.count, r.baseAddress!, 0, nil)
            }
            var score: Float = -999
            for j in 0..<count where names[j] == "QNNO_score" {
                score = buffers[j][0]
            }
            say("fresh\(i): status=\(status) score=\(score)")
            BNNSGraphContextDestroy(fresh)
        }

        // v2 path with the runtime's workspace size (captured 0xc000 for
        // msg_output): does a reused context re-execute, and do the scores
        // match the nil-workspace fallback?
        let v2Context = BNNSGraphContextMake(graph)
        _ = BNNSGraphContextSetArgumentType(
            v2Context, BNNSGraphArgumentTypePointer)
        let v2ws = UnsafeMutableRawPointer.allocate(
            byteCount: 0xc000, alignment: 64)
        func runV2(_ tag: String) {
            for j in 0..<count where names[j] == "QNNI_penultimate" {
                for i in 0..<256 { buffers[j][i] = Float(i % 7) * 0.01 }
            }
            for j in 0..<count where names[j] == "QNNI_unit" {
                buffers[j][0] = 4218
            }
            var status: Int32 = 0
            raws.withUnsafeMutableBufferPointer { r in
                status = BExecuteV2(
                    v2Context, fn, r.count, r.baseAddress!, 0xc000, v2ws)
            }
            var score: Float = -999
            for j in 0..<count where names[j] == "QNNO_score" {
                score = buffers[j][0]
            }
            say("\(tag): status=\(status) score=\(score)")
        }
        runV2("v2-exec1(reused ctx)")
        runV2("v2-exec2(reused ctx)")
        runV2("v2-exec3(reused ctx)")
        BNNSGraphContextDestroy(v2Context)

        // timing: v2 reused context vs v1 fresh context per call
        let timingContext = BNNSGraphContextMake(graph)
        _ = BNNSGraphContextSetArgumentType(
            timingContext, BNNSGraphArgumentTypePointer)
        let timingWS = UnsafeMutableRawPointer.allocate(
            byteCount: 0xc000, alignment: 64)
        let iterations = 2000
        let t0 = ProcessInfo.processInfo.systemUptime
        for _ in 0..<iterations {
            raws.withUnsafeMutableBufferPointer { r in
                _ = BExecuteV2(
                    timingContext, fn, r.count, r.baseAddress!, 0xc000,
                    timingWS)
            }
        }
        let t1 = ProcessInfo.processInfo.systemUptime
        say(String(
            format: "v2 reused: %.1f us/call over %d",
            (t1 - t0) * 1e6 / Double(iterations), iterations))
        BNNSGraphContextDestroy(timingContext)
        timingWS.deallocate()

        let t2 = ProcessInfo.processInfo.systemUptime
        for _ in 0..<iterations {
            let fresh = BNNSGraphContextMake(graph)
            _ = BNNSGraphContextSetArgumentType(
                fresh, BNNSGraphArgumentTypePointer)
            raws.withUnsafeMutableBufferPointer { r in
                _ = BNNSGraphContextExecute(
                    fresh, fn, r.count, r.baseAddress!, 0, nil)
            }
            BNNSGraphContextDestroy(fresh)
        }
        let t3 = ProcessInfo.processInfo.systemUptime
        say(String(
            format: "v1 fresh: %.1f us/call over %d",
            (t3 - t2) * 1e6 / Double(iterations), iterations))

        // msg_context: does v2 + workspace allow context reuse across
        // different dynamic shapes?
        let cfn = "msg_context"
        let cContext = BNNSGraphContextMake(graph)
        _ = BNNSGraphContextSetArgumentType(
            cContext, BNNSGraphArgumentTypeTensor)
        let cCount = BNNSGraphGetArgumentCount(graph, cfn)
        var cArgn = [UnsafePointer<CChar>?](repeating: nil, count: cCount)
        _ = BNNSGraphGetArgumentNames(graph, cfn, cCount, &cArgn)
        var cNames: [String] = []
        var cBuffers: [UnsafeMutablePointer<Float>] = []
        var cRaws = [bnns_graph_argument_t](
            repeating: bnns_graph_argument_t(), count: cCount)
        let cTensorBuffer = UnsafeMutablePointer<BNNSTensor>.allocate(
            capacity: cCount)
        cTensorBuffer.initialize(repeating: BNNSTensor(), count: cCount)
        var cShapePtrs: [UnsafeMutablePointer<UInt64>] = []
        for j in 0..<cCount {
            let name = String(cString: cArgn[j]!)
            cNames.append(name)
            let isOutput = name == "QNNO_penultimate"
            let size = isOutput ? 256 : 16
            let pointer = UnsafeMutablePointer<Float>.allocate(capacity: size)
            pointer.initialize(repeating: 0, count: size)
            cBuffers.append(pointer)
            cRaws[j].data_ptr = UnsafeMutableRawPointer(pointer)
            cRaws[j].data_ptr_size = size * 4
            var tensor = BNNSTensor()
            tensor.data_type = BNNSDataTypeFloat32
            tensor.rank = 0
            tensor.shape = (0, 0, 0, 0, 0, 0, 0, 0)
            tensor.stride = (0, 0, 0, 0, 0, 0, 0, 0)
            tensor.data = UnsafeMutableRawPointer(pointer)
            tensor.data_size_in_bytes = size * 4
            if !isOutput {
                // rank-0 placeholder; shapes set via SetDynamicShapes
            }
            cTensorBuffer[j] = tensor
            cRaws[j].tensor = cTensorBuffer + j
            let sp = UnsafeMutablePointer<UInt64>.allocate(capacity: 1)
            cShapePtrs.append(sp)
        }
        func setTensorShape(_ tensor: inout BNNSTensor, _ dims: [Int]) {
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
        func runContextV2(_ tag: String, length: Int) {
            var shapes = [bnns_graph_shape_t](
                repeating: bnns_graph_shape_t(rank: 0, shape: nil),
                count: cCount)
            for j in 0..<cCount {
                let name = cNames[j]
                if name == "QNNO_penultimate" { continue }
                for i in 0..<length { cBuffers[j][i] = Float(i % 5 + 2) }
                cShapePtrs[j][0] = UInt64(length)
                shapes[j].rank = 1
                shapes[j].shape = cShapePtrs[j]
                cRaws[j].data_ptr_size = length * 4
                setTensorShape(&cTensorBuffer[j], [length])
                cTensorBuffer[j].data_size_in_bytes = length * 4
            }
            _ = BNNSGraphContextSetDynamicShapes(
                cContext, cfn, cCount, &shapes)
            var status: Int32 = 0
            cRaws.withUnsafeMutableBufferPointer { r in
                status = BExecuteV2(
                    cContext, cfn, r.count, r.baseAddress!, 0xc000, v2ws)
            }
            var first: Float = -999
            for j in 0..<cCount where cNames[j] == "QNNO_penultimate" {
                first = cBuffers[j][0]
            }
            say("\(tag): status=\(status) pen[0]=\(first)")
        }
        runContextV2("ctxV2 len=1", length: 1)
        runContextV2("ctxV2 len=4", length: 4)
        runContextV2("ctxV2 len=4 again", length: 4)
        runContextV2("ctxV2 len=8", length: 8)
        runContextV2("ctxV2 len=1 again", length: 1)
        BNNSGraphContextDestroy(cContext)

        // variant A: tensor mode + v1 execute + nil workspace, reused
        // context, dynamic shapes re-set per call
        let aContext = BNNSGraphContextMake(graph)
        _ = BNNSGraphContextSetArgumentType(
            aContext, BNNSGraphArgumentTypeTensor)
        func runContextA(_ tag: String, length: Int) {
            var shapes = [bnns_graph_shape_t](
                repeating: bnns_graph_shape_t(rank: 0, shape: nil),
                count: cCount)
            for j in 0..<cCount {
                let name = cNames[j]
                if name == "QNNO_penultimate" { continue }
                for i in 0..<length { cBuffers[j][i] = Float(i % 5 + 2) }
                cShapePtrs[j][0] = UInt64(length)
                shapes[j].rank = 1
                shapes[j].shape = cShapePtrs[j]
                cRaws[j].data_ptr_size = length * 4
                setTensorShape(&cTensorBuffer[j], [length])
                cTensorBuffer[j].data_size_in_bytes = length * 4
            }
            _ = BNNSGraphContextSetDynamicShapes(
                aContext, cfn, cCount, &shapes)
            var status: Int32 = 0
            cRaws.withUnsafeMutableBufferPointer { r in
                status = BNNSGraphContextExecute(
                    aContext, cfn, r.count, r.baseAddress!, 0, nil)
            }
            var first: Float = -999
            for j in 0..<cCount where cNames[j] == "QNNO_penultimate" {
                first = cBuffers[j][0]
            }
            say("\(tag): status=\(status) pen[0]=\(first)")
        }
        runContextA("A len=1", length: 1)
        runContextA("A len=4", length: 4)
        runContextA("A len=4 again", length: 4)
        runContextA("A len=8", length: 8)
        runContextA("A len=1 again", length: 1)
        BNNSGraphContextDestroy(aContext)

        // reference: fresh context per call (current production legacy)
        func runContextFresh(_ tag: String, length: Int) {
            let fresh = BNNSGraphContextMake(graph)
            _ = BNNSGraphContextSetArgumentType(
                fresh, BNNSGraphArgumentTypeTensor)
            var shapes = [bnns_graph_shape_t](
                repeating: bnns_graph_shape_t(rank: 0, shape: nil),
                count: cCount)
            for j in 0..<cCount {
                let name = cNames[j]
                if name == "QNNO_penultimate" { continue }
                for i in 0..<length { cBuffers[j][i] = Float(i % 5 + 2) }
                cShapePtrs[j][0] = UInt64(length)
                shapes[j].rank = 1
                shapes[j].shape = cShapePtrs[j]
                cRaws[j].data_ptr_size = length * 4
                setTensorShape(&cTensorBuffer[j], [length])
                cTensorBuffer[j].data_size_in_bytes = length * 4
            }
            _ = BNNSGraphContextSetDynamicShapes(
                fresh, cfn, cCount, &shapes)
            var status: Int32 = 0
            cRaws.withUnsafeMutableBufferPointer { r in
                status = BNNSGraphContextExecute(
                    fresh, cfn, r.count, r.baseAddress!, 0, nil)
            }
            var first: Float = -999
            for j in 0..<cCount where cNames[j] == "QNNO_penultimate" {
                first = cBuffers[j][0]
            }
            say("\(tag): status=\(status) pen[0]=\(first)")
            BNNSGraphContextDestroy(fresh)
        }
        runContextFresh("fresh len=1", length: 1)
        runContextFresh("fresh len=4", length: 4)
        runContextFresh("fresh len=8", length: 8)
        for pointer in cShapePtrs { pointer.deallocate() }
        for pointer in cBuffers { pointer.deallocate() }
        cTensorBuffer.deallocate()
        v2ws.deallocate()
    }
}
