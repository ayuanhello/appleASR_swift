"""Capture tantor ITN internals from the simulator's localspeechrecognition.

Breakpoints record, per utterance:
  - getFeatures(word, wordB, int, int, CuMatrix&, map&) entry: the input words
    and (lazily, on the next call) the feature matrix that call produced.
  - LabelTransformer::doInference(matrix, int, CuArray*, ...): the feature
    matrix fed to the nnet, and (lazily) the previous call's predicted labels.
  - WordMultiVecComponent::PropagateFnc: input/output matrix dims.

Usage: xcrun lldb -b -p <pid> -s commands.lldb, with commands.lldb:
    command script import <abs>/TantorTrace.py
    itntrace --out <abs>/out.jsonl --max-seconds 60
"""

import json
import struct
import threading
import time

import lldb

_DEBUGGER = None
_TRACER = None


def _u(process, address, size):
    error = lldb.SBError()
    value = process.ReadUnsignedFromMemory(address, size, error)
    if not error.Success():
        return None
    return value


def _i(process, address, size):
    value = _u(process, address, size)
    if value is None:
        return None
    if value >= 1 << (size * 8 - 1):
        value -= 1 << (size * 8)
    return value


def _ptr(process, address):
    return _u(process, address, 8)


def _floats(process, address, count):
    if not address or count <= 0:
        return []
    error = lldb.SBError()
    data = process.ReadMemory(address, count * 4, error)
    if not error.Success() or data is None:
        return []
    return list(struct.unpack("<%df" % count, data))


def _ints(process, address, count):
    if not address or count <= 0:
        return []
    error = lldb.SBError()
    data = process.ReadMemory(address, count * 4, error)
    if not error.Success() or data is None:
        return []
    return list(struct.unpack("<%di" % count, data))


def _bytes(process, address, count):
    if not address or count <= 0:
        return b""
    error = lldb.SBError()
    data = process.ReadMemory(address, count, error)
    if not error.Success() or data is None:
        return b""
    return data


def _libcxx_string(process, address):
    if not address:
        return None
    # Apple's libc++ alternate string layout (see getFeatures disassembly:
    # sign test on byte 23, data at 0, long size at 8).
    flag = _u(process, address + 23, 1)
    if flag is None:
        return None
    if flag & 0x80:
        size = _u(process, address + 8, 8)
        data = _ptr(process, address)
    else:
        size = flag
        data = address
    if size is None or size > 4096 or not data:
        return None
    return _bytes(process, data, size).decode("utf-8", "replace")


def _matrix(process, address):
    if not address:
        return None
    # kaldi::CuMatrix<float> on this platform: element storage pointer at +8,
    # num_cols at +0x10, num_rows at +0x14, stride at +0x18.  getFeatures
    # writes features at data_ + stride*row + column (see its disassembly).
    data = _ptr(process, address + 8)
    cols = _i(process, address + 0x10, 4)
    rows = _i(process, address + 0x14, 4)
    stride = _i(process, address + 0x18, 4)
    if rows is None or cols is None or stride is None:
        return None
    if rows < 0 or cols < 0 or stride < cols or rows > 20000 \
            or cols > 20000:
        return None
    values = []
    ints = []
    if data and stride and rows and cols:
        values = _floats(process, data, rows * stride)
        ints = _ints(process, data, rows * stride)
    return {
        "rows": rows,
        "stride": stride,
        "cols": cols,
        "data": values,
        "ints": ints,
    }


def _cuarray(process, address):
    if not address:
        return None
    candidates = [
        (_ptr(process, address), _i(process, address + 8, 4)),
        (_ptr(process, address + 8), _i(process, address, 4)),
    ]
    for data, dim in candidates:
        if data and dim is not None and 0 <= dim <= 100000:
            values = _ints(process, data, dim)
            if values and all(0 <= v <= 2000 for v in values[:64]):
                return values
    return None


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.max_seconds = max_seconds
        self.deadline = time.time() + max_seconds
        self.pending_features = None
        self.pending_inference = None
        self.pending_propagate = None
        self.feature_hits = 0
        self.inference_hits = 0
        self.propagate_hits = 0
        self.diag_hits = 0
        self.stop_requested = False

    def emit(self, record):
        def clean(value):
            if isinstance(value, float):
                if value != value or value in (float("inf"), float("-inf")):
                    return None
                return value
            if isinstance(value, dict):
                return {key: clean(item) for key, item in value.items()}
            if isinstance(value, list):
                return [clean(item) for item in value]
            return value
        self.out.write(
            json.dumps(clean(record), ensure_ascii=False) + "\n")

    def run(self):
        target = self.debugger.GetSelectedTarget()
        for pattern in (
            "InverseTextNormalizer.*getFeatures",
            "LabelTransformer.*doInference",
            "LabelTransformer.*applyLabel\\(",
            "WordMultiVecComponent.*PropagateFnc",
            "LstmComponent.*PropagateFnc",
            "AffineTransform.*PropagateFnc",
            "AddMatDiagVec",
        ):
            bp = target.BreakpointCreateByRegex(pattern)
            bp.SetScriptCallbackFunction("TantorTrace._dispatch")
        self.emit({"event": "start"})
        process = target.GetProcess()
        timer = threading.Thread(target=self.watchdog, args=(process,),
                                 daemon=True)
        timer.start()
        process.Continue()
        self.flush_pending(process)
        try:
            self.out.close()
        except Exception:
            pass

    def flush_pending(self, process):
        if self.pending_features is not None:
            try:
                self.emit({
                    "event": "getFeatures",
                    "word": self.pending_features[0],
                    "wordB": self.pending_features[1],
                    "matrix": _matrix(process, self.pending_features[2]),
                })
            except Exception:
                pass
        if self.pending_inference is not None:
            try:
                self.emit({
                    "event": "inference",
                    "labels": _cuarray(process, self.pending_inference + 0x68),
                })
            except Exception:
                pass

    def watchdog(self, process):
        while time.time() < self.deadline:
            time.sleep(0.25)
        try:
            process.Stop()
        except Exception:
            pass

    def tick(self):
        if time.time() > self.deadline:
            self.debugger.GetSelectedTarget().GetProcess().Kill()

    def get_features(self, frame):
        process = frame.GetThread().GetProcess()
        args = []
        for index in range(1, 6):
            value = frame.FindRegister("x%d" % index).GetValueAsUnsigned()
            args.append(value)
        word_a = _libcxx_string(process, args[0])
        word_b = _libcxx_string(process, args[1])
        if self.pending_features is not None:
            self.emit({
                "event": "getFeatures",
                "word": self.pending_features[0],
                "wordB": self.pending_features[1],
                "matrix": _matrix(process, self.pending_features[2]),
            })
        self.pending_features = (word_a, word_b, args[4])
        self.feature_hits += 1
        self.tick()

    def do_inference(self, frame):
        process = frame.GetThread().GetProcess()
        this = frame.FindRegister("x0").GetValueAsUnsigned()
        matrix_addr = frame.FindRegister("x1").GetValueAsUnsigned()
        # Eagerly capture the input matrix: it is a reused workspace whose
        # contents change after this call.  The previous call's labels live in
        # this+0x68 until they are overwritten at the end of this call.
        if self.pending_inference is not None:
            self.emit({
                "event": "inference",
                "labels": _cuarray(process, self.pending_inference + 0x68),
            })
        current = _matrix(process, matrix_addr)
        if current is not None:
            self.emit({
                "event": "inferenceInput",
                "matrix": current,
            })
        self.pending_inference = this
        self.inference_hits += 1
        self.tick()

    def apply_label(self, frame):
        process = frame.GetThread().GetProcess()
        word = _libcxx_string(
            process, frame.FindRegister("x1").GetValueAsUnsigned())
        label = _i(process, 0, 0)
        label = frame.FindRegister("x2").GetValueAsUnsigned()
        self.emit({"event": "applyLabel", "word": word, "label": label})

    def diag_entry(self, frame):
        if self.diag_hits >= 12:
            self.tick()
            return
        process = frame.GetThread().GetProcess()
        registers = [frame.FindRegister("x%d" % i).GetValueAsUnsigned()
                     for i in range(4)]
        this_m = _matrix(process, registers[0])
        source_m = _matrix(process, registers[1])
        vector = _bytes(process, registers[3], 48).hex()
        self.emit({
            "event": "diag",
            "this": None if not this_m else (
                this_m["rows"], this_m["stride"], this_m["cols"]),
            "source": None if not source_m else (
                source_m["rows"], source_m["stride"], source_m["cols"]),
            "trans": registers[2],
            "vector": vector,
        })
        self.diag_hits += 1
        self.tick()

    def affine_entry(self, frame):
        process = frame.GetThread().GetProcess()
        in_addr = frame.FindRegister("x1").GetValueAsUnsigned()
        matrix = _matrix(process, in_addr)
        if matrix and 0 < matrix["rows"] <= 64 and matrix["cols"] == 256:
            self.emit({"event": "affineInput", "matrix": matrix})
        self.tick()

    def lstm_entry(self, frame):
        process = frame.GetThread().GetProcess()
        in_addr = frame.FindRegister("x1").GetValueAsUnsigned()
        matrix = _matrix(process, in_addr)
        if matrix and 0 < matrix["rows"] <= 64 and matrix["cols"] <= 4096:
            self.emit({"event": "lstmInput", "matrix": matrix})
        self.tick()

    def propagate(self, frame):
        process = frame.GetThread().GetProcess()
        in_addr = frame.FindRegister("x1").GetValueAsUnsigned()
        out_addr = frame.FindRegister("x2").GetValueAsUnsigned()
        if self.pending_propagate is not None:
            prev_in, prev_out = self.pending_propagate
            in_matrix = _matrix(process, prev_in)
            out_matrix = _matrix(process, prev_out)
            if in_matrix and out_matrix and in_matrix["rows"] <= 64:
                self.emit({
                    "event": "propagatePair",
                    "input": in_matrix,
                    "output": out_matrix,
                })
        self.pending_propagate = (in_addr, out_addr)
        self.propagate_hits += 1
        self.tick()


def _dispatch(frame, bp_loc, internal_dict):
    global _TRACER
    if _TRACER is None:
        return False
    symbol = frame.GetFunctionName() or ""
    try:
        if _TRACER.feature_hits < 3 or _TRACER.inference_hits < 3:
            process = frame.GetThread().GetProcess()
            registers = [
                frame.FindRegister("x%d" % index).GetValueAsUnsigned()
                for index in range(0, 7)
            ]
            hexdumps = []
            for register in (1, 5):
                address = registers[register]
                if address:
                    try:
                        block = _bytes(process, address, 64)
                        hexdumps.append(block.hex())
                    except Exception:
                        hexdumps.append(None)
            _TRACER.emit({"event": "hit", "symbol": symbol,
                          "registers": registers, "hex": hexdumps})
        if "getFeatures" in symbol:
            _TRACER.get_features(frame)
        elif "doInference" in symbol:
            _TRACER.do_inference(frame)
        elif "applyLabel" in symbol:
            _TRACER.apply_label(frame)
        elif "AddMatDiagVec" in symbol:
            _TRACER.diag_entry(frame)
        elif "PropagateFnc" in symbol:
            if "AffineTransform" in symbol:
                _TRACER.affine_entry(frame)
            elif "LstmComponent" in symbol:
                _TRACER.lstm_entry(frame)
            else:
                _TRACER.propagate(frame)
    except Exception as error:  # never leave the simulator stopped
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def itntrace(debugger, command, result, internal_dict):
    global _TRACER
    parts = command.split()
    out = "/tmp/itn-trace.jsonl"
    max_seconds = 60
    index = 0
    while index < len(parts):
        if parts[index] == "--out":
            out = parts[index + 1]
            index += 2
        elif parts[index] == "--max-seconds":
            max_seconds = int(parts[index + 1])
            index += 2
        else:
            index += 1
    _TRACER = Tracer(debugger, out, max_seconds)
    _TRACER.run()


def __lldb_init_module(debugger, internal_dict):
    global _DEBUGGER
    _DEBUGGER = debugger
    debugger.HandleCommand(
        "command script add -f TantorTrace.itntrace itntrace"
    )
