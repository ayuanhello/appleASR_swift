"""lldb tracer: capture kaldi::UtteranceDetector options + boundary calls.

Breakpoints (symbol names resolve against the EAR module):
- kaldi::UtteranceDetector::UtteranceDetector(kaldi::UtteranceDetectorOptions const&)
  entry: dump the 12-byte options {enabled@0, max_utt_frames@4,
  max_utt_trailing_sil_frames@8}.
- kaldi::UtteranceDetector::IsUtteranceBoundary(int, int, int) const entry:
  dump this (enabled/max_utt_frames/max_utt_trailing_sil) + the three args.
  The runtime calls it once per acoustic frame; the call stream reveals the
  segmentation accounting (arg counters) and every boundary decision.

Usage (§4.1 protocol):
  command script import <abs>/tools/UtterTrace.py
  utttrace --out <abs>/traces/utt-<tag>.jsonl --max-seconds 120
"""

import json
import threading
import time

import lldb

_TRACER = None


def _i(process, address, size):
    error = lldb.SBError()
    value = process.ReadUnsignedFromMemory(address, size, error)
    if not error.Success():
        return None
    if value >= 1 << (size * 8 - 1):
        value -= 1 << (size * 8)
    return value


class UtteranceTracer(object):
    def __init__(self, out_path, max_seconds):
        self.out = open(out_path, "w")
        self.deadline = time.monotonic() + max_seconds

    def emit(self, record):
        self.out.write(json.dumps(record) + "\n")
        self.out.flush()

    def fields(self, process, address):
        return {
            "enabled": _i(process, address, 1),
            "max_utt_frames": _i(process, address + 4, 4),
            "max_trailing_sil": _i(process, address + 8, 4),
        }

    def on_construct(self, frame):
        process = frame.GetThread().GetProcess()
        this = frame.FindRegister("x0").GetValueAsUnsigned()
        opts = frame.FindRegister("x1").GetValueAsUnsigned()
        record = {"event": "construct", "this": this, "opts": opts}
        if opts:
            record.update(self.fields(process, opts))
        self.emit(record)

    def on_hybrid(self, frame):
        # HybridEndpointer::evalEndPoint(this, double, int&, int, int,
        # float, float, ...) — capture the arg registers to map the
        # caller-side accounting.
        self._hybrid_count = getattr(self, "_hybrid_count", 0) + 1
        record = {
            "event": "hybrid",
            "count": self._hybrid_count,
            "this": frame.FindRegister("x0").GetValueAsUnsigned(),
            "arg_d": frame.FindRegister("d0").GetValueAsSigned(),
            "arg2": frame.FindRegister("x2").GetValueAsSigned(),
            "arg3": frame.FindRegister("x3").GetValueAsSigned(),
            "arg4": frame.FindRegister("x4").GetValueAsSigned(),
        }
        self.emit(record)

    def on_silence(self, frame):
        # NFHatTransformer::estimateSilenceDuration overloads share the
        # regex breakpoint; keep only the (float, int) streaming version —
        # the Matrix batch version (offset 0x1771bc) is not the per-frame
        # path.  Distinguish by the hit PC's module offset.
        process = frame.GetThread().GetProcess()
        this = frame.FindRegister("x0").GetValueAsUnsigned()
        pc = frame.GetPC()
        # Resolve the module base from the first frame's module.
        module = frame.GetModule()
        offset = None
        if module:
            base = module.GetObjectFileHeaderAddress().GetLoadAddress(
                frame.GetThread().GetProcess().GetTarget())
            if base:
                offset = pc - base
        if offset is not None and offset != 0x177304:
            return
        error = lldb.SBError()

        def f64(addr):
            raw = process.ReadMemory(addr, 8, error)
            if not error.Success() or raw is None:
                return None
            import struct as st
            return st.unpack("<d", raw)[0]

        def i32(addr):
            raw = process.ReadMemory(addr, 4, error)
            if not error.Success() or raw is None:
                return None
            return int.from_bytes(raw, "little", signed=True)

        self._sil_count = getattr(self, "_sil_count", 0) + 1

        def reg_f32(name):
            value = frame.FindRegister(name)
            if not value.IsValid():
                return None
            text = value.GetValue()
            if text:
                try:
                    return float(text)
                except ValueError:
                    return None
            return None

        record = {
            "event": "silence",
            "count": self._sil_count,
            "this": this,
            "x": reg_f32("s0"),
            "arg_n": frame.FindRegister("x1").GetValueAsSigned(),
            "A": f64(this + 0x38),
            "B": f64(this + 0x40),
            "avg": f64(this + 0x48),
            "counter": i32(this + 0x50),
            "flag54": i32(this + 0x54),
        }
        self.emit(record)

    def on_eval(self, frame):
        # BasicEndPointer::evalEndPoint — capture args + (first hits only)
        # the backtrace to identify the caller and its silence source.
        # At the entry breakpoint the prologue has not run, so x19 still
        # holds the CALLER's (decodeNextFrames) x19 = the decoder pointer.
        process = frame.GetThread().GetProcess()
        this = frame.FindRegister("x0").GetValueAsUnsigned()
        decoder = frame.FindRegister("x19").GetValueAsUnsigned()
        error = lldb.SBError()

        def f32(addr):
            raw = process.ReadMemory(addr, 4, error)
            if not error.Success() or raw is None:
                return None
            import struct as st
            return st.unpack("<f", raw)[0]

        def reg_f32(name):
            value = frame.FindRegister(name)
            if not value.IsValid():
                return None
            text = value.GetValue()
            if text:
                try:
                    return float(text)
                except ValueError:
                    return None
            return None

        def i32(addr):
            raw = process.ReadMemory(addr, 4, error)
            if not error.Success() or raw is None:
                return None
            return int.from_bytes(raw, "little", signed=True)

        self._eval_count = getattr(self, "_eval_count", 0) + 1
        record = {
            "event": "eval",
            "count": self._eval_count,
            "this": this,
            "decoder": decoder,
            "inter_utt_sil": i32(this + 0x78),
            "max_utt_length": i32(this + 0x7C),
            "max_utt_sil": i32(this + 0x80),
            "flag90": i32(this + 0x90),
            "threshold94": f32(this + 0x94),
            "flagb0": i32(this + 0xB0),
            "thresholdac": f32(this + 0xAC),
            "arg2": frame.FindRegister("x2").GetValueAsSigned(),
            "arg3": frame.FindRegister("x3").GetValueAsSigned(),
            "arg4": frame.FindRegister("x4").GetValueAsSigned(),
            "arg5": reg_f32("s0"),
        }
        if self._eval_count == 1:
            thread = frame.GetThread()
            record["backtrace"] = [
                str(thread.GetFrameAtIndex(i))
                for i in range(min(thread.GetNumFrames(), 25))
            ]
            # Arm a breakpoint at the return sequence (offset 0x5c1b4c:
            # "mov x0, x22") to capture the endpoint decision per call.
            module = frame.GetModule()
            if module:
                base = module.GetObjectFileHeaderAddress().GetLoadAddress(
                    process.GetTarget())
                if base:
                    target = process.GetTarget()
                    ret = target.BreakpointCreateByAddress(base + 0x5C1B4C)
                    if ret and ret.IsValid():
                        ret.SetScriptCallbackFunction("UtterTrace._evalret")
                        self._ret_bp = ret
                    post = target.BreakpointCreateByAddress(base + 0x3E8018)
                    if post and post.IsValid():
                        post.SetScriptCallbackFunction("UtterTrace._posterior")
                        self._post_bp = post
        self.emit(record)

    def on_evalret(self, frame):
        # Breakpoint at evalEndPoint's "mov x0, x22": x0 = decision.
        self.emit({
            "event": "evalret",
            "decision": frame.FindRegister("x0").GetValueAsSigned(),
            "x22": frame.FindRegister("x22").GetValueAsSigned(),
        })

    def on_boundary(self, frame):
        process = frame.GetThread().GetProcess()
        this = frame.FindRegister("x0").GetValueAsUnsigned()
        record = {"event": "boundary", "this": this}
        record.update(self.fields(process, this))
        record["args"] = [
            frame.FindRegister("x1").GetValueAsSigned(),
            frame.FindRegister("x2").GetValueAsSigned(),
            frame.FindRegister("x3").GetValueAsSigned(),
        ]
        self.emit(record)

    def watchdog(self, process):
        while time.monotonic() < self.deadline:
            time.sleep(0.25)
        try:
            process.Stop()
        except Exception:
            pass


def _construct(frame, bp_loc, internal_dict):
    if _TRACER:
        _TRACER.on_construct(frame)
    return False


def _run(frame, bp_loc, internal_dict):
    if _TRACER:
        _TRACER.on_run(frame)
    return False


def _init(frame, bp_loc, internal_dict):
    if _TRACER:
        _TRACER.emit({
            "event": "init_decoding",
            "decoder": frame.FindRegister("x0").GetValueAsUnsigned(),
        })
    return False


def _silence(frame, bp_loc, internal_dict):
    if _TRACER:
        _TRACER.on_silence(frame)
    return False


def _posterior(frame, bp_loc, internal_dict):
    # Breakpoint at decodeNextFrames+0x304 (offset 0x3e8018: right after
    # the decodable's per-frame silence-posterior vtable call returns):
    # s0 holds the posterior.
    if _TRACER:
        value = frame.FindRegister("s0")
        text = value.GetValue() if value.IsValid() else None
        _TRACER.emit({
            "event": "posterior",
            "frame_arg": frame.FindRegister("x1").GetValueAsSigned(),
            "value": float(text) if text else None,
        })
    return False


def _evalret(frame, bp_loc, internal_dict):
    if _TRACER:
        _TRACER.on_evalret(frame)
    return False


def _eval(frame, bp_loc, internal_dict):
    if _TRACER:
        _TRACER.on_eval(frame)
    return False


def _hybrid(frame, bp_loc, internal_dict):
    if _TRACER:
        _TRACER.on_hybrid(frame)
    return False


def _boundary(frame, bp_loc, internal_dict):
    if _TRACER:
        _TRACER.on_boundary(frame)
    return False


def __lldb_init_module(debugger, internal_dict):
    debugger.HandleCommand(
        "command script add -f UtterTrace.utttrace utttrace")


def utttrace(debugger, command, exe_ctx, result, internal_dict):
    global _TRACER
    target = debugger.GetSelectedTarget()
    process = target.GetProcess()
    out = None
    max_seconds = 120.0
    tokens = command.split()
    index = 0
    while index < len(tokens):
        if tokens[index] == "--out" and index + 1 < len(tokens):
            out = tokens[index + 1]
            index += 2
        elif tokens[index] == "--max-seconds" and index + 1 < len(tokens):
            max_seconds = float(tokens[index + 1])
            index += 2
        else:
            index += 1
    if not out:
        result.PutCString("usage: utttrace --out FILE [--max-seconds N]")
        return

    tracer = UtteranceTracer(out, max_seconds)
    _TRACER = tracer

    ctor = target.BreakpointCreateByRegex(
        "UtteranceDetector.*UtteranceDetector.*UtteranceDetectorOptions")
    ctor.SetScriptCallbackFunction("UtterTrace._construct")
    boundary = target.BreakpointCreateByRegex(
        "IsUtteranceBoundary")
    boundary.SetScriptCallbackFunction("UtterTrace._boundary")
    evalbp = target.BreakpointCreateByRegex(
        "BasicEndPointer.*evalEndPoint")
    evalbp.SetScriptCallbackFunction("UtterTrace._eval")
    silence = target.BreakpointCreateByRegex(
        "NFHatTransformer.*estimateSilenceDuration")
    silence.SetScriptCallbackFunction("UtterTrace._silence")

    result.PutCString(
        "utttrace -> %s (ctor=%d boundary=%d eval=%d silence=%d)"
        % (out, ctor.GetNumLocations(), boundary.GetNumLocations(),
           evalbp.GetNumLocations(), silence.GetNumLocations()))
    threading.Thread(
        target=tracer.watchdog, args=(process,), daemon=True).start()
    process.Continue()
    tracer.out.close()
