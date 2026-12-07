"""Minimal LabelTransformer::applyLabel tracer (single breakpoint).

TantorTrace.py captures getFeatures/doInference/nnet internals, but its
per-call matrix reads slow localspeechrecognition enough that a multi-
segment longDictation run dies between segments (probe gets 4099 and
the captured stream never reaches the final multi-chunk ITN pass).
This tracer keeps only the applyLabel breakpoint: one (word, label)
record per token, service near full speed, so the whole pipeline --
including the final accumulated-stream ITN/punc chunk passes --
completes within the XPC watchdog budget.

Usage: xcrun lldb -b -p <pid> -s commands.lldb, with commands.lldb:
    command script import <abs>/TantorApplyTrace.py
    applytrace --out <abs>/out.jsonl --max-seconds 120
"""

import json
import threading
import time

import lldb

_TRACER = None


def _u(process, address, size):
    error = lldb.SBError()
    value = process.ReadUnsignedFromMemory(address, size, error)
    if not error.Success():
        return None
    return value


def _ptr(process, address):
    return _u(process, address, 8)


def _bytes(process, address, count):
    error = lldb.SBError()
    data = process.ReadMemory(address, count, error)
    if not error.Success() or data is None:
        return b""
    return data


def _libcxx_string(process, address):
    # Apple libc++ alternate string layout (same as TantorTrace): sign test
    # on byte 23, long size at +8, short size = flag, data at 0.
    if not address:
        return None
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


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.max_seconds = max_seconds
        self.deadline = time.time() + max_seconds
        self.apply_hits = 0

    def emit(self, record):
        self.out.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run(self):
        target = self.debugger.GetSelectedTarget()
        bp = target.BreakpointCreateByRegex("LabelTransformer.*applyLabel\\(")
        bp.SetScriptCallbackFunction("TantorApplyTrace._dispatch")
        self.emit({"event": "start"})
        process = target.GetProcess()
        timer = threading.Thread(target=self.watchdog, args=(process,),
                                 daemon=True)
        timer.start()
        process.Continue()
        try:
            self.out.close()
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

    def apply_label(self, frame):
        process = frame.GetThread().GetProcess()
        word = _libcxx_string(
            process, frame.FindRegister("x1").GetValueAsUnsigned())
        label = frame.FindRegister("x2").GetValueAsUnsigned()
        self.emit({"event": "applyLabel", "word": word, "label": label})
        self.apply_hits += 1
        self.tick()


def _dispatch(frame, bp_loc, internal_dict):
    global _TRACER
    if _TRACER is None:
        return False
    try:
        _TRACER.apply_label(frame)
    except Exception:
        pass
    return False


def applytrace(debugger, command, result, internal_dict):
    global _TRACER
    parts = command.split()
    out = "/tmp/apply-trace.jsonl"
    max_seconds = 120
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
    debugger.HandleCommand(
        "command script add -f TantorApplyTrace.applytrace applytrace")
