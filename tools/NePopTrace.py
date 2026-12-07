"""NePopTrace: capture every ProcessNonemitting work-vector pop.

One breakpoint (near-native speed): 0x3F00C8 — the pop instruction
(`ldr x19, [x8, #-0x10]!`).  At hit time x8 is the pre-decrement vector end,
x23 = the frame argument, so the popped entry is ([x8-0x10], [x8-0x8]) and
the token cost lives at heap[idx*32+0xc].  Pops fire for every vector entry:
the initial full-chain build AND every re-push (create/improve), which makes
this the exact closure processing order to diff against the local
APPLE_ASR_CLOSURE_TRACE "NE src" lines.

Usage:
    command script import <abs>/NePopTrace.py
    nepoptrace --out <abs>/out.jsonl --max-seconds 180
"""
import json
import struct
import time

import lldb

_TRACER = None


def _f32(process, address):
    error = lldb.SBError()
    data = process.ReadMemory(address, 4, error)
    if not error.Success() or data is None:
        return None
    return struct.unpack("<f", data)[0]


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds

    def emit(self, record):
        self.out.write(json.dumps(record) + "\n")

    def run(self):
        target = self.debugger.GetSelectedTarget()
        base_load = None
        base_file = None
        for index in range(target.GetNumModules()):
            module = target.GetModuleAtIndex(index)
            if "EmbeddedAcousticRecognition" not in (
                    module.GetFileSpec().GetFilename() or ""):
                continue
            header = module.GetObjectFileHeaderAddress()
            base_file = header.GetFileAddress()
            base_load = header.GetLoadAddress(target)
            break
        if not base_load:
            self.emit({"event": "error", "message": "EAR not mapped"})
            return
        address = base_load + (0x3F00C8 - base_file)
        handle = target.BreakpointCreateByAddress(address)
        handle.SetScriptCallbackFunction("NePopTrace._pop")
        self.emit({"event": "start", "base": base_load})
        process = target.GetProcess()
        while True:
            try:
                process.Continue()
            except Exception:
                break
            if time.monotonic() > self.deadline:
                break
            try:
                if not process.IsValid() or process.GetState() in (
                        lldb.eStateExited, lldb.eStateInvalid):
                    break
            except Exception:
                break
        self.emit({"event": "done"})
        self.out.close()

    def pop_hit(self, frame):
        process = frame.GetThread().GetProcess()
        try:
            error = lldb.SBError()
            frame_index = frame.FindRegister("x23").GetValueAsUnsigned() \
                & 0xFFFFFFFF
            vector_end = frame.FindRegister("x8").GetValueAsUnsigned()
            data = process.ReadMemory(vector_end - 16, 16, error)
            if data is None:
                return False
            key, idx = struct.unpack("<QI", data[:12])
            decoder = frame.FindRegister("x20").GetValueAsUnsigned()
            heap = struct.unpack(
                "<Q", process.ReadMemory(decoder + 0x148, 8, error)
                or b"\0" * 8)[0]
            cost = _f32(process, heap + idx * 32 + 0xc) if heap else None
            self.emit({
                "event": "pop",
                "frame": frame_index,
                "key": key,
                "cost": cost,
            })
        except Exception as error:
            self.emit({"event": "error", "message": str(error)})
        return False


def _pop(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.pop_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _make(debugger, command, exe_ctx, result):
    global _TRACER
    parsed = {}
    chunks = command.split()
    i = 0
    while i < len(chunks):
        if chunks[i].startswith("--"):
            key = chunks[i]
            i += 1
            if i < len(chunks) and not chunks[i].startswith("--"):
                parsed[key] = chunks[i]
                i += 1
        else:
            i += 1
    _TRACER = Tracer(
        debugger,
        parsed.get("--out") or "/tmp/nepop.jsonl",
        float(parsed.get("--max-seconds") or "180"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f NePopTrace._make nepoptrace")
