"""ClComposeTrace: capture EVERY ComposeDeterministicOnDemandFst::GetArc
query (0x3ee764 — the single funnel for emission, seed-pre-pass and
closure compose queries), segmented by pipeline stage via ProcessEmitting
(0x3F2150) and ProcessNonemitting (0x3EFF48) entries.

Events:
  stage   {which: emit|nonemit, serial}
  query   {stage, state, label}              — at GetArc entry
  result  {stage, ok, weight, next}          — at the caller's return

The compose GetArc never recurses, so query/result pair via a stack; one
return breakpoint is cached per distinct LR (emission/closure/seed sites).

Usage (see tools/sim_clcompose_trace.sh):
    command script import <abs>/ClComposeTrace.py
    clcompose --out <abs>/out.jsonl --max-seconds 120
"""

import json
import time

import lldb

_TRACER = None


def _u(process, address, size):
    if not address:
        return None
    error = lldb.SBError()
    return process.ReadUnsignedFromMemory(address, size, error)


def _f32(process, address):
    error = lldb.SBError()
    data = process.ReadMemory(address, 4, error)
    if not error.Success() or data is None:
        return None
    import struct
    return struct.unpack("<f", data)[0]


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds
        self.stage = "init"
        self.serial = 0
        self.pending = []
        self.ret_bps = {}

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

        def bp(off, name):
            address = base_load + (off - base_file)
            handle = target.BreakpointCreateByAddress(address)
            handle.SetScriptCallbackFunction("ClComposeTrace._" + name)
            setattr(self, name + "_bp", handle)

        bp(0x3F2150, "pe")
        bp(0x3EFF48, "ne")
        bp(0x3EE764, "getarc")
        self.emit({"event": "start", "base": base_load})
        process = target.GetProcess()
        while True:
            process.Continue()
            if time.monotonic() > self.deadline or not process.IsAlive():
                break
        self.out.close()

    def pe_hit(self, frame):
        self.serial += 1
        self.stage = "emit"
        self.emit({"event": "stage", "which": "emit",
                   "serial": self.serial})
        return False

    def ne_hit(self, frame):
        self.stage = "closure"
        self.emit({"event": "stage", "which": "nonemit",
                   "serial": self.serial})
        return False

    def getarc_hit(self, frame):
        state = frame.FindRegister("x1").GetValueAsUnsigned() & 0xffffffff
        label = frame.FindRegister("x2").GetValueAsUnsigned() & 0xffffffff
        out_ptr = frame.FindRegister("x3").GetValueAsUnsigned()
        lr = frame.FindRegister("lr").GetValueAsUnsigned()
        if lr and lr not in self.ret_bps:
            ret_bp = self.debugger.GetSelectedTarget() \
                .BreakpointCreateByAddress(lr)
            ret_bp.SetScriptCallbackFunction("ClComposeTrace._ret")
            self.ret_bps[lr] = ret_bp
        self.pending.append({"stage": self.stage, "out": out_ptr})
        self.emit({"event": "query", "stage": self.stage,
                   "state": state, "label": label})
        return False

    def ret_hit(self, frame):
        process = frame.GetThread().GetProcess()
        ok = frame.FindRegister("x0").GetValueAsUnsigned() & 0xffffffff
        info = self.pending.pop() if self.pending else None
        if info and info.get("out"):
            out = info["out"]
            weight = _f32(process, out + 8)
            nxt = _u(process, out + 12, 4)
            self.emit({"event": "result", "stage": info["stage"],
                       "ok": ok, "weight": weight, "next": nxt})
        else:
            self.emit({"event": "result", "stage": self.stage,
                       "ok": ok, "weight": None, "next": None})
        return False


def _pe(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.pe_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _ne(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.ne_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _getarc(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.getarc_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _ret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.ret_hit(frame)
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
        parsed.get("--out") or "/tmp/clcompose.jsonl",
        float(parsed.get("--max-seconds") or "120"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f ClComposeTrace._make clcompose")
