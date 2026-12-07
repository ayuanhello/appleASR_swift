"""Capture how the runtime compiles the AM encoder graph, with an early
(pid) attach that happens during dyld init (so the AM compile at first
recognition is still ahead of us, yet XPC still works):
  - BNNSGraphCompileFromFile(...)            -> log filename (x0)
  - BNNSGraphCompileOptionsSet*(opts, val)   -> log every option setter/value
The option setter calls issued immediately before the CompileFromFile whose
filename is the AM encoder model.mil are that graph's compile options."""
import lldb
import struct
import json


class _C:
    def __init__(self, dbg, out_path):
        self.out = open(out_path, "w", buffering=1)
        self.n = 0

    def emit(self, o):
        self.out.write(json.dumps(o) + "\n")

    def cstr(self, proc, addr):
        if not addr or addr >= 0x0000800000000000:
            return None
        try:
            d = proc.ReadMemory(addr, 200, lldb.SBError())
            if not d:
                return None
            z = d.find(0)
            return d[: z if z >= 0 else len(d)].decode("utf-8", "replace")
        except Exception:
            return None

    def reg(self, frame, r):
        try:
            return frame.FindRegister(r).GetValueAsUnsigned()
        except Exception:
            return None


_CC = None


def _compilecb(frame, bp_loc, d):
    if _CC and _CC.n < 4000:
        _CC.n += 1
        proc = frame.GetThread().GetProcess()
        _CC.emit({"event": "compile",
                  "file": _CC.cstr(proc, _CC.reg(frame, "x0")),
                  "fn": _CC.cstr(proc, _CC.reg(frame, "x1")),
                  "opts": _CC.reg(frame, "x2")})
    return False


def _settercb(frame, bp_loc, d):
    if _CC and _CC.n < 4000:
        _CC.n += 1
        nm = "?"
        try:
            nm = bp_loc.GetBreakpoint().GetLocationAtIndex(0) \
                .GetAddress().GetFunction().GetName() or "?"
        except Exception:
            pass
        _CC.emit({"event": "set", "func": nm,
                  "opts": _CC.reg(frame, "x0"),
                  "val": _CC.reg(frame, "x1")})
    return False


def copt3(debugger, command, result, internal_dict):
    global _CC
    out = "/tmp/compileopt3.jsonl"
    for tok in command.split():
        if tok.startswith("/"):
            out = tok
    _CC = _C(debugger, out)
    t = debugger.GetSelectedTarget()
    t.BreakpointCreateByRegex("BNNSGraphCompile") \
        .SetScriptCallbackFunction("CompileOptProbe._compilecb")
    t.BreakpointCreateByRegex("BNNSGraphCompileOptionsSet") \
        .SetScriptCallbackFunction("CompileOptProbe._settercb")
    _CC.emit({"event": "armed"})
    t.GetProcess().Continue()


def __lldb_init_module(debugger, internal_dict):
    debugger.HandleCommand(
        "command script add -f CompileOptProbe.copt3 copt3")
