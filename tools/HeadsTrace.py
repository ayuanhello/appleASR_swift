"""HeadsTrace: minimal first-pass frontier capture.

Two breakpoints only (near-native speed, captures every frame):
  0x3F214C GetCutoffHelper call site (ProcessEmitting entry) — x0=decoder,
           x19=chain head node.  Walk the chain dumping
           (compose<<32|graph, cost) per token = the CLOSED frontier of the
           frame GetCutoffHelper is about to scan == the local KH dump.
  0x3F2BE0 ProcessEmitting tail (fmov s0, s9) — s9, the final running arc
           cutoff that the next ProcessNonemitting uses as its bound.

Usage:
    command script import <abs>/HeadsTrace.py
    headstrace --out <abs>/out.jsonl --max-seconds 180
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
        self.frame = -1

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
        address = base_load + (0x3F214C - base_file)
        handle = target.BreakpointCreateByAddress(address)
        handle.SetScriptCallbackFunction("HeadsTrace._pe")
        address2 = base_load + (0x3F2BE0 - base_file)
        handle2 = target.BreakpointCreateByAddress(address2)
        handle2.SetScriptCallbackFunction("HeadsTrace._emret")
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

    def pe_hit(self, frame):
        process = frame.GetThread().GetProcess()
        self.frame += 1
        head = []
        try:
            error = lldb.SBError()
            decoder = frame.FindRegister("x0").GetValueAsUnsigned()
            node = frame.FindRegister("x19").GetValueAsUnsigned()
            heap = struct.unpack(
                "<Q", process.ReadMemory(decoder + 0x148, 8, error)
                or b"\0\0\0\0\0\0\0\0")[0]
            seen = 0
            while node and seen < 20000:
                data = process.ReadMemory(node, 24, error)
                if data is None:
                    break
                key = struct.unpack("<Q", data[0:8])[0]
                idx = struct.unpack("<I", data[8:12])[0]
                cost = None
                if heap:
                    cost = _f32(process, heap + idx * 32 + 0xc)
                head.append([key >> 32, key & 0xFFFFFFFF, cost])
                node = struct.unpack("<Q", data[16:24])[0]
                seen += 1
        except Exception as error:
            self.emit({"event": "error", "message": str(error)})
        self.emit({"event": "pe", "frame": self.frame,
                   "n": len(head), "head": head})
        return False

    def emret_hit(self, frame):
        process = frame.GetThread().GetProcess()
        value = None
        try:
            register = frame.FindRegister("s9")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                value = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        self.emit({"event": "emret", "frame": self.frame,
                   "value": value})
        return False


def _pe(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.pe_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _emret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.emret_hit(frame)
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
        parsed.get("--out") or "/tmp/heads.jsonl",
        float(parsed.get("--max-seconds") or "180"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f HeadsTrace._make headstrace")
