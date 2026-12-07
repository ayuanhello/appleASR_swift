"""PhoneDetBeam: read the beam/options passed to DeterminizeLatticePhonePruned.

Breakpoint at the call site 0x3DC5CC inside
OnlineLatticeBiglmFasterDecoder::doEverythingWithRawLattice:
  x24 = const OnlineLatticeBiglmFasterDecoderConfig&
  d0  = (double)(float)[x24+0x10]   (the prune beam)
  x3  = [x24+0x2c] (DeterminizeLatticePhonePrunedOptions field)
  x4  = [x24+0x34] (options field)

Usage:
    command script import <abs>/PhoneDetBeam.py
    phonedetbeam --out <abs>/out.jsonl --max-seconds 90
"""
import json
import struct
import time

import lldb

_TRACER = None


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
        address = base_load + (0x3DC5CC - base_file)
        handle = target.BreakpointCreateByAddress(address)
        handle.SetScriptCallbackFunction("PhoneDetBeam._hit")
        self.emit({"event": "start", "base": base_load})
        process = target.GetProcess()
        while time.monotonic() < self.deadline:
            try:
                process.Continue()
            except Exception:
                break
            try:
                if not process.IsValid() or process.GetState() in (
                        lldb.eStateExited, lldb.eStateInvalid):
                    break
            except Exception:
                break
        self.emit({"event": "done"})
        self.out.close()

    def hit(self, frame):
        process = frame.GetThread().GetProcess()
        error = lldb.SBError()
        config = frame.FindRegister("x24").GetValueAsUnsigned()
        raw = process.ReadMemory(config + 0x10, 4, error)
        beam = struct.unpack("<f", raw)[0] if raw else None
        opts2c = struct.unpack(
            "<q", process.ReadMemory(config + 0x2c, 8, error)
            or b"\0" * 8)[0]
        opts34 = struct.unpack(
            "<q", process.ReadMemory(config + 0x34, 8, error)
            or b"\0" * 8)[0]
        # dump the whole config area for context
        blob = process.ReadMemory(config, 0x40, error)
        words = struct.unpack("<16f", blob) if blob else None
        self.emit({
            "event": "hit",
            "config": config,
            "beam_f10": beam,
            "opts_2c": opts2c,
            "opts_34": opts34,
            "config_first_16_floats": words,
        })
        return False


def _hit(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.hit(frame)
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
        parsed.get("--out") or "/tmp/phonedetbeam.jsonl",
        float(parsed.get("--max-seconds") or "90"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f PhoneDetBeam._make phonedetbeam")
