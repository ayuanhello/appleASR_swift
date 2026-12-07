"""DetSites: which determinize sites fire in a live recognition, with beams.

Breakpoints:
  0x2d60ec  OnlinePhoneDecoder::GetDeterminizedLattice -> DeterminizeLatticePruned
  0x36fb18  ScoreCacheFasterDecoder::GetLattice -> DeterminizeLatticePruned (d0=beam)
  0x72716c  AutoRegressiveGraphSearchDecoder::GetLattice -> DeterminizeLatticePruned
  0x5edf00  quasar wrapper -> fst::DeterminizeLattice (non-pruned, rescore ②)
  0x8f7f2c  RescoreCompactLatticeWithDeterministicOnDemandFst (①) for ordering

Usage:
    command script import <abs>/DetSites.py
    detsites --out <abs>/out.jsonl --max-seconds 100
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
        self.sites = {}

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
        for off, name in (
                (0x36FB18, "scorecache_det"),
                (0x5EDF00, "rescore2_det"),
                (0x8F7F2C, "rescore1")):
            address = base_load + (off - base_file)
            handle = target.BreakpointCreateByAddress(address)
            handle.SetScriptCallbackFunction("DetSites._hit")
            self.sites[address] = name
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
        name = self.sites.get(frame.GetPC())
        d0 = None
        try:
            register = frame.FindRegister("d0")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt64(error, 0)
                if error.Success():
                    d0 = struct.unpack("<d", struct.pack("<Q", bits))[0]
        except Exception:
            pass
        # also read the beam source memory [x8 + 0xbf0] (the adrp/ldr site)
        beam_mem = None
        try:
            process = frame.GetThread().GetProcess()
            x8 = frame.FindRegister("x8").GetValueAsUnsigned()
            error = lldb.SBError()
            raw = process.ReadMemory(x8 + 0xBF0, 8, error)
            if raw:
                beam_mem = struct.unpack("<d", raw)[0]
        except Exception:
            pass
        self.emit({"event": "hit", "site": name, "d0": d0,
                   "beam_mem": beam_mem})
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
        parsed.get("--out") or "/tmp/detsites.jsonl",
        float(parsed.get("--max-seconds") or "100"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f DetSites._make detsites")
