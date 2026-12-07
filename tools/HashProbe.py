"""One-off probe: read the runtime token-hash container fields at
ProcessEmitting entries (initial bucket count + growth), to pin the
SetSize policy derived from the disassembly.

Fields (from the 0x3f209c-0x3f2ac0 disassembly):
  [decoder+0x08]  token chain head (hash order, via item->tail @0x10)
  [decoder+0x10]  used-bucket chain head (bucket index, -1 = none)
  [decoder+0x18]  bucket count (modulus; SetSize grows it)
  [decoder+0x20]  bucket array base (16-byte entries)
  [decoder+0x28]  bucket array end
  [decoder+0x58]  per-frame head-index array
  [decoder+0x148] token array base (32-byte entries)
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


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds
        self.hits = 0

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
        entry = base_load + (0x3F2150 - base_file)
        bp = target.BreakpointCreateByAddress(entry)
        bp.SetScriptCallbackFunction("HashProbe._entry")
        self.base_load = base_load
        self.base_file = base_file
        self.emit({"event": "start", "base": base_load})
        process = target.GetProcess()
        while True:
            process.Continue()
            if time.monotonic() > self.deadline or not process.IsAlive():
                break
        self.out.close()

    def entry_hit(self, frame):
        self.hits += 1
        if self.hits > 40:
            return False
        process = frame.GetThread().GetProcess()
        # At 0x3f2150 GetCutoffHelper has just returned; x20 still holds
        # the decoder (this is what CutoffTrace's pe_entry reads).
        decoder = frame.FindRegister("x20").GetValueAsUnsigned()
        fields = {}
        for name, offset in (
            ("chain", 0x8), ("used", 0x10), ("count", 0x18),
            ("buckets", 0x20), ("buckets_end", 0x28),
            ("frames", 0x58), ("tokarr", 0x148),
        ):
            fields[name] = _u(process, decoder + offset, 8)
        sp = frame.FindRegister("sp").GetValueAsUnsigned()
        self.emit({
            "event": "probe", "hit": self.hits,
            "tokcount": _u(process, sp + 0xb0, 8) if sp else None,
            "adaptive": None,
            "decoder": decoder,
            **fields,
        })
        return False


def _entry(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.entry_hit(frame)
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
        parsed.get("--out") or "/tmp/hashprobe.jsonl",
        float(parsed.get("--max-seconds") or "60"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand("command script add -f HashProbe._make hashprobe")
