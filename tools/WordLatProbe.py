"""WordLatProbe: which word-lattice producer functions fire before ①.

Breakpoints (each rare, once per recognition):
  0x3e7568  LatticeBiglmFasterTraceBackDecoder::GetRawLattice
  0x2aadc4  kaldi::WordHypLattice::getWordHypLattice
  0x2ae868  kaldi::WordHypLattice::doUnion
  0x8f7f2c  RescoreCompactLattice (①) — ordering anchor
  0x272528  rescoreLatticeWithLanguageModels — anchor

Usage:
    command script import <abs>/WordLatProbe.py
    wordlatprobe --out <abs>/out.jsonl --max-seconds 60
"""
import json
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
        for off, name in (
                (0x3E7568, "biglm_getrawlat"),
                (0x2AADC4, "whl_get"),
                (0x2AE868, "whl_union"),
                (0x8F7F2C, "rescore1"),
                (0x272528, "rescore_outer")):
            address = base_load + (off - base_file)
            handle = target.BreakpointCreateByAddress(address)
            handle.SetScriptCallbackFunction("WordLatProbe._hit")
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
        names = []
        thread = frame.GetThread()
        for index in range(min(6, thread.GetNumFrames())):
            f = thread.GetFrameAtIndex(index)
            names.append(
                "%s@%x" % ((f.GetFunctionName() or "?")[:52],
                           f.GetPCAddress().GetFileAddress()))
        pc = frame.GetPCAddress().GetFileAddress()
        self.emit({"event": "hit", "pc": pc, "bt": names})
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
        parsed.get("--out") or "/tmp/wordlatprobe.jsonl",
        float(parsed.get("--max-seconds") or "60"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f WordLatProbe._make wordlatprobe")
