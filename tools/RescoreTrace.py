"""RescoreTrace: who calls the determinize wrapper, with backtraces.

Breakpoints:
  0x5edd94  quasar::DeterminizeCompactLattice(in, out) — dump in-lattice +
            backtrace (this settles which of the 3 wrapper calls per
            recognition comes from ②, from CalculateJoinedNBest, or from
            the pre-① word-lattice producer).
  0x5eed18  quasar::RescoreLatticeWithLanguageModels entry (count calls)
  0x272528  OnlineLmRescoringDecoder::rescoreLatticeWithLanguageModels entry

Usage:
    command script import <abs>/RescoreTrace.py
    rescoretrace --out <abs>/out.jsonl --max-seconds 60
"""
import json
import struct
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
        for off, name, cb in (
                (0x5EDD94, "det_wrapper", "_det"),
                (0x5EED18, "rescore_lm", "_simple"),
                (0x272528, "rescore_outer", "_simple")):
            address = base_load + (off - base_file)
            handle = target.BreakpointCreateByAddress(address)
            handle.SetScriptCallbackFunction("RescoreTrace." + cb)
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

    def backtrace(self, frame, depth=8):
        names = []
        thread = frame.GetThread()
        for index in range(min(depth, thread.GetNumFrames())):
            f = thread.GetFrameAtIndex(index)
            name = f.GetFunctionName() or "?"
            pc = f.GetPCAddress().GetFileAddress()
            names.append("%s@%x" % (name[:60], pc))
        return names

    def dump_lattice(self, process, addr):
        # compact-lattice VectorFst: follow the same layout as
        # CutoffTrace._dump_lattice (impl + 0x40, states vector of pointers,
        # each state: arcs at +0x18/+0x20 as begin/end of 16-byte arcs).
        try:
            error = lldb.SBError()
            impl = _u(process, addr + 8, 8)
            if not impl:
                return None
            base = impl + 0x40
            sstart = _u(process, base, 8)
            send = _u(process, base + 8, 8)
            n = min((send - sstart) // 8 if send >= sstart else 0, 200)
            states = []
            for i in range(n):
                stateptr = _u(process, sstart + i * 8, 8)
                if not stateptr:
                    states.append(None)
                    continue
                final = struct.unpack(
                    "<ff", process.ReadMemory(stateptr, 8, error)
                    or b"\0" * 8)
                astart = _u(process, stateptr + 0x18, 8)
                aend = _u(process, stateptr + 0x20, 8)
                arcs = []
                count = min((aend - astart) // 16 if aend >= astart else 0,
                            400)
                if count:
                    data = process.ReadMemory(
                        astart, count * 16, error)
                    if data:
                        for k in range(count):
                            # CompactLatticeArc: weight(8) ilabel(4) olabel(4)
                            # nextstate(4)
                            off = k * 16
                            w1, w2, il, ol, nx = struct.unpack_from(
                                "<ffiIi"[:0] or "<ffi i", data, off) \
                                if False else struct.unpack_from(
                                    "<ffiix", data, off)
                            arcs.append(
                                [round(w1, 4), round(w2, 4), il, ol, nx])
                states.append({"final": list(final), "arcs": arcs})
            return states
        except Exception as error:
            return {"error": str(error)}

    def det_hit(self, frame):
        process = frame.GetThread().GetProcess()
        x0 = frame.FindRegister("x0").GetValueAsUnsigned()
        x1 = frame.FindRegister("x1").GetValueAsUnsigned()
        record = {
            "event": "det_wrapper",
            "in": x0,
            "out": x1,
            "bt": self.backtrace(frame),
        }
        self.emit(record)
        return False

    def simple_hit(self, frame):
        self.emit({
            "event": frame.FindRegister("pc").GetValueAsUnsigned() and
            "hit",
            "pc": frame.GetPCAddress().GetFileAddress(),
            "bt": self.backtrace(frame, 5),
        })
        return False


def _det(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.det_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _simple(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.simple_hit(frame)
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
        parsed.get("--out") or "/tmp/rescoretrace.jsonl",
        float(parsed.get("--max-seconds") or "60"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f RescoreTrace._make rescoretrace")
