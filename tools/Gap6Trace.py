"""Gap6Trace: lean first-pass lattice-prune capture (2026-11-21).

NOTES.md gap 6 (link retention vs the runtime raw lattice) is now isolated
to the INCREMENTAL PruneForwardLinks: the local's decode-time prune keeps
fewer mid-frame parallel-variant arcs (frames 25/49/54/69/79 on 0039) and
more tail arcs (86+) than the runtime's raw lattice.  This tracer captures
the runtime's own per-link extra-cost decisions plus the per-frame
ProcessEmitting entry state, at full first-pass speed (4 breakpoints only,
no BNNS/RNN/lattice dumping).

Events:
  pe_entry   {frame, cutoff, count, adaptive}      — ProcessEmitting entry
  prune      {delta, beam, frame}                  — PruneForwardLinks call
  linkextra  {tok, link, il, next, ac, gr, extra}   — per-link extra decision
  expand     {frame, ilabel, total, cut}           — emission insertion

Usage (see tools/sim_gap6_trace.sh):
    command script import <abs>/Gap6Trace.py
    gap6trace --out <abs>/out.jsonl --max-seconds 90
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


def _f32_bits(process, address):
    error = lldb.SBError()
    data = process.ReadMemory(address, 4, error)
    if not error.Success() or data is None:
        return None
    import struct
    return struct.unpack("<f", data)[0]


def _sreg(frame, name):
    try:
        register = frame.FindRegister(name)
        data = register.GetData()
        if not data.IsValid():
            return None
        import struct
        error = lldb.SBError()
        bits = data.GetUnsignedInt32(error, 0)
        if not error.Success():
            return None
        return struct.unpack("<f", struct.pack("<I", bits))[0]
    except Exception:
        return None


def _xreg(frame, name):
    try:
        return frame.FindRegister(name).GetValueAsUnsigned()
    except Exception:
        return None


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds
        self.counts = {}
        self.frame_serial = 0
        self.links_logged = 0
        self.link_frame_min = 20
        self.link_frame_max = 1 << 30
        self.linkextra_enabled = True
        self.no_expand = False

    def emit(self, record):
        self.out.write(json.dumps(record) + "\n")
        self.counts[record.get("event", "?")] = \
            self.counts.get(record.get("event", "?"), 0) + 1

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
        if base_load is None or base_load == lldb.LLDB_INVALID_ADDRESS:
            self.emit({"event": "error", "message": "EAR not mapped"})
            return
        self.base_load = base_load
        self.base_file = base_file

        def bp(off, name):
            address = base_load + (off - base_file)
            handle = target.BreakpointCreateByAddress(address)
            handle.SetScriptCallbackFunction("Gap6Trace._" + name)
            setattr(self, name + "_bp", handle)
            return handle

        bp(0x3F2150, "entry")
        bp(0x3F17FC, "prune")
        bp(0x3F1948, "linkextra")
        if not self.no_expand:
            bp(0x3F29A8, "expand")
        self.emit({"event": "start",
                   "base": base_load,
                   "file": base_file})
        process = target.GetProcess()
        while True:
            process.Continue()
            if time.monotonic() > self.deadline:
                self.emit({"event": "deadline"})
                break
            if not process.IsAlive():
                self.emit({"event": "exited"})
                break
        self.out.close()

    def entry_hit(self, frame):
        process = frame.GetThread().GetProcess()
        sp = _xreg(frame, "sp") or 0
        count = _u(process, sp + 0xb0, 8) if sp else None
        self.frame_serial += 1
        self.emit({
            "event": "pe_entry",
            "serial": self.frame_serial,
            "cutoff": _sreg(frame, "s0"),
            "count": count,
            "adaptive": _f32_bits(process, sp + 0xbc) if sp else None,
            "x5": _u(process, sp + 0xc0, 8) if sp else None,
        })
        return False

    def prune_hit(self, frame):
        process = frame.GetThread().GetProcess()
        decoder = _xreg(frame, "x0")
        prune_frame = _xreg(frame, "x1") & 0xffffffff
        self.emit({
            "event": "prune",
            "delta": _sreg(frame, "s0"),
            "beam": _f32_bits(process, decoder + 0xc0) if decoder else None,
            "frame": prune_frame,
        })
        # The re-prune passes are O(n^2) across intervals; keep the (very
        # hot) linkextra breakpoint armed only for the frames under study.
        if getattr(self, "linkextra_bp", None) is not None:
            wanted = (prune_frame >= self.link_frame_min
                      and prune_frame <= self.link_frame_max)
            if wanted != self.linkextra_enabled:
                self.linkextra_bp.SetEnabled(wanted)
                self.linkextra_enabled = wanted
        return False

    def linkextra_hit(self, frame):
        self.links_logged += 1
        if self.links_logged > 400_000:
            if getattr(self, "linkextra_bp", None) is not None:
                self.linkextra_bp.SetEnabled(False)
            return False
        process = frame.GetThread().GetProcess()
        tok = _xreg(frame, "x21")
        link = _xreg(frame, "x25")
        nxt = il = ac = gr = None
        if link:
            import struct
            error = lldb.SBError()
            data = process.ReadMemory(link, 24, error)
            if error.Success() and data is not None:
                nxt = struct.unpack("<I", data[4:8])[0]
                il = struct.unpack("<I", data[8:12])[0]
                ac, gr = struct.unpack("<ff", data[12:20])
        self.emit({
            "event": "linkextra",
            "tok": tok,
            "next": nxt,
            "il": il,
            "ac": None if ac is None else round(ac, 4),
            "gr": None if gr is None else round(gr, 4),
            "extra": _sreg(frame, "s9"),
        })
        return False

    def expand_hit(self, frame):
        process = frame.GetThread().GetProcess()
        sp = _xreg(frame, "sp") or 0
        self.emit({
            "event": "expand",
            "frame": _u(process, sp + 0x3c, 4) if sp else None,
            "ilabel": _xreg(frame, "x25") & 0xffffffff,
            "total": _sreg(frame, "s0"),
            "cut": _sreg(frame, "s9"),
        })
        return False


def _make(debugger, command, exe_ctx, result):
    global _TRACER
    parsed = {}
    chunks = command.split()
    index = 0
    while index < len(chunks):
        chunk = chunks[index]
        if chunk.startswith("--"):
            key = chunk
            index += 1
            if index < len(chunks) and not chunks[index].startswith("--"):
                parsed[key] = chunks[index]
                index += 1
            else:
                parsed[key] = ""
        else:
            index += 1
    _TRACER = Tracer(
        debugger,
        parsed.get("--out") or "/tmp/gap6trace.jsonl",
        float(parsed.get("--max-seconds") or "90"),
    )
    if "--no-expand" in parsed:
        _TRACER.no_expand = True
    link_frames = parsed.get("--link-frames")
    if link_frames:
        parts = link_frames.replace("..", "-").split("-")
        if len(parts) == 2:
            _TRACER.link_frame_min = int(parts[0])
            _TRACER.link_frame_max = int(parts[1])
    _TRACER.run()


def _entry(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.entry_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _prune(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.prune_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _linkextra(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.linkextra_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _expand(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.expand_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f Gap6Trace._make gap6trace")
