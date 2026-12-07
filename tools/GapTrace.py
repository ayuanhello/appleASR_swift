"""GapTrace: resolve NOTES.md open gaps 2 & 3 (2026-11-20).

Gap 2 (realign nbest candidate source): entry args + backtraces of
  NbestAsFsts / NShortestPath / ConvertNbestToVector /
  RealignAmFusionDecoder::runImpl / realignLattice, including the
  nbest-count register and lattices at every candidate register.

Gap 3 (call-2 scalar flow): GetTotalCostFromLinearCompactLattice
  return value + backtrace at the return site.

Usage (see tools/sim_gap_trace.sh):
    xcrun lldb -b -p <pid> -s cmds.lldb
    command script import <abs>/GapTrace.py
    gaptrace --out <abs>/out.jsonl --max-seconds 60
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


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds
        self.counts = {}
        self.ret_bps = {}
        self.ret_pending = {}
        # (name, file offset, entry dump style)
        self.entries = [
            ("outer_rescore", 0x272528, "light"),
            ("rescore_compact", 0x8F7F2C, "regs"),
            ("nbest_as_fsts", 0x126B0, "lat"),
            ("nshortest", 0x20D40, "lat"),
            ("convert_nbest", 0x1AB80, "lat"),
            ("realign_run", 0x56B464, "big"),
            ("realign_lat", 0x2DABD0, "lat"),
            ("get_total_cost", 0x5ED438, "lat"),
        ]

    def emit(self, record):
        self.out.write(json.dumps(record) + "\n")
        self.counts[record.get("event", "?")] = \
            self.counts.get(record.get("event", "?"), 0) + 1

    # ---- lattice dump (same layout as PipeTrace._dump_lattice) ----------
    def dump_lattice(self, process, addr, max_states=150, max_arcs=24):
        import struct
        if not addr:
            return None
        error = lldb.SBError()
        impl = _u(process, addr + 8, 8)
        if not impl:
            return None
        base = impl + 0x40
        sstart = _u(process, base, 8)
        send = _u(process, base + 8, 8)
        if not sstart or send < sstart:
            return None
        count = min((send - sstart) // 8, max_states)
        if count <= 0:
            return None
        states = []
        for i in range(count):
            stateptr = _u(process, sstart + i * 8, 8)
            if not stateptr:
                states.append(None)
                continue
            astart = _u(process, stateptr + 0x30, 8)
            aend = _u(process, stateptr + 0x38, 8)
            na = min((aend - astart) // 48 if aend >= astart else 0,
                     max_arcs)
            arcs = []
            if astart and na:
                raw = process.ReadMemory(astart, 48 * na, error)
                if raw:
                    for k in range(na):
                        b = k * 48
                        il, ol, w1, w2 = struct.unpack(
                            "<iiff", raw[b:b + 16])
                        nx = struct.unpack(
                            "<i", raw[b + 0x28:b + 0x2c])[0]
                        arcs.append([il, ol, round(w1, 4), round(w2, 4),
                                     nx])
            fw = process.ReadMemory(stateptr, 8, error)
            final = list(struct.unpack("<ff", fw)) if fw else None
            states.append({"arcs": arcs, "final": final})
        return {"n": count, "states": states}

    # ---- helpers ---------------------------------------------------------
    def regs(self, frame, names=("x0", "x1", "x2", "x3", "x4", "x5",
                                 "x6", "x7", "x30")):
        out = {}
        for name in names:
            try:
                out[name] = frame.FindRegister(name) \
                    .GetValueAsUnsigned()
            except Exception:
                out[name] = None
        return out

    def float_regs(self, frame):
        import struct
        out = {}
        for name, size in (("s0", 4), ("d0", 8)):
            try:
                register = frame.FindRegister(name)
                data = register.GetData()
                if data.IsValid():
                    error = lldb.SBError()
                    if size == 4:
                        bits = data.GetUnsignedInt32(error, 0)
                        out[name] = struct.unpack(
                            "<f", struct.pack("<I", bits))[0]
                    else:
                        bits = data.GetUnsignedInt64(error, 0)
                        out[name] = struct.unpack(
                            "<d", struct.pack("<Q", bits))[0]
            except Exception:
                out[name] = None
        return out

    def backtrace(self, frame, max_frames=14):
        try:
            thread = frame.GetThread()
            frames = []
            for index in range(min(thread.GetNumFrames(), max_frames)):
                entry = thread.GetFrameAtIndex(index)
                frames.append({
                    "pc": hex(entry.GetPC()),
                    "sym": (entry.GetFunctionName() or "")[:110],
                })
            return frames
        except Exception as error:
            return [{"error": repr(error)}]

    def lattices_at(self, process, regs, keys=("x0", "x1", "x2", "x3"),
                    max_states=150, max_arcs=24):
        found = {}
        for key in keys:
            address = regs.get(key) or 0
            lattice = None
            try:
                lattice = self.dump_lattice(process, address,
                                            max_states, max_arcs)
            except Exception:
                lattice = None
            if lattice:
                found[key] = lattice
        return found

    # ---- breakpoints ------------------------------------------------------
    def install(self, target):
        mod = None
        for index in range(target.GetNumModules()):
            module = target.GetModuleAtIndex(index)
            if "EmbeddedAcousticRecognition" in (
                    module.GetFileSpec().GetFilename() or ""):
                mod = module
                break
        if mod is None:
            self.emit({"event": "error", "message": "EAR module not found"})
            return
        header = mod.GetObjectFileHeaderAddress()
        base_file = header.GetFileAddress()
        base_load = header.GetLoadAddress(target)
        self._addr_map = {}
        for name, off, style in self.entries:
            address = base_load + (off - base_file)
            self._addr_map[address] = (name, style)
            bp = target.BreakpointCreateByAddress(address)
            bp.SetScriptCallbackFunction("GapTrace._dispatch")
            self.emit({"event": "bp", "name": name, "addr": hex(address),
                       "locations": bp.GetNumLocations()})

    def on_hit(self, frame, bp_loc):
        try:
            process = frame.GetThread().GetProcess()
            info = self._addr_map.get(frame.GetPC())
            if info is None:
                return False
            name, style = info
            regs = self.regs(frame)
            record = {"event": name, "t": round(time.time(), 3),
                      "regs": {k: hex(v) if v else None
                               for k, v in regs.items()},
                      "bt": self.backtrace(frame)}
            if style != "light":
                record["fregs"] = self.float_regs(frame)
            if style == "lat":
                record["lats"] = self.lattices_at(process, regs)
            elif style == "big":
                record["lats"] = self.lattices_at(process, regs,
                                                  max_states=1100,
                                                  max_arcs=8)
            elif style == "regs":
                record["lats"] = self.lattices_at(process, regs,
                                                  max_states=4,
                                                  max_arcs=2)
            self.emit(record)
            # queue return capture
            lr = regs.get("x30") or 0
            if lr and style in ("lat", "big"):
                self.ret_pending.setdefault(lr, []).append(name)
                if lr not in self.ret_bps:
                    bp = self.debugger.GetSelectedTarget() \
                        .BreakpointCreateByAddress(lr)
                    bp.SetScriptCallbackFunction("GapTrace._dispatch_ret")
                    self.ret_bps[lr] = bp
        except Exception as error:
            self.emit({"event": "error", "message": repr(error)})
        if time.monotonic() > self.deadline:
            self.stop("deadline")
            return True
        return False

    def on_ret_hit(self, frame):
        try:
            process = frame.GetThread().GetProcess()
            pc = frame.GetPC()
            queue = self.ret_pending.get(pc)
            if not queue:
                return False
            name = queue.pop(0)
            regs = self.regs(frame, ("x0", "x1", "x2", "x3"))
            record = {"event": name + "_ret", "t": round(time.time(), 3),
                      "regs": {k: hex(v) if v else None
                               for k, v in regs.items()},
                      "fregs": self.float_regs(frame),
                      "bt": self.backtrace(frame)}
            record["lats"] = self.lattices_at(process, regs)
            self.emit(record)
        except Exception as error:
            self.emit({"event": "error", "message": repr(error)})
        if time.monotonic() > self.deadline:
            self.stop("deadline")
            return True
        return False

    def stop(self, reason):
        self.emit({"event": "stop", "reason": reason,
                   "counts": self.counts})
        target = self.debugger.GetSelectedTarget()
        process = target.GetProcess()
        if process.IsValid() and process.GetState() != lldb.eStateDetached:
            process.Detach()
        try:
            self.out.close()
        except Exception:
            pass

    def run(self):
        target = self.debugger.GetSelectedTarget()
        process = target.GetProcess()
        self.emit({"event": "begin", "pid": process.GetProcessID()})
        self.install(target)
        process.Continue()
        if not self.counts.get("stop"):
            self.stop("continue_returned")


def _dispatch(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    return _TRACER.on_hit(frame, bp_loc)


def _dispatch_ret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    return _TRACER.on_ret_hit(frame)


def gaptrace(debugger, command, result, internal_dict):
    import shlex
    args = shlex.split(command)
    options = {
        "out_path": "/tmp/gaptrace.jsonl",
        "max_seconds": 60.0,
    }
    index = 0
    while index < len(args):
        key = args[index]
        value = args[index + 1] if index + 1 < len(args) else ""
        if key == "--out":
            options["out_path"] = value
            index += 2
        elif key == "--max-seconds":
            options["max_seconds"] = float(value)
            index += 2
        else:
            index += 1
    global _TRACER
    _TRACER = Tracer(debugger, options["out_path"],
                     options["max_seconds"])
    _TRACER.run()


def __lldb_init_module(debugger, internal_dict):
    debugger.HandleCommand(
        "command script add -f GapTrace.gaptrace gaptrace"
    )
