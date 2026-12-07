"""Pipeline stage tracer: maps the decoder-chain orchestration after the
first pass by logging entry lattices of every stage function.

Usage (see tools/sim_decoder_trace.sh):
    xcrun lldb -b -p <pid> -s cmds.lldb
    command script import <abs>/PipeTrace.py
    pipetrace --out <abs>/out.jsonl --max-seconds 60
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


def _f(process, address):
    if not address:
        return None
    error = lldb.SBError()
    data = process.ReadMemory(address, 4, error)
    if not error.Success() or data is None:
        return None
    import struct
    return struct.unpack("<f", data)[0]


class Tracer:
    def __init__(self, debugger, out_path, max_seconds, dump_arcs):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds
        self.dump_arcs = dump_arcs
        self.counts = {}
        self.stages = []

    def emit(self, record):
        self.out.write(json.dumps(record) + "\n")
        self.counts[record.get("event", "?")] = \
            self.counts.get(record.get("event", "?"), 0) + 1

    # ---- lattice dump (same layout as CutoffTrace._dump_lattice) ----------
    def dump_lattice(self, process, addr, max_states=200, max_arcs=40):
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
            if self.dump_arcs and astart and na:
                raw = process.ReadMemory(astart, 48 * na, error)
                if raw:
                    for k in range(na):
                        b = k * 48
                        il, ol, w1, w2 = struct.unpack(
                            "<iiff", raw[b:b + 16])
                        sstrt = struct.unpack(
                            "<Q", raw[b + 0x10:b + 0x18])[0]
                        endp = struct.unpack(
                            "<Q", raw[b + 0x18:b + 0x20])[0]
                        nx = struct.unpack(
                            "<i", raw[b + 0x28:b + 0x2c])[0]
                        slen = max(0, (endp - sstrt) // 4) \
                            if endp >= sstrt else 0
                        arcs.append([il, ol, round(w1, 4), round(w2, 4),
                                     nx, slen])
            fw = process.ReadMemory(stateptr, 8, error)
            final = list(struct.unpack("<ff", fw)) if fw else None
            states.append({"arcs": arcs, "final": final})
        return {"n": count, "states": states}

    # ---- breakpoints ------------------------------------------------------
    def install(self, target):
        # (name, file offset, arg reg holding the lattice, has_return)
        entries = [
            ("rescore_compact", 0x8F7F2C, "x1", False),
            ("shortest_path", 0x8F76D4, "x0", True),
            ("determinize", 0x5EDD94, "x0", True),
            ("get_total_cost", 0x5ED438, "x0", True),
            ("outer_rescore", 0x272528, "x5", True),
            ("realign_fusion", 0x56B464, "x0", True),
            ("realign_online", 0x2DB238, "x0", True),
            ("nbest_as_fsts", 0x126B0, "x0", False),
            ("convert_nbest", 0x1AB80, "x0", False),
            ("nshortest", 0x20D40, "x0", False),
        ]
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
        for name, off, reg, has_ret in entries:
            address = base_load + (off - base_file)
            bp = target.BreakpointCreateByAddress(address)
            bp.SetScriptCallbackFunction("PipeTrace._dispatch")
            self.emit({"event": "bp", "name": name, "addr": hex(address),
                       "locations": bp.GetNumLocations()})

    def on_hit(self, frame, bp_loc):
        try:
            process = frame.GetThread().GetProcess()
            pc = frame.GetPC()
            name = self.addr_to_name(pc)
            reg = self.reg_for(name)
            pointer = 0
            if reg:
                found = frame.FindRegister(reg)
                if found.IsValid():
                    pointer = found.GetValueAsUnsigned()
            lattice = None
            if pointer:
                lattice = self.dump_lattice(process, pointer)
            record = {"event": name, "t": round(time.time(), 3),
                      "lat": hex(pointer) if pointer else None}
            if lattice:
                record["n"] = lattice["n"]
                record["states"] = lattice["states"]
            self.emit(record)
        except Exception as error:
            self.emit({"event": "error", "message": repr(error)})
        if time.monotonic() > self.deadline:
            self.stop("deadline")
            return True
        return False

    def addr_to_name(self, pc):
        # Lazy reverse map built at install time.
        mapping = getattr(self, "_addr_map", None)
        if mapping is None:
            return "unknown"
        return mapping.get(pc, "unknown")

    def reg_for(self, name):
        mapping = getattr(self, "_reg_map", {})
        return mapping.get(name, "x0")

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
        mod = None
        for index in range(target.GetNumModules()):
            module = target.GetModuleAtIndex(index)
            if "EmbeddedAcousticRecognition" in (
                    module.GetFileSpec().GetFilename() or ""):
                mod = module
                break
        if mod is not None:
            header = mod.GetObjectFileHeaderAddress()
            base_file = header.GetFileAddress()
            base_load = header.GetLoadAddress(target)
            entries = [
                ("rescore_compact", 0x8F7F2C, "x1", False),
                ("shortest_path", 0x8F76D4, "x0", True),
                ("determinize", 0x5EDD94, "x0", True),
                ("get_total_cost", 0x5ED438, "x0", True),
                ("outer_rescore", 0x272528, "x5", True),
                ("realign_fusion", 0x56B464, "x0", True),
                ("realign_online", 0x2DB238, "x0", True),
                ("nbest_as_fsts", 0x126B0, "x0", False),
                ("convert_nbest", 0x1AB80, "x0", False),
                ("nshortest", 0x20D40, "x0", False),
            ]
            self._addr_map = {}
            self._reg_map = {}
            for name, off, reg, _ in entries:
                address = base_load + (off - base_file)
                self._addr_map[address] = name
                self._reg_map[name] = reg
        self.install(target)
        process.Continue()
        if not self.counts.get("stop"):
            self.stop("continue_returned")


def _dispatch(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    return _TRACER.on_hit(frame, bp_loc)


def pipetrace(debugger, command, result, internal_dict):
    import shlex
    args = shlex.split(command)
    options = {
        "out_path": "/tmp/pipetrace.jsonl",
        "max_seconds": 60.0,
        "dump_arcs": True,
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
        elif key == "--no-arcs":
            options["dump_arcs"] = False
            index += 1
        else:
            index += 1
    global _TRACER
    _TRACER = Tracer(debugger, options["out_path"],
                     options["max_seconds"], options["dump_arcs"])
    _TRACER.run()


def __lldb_init_module(debugger, internal_dict):
    debugger.HandleCommand(
        "command script add -f PipeTrace.pipetrace pipetrace"
    )
