"""RealignTrace2: pin down the EN realign word re-segmentation (NOTES §3.16).

Breakpoints (file offsets):
  0x56b6d4  gate cmp (TransitionIdToPhone(1) vs [passData+0x340]):
            dump w0, w22, [passData+0xd8]->[+0x18] (WBI.blank), eager bit.
  0x56b614  blank-arc zeroing taken (arc.ilabel == WBI[+0x18]): log labels.
  0x56c204  RemoveEpsLocalClass ctor entry: x1 = candidate FST (pre dump).
  0x56c208  after ctor returns: x23 = candidate FST (post dump).

Usage (protocol §4.1, see tools/sim_realign2_trace.sh):
    command script import <abs>/RealignTrace2.py
    realign2 --out <abs>/out.jsonl --max-seconds 90
"""
import json
import struct
import time

import lldb

_TRACER = None


def _read(process, address, size):
    if not address:
        return None
    error = lldb.SBError()
    data = process.ReadMemory(address, size, error)
    if not error.Success() or data is None:
        return None
    return data


def _u32(process, address):
    data = _read(process, address, 4)
    return struct.unpack("<I", data)[0] if data else None


def _u64(process, address):
    data = _read(process, address, 8)
    return struct.unpack("<Q", data)[0] if data else None


def _i32(process, address):
    data = _read(process, address, 4)
    return struct.unpack("<i", data)[0] if data else None


def _f32(process, address):
    data = _read(process, address, 4)
    return struct.unpack("<f", data)[0] if data else None


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w")
        self.deadline = time.monotonic() + max_seconds
        self.gate_done = False
        self.calls = 0

    def emit(self, record):
        self.out.write(json.dumps(record, default=str) + "\n")
        self.out.flush()

    def dump_fst(self, process, fst_ptr, max_states=64, max_arcs=16):
        """VectorFst<CompactLatticeArc>: [fst+8] = impl; impl+0x40 states."""
        if not fst_ptr:
            return None
        impl = _u64(process, fst_ptr + 8)
        if not impl:
            return None
        begin = _u64(process, impl + 0x40)
        end = _u64(process, impl + 0x48)
        if not begin or end < begin:
            return None
        count = min((end - begin) // 8, max_states)
        states = []
        for index in range(count):
            state_ptr = _u64(process, begin + index * 8)
            if not state_ptr:
                states.append(None)
                continue
            abegin = _u64(process, state_ptr + 0x30)
            aend = _u64(process, state_ptr + 0x38)
            arcs = []
            if abegin and aend >= abegin:
                for k in range(min((aend - abegin) // 48, max_arcs)):
                    pos = abegin + k * 48
                    blob = _read(process, pos, 44)
                    if not blob:
                        break
                    il, ol = struct.unpack("<ii", blob[0:8])
                    w1, w2 = struct.unpack("<ff", blob[8:16])
                    sbegin = struct.unpack("<Q", blob[16:24])[0]
                    send = struct.unpack("<Q", blob[24:32])[0]
                    nxt = struct.unpack("<i", blob[40:44])[0]
                    tids = None
                    if sbegin and send > sbegin and (send - sbegin) // 4 <= 64:
                        raw = _read(process, sbegin, send - sbegin)
                        if raw:
                            tids = list(struct.unpack(
                                "<%di" % ((send - sbegin) // 4), raw))
                    arcs.append({
                        "il": il, "ol": ol,
                        "w1": round(w1, 6), "w2": round(w2, 6),
                        "next": nxt, "tids": tids,
                    })
            fw1 = _f32(process, state_ptr)
            fw2 = _f32(process, state_ptr + 4)
            final = None if fw1 is None else [fw1, fw2]
            states.append({"final": final, "arcs": arcs})
        start = _i32(process, impl + 0x10)
        return {"start": start, "n": count, "states": states}

    def install(self):
        target = self.debugger.GetSelectedTarget()
        module = None
        for index in range(target.GetNumModules()):
            mod = target.GetModuleAtIndex(index)
            if "EmbeddedAcousticRecognition" in (
                    mod.GetFileSpec().GetFilename() or ""):
                module = mod
                break
        if module is None:
            self.emit({"event": "error", "message": "EAR module not found"})
            return False
        header = module.GetObjectFileHeaderAddress()
        base_file = header.GetFileAddress()
        base_load = header.GetLoadAddress(target)
        if base_load in (0, 0xFFFFFFFFFFFFFFFF):
            return False
        for name, off in [("gate", 0x56B6D4), ("zero", 0x56B614),
                          ("pre", 0x56C204), ("post", 0x56C208)]:
            address = base_load + (off - base_file)
            bp = target.BreakpointCreateByAddress(address)
            bp.SetScriptCallbackFunction("RealignTrace2._hit_" + name)
            self.emit({"event": "bp", "name": name, "addr": hex(address),
                       "locations": bp.GetNumLocations()})
        return True

    def on_gate(self, frame):
        if self.gate_done:
            return False
        self.gate_done = True
        process = frame.GetThread().GetProcess()
        phone1 = frame.FindRegister("x0").GetValueAsUnsigned() & 0xFFFFFFFF
        cfg340 = frame.FindRegister("x22").GetValueAsUnsigned() & 0xFFFFFFFF
        pass_data = frame.FindRegister("x20").GetValueAsUnsigned()
        wbi_ptr = _u64(process, pass_data + 0xD8) if pass_data else None
        wbi18 = _u32(process, wbi_ptr + 0x18) if wbi_ptr else None
        sp = frame.FindRegister("sp").GetValueAsUnsigned()
        chain_out = _u64(process, sp + 0x50) if sp else None
        chain_obj = _u64(process, chain_out) if chain_out else None
        eager = None
        if chain_obj:
            data = _read(process, chain_obj + 0x451, 1)
            eager = data[0] if data else None
        self.emit({
            "event": "gate", "phone1_tid1": phone1, "cfg_0x340": cfg340,
            "wbi_ptr": hex(wbi_ptr or 0), "wbi_0x18": wbi18, "eager": eager,
        })
        return False

    def on_zero(self, frame):
        process = frame.GetThread().GetProcess()
        arc = frame.FindRegister("x24").GetValueAsUnsigned()
        ilabel = _i32(process, arc) if arc else None
        olabel = _i32(process, arc + 4) if arc else None
        w1 = _f32(process, arc + 8) if arc else None
        self.emit({
            "event": "zero", "call": self.calls, "il": ilabel,
            "ol": olabel, "w1": w1,
        })
        return False

    def on_pre(self, frame):
        process = frame.GetThread().GetProcess()
        fst = frame.FindRegister("x1").GetValueAsUnsigned()
        self.calls += 1
        self.emit({"event": "pre", "call": self.calls,
                   "fst": self.dump_fst(process, fst)})
        return False

    def on_post(self, frame):
        process = frame.GetThread().GetProcess()
        fst = frame.FindRegister("x23").GetValueAsUnsigned()
        self.emit({"event": "post", "call": self.calls,
                   "fst": self.dump_fst(process, fst)})
        return False

    def run(self):
        process = self.debugger.GetSelectedTarget().GetProcess()
        try:
            process.Continue()
        except Exception:
            pass
        while time.monotonic() < self.deadline:
            try:
                if process.GetState() in (4, 9, 10):
                    break
            except Exception:
                break
        self.emit({"event": "done", "calls": self.calls})
        self.out.close()


def _dispatch(method):
    def handler(frame, bp_loc, internal_dict):
        if _TRACER is None:
            return False
        import traceback
        try:
            getattr(_TRACER, method)(frame)
        except Exception:
            traceback.print_exc()
        return False
    return handler


_hit_gate = _dispatch("on_gate")
_hit_zero = _dispatch("on_zero")
_hit_pre = _dispatch("on_pre")
_hit_post = _dispatch("on_post")


def realign2(debugger, command, result, internal_dict):
    import shlex
    args = shlex.split(command)
    options = {
        "out_path": "/tmp/realign2.jsonl",
        "max_seconds": 90.0,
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
    _TRACER.install()
    _TRACER.run()


def __lldb_init_module(debugger, internal_dict):
    debugger.HandleCommand(
        "command script add -f RealignTrace2.realign2 realign2"
    )
