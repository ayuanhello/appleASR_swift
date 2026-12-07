"""RealignTrace: capture quasar::getInfoFromLinearLattice (0x571320) — the
realign stage's per-candidate word re-derivation (NOTES §3.16).

At entry: x0 = the linear candidate path (VectorFst<CompactLatticeArc>),
x6 = &vector<int> (tid out), x7 = &vector<int> (word-id out), and the 9th
argument (stack) = &list<Word> (word out).  Dumps the path's arcs (labels,
weights, slen + full tid strings) and, at the return, the output tids +
the Word nodes' raw fields (id, start=+0x50, end=+0x54, vecA=+0x08).

2026-11-24: the duplicated Tracer.run() below previously shadowed the
Continue()-driving run(), so this tracer reported 0 hits on en6 and the
call site was misread as gated off — the gate (TransitionIdToPhone(1) ==
[passData+0x340]) is in fact EQUAL on en6 and getInfoFromLinearLattice
runs for every candidate.  See RealignTrace2/RealignTrace3 for the
verified mechanism captures (gate values, RemoveEpsLocal pre/post).

Usage (protocol §4.1):
    command script import <abs>/RealignTrace.py
    realigntrace --out <abs>/out.jsonl --max-seconds 60
"""
import json
import os
import struct
import time

_TRACER = None


def _u(process, address, size):
    error = __import__("lldb").SBError()
    data = process.ReadMemory(address, size, error)
    if not error.Success() or data is None:
        return None
    return data


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w")
        self.deadline = time.monotonic() + max_seconds
        self.ret_bps = {}
        self.calls = 0

    def emit(self, record):
        self.out.write(json.dumps(record, default=str) + "\n")
        self.out.flush()

    def install(self):
        """Arm the getInfoFromLinearLattice entry breakpoint once the EAR
        module is mapped (same pattern as the other §4.1 tracers)."""
        target = self.debugger.GetSelectedTarget()
        for index in range(target.GetNumModules()):
            module = target.GetModuleAtIndex(index)
            if "EmbeddedAcousticRecognition" not in (
                    module.GetFileSpec().GetFilename() or ""):
                continue
            header = module.GetObjectFileHeaderAddress()
            base_file = header.GetFileAddress()
            base_load = header.GetLoadAddress(target)
            if base_load == 0 or base_load == 0xFFFFFFFFFFFFFFFF:
                return False
            address = base_load + (0x571320 - base_file)
            bp = target.BreakpointCreateByAddress(address)
            bp.SetScriptCallbackFunction("RealignTrace._entry")
            self.emit({"event": "bp", "addr": hex(address)})
            return True
        return False

    def run(self):
        deadline = time.monotonic() + 120
        installed = False
        while time.monotonic() < deadline:
            if self.install():
                installed = True
                break
            # busy-poll per project rules (no sleep)
            _ = 0
        if installed:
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

    def dump_fst(self, process, fst_ptr):
        """VectorFst<CompactLatticeArc>: [ptr] = impl; impl+0x18 = states
        vector (begin/end), states hold arcs vector + final."""
        if not fst_ptr:
            return None
        impl = struct.unpack("<Q", _u(process, fst_ptr, 8) or b"")[0]
        if not impl:
            return None
        blob = _u(process, impl + 0x18, 16)
        if not blob:
            return None
        begin, end = struct.unpack("<QQ", blob)
        count = (end - begin) // 24
        if count > 4096:
            return None
        states = []
        for index in range(count):
            base = begin + index * 24
            arcs_blob = _u(process, base, 16)
            if not arcs_blob:
                states.append({"final": None, "arcs": []})
                continue
            ab, ae = struct.unpack("<QQ", arcs_blob)
            final_blob = _u(process, base + 0x10, 8)
            final = None
            if final_blob:
                fbegin, fend = struct.unpack("<QQ", final_blob)
                fw = None
                if fbegin:
                    fw = struct.unpack("<f", _u(process, fbegin, 4) or b"")[0]
                final = [fw, 0]
            arcs = []
            pos = ab
            while pos and pos < ae and len(arcs) < 64:
                arc_blob = _u(process, pos, 40)
                if not arc_blob:
                    break
                ilabel, olabel = struct.unpack("<ii", arc_blob[:8])
                w1, w2 = struct.unpack("<ff", arc_blob[8:16])
                sblob = _u(process, pos + 16, 16)
                sbegin, send = struct.unpack("<QQ", sblob or b"\0" * 16)
                nxt = struct.unpack("<i", arc_blob[32:36])[0]
                tids = None
                if sbegin and send > sbegin and (send - sbegin) // 4 <= 512:
                    raw = _u(process, sbegin, send - sbegin)
                    if raw:
                        tids = list(struct.unpack(
                            "<%di" % ((send - sbegin) // 4), raw))
                arcs.append({
                    "il": ilabel, "ol": olabel, "w1": round(w1, 6),
                    "w2": round(w2, 6), "next": nxt, "slen":
                        (send - sbegin) // 4, "tids": tids,
                })
                pos += 40
            states.append({"final": final, "arcs": arcs})
        start = None
        start_blob = _u(process, impl + 0x10, 8)
        if start_blob:
            start = struct.unpack("<i", start_blob)[0]
        return {"start": start, "states": states}

    def entry(self, frame):
        process = frame.GetThread().GetProcess()
        fst = frame.FindRegister("x0").GetValueAsUnsigned()
        tids_out = frame.FindRegister("x6").GetValueAsUnsigned()
        words_out = frame.FindRegister("x7").GetValueAsUnsigned()
        lr = frame.FindRegister("x30").GetValueAsUnsigned()
        self.calls += 1
        record = {
            "event": "getinfo", "call": self.calls,
            "path": self.dump_fst(process, fst),
            "tids_out": tids_out, "words_out": words_out,
        }
        self.emit(record)
        if lr not in self.ret_bps:
            bp = self.debugger.GetSelectedTarget() \
                .BreakpointCreateByAddress(lr)
            bp.SetScriptCallbackFunction("RealignTrace._ret")
            self.ret_bps[lr] = bp
        return False

    def ret_hit(self, frame):
        process = frame.GetThread().GetProcess()
        for lr, call in list(self.pending.items()):
            if call is None:
                continue
            tids_out, words_out = call
            tids = None
            blob = _u(process, tids_out, 16)
            if blob:
                tb, te = struct.unpack("<QQ", blob)
                if tb and te > tb and (te - tb) // 4 <= 4096:
                    raw = _u(process, tb, te - tb)
                    if raw:
                        tids = list(struct.unpack(
                            "<%di" % ((te - tb) // 4), raw))
            words = []
            wblob = _u(process, words_out, 16)
            if wblob:
                # libc++ list: [begin, end, size?]; walk nodes
                begin, end = struct.unpack("<QQ", wblob)
                node = begin
                hops = 0
                while node and node != end and hops < 128:
                    nblob = _u(process, node, 48)
                    if not nblob:
                        break
                    nxt, prv = struct.unpack("<QQ", nblob[:16])
                    fields = list(struct.unpack("<8i", nblob[16:48]))
                    words.append({"raw": fields})
                    node = nxt
                    hops += 1
            self.emit({
                "event": "getinfo_ret", "call": self.calls,
                "tids": tids, "words": words,
            })
            del self.pending[lr]
        return False

    pending = {}


def _entry(frame, bp_loc, internal_dict):
    global _TRACER
    if _TRACER is None:
        return False
    import traceback
    try:
        lr = frame.FindRegister("x30").GetValueAsUnsigned()
        _TRACER.pending[lr] = (
            frame.FindRegister("x6").GetValueAsUnsigned(),
            frame.FindRegister("x7").GetValueAsUnsigned())
        _TRACER.entry(frame)
    except Exception:
        traceback.print_exc()
    return False


def _ret(frame, bp_loc, internal_dict):
    global _TRACER
    if _TRACER is None:
        return False
    import traceback
    try:
        _TRACER.ret_hit(frame)
    except Exception:
        traceback.print_exc()
    return False


def realigntrace(debugger, command, result, internal_dict):
    import shlex
    args = shlex.split(command)
    options = {
        "out_path": "/tmp/realigntrace.jsonl",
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
    _TRACER.install()
    _TRACER.run()


def __lldb_init_module(debugger, internal_dict):
    debugger.HandleCommand(
        "command script add -f RealignTrace.realigntrace realigntrace"
    )
