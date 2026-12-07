"""RealignTrace3: dump getInfoFromLinearLattice outputs (words/tids/v2) and
the merge-bit vector to pin the re-segmentation rule (NOTES §3.16).

Breakpoints (file offsets):
  0x56b740  right after getInfoFromLinearLattice returns (call site 0x56b73c):
            dump tids (sp+0x248), v2 (sp+0x230), list<Word> (sp+0x218),
            the candidate FST (x23), the return value (x0->bool).
  0x56ba68  after the merge-bit loop: dump vector<bool> (sp+0x128 raw),
            vector<Word> (sp+0x140) with full 88-byte Words, tids (sp+0x248).

Usage (protocol §4.1, see tools/sim_realign3_trace.sh):
    command script import <abs>/RealignTrace3.py
    realign3 --out <abs>/out.jsonl --max-seconds 90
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


def _u64(process, address):
    data = _read(process, address, 8)
    return struct.unpack("<Q", data)[0] if data else None


def _i32(process, address):
    data = _read(process, address, 4)
    return struct.unpack("<i", data)[0] if data else None


def _vec_i32(process, address, limit=512):
    begin = _u64(process, address)
    end = _u64(process, address + 8)
    if not begin or end is None or end < begin:
        return None
    count = (end - begin) // 4
    if count > limit:
        return None
    data = _read(process, begin, count * 4)
    return list(struct.unpack("<%di" % count, data)) if data else None


def _word(process, address):
    """quasar::Word (88 bytes): id(+0), vecA(+8..0x20), ...,
    start(+0x50), end(+0x54). Dump raw ints + the vecA contents."""
    data = _read(process, address, 88)
    if not data:
        return None
    ints = list(struct.unpack("<22i", data))
    record = {"id": ints[0], "raw": ints}
    a_begin = struct.unpack("<Q", data[8:16])[0]
    a_end = struct.unpack("<Q", data[16:24])[0]
    if a_begin and a_end and a_end > a_begin and (a_end - a_begin) <= 16:
        blob = _read(process, a_begin, a_end - a_begin)
        if blob:
            record["vecA"] = list(struct.unpack(
                "<%di" % ((a_end - a_begin) // 4), blob))
    return record


def _words_list(process, address, limit=64):
    begin = _u64(process, address)
    end = _u64(process, address + 8)
    if not begin or not end:
        return None
    words = []
    node = begin
    hops = 0
    while node and node != end and hops < limit:
        blob = _read(process, node, 16 + 88)
        if not blob:
            break
        nxt, prv = struct.unpack("<QQ", blob[0:16])
        word = _word(process, node + 16)
        word["node"] = hex(node)
        word["next"] = hex(nxt)
        words.append(word)
        node = nxt
        hops += 1
    return words


def _words_vector(process, address, limit=64):
    begin = _u64(process, address)
    end = _u64(process, address + 8)
    if not begin or end is None or end < begin:
        return None
    count = (end - begin) // 88
    if count > limit:
        return None
    return [_word(process, begin + i * 88) for i in range(count)]


def _bits_raw(process, address):
    begin = _u64(process, address)
    second = _u64(process, address + 8)
    third = _u64(process, address + 16)
    words_data = _read(process, begin, 32) if begin else None
    return {
        "begin": hex(begin or 0), "second": second, "third": third,
        "words": list(struct.unpack("<4Q", words_data)) if words_data else None,
    }


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w")
        self.deadline = time.monotonic() + max_seconds
        self.calls = 0

    def emit(self, record):
        self.out.write(json.dumps(record, default=str) + "\n")
        self.out.flush()

    def dump_fst(self, process, fst_ptr, max_states=40):
        if not fst_ptr:
            return None
        impl = _u64(process, fst_ptr + 8)
        if not impl:
            return None
        begin = _u64(process, impl + 0x40)
        end = _u64(process, impl + 0x48)
        if not begin or end is None or end < begin:
            return None
        states = []
        for index in range(min((end - begin) // 8, max_states)):
            state_ptr = _u64(process, begin + index * 8)
            if not state_ptr:
                states.append(None)
                continue
            abegin = _u64(process, state_ptr + 0x30)
            aend = _u64(process, state_ptr + 0x38)
            arcs = []
            if abegin and aend and aend >= abegin:
                for k in range(min((aend - abegin) // 48, 8)):
                    pos = abegin + k * 48
                    blob = _read(process, pos, 44)
                    if not blob:
                        break
                    il, ol = struct.unpack("<ii", blob[0:8])
                    w1, w2 = struct.unpack("<ff", blob[8:16])
                    sbegin = struct.unpack("<Q", blob[16:24])[0]
                    send = struct.unpack("<Q", blob[24:32])[0]
                    nxt = struct.unpack("<i", blob[40:44])[0]
                    arcs.append([il, ol, round(w1, 6), round(w2, 6),
                                 nxt, (send - sbegin) // 4 if send >= sbegin
                                 and sbegin else 0])
            states.append({"arcs": arcs})
        return states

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
        for name, off, fn in [
                ("post_getinfo", 0x56B740, "on_post_getinfo"),
                ("post_bits", 0x56BA68, "on_post_bits")]:
            address = base_load + (off - base_file)
            bp = target.BreakpointCreateByAddress(address)
            bp.SetScriptCallbackFunction("RealignTrace3._hit_" + name)
            self.emit({"event": "bp", "name": name, "addr": hex(address),
                       "locations": bp.GetNumLocations()})
        return True

    def on_post_getinfo(self, frame):
        process = frame.GetThread().GetProcess()
        sp = frame.FindRegister("sp").GetValueAsUnsigned()
        self.calls += 1
        self.emit({
            "event": "getinfo_ret", "call": self.calls,
            "ret": frame.FindRegister("x19").GetValueAsUnsigned(),
            "tids": _vec_i32(process, sp + 0x248),
            "v2": _vec_i32(process, sp + 0x230),
            "words": _words_list(process, sp + 0x218),
            "cand": self.dump_fst(process,
                                  frame.FindRegister("x23")
                                  .GetValueAsUnsigned()),
        })
        return False

    def on_post_bits(self, frame):
        process = frame.GetThread().GetProcess()
        sp = frame.FindRegister("sp").GetValueAsUnsigned()
        self.emit({
            "event": "bits", "call": self.calls,
            "bits": _bits_raw(process, sp + 0x128),
            "words_vec": _words_vector(process, sp + 0x140),
            "tids": _vec_i32(process, sp + 0x248),
            "total": _i32(process, sp + 0x14),
        })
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


_hit_post_getinfo = _dispatch("on_post_getinfo")
_hit_post_bits = _dispatch("on_post_bits")


def realign3(debugger, command, result, internal_dict):
    import shlex
    args = shlex.split(command)
    options = {
        "out_path": "/tmp/realign3.jsonl",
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
        "command script add -f RealignTrace3.realign3 realign3"
    )
