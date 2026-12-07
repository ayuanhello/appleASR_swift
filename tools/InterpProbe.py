"""InterpProbe: dump the runtime's InterpolateDeterministicOnDemandFst.

Two breakpoints:
  0x18bc4c  ctor — dump the (shared_ptr<FST>, float) component pairs,
            the WeightType enum and the bool flag.
  0x18c940  GetInterpolatedWeight — dump [this+0x20] weightType, the
            component λ's ([this+8] array, stride 24, float at +16) and
            the incoming per-component weight vector.

Usage:
    command script import <abs>/InterpProbe.py
    interpprobe --out <abs>/out.jsonl --max-seconds 30 [--mix-limit N]
"""
import json
import struct
import time

import lldb

_TRACER = None


class Tracer:
    def __init__(self, debugger, out_path, max_seconds, mix_limit):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds
        self.mix_limit = mix_limit
        self.mix_dumps = 0
        self.ctor_seen = {}

    def emit(self, record):
        self.out.write(json.dumps(record) + "\n")

    def read(self, process, address, size):
        error = lldb.SBError()
        data = process.ReadMemory(address, size, error)
        if not error.Success() or data is None:
            return None
        return data

    def dump_pairs(self, process, begin, end):
        pairs = []
        count = (end - begin) // 24
        for index in range(min(count, 16)):
            blob = self.read(process, begin + index * 24, 24)
            if blob is None:
                break
            ptr, control, weight = struct.unpack("<QQf", blob[:20])
            vtable = 0
            name = None
            if ptr:
                head = self.read(process, ptr, 8)
                if head:
                    vtable = struct.unpack("<Q", head)[0]
                    name = self.symbolize(vtable)
            pairs.append({
                "fst": ptr, "vtable": vtable, "name": name,
                "lambda": weight,
            })
        return pairs, count

    def symbolize(self, address):
        target = self.debugger.GetSelectedTarget()
        if not address:
            return None
        symbol = target.ResolveLoadAddress(address).GetSymbol()
        name = symbol.GetName() if symbol else None
        if name and len(name) > 120:
            name = name[:117] + "..."
        return name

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
        ctor = target.BreakpointCreateByAddress(base_load + (0x18bc4c - base_file))
        ctor.SetScriptCallbackFunction("InterpProbe._ctor")
        mix = target.BreakpointCreateByAddress(base_load + (0x18c940 - base_file))
        mix.SetScriptCallbackFunction("InterpProbe._mix")
        self.emit({"event": "start", "base": base_load})
        process = target.GetProcess()
        while True:
            try:
                process.Continue()
            except Exception:
                break
            if time.monotonic() > self.deadline:
                break
            try:
                if not process.IsValid() or process.GetState() in (
                        lldb.eStateExited, lldb.eStateInvalid):
                    break
            except Exception:
                break
        self.emit({"event": "done", "ctor": len(self.ctor_seen),
                   "mix": self.mix_dumps})
        self.out.close()

    def ctor_hit(self, frame):
        process = frame.GetThread().GetProcess()
        this = frame.FindRegister("x0").GetValueAsUnsigned()
        pairs_ptr = frame.FindRegister("x1").GetValueAsUnsigned()
        weight_type = frame.FindRegister("x2").GetValueAsUnsigned()
        flag = frame.FindRegister("x3").GetValueAsUnsigned()
        key = (this, pairs_ptr)
        if key in self.ctor_seen:
            self.ctor_seen[key] += 1
            return
        self.ctor_seen[key] = 1
        begin = end = 0
        blob = self.read(process, pairs_ptr, 16)
        if blob:
            begin, end = struct.unpack("<QQ", blob)
        pairs, count = self.dump_pairs(process, begin, end) if begin else ([], 0)
        self.emit({
            "event": "ctor", "this": this, "weight_type": weight_type,
            "flag": flag, "pair_count": count, "pairs": pairs,
        })

    def mix_hit(self, frame):
        if self.mix_dumps >= self.mix_limit:
            return
        process = frame.GetThread().GetProcess()
        this = frame.FindRegister("x0").GetValueAsUnsigned()
        vector = frame.FindRegister("x1").GetValueAsUnsigned()
        record = {"event": "mix", "this": this}
        head = self.read(process, this, 0x28)
        if head:
            record["weight_type"] = struct.unpack("<I", head[0x20:0x24])[0]
            begin, end = struct.unpack("<QQ", head[8:0x18])
            record["pair_ptr"] = begin
            record["pair_count"] = (end - begin) // 24
            lambdas = []
            names = []
            for index in range(min(record["pair_count"], 16)):
                blob = self.read(process, begin + index * 24, 24)
                if not blob:
                    break
                ptr, control, weight = struct.unpack("<QQf", blob[:20])
                lambdas.append(weight)
                if ptr:
                    vhead = self.read(process, ptr, 8)
                    if vhead:
                        names.append(self.symbolize(
                            struct.unpack("<Q", vhead)[0]))
            record["lambdas"] = lambdas
            record["names"] = names
        blob = self.read(process, vector, 16)
        if blob:
            vbegin, vend = struct.unpack("<QQ", blob)
            count = (vend - vbegin) // 4
            weights = []
            if vbegin and count <= 16:
                data = self.read(process, vbegin, count * 4)
                if data:
                    weights = list(struct.unpack("<%df" % count, data))
            record["weights"] = weights
            record["weight_count"] = count
        self.mix_dumps += 1
        self.emit(record)


def _ctor(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.ctor_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _mix(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.mix_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _make(debugger, command, exe_ctx, result):
    global _TRACER
    parsed = {}
    chunks = command.split()
    index = 0
    while index < len(chunks):
        if chunks[index].startswith("--"):
            key = chunks[index]
            index += 1
            if index < len(chunks) and not chunks[index].startswith("--"):
                parsed[key] = chunks[index]
                index += 1
        else:
            index += 1
    _TRACER = Tracer(
        debugger,
        parsed.get("--out") or "/tmp/interp.jsonl",
        float(parsed.get("--max-seconds") or "30"),
        int(parsed.get("--mix-limit") or "400"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f InterpProbe._make interpprobe")
