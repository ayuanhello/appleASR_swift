"""Probe118: dump the decoder's [0x118] olabel table and token flag fields.

Breaks once at the closure filter (0x3F0174) and once at the closure pop
(0x3F00C8): reads [decoder+0x118], follows to the libc++ hash table,
walks its nodes printing the integer keys, and samples a few popped tokens'
[+0x0..8] / [+0x8] words.  Also reads [decoder+0xd0], [decoder+0x127].

Usage:
    command script import <abs>/Probe118.py
    probe118 --out <abs>/out.jsonl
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
    def __init__(self, debugger, out_path):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.filter_done = False
        self.pops = 0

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
        address = base_load + (0x3F0174 - base_file)
        handle = target.BreakpointCreateByAddress(address)
        handle.SetScriptCallbackFunction("Probe118._filter")
        address2 = base_load + (0x3F00C8 - base_file)
        handle2 = target.BreakpointCreateByAddress(address2)
        handle2.SetScriptCallbackFunction("Probe118._pop")
        handle2.SetEnabled(False)
        self.pop_bp = handle2
        self.filter_bp = handle
        self.emit({"event": "start", "base": base_load})
        process = target.GetProcess()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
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
            if self.filter_done and self.pops >= 40:
                break
        self.emit({"event": "done"})
        self.out.close()

    def dump_table(self, process, decoder):
        error = lldb.SBError()
        wrapper = _u(process, decoder + 0x118, 8)
        if not wrapper:
            self.emit({"event": "table", "wrapper": None})
            return
        raw = process.ReadMemory(wrapper, 0x60, error)
        if raw is None:
            self.emit({"event": "table", "wrapper": wrapper, "read": None})
            return
        table_obj = wrapper + 0x40
        buckets_ptr = struct.unpack(
            "<Q", process.ReadMemory(table_obj, 8, error) or b"\0" * 8)[0]
        bucket_count = struct.unpack(
            "<Q", process.ReadMemory(table_obj + 8, 8, error)
            or b"\0" * 8)[0]
        first_node = struct.unpack(
            "<Q", process.ReadMemory(table_obj + 0x10, 8, error)
            or b"\0" * 8)[0]
        size = struct.unpack(
            "<Q", process.ReadMemory(table_obj + 0x18, 8, error)
            or b"\0" * 8)[0]
        keys = []
        node = first_node
        seen = 0
        while node and seen < 4096:
            data = process.ReadMemory(node, 24, error)
            if data is None:
                break
            key = struct.unpack("<i", data[16:20])[0]
            keys.append(key)
            node = struct.unpack("<Q", data[0:8])[0]
            seen += 1
        self.emit({
            "event": "table",
            "wrapper": wrapper,
            "bucket_count": bucket_count,
            "buckets_ptr": buckets_ptr,
            "size": size,
            "keys": keys[:512],
            "key_count": len(keys),
        })

    def filter_hit(self, frame):
        process = frame.GetThread().GetProcess()
        decoder = frame.FindRegister("x20").GetValueAsUnsigned()
        error = lldb.SBError()
        d0 = struct.unpack(
            "<f", process.ReadMemory(decoder + 0xd0, 4, error) or b"\0" * 4)[0]
        b127 = struct.unpack(
            "<B", process.ReadMemory(decoder + 0x127, 1, error)
            or b"\0")[0]
        self.emit({
            "event": "filter_hit",
            "decoder": decoder,
            "d0_mult": d0,
            "b127": b127,
            "olabel": frame.FindRegister("x26").GetValueAsUnsigned() & 0xFFFFFFFF,
        })
        if not self.filter_done:
            self.dump_table(process, decoder)
            self.filter_done = True
            # one-shot: stop the hot filter breakpoint, arm the pop probe
            if getattr(self, "filter_bp", None) is not None:
                self.filter_bp.SetEnabled(False)
            if getattr(self, "pop_bp", None) is not None:
                self.pop_bp.SetEnabled(True)

    def pop_hit(self, frame):
        if self.filter_done is False:
            return False
        self.pops += 1
        if self.pops > 40:
            return False
        process = frame.GetThread().GetProcess()
        error = lldb.SBError()
        decoder = frame.FindRegister("x20").GetValueAsUnsigned()
        vector_end = frame.FindRegister("x8").GetValueAsUnsigned()
        data = process.ReadMemory(vector_end - 16, 16, error)
        if data is None:
            return False
        key, idx = struct.unpack("<QI", data[:12])
        heap = struct.unpack(
            "<Q", process.ReadMemory(decoder + 0x148, 8, error)
            or b"\0" * 8)[0]
        tok = heap + idx * 32
        raw = process.ReadMemory(tok, 32, error)
        if raw is None:
            return False
        word0 = struct.unpack("<Q", raw[0:8])[0]
        w8 = struct.unpack("<I", raw[8:12])[0]
        cost = struct.unpack("<f", raw[12:16])[0]
        self.emit({
            "event": "tok",
            "pop": self.pops,
            "key": key,
            "word0": word0,
            "bit32": (word0 >> 32) & 1,
            "bit0": word0 & 1,
            "ilabel": (word0 >> 1) & 0x7FFFFFFF,
            "olabel": word0 >> 33,
            "w8": w8,
            "flags": w8 & 0x3F,
            "cost": cost,
        })
        return False


def _filter(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.filter_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _pop(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.pop_hit(frame)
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
    _TRACER = Tracer(debugger, parsed.get("--out") or "/tmp/probe118.jsonl")
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f Probe118._make probe118")
