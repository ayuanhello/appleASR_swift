"""RnnBiasProbe: minimal RecurrentNeuralDeterministicFst field reader.

Single regex breakpoint on RecurrentNeuralDeterministicFst::GetArc.  On
each hit reads the `this` object's header ([this+0x0 .. this+0x60]) once
per distinct `this` pointer and continues.  Purpose: pin the exact fp32
value of the OOV bias [this+0x20] per locale (zh captured 12.068968772888184
= ln(174376); en candidate ln(642402) — NOTES §7.2).

Usage:
    command script import <abs>/RnnBiasProbe.py
    rnnbias --out <abs>/out.jsonl --max-seconds 30
"""
import json
import struct
import time

import lldb

_TRACER = None


class Tracer:
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds
        self.seen_this = {}
        self.hits = 0

    def emit(self, record):
        self.out.write(json.dumps(record) + "\n")

    def run(self):
        target = self.debugger.GetSelectedTarget()
        bp = target.BreakpointCreateByRegex(
            "RecurrentNeuralDeterministicFst.*GetArc")
        bp.SetScriptCallbackFunction("RnnBiasProbe._hit")
        self.emit({"event": "start", "locations": bp.GetNumLocations()})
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
        self.emit({"event": "done", "hits": self.hits})
        self.out.close()

    def hit(self, frame):
        process = frame.GetThread().GetProcess()
        self.hits += 1
        try:
            this = frame.FindRegister("x0").GetValueAsUnsigned()
            if this in self.seen_this:
                self.seen_this[this] += 1
                return
            self.seen_this[this] = 1
            error = lldb.SBError()
            data = process.ReadMemory(this, 0x60, error)
            if data is None:
                self.emit({"event": "error", "message": str(error)})
                return
            words = struct.unpack("<24I", data)
            floats = struct.unpack("<24f", data)
            self.emit({
                "event": "rnn_this",
                "this": this,
                "frame_fields": {
                    "w18": words[6], "w1c": words[7],
                    "w20": words[8], "w24": words[9],
                },
                "f18": floats[6], "f1c": floats[7],
                "f20": floats[8], "f24": floats[9],
                "hex": data.hex(),
            })
        except Exception as error:
            self.emit({"event": "error", "message": str(error)})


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
        parsed.get("--out") or "/tmp/rnnbias.jsonl",
        float(parsed.get("--max-seconds") or "30"),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f RnnBiasProbe._make rnnbias")
