"""Scripted lldb tracer for the iOS Simulator's embedded speech decoder.

Attach to the simulator's `localspeechrecognition` XPC service, set breakpoints
on the real Kaldi/Quasar decoder symbols, and log a JSONL checkpoint stream of
every entry point (with register arguments and, for constructors, raw config
memory). Return False from the callback so the process auto-continues and the
simulator is never left stopped.

Usage from a shell (see tools/sim_decoder_trace.sh):

    xcrun lldb -b -p <pid> -s commands.lldb

with commands.lldb containing:

    command script import /abs/path/SimulatorDecoderTrace.py
    sctrace --out /abs/out.jsonl --probe "<probe command>" --max-seconds 20
"""

import base64
import json
import os
import shlex
import struct
import subprocess
import threading
import time

import lldb

_DEBUGGER = None
_TRACER = None


class Tracer:
    def __init__(self, debugger, out_path, probe, probe_log, max_seconds,
                 max_events, dump_config, dump_ll, deep, frame_stride,
                 lm_only, getarc_limit, lm_oracle, ll_oracle, decodable_out,
                 decodable_frames, compose_trace, compose_all, rnn_only,
                 rnn_all, label_filter, lean, fbank_out, window_out):
        self.debugger = debugger
        self.out_path = out_path
        self.probe = probe
        self.probe_log = probe_log
        self.lm_oracle = lm_oracle
        self.ll_oracle = ll_oracle
        self.compose_trace = compose_trace
        self.compose_all = compose_all
        self.rnn_only = rnn_only
        self.rnn_all = rnn_all
        self.label_filter = label_filter
        self.lean = lean
        self.fbank_out = fbank_out
        self.fbank_file = (
            open(fbank_out, "w", buffering=1) if fbank_out else None
        )
        self.fbank_hits = 0
        self.fbank_limit = 40
        self.window_out = window_out
        self.window_file = (
            open(window_out, "w", buffering=1) if window_out else None
        )
        self.window_hits = 0
        self.window_limit = 6
        self.dither_hits = 0
        self.dither_limit = 12
        self.rand_hits = 0
        self.rand_limit = 8
        self.bnns_hits = 0
        self.bnns_limit = int(os.environ.get("APPLE_TRACE_BNNS", "8"))
        self.fbank_diag = 0
        self.wave_diag = 0
        self.decodable_out = decodable_out
        self.decodable_frames = decodable_frames
        self.dec_out = (
            open(decodable_out, "w", buffering=1) if decodable_out else None
        )
        self.ll_frame_counts = {}
        self.dec_frame_dumps = 0
        self.dec_map_dumped = False
        self.ll_out = (
            open(ll_oracle, "w", buffering=1) if ll_oracle else None
        )
        self.oracle_out = (
            open(lm_oracle, "w", buffering=1) if lm_oracle else None
        )
        self.deadline = time.monotonic() + max_seconds
        self.max_events = max_events
        self.dump_config = dump_config
        self.dump_ll = dump_ll
        self.deep = deep
        self.frame_stride = max(1, frame_stride)
        self.lm_only = lm_only
        self.getarc_limit = getarc_limit
        self.getarc_hits = 0
        self.disabled_lm = False
        self.pending: dict[int, dict] = {}
        self.return_bps: dict[int, int] = {}
        self.interp_hits = 0
        self.disabled_interp = False
        self.field_dumps = 0
        self.getarcs_hits = 0
        self.getarcs_limit = int(
            os.environ.get("APPLE_TRACE_GETARCS_LIMIT", "60")
        )
        self.events = 0
        self.started = False
        self.finished = False
        self.proc = None
        self.out = open(out_path, "a", buffering=1)
        self.lock = threading.Lock()
        self.counts = {}

    # ---- logging -------------------------------------------------------
    def emit(self, event):
        with self.lock:
            self.out.write(json.dumps(event, ensure_ascii=False) + "\n")
            self.events += 1
            name = event.get("event", "?")
            self.counts[name] = self.counts.get(name, 0) + 1

    def read_hex(self, process, addr, size):
        if not addr:
            return None
        err = lldb.SBError()
        data = process.ReadMemory(addr, size, err)
        if not err.Success() or not data:
            return None
        return base64.b64encode(data).decode("ascii")

    def registers(self, frame):
        regs = {}
        for name in ("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x30"):
            reg = frame.FindRegister(name)
            if reg.IsValid():
                regs[name] = reg.GetValueAsUnsigned()
        # d0-d3 as raw bit patterns; decode offline when the ABI is known.
        for name in ("d0", "d1", "d2", "d3"):
            try:
                reg = frame.FindRegister(name)
                if not reg.IsValid():
                    continue
                data = reg.GetData()
                if not data.IsValid():
                    continue
                err = lldb.SBError()
                regs[name] = data.GetUnsignedInt32(err, 0)
            except Exception:
                pass
        return regs

    def function_name(self, frame):
        function = frame.GetFunction()
        if function.IsValid():
            name = function.GetDisplayName()
            if name:
                return name
        symbol = frame.GetSymbol()
        if symbol.IsValid():
            return symbol.GetName()
        return frame.GetFunctionName() or "<unknown>"

    def on_hit(self, frame, bp_loc, internal_dict):
        try:
            self.handle_hit(frame, bp_loc)
        except Exception as exc:  # never break the guest because of the tracer
            self.emit({"event": "tracer_error", "error": repr(exc)})
        if self.finished:
            return True
        if time.monotonic() > self.deadline:
            self.stop("deadline")
            return True
        if self.events >= self.max_events:
            self.stop("max_events")
            return True
        return False

    def handle_hit(self, frame, bp_loc):
        process = frame.GetThread().GetProcess()
        name = self.function_name(frame)
        compose_pc = self.__dict__.get("compose_pc")
        if compose_pc is None and not self.__dict__.get("compose_pc_tried"):
            # Resolve lazily: the EAR framework module is loaded after the
            # breakpoints are installed.
            target = self.debugger.GetSelectedTarget()
            try:
                for index in range(target.GetNumModules()):
                    module = target.GetModuleAtIndex(index)
                    if "EmbeddedAcousticRecognition" not in (
                            module.GetFileSpec().GetFilename() or ""):
                        continue
                    header = module.GetObjectFileHeaderAddress()
                    base_file = header.GetFileAddress()
                    base_load = header.GetLoadAddress(target)
                    if base_load != lldb.LLDB_INVALID_ADDRESS:
                        self.compose_pc = base_load + (0x3EE764 - base_file)
                    break
            except Exception:
                pass
            self.compose_pc_tried = True
            compose_pc = self.__dict__.get("compose_pc")
            self.emit({"event": "compose_pc",
                       "value": hex(compose_pc) if compose_pc else None})
        rescore_pc = self.__dict__.get("rescore_pc")
        if is_outer_hit(self, frame):
            pass
        if rescore_pc and frame.GetPC() == rescore_pc:
            # ICF-folded name; the instruction address identifies
            # kaldi::quasar::RescoreLatticeWithLanguageModels.
            name = ("kaldi32RescoreLatticeWithLanguageModels(" + name + ")")
        if compose_pc and frame.GetPC() == compose_pc:
            # The symbolicated name at this address is unreliable (ICF
            # folding), but the instruction address is exact: this is
            # fst::ComposeDeterministicOnDemandFst::GetArc.
            name = ("fst::ComposeDeterministicOnDemandFst::GetArc("
                    + name + ")")
            # Dump the composition scales once: the disassembly
            # (0x3EE818-0x3EE874) weights the two components as
            #   out = arc1.weight * [this+0x70] + arc2.weight * [this+0x74]
            # so those two floats are the exact Gneg/RNN mixture used by the
            # runtime.
            if not self.__dict__.get("_compose_scales_done"):
                self._compose_scales_done = True
                compose_this = self.registers(frame).get("x0") or 0
                if compose_this:
                    head = self.read_hex(process, compose_this, 0x20)
                    tail = self.read_hex(process, compose_this + 0x60, 0x20)
                    record = {"event": "compose_scales",
                              "this": hex(compose_this)}
                    if head:
                        raw = base64.b64decode(head)
                        ptrs = struct.unpack("<4Q", raw)
                        record["comp1_ptr"] = hex(ptrs[1])
                        record["comp2_ptr"] = hex(ptrs[3])
                    if tail:
                        raw = base64.b64decode(tail)
                        values = struct.unpack("<8f", raw)
                        record["counter_68"] = values[2]
                        record["scale1_70"] = values[4]
                        record["scale2_74"] = values[5]
                    self.emit(record)
            # APPLE_COMPOSE_LABEL=<id>: capture the composed GetArc returns
            # (state, ok, arc weight/nextstate) for one label, e.g. 835
            # (/一\digit_B/) to measure the runtime's per-piece LM cost.
            want = self.__dict__.get("_compose_label")
            if want is None:
                import os
                raw = os.environ.get("APPLE_COMPOSE_LABEL", "")
                want = int(raw) if raw.isdigit() else -1
                self._compose_label = want
            if want >= 0:
                regs_now = self.registers(frame)
                label_now = regs_now.get("x2") or 0
                # Read the callee-written arc buffer from the previous
                # compose query before it is overwritten: the runtime reuses
                # the caller's stack slot, so the struct at x3 now holds the
                # result of the call that just returned.
                prev = self.__dict__.get("_compose_prev")
                if prev is not None:
                    blob = self.read_hex(process, prev["arc_ptr"], 16)
                    if blob:
                        raw = base64.b64decode(blob)
                        ilabel, olabel = struct.unpack("<ii", raw[0:8])
                        weight, = struct.unpack("<f", raw[8:12])
                        nextstate, = struct.unpack("<i", raw[12:16])
                        self.emit({
                            "event": "compose_ret",
                            "state": prev["state"],
                            "label": prev["label"],
                            "arc": {
                                "ilabel": ilabel,
                                "olabel": olabel,
                                "weight": weight,
                                "nextstate": nextstate,
                            },
                        })
                self._compose_prev = None
                if label_now == want:
                    self._compose_prev = {
                        "state": regs_now.get("x1"),
                        "label": label_now,
                        "arc_ptr": regs_now.get("x3"),
                    }
        regs = self.registers(frame)
        event = {
            "event": "hit",
            "t": round(time.monotonic() - self.t0, 6),
            "thread": frame.GetThread().GetIndexID(),
            "func": name,
            "pc": hex(frame.GetPC()),
            "regs": regs,
        }
        lower = name.lower()
        if "processemitting" in lower:
            event["event"] = "frame"
            event["frame_index"] = regs.get("x2")
            if self.dec_out is not None:
                self.dump_decodable(process, regs.get("x1") or 0, None)
        if any(key in lower for key in (
                "prunetokensforframe", "pruneactivetokens",
                "pruneforwardlinks", "processnonemitting",
                "compacttokensandlinks", "getraw_lattice",
                "getrawlattice", "findbestweightforeachlmstate")):
            event["event"] = "decoder_step"
        if "runSyncUtterance".lower() in lower:
            event["event"] = "utterance"
            self.rand_hits = 0
            target_mod = self.debugger.GetSelectedTarget()
            bp_id = self.__dict__.get("_rand_bp_id")
            if bp_id:
                bp = target_mod.FindBreakpointByID(bp_id)
                if bp and bp.IsValid():
                    bp.SetEnabled(True)
            for rlr in self.__dict__.get("_rand_lrs", set()):
                rb = target_mod.FindBreakpointByID(
                    self.return_bps.get(rlr, -1))
                if rb and rb.IsValid():
                    rb.SetEnabled(True)
        if "registerparams" in lower:
            event["event"] = "register_params"
        if ("finishdecoding" in lower or "cleanupafterdecoding" in lower
                or "latticegenerationrun" in lower
                or "doeverythingwithrawlattice" in lower
                or "endtheutterance" in lower):
            event["event"] = "stage"
        if self.dump_config and self.is_ctor(name):
            self.dump_memory(process, event, regs, "config")
        if (self.dump_config and "processemitting" in lower
                and self.field_dumps < 2):
            blob = self.read_hex(
                process, (regs.get("x0") or 0) + 0xC0, 0x140
            )
            if blob:
                event["decoder_fields"] = {
                    "addr": hex((regs.get("x0") or 0) + 0xC0),
                    "hex": blob,
                }
                self.field_dumps += 1
        if self.dump_config and any(key in lower for key in (
                "finishinit", "decoderobjectsetup", "setupdecoding",
                "registerparams")):
            blob = self.read_hex(process, regs.get("x0"), 2048)
            if blob:
                event["config_probe"] = {
                    "func": name,
                    "addr": hex(regs.get("x0")),
                    "hex2048": blob,
                }
        if self.dump_ll and "loglikelihood" in lower:
            event["event"] = "loglikelihood"
        if ("composedeterministicondemandfst" in lower
                and "getarc(" in lower and "getarcs(" not in lower):
            event["event"] = "compose_query"
            event["lm_state"] = regs.get("x1")
            event["label"] = regs.get("x2")
            this = regs.get("x0") or 0
            if this:
                blob = self.read_hex(process, this + 0x70, 16)
                if blob:
                    event["scales"] = list(struct.unpack(
                        "<4f", base64.b64decode(blob)))
                # Compose state table: [this+0x50] holds a vector of packed
                # (a_state | b_state<<32) pairs indexed by the compose id
                # (disassembly: ldr x8,[this+0x50]; ldr x24,[x8,w1,#3]).
                state_id = regs.get("x1") or 0
                table = self.read_u64(process, this + 0x50)
                if table and table < 0x0000800000000000 and state_id >= 0:
                    packed = self.read_u64(process, table + state_id * 8)
                    if packed is not None:
                        event["compose_a"] = packed & 0xFFFFFFFF
                        event["compose_b"] = packed >> 32
                        fst2 = self.read_u64(process, this + 0x18)
                        inner = (self.read_u64(process, fst2 + 8)
                                 if fst2 else 0)
                        if inner:
                            ctx = self.read_rnn_context(
                                process, inner, event["compose_b"])
                            if ctx is not None:
                                event["fst2_ctx"] = ctx
            self.arm_lm_return(frame, name, regs)
        elif "getarc(" in lower and "getarcs(" not in lower:
            event["event"] = "lm_getarc"
            # Lazy return capture: the previous call's out-arc is still on its
            # frame; reading it here pairs (state,label,arc) exactly and avoids
            # the LR-collision mislabelling of return breakpoints.
            last = self.__dict__.get("last_out")
            if last is not None:
                out_ptr = last[3]
                if out_ptr and out_ptr < 0x0000800000000000:
                    blob = self.read_hex(process, out_ptr, 16)
                    if blob:
                        data = base64.b64decode(blob)
                        ilabel, olabel, weight, nextstate = struct.unpack(
                            "<iiIi", data)
                        extra = {}
                        if ("ecurrent" in (last[0] or "")
                                and last[4] and olabel == last[2]):
                            ctx = self.read_rnn_context(
                                process, last[4], nextstate)
                            if ctx is not None:
                                extra["next_ctx"] = ctx
                        self.emit({
                            "event": "arc_lazy",
                            "func": last[0],
                            "state": last[1],
                            "label": last[2],
                            "ilabel": ilabel,
                            "olabel": olabel,
                            "weight": weight,
                            "nextstate": nextstate,
                            "next_ctx": extra.get("next_ctx"),
                        })
                        self.last_out = (
                            name, regs.get("x1"), regs.get("x2"),
                            regs.get("x3"), regs.get("x0"))
            else:
                self.last_out = (
                    name, regs.get("x1"), regs.get("x2"), regs.get("x3"),
                    regs.get("x0"))
            self.getarc_hits += 1
            if "recurrentneural" in lower:
                rn_this = regs.get("x0") or 0
                event["rn_context"] = self.read_rnn_context(
                    process, rn_this, regs.get("x1") or 0
                )
                if rn_this:
                    begin = self.read_u64(process, rn_this + 0x50)
                    end = self.read_u64(process, rn_this + 0x58)
                    if begin and end and end > begin:
                        states = (end - begin) // 24
                        if states > self.__dict__.get("rn_max_states", 0):
                            self.rn_max_states = states
                            event["rn_states"] = states
                    for probe in (4018, 5351):
                        ctx = self.read_rnn_context(process, rn_this, probe)
                        if ctx is not None:
                            event["rn_probe_%d" % probe] = ctx
                if not self.__dict__.get("rn_set_dumped"):
                    self.rn_set_dumped = True
                    this = regs.get("x0") or 0
                    if this:
                        count = self.read_u64(process, this + 0xA8)
                        buckets = self.read_u64(process, this + 0xA0)
                        values = []
                        if (count and count < 8192 and buckets
                                and buckets < 0x0000800000000000):
                            pointers = self.read_array(
                                process, buckets, count, "Q")
                            for head in pointers or []:
                                node = head
                                guard = 0
                                while (node and node < 0x0000800000000000
                                       and guard < 256):
                                    guard += 1
                                    values.append(
                                        self.read_u64(process, node + 0x10))
                                    node = self.read_u64(process, node)
                        event["rn_reject_set"] = sorted(
                            v for v in values if v is not None)
                        for map_name, off in (("rn_map78", 0x78),
                                              ("rn_map118", 0x118)):
                            mcount = self.read_u64(process, this + off + 8)
                            mbuckets = self.read_u64(process, this + off)
                            keys = set()
                            if (mcount and mcount < 8192 and mbuckets
                                    and mbuckets < 0x0000800000000000):
                                pointers = self.read_array(
                                    process, mbuckets, mcount, "Q")
                                for head in pointers or []:
                                    node = head
                                    guard = 0
                                    while (node
                                           and node < 0x0000800000000000
                                           and guard < 256):
                                        guard += 1
                                        key = self.read_u32(process,
                                                            node + 0x10)
                                        if key is not None:
                                            keys.add(key)
                                        node = self.read_u64(process, node)
                            event[map_name] = sorted(keys)[:2048]
            self.arm_lm_return(frame, name, regs)
            if (not self.compose_trace
                and self.getarc_hits > self.getarc_limit
                and not self.disabled_lm):
                bp = bp_loc.GetBreakpoint()
                bp.SetEnabled(False)
                self.disabled_lm = True
                event["disabled"] = True
        elif "interpolatedeterministicondemandfst" in lower:
            tail = name.rsplit("::", 1)[-1]
            if tail.startswith("InterpolateDeterministicOnDemandFst("):
                event["event"] = "interp_ctor"
                event["weight_type"] = regs.get("x2")
                event["flag"] = regs.get("x3")
                event["weights"] = self.read_weight_pairs(
                    process, regs.get("x1")
                )
        elif "getinterpolatedweight" in lower:
            event["event"] = "lm_interp"
            event["weight_type"] = self.read_u32(
                process, (regs.get("x0") or 0) + 0x20
            )
            event["inputs"] = self.read_floats(process, regs.get("x1"))
            self.arm_lm_return(frame, name, regs)
            self.interp_hits += 1
            if self.interp_hits > self.getarc_limit and not self.disabled_interp:
                bp_loc.GetBreakpoint().SetEnabled(False)
                self.disabled_interp = True
        elif "getarcs(" in lower:
            event["event"] = "getarcs_entry"
            if self.getarcs_hits < self.getarcs_limit:
                self.arm_lm_return(frame, name, regs)
        elif (self.window_file is not None
                and "::dither(" in lower):
            event["event"] = "dither_entry"
            self.capture_dither(process, frame, regs, event)
        elif "melbanks::compute" in lower:
            event["event"] = "melbanks"
            if not self.__dict__.get("mel_object_dumped"):
                self.mel_object_dumped = True
                this = regs.get("x0") or 0
                if this:
                    event["object"] = self.read_hex(process, this, 512)
                    raw = base64.b64decode(event["object"])
                    words = struct.unpack("<64Q", raw)
                    for i in range(60):
                        begin, end = words[i], words[i + 1]
                        if 0 < begin < end < 0x0000800000000000 \
                                and (end - begin) % 80 == 0 \
                                and (end - begin) // 80 in (16, 20, 24, 32):
                            blob = self.read_hex(process, begin,
                                                 (end - begin))
                            if blob:
                                event["bins_vector"] = blob
                                event["pair_stride"] = (end - begin) // 80
                                stride = (end - begin) // 80
                                rawb = base64.b64decode(blob)
                                sampled = {}
                                for k in (0, 1, 2, 5, 20, 40, 60, 79):
                                    off = struct.unpack_from(
                                        "<i", rawb, k * stride)[0]
                                    ptr = struct.unpack_from(
                                        "<Q", rawb, k * stride + 8)[0]
                                    packed = struct.unpack_from(
                                        "<Q", rawb, k * stride + 16)[0]
                                    dim = packed & 0xFFFFFFFF
                                    if ptr and 0 < dim < 4096:
                                        data = self.read_hex(
                                            process, ptr, dim * 4)
                                        if data:
                                            sampled[str(k)] = {
                                                "offset": off,
                                                "dim": dim,
                                                "weights": data,
                                            }
                                event["weights"] = sampled
                                break
            if self.__dict__.get("mel_hits", 0) < 80:
                self.mel_hits = self.__dict__.get("mel_hits", 0) + 1
                ptr = regs.get("x1") or 0
                if ptr:
                    header = self.read_hex(process, ptr, 16)
                    if header:
                        raw = base64.b64decode(header)
                        data_ptr, dim = struct.unpack_from("<Qi", raw, 0)
                        if data_ptr and 0 < dim < 4096:
                            event["power"] = self.read_hex(process, data_ptr,
                                                          dim * 4)
                            event["dim"] = dim
        elif "bnnsgraphcontextmake" in lower:
            event["event"] = "context_make"
        elif "setdynamicshapes" in lower:
            event["event"] = "dyn_shapes"
        elif "bnnsgraphcompile" in lower:
            event["event"] = "bnns_compile"
            if "fromfile" in lower:
                pointer = regs.get("x0") or 0
                if pointer:
                    string = self.read_cstring(process, pointer)
                    event["file"] = string
        elif "bnnsgraphcontextexecute" in lower:
            event["event"] = "bnns_execute"
            module = frame.GetModule()
            if module.IsValid():
                event["module"] = module.GetFileSpec().GetFilename()
            self.capture_bnns(process, frame, regs, event)
        elif (self.window_file is not None
                and "::rand(" in lower):
            event["event"] = "rand_entry"
            lr = regs.get("x30") or 0
            if self.rand_hits < self.rand_limit:
                self.arm_lm_return(frame, name, regs)
                self.rand_hits += 1
                self._rand_lrs = self.__dict__.get("_rand_lrs", set()) | {lr}
                if self.rand_hits >= self.rand_limit:
                    bp = bp_loc.GetBreakpoint()
                    self._rand_bp_id = bp.GetID()
                    bp.SetEnabled(False)
                    for rlr in self._rand_lrs:
                        rb = self.debugger.GetSelectedTarget(
                        ).FindBreakpointByID(self.return_bps.get(rlr, -1))
                        if rb and rb.IsValid():
                            rb.SetEnabled(False)
        elif (self.window_file is not None
                and "extractwindow" in lower):
            event["event"] = "extractwindow"
            if self.window_hits < self.window_limit:
                self.arm_lm_return(frame, name, regs)
        elif self.fbank_file is not None and "fbank" in lower and "compute(" in lower:
            event["event"] = "fbank_compute"
            if self.fbank_hits < self.fbank_limit:
                self.arm_lm_return(frame, name, regs)
                self.dump_wave(process, regs.get("x1") or 0)
        elif "cacheframe" in lower:
            event["event"] = "cacheframe"
            self.arm_lm_return(frame, name, regs)
        elif "::rescorelatticewithlanguagemodels(" in name.lower():
            event["event"] = "member_entry"
            heads = {}
            for reg in ("x1", "x2", "x3", "x4", "x5", "x6"):
                ptr = regs.get(reg) or 0
                if ptr and ptr < 0x0000800000000000:
                    blob = self.read_hex(process, ptr, 24)
                    if blob:
                        heads[reg] = self.read_array(process, ptr, 6, "Q")
            event["heads"] = heads
            event["s0_bits"] = regs.get("d0")
            self.arm_lm_return(frame, name, regs)
        elif "32RescoreLatticeWithLanguageModels" in name:
            event["event"] = "rescore_entry"
            sp = 0
            try:
                register = frame.FindRegister("sp")
                if register.IsValid():
                    sp = register.GetValueAsUnsigned()
            except Exception:
                pass
            slot_vectors = {}
            if sp:
                slots = self.read_array(process, sp, 26, "Q")
                event["stack"] = slots
                slot_vectors = {}
                for index, value in enumerate(slots or []):
                    if not value or value >= 0x0000800000000000:
                        continue
                    blob = self.read_hex(process, value, 24)
                    if not blob:
                        continue
                    begin, end, cap = struct.unpack(
                        "<QQQ", base64.b64decode(blob))
                    if (begin and begin < 0x0000800000000000
                            and end >= begin and end <= begin + 8192
                            and end > begin):
                        size = end - begin
                        if size % 4 == 0 and size // 4 <= 32:
                            values = self.read_array(
                                process, begin, size // 4, "f")
                            if values is not None:
                                slot_vectors[index] = values
            if sp:
                event["slot_vectors"] = dict(
                    (str(k), v) for k, v in slot_vectors.items())
                vecs = {}
                for reg, value in list(regs.items()):
                    if not isinstance(value, int) or value <= 0x1000:
                        continue
                    if value >= 0x0000800000000000:
                        continue
                    blob = self.read_hex(process, value, 24)
                    if not blob:
                        continue
                    begin, end, cap = struct.unpack(
                        "<QQQ", base64.b64decode(blob))
                    if (begin and begin < 0x0000800000000000
                            and end >= begin and end <= begin + 4096
                            and (end - begin) % 4 == 0 and end > begin):
                        values = self.read_array(
                            process, begin, (end - begin) // 4, "f")
                        if values is not None and len(values) <= 16:
                            vecs[reg] = values
                if vecs:
                    event["vectors"] = vecs
            self.arm_lm_return(frame, name, regs)
        elif "getcutoffhelper" in lower:
            event["event"] = "cutoff"
            head = regs.get("x2") or 0
            elems = []
            addr = head
            guard = 0
            while (addr and addr < 0x0000800000000000
                   and len(elems) < 4096 and guard < 8192):
                guard += 1
                blob = self.read_hex(process, addr, 24)
                if not blob:
                    break
                raw = base64.b64decode(blob)
                key, val, _pad = struct.unpack("<QII", raw[:16])
                nxt = struct.unpack("<Q", raw[16:24])[0]
                elems.append([key, val])
                addr = nxt
            costs = []
            dec = regs.get("x0") or 0
            table = self.read_u64(process, dec + 0x148) if dec else None
            if table and table < 0x0000800000000000:
                for _, val in elems:
                    ptr = table + val * 32
                    costs.append(self.read_float(process, ptr + 0xC))
            event["keys"] = [e[0] for e in elems]
            event["vals"] = [e[1] for e in elems]
            event["costs"] = costs
            event["head"] = hex(head) if head else None
            self.arm_lm_return(frame, name, regs)
        elif "loglikelihood" in lower:
            event["event"] = "loglikelihood"
            if self.dec_out is not None:
                self.capture_decodable(process, regs)
                if self.dec_frame_dumps >= self.decodable_frames:
                    bp_loc.GetBreakpoint().SetEnabled(False)
            elif self.ll_oracle:
                self.arm_lm_return(frame, name, regs)
        elif "::start(" in lower and any(
                key in lower for key in (
                    "backoffdeterministicondemandfst",
                    "recurrentneuraldeterministicfst",
                    "leftcontextdeterministicondemandfst",
                    "composedeterministicondemandfst",
                    "cachedeterministicondemandfst",
                    "interpolatedeterministicondemandfst")):
            event["event"] = "lm_start"
            self.arm_lm_return(frame, name, regs)
        self.emit(event)

    def read_weight_pairs(self, process, vector_ptr, limit=8):
        if not vector_ptr or vector_ptr >= 0x0000800000000000:
            return None
        header = self.read_hex(process, vector_ptr, 24)
        if not header:
            return None
        begin, end, _ = struct.unpack("<QQQ", base64.b64decode(header))
        count = (end - begin) // 24
        if begin == 0 or count <= 0 or count > limit:
            return None
        weights = []
        for index in range(count):
            blob = self.read_hex(process, begin + index * 24 + 0x10, 4)
            if not blob:
                return None
            weights.append(struct.unpack("<f", base64.b64decode(blob))[0])
        return weights

    def dump_wave(self, process, ptr, count=8):
        if not ptr or ptr >= 0x0000800000000000:
            return
        header = self.read_hex(process, ptr, 32)
        if not header:
            return
        raw = base64.b64decode(header)
        if getattr(self, "wave_diag", 0) < 4:
            self.wave_diag = getattr(self, "wave_diag", 0) + 1
            candidates = {}
            for off in range(0, 32, 8):
                q = struct.unpack_from("<Q", raw, off)[0]
                if 0x1_0000_0000 <= q < 0x80_0000_0000:
                    blob = self.read_hex(process, q, 16)
                    if blob:
                        candidates[hex(off)] = {
                            "ptr": hex(q),
                            "floats": [round(x, 3) for x in
                                       struct.unpack("<4f",
                                                     base64.b64decode(blob))],
                        }
            self.emit({"event": "wave_diag", "ptr": hex(ptr),
                       "header": raw.hex(), "candidates": candidates})

    def ear_module(self, target):
        mod = self.__dict__.get("_ear_mod", "unset")
        if mod != "unset":
            return mod
        self._ear_mod = None
        for i in range(target.GetNumModules()):
            try:
                m = target.GetModuleAtIndex(i)
                name = m.GetFileSpec().GetFilename() or ""
            except Exception:
                continue
            if "EmbeddedAcousticRecognition" in name:
                self._ear_mod = m
                break
        return self._ear_mod

    def data_address(self, target, file_addr):
        """Map a __DATA file address to its runtime address.  Split segments
        give __DATA a different slide than __TEXT, so PC arithmetic is not
        enough."""
        mod = self.ear_module(target)
        if mod is None or not mod.IsValid():
            return 0
        for i in range(mod.GetNumSections()):
            try:
                sec = mod.GetSectionAtIndex(i)
                start = sec.GetFileAddress()
                size = sec.GetFileByteSize()
            except Exception:
                continue
            if not size or not (start <= file_addr < start + size):
                continue
            offset = file_addr - start
            try:
                addr = lldb.SBAddress(offset, sec)
                load = addr.GetLoadAddress(target)
                if load not in (0, lldb.LLDB_INVALID_ADDRESS):
                    return load
            except Exception:
                pass
            try:
                addr = lldb.SBAddress()
                addr.SetSectionOffset(sec, offset)
                load = addr.GetLoadAddress(target)
                if load not in (0, lldb.LLDB_INVALID_ADDRESS):
                    return load
            except Exception:
                pass
        return 0

    def capture_bnns(self, process, frame, regs, event):
        """Dump BNNSGraphContextExecute arguments: (ctx, x1, fn, count, args,
        ws_size, ws).  Each bnns_graph_argument_t is
        {void *data_ptr; size_t data_ptr_size;}."""
        if not hasattr(self, "am_calls"):
            self.am_calls = 0
        count = regs.get("x3") or 0
        args = regs.get("x4") or 0
        event["count"] = count
        if count in (26, 2, 3):
            for reg_name in ("x1", "x2"):
                ptr = regs.get(reg_name) or 0
                if ptr and 0x1000 <= ptr < 0x0000800000000000:
                    text = self.read_cstring(process, ptr, 64)
                    if text and all(32 <= ord(c) < 127 for c in text):
                        event[reg_name + "_str"] = text
        if not args or count <= 0 or count > 64:
            return
        header = self.read_hex(process, args, count * 16)
        if not header:
            return
        raw = base64.b64decode(header)
        first_arg_ptr = struct.unpack_from("<Q", raw, 0)[0]
        is_am = count == 26
        if is_am:
            self.am_calls += 1
            event["am_call"] = self.am_calls
        dump_all = is_am
        # QNN functions (msg_context=2 args, msg_output=3 args): log the
        # function selector and argument sizes for the first few calls.
        if (count == 2 or count == 3) and not hasattr(self, "_qnn_seen"):
            self._qnn_seen = {}
        if (count == 2 or count == 3) and self._qnn_seen.get(count, 0) < 200000:
            self._qnn_seen[count] = self._qnn_seen.get(count, 0) + 1
            fnptr = regs.get("x2") or 0
            if fnptr:
                event["function"] = self.read_cstring(process, fnptr)
            if count == 3 and self.__dict__.get("qnn3_seen", 0) < 4000:
                self.qnn3_seen = self.__dict__.get("qnn3_seen", 0) + 1
                prev = self.__dict__.get("last_score")
                if prev:
                    ptr, unit, pen_head = prev
                    if ptr:
                        blob2 = self.read_hex(process, ptr, 4)
                        if blob2:
                            self.emit({
                                "event": "score_lazy",
                                "unit": unit,
                                "pen_head": pen_head,
                                "score": blob2,
                            })
                blobs = []
                for index in range(count):
                    pointer, size = struct.unpack_from("<QQ", raw, index * 16)
                    blobs.append(self.read_hex(process, pointer, size)
                                 if pointer and 0 < size <= 1 << 16 else None)
                event["qnn_args"] = blobs
                # Remember this call's score buffer for the next-entry dump.
                score_ptr_now = struct.unpack_from("<QQ", raw, 0)[0]
                pen_ptr_now = (struct.unpack_from("<QQ", raw, 16)[0]
                               if count > 1 else 0)
                unit_now = None
                if len(blobs) > 2 and blobs[2]:
                    unit_now = struct.unpack("<f",
                                             base64.b64decode(blobs[2])[:4])[0]
                pen_head = None
                if len(blobs) > 1 and blobs[1]:
                    pen_head = base64.b64decode(blobs[1])[:16]
                self.last_score = (score_ptr_now, unit_now, pen_head)
                # Also stash on pending for the return-time re-read.
                if lr:
                    pend = self.pending.get(lr)
                    if pend is not None:
                        pend["qnn_pen_ptr"] = pen_ptr_now
                if (os.environ.get("APPLE_TRACE_UNIT")
                        or self.__dict__.get("qnn_score_armed", 0) < 4):
                    self.qnn_score_armed = self.__dict__.get(
                        "qnn_score_armed", 0) + 1
                    lr = regs.get("x30") or 0
                    score_ptr, size = struct.unpack_from("<QQ", raw, 0)
                    if lr and score_ptr:
                        self.arm_lm_return(
                            frame, "BNNSGraphContextExecute", regs)
                        info = self.pending.get(lr)
                        if info is not None:
                            info["qnn_score_ptr"] = score_ptr
                            info["qnn_in_pen"] = blobs[1]
                            info["qnn_in_unit"] = blobs[2]
            if count == 2:
                event["arg0"] = first_arg_ptr
                event["arg1"] = struct.unpack_from("<Q", raw, 16)[0]
                blobs = []
                for index in range(count):
                    pointer, size = struct.unpack_from("<QQ", raw, index * 16)
                    if pointer and pointer < 0x0000800000000000:
                        blobs.append(self.read_hex(process, pointer, 160))
                event["tensor_blobs"] = blobs
                # decode shape[0] and the input tensor's data values
                if blobs and blobs[-1]:
                    raw = base64.b64decode(blobs[-1])
                    if len(raw) >= 144:
                        shape0 = struct.unpack_from("<q", raw, 8)[0]
                        data_ptr = struct.unpack_from("<Q", raw, 136)[0]
                        event["context_len"] = int(shape0)
                        if data_ptr and data_ptr < 0x0000800000000000:
                            values = self.read_hex(process, data_ptr,
                                                   min(16, max(1, int(shape0))) * 4)
                            if values:
                                event["context_values"] = list(struct.unpack(
                                    "<" + "f" * (len(base64.b64decode(values)) // 4),
                                    base64.b64decode(values)))
                        # Lazy dump: at each msg_context entry, read the previous
                        # call's output tensor (not yet overwritten).
                        prev = self.__dict__.get("last_ctx_tensor")
                        if prev:
                            tensor_ptr, input_values = prev
                            header = self.read_hex(process, tensor_ptr, 160)
                            if header:
                                raw2 = base64.b64decode(header)
                                data_ptr = struct.unpack_from("<Q", raw2, 136)[0]
                                size = struct.unpack_from("<Q", raw2, 144)[0]
                                if (data_ptr
                                        and data_ptr < 0x0000800000000000
                                        and 0 < size <= 8192):
                                    payload = self.read_hex(
                                        process, data_ptr, size)
                                    if payload:
                                        self.emit({
                                            "event": "ctx_out",
                                            "input": input_values,
                                            "output": payload,
                                        })
                        # Remember this call's output tensor and input values;
                        # the next entry will dump its contents.
                        self.last_ctx_tensor = (
                            first_arg_ptr, event.get("context_values"))
                        # Arm a return dump of the output tensor contents for
                        # the first message-context call.
                        if self.__dict__.get("qnn_ret_armed", 0) < 100000:
                            self.qnn_ret_armed = self.__dict__.get(
                                "qnn_ret_armed", 0) + 1
                            lr = regs.get("x30") or 0
                            out_tensor = struct.unpack_from("<Q", raw, 0)[0]
                            if lr and out_tensor:
                                self.arm_lm_return(
                                    frame, "BNNSGraphContextExecute", regs)
                                info = self.pending.get(lr)
                                if info is not None:
                                    info["qnn_out_tensor"] = out_tensor
                                    info["qnn_in_values"] = event.get(
                                        "context_values")
                                    info["qnn"] = True
                                    info["qnn_thread"] = (
                                        frame.GetThread().GetIndexID())
                                    tensor_obj = (blobs[0]
                                                  if blobs else None)
                                    if tensor_obj:
                                        raw_t = base64.b64decode(tensor_obj)
                                        info["qnn_ctx_ptr"] = (
                                            struct.unpack_from(
                                                "<Q", raw_t, 136)[0])
                                        info["qnn_ctx_size"] = (
                                            struct.unpack_from(
                                                "<Q", raw_t, 144)[0])
        entries = []
        for index in range(count):
            pointer, size = struct.unpack_from("<QQ", raw, index * 16)
            entry = {"i": index, "size": size}
            if pointer and 4 <= size <= (1 << 26):
                sample = min(size, 64)
                blob = self.read_hex(process, pointer, sample)
                if blob:
                    values = struct.unpack("<" + "f" * (sample // 4),
                                           base64.b64decode(blob))
                    entry["first"] = [round(value, 6) for value in values]
                if dump_all:
                    whole = self.read_hex(process, pointer, size)
                    if whole:
                        entry["data"] = whole
            entries.append(entry)
        event["args"] = entries
        if is_am and self.am_calls <= 5:
            wordpiece = None
            for index in range(count):
                pointer, size = struct.unpack_from("<QQ", raw, index * 16)
                if size == 130288:
                    wordpiece = pointer
            lr = regs.get("x30") or 0
            if wordpiece and lr:
                self.arm_lm_return(frame, "BNNSGraphContextExecute", regs)
                info = self.pending.get(lr)
                if info is not None:
                    info["bnns_wordpiece"] = wordpiece
                    info["am_call"] = self.am_calls
        self.bnns_hits += 1

    def capture_dither(self, process, frame, regs, event):
        """Record kaldi::Dither entry: amplitude, buffer, and the global RNG
        state (kaldi::Rand(NULL) uses the static RandomState at
        0xc2c47c, i.e. `rand_r` seeded lazily with 1)."""
        ptr = regs.get("x0") or 0
        data_ptr = 0
        dim = 0
        if ptr and ptr < 0x0000800000000000:
            blob = self.read_hex(process, ptr, 16)
            if blob:
                raw = base64.b64decode(blob)
                data_ptr = struct.unpack_from("<Q", raw, 0)[0]
                dim = struct.unpack_from("<i", raw, 8)[0]
        bits = regs.get("d0")
        dither = (struct.unpack("<f", struct.pack("<I", bits))[0]
                  if bits is not None else None)
        target = process.GetTarget()
        if not self.__dict__.get("_sections_dumped"):
            self._sections_dumped = True
            mod = self.ear_module(target)
            rows = []
            if mod is not None and mod.IsValid():
                for i in range(mod.GetNumSections()):
                    try:
                        sec = mod.GetSectionAtIndex(i)
                        faddr = sec.GetFileAddress()
                        size = sec.GetFileByteSize()
                        if not size:
                            continue
                        a = lldb.SBAddress(0, sec)
                        rows.append({
                            "name": sec.GetName(),
                            "file": hex(faddr),
                            "size": size,
                            "load": hex(a.GetLoadAddress(target)),
                        })
                    except Exception:
                        continue
            self.emit({"event": "sections", "rows": rows})
        state_addr = self.data_address(target, 0xC2C47C)
        if not state_addr:
            base = (frame.GetPC() or 0) - 0x290108
            state_addr = base + 0xC2C47C
        keep = bool(data_ptr) and 0 < dim <= 8192 \
            and self.dither_hits < self.dither_limit
        event.update({
            "fn": "dither",
            "dim": dim,
            "dither": dither,
            "state": self.read_u32(process, state_addr),
            "init": self.read_u32(process, state_addr - 4),
            "state_addr": hex(state_addr),
            "module": (frame.GetModule().GetFileSpec().GetFilename()
                       if frame.GetModule().IsValid() else None),
            "pre": (self.read_array(process, data_ptr, dim, "f")
                    if keep else None),
            "pre_bits": (self.read_hex(process, data_ptr, dim * 4)
                         if keep else None),
        })
        lr = regs.get("x30") or 0
        self.arm_lm_return(frame, "kaldi::Dither(", regs)
        info = self.pending.get(lr)
        if info is not None:
            info["dither_keep"] = keep
            info["state_addr"] = state_addr
        self.dither_hits += 1

    def dump_window(self, process, info):
        ptr = info.get("aux")  # ExtractWindow arg5 = window Vector* is at x4
        if not ptr:
            ptr = info.get("out")
        if not ptr or ptr >= 0x0000800000000000:
            return
        header = self.read_hex(process, ptr, 32)
        if not header:
            return
        raw = base64.b64decode(header)
        data_ptr = struct.unpack_from("<Q", raw, 0)[0]
        dim = struct.unpack_from("<i", raw, 8)[0]
        if not (0 < dim <= 4096):
            data_ptr = struct.unpack_from("<Q", raw, 8)[0]
            dim = struct.unpack_from("<i", raw, 16)[0]
        if not (0 < dim <= 4096) or not data_ptr:
            return
        blob = self.read_hex(process, data_ptr, dim * 4)
        if not blob:
            return
        values = list(struct.unpack("<" + "f" * dim, base64.b64decode(blob)))
        self.window_hits += 1
        self.window_file.write(json.dumps({
            "func": info["func"],
            "offset": info.get("state"),
            "dim": dim,
            "values": [round(x, 6) for x in values],
            "bits": base64.b64encode(
                struct.pack("<" + "f" * dim, *values)).decode("ascii"),
        }) + "\n")

    def dump_fbank(self, process, info):
        matrix_ptr = info.get("arg2")
        if not matrix_ptr or matrix_ptr >= 0x0000800000000000:
            return
        header = self.read_hex(process, matrix_ptr, 64)
        if not header:
            return
        raw = base64.b64decode(header)
        if getattr(self, "fbank_diag", 0) < 3:
            self.fbank_diag = getattr(self, "fbank_diag", 0) + 1
            self.emit({
                "event": "fbank_diag",
                "ptr": hex(matrix_ptr),
                "header64": raw.hex(),
            })
        # kaldi::Matrix<BaseFloat> layout from Matrix::Resize disassembly:
        # data_(u64@0), cols(u32@8), rows(u32@12), stride(u32@16).
        data_ptr = struct.unpack_from("<Q", raw, 0)[0]
        cols, rows, stride = struct.unpack_from("<iii", raw, 8)
        if rows <= 0 or cols <= 0 or stride <= 0:
            return
        if rows > 5000 or cols > 512 or stride > 4096:
            return
        if rows <= 0 or cols <= 0 or rows > 5000 or cols > 512:
            if getattr(self, "fbank_diag", 0) < 6:
                self.fbank_diag = getattr(self, "fbank_diag", 0) + 1
                self.emit({
                    "event": "fbank_bad",
                    "ptr": hex(matrix_ptr),
                    "header": raw[:32].hex(),
                    "rows": rows,
                    "cols": cols,
                    "stride": stride,
                    "data_ptr": hex(data_ptr),
                })
            return
        if not data_ptr:
            return
        total = rows * stride
        if total > 5000 * 512:
            return
        blob = self.read_hex(process, data_ptr, total * 4)
        if not blob:
            return
        values = struct.unpack("<" + "f" * total, base64.b64decode(blob))
        matrix = []
        for r in range(rows):
            matrix.append(list(values[r * stride:r * stride + cols]))
        self.fbank_hits += 1
        self.fbank_file.write(json.dumps({
            "func": info["func"],
            "rows": rows,
            "cols": cols,
            "stride": stride,
            "matrix": [[round(x, 5) for x in row] for row in matrix],
        }) + "\n")

    def read_rnn_context(self, process, this, state, limit=8):
        """RecurrentNeuralDeterministicFst keeps a vector<int> context per
        state at [this+0x50] + state*24 (see GetArc disassembly 0x18883c)."""
        if not this or this >= 0x0000800000000000:
            return None
        table = self.read_u64(process, this + 0x50)
        if not table:
            return None
        entry = self.read_u64(process, table + state * 24)
        if not entry:
            return None
        header = self.read_hex(process, table + state * 24, 24)
        if not header:
            return None
        begin, end, _ = struct.unpack("<QQQ", base64.b64decode(header))
        count = (end - begin) // 4
        if begin == 0 or count <= 0 or count > limit:
            return None
        values = self.read_array(process, begin, count, "i")
        return values

    def read_cstring(self, process, addr, limit=512):
        blob = self.read_hex(process, addr, limit)
        if not blob:
            return None
        data = base64.b64decode(blob)
        end = data.find(b"\x00")
        return data[:end if end >= 0 else limit].decode("utf-8", "replace")

    def read_u32(self, process, addr):
        if not addr or addr >= 0x0000800000000000:
            return None
        blob = self.read_hex(process, addr, 4)
        if not blob:
            return None
        return struct.unpack("<I", base64.b64decode(blob))[0]

    def read_u64(self, process, addr):
        if not addr or addr >= 0x0000800000000000:
            return None
        blob = self.read_hex(process, addr, 8)
        if not blob:
            return None
        return struct.unpack("<Q", base64.b64decode(blob))[0]

    def read_float(self, process, addr):
        value = self.read_u32(process, addr)
        if value is None:
            return None
        return struct.unpack("<f", struct.pack("<I", value))[0]

    def read_array(self, process, addr, count, fmt, prefix=0):
        if not addr or count <= 0:
            return None
        size = count * struct.calcsize(fmt)
        blob = self.read_hex(process, addr, size)
        if not blob:
            return None
        values = struct.unpack("<" + fmt * count, base64.b64decode(blob))
        return list(values[prefix:]) if prefix else list(values)

    def capture_decodable(self, process, regs):
        """Dump OnlineDecodableMatrixScaledMapped state.

        Disassembly (0x688b40):
          pdf = map[label] (map ptr at [this+8]->+0x60),
          value = score[pdf] ([this+0x48]),
          optional + offset[label] ([this+0x28]) when flag [this+0x1c]==1,
          if value <= -[this+0x20] -> -inf, then * [this+0x18].
        """
        frame_no = regs.get("x1")
        count = self.ll_frame_counts.get(frame_no, 0) + 1
        self.ll_frame_counts[frame_no] = count
        # The first call for a frame triggers CacheFrame(); dump on the second
        # call so the score matrix is populated.
        if count != 2:
            return
        if self.dec_frame_dumps >= self.decodable_frames:
            return
        self.dump_decodable(process, regs.get("x0") or 0, frame_no)

    def dump_decodable(self, process, this, frame_no):
        if this is None or this >= 0x0000800000000000:
            return
        if frame_no is None:
            frame_no = self.read_u32(process, this + 0x7C)
            if frame_no is None:
                return
        if self.dec_frame_dumps >= self.decodable_frames:
            return
        scale = self.read_float(process, this + 0x18)
        threshold = self.read_float(process, this + 0x20)
        flag = self.read_u32(process, this + 0x1C)
        scores_ptr = self.read_u64(process, this + 0x48)
        offsets_ptr = self.read_u64(process, this + 0x28)
        object_ptr = self.read_u64(process, this + 0x8)
        map_ptr = self.read_u64(process, object_ptr + 0x60) if object_ptr else None
        record = {
            "event": "decodable",
            "frame": frame_no,
            "scale": scale,
            "threshold": threshold,
            "flag": flag,
            "scores_addr": hex(scores_ptr) if scores_ptr else None,
            "offsets_addr": hex(offsets_ptr) if offsets_ptr else None,
            "map_addr": hex(map_ptr) if map_ptr else None,
        }
        if map_ptr and not self.dec_map_dumped:
            # The table is static; dump a generous window once.
            values = self.read_array(process, map_ptr, 262144, "i")
            if values is not None:
                record["map"] = base64.b64encode(
                    struct.pack("<" + "i" * len(values), *values)
                ).decode("ascii")
                record["map_len"] = len(values)
                self.dec_map_dumped = True
        if scores_ptr:
            values = self.read_array(process, scores_ptr, 16384, "f")
            if values is not None:
                record["scores"] = base64.b64encode(
                    struct.pack("<" + "f" * len(values), *values)
                ).decode("ascii")
                record["scores_len"] = len(values)
        if offsets_ptr:
            values = self.read_array(process, offsets_ptr, 16384, "f")
            if values is not None:
                record["offsets"] = base64.b64encode(
                    struct.pack("<" + "f" * len(values), *values)
                ).decode("ascii")
        self.dec_out.write(json.dumps(record) + "\n")
        self.dec_frame_dumps += 1

    def read_floats(self, process, vector_ptr, limit=16):
        """Read a std::vector<float> (begin/end/cap at the pointer)."""
        if not vector_ptr or vector_ptr >= 0x0000800000000000:
            return None
        blob = self.read_hex(process, vector_ptr, 24)
        if not blob:
            return None
        begin, end, _ = struct.unpack("<QQQ", base64.b64decode(blob))
        count = (end - begin) // 4
        if begin == 0 or count <= 0 or count > limit:
            return None
        raw = self.read_hex(process, begin, count * 4)
        if not raw:
            return None
        return list(struct.unpack("<" + "f" * count,
                                  base64.b64decode(raw)))

    def arm_lm_return(self, frame, name, regs):
        lr = regs.get("x30") or 0
        if not lr:
            return
        self.pending[lr] = {
            "func": name,
            "this": regs.get("x0"),
            "state": regs.get("x1"),
            "label": regs.get("x2"),
            "out": regs.get("x3"),
            "arg2": regs.get("x2"),
            "aux": regs.get("x4"),
        }
        if lr in self.return_bps:
            return
        target = self.debugger.GetSelectedTarget()
        bp = target.BreakpointCreateByAddress(lr)
        bp.SetScriptCallbackFunction("SimulatorDecoderTrace._lm_return")
        self.return_bps[lr] = bp.GetID()

    def on_lm_return(self, frame):
        pc = frame.GetPC()
        info = self.pending.get(pc)
        if info is None:
            return False
        # The same call site can be reused; keep the mapping for reuse but
        # record only a bounded number of returns.
        process = frame.GetThread().GetProcess()
        ret = frame.FindRegister("x0")
        ok = ret.GetValueAsUnsigned() if ret.IsValid() else 0
        event = {
            "event": "lm_return",
            "func": info["func"],
            "state": info["state"],
            "label": info["label"],
            "ok": ok,
        }
        if info.get("compose"):
            arc_ptr = info.get("arc_ptr") or 0
            record = {
                "event": "compose_ret",
                "state": info["state"],
                "label": info["label"],
                "ok": ok,
            }
            if arc_ptr:
                blob = self.read_hex(process, arc_ptr, 16)
                if blob:
                    raw = base64.b64decode(blob)
                    ilabel, olabel = struct.unpack("<ii", raw[0:8])
                    weight, = struct.unpack("<f", raw[8:12])
                    nextstate, = struct.unpack("<i", raw[12:16])
                    record["arc"] = {
                        "ilabel": ilabel,
                        "olabel": olabel,
                        "weight": weight,
                        "nextstate": nextstate,
                    }
            self.emit(record)
            return False

        if (self.ll_out is not None
                and "LogLikelihood" in info["func"]):
            bits = None
            for reg_name in ("d0", "s0"):
                try:
                    reg = frame.FindRegister(reg_name)
                    if not reg.IsValid():
                        continue
                    data = reg.GetData()
                    if not data.IsValid():
                        continue
                    err = lldb.SBError()
                    bits = data.GetUnsignedInt32(err, 0)
                    break
                except Exception:
                    pass
            value = (
                struct.unpack("<f", struct.pack("<I", bits))[0]
                if bits is not None else None
            )
            self.ll_out.write(json.dumps({
                "func": info["func"],
                "frame": info["state"],
                "label": info["label"],
                "value": value,
            }) + "\n")
            return False

        if "::rand(" in info["func"].lower():
            self.emit({
                "event": "rand_return",
                "value": ok & 0xFFFFFFFF,
                "func": info["func"],
            })
            return False

        if "getarcs(" in info["func"].lower():
            # GetArcs returns ArcBuffer* in x0; arcs begin at +0x10, end +0x18
            # (see ProcessEmitting disassembly).  Read the first few 16-byte
            # ArcTpl records to recover the runtime ilabel/olabel encoding.
            buffer_ptr = ret.GetValueAsUnsigned() if ret.IsValid() else 0
            arcs = []
            self.getarcs_hits += 1
            if buffer_ptr and buffer_ptr < 0x0000800000000000:
                head = self.read_hex(process, buffer_ptr, 0x20)
                if head:
                    raw = base64.b64decode(head)
                    begin, end = struct.unpack_from("<QQ", raw, 0x10)
                    count = (end - begin) // 16 if end > begin else 0
                    count = min(count, 4)
                    if begin and count > 0:
                        blob = self.read_hex(process, begin, count * 16)
                        if blob:
                            data = base64.b64decode(blob)
                            for index in range(count):
                                ilabel, olabel, weight, nextstate = (
                                    struct.unpack_from("<iiIi", data,
                                                       index * 16)
                                )
                                arcs.append({
                                    "ilabel": ilabel,
                                    "olabel": olabel,
                                    "weight": weight,
                                    "nextstate": nextstate,
                                })
            self.emit({
                "event": "getarcs_return",
                "count": (end - begin) // 16 if head else None,
                "arcs": arcs,
            })
            return False

        if info.get("qnn_score_ptr"):
            pointer = info["qnn_score_ptr"]
            payload = self.read_hex(process, pointer, 4)
            self.emit({"event": "qnn_score_return",
                       "pen": info.get("qnn_in_pen"),
                       "unit": info.get("qnn_in_unit"),
                       "score": payload})
            return False
        if info.get("qnn"):
            if (info.get("qnn_thread") is not None
                    and info.get("qnn_thread")
                    != frame.GetThread().GetIndexID()):
                return False
            payload = None
            data_ptr = info.get("qnn_score_ptr") or info.get("qnn_ctx_ptr") or 0
            size = info.get("qnn_ctx_size") or 0
            if data_ptr and 4 <= size <= 4096:
                payload = self.read_hex(process, data_ptr, size)
            else:
                tensor = info.get("qnn_out_tensor") or 0
                if tensor:
                    header = self.read_hex(process, tensor, 160)
                    if header:
                        raw = base64.b64decode(header)
                        data_ptr = struct.unpack_from("<Q", raw, 136)[0]
                        size = struct.unpack_from("<Q", raw, 144)[0]
                        if data_ptr and 4 <= size <= 4096:
                            payload = self.read_hex(process, data_ptr, size)
            if payload:
                self.qnn_ctx_out = self.__dict__.get("qnn_ctx_out", 0) + 1
            if info.get("qnn_score_ptr"):
                blob_u = info.get("qnn_in_unit")
                unit_value = None
                if blob_u:
                    try:
                        unit_value = struct.unpack(
                            '<f', base64.b64decode(blob_u)[:4])[0]
                    except Exception:
                        unit_value = None
                pen_values = None
                blob_p = info.get("qnn_in_pen")
                if blob_p:
                    try:
                        rawp = base64.b64decode(blob_p)[:16]
                        pen_values = list(struct.unpack('<4f', rawp))
                    except Exception:
                        pen_values = None
                pen_after = None
                pen_ptr = info.get("qnn_pen_ptr") or 0
                if pen_ptr and pen_ptr < 0x0000800000000000:
                    blob2 = self.read_hex(process, pen_ptr, 1024)
                    if blob2:
                        vals = struct.unpack('<256f',
                                             base64.b64decode(blob2))
                        pen_after = list(vals[:8])
                self.emit({"event": "qnn_score_return",
                           "unit": unit_value,
                           "pen_head": pen_values,
                           "pen_after": pen_after,
                           "input": info.get("qnn_in_values"),
                           "score": payload})
                return False
            self.emit({"event": "qnn_score_return" if info.get("qnn_score_ptr") else "qnn_context_return",
                       "input": info.get("qnn_in_values"),
                       "ctx_ptr": hex(data_ptr) if data_ptr else None,
                       "ctx_size": size,
                       "output": payload})
            return False
        if "bnnsgraphcontextexecute" in info["func"].lower():
            pointer = info.get("bnns_wordpiece")
            if pointer:
                blob = self.read_hex(process, pointer, 130288)
                if blob:
                    self.emit({"event": "bnns_output",
                               "am_call": info.get("am_call"),
                               "wordpiece": blob})
            return False
        if "dither(" in info["func"].lower():
            ptr = info.get("this") or 0
            data_ptr = 0
            dim = 0
            if ptr and ptr < 0x0000800000000000:
                blob = self.read_hex(process, ptr, 16)
                if blob:
                    raw = base64.b64decode(blob)
                    data_ptr = struct.unpack_from("<Q", raw, 0)[0]
                    dim = struct.unpack_from("<i", raw, 8)[0]
            state_addr = info.get("state_addr") or 0
            self.emit({
                "event": "dither_return",
                "fn": "dither",
                "dim": dim,
                "state_after": (self.read_u32(process, state_addr)
                                if state_addr else None),
                "post": (self.read_array(process, data_ptr, dim, "f")
                         if info.get("dither_keep") and data_ptr
                         and 0 < dim <= 8192 else None),
                "post_bits": (self.read_hex(process, data_ptr, dim * 4)
                              if info.get("dither_keep") and data_ptr
                              and 0 < dim <= 8192 else None),
            })
            return False
        if (self.window_file is not None
                and "extractwindow" in info["func"].lower()):
            self.dump_window(process, info)
            return False
        if (self.fbank_file is not None
                and "fbank" in info["func"].lower()
                and "compute(" in info["func"].lower()):
            self.dump_fbank(process, info)
            return False
        if "cacheframe" in info["func"].lower():
            self.dump_decodable(process, info.get("this") or 0,
                                info.get("state"))
            return False
        if "getcutoffhelper" in info["func"].lower():
            out_ptr = info.get("out")
            count = None
            if out_ptr and out_ptr < 0x0000800000000000:
                raw = self.read_hex(process, out_ptr, 8)
                if raw:
                    count = struct.unpack(
                        "<Q", base64.b64decode(raw)
                    )[0]
            value = None
            try:
                regs = self.registers(frame)
                bits = regs.get("d0")
                if bits is not None:
                    value = struct.unpack(
                        "<f", struct.pack("<I", bits)
                    )[0]
            except Exception:
                pass
            adaptive = None
            aux_ptr = info.get("aux")
            if aux_ptr and aux_ptr < 0x0000800000000000:
                blob = self.read_hex(process, aux_ptr, 4)
                if blob:
                    adaptive = struct.unpack(
                        "<f", base64.b64decode(blob)
                    )[0]
            self.emit({
                "event": "cutoff_return",
                "func": info["func"],
                "count": count,
                "cutoff": value,
                "adaptive": adaptive,
            })
            return False
        if "getinterpolatedweight" in info["func"].lower():
            event["event"] = "lm_interp_return"
            event["result"] = struct.unpack(
                "<f", struct.pack("<I", ok & 0xFFFFFFFF)
            )[0]
            self.emit(event)
            return False
        if ("ComposeDeterministicOnDemandFst" in info["func"]
                and "GetArc(" in info["func"]):
            # Same out-parameter layout as the Backoff component: a 16-byte
            # arc record {ilabel, olabel, weight_bits, nextstate}.
            out_ptr = info.get("out")
            weight = None
            nextstate = None
            if out_ptr and out_ptr < 0x0000800000000000:
                blob = self.read_hex(process, out_ptr, 16)
                if blob:
                    _, _, bits, nextstate = struct.unpack(
                        "<iiIi", base64.b64decode(blob))
                    weight = struct.unpack("<f", struct.pack("<I", bits))[0]
            self.emit({"event": "compose_weight",
                       "state": info.get("state"),
                       "label": info.get("label"),
                       "ok": ok,
                       "weight": weight,
                       "nextstate": nextstate})
            return False
        if (self.oracle_out is not None
                and "BackoffDeterministicOnDemandFst" in info["func"]
                and "GetArc(" in info["func"]):
            weight = None
            nextstate = None
            out_ptr = info.get("out")
            if out_ptr and out_ptr < 0x0000800000000000:
                blob = self.read_hex(process, out_ptr, 16)
                if blob:
                    raw = base64.b64decode(blob)
                    _, _, bits, nextstate = struct.unpack("<iiIi", raw)
                    weight = bits
            self.oracle_out.write(json.dumps({
                "state": info["state"],
                "label": info["label"],
                "ok": ok,
                "weight": weight,
                "nextstate": nextstate,
            }) + "\n")
            return False
        if "::start(" in info["func"].lower() or "::Start(" in info["func"]:
            event["event"] = "lm_start_return"
            event["start_state"] = (
                ret.GetValueAsUnsigned() if ret.IsValid() else None
            )
            self.emit(event)
            return False
        out = info.get("out")
        if out and out < 0x0000800000000000:
            blob = self.read_hex(process, out, 16)
            if blob:
                raw = base64.b64decode(blob)
                ilabel, olabel, weight, nextstate = struct.unpack("<iiIi", raw)
                # LR reuse can fire this return for a *different* call at the
                # same site; DODF GetArc echoes the query label in ilabel, so
                # reject stale arcs that do not match the armed label.
                armed = info.get("label")
                if armed is not None and ilabel != armed:
                    return False
                event.update({
                    "arc": {
                        "ilabel": ilabel,
                        "olabel": olabel,
                        "weight": weight,
                        "nextstate": nextstate,
                    }
                })
        self.emit(event)
        return False

    @staticmethod
    def is_ctor(name):
        tail = name.split("::")[-1] if "::" in name else name
        return tail.startswith("OnlineLatticeBiglmFasterDecoder") or \
            tail.startswith("LatticeBiglmFasterTraceBackDecoder")

    def dump_memory(self, process, event, regs, label):
        blobs = {}
        for reg in ("x0", "x1"):
            addr = regs.get(reg)
            if addr and addr < 0x0000800000000000:
                blob = self.read_hex(process, addr, 512)
                if blob:
                    blobs[reg] = {"addr": hex(addr), "hex512": blob}
        if blobs:
            event[label] = blobs

    # ---- lifecycle -----------------------------------------------------
    def install_breakpoints(self, target):
        # Precise method-name predicates. Avoid broad class-name regexes:
        # template contexts (shared_ptr/dtors/AddPhone) would stop constantly.
        patterns = [
            r"runSyncUtterance",
            r"ProcessEmitting",
            r"ProcessNonemitting",
            r"PruneTokensForFrame",
            r"PruneActiveTokens",
            r"PruneForwardLinks",
            r"GetRawLattice",
            r"FindBestWeightForEachLmState",
            r"CompactTokensAndLinks",
            r"GetCutoffHelper",
            r"32RescoreLatticeWithLanguageModels",
            r"OnlineLmRescoringDecoder",
            r"SimpleFstLmRescorer",
            r"WordHypLattice",
            r"MarkAndTraceLiveTokens",
            r"SetDecodableOffset",
            r"registerParams",
            r"finishInit",
            r"decoderObjectSetup",
            r"setUpDecoding",
            r"latticeGenerationRun",
            r"finishDecoding",
            r"doEverythingWithRawLattice",
            r"addTimestampsToPartials",
            r"cleanUpAfterDecoding",
            r"endTheUtterance",
            r"DecodeMe",
            r"decodeNextFrames",
            r"ResetDecoder",
            r"resetPauseResumeState",
            r"OnlineLatticeBiglmFasterDecoderC",
            r"LatticeBiglmFasterTraceBackDecoderC",
        ]
        if self.lean:
            patterns = [
                r"32RescoreLatticeWithLanguageModels",
                r"OnlineLmRescoringDecoder",
                r"RunFunction",
                r"runSyncUtterance",
            ]
        if self.deep:
            patterns.append(r"GetArcs")
        if self.dump_ll:
            patterns.append(r"LogLikelihood")
        if self.window_file is not None:
            patterns = [r"ExtractWindow", r"Dither",
                        r"Rand\(kaldi::RandomState\*\)",
                        r"BNNSGraphContextExecute", r"MelBanks::Compute",
                        r"BNNSGraphContextMake", r"SetDynamicShapes",
                        r"BNNSGraphCompileOptionsSet",
                        r"BNNSGraphCompileFromFile",
                        r"runSyncUtterance"]
        elif self.fbank_file is not None:
            patterns = [r"Fbank", r"runSyncUtterance"]
        elif self.lm_only:
            if self.rnn_only:
                patterns = [r"RecurrentNeuralDeterministicFst",
                            r"ProcessEmitting"]
            elif self.compose_trace:
                patterns = [r"ComposeDeterministicOnDemandFst",
                            r"ProcessEmitting", r"runSyncUtterance"]
            elif self.decodable_out:
                patterns = [r"ProcessEmitting", r"runSyncUtterance"]
            elif self.ll_oracle:
                patterns = [r"LogLikelihood", r"runSyncUtterance"]
            elif self.lm_oracle:
                # Backoff.GetArc exposes component-level transitions; the
                # Cache wrapper's symbols resolve unreliably under lldb.
                patterns = [r"BackoffDeterministicOnDemandFst",
                            r"runSyncUtterance"]
            elif self.label_filter:
                patterns = [
                    r"BackoffDeterministicOnDemandFst",
                    r"RecurrentNeuralDeterministicFst",
                    r"runSyncUtterance",
                ]
            else:
                patterns = [
                    r"GetArc", r"GetInterpolatedWeight",
                    r"DeterministicOnDemandFst.*Start",
                    r"runSyncUtterance",
                ]
        stride_arg = {
            "ProcessEmitting": "$x2",      # (decodable, frame)
            "ProcessNonemitting": "$x1",   # (frame, beam)
            "PruneTokensForFrame": "$x1",  # (frame, bool)
            "PruneForwardLinks": "$x1",    # (frame, ...)
        }
        for pattern in patterns:
            bp = target.BreakpointCreateByRegex(pattern)
            if pattern == "ComposeDeterministicOnDemandFst":
                # Record the exact GetArc entry address; symbolication of the
                # regex locations is unreliable because of ICF folding.
                try:
                    for index in range(target.GetNumModules()):
                        module = target.GetModuleAtIndex(index)
                        if "EmbeddedAcousticRecognition" not in (
                                module.GetFileSpec().GetFilename() or ""):
                            continue
                        header = module.GetObjectFileHeaderAddress()
                        base_file = header.GetFileAddress()
                        base_load = header.GetLoadAddress(target)
                        if base_load != lldb.LLDB_INVALID_ADDRESS:
                            self.compose_pc = base_load + (0x3EE764
                                                           - base_file)
                        break
                except Exception:
                    pass
            # Locations can resolve lazily, so never skip setting the callback
            # based on GetNumLocations(); it may still be 0 here.
            bp.SetScriptCallbackFunction(
                "SimulatorDecoderTrace._dispatch"
            )
            if self.frame_stride > 1 and pattern in stride_arg:
                # Evaluate natively so the Python callback only runs on
                # sampled frames.
                bp.SetCondition(
                    "%s %% %d == 0" % (stride_arg[pattern], self.frame_stride)
                )
            if (self.rnn_only and not self.rnn_all
                    and pattern.startswith(
                    "RecurrentNeuralDeterministicFst")):
                bp.SetCondition("$x2 & 3 == 0")
            if self.label_filter and any(
                    key in pattern for key in (
                        "GetArc", "BackoffDeterministicOnDemandFst",
                        "RecurrentNeuralDeterministicFst",
                        "ComposeDeterministicOnDemandFst")):
                labels = [part for part in self.label_filter.split(",")
                          if part.strip()]
                if labels:
                    bp.SetCondition(" || ".join(
                        "$x2 == %s" % part.strip() for part in labels))
            if (self.window_file is not None
                    and pattern == "BNNSGraphContextExecute"):
                # Only msg_context (2-argument function) calls; skip the
                # per-label msg_output executes to keep the trace fast.
                unit_filter = os.environ.get("APPLE_TRACE_UNIT")
                if unit_filter:
                    bp.SetCondition(
                        "$x3 == 2 || ($x3 == 3 && "
                        "*(float*)(*(unsigned long*)($x4 + 32)) == %s)"
                        % unit_filter)
                else:
                    bp.SetCondition("$x3 <= 3")
            if (self.compose_trace and not self.compose_all
                    and pattern == "ComposeDeterministicOnDemandFst"):
                # LM queries are in the millions; sample by label so a long
                # capture can still span the whole utterance.  A requested
                # APPLE_COMPOSE_LABEL must not be filtered out.
                compose_want = os.environ.get("APPLE_COMPOSE_LABEL", "")
                if compose_want.isdigit():
                    bp.SetCondition(
                        "($x2 & 7 == 0) || ($x2 == %s)" % compose_want)
                else:
                    bp.SetCondition("$x2 & 7 == 0")
            self.emit({
                "event": "breakpoint",
                "pattern": pattern,
                "locations": bp.GetNumLocations(),
                "condition": bp.GetCondition() or None,
                "compose_pc": hex(self.compose_pc)
                    if self.__dict__.get("compose_pc") else None,
            })

    def start_probe(self):
        if not self.probe:
            return
        argv = shlex.split(self.probe)
        log = open(self.probe_log, "ab", buffering=0)
        log.write(b"$ " + self.probe.encode() + b"\n")
        self.proc = subprocess.Popen(
            argv, stdout=log, stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        )
        self.emit({"event": "probe_start", "pid": self.proc.pid,
                   "command": self.probe})

    def stop(self, reason):
        if self.finished:
            return
        self.finished = True
        target = self.debugger.GetSelectedTarget()
        process = target.GetProcess()
        self.emit({
            "event": "stop",
            "reason": reason,
            "events": self.events,
            "counts": self.counts,
        })
        self.out.flush()
        if process.IsValid() and process.GetState() != lldb.eStateDetached:
            process.Detach()

    def watchdog(self, process):
        if self.finished:
            return
        if time.monotonic() > self.deadline + 5:
            try:
                process.Interrupt()
            except Exception:
                pass

    def run(self):
        if not self.debugger:
            raise RuntimeError("no debugger")
        target = self.debugger.GetSelectedTarget()
        process = target.GetProcess()
        self.t0 = time.monotonic()
        self.emit({
            "event": "begin",
            "pid": process.GetProcessID(),
            "executable": target.GetExecutable().GetFilename(),
            "out": self.out_path,
            "probe": self.probe,
            "max_seconds": self.deadline - self.t0,
        })
        self.install_breakpoints(target)
        self.start_probe()
        timer = threading.Thread(
            target=self.watchdog, args=(process,), daemon=True
        )
        timer.start()
        process.Continue()
        # If we were interrupted by the watchdog, finish up.
        if not self.finished:
            self.stop("continue_returned")
        try:
            self.out.close()
        except Exception:
            pass


def is_outer_hit(tracer, frame):
    """Resolve the address of kaldi::quasar::RescoreLatticeWithLanguageModels
    (file offset 0x5eed18) lazily once the EAR module is loaded."""
    if tracer.__dict__.get("rescore_pc") is not None:
        return False
    if tracer.__dict__.get("rescore_pc_tried"):
        return False
    tracer.rescore_pc_tried = True
    target = tracer.debugger.GetSelectedTarget()
    try:
        for index in range(target.GetNumModules()):
            module = target.GetModuleAtIndex(index)
            if "EmbeddedAcousticRecognition" not in (
                    module.GetFileSpec().GetFilename() or ""):
                continue
            header = module.GetObjectFileHeaderAddress()
            base_file = header.GetFileAddress()
            base_load = header.GetLoadAddress(target)
            if base_load != lldb.LLDB_INVALID_ADDRESS:
                tracer.rescore_pc = base_load + (0x5EED18 - base_file)
                bp = target.BreakpointCreateByAddress(tracer.rescore_pc)
                bp.SetScriptCallbackFunction(
                    "SimulatorDecoderTrace._dispatch")
            break
    except Exception:
        pass
    return False


def _dispatch(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    return _TRACER.on_hit(frame, bp_loc, internal_dict)


def _lm_return(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    return _TRACER.on_lm_return(frame)


def _parse(command):
    args = shlex.split(command)
    options = {
        "out_path": "/tmp/sim-decoder-trace.jsonl",
        "probe": "",
        "probe_log": "/tmp/sim-decoder-probe.log",
        "max_seconds": 20.0,
        "max_events": 2_000_000,
        "dump_config": True,
        "dump_ll": False,
        "deep": False,
        "frame_stride": 1,
        "lm_only": False,
        "getarc_limit": 200,
        "lm_oracle": "",
        "ll_oracle": "",
        "decodable_out": "",
        "decodable_frames": 4,
        "compose_trace": False,
        "compose_all": False,
        "rnn_only": False,
        "rnn_all": False,
        "label_filter": "",
        "lean": False,
        "fbank_out": "",
        "window_out": "",
    }
    i = 0
    while i < len(args):
        key = args[i]
        if key.startswith("--") and i + 1 < len(args):
            name = key[2:].replace("-", "_")
            value = args[i + 1]
            if name == "out":
                name = "out_path"
            if name in ("max_seconds",):
                options[name] = float(value)
            elif name in ("max_events", "frame_stride", "getarc_limit",
                          "decodable_frames"):
                options[name] = int(value)
            elif name in ("dump_config", "dump_ll", "deep", "lm_only",
                          "compose_trace", "compose_all", "rnn_only",
                          "rnn_all", "lean"):
                options[name] = value.lower() not in ("0", "false", "no")
            else:
                options[name] = value
            i += 2
        else:
            i += 1
    return options


def sctrace(debugger, command, result, internal_dict):
    global _TRACER
    options = _parse(command)
    _TRACER = Tracer(debugger, **options)
    _TRACER.run()


def __lldb_init_module(debugger, internal_dict):
    global _DEBUGGER
    _DEBUGGER = debugger
    debugger.HandleCommand(
        "command script add -f SimulatorDecoderTrace.sctrace sctrace"
    )
