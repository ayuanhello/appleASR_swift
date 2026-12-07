"""Minimal tracer that records GetCutoffHelper's active-token count per frame.

The function's count is written through an out-parameter; we read it lazily on
the next invocation (the buffer is stable by then).

Usage: xcrun lldb -b -p <pid> -s commands.lldb with
    command script import <abs>/CutoffTrace.py
    cuttrace --out <abs>/out.jsonl --max-seconds N
"""

import json
import os
import time

import lldb

_TRACER = None


def _u(process, address, size):
    if not address:
        return None
    error = lldb.SBError()
    value = process.ReadUnsignedFromMemory(address, size, error)
    if not error.Success():
        return None
    return value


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
    def __init__(self, debugger, out_path, max_seconds):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds
        self.pending = {}
        self.return_bps = {}
        self.count = 0
        self.arcs_logged = 0
        self.ac_logged = 0
        self.del_logged = 0
        self.names_logged = 0
        self.rescore_hits_logged = 0
        self.ra_logged = 0
        self.ra_bp = None
        self.in_rescore = False
        self.in_rescore_arcs = 0
        self.ac_bp = None
        self.del_bp = None
        self.arc_ret = {}
        self.arc_bps = {}
        self.stops = 0

    def emit(self, record):
        self.out.write(json.dumps(record) + "\n")

    def run(self):
        target = self.debugger.GetSelectedTarget()
        bp = target.BreakpointCreateByRegex("GetCutoffHelper")
        bp.SetScriptCallbackFunction("CutoffTrace._dispatch")
        import os
        rawlat_mode = os.environ.get("CUTOFF_RAWLAT") is not None
        qnn_bp = target.BreakpointCreateByRegex(
            "BNNSGraphContextExecute")
        qnn_bp.SetScriptCallbackFunction("CutoffTrace._bnns")
        self.qnn_bp = qnn_bp
        if os.environ.get("CUTOFF_NO_QNN") is not None \
                or os.environ.get("CUTOFF_RA_ONLY") is not None \
                or rawlat_mode:
            qnn_bp.SetEnabled(False)
        import os
        lean = os.environ.get("CUTOFF_LEAN") is not None \
            or os.environ.get("CUTOFF_RA_ONLY") is not None \
            or rawlat_mode
        stage_only = os.environ.get("CUTOFF_STAGE_ONLY") is not None
        if not lean and not stage_only:
            arcs_bp = target.BreakpointCreateByRegex(
                "LatticeBiglmFasterTraceBackDecoder.*GetArcs")
            arcs_bp.SetScriptCallbackFunction("CutoffTrace._arcs")
        # Per-arc acoustic cost inside ProcessEmitting: instruction after
        # `str s10,[x8,x25,lsl#2]` (0x3f2870 in the file) has s10=acoustic
        # cost and w25=label.
        self.arm_address_breakpoints()
        self.emit({"event": "start", "locations": bp.GetNumLocations()})
        process = target.GetProcess()
        process.Continue()
        self.flush(process)
        self.out.close()

    def arm_address_breakpoints(self):
        self.arm_extra_breakpoints()
        """Resolve EAR and arm the instruction breakpoints; retried until the
        framework module is mapped."""
        if self.__dict__.get("addr_ready"):
            return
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
                if base_load == lldb.LLDB_INVALID_ADDRESS:
                    return
                import os
                if os.environ.get("CUTOFF_RA_ONLY") is not None \
                        or os.environ.get("CUTOFF_RAWLAT") is not None:
                    # Rescore-arc capture only: arm nothing but the arc bp so
                    # the simulator runs at full speed into the rescore stage.
                    self.ear_base = base_load
                    self.ear_file = base_file
                    if os.environ.get("CUTOFF_RA_ONLY") is not None:
                        ra_pc = base_load + (0x8F8284 - base_file)
                        self.ra_bp = target.BreakpointCreateByAddress(ra_pc)
                        self.ra_bp.SetScriptCallbackFunction("CutoffTrace._ra")
                        if os.environ.get("CUTOFF_LATTICE") is not None:
                            lb_pc = base_load + (0x8F7F2C - base_file)
                            self.lat_bp = target.BreakpointCreateByAddress(
                                lb_pc)
                            self.lat_bp.SetScriptCallbackFunction(
                                "CutoffTrace._lattice")
                        if os.environ.get("CUTOFF_RNN_LAT") is not None:
                            # Minimal RNN+lattice capture: the recurrent-LM
                            # GetArc breakpoint (0x188804) plus the lattice
                            # dump, to recover the realign stage's RNN query
                            # contexts.  The RNN breakpoint starts DISABLED
                            # (the first pass issues thousands of queries and
                            # would never reach the rescore stage under the
                            # debugger); the first lattice event enables it.
                            rnn_pc = base_load + (0x188804 - base_file)
                            self.rnn_bp = target.BreakpointCreateByAddress(
                                rnn_pc)
                            self.rnn_bp.SetScriptCallbackFunction(
                                "CutoffTrace._rnnget")
                            self.rnn_bp.SetEnabled(False)
                        if os.environ.get("CUTOFF_NBEST") is not None:
                            nb_pc = base_load + (0x272528 - base_file)
                            self.nbest_bp = target.BreakpointCreateByAddress(
                                nb_pc)
                            self.nbest_bp.SetScriptCallbackFunction(
                                "CutoffTrace._nbest")
                        if os.environ.get("CUTOFF_COSTOFF") is not None:
                            co_pc = base_load + (0x3E7568 - base_file)
                            self.costoff_bp = \
                                target.BreakpointCreateByAddress(co_pc)
                            self.costoff_bp.SetScriptCallbackFunction(
                                "CutoffTrace._costoff")
                    if os.environ.get("CUTOFF_RAWLAT") is not None:
                        # First-pass raw-lattice capture (gap 1): break at
                        # GetRawLattice (0x3E7568) entry, remember the output
                        # MutableFst<LatticeArc> (x1) and the decoder (x0),
                        # then dump the whole VectorFst at the return address.
                        raw_pc = base_load + (0x3E7568 - base_file)
                        self.rawlat_bp = target.BreakpointCreateByAddress(
                            raw_pc)
                        self.rawlat_bp.SetScriptCallbackFunction(
                            "CutoffTrace._rawlat")
                    self.addr_ready = True
                    return
                if os.environ.get("CUTOFF_LEAN") is not None:
                    self.ac_bp = None
                    self.del_bp = None
                    extra_only = True
                import os as _os
                stage_only = _os.environ.get("CUTOFF_STAGE_ONLY") is not None
                light = _os.environ.get("CUTOFF_LIGHT") is not None
                rescore_only = _os.environ.get("CUTOFF_RESCORE_ONLY") is not None
                entry_pc = base_load + (0x3F2150 - base_file)
                if not stage_only:
                    self.entry_bp = target.BreakpointCreateByAddress(
                        entry_pc)
                    self.entry_bp.SetScriptCallbackFunction(
                        "CutoffTrace._entry")
                else:
                    self.entry_bp = None
                self.stage_bps = []
                for name, off in (("rawlat", 0x3E7568),
                                  ("final", 0x3F1324),
                                  ("rescore", 0x8F7F2C)):
                    bp = target.BreakpointCreateByAddress(
                        base_load + (off - base_file))
                    callback = ("CutoffTrace._stage_rescore"
                                if name == "rescore"
                                else "CutoffTrace._stage")
                    bp.SetScriptCallbackFunction(callback)
                    self.stage_bps.append(bp)
                dump_pc = base_load + (0x3F1774 - base_file)
                self.dump_bp = target.BreakpointCreateByAddress(dump_pc)
                self.dump_bp.SetScriptCallbackFunction(
                    "CutoffTrace._dumptokens")
                fin_pc = base_load + (0x3F1430 - base_file)
                self.fin_bp = target.BreakpointCreateByAddress(fin_pc)
                self.fin_bp.SetScriptCallbackFunction("CutoffTrace._final")
                if not light:
                    nc_pc = base_load + (0x3F023C - base_file)
                    self.nc_bp = target.BreakpointCreateByAddress(nc_pc)
                    self.nc_bp.SetScriptCallbackFunction(
                        "CutoffTrace._neclamp")
                ne_pc = base_load + (0x3EFF48 - base_file)
                self.ne_bp = target.BreakpointCreateByAddress(ne_pc)
                self.ne_bp.SetScriptCallbackFunction("CutoffTrace._nonemit")
                # After ProcessNonemitting builds the per-frame token vector
                # ([decoder+0x70]..[decoder+0x78]), it pops entries from the
                # back.  Dumping the vector gives the exact source-token
                # processing order the runtime uses in the closure stage.
                nv_pc = base_load + (0x3F00C0 - base_file)
                self.nv_bp = target.BreakpointCreateByAddress(nv_pc)
                self.nv_bp.SetScriptCallbackFunction(
                    "CutoffTrace._nonemitvec")
                # Every pop of the closure work vector (0x3f00c8) shows the
                # actual source-token processing order, including entries the
                # closure itself pushed.  Costly, so opt-in.
                import os as _osn
                if _osn.environ.get("CUTOFF_NEPOP") is not None:
                    np_pc = base_load + (0x3F00C8 - base_file)
                    self.npop_bp = target.BreakpointCreateByAddress(np_pc)
                    self.npop_bp.SetScriptCallbackFunction(
                        "CutoffTrace._nonemitpop")
                rnn_pc = base_load + (0x188804 - base_file)
                self.rnn_bp = target.BreakpointCreateByAddress(rnn_pc)
                self.rnn_bp.SetScriptCallbackFunction(
                    "CutoffTrace._rnnget")
                if rescore_only:
                    self.rnn_bp.SetEnabled(False)
                ret_pc = base_load + (0x3F2BE0 - base_file)
                self.ret_bp = target.BreakpointCreateByAddress(ret_pc)
                self.ret_bp.SetScriptCallbackFunction(
                    "CutoffTrace._emret")
                if not light:
                    link_pc = base_load + (0x3F1948 - base_file)
                    self.link_bp = target.BreakpointCreateByAddress(link_pc)
                    self.link_bp.SetScriptCallbackFunction(
                        "CutoffTrace._linkextra")
                prune_pc = base_load + (0x3F17FC - base_file)
                if not stage_only:
                    self.prune_bp = target.BreakpointCreateByAddress(
                        prune_pc)
                    self.prune_bp.SetScriptCallbackFunction(
                        "CutoffTrace._prune")
                else:
                    self.prune_bp = None
                lm_pc = base_load + (0x3F28F4 - base_file)
                if not light:
                    self.lm_bp = target.BreakpointCreateByAddress(lm_pc)
                    self.lm_bp.SetScriptCallbackFunction(
                        "CutoffTrace._lmquery")
                lmret_pc = base_load + (0x3F28F8 - base_file)
                if True:
                    self.lmret_bp = target.BreakpointCreateByAddress(
                        lmret_pc)
                    self.lmret_bp.SetScriptCallbackFunction(
                        "CutoffTrace._lmret")
                flt_pc = base_load + (0x3F2784 - base_file)
                if not stage_only:
                    self.flt_bp = target.BreakpointCreateByAddress(flt_pc)
                    self.flt_bp.SetScriptCallbackFunction(
                        "CutoffTrace._tokenfilter")
                loop_pc = base_load + (0x3F280C - base_file)
                if not stage_only:
                    self.loop_bp = target.BreakpointCreateByAddress(loop_pc)
                    self.loop_bp.SetScriptCallbackFunction(
                        "CutoffTrace._tokloop")
                pre_pc = base_load + (0x3F214C - base_file)
                # pre_count is cheap and is the frontier gate, so it stays
                # armed even in stage-only mode.
                if True:
                    self.pre_bp = target.BreakpointCreateByAddress(pre_pc)
                    self.pre_bp.SetScriptCallbackFunction(
                        "CutoffTrace._pre")
                ac_pc = base_load + (0x3F2870 - base_file)
                if os.environ.get("CUTOFF_LEAN") is None and not rescore_only:
                    self.ac_bp = target.BreakpointCreateByAddress(ac_pc)
                    self.ac_bp.SetScriptCallbackFunction("CutoffTrace._ac")
                if os.environ.get("CUTOFF_GATE") is not None:
                    self.gate_bp = target.BreakpointCreateByAddress(
                        base_load + (0x3F2890 - base_file))
                    self.gate_bp.SetScriptCallbackFunction(
                        "CutoffTrace._gate")
                if os.environ.get("CUTOFF_SEED") is not None:
                    self.seed_bp = target.BreakpointCreateByAddress(
                        base_load + (0x3F2254 - base_file))
                    self.seed_bp.SetScriptCallbackFunction(
                        "CutoffTrace._seed")
                if os.environ.get("CUTOFF_CCAND") is not None:
                    self.ccand_bp = target.BreakpointCreateByAddress(
                        base_load + (0x3F023C - base_file))
                    self.ccand_bp.SetScriptCallbackFunction(
                        "CutoffTrace._ccand")
                if os.environ.get("CUTOFF_CTAG") is not None:
                    self.ctag_bp = target.BreakpointCreateByAddress(
                        base_load + (0x3F0B38 - base_file))
                    self.ctag_bp.SetScriptCallbackFunction(
                        "CutoffTrace._ctag")
                if os.environ.get("CUTOFF_NEWTOK") is not None:
                    self.newtok_bp = target.BreakpointCreateByAddress(
                        base_load + (0x3F02C8 - base_file))
                    self.newtok_bp.SetScriptCallbackFunction(
                        "CutoffTrace._newtok")
                if os.environ.get("CUTOFF_COMPOSE") is not None:
                    self.compose_call_bp = target.BreakpointCreateByAddress(
                        base_load + (0x3F28F4 - base_file))
                    self.compose_call_bp.SetScriptCallbackFunction(
                        "CutoffTrace._lmcall")
                    self.compose_ret_bp = target.BreakpointCreateByAddress(
                        base_load + (0x3F28F8 - base_file))
                    self.compose_ret_bp.SetScriptCallbackFunction(
                        "CutoffTrace._lmcall_ret")
                import os as _osn3
                if _osn3.environ.get("CUTOFF_LATTICE") is not None:
                    lb_pc = base_load + (0x8F7F2C - base_file)
                    self.lat_bp = target.BreakpointCreateByAddress(lb_pc)
                    self.lat_bp.SetScriptCallbackFunction(
                        "CutoffTrace._lattice")
                import os as _osn2
                if _osn2.environ.get("CUTOFF_NBEST") is not None:
                    nb_pc = base_load + (0x272528 - base_file)
                    self.nbest_bp = target.BreakpointCreateByAddress(nb_pc)
                    self.nbest_bp.SetScriptCallbackFunction(
                        "CutoffTrace._nbest")
                if _osn2.environ.get("CUTOFF_COSTOFF") is not None:
                    co_pc = base_load + (0x3E7568 - base_file)
                    self.costoff_bp = target.BreakpointCreateByAddress(co_pc)
                    self.costoff_bp.SetScriptCallbackFunction(
                        "CutoffTrace._costoff")
                del_pc = base_load + (0x3F29A8 - base_file)
                if os.environ.get("CUTOFF_LEAN") is None and not rescore_only:
                    self.del_bp = target.BreakpointCreateByAddress(del_pc)
                    self.del_bp.SetScriptCallbackFunction("CutoffTrace._del")
                self.addr_ready = True
                return
        except Exception:
            pass

    def arm_extra_breakpoints(self):
        if self.__dict__.get("extra_ready"):
            return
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
                if base_load == lldb.LLDB_INVALID_ADDRESS:
                    return
                self.ear_base = base_load
                self.ear_file = base_file
                member_pc = base_load + (0x272528 - base_file)
                target.BreakpointCreateByAddress(member_pc) \
                    .SetScriptCallbackFunction("CutoffTrace._rescore")
                outer_pc = base_load + (0x5EED18 - base_file)
                target.BreakpointCreateByAddress(outer_pc) \
                    .SetScriptCallbackFunction("CutoffTrace._rescore")
                self.extra_ready = True
                return
        except Exception:
            pass

    def flush(self, process):
        self.pending = {}

    def on_hit(self, frame):
        self.arm_address_breakpoints()
        decoder = frame.FindRegister("x0").GetValueAsUnsigned()
        tokens_ptr = frame.FindRegister("x2").GetValueAsUnsigned()
        count_ptr = frame.FindRegister("x3").GetValueAsUnsigned()
        cutoff_ptr = frame.FindRegister("x4").GetValueAsUnsigned()
        lr = frame.FindRegister("x30").GetValueAsUnsigned()
        # GetCutoffHelper has just returned: s0 is its return value (the
        # token-cost filter used by ProcessEmitting at 0x3f272c) and
        # [sp+0xc0] holds the best-token element pointer it wrote.
        extra = {}
        try:
            import struct
            register = frame.FindRegister("s0")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                extra["ret"] = struct.unpack("<f", struct.pack("<I", bits))[0]
            process = frame.GetThread().GetProcess()
            sp = frame.FindRegister("sp").GetValueAsUnsigned()
            error = lldb.SBError()
            raw = process.ReadMemory(sp + 0xc0, 8, error)
            if raw is not None:
                elem = struct.unpack("<Q", raw)[0]
                if elem:
                    node = process.ReadMemory(elem, 24, error)
                    if node is not None:
                        key = struct.unpack("<Q", node[0:8])[0]
                        idx = struct.unpack("<I", node[8:12])[0]
                        extra["best_key"] = key
                        heap = process.ReadMemory(decoder + 0x148, 8, error)
                        if heap is not None:
                            hp = struct.unpack("<Q", heap)[0]
                            cost = process.ReadMemory(
                                hp + idx * 32 + 0xc, 4, error)
                            if cost is not None:
                                extra["best_cost"] = struct.unpack(
                                    "<f", cost)[0]
            for off, name in ((0x108, "seed"), (0x10c, "pos"),
                              (0x104, "mode")):
                error = lldb.SBError()
                raw = process.ReadMemory(decoder + off, 4, error)
                if raw is not None:
                    if name == "seed":
                        extra[name] = struct.unpack("<f", raw)[0]
                    else:
                        extra[name] = struct.unpack("<i", raw)[0]
        except Exception:
            pass
        if lr:
            self.pending[lr] = (count_ptr, cutoff_ptr, decoder, tokens_ptr,
                                extra)
            if lr not in self.return_bps:
                bp = self.debugger.GetSelectedTarget() \
                    .BreakpointCreateByAddress(lr)
                bp.SetScriptCallbackFunction("CutoffTrace._ret")
                self.return_bps[lr] = bp.GetID()
        self.count += 1
        if time.monotonic() > self.deadline:
            self.emit({"event": "done", "frames": self.count})
            self.debugger.GetSelectedTarget().GetProcess().Kill()
        return False

    def compose_hit(self, frame):
        if not self.in_rescore:
            return False
        if self.in_rescore_arcs > 4000:
            return False
        self.in_rescore_arcs += 1
        state = frame.FindRegister("x1").GetValueAsUnsigned() & 0xffffffff
        label = frame.FindRegister("x2").GetValueAsUnsigned() & 0xffffffff
        lr = frame.FindRegister("x30").GetValueAsUnsigned()
        sret = frame.FindRegister("x8").GetValueAsUnsigned()
        self.arc_ret[lr] = (state, label, sret)
        if lr not in self.arc_bps:
            bp = self.debugger.GetSelectedTarget() \
                .BreakpointCreateByAddress(lr)
            bp.SetScriptCallbackFunction("CutoffTrace._rarc_ret")
            self.arc_bps[lr] = bp.GetID()
        return False

    def ra_hit(self, frame):
        ra_limit = int(os.environ.get("CUTOFF_RA_LIMIT") or 400)
        if self.ra_logged >= ra_limit:
            if self.ra_bp is not None:
                self.ra_bp.SetEnabled(False)
            return False
        self.ra_logged += 1
        vals = {}
        for name in ("s8", "s10", "s9"):
            try:
                register = frame.FindRegister(name)
                data = register.GetData()
                if data.IsValid():
                    error = lldb.SBError()
                    bits = data.GetUnsignedInt32(error, 0)
                    import struct
                    vals[name] = struct.unpack(
                        "<f", struct.pack("<I", bits))[0]
            except Exception:
                pass
        label = frame.FindRegister("x25").GetValueAsUnsigned() & 0xffffffff
        ilabel = olabel = nextstate = None
        positions = []
        try:
            process = frame.GetThread().GetProcess()
            arc_ptr = frame.FindRegister("x21").GetValueAsUnsigned()
            if arc_ptr:
                error = lldb.SBError()
                data = process.ReadMemory(arc_ptr, 16, error)
                if error.Success() and data is not None:
                    import struct
                    ilabel, olabel, _w, nextstate = struct.unpack(
                        "<iifi", data)
                    # Compact-lattice arc time positions ([arc+0x10] vector).
                    import struct as _st
                    begins = process.ReadMemory(arc_ptr + 0x10, 8, error)
                    ends = process.ReadMemory(arc_ptr + 0x18, 8, error)
                    if begins is not None and ends is not None:
                        b = _st.unpack("<Q", begins)[0]
                        e = _st.unpack("<Q", ends)[0]
                        if b and e >= b:
                            cnt = min((e - b) // 4, 8)
                            if cnt:
                                rawpos = process.ReadMemory(b, 4 * cnt, error)
                                if rawpos is not None:
                                    positions = list(_st.unpack(
                                        "<%di" % cnt, rawpos))
        except Exception:
            pass
        src32 = None
        dstid = None
        slots = {}
        try:
            import struct as _s2
            sp = frame.FindRegister("sp").GetValueAsUnsigned()
            process = frame.GetThread().GetProcess()
            error = lldb.SBError()
            raw = process.ReadMemory(sp + 0x38, 0x18, error)
            if raw is not None:
                a, b, c, d, e, f = _s2.unpack("<6I", raw)
                slots = {"s38": a, "s3c": b, "s40": c, "s44": d,
                         "s48": e, "s4c": f}
            raw2 = process.ReadMemory(sp + 0x10, 8, error)
            if raw2 is not None:
                slots["srcpair"] = list(_s2.unpack("<ii", raw2))
            else:
                ptr = _u(process, sp + 0x10, 8)
                if ptr:
                    raw3 = process.ReadMemory(ptr, 8, error)
                    if raw3 is not None:
                        slots["srcmem"] = list(_s2.unpack("<ii", raw3))
            raw4 = process.ReadMemory(sp + 0x58, 8, error)
            if raw4 is not None:
                slots["dstpair"] = list(_s2.unpack("<ii", raw4))
        except Exception:
            pass
        try:
            x25 = frame.FindRegister("x25").GetValueAsUnsigned()
            src32 = x25 >> 32
            x0 = frame.FindRegister("x0").GetValueAsUnsigned()
            if x0:
                process = frame.GetThread().GetProcess()
                error = lldb.SBError()
                raw = process.ReadMemory(x0 + 0x18, 4, error)
                if raw is not None:
                    import struct as _st
                    dstid = _st.unpack("<I", raw)[0]
        except Exception:
            pass
        self.emit({"event": "ra", "label": label, "ilabel": ilabel,
                   "olabel": olabel, "next": nextstate,
                   "src32": src32, "dstid": dstid, "slots": slots,
                   "lm": vals.get("s8"),
                   "graph": vals.get("s10"), "acoustic": vals.get("s9"),
                   "x27": frame.FindRegister("x27").GetValueAsUnsigned(),
                   "x28": frame.FindRegister("x28").GetValueAsUnsigned(),
                   "x26": frame.FindRegister("x26").GetValueAsUnsigned(),
                   "positions": positions,
                   "x22": frame.FindRegister("x22").GetValueAsUnsigned(),
                   "x23": frame.FindRegister("x23").GetValueAsUnsigned(),
                   "x24": frame.FindRegister("x24").GetValueAsUnsigned()})
        return False

    def rarc_ret(self, frame):
        pc = frame.GetPC()
        info = self.arc_ret.get(pc)
        if info is None:
            return False
        state, label, sret = info
        arc = None
        try:
            import struct
            process = frame.GetThread().GetProcess()
            if sret:
                error = lldb.SBError()
                data = process.ReadMemory(sret, 16, error)
                if error.Success() and data is not None:
                    ilabel, olabel, weight, nextstate = \
                        struct.unpack("<iifi", data)
                    if 0 <= ilabel <= 2000000:
                        arc = [ilabel, olabel, round(weight, 4),
                               nextstate]
        except Exception:
            pass
        weight = None
        if arc is None:
            try:
                register = frame.FindRegister("s0")
                data = register.GetData()
                if data.IsValid():
                    error = lldb.SBError()
                    bits = data.GetUnsignedInt32(error, 0)
                    import struct
                    weight = struct.unpack("<f", struct.pack("<I", bits))[0]
            except Exception:
                pass
        self.emit({"event": "rarc", "state": state, "label": label,
                   "arc": arc, "weight": weight})
        return False

    def name_hit(self, frame):
        if self.names_logged < 20:
            self.emit({"event": "name",
                       "func": frame.GetFunctionName() or ""})
            self.names_logged += 1
        return False

    def rescore_hit(self, frame):
        self.in_rescore = True
        # Reset the QNN capture counters so the rescoring phase's msg_output
        # calls (unit/score) are recorded rather than consumed by the first
        # pass.
        if not getattr(self, "_rescore_reset", False):
            self._rescore_reset = True
            self.bnns_seen = {}
        if getattr(self, "rnn_bp", None) is not None:
            self.rnn_bp.SetEnabled(True)
        if self.__dict__.get("compose_bp") is None:
            try:
                compose_pc = self.ear_base + (0x3EE764 - self.ear_file)
                self.compose_bp = self.debugger.GetSelectedTarget() \
                    .BreakpointCreateByAddress(compose_pc)
                self.compose_bp.SetScriptCallbackFunction(
                    "CutoffTrace._compose")
                ra_pc = self.ear_base + (0x8F8284 - self.ear_file)
                self.ra_bp = self.debugger.GetSelectedTarget() \
                    .BreakpointCreateByAddress(ra_pc)
                self.ra_bp.SetScriptCallbackFunction("CutoffTrace._ra")
            except Exception:
                self.compose_bp = None
        if self.rescore_hits_logged < 4:
            self.rescore_hits_logged += 1
            self.emit({"event": "rescore_start",
                       "func": (frame.GetFunctionName() or "")[:80]})
        return False

    def entry_hit(self, frame):
        import struct
        process = frame.GetThread().GetProcess()
        decoder = frame.FindRegister("x20").GetValueAsUnsigned()
        def f32(addr):
            error = lldb.SBError()
            data = process.ReadMemory(addr, 4, error)
            if not error.Success() or data is None:
                return None
            return struct.unpack("<f", data)[0]
        def i32(addr):
            error = lldb.SBError()
            data = process.ReadMemory(addr, 4, error)
            if not error.Success() or data is None:
                return None
            return struct.unpack("<i", data)[0]
        cutoff = None
        try:
            register = frame.FindRegister("s0")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                cutoff = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        self.pe_logged = getattr(self, "pe_logged", 0) + 1
        if self.pe_logged > 200:
            return False
        sp_reg = frame.FindRegister("sp").GetValueAsUnsigned() or 0
        count = None
        x5 = None
        adaptive = None
        if sp_reg:
            error = lldb.SBError()
            data = process.ReadMemory(sp_reg + 0xb0, 8, error)
            if error.Success() and data is not None:
                count = struct.unpack("<Q", data)[0]
            adaptive = f32(sp_reg + 0xbc)
            error = lldb.SBError()
            data = process.ReadMemory(sp_reg + 0xc0, 8, error)
            if error.Success() and data is not None:
                x5 = struct.unpack("<Q", data)[0]
        self.emit({"event": "pe_entry", "cutoff": cutoff,
                   "count": count, "adaptive": adaptive, "x5": x5,
                   "seed": f32(decoder + 0x108) if decoder else None,
                   "seed2": f32(decoder + 0x110) if decoder else None,
                   "flag": i32(decoder + 0x104) if decoder else None,
                   "lm_limit": i32(decoder + 0x10c) if decoder else None,
                   "beam_field": f32(decoder + 0xd0) if decoder else None,
                   "gate_ptr": _u(process, decoder + 0x118, 8)
                   if decoder else None,
                   "cache_ptr": _u(process, decoder + 0x100, 8)
                   if decoder else None})
        return False

    def final_hit(self, frame):
        import struct
        process = frame.GetThread().GetProcess()
        try:
            state = frame.FindRegister("x1").GetValueAsUnsigned() & 0xffffffff
        except Exception:
            state = None
        weight = None
        try:
            register = frame.FindRegister("s0")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                weight = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        self.fin_logged = getattr(self, "fin_logged", 0) + 1
        if self.fin_logged > 400:
            return False
        self.emit({"event": "lmfinal", "state": state, "weight": weight})
        return False

    def neclamp_hit(self, frame):
        import struct
        def sreg(name):
            try:
                register = frame.FindRegister(name)
                data = register.GetData()
                if not data.IsValid():
                    return None
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                return struct.unpack("<f", struct.pack("<I", bits))[0]
            except Exception:
                return None
        self.nc_logged = getattr(self, "nc_logged", 0) + 1
        if self.nc_logged > 30000:
            return False
        self.emit({"event": "neclamp", "cand": sreg("s10"),
                   "bound": sreg("s8")})
        return False

    def nonemitvec_hit(self, frame):
        import struct
        import os as _osv
        if _osv.environ.get("CUTOFF_LIGHT") is not None:
            return False
        self.nv_logged = getattr(self, "nv_logged", 0) + 1
        if self.nv_logged > 200:
            if getattr(self, "nv_bp", None) is not None:
                self.nv_bp.SetEnabled(False)
            return False
        try:
            process = frame.GetThread().GetProcess()
            decoder = frame.FindRegister("x20").GetValueAsUnsigned()
            end = frame.FindRegister("x8").GetValueAsUnsigned()
            error = lldb.SBError()
            raw = process.ReadMemory(decoder + 0x70, 16, error)
            start = struct.unpack("<Q", raw[0:8])[0]
            heap_raw = process.ReadMemory(decoder + 0x148, 8, error)
            heap = struct.unpack("<Q", heap_raw[0:8])[0]
            n = (end - start) // 16 if end >= start else 0
            order = []
            for i in range(min(n, 400)):
                data = process.ReadMemory(start + i * 16, 16, error)
                if data is None:
                    break
                key = struct.unpack("<Q", data[0:8])[0]
                idx = struct.unpack("<I", data[8:12])[0]
                cost = None
                if heap:
                    cr = process.ReadMemory(heap + idx * 32 + 0xc, 4, error)
                    if cr is not None:
                        cost = struct.unpack("<f", cr[0:4])[0]
                order.append([key >> 32, key & 0xffffffff, cost])
            self.emit({"event": "nevec", "n": n, "seq": self.nv_logged,
                       "order": order})
        except Exception as error:
            self.emit({"event": "error", "message": str(error)})
        return False

    def lattice_entry_hit(self, frame):
        # The first rescore lattice event enables the deferred RNN capture
        # (CUTOFF_RNN_LAT): only post-first-pass queries are recorded.
        if getattr(self, "rnn_bp", None) is not None \
                and not self.rnn_bp.IsEnabled():
            self.rnn_bp.SetEnabled(True)
        self.lat_pending = getattr(self, "lat_pending", {})
        self.lat_bps = getattr(self, "lat_bps", {})
        self.lat_calls = getattr(self, "lat_calls", 0) + 1
        try:
            x2 = frame.FindRegister("x2").GetValueAsUnsigned()
            x3 = frame.FindRegister("x3").GetValueAsUnsigned()
            lr = frame.FindRegister("x30").GetValueAsUnsigned()
        except Exception:
            return False
        if lr:
            # The same function is called repeatedly (once per rescored
            # lattice/segment), so pending entries must queue per return
            # address instead of overwriting each other.
            self.lat_pending.setdefault(lr, []).append(
                (x2, x3, self.lat_calls))
            try:
                process = frame.GetThread().GetProcess()
                pre = self._dump_lattice(process, x2)
                self.emit({"event": "lattice_in",
                           "call": self.lat_calls, "n": len(pre),
                           "states": pre})
            except Exception as error:
                self.emit({"event": "error", "message": str(error)})
            if lr not in self.lat_bps:
                bp = self.debugger.GetSelectedTarget() \
                    .BreakpointCreateByAddress(lr)
                bp.SetScriptCallbackFunction("CutoffTrace._latticeret")
                self.lat_bps[lr] = bp
        return False

    def _dump_lattice(self, process, addr):
        import struct
        if not addr:
            return []
        error = lldb.SBError()
        impl = _u(process, addr + 8, 8)
        if not impl:
            return []
        base = impl + 0x40
        sstart = _u(process, base, 8)
        send = _u(process, base + 8, 8)
        self.lat_dbg = [addr, impl, base, sstart, send]
        count = min((send - sstart) // 8 if send >= sstart else 0, 400)
        states = []
        for i in range(count):
            stateptr = _u(process, sstart + i * 8, 8)
            if not stateptr:
                states.append(None)
                continue
            astart = _u(process, stateptr + 0x30, 8)
            aend = _u(process, stateptr + 0x38, 8)
            na = min((aend - astart) // 48 if aend >= astart else 0, 64)
            arcs = []
            raw = process.ReadMemory(astart, 48 * na, error) \
                if astart and na else None
            if raw is not None:
                for k in range(na):
                    base = k * 48
                    il, ol, w1, w2 = struct.unpack(
                        "<iiff", raw[base:base + 16])
                    sstrt = struct.unpack(
                        "<Q", raw[base + 0x10:base + 0x18])[0]
                    endp = struct.unpack(
                        "<Q", raw[base + 0x18:base + 0x20])[0]
                    nx = struct.unpack(
                        "<i", raw[base + 0x28:base + 0x2c])[0]
                    slen = max(0, (endp - sstrt) // 4) \
                        if endp >= sstrt else 0
                    ids = None
                    if os.environ.get("CUTOFF_LAT_IDS") is not None \
                            and slen > 0 and slen <= 4096:
                        blob = process.ReadMemory(sstrt, slen * 4, error)
                        if blob:
                            ids = list(struct.unpack(
                                "<" + "i" * slen, blob))
                    # CUTOFF_LAT_FULLPREC=1 emits raw fp32 values instead of
                    # 4-decimal rounding (needed to close the realign w1
                    # per-arc constant to bit level).
                    prec = 8 if os.environ.get(
                        "CUTOFF_LAT_FULLPREC") else 4
                    arcs.append([il, ol, round(w1, prec), round(w2, prec),
                                 nx, slen, ids])
            fw = process.ReadMemory(stateptr, 8, error)
            final = list(struct.unpack("<ff", fw)) if fw else None
            states.append({"arcs": arcs, "final": final})
        return states

    def lattice_ret_hit(self, frame):
        pc = frame.GetPC()
        pending = getattr(self, "lat_pending", {})
        queue = pending.get(pc)
        if not queue:
            return False
        addr, inaddr, call_idx = queue.pop(0)
        out_states = []
        in_states = []
        ret_states = []
        try:
            process = frame.GetThread().GetProcess()
            out_states = self._dump_lattice(process, addr)
            in_states = self._dump_lattice(process, inaddr)
            try:
                x0 = frame.FindRegister("x0").GetValueAsUnsigned()
                if x0 and x0 != addr and x0 != inaddr:
                    ret_states = self._dump_lattice(process, x0)
            except Exception:
                ret_states = []
        except Exception as error:
            self.emit({"event": "error", "message": str(error)})
        self.emit({"event": "lattice", "call": call_idx,
                   "n": len(out_states),
                   "ptr": getattr(self, "lat_dbg", None),
                   "states": out_states,
                   "in_n": len(in_states), "in_states": in_states,
                   "ret_n": len(ret_states), "ret_states": ret_states})
        return False

    def nbest_entry_hit(self, frame):
        self.nbest_pending = getattr(self, "nbest_pending", {})
        self.nbest_bps = getattr(self, "nbest_bps", {})
        try:
            regs = {}
            for name_r in ("x0", "x1", "x2", "x3", "x4", "x5", "x6",
                           "x7"):
                regs[name_r] = frame.FindRegister(name_r) \
                    .GetValueAsUnsigned()
            lr = frame.FindRegister("x30").GetValueAsUnsigned()
        except Exception:
            return False
        if lr:
            try:
                sp = frame.FindRegister("sp").GetValueAsUnsigned()
                process = frame.GetThread().GetProcess()
                import struct
                error = lldb.SBError()
                raw = process.ReadMemory(sp, 0x40, error)
                stack = list(struct.unpack("<8Q", raw)) if raw else []
            except Exception:
                stack = []
            self.nbest_pending.setdefault(lr, []).append((regs, stack))
            if lr not in self.nbest_bps:
                bp = self.debugger.GetSelectedTarget() \
                    .BreakpointCreateByAddress(lr)
                bp.SetScriptCallbackFunction("CutoffTrace._nbestret")
                self.nbest_bps[lr] = bp
        return False

    def nbest_ret_hit(self, frame):
        pc = frame.GetPC()
        pending = getattr(self, "nbest_pending", {})
        queue = pending.get(pc)
        if not queue:
            return False
        regs, stack = queue.pop(0)
        lat_addr = regs.get("x5", 0)
        vec_addr = regs.get("x6", 0)
        import struct
        scores = []
        floats = []
        states = []
        cand = {}
        vecs = {}
        try:
            process = frame.GetThread().GetProcess()
            error = lldb.SBError()
            # Try every saved argument register as a possible
            # VectorFst<CompactLatticeArc>; keep the first that parses
            # into a plausible state list.
            for name_r, val in regs.items():
                if not val:
                    continue
                try:
                    st = self._dump_lattice(process, val)
                except Exception:
                    st = []
                if st and all(s is not None for s in st):
                    cand[name_r] = st
                # Also try the value as a std::vector<float> (begin/end/cap).
                try:
                    b = _u(process, val, 8)
                    e = _u(process, val + 8, 8)
                    if b and e >= b and 0 < (e - b) <= 4096:
                        n = (e - b) // 4
                        raw = process.ReadMemory(b, 4 * n, error)
                        if raw is not None:
                            vals = list(struct.unpack("<%df" % n, raw))
                            if all(abs(v) < 1e6 for v in vals):
                                vecs[name_r] = [round(v, 4)
                                                for v in vals]
                except Exception:
                    pass
            if cand:
                # Prefer the documented argument register.
                pick = None
                for name_r in ("x5", "x1", "x2", "x3", "x4", "x0",
                               "x6", "x7"):
                    if name_r in cand:
                        pick = name_r
                        break
                if pick is None:
                    pick = sorted(cand)[0]
                states = cand[pick]
            start = _u(process, vec_addr, 8) if vec_addr else 0
            end = _u(process, vec_addr + 8, 8) if vec_addr else 0
            if start and end >= start and (end - start) <= 4096:
                count = min((end - start) // 4, 32)
                raw = process.ReadMemory(start, 4 * count, error)
                if raw is not None:
                    scores = [round(v, 4) for v in struct.unpack(
                        "<%df" % count, raw)]
            for slot in stack:
                if not slot or slot < 0x100000000:
                    continue
                raw = process.ReadMemory(slot, 4, error)
                if raw is not None:
                    floats.append(round(struct.unpack("<f", raw)[0], 4))
        except Exception:
            pass
        self.emit({"event": "nbest", "scores": scores,
                   "out": floats, "n": len(states),
                   "cand": {k: len(v) for k, v in cand.items()},
                   "vecs": vecs, "states": states})
        return False

    def costoff_hit(self, frame):
        import struct
        self.costoff_logged = getattr(self, "costoff_logged", 0) + 1
        if self.costoff_logged > 8:
            if getattr(self, "costoff_bp", None) is not None:
                self.costoff_bp.SetEnabled(False)
            return False
        try:
            process = frame.GetThread().GetProcess()
            this = frame.FindRegister("x0").GetValueAsUnsigned()
            error = lldb.SBError()
            probes = {}
            for off in (0x10, 0x50, 0xb0, 0xd8, 0x2a8, 0x2d8):
                begin = _u(process, this + off, 8)
                end = _u(process, this + off + 8, 8)
                if not begin or not end or end < begin:
                    continue
                if (end - begin) > 65536:
                    continue
                n = min((end - begin) // 8, 64)
                if n <= 0:
                    continue
                raw = process.ReadMemory(begin, 8 * n, error)
                if raw is None:
                    continue
                probes[hex(off)] = [round(v, 6) for v in struct.unpack(
                    "<%df" % (2 * n), raw)][:12]
            if self.costoff_logged == 1:
                raw = process.ReadMemory(this, 0x400, error)
                if raw is not None:
                    probes["raw"] = [
                        "0x%x" % struct.unpack_from("<Q", raw, i)[0]
                        for i in range(0, 0x400, 8)]
            self.emit({"event": "costoff", "this": this, "probes": probes})
        except Exception as error:
            self.emit({"event": "error", "message": str(error)})
        return False

    def rawlat_hit(self, frame):
        # GetRawLattice(this=x0, ofst=x1, cache=x2, trans_model=x3) — the
        # output VectorFst<LatticeArc> is fully built at the return address.
        self.rawlat_calls = getattr(self, "rawlat_calls", 0) + 1
        self.rawlat_pending = getattr(self, "rawlat_pending", {})
        self.rawlat_bps = getattr(self, "rawlat_bps", {})
        if self.rawlat_calls > 2:
            if getattr(self, "rawlat_bp", None) is not None:
                self.rawlat_bp.SetEnabled(False)
            return False
        try:
            this = frame.FindRegister("x0").GetValueAsUnsigned()
            ofst = frame.FindRegister("x1").GetValueAsUnsigned()
            lr = frame.FindRegister("x30").GetValueAsUnsigned()
        except Exception:
            return False
        if not ofst or not lr:
            return False
        self.rawlat_pending.setdefault(lr, []).append((this, ofst))
        if lr not in self.rawlat_bps:
            bp = self.debugger.GetSelectedTarget() \
                .BreakpointCreateByAddress(lr)
            bp.SetScriptCallbackFunction("CutoffTrace._rawlatret")
            self.rawlat_bps[lr] = bp
        return False

    def _dump_raw_lattice(self, process, fst_addr, max_states=30000,
                          max_arcs=256):
        import struct
        error = lldb.SBError()
        impl = _u(process, fst_addr + 8, 8)
        if not impl:
            return None
        base = impl + 0x40
        sstart = _u(process, base, 8)
        send = _u(process, base + 8, 8)
        start = _u(process, impl + 0x58, 4)
        if not sstart or send < sstart:
            return None
        count = min((send - sstart) // 8, max_states)
        # Bulk-read the state pointer array.
        ptrs = []
        raw = process.ReadMemory(sstart, 8 * count, error)
        if raw is not None:
            ptrs = list(struct.unpack("<%dQ" % count, raw))
        states = []
        truncated = 0
        arc_total = 0
        for index, stateptr in enumerate(ptrs):
            if not stateptr:
                states.append(None)
                continue
            header = process.ReadMemory(stateptr, 0x28, error)
            if header is None:
                states.append(None)
                continue
            final = list(struct.unpack("<ff", header[0:8]))
            astart = struct.unpack("<Q", header[0x18:0x20])[0]
            aend = struct.unpack("<Q", header[0x20:0x28])[0]
            arcs = []
            if astart and aend >= astart:
                na = (aend - astart) // 20
                if na > max_arcs:
                    truncated += 1
                    na = max_arcs
                blob = process.ReadMemory(astart, 20 * na, error)
                if blob is not None:
                    for k in range(na):
                        off = k * 20
                        il, ol = struct.unpack("<ii",
                                               blob[off:off + 8])
                        w1, w2 = struct.unpack("<ff",
                                               blob[off + 8:off + 16])
                        nx = struct.unpack("<i",
                                           blob[off + 16:off + 20])[0]
                        arcs.append([il, ol, w1, w2, nx])
                        arc_total += 1
            states.append({"final": final, "arcs": arcs})
        return {"start": start, "n": len(states), "arcs": arc_total,
                "trunc": truncated, "states": states}

    def rawlat_ret_hit(self, frame):
        pc = frame.GetPC()
        pending = getattr(self, "rawlat_pending", {})
        queue = pending.get(pc)
        if not queue:
            return False
        this, ofst = queue.pop(0)
        try:
            process = frame.GetThread().GetProcess()
            lattice = self._dump_raw_lattice(process, ofst)
            import struct
            # [decoder+0xfc] is the olabel that GetRawLattice rewrites to 0.
            marker = _u(process, this + 0xfc, 4) if this else None
            self.emit({"event": "rawlat", "this": this, "ofst": ofst,
                       "marker": marker, "lat": lattice})
        except Exception as error:
            self.emit({"event": "error", "message": str(error)})
        return False

    def nonemitpop_hit(self, frame):
        import struct
        self.npop_logged = getattr(self, "npop_logged", 0) + 1
        if self.npop_logged > 40000:
            if getattr(self, "npop_bp", None) is not None:
                self.npop_bp.SetEnabled(False)
            return False
        try:
            process = frame.GetThread().GetProcess()
            x8 = frame.FindRegister("x8").GetValueAsUnsigned()
            decoder = frame.FindRegister("x20").GetValueAsUnsigned()
            if not x8:
                return False
            error = lldb.SBError()
            data = process.ReadMemory(x8 - 16, 16, error)
            if data is None:
                return False
            key = struct.unpack("<Q", data[0:8])[0]
            idx = struct.unpack("<I", data[8:12])[0]
            cost = None
            heap = _u(process, decoder + 0x148, 8) if decoder else None
            if heap:
                cr = process.ReadMemory(heap + idx * 32 + 0xc, 4, error)
                if cr is not None:
                    cost = struct.unpack("<f", cr[0:4])[0]
            self.emit({"event": "nepop", "key": key,
                       "lm": key >> 32, "state": key & 0xffffffff,
                       "cost": cost})
        except Exception as error:
            self.emit({"event": "error", "message": str(error)})
        return False

    def nonemit_entry_hit(self, frame):
        import struct
        value = None
        try:
            register = frame.FindRegister("s0")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                value = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        try:
            frame_index = frame.FindRegister("x1").GetValueAsUnsigned() & 0xffffffff
        except Exception:
            frame_index = None
        self.ne_logged = getattr(self, "ne_logged", 0) + 1
        if self.ne_logged > 400:
            return False
        extra = {}
        try:
            decoder = frame.FindRegister("x0").GetValueAsUnsigned()
            process = frame.GetThread().GetProcess()
            for off in (0x127, 0x105, 0x110, 0x124):
                error = lldb.SBError()
                raw = process.ReadMemory(decoder + off, 1 if off == 0x127
                                         else 4, error)
                if error.Success() and raw is not None:
                    if off == 0x127:
                        extra["f127"] = raw[0]
                    else:
                        import struct
                        extra["x%x" % off] = struct.unpack("<f", raw)[0] \
                            if off in (0x110,) else int.from_bytes(
                                raw, "little")
        except Exception:
            pass
        self.emit({"event": "nonemit", "frame": frame_index,
                   "bound": value, "extra": extra,
                   "list": self._peek_list(frame)})
        return False

    def _peek_list(self, frame, cap=400):
        import struct
        order = []
        try:
            decoder = frame.FindRegister("x0").GetValueAsUnsigned()
            if not decoder:
                return order
            process = frame.GetThread().GetProcess()
            error = lldb.SBError()
            node = _u(process, decoder + 0x8, 8)
            heap = _u(process, decoder + 0x148, 8)
            seen = 0
            while node and seen < cap:
                data = process.ReadMemory(node, 24, error)
                if data is None:
                    break
                key = struct.unpack("<Q", data[0:8])[0]
                idx = struct.unpack("<I", data[8:12])[0]
                cost = None
                if heap:
                    cr = process.ReadMemory(heap + idx * 32 + 0xc, 4, error)
                    if cr is not None:
                        cost = struct.unpack("<f", cr[0:4])[0]
                order.append([key >> 32, key & 0xffffffff, cost])
                node = struct.unpack("<Q", data[16:24])[0]
                seen += 1
        except Exception:
            pass
        return order

    def nnlmword_dump(self, frame):
        if getattr(self, "nnlm_dumped", False):
            return
        try:
            import struct
            process = frame.GetThread().GetProcess()
            this = frame.FindRegister("x0").GetValueAsUnsigned()
            extra = {}
            try:
                error2 = lldb.SBError()
                raw2 = process.ReadMemory(this + 0x18, 16, error2)
                if error2.Success() and raw2 is not None:
                    extra["oov_word"] = struct.unpack_from("<i", raw2, 4)[0]
                    extra["oov_bias"] = struct.unpack_from("<f", raw2, 8)[0]
            except Exception:
                pass
            nw = lldb.SBError()
            data = process.ReadMemory(this + 0x10, 8, nw)
            if not nw.Success() or data is None:
                return
            nw_ptr = struct.unpack("<Q", data)[0]
            hdr = lldb.SBError()
            blob = process.ReadMemory(nw_ptr + 0x18, 0xb8 - 0x18 + 8, hdr)
            if not hdr.Success() or blob is None:
                return
            table = struct.unpack_from("<Q", blob, 0x18 - 0x18)[0]
            size = struct.unpack_from("<Q", blob, 0x20 - 0x18)[0]
            default = struct.unpack_from("<i", blob, 0xb0 - 0x18)[0]
            self.nnlm_dumped = True
            wanted = [16927, 16928, 16929, 16930, 16931, 16932, 16933, 16937,
                      16938, 16950, 16954, 16955, 16956, 16957, 1215, 959,
                      122593, 372550, 346357, 66901, 794, 50728, 2884,
                      3970, 21577, 18793, 545, 54, 55, 26, 30]
            entries = {}
            for label in wanted:
                if 0 <= label < size:
                    error = lldb.SBError()
                    raw = process.ReadMemory(table + label * 4, 4, error)
                    if error.Success() and raw is not None:
                        entries[label] = struct.unpack("<i", raw)[0]
            self.emit({"event": "nnlmword", "size": size,
                       "default": default, "table": table,
                       "entries": entries, "extra": extra})
        except Exception as error:
            self.emit({"event": "error", "message": str(error)})

    def rnnget_hit(self, frame):
        if os.environ.get("CUTOFF_NNLM") is not None:
            self.nnlmword_dump(frame)
        try:
            state = frame.FindRegister("x1").GetValueAsUnsigned() & 0xffffffff
            label = frame.FindRegister("x2").GetValueAsUnsigned() & 0xffffffff
            oarc = frame.FindRegister("x3").GetValueAsUnsigned()
            rn_this = frame.FindRegister("x0").GetValueAsUnsigned()
            lr = frame.FindRegister("x30").GetValueAsUnsigned()
        except Exception:
            return False
        self.rnn_logged = getattr(self, "rnn_logged", 0) + 1
        if self.rnn_logged > 200000:
            return False
        # RecurrentNeuralDeterministicFst keeps a vector<int> context per
        # state at [this+0x50] + state*24 (GetArc disassembly 0x18883c);
        # reading it here recovers the exact query context.
        context = None
        if os.environ.get("CUTOFF_RNN_CTX") is not None and rn_this:
            import struct
            process = frame.GetThread().GetProcess()
            error = lldb.SBError()
            table = _u(process, rn_this + 0x50, 8)
            if table:
                entry = _u(process, table + state * 24, 8)
                if entry:
                    begin = _u(process, table + state * 24, 8)
                    endp = _u(process, table + state * 24 + 8, 8)
                    if begin and endp and 0 < (endp - begin) // 4 <= 16:
                        blob = process.ReadMemory(
                            begin, (endp - begin), error)
                        if blob:
                            context = list(struct.unpack(
                                "<" + "i" * ((endp - begin) // 4), blob))
        self.rnn_ctx = getattr(self, "rnn_ctx", {})
        self.rnn_ctx[lr] = context
        self.rnn_ret = getattr(self, "rnn_ret", {})
        self.rnn_ret[lr] = (state, label, oarc)
        if not hasattr(self, "rnn_ret_bps"):
            self.rnn_ret_bps = {}
        if lr not in self.rnn_ret_bps:
            bp = self.debugger.GetSelectedTarget() \
                .BreakpointCreateByAddress(lr)
            bp.SetScriptCallbackFunction("CutoffTrace._rnnret")
            self.rnn_ret_bps[lr] = bp
        return False

    def rnnret_hit(self, frame):
        pc = frame.GetPC()
        info = getattr(self, "rnn_ret", {}).get(pc)
        if info is None:
            return False
        self.rnn_ret[pc] = None
        import struct
        process = frame.GetThread().GetProcess()
        state, label, oarc = info
        ok = frame.FindRegister("x0").GetValueAsUnsigned() & 0xff
        weight = nxt = None
        if ok and oarc:
            error = lldb.SBError()
            data = process.ReadMemory(oarc, 16, error)
            if error.Success() and data is not None:
                il, ol, w, ns = struct.unpack("<iifi", data)
                weight, nxt = w, ns
        self.emit({"event": "rnnget", "state": state, "label": label,
                   "ok": ok, "weight": weight, "next": nxt,
                   "ctx": getattr(self, "rnn_ctx", {}).pop(pc, None)})
        return False

    def emret_hit(self, frame):
        import struct
        value = None
        try:
            register = frame.FindRegister("s9")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                value = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        self.emret_logged = getattr(self, "emret_logged", 0) + 1
        if self.emret_logged > 400:
            return False
        # Dump the token list ProcessNonemitting will walk ([decoder+8]).
        order = []
        seen = 0
        import os as _ose
        try:
            if _ose.environ.get("CUTOFF_LIGHT") is not None:
                raise StopIteration
            process = frame.GetThread().GetProcess()
            decoder = frame.FindRegister("x20").GetValueAsUnsigned()
            error = lldb.SBError()
            node = _u(process, decoder + 0x8, 8)
            heap = _u(process, decoder + 0x148, 8)
            seen = 0
            while node and seen < 400:
                data = process.ReadMemory(node, 24, error)
                if data is None:
                    break
                key = struct.unpack("<Q", data[0:8])[0]
                idx = struct.unpack("<I", data[8:12])[0]
                cost = None
                if heap:
                    cr = process.ReadMemory(heap + idx * 32 + 0xc, 4, error)
                    if cr is not None:
                        cost = struct.unpack("<f", cr[0:4])[0]
                order.append([key >> 32, key & 0xffffffff, cost])
                node = struct.unpack("<Q", data[16:24])[0]
                seen += 1
        except Exception:
            pass
        self.emit({"event": "emret", "value": value, "n": seen,
                   "order": order})
        return False

    def bnns_hit(self, frame):
        if not hasattr(self, "bnns_seen"):
            self.bnns_seen = {}
        import struct
        import os
        process = frame.GetThread().GetProcess()
        count = frame.FindRegister("x3").GetValueAsUnsigned() & 0xffffffff
        if count not in (2, 3):
            # Acoustic-model graphs execute with many arguments (the runtime's
            # conformer call has 26).  Log their tensor sizes and, for a small
            # budget, the full tensors so the AM input assembly can be
            # compared with ours.
            if os.environ.get("CUTOFF_NO_AM") is not None:
                return False
            n = self.bnns_seen.get(count, 0)
            if n >= 400:
                return False
            self.bnns_seen[count] = n + 1
            args = frame.FindRegister("x4").GetValueAsUnsigned()
            entries = []
            if args:
                error = lldb.SBError()
                data = process.ReadMemory(args, count * 16, error)
                if error.Success() and data is not None:
                    import base64 as _b64
                    for i in range(count):
                        pointer, size = struct.unpack_from(
                            "<QQ", data, i * 16)
                        entry = {"i": i, "size": size}
                        if pointer and 0 < size <= 1 << 26:
                            e2 = lldb.SBError()
                            sample = process.ReadMemory(
                                pointer, min(size, 256), e2)
                            if e2.Success() and sample is not None:
                                vals = struct.unpack(
                                    "<%df" % (len(sample) // 4),
                                    sample[: len(sample) // 4 * 4],
                                )
                                entry["first"] = [
                                    round(v, 5) for v in vals[:8]]
                            if size <= 16384:
                                e3 = lldb.SBError()
                                blob = process.ReadMemory(pointer, size, e3)
                                if e3.Success() and blob is not None:
                                    entry["hex"] = _b64.b64encode(
                                        blob).decode()
                            # Full float bit-pattern checksum for every arg
                            # (incl. the >16KB attention caches) so local vs
                            # runtime AM inputs can be diffed chunk-by-chunk.
                            if size <= 1 << 22:
                                e4 = lldb.SBError()
                                full = process.ReadMemory(pointer, size, e4)
                                if e4.Success() and full is not None:
                                    n4 = len(full) // 4
                                    fl = struct.unpack(
                                        "<%df" % n4, full[: n4 * 4])
                                    s = 0
                                    for v in fl:
                                        s = (s + struct.unpack(
                                            "<I", struct.pack("<f", v))[0]
                                        ) & 0xffffffff
                                    entry["cs"] = s
                        entries.append(entry)
            self.emit({"event": "bnnsx", "count": count,
                       "args": entries})
            # Arm a return breakpoint so the output buffers can be sampled
            # after the execute completes (outputs are among the same
            # argument tensors; at entry they still hold the previous call's
            # contents).
            lr = frame.FindRegister("x30").GetValueAsUnsigned()
            if lr and args and n < 40:
                self.bnns_args = getattr(self, "bnns_args", {})
                self.bnns_args[lr] = (args, count)
                if lr not in getattr(self, "bnns_ret_bps", {}):
                    bp = self.debugger.GetSelectedTarget() \
                        .BreakpointCreateByAddress(lr)
                    bp.SetScriptCallbackFunction("CutoffTrace._bnnsx_ret")
                    if not hasattr(self, "bnns_ret_bps"):
                        self.bnns_ret_bps = {}
                    self.bnns_ret_bps[lr] = bp.GetID()
            return False
        n = self.bnns_seen.get(count, 0)
        if n >= 4000:
            return False
        self.bnns_seen[count] = n + 1
        # Lazy output read: the previous msg_output call's score buffer is
        # stable by now.
        prev = getattr(self, "qnn_pending", None)
        prev_score = None
        if prev is not None:
            ptr, size = prev
            if ptr and 0 < size <= 64:
                e0 = lldb.SBError()
                blob = process.ReadMemory(ptr, size, e0)
                if e0.Success() and blob is not None:
                    import base64 as _b64
                    prev_score = _b64.b64encode(blob).decode()
            self.qnn_pending = None
        args = frame.FindRegister("x4").GetValueAsUnsigned()
        out = []
        if args:
            error = lldb.SBError()
            data = process.ReadMemory(args, count * 16, error)
            if error.Success() and data is not None:
                for i in range(count):
                    pointer, size = struct.unpack_from("<QQ", data, i * 16)
                    if pointer and size == 0:
                        # Union member: BNNSTensor* (tensor argument mode).
                        e3 = lldb.SBError()
                        tdata = process.ReadMemory(pointer, 160, e3)
                        if e3.Success() and tdata is not None:
                            dptr = struct.unpack_from("<Q", tdata, 136)[0]
                            dsize = struct.unpack_from("<Q", tdata, 144)[0]
                            if dptr and dsize == 0:
                                dsize = 1024
                            pointer, size = dptr, dsize
                    if pointer and 0 < size <= 65536:
                        e2 = lldb.SBError()
                        blob = process.ReadMemory(pointer, min(size, 4096), e2)
                        out.append({
                            "i": i, "size": size,
                            "hex": blob.hex() if e2.Success() and blob
                            else None,
                        })
                    else:
                        out.append({"i": i, "size": size, "hex": None})
        if count == 2 and os.environ.get("CUTOFF_QCTX") is not None:
            try:
                t2 = getattr(self, "qctx_logged", 0) + 1
                self.qctx_logged = t2
                if t2 <= 4000:
                    import struct as _st
                    entries = []
                    error = lldb.SBError()
                    data = process.ReadMemory(args, count * 16, error)
                    if error.Success() and data is not None:
                        for i in range(count):
                            pointer, size = _st.unpack_from(
                                "<QQ", data, i * 16)
                            if pointer and size == 0:
                                e3 = lldb.SBError()
                                tdata = process.ReadMemory(pointer, 160, e3)
                                if e3.Success() and tdata is not None:
                                    dptr = _st.unpack_from(
                                        "<Q", tdata, 136)[0]
                                    dsize = _st.unpack_from(
                                        "<Q", tdata, 144)[0]
                                    pointer, size = dptr, dsize
                            if pointer and 0 < size <= 4096:
                                e2 = lldb.SBError()
                                blob = process.ReadMemory(pointer, size, e2)
                                if e2.Success() and blob is not None:
                                    entries.append([
                                        i, size,
                                        list(_st.unpack(
                                            "<%df" % (len(blob) // 4),
                                            blob[: len(blob) // 4 * 4]))])
                    self.emit({"event": "qctx", "count": count,
                               "entries": entries})
            except Exception as error:
                self.emit({"event": "error", "message": str(error)})
        if count == 3 and out and out[0]["i"] == 0:
            # Arm a return breakpoint so the async output buffer is read
            # after the execute call completes.
            try:
                lr = frame.FindRegister("x30").GetValueAsUnsigned()
                ptr = 0
                if args:
                    error = lldb.SBError()
                    first = process.ReadMemory(args, 16, error)
                    if error.Success() and first is not None:
                        import struct as _st
                        ptr = _st.unpack_from("<Q", first, 0)[0]
                if lr and ptr:
                    if not hasattr(self, "qnn_ret_bps"):
                        self.qnn_ret_bps = {}
                    self.qnn_ret = getattr(self, "qnn_ret", {})
                    self.qnn_ret[lr] = (ptr, out)
                    if lr not in self.qnn_ret_bps:
                        bp2 = self.debugger.GetSelectedTarget() \
                            .BreakpointCreateByAddress(lr)
                        bp2.SetScriptCallbackFunction("CutoffTrace._qnnret")
                        self.qnn_ret_bps[lr] = bp2
            except Exception:
                pass
        self.emit({"event": "bnns", "count": count, "args": out,
                   "prev_score": prev_score})
        return False

    def qnnret_hit(self, frame):
        pc = frame.GetPC()
        info = getattr(self, "qnn_ret", {}).get(pc)
        if info is None:
            return False
        self.qnn_ret[pc] = None
        import base64 as _b64
        import struct as _st
        process = frame.GetThread().GetProcess()
        ptr, out = info
        error = lldb.SBError()
        blob = process.ReadMemory(ptr, 4, error)
        score = None
        if error.Success() and blob is not None:
            score = _st.unpack("<f", blob)[0]
        unit = None
        if out[2].get("hex"):
            unit = _st.unpack("<f", bytes.fromhex(out[2]["hex"])[:4])[0]
        self.emit({"event": "qnnio", "unit": unit, "score": score,
                   "pen": out[1].get("hex")})
        return False

    def prune_hit(self, frame):
        import struct
        process = frame.GetThread().GetProcess()
        decoder = frame.FindRegister("x0").GetValueAsUnsigned()
        def f32(addr):
            error = lldb.SBError()
            data = process.ReadMemory(addr, 4, error)
            if not error.Success() or data is None:
                return None
            return struct.unpack("<f", data)[0]
        arg = None
        try:
            register = frame.FindRegister("s0")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                arg = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        self.prune_logged = getattr(self, "prune_logged", 0) + 1
        if self.prune_logged > 300:
            return False
        self.emit({"event": "prune", "arg": arg,
                   "field_c0": f32(decoder + 0xc0) if decoder else None,
                   "beam_field": f32(decoder + 0xd0) if decoder else None,
                   "frame": frame.FindRegister("x1").GetValueAsUnsigned()
                   & 0xffffffff})
        return False

    def lmquery_hit(self, frame):
        import struct
        process = frame.GetThread().GetProcess()
        sp = frame.FindRegister("sp").GetValueAsUnsigned() or 0
        fp = frame.FindRegister("x29").GetValueAsUnsigned() or 0
        ok = frame.FindRegister("x0").GetValueAsUnsigned() and 0xffffffff
        frame_index = _u(process, sp + 0x3c, 4) if sp else None
        try:
            state = frame.FindRegister("x1").GetValueAsUnsigned() & 0xffffffff
        except Exception:
            state = None
        try:
            label = frame.FindRegister("x2").GetValueAsUnsigned() & 0xffffffff
        except Exception:
            label = None
        nxt = None
        weight = None
        if fp:
            error = lldb.SBError()
            raw = process.ReadMemory(fp - 0xac, 4, error)
            if error.Success() and raw is not None:
                nxt = struct.unpack("<i", raw)[0]
            error = lldb.SBError()
            raw = process.ReadMemory(fp - 0xa8, 4, error)
            if error.Success() and raw is not None:
                weight = struct.unpack("<f", raw)[0]
        self.lm_logged = getattr(self, "lm_logged", 0) + 1
        self.lm_pending = (frame_index, state, label)
        return False

    def lmret_hit(self, frame):
        import struct
        info = getattr(self, "lm_pending", None)
        if info is None:
            return False
        self.lm_pending = None
        if self.lm_logged > 60000:
            return False
        process = frame.GetThread().GetProcess()
        fp = frame.FindRegister("x29").GetValueAsUnsigned() or 0
        ok = frame.FindRegister("x0").GetValueAsUnsigned()
        ok = 1 if ok else 0
        nxt = None
        weight = None
        if fp:
            error = lldb.SBError()
            raw = process.ReadMemory(fp - 0xac, 4, error)
            if error.Success() and raw is not None:
                nxt = struct.unpack("<i", raw)[0]
            error = lldb.SBError()
            raw = process.ReadMemory(fp - 0xa8, 4, error)
            if error.Success() and raw is not None:
                weight = struct.unpack("<f", raw)[0]
        self.emit({"event": "lmquery", "frame": info[0],
                   "state": info[1], "label": info[2], "ok": ok,
                   "next": nxt, "weight": weight})
        return False

    def tokenfilter_hit(self, frame):
        import struct
        process = frame.GetThread().GetProcess()
        sp = frame.FindRegister("sp").GetValueAsUnsigned() or 0
        frame_index = _u(process, sp + 0x3c, 4) if sp else None
        key = frame.FindRegister("x25").GetValueAsUnsigned() or 0
        filt = frame.FindRegister("x26").GetValueAsUnsigned() & 0xffffffff
        tok = frame.FindRegister("x24").GetValueAsUnsigned() or 0
        flags = _u(process, tok, 4) if tok else None
        self.flt_logged = getattr(self, "flt_logged", 0) + 1
        if self.flt_logged > 600:
            return False
        self.emit({"event": "tokenfilter", "frame": frame_index,
                   "lm": key >> 32, "state": key & 0xffffffff,
                   "filter": filt, "flags": flags})
        return False

    def tokloop_hit(self, frame):
        import struct
        process = frame.GetThread().GetProcess()
        sp = frame.FindRegister("sp").GetValueAsUnsigned() or 0
        frame_index = _u(process, sp + 0x3c, 4) if sp else None
        begin = frame.FindRegister("x22").GetValueAsUnsigned() or 0
        end = frame.FindRegister("x8").GetValueAsUnsigned() or 0
        key = frame.FindRegister("x25").GetValueAsUnsigned() or 0
        firsts = []
        if begin and end >= begin:
            n = min((end - begin) // 16, 4)
            for i in range(n):
                error = lldb.SBError()
                data = process.ReadMemory(begin + i * 16, 16, error)
                if not error.Success() or data is None:
                    break
                il, ol, w, ns = struct.unpack("<iifi", data)
                firsts.append([il, ol, round(w, 3), ns])
        self.loop_logged = getattr(self, "loop_logged", 0) + 1
        if self.loop_logged > 600:
            return False
        try:
            filt = frame.FindRegister("x26").GetValueAsUnsigned() & 0xffffffff
        except Exception:
            filt = None
        self.emit({"event": "tokloop", "frame": frame_index,
                   "filter": filt,
                   "lm": key >> 32, "state": key & 0xffffffff,
                   "arcs": max(0, (end - begin) // 16) if begin and end else 0,
                   "first": firsts})
        return False

    def pre_hit(self, frame):
        import struct
        process = frame.GetThread().GetProcess()
        node = frame.FindRegister("x19").GetValueAsUnsigned()
        decoder = frame.FindRegister("x0").GetValueAsUnsigned()
        heap = _u(process, decoder + 0x148, 8) if decoder else None
        count = 0
        first = []
        costs = []
        while node and count < 400:
            error = lldb.SBError()
            data = process.ReadMemory(node, 24, error)
            if not error.Success() or data is None:
                break
            key = struct.unpack("<Q", data[0:8])[0]
            val = struct.unpack("<I", data[8:12])[0]
            nxt = struct.unpack("<Q", data[16:24])[0]
            cost = None
            if heap:
                error = lldb.SBError()
                raw = process.ReadMemory(heap + val * 32 + 0xc, 4, error)
                if error.Success() and raw is not None:
                    cost = struct.unpack("<f", raw)[0]
            if count < 300:
                first.append([key >> 32, key & 0xffffffff, cost])
            count += 1
            node = nxt
        self.pre_logged = getattr(self, "pre_logged", 0) + 1
        if self.pre_logged > 120:
            return False
        self.emit({"event": "pre_count", "count": count,
                   "capped": count >= 400, "first": first})
        return False

    def del_hit(self, frame):
        if self.del_logged >= 400000:
            if self.del_bp is not None:
                self.del_bp.SetEnabled(False)
            return False
        import struct
        def sreg(name):
            try:
                register = frame.FindRegister(name)
                data = register.GetData()
                if not data.IsValid():
                    return None
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                return struct.unpack("<f", struct.pack("<I", bits))[0]
            except Exception:
                return None
        def xreg(name):
            try:
                return frame.FindRegister(name).GetValueAsUnsigned()
            except Exception:
                return None
        process = frame.GetThread().GetProcess()
        sp = xreg("sp") or 0
        fp = xreg("x29") or 0
        frame_index = _u(process, sp + 0x3c, 4) if sp else None
        ilabel = xreg("x25")
        nextstate = xreg("x28")
        lm_state = _u(process, fp - 0xac, 4) if fp else None
        lm_weight = None
        if fp:
            error = lldb.SBError()
            data = process.ReadMemory(fp - 0xa8, 4, error)
            if error.Success() and data is not None:
                lm_weight = struct.unpack("<f", data)[0]
        self.emit({"event": "expand",
                   "frame": frame_index,
                   "ilabel": ilabel,
                   "next": nextstate,
                   "lm_state": lm_state,
                   "lm_weight": lm_weight,
                   "total": sreg("s0"),
                   "tok_ac": sreg("s13"),
                   "ac": sreg("s10"),
                   "cut": sreg("s9")})
        self.del_logged += 1
        return False

    def ac_hit(self, frame):
        process = frame.GetThread().GetProcess()
        label = frame.FindRegister("x25").GetValueAsUnsigned() & 0xffffffff
        sp = frame.FindRegister("sp").GetValueAsUnsigned()
        frame_index = _u(process, sp + 0x3c, 4)
        if (frame_index is not None and frame_index > 3
                and os.environ.get("CUTOFF_AC_ALL") is None):
            return False
        if self.ac_logged >= 400000:
            return False
        cost = None
        try:
            register = frame.FindRegister("s10")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                import struct
                cost = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        self.emit({"event": "ac", "frame": frame_index, "label": label,
                   "cost": cost})
        self.ac_logged += 1
        return False

    def getarcs_hit(self, frame):
        if self.arcs_logged >= 20000:
            return False
        state = frame.FindRegister("x1").GetValueAsUnsigned() & 0xffffffff
        label = frame.FindRegister("x2").GetValueAsUnsigned()
        sret = frame.FindRegister("x8").GetValueAsUnsigned()
        lr = frame.FindRegister("x30").GetValueAsUnsigned()
        self.arc_ret[lr] = (state, label, sret)
        if state in (2, 3) and lr not in self.arc_bps:
            bp = self.debugger.GetSelectedTarget() \
                .BreakpointCreateByAddress(lr)
            bp.SetScriptCallbackFunction("CutoffTrace._arcsret")
            self.arc_bps[lr] = bp.GetID()
        self.arcs_logged += 1
        return False

    def getarcs_ret(self, frame):
        pc = frame.GetPC()
        info = self.arc_ret.get(pc)
        if info is None:
            return False
        state, label, sret = info
        process = frame.GetThread().GetProcess()
        result = frame.FindRegister("x0").GetValueAsUnsigned()
        arcs = []
        try:
            begin = _u(process, result + 0x10, 8)
            end = _u(process, result + 0x18, 8)
            if begin and end and end >= begin and (end - begin) % 16 == 0 \
                    and (end - begin) // 16 <= 50000:
                error = lldb.SBError()
                data = process.ReadMemory(begin, end - begin, error)
                if error.Success() and data is not None:
                    import struct
                    n = (end - begin) // 16
                    for index in range(n):
                        ilabel, olabel, weight, nextstate = struct.unpack_from(
                            "<iifi", data, index * 16)
                        arcs.append([ilabel, olabel, round(weight, 4),
                                     nextstate])
        except Exception:
            pass
        self.emit({"event": "getarcs_ret", "state": state,
                   "label": label, "arcs": arcs})
        return False

    def on_return(self, frame):
        pc = frame.GetPC()
        info = self.pending.get(pc)
        if info is None:
            return False
        process = frame.GetThread().GetProcess()
        head = []
        costs = []
        try:
            import struct
            array_ptr = _u(process, info[2] + 0x148, 8) if info[2] else None
            node = info[3]
            seen = 0
            while node and seen < 4000:
                error = lldb.SBError()
                data = process.ReadMemory(node, 24, error)
                if not error.Success() or data is None:
                    break
                key, value, nxt = struct.unpack("<QIIQ", data) if False \
                    else (struct.unpack("<Q", data[0:8])[0],
                          struct.unpack("<I", data[8:12])[0],
                          struct.unpack("<Q", data[16:24])[0])
                head.append({"key": key, "value": value,
                             "cost": _f(process, array_ptr + value * 32 + 0xc)
                             if array_ptr else None})
                if array_ptr:
                    costs.append(_f(process, array_ptr + value * 32 + 0xc))
                node = nxt
                seen += 1
        except Exception:
            pass
        self.emit({
            "event": "cutoff",
            "count": _u(process, info[0], 8),
            "cutoff": _f(process, info[1]),
            "decoder": info[2],
            "head": head,
            "cost_min": min([c for c in costs if c is not None])
                if any(c is not None for c in costs) else None,
            "cost_max": max([c for c in costs if c is not None])
                if any(c is not None for c in costs) else None,
            **({"extra": info[4]} if len(info) > 4 else {}),
        })
        return False


def _dispatch(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.on_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


_STAGE_NAMES = {0x3E7568: "GetRawLattice", 0x3F1324: "PruneFinal",
                0x8F8284: "Rescore"}


def _stage(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.stage_logged = getattr(_TRACER, "stage_logged", 0) + 1
        if _TRACER.stage_logged <= 200:
            func = (frame.GetFunctionName() or "")
            _TRACER.emit({"event": "stage",
                          "which": func[-40:],
                          "arg0": frame.FindRegister("x0")
                          .GetValueAsUnsigned()})
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _stage_rescore(frame, bp_loc, internal_dict):
    _stage(frame, bp_loc, internal_dict)
    if _TRACER is None:
        return False
    rnn_bp = getattr(_TRACER, "rnn_bp", None)
    if rnn_bp is not None and not rnn_bp.IsEnabled():
        rnn_bp.SetEnabled(True)
        _TRACER.emit({"event": "rnn_armed"})
    return False


def _linkextra(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        import struct
        import lldb
        process = frame.GetThread().GetProcess()
        s9 = None
        try:
            register = frame.FindRegister("s9")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                s9 = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        tok = frame.FindRegister("x21").GetValueAsUnsigned()
        link = frame.FindRegister("x25").GetValueAsUnsigned()
        nxt = ac = gr = None
        if link:
            error = lldb.SBError()
            data = process.ReadMemory(link, 24, error)
            if error.Success() and data is not None:
                nxt = struct.unpack("<I", data[4:8])[0]
                ac, gr = struct.unpack("<ff", data[12:20])
        _TRACER.links_logged = getattr(_TRACER, "links_logged", 0) + 1
        if _TRACER.links_logged > 3000:
            return False
        _TRACER.emit({"event": "linkextra",
                      "tok": tok, "next": nxt,
                      "ac": None if ac is None else round(ac, 3),
                      "gr": None if gr is None else round(gr, 3),
                      "extra": None if s9 is None else round(s9, 4)})
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _dumptokens(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        import struct
        import lldb
        process = frame.GetThread().GetProcess()
        decoder = frame.FindRegister("x19").GetValueAsUnsigned()
        heap = lldb.SBProcess  # placeholder
        array = None
        err = lldb.SBError()
        addr = process.ReadUnsignedFromMemory(decoder + 0x148, 8, err)
        if err.Success():
            array = addr
        node = process.ReadUnsignedFromMemory(decoder + 8, 8, err)
        rows = []
        count = 0
        while node and count < 300 and err.Success():
            data = process.ReadMemory(node, 24, err)
            if not err.Success() or data is None:
                break
            key = struct.unpack("<Q", data[0:8])[0]
            val = struct.unpack("<I", data[8:12])[0]
            cost = extra = None
            if array is not None:
                e = lldb.SBError()
                raw = process.ReadMemory(array + val * 32 + 0xc, 8, e)
                if e.Success() and raw is not None:
                    cost, extra = struct.unpack("<ff", raw)
            rows.append([key >> 32, key & 0xffffffff,
                         None if cost is None else round(cost, 4),
                         None if extra is None else round(extra, 4)])
            node = struct.unpack("<Q", data[16:24])[0]
            count += 1
        _TRACER.emit({"event": "tokenextra", "tokens": rows})
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _final(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.final_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _neclamp(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.neclamp_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _nonemit(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.nonemit_entry_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _lattice(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.lattice_entry_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _latticeret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.lattice_ret_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _costoff(frame, bp_loc, internal_dict):
    import traceback
    try:
        _TRACER.costoff_hit(frame)
    except Exception:
        traceback.print_exc()
    return False


def _rawlat(frame, bp_loc, internal_dict):
    import traceback
    try:
        _TRACER.rawlat_hit(frame)
    except Exception:
        traceback.print_exc()
    return False


def _rawlatret(frame, bp_loc, internal_dict):
    import traceback
    try:
        _TRACER.rawlat_ret_hit(frame)
    except Exception:
        traceback.print_exc()
    return False


def _nbest(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.nbest_entry_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _nbestret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.nbest_ret_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _nonemitpop(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.nonemitpop_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _nonemitvec(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.nonemitvec_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _rnnget(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.rnnget_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _rnnret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.rnnret_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _emret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.emret_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _qnnret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.qnnret_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _bnns(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.bnns_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _bnnsx_ret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        import struct
        process = frame.GetThread().GetProcess()
        pc = frame.GetPC()
        info = getattr(_TRACER, "bnns_args", {}).get(pc)
        if info is None:
            return False
        args, count = info
        entries = []
        error = lldb.SBError()
        data = process.ReadMemory(args, count * 16, error)
        if error.Success() and data is not None:
            for i in range(count):
                pointer, size = struct.unpack_from("<QQ", data, i * 16)
                entry = {"i": i, "size": size}
                if pointer and 0 < size <= 1 << 26:
                    e2 = lldb.SBError()
                    sample = process.ReadMemory(
                        pointer, min(size, 256), e2)
                    if e2.Success() and sample is not None:
                        vals = struct.unpack(
                            "<%df" % (len(sample) // 4),
                            sample[: len(sample) // 4 * 4],
                        )
                        entry["first"] = [round(v, 6) for v in vals[:8]]
                    if size <= 1 << 22:
                        e4 = lldb.SBError()
                        full = process.ReadMemory(pointer, size, e4)
                        if e4.Success() and full is not None:
                            n4 = len(full) // 4
                            fl = struct.unpack("<%df" % n4, full[: n4 * 4])
                            s = 0
                            for v in fl:
                                s = (s + struct.unpack(
                                    "<I", struct.pack("<f", v))[0]
                                ) & 0xffffffff
                            entry["cs"] = s
                entries.append(entry)
        _TRACER.emit({"event": "bnnsx_ret", "count": count,
                      "args": entries})
        _TRACER.bnns_args.pop(pc, None)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _seed(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        import struct
        frame_index = frame.FindRegister("x2").GetValueAsUnsigned() & 0xffffffff
        s9 = None
        try:
            register = frame.FindRegister("s9")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                s9 = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        _TRACER.emit({"event": "seed", "frame": frame_index,
                      "s9": None if s9 is None else round(s9, 4)})
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _ccand(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        import struct
        t = _TRACER
        t.ccand_logged = getattr(t, "ccand_logged", 0) + 1
        if t.ccand_logged > 60000:
            return False
        def freg(name):
            try:
                register = frame.FindRegister(name)
                data = register.GetData()
                if not data.IsValid():
                    return None
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                return struct.unpack("<f", struct.pack("<I", bits))[0]
            except Exception:
                return None
        key = frame.FindRegister("x28").GetValueAsUnsigned()
        olabel = frame.FindRegister("x26").GetValueAsUnsigned() & 0xffffffff
        t.emit({"event": "ccand",
                "graph": key & 0xffffffff, "lm": (key >> 32) & 0xffffffff,
                "cand": None if freg("s10") is None
                else round(freg("s10"), 4),
                "bound": None if freg("s8") is None
                else round(freg("s8"), 4),
                "olabel": olabel})
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _ctag(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        import struct
        t = _TRACER
        t.ctag_logged = getattr(t, "ctag_logged", 0) + 1
        if t.ctag_logged > 20000:
            return False
        process = frame.GetThread().GetProcess()
        token_ptr = frame.FindRegister("x1").GetValueAsUnsigned()
        key = cost = None
        if token_ptr:
            error = lldb.SBError()
            raw = process.ReadMemory(token_ptr, 32, error)
            if error.Success() and raw is not None:
                key = struct.unpack_from("<Q", raw, 0)[0]
                cost = struct.unpack_from("<f", raw, 0xc)[0]
        entry_ptr = frame.FindRegister("x6").GetValueAsUnsigned()
        entry = None
        if entry_ptr:
            error = lldb.SBError()
            raw = process.ReadMemory(entry_ptr, 12, error)
            if error.Success() and raw is not None:
                entry = list(struct.unpack("<iii", raw))
        x2 = frame.FindRegister("x2").GetValueAsUnsigned()
        x5 = frame.FindRegister("x5").GetValueAsUnsigned()
        x7 = frame.FindRegister("x7").GetValueAsUnsigned()
        tags = []
        try:
            if entry_ptr:
                count = min(x7, 64)
                if count > 0:
                    error = lldb.SBError()
                    raw = process.ReadMemory(entry_ptr, 4 * count, error)
                    if raw is not None:
                        tags = list(struct.unpack("<%di" % count, raw))
        except Exception:
            pass
        t.emit({"event": "ctag",
                "graph": None if key is None else key & 0xffffffff,
                "lm": None if key is None else (key >> 32) & 0xffffffff,
                "cost": None if cost is None else round(cost, 4),
                "entry": entry, "x2": x2, "x5": x5, "x7": x7,
                "tags": tags})
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _newtok(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        import struct
        t = _TRACER
        t.newtok_logged = getattr(t, "newtok_logged", 0) + 1
        if t.newtok_logged > 60000:
            return False
        key = frame.FindRegister("x28").GetValueAsUnsigned()
        graph_state = key & 0xffffffff
        lm_state = (key >> 32) & 0xffffffff
        cost = None
        try:
            register = frame.FindRegister("s0")
            data = register.GetData()
            if data.IsValid():
                error = lldb.SBError()
                bits = data.GetUnsignedInt32(error, 0)
                cost = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            pass
        sp = frame.FindRegister("sp").GetValueAsUnsigned()
        frame_index = None
        process = frame.GetThread().GetProcess()
        try:
            error = lldb.SBError()
            raw = process.ReadMemory(sp + 0x3c, 4, error)
            if error.Success() and raw is not None:
                frame_index = struct.unpack("<i", raw)[0]
        except Exception:
            pass
        t.emit({"event": "newtok", "graph": graph_state,
                "lm": lm_state, "cost": None if cost is None
                else round(cost, 4), "frame": frame_index})
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _lmcall(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        t = _TRACER
        t.lmcall_logged = getattr(t, "lmcall_logged", 0) + 1
        if t.lmcall_logged > 40000:
            return False
        state = frame.FindRegister("x1").GetValueAsUnsigned() & 0xffffffff
        label = frame.FindRegister("x2").GetValueAsUnsigned() & 0xffffffff
        sp = frame.FindRegister("sp").GetValueAsUnsigned()
        process = frame.GetThread().GetProcess()
        frame_index = None
        try:
            error = lldb.SBError()
            raw = process.ReadMemory(sp + 0x3c, 4, error)
            if error.Success() and raw is not None:
                import struct
                frame_index = struct.unpack("<i", raw)[0]
        except Exception:
            pass
        fp = frame.FindRegister("x29").GetValueAsUnsigned()
        t.lmcall_pending = getattr(t, "lmcall_pending", {})
        t.lmcall_pending[0x3F28F8] = (state, label, frame_index, fp)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _lmcall_ret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        import struct
        t = _TRACER
        info = getattr(t, "lmcall_pending", {}).pop(0x3F28F8, None)
        if info is None:
            return False
        state, label, frame_index, fp = info
        ok = frame.FindRegister("x0").GetValueAsUnsigned() & 0xff
        weight = None
        olabel = None
        if ok and fp:
            process = frame.GetThread().GetProcess()
            error = lldb.SBError()
            raw = process.ReadMemory(fp - 0xb0, 16, error)
            if error.Success() and raw is not None:
                ilabel, olabel_v, weight_v, nxt = struct.unpack(
                    "<iifi", raw)
                olabel = olabel_v
                weight = round(weight_v, 4)
        t.emit({"event": "lmcall", "state": state, "label": label,
                "frame": frame_index, "ok": ok, "olabel": olabel,
                "weight": weight})
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _gate(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        import struct
        t = _TRACER
        t.gate_logged = getattr(t, "gate_logged", 0) + 1
        if t.gate_logged > 20000:
            return False
        vals = {}
        for name in ("s0", "s1", "s6", "s7", "s8", "s9", "s10", "s11"):
            try:
                register = frame.FindRegister(name)
                data = register.GetData()
                if data.IsValid():
                    error = lldb.SBError()
                    bits = data.GetUnsignedInt32(error, 0)
                    vals[name] = struct.unpack(
                        "<f", struct.pack("<I", bits))[0]
            except Exception:
                pass
        label = frame.FindRegister("x25").GetValueAsUnsigned() & 0xffffffff
        extra = {}
        try:
            decoder = frame.FindRegister("x20").GetValueAsUnsigned()
            process = frame.GetThread().GetProcess()
            for off in (0xd4, 0x108):
                error = lldb.SBError()
                raw = process.ReadMemory(decoder + off, 4, error)
                if error.Success() and raw is not None:
                    extra["x20_%x" % off] = struct.unpack("<f", raw)[0]
            sp = frame.FindRegister("sp").GetValueAsUnsigned()
            error = lldb.SBError()
            raw = process.ReadMemory(sp + 0xbc, 4, error)
            if error.Success() and raw is not None:
                extra["sp_bc"] = struct.unpack("<f", raw)[0]
            arc = frame.FindRegister("x24").GetValueAsUnsigned()
            if arc:
                error = lldb.SBError()
                raw = process.ReadMemory(arc, 16, error)
                if error.Success() and raw is not None:
                    extra["arc"] = list(struct.unpack("<iifi", raw))
            x25 = frame.FindRegister("x25").GetValueAsUnsigned()
            extra["x25"] = x25 & 0xffffffff
            if arc:
                error = lldb.SBError()
                raw = process.ReadMemory(arc + 8, 1, error)
                if error.Success() and raw is not None:
                    extra["tag"] = raw[0] & 0x3f
            x22 = frame.FindRegister("x22").GetValueAsUnsigned()
            if x22:
                error = lldb.SBError()
                raw = process.ReadMemory(x22, 16, error)
                if error.Success() and raw is not None:
                    try:
                        import struct as _s2
                        il, ol, w, nx = _s2.unpack("<iifi", raw)
                        if -1 < il < 4000000:
                            extra["arc2"] = [il, ol, nx]
                    except Exception:
                        pass
            x26 = frame.FindRegister("x26").GetValueAsUnsigned()
            extra["x26"] = x26 & 0xffffffff
        except Exception:
            pass
        t.emit({"event": "gate", "label": label,
                "regs": {k: round(v, 4) for k, v in vals.items()},
                "extra": extra})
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


def _lmquery(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.lmquery_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _lmret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.lmret_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _tokenfilter(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.tokenfilter_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _tokloop(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.tokloop_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _pre(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.pre_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _entry(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.entry_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _arcsret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.getarcs_ret(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _name(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.name_hit(frame)
    except Exception:
        pass
    return False


def _ra(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.ra_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _rarc_ret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.rarc_ret(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _compose(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.compose_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _rescore(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.rescore_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _del(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.del_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _ac(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.ac_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _arcs(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.getarcs_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _ret(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.on_return(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def cuttrace(debugger, command, result, internal_dict):
    global _TRACER
    parts = command.split()
    out = "/tmp/cutoff.jsonl"
    max_seconds = 30
    index = 0
    while index < len(parts):
        if parts[index] == "--out":
            out = parts[index + 1]
            index += 2
        elif parts[index] == "--max-seconds":
            max_seconds = int(parts[index + 1])
            index += 2
        else:
            index += 1
    _TRACER = Tracer(debugger, out, max_seconds)
    _TRACER.run()


def __lldb_init_module(debugger, internal_dict):
    debugger.HandleCommand(
        "command script add -f CutoffTrace.cuttrace cuttrace"
    )
