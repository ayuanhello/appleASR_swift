"""FirstPassDump: dump the first-pass (phone+word) determinized lattice.

Breakpoint at fst::DeterminizeLatticeDeletePhones<LatticeWeight> (0x32B8CC):
at entry, x0 = first_phone_label (int), x1 = the MutableFst<LatticeArc> holding
the in-place first-pass determinization output.  The dump mirrors the memory
layout used by CutoffTrace._dump_lattice (impl at fst+8, states_ vector at
impl+0x40, per-state final at +0 and arcs vector at +0x30), with the plain
LatticeArc record being 20 bytes (ilabel, olabel, w1, w2, nextstate).

Run it on a batch directory that repeats the same wav several times so the
attach lands mid-batch (protocol: see tools/sim_firstpass_dump.sh).

Usage (inside lldb):
    command script import <abs>/FirstPassDump.py
    firstpassdump --out <abs>/out.jsonl --max-seconds 90
"""
import json
import struct
import time

import lldb

_TRACER = None


def _u(process, addr, size):
    error = lldb.SBError()
    raw = process.ReadMemory(addr, size, error)
    if not raw or error.Fail():
        return 0
    return struct.unpack("<Q", raw)[0]


class Tracer:
    def __init__(self, debugger, out_path, max_seconds, enabled=("all",)):
        self.debugger = debugger
        self.out = open(out_path, "w", buffering=1)
        self.deadline = time.monotonic() + max_seconds
        self.hits = 0
        self.enabled = set(enabled)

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
        self.bps = {}
        if "all" in self.enabled or "firstpass" in self.enabled:
            handle = target.BreakpointCreateByAddress(
                base_load + (0x3328CC - base_file))
            handle.SetScriptCallbackFunction("FirstPassDump._hit")
            self.bps["firstpass"] = handle
        if "all" in self.enabled or "pt" in self.enabled:
            pt = target.BreakpointCreateByAddress(
                base_load + (0x32C138 - base_file))
            pt.SetScriptCallbackFunction("FirstPassDump._pt_hit")
            self.bps["pt"] = pt
        if "all" in self.enabled or "find" in self.enabled:
            mf = target.BreakpointCreateByAddress(
                base_load + (0x3322AC - base_file))
            mf.SetScriptCallbackFunction("FirstPassDump._find_hit")
            self.bps["find"] = mf
        if "all" in self.enabled or "mts" in self.enabled:
            mts = target.BreakpointCreateByAddress(
                base_load + (0x3320D4 - base_file))
            mts.SetScriptCallbackFunction("FirstPassDump._mts_hit")
            self.bps["mts"] = mts
        self.emit({"event": "start", "base": base_load,
                   "bps": sorted(self.bps)})
        process = target.GetProcess()
        while time.monotonic() < self.deadline:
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
        self.emit({"event": "done", "hits": self.hits})
        self.out.close()

    def read_string(self, process, entry_ptr, limit=64):
        """LatticeStringRepository Entry chain: {const Entry* parent; int i}."""
        error = lldb.SBError()
        labels = []
        seen = 0
        while entry_ptr and seen < limit:
            raw = process.ReadMemory(entry_ptr, 16, error)
            if not raw or error.Fail():
                break
            parent = struct.unpack("<Q", raw[0:8])[0]
            label = struct.unpack("<i", raw[8:12])[0]
            labels.append(label)
            entry_ptr = parent
            seen += 1
        labels.reverse()
        return labels

    def read_elements(self, process, begin, end, limit=4096, with_ptr=False):
        error = lldb.SBError()
        count = min((end - begin) // 24 if end >= begin else 0, limit)
        elements = []
        if begin and count:
            raw = process.ReadMemory(begin, 24 * count, error)
            if raw:
                for k in range(count):
                    base = k * 24
                    state = struct.unpack("<i", raw[base:base + 4])[0]
                    string_ptr = struct.unpack(
                        "<Q", raw[base + 8:base + 16])[0]
                    w1, w2 = struct.unpack("<ff", raw[base + 16:base + 24])
                    entry = [state, self.read_string(process, string_ptr),
                             w1, w2]
                    if with_ptr:
                        entry.append(string_ptr)
                    elements.append(entry)
        return elements

    def mts_hit(self, frame):
        """MinimalToStateId entry (0x3320D4): x1 = the subset (a const
        vector<Element>&).  Dumps every call whose key starts with 656."""
        if getattr(self, "mts_count", None) is None:
            self.mts_count = 0
        if self.mts_count >= 4:
            return False
        process = frame.GetThread().GetProcess()
        error = lldb.SBError()
        subset_ptr = frame.FindRegister("x1").GetValueAsUnsigned()
        kbegin = _u(process, subset_ptr, 8)
        if not kbegin:
            return False
        raw = process.ReadMemory(kbegin, 4, error)
        if not raw or struct.unpack("<i", raw)[0] != 656:
            return False
        kend = _u(process, subset_ptr + 8, 8)
        key = self.read_elements(process, kbegin, kend, limit=64,
                                 with_ptr=True)
        this_ptr = frame.FindRegister("x0").GetValueAsUnsigned()
        table = this_ptr + 0x78
        buckets = _u(process, table + 8, 8)
        bucket_ptr = _u(process, table + 16, 8)
        entries = []
        seen_nodes = set()
        for index in range(min(buckets, 8192)):
            node = _u(process, bucket_ptr + index * 8, 8)
            while node:
                if node in seen_nodes:
                    break
                seen_nodes.add(node)
                node_hash = _u(process, node + 8, 8)
                node_key = _u(process, node + 16, 8)
                value = struct.unpack(
                    "<i", process.ReadMemory(node + 24, 4, error)
                    or b"\0\0\0\0")[0]
                nb = _u(process, node_key, 8)
                ne = _u(process, node_key + 8, 8)
                entries.append([node_hash, value,
                                self.read_elements(process, nb, ne,
                                                   limit=64, with_ptr=True)])
                node = _u(process, node, 8)
        self.emit({"event": "mts", "call": self.mts_count, "key": key,
                   "bucket_count": buckets, "entries": entries})
        self.mts_count += 1
        return False

    def find_hit(self, frame):
        """__hash_table::find for minimal_hash_ (0x3322AC):
        x0 = the hash table, x1 = &key (key = const vector<Element>*).
        Lean filter: one ReadMemory for the first element's state; dumps the
        whole table only when it is 656 (the 58/98 merge question)."""
        process = frame.GetThread().GetProcess()
        error = lldb.SBError()
        key_ptr = frame.FindRegister("x1").GetValueAsUnsigned()
        vec = _u(process, key_ptr, 8)
        if not vec:
            return False
        kbegin = _u(process, vec, 8)
        if not kbegin:
            return False
        raw = process.ReadMemory(kbegin, 4, error)
        if not raw or struct.unpack("<i", raw)[0] != 656:
            return False
        table = frame.FindRegister("x0").GetValueAsUnsigned()
        kend = _u(process, vec + 8, 8)
        key = self.read_elements(process, kbegin, kend, limit=64)
        record = {"event": "find", "key": key}
        buckets = _u(process, table, 8)
        bucket_ptr = _u(process, table + 16, 8)
        entries = []
        for index in range(min(buckets, 4096)):
            node = _u(process, bucket_ptr + index * 8, 8)
            while node:
                node_hash = _u(process, node + 8, 8)
                node_key = _u(process, node + 16, 8)
                value = struct.unpack(
                    "<i", process.ReadMemory(node + 24, 4, error)
                    or b"\0\0\0\0")[0]
                nb = _u(process, node_key, 8)
                ne = _u(process, node_key + 8, 8)
                entries.append([node_hash, value,
                                self.read_elements(process, nb, ne,
                                                   limit=64)])
                node = _u(process, node, 8)
        record["bucket_count"] = buckets
        record["entries"] = entries
        self.emit(record)
        if "find" in self.bps:
            self.bps["find"].SetEnabled(False)
            self.emit({"event": "find_disabled"})
        return False

    def pt_hit(self, frame):
        process = frame.GetThread().GetProcess()
        error = lldb.SBError()
        ostate = frame.FindRegister("x1").GetValueAsUnsigned()
        label = frame.FindRegister("x2").GetValueAsSigned()
        if (self.hits == 0 and ostate == 57 and label == 362603
                and getattr(self, "map_dump_done", None) is None):
            # Dump the whole minimal_hash_ at this moment: the fork's
            # MinimalToStateId looks up the closure result in the map at
            # this+0x78 while processing this very task.
            this_ptr = frame.FindRegister("x0").GetValueAsUnsigned()
            table = this_ptr + 0x78
            buckets = _u(process, table + 8, 8)
            bucket_ptr = _u(process, table + 16, 8)
            entries = []
            for index in range(min(buckets, 8192)):
                node = _u(process, bucket_ptr + index * 8, 8)
                while node:
                    node_hash = _u(process, node + 8, 8)
                    node_key = _u(process, node + 16, 8)
                    value = struct.unpack(
                        "<i", process.ReadMemory(node + 24, 4, error)
                        or b"\0\0\0\0")[0]
                    nb = _u(process, node_key, 8)
                    ne = _u(process, node_key + 8, 8)
                    entries.append([node_hash, value,
                                    self.read_elements(process, nb, ne,
                                                       limit=64)])
                    node = _u(process, node, 8)
            self.emit({"event": "map_dump", "bucket_count": buckets,
                       "entries": entries})
            # Also dump the initial_hash_ (this+0xa0).
            table2 = this_ptr + 0xA0
            buckets2 = _u(process, table2 + 8, 8)
            bucket_ptr2 = _u(process, table2 + 16, 8)
            entries2 = []
            for index in range(min(buckets2, 8192)):
                node = _u(process, bucket_ptr2 + index * 8, 8)
                while node:
                    node_hash = _u(process, node + 8, 8)
                    node_key = _u(process, node + 16, 8)
                    # value = Element{state@0x18, string@0x20, w1@0x28, w2@0x2c}
                    vstate = struct.unpack(
                        "<i", process.ReadMemory(node + 24, 4, error)
                        or b"\0\0\0\0")[0]
                    nb = _u(process, node_key, 8)
                    ne = _u(process, node_key + 8, 8)
                    entries2.append([node_hash, vstate,
                                     self.read_elements(process, nb, ne,
                                                        limit=64)])
                    node = _u(process, node, 8)
            self.emit({"event": "initial_map_dump", "bucket_count": buckets2,
                       "entries": entries2})
            self.map_dump_done = True
        subset_ptr = frame.FindRegister("x3").GetValueAsUnsigned()
        begin = _u(process, subset_ptr, 8)
        end = _u(process, subset_ptr + 8, 8)
        count = min((end - begin) // 24 if end >= begin else 0, 4096)
        elements = []
        if begin and count:
            raw = process.ReadMemory(begin, 24 * count, error)
            if raw:
                for k in range(count):
                    base = k * 24
                    state = struct.unpack("<i", raw[base:base + 4])[0]
                    string_ptr = struct.unpack(
                        "<Q", raw[base + 8:base + 16])[0]
                    w1, w2 = struct.unpack(
                        "<ff", raw[base + 16:base + 24])
                    elements.append([state, self.read_string(process,
                                                              string_ptr),
                                     w1, w2])
        record = {
            "event": "pt",
            "ostate": ostate,
            "label": label,
            "elements": elements,
        }
        # While still inside the first determinize pass (before the first
        # DeletePhones hit), also dump the output state's minimal subset.
        if self.hits == 0:
            this_ptr = frame.FindRegister("x0").GetValueAsUnsigned()
            states_begin = _u(process, this_ptr, 8)
            if states_begin:
                state_ptr = _u(
                    process, states_begin + ostate * 8, 8)
                if state_ptr:
                    mbegin = _u(process, state_ptr, 8)
                    mend = _u(process, state_ptr + 8, 8)
                    mcount = min(
                        (mend - mbegin) // 24 if mend >= mbegin else 0, 4096)
                    minimal = []
                    if mbegin and mcount:
                        mraw = process.ReadMemory(
                            mbegin, 24 * mcount, error)
                        if mraw:
                            for k in range(mcount):
                                base = k * 24
                                state = struct.unpack(
                                    "<i", mraw[base:base + 4])[0]
                                string_ptr = struct.unpack(
                                    "<Q", mraw[base + 8:base + 16])[0]
                                w1, w2 = struct.unpack(
                                    "<ff", mraw[base + 16:base + 24])
                                minimal.append([
                                    state,
                                    self.read_string(process, string_ptr),
                                    w1, w2])
                    record["minimal"] = minimal
        self.emit(record)
        return False


    def dump(self, process, fst_addr):
        error = lldb.SBError()
        impl = _u(process, fst_addr + 8, 8)
        if not impl:
            return None
        sstart = _u(process, impl + 0x40, 8)
        send = _u(process, impl + 0x48, 8)
        count = (send - sstart) // 8 if send >= sstart else 0
        count = min(count, 20000)
        states = []
        for index in range(count):
            state_ptr = _u(process, sstart + index * 8, 8)
            if not state_ptr:
                states.append(None)
                continue
            astart = _u(process, state_ptr + 0x18, 8)
            aend = _u(process, state_ptr + 0x20, 8)
            n_arcs = (aend - astart) // 20 if aend >= astart else 0
            n_arcs = min(n_arcs, 40000)
            arcs = []
            raw = process.ReadMemory(astart, 20 * n_arcs, error) \
                if astart and n_arcs else None
            if raw is not None:
                for k in range(n_arcs):
                    base = k * 20
                    il, ol = struct.unpack("<ii", raw[base:base + 8])
                    w1, w2 = struct.unpack("<ff", raw[base + 8:base + 16])
                    nx = struct.unpack("<i", raw[base + 16:base + 20])[0]
                    arcs.append([il, ol, w1, w2, nx])
            final_raw = process.ReadMemory(state_ptr, 8, error)
            final = list(struct.unpack("<ff", final_raw)) \
                if final_raw else None
            states.append({"arcs": arcs, "final": final})
        return states

    def hit(self, frame):
        process = frame.GetThread().GetProcess()
        self.hits += 1
        first_phone = frame.FindRegister("x0").GetValueAsUnsigned() & 0xFFFFFFFF
        fst_addr = frame.FindRegister("x1").GetValueAsUnsigned()
        if self.hits == 1:
            self.probe_layout(process, fst_addr)
        states = self.dump(process, fst_addr)
        self.emit({
            "event": "firstpass",
            "first_phone_label": first_phone,
            "fst": fst_addr,
            "n": len(states) if states is not None else 0,
            "states": states,
        })
        return False

    def probe_layout(self, process, fst_addr):
        """One-off: dump raw bytes of the first few states to locate the
        arcs vector for the plain LatticeArc state layout."""
        import base64
        error = lldb.SBError()
        impl = _u(process, fst_addr + 8, 8)
        sstart = _u(process, impl + 0x40, 8)
        out = []
        for index in range(4):
            state_ptr = _u(process, sstart + index * 8, 8)
            if not state_ptr:
                out.append(None)
                continue
            raw = process.ReadMemory(state_ptr, 0x80, error)
            out.append(base64.b64encode(raw).decode() if raw else None)
        self.emit({"event": "raw_states", "states": out})



def _hit(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _pt_hit(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.pt_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _mts_hit(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.mts_hit(frame)
    except Exception as error:
        _TRACER.emit({"event": "error", "message": str(error)})
    return False


def _find_hit(frame, bp_loc, internal_dict):
    if _TRACER is None:
        return False
    try:
        _TRACER.find_hit(frame)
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
        parsed.get("--out") or "/tmp/firstpass.jsonl",
        float(parsed.get("--max-seconds") or "90"),
        tuple((parsed.get("--bps") or "all").split(",")),
    )
    _TRACER.run()


def __lldb_init_module(debugger, dict):
    debugger.HandleCommand(
        "command script add -f FirstPassDump._make firstpassdump")
