#!/usr/bin/env python3
"""Faithful reimplementation of the runtime word-lattice determinize.

Replicates the simulator's doEverythingWithRawLattice lattice path:

    Connect(raw) -> Invert -> TopSort -> ArcSort(ilabel)
    -> DeterminizeLatticeInsertPhones (HmmState(tid)==0 && !IsSelfLoop(tid))
    -> TopSort -> DeterminizeLatticePruned (first pass, Arc output, in place)
    -> DeterminizeLatticeDeletePhones -> TopSort
    -> DeterminizeLatticePruned (second pass, CompactLattice output)
    -> Connect -> TopSort(按需)

The CreateSuperFinal + TopSortCompactLatticeIfNeeded tail of stock kaldi
is NOT applied: that whole block (0x3dc604-0x3dc700) is gated by
[decoder+0x299] == 1 in the binary and the flag is hard-zeroed (the only
write is the constructor's `strb wzr` at 0x1cbaa0), so the runtime never
runs it — captures confirm multi-final word lattices with no superfinal
(0011: 9 finals, 0023: 4 finals).  See run_pipeline(superfinal=True) for
the stock reference behavior.

References (as shipped by the EAR fork; see NOTES.md section 3.11):
  - kaldi 5.4-era lat/determinize-lattice-pruned.cc
    (InsertPhones uses TransitionIdToHmmState(arc.olabel) == 0, not
    master's TransitionIdIsStartOfPhone).
  - OpenFst 1.5.x property machinery: VectorFst maintains properties on
    AddState/AddArc/SetFinal/SetStart/DeleteStates and MutableArcIterator::
    SetValue; those updates are what make both determinize passes see
    kILabelSorted == false (ArcSort set it, InsertPhones' SetValue clears it,
    and the second pass runs on a freshly built FST).
  - libc++ std::priority_queue (hole-based __sift_up / __sift_down) for the
    task queue, so equal-priority tasks are processed in the runtime's order.
  - std::sort in ProcessTransitions is unstable in C++, but the merged result
    after MakeSubsetUnique is order-independent for equal (ilabel, state)
    keys, so a stable sort is equivalent here.

First-pass transition model (final.mdl): 16285 one-state phones, tids
2*(p-1)+1 = self-loop and 2*(p-1)+2 = exit for phone p; phone label inserted
on exit (even) tids only.

Usage:
  python3 tools/phone_det.py --rawlat traces/cutoff-rawlat-0039.jsonl \
      --expect traces/cutoff-0039fp.jsonl [--w2-scale 1.5] \
      [--dump OUT.json] [--paths] [--verbose]
"""
import argparse
import heapq
import json
import math
import struct
import sys

INF = float('inf')

# ---------------------------------------------------------------------------
# float32 arithmetic (C++ BaseFloat == float)


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


# LatticeWeightTpl<float>: (value1, value2).  Zero() = (inf, inf), One() =
# (0, 0); value1 is the graph cost, value2 the acoustic cost.
def w_zero():
    return (INF, INF)


def w_one():
    return (0.0, 0.0)


def w_is_zero(w):
    return w[0] == INF and w[1] == INF


def w_times(a, b):
    return (f32(a[0] + b[0]), f32(a[1] + b[1]))


def w_compare(a, b):
    f1 = f32(a[0] + a[1])
    f2 = f32(b[0] + b[1])
    if f1 < f2:
        return 1
    if f1 > f2:
        return -1
    if a[0] < b[0]:
        return 1
    if a[0] > b[0]:
        return -1
    return 0


def w_plus(a, b):
    return a if w_compare(a, b) >= 0 else b


def w_divide(a, b):
    x = f32(a[0] - b[0])
    y = f32(a[1] - b[1])
    if x != x or y != y or x == -INF or y == -INF:
        return w_zero()
    if x == INF or y == INF:
        return w_zero()
    return (x, y)


K_DELTA = 1.0 / 1024.0


def w_approx_equal(a, b, delta=K_DELTA):
    if a[0] == b[0] and a[1] == b[1]:
        return True
    return abs(f32(f32(a[0] + a[1]) - f32(b[0] + b[1]))) <= delta


def w_to_cost(a):
    # ConvertToCost: static_cast<double>(v1) + static_cast<double>(v2).
    return a[0] + a[1]


# ---------------------------------------------------------------------------
# OpenFst 1.5.x property bits (fst/properties.h)

K_EXPANDED = 0x1
K_MUTABLE = 0x2
K_ERROR = 0x4
K_ACCEPTOR = 0x10000
K_NOT_ACCEPTOR = 0x20000
K_I_DETERMINISTIC = 0x40000
K_NON_I_DETERMINISTIC = 0x80000
K_O_DETERMINISTIC = 0x100000
K_NON_O_DETERMINISTIC = 0x200000
K_EPSILONS = 0x400000
K_NO_EPSILONS = 0x800000
K_I_EPSILONS = 0x1000000
K_NO_I_EPSILONS = 0x2000000
K_O_EPSILONS = 0x4000000
K_NO_O_EPSILONS = 0x8000000
K_ILABEL_SORTED = 0x10000000
K_NOT_ILABEL_SORTED = 0x20000000
K_OLABEL_SORTED = 0x40000000
K_NOT_OLABEL_SORTED = 0x80000000
K_WEIGHTED = 0x100000000
K_UNWEIGHTED = 0x200000000
K_CYCLIC = 0x400000000
K_ACYCLIC = 0x800000000
K_INITIAL_CYCLIC = 0x1000000000
K_INITIAL_ACYCLIC = 0x2000000000
K_TOP_SORTED = 0x4000000000
K_NOT_TOP_SORTED = 0x8000000000
K_ACCESSIBLE = 0x10000000000
K_NOT_ACCESSIBLE = 0x20000000000
K_CO_ACCESSIBLE = 0x40000000000
K_NOT_CO_ACCESSIBLE = 0x80000000000
K_STRING = 0x100000000000
K_NOT_STRING = 0x200000000000
K_WEIGHTED_CYCLES = 0x400000000000
K_UNWEIGHTED_CYCLES = 0x800000000000

# Properties of an empty machine (kNullProperties).
K_NULL_PROPERTIES = (K_ACCEPTOR | K_I_DETERMINISTIC | K_O_DETERMINISTIC |
                     K_NO_EPSILONS | K_NO_I_EPSILONS | K_NO_O_EPSILONS |
                     K_ILABEL_SORTED | K_OLABEL_SORTED | K_UNWEIGHTED |
                     K_ACYCLIC | K_INITIAL_ACYCLIC | K_TOP_SORTED |
                     K_ACCESSIBLE | K_CO_ACCESSIBLE | K_STRING |
                     K_UNWEIGHTED_CYCLES)
K_STATIC_PROPERTIES = K_EXPANDED | K_MUTABLE

K_SET_START_PROPERTIES = (
    K_EXPANDED | K_MUTABLE | K_ERROR | K_ACCEPTOR | K_NOT_ACCEPTOR |
    K_I_DETERMINISTIC | K_NON_I_DETERMINISTIC | K_O_DETERMINISTIC |
    K_NON_O_DETERMINISTIC | K_EPSILONS | K_NO_EPSILONS | K_I_EPSILONS |
    K_NO_I_EPSILONS | K_O_EPSILONS | K_NO_O_EPSILONS | K_ILABEL_SORTED |
    K_NOT_ILABEL_SORTED | K_OLABEL_SORTED | K_NOT_OLABEL_SORTED |
    K_WEIGHTED | K_UNWEIGHTED | K_CYCLIC | K_ACYCLIC | K_TOP_SORTED |
    K_NOT_TOP_SORTED | K_CO_ACCESSIBLE | K_NOT_CO_ACCESSIBLE |
    K_WEIGHTED_CYCLES | K_UNWEIGHTED_CYCLES)

K_SET_FINAL_PROPERTIES = (
    K_EXPANDED | K_MUTABLE | K_ERROR | K_ACCEPTOR | K_NOT_ACCEPTOR |
    K_I_DETERMINISTIC | K_NON_I_DETERMINISTIC | K_O_DETERMINISTIC |
    K_NON_O_DETERMINISTIC | K_EPSILONS | K_NO_EPSILONS | K_I_EPSILONS |
    K_NO_I_EPSILONS | K_O_EPSILONS | K_NO_O_EPSILONS | K_ILABEL_SORTED |
    K_NOT_ILABEL_SORTED | K_OLABEL_SORTED | K_NOT_OLABEL_SORTED |
    K_CYCLIC | K_ACYCLIC | K_INITIAL_CYCLIC | K_INITIAL_ACYCLIC |
    K_TOP_SORTED | K_NOT_TOP_SORTED | K_ACCESSIBLE | K_NOT_ACCESSIBLE |
    K_WEIGHTED_CYCLES | K_UNWEIGHTED_CYCLES)

K_ADD_STATE_PROPERTIES = (
    K_EXPANDED | K_MUTABLE | K_ERROR | K_ACCEPTOR | K_NOT_ACCEPTOR |
    K_I_DETERMINISTIC | K_NON_I_DETERMINISTIC | K_O_DETERMINISTIC |
    K_NON_O_DETERMINISTIC | K_EPSILONS | K_NO_EPSILONS | K_I_EPSILONS |
    K_NO_I_EPSILONS | K_O_EPSILONS | K_NO_O_EPSILONS | K_ILABEL_SORTED |
    K_NOT_ILABEL_SORTED | K_OLABEL_SORTED | K_NOT_OLABEL_SORTED |
    K_WEIGHTED | K_UNWEIGHTED | K_CYCLIC | K_ACYCLIC | K_INITIAL_CYCLIC |
    K_INITIAL_ACYCLIC | K_TOP_SORTED | K_NOT_TOP_SORTED | K_NOT_ACCESSIBLE |
    K_NOT_CO_ACCESSIBLE | K_NOT_STRING | K_WEIGHTED_CYCLES |
    K_UNWEIGHTED_CYCLES)

K_ADD_ARC_PROPERTIES = (
    K_EXPANDED | K_MUTABLE | K_ERROR | K_NOT_ACCEPTOR |
    K_NON_I_DETERMINISTIC | K_NON_O_DETERMINISTIC | K_EPSILONS |
    K_I_EPSILONS | K_O_EPSILONS | K_NOT_ILABEL_SORTED |
    K_NOT_OLABEL_SORTED | K_WEIGHTED | K_CYCLIC | K_INITIAL_CYCLIC |
    K_NOT_TOP_SORTED | K_ACCESSIBLE | K_CO_ACCESSIBLE | K_WEIGHTED_CYCLES)

K_SET_ARC_PROPERTIES = K_EXPANDED | K_MUTABLE | K_ERROR

K_DELETE_STATES_PROPERTIES = (
    K_EXPANDED | K_MUTABLE | K_ERROR | K_ACCEPTOR | K_I_DETERMINISTIC |
    K_O_DETERMINISTIC | K_NO_EPSILONS | K_NO_I_EPSILONS | K_NO_O_EPSILONS |
    K_ILABEL_SORTED | K_OLABEL_SORTED | K_UNWEIGHTED | K_ACYCLIC |
    K_INITIAL_ACYCLIC | K_TOP_SORTED | K_UNWEIGHTED_CYCLES)

K_DELETE_ARCS_PROPERTIES = (
    K_EXPANDED | K_MUTABLE | K_ERROR | K_ACCEPTOR | K_I_DETERMINISTIC |
    K_O_DETERMINISTIC | K_NO_EPSILONS | K_NO_I_EPSILONS | K_NO_O_EPSILONS |
    K_ILABEL_SORTED | K_OLABEL_SORTED | K_UNWEIGHTED | K_ACYCLIC |
    K_INITIAL_ACYCLIC | K_TOP_SORTED | K_NOT_ACCESSIBLE |
    K_NOT_CO_ACCESSIBLE | K_UNWEIGHTED_CYCLES)

K_STATE_SORT_PROPERTIES = (
    K_EXPANDED | K_MUTABLE | K_ERROR | K_ACCEPTOR | K_NOT_ACCEPTOR |
    K_I_DETERMINISTIC | K_NON_I_DETERMINISTIC | K_O_DETERMINISTIC |
    K_NON_O_DETERMINISTIC | K_EPSILONS | K_NO_EPSILONS | K_I_EPSILONS |
    K_NO_I_EPSILONS | K_O_EPSILONS | K_NO_O_EPSILONS | K_ILABEL_SORTED |
    K_NOT_ILABEL_SORTED | K_OLABEL_SORTED | K_NOT_OLABEL_SORTED |
    K_WEIGHTED | K_UNWEIGHTED | K_CYCLIC | K_ACYCLIC | K_INITIAL_CYCLIC |
    K_INITIAL_ACYCLIC | K_ACCESSIBLE | K_NOT_ACCESSIBLE | K_CO_ACCESSIBLE |
    K_NOT_CO_ACCESSIBLE | K_WEIGHTED_CYCLES | K_UNWEIGHTED_CYCLES)

K_ARC_SORT_PROPERTIES = (
    K_EXPANDED | K_MUTABLE | K_ERROR | K_ACCEPTOR | K_NOT_ACCEPTOR |
    K_I_DETERMINISTIC | K_NON_I_DETERMINISTIC | K_O_DETERMINISTIC |
    K_NON_O_DETERMINISTIC | K_EPSILONS | K_NO_EPSILONS | K_I_EPSILONS |
    K_NO_I_EPSILONS | K_O_EPSILONS | K_NO_O_EPSILONS | K_WEIGHTED |
    K_UNWEIGHTED | K_CYCLIC | K_ACYCLIC | K_INITIAL_CYCLIC |
    K_INITIAL_ACYCLIC | K_TOP_SORTED | K_NOT_TOP_SORTED | K_ACCESSIBLE |
    K_NOT_ACCESSIBLE | K_CO_ACCESSIBLE | K_NOT_CO_ACCESSIBLE | K_STRING |
    K_NOT_STRING | K_WEIGHTED_CYCLES | K_UNWEIGHTED_CYCLES)


def set_start_properties(inprops):
    outprops = inprops & K_SET_START_PROPERTIES
    if inprops & K_ACYCLIC:
        outprops |= K_INITIAL_ACYCLIC
    return outprops


def add_state_properties(inprops):
    return inprops & K_ADD_STATE_PROPERTIES


def set_final_properties(inprops, old_weight, new_weight):
    zero, one = W_ZERO_MARK, W_ONE_MARK
    outprops = inprops
    if old_weight != zero and old_weight != one:
        outprops &= ~K_WEIGHTED
    if new_weight != zero and new_weight != one:
        outprops |= K_WEIGHTED
        outprops &= ~K_UNWEIGHTED
    return outprops & (K_SET_FINAL_PROPERTIES | K_WEIGHTED | K_UNWEIGHTED)


def add_arc_properties(inprops, s, arc, prev_arc):
    ilabel, olabel, weight, nextstate = arc
    zero, one = W_ZERO_MARK, W_ONE_MARK
    outprops = inprops
    if ilabel != olabel:
        outprops |= K_NOT_ACCEPTOR
        outprops &= ~K_ACCEPTOR
    if ilabel == 0:
        outprops |= K_I_EPSILONS
        outprops &= ~K_NO_I_EPSILONS
        if olabel == 0:
            outprops |= K_EPSILONS
            outprops &= ~K_NO_EPSILONS
    if olabel == 0:
        outprops |= K_O_EPSILONS
        outprops &= ~K_NO_O_EPSILONS
    if prev_arc is not None:
        if prev_arc[0] > ilabel:
            outprops |= K_NOT_ILABEL_SORTED
            outprops &= ~K_ILABEL_SORTED
        if prev_arc[1] > olabel:
            outprops |= K_NOT_OLABEL_SORTED
            outprops &= ~K_OLABEL_SORTED
    if weight != zero and weight != one:
        outprops |= K_WEIGHTED
        outprops &= ~K_UNWEIGHTED
    if nextstate <= s:
        outprops |= K_NOT_TOP_SORTED
        outprops &= ~K_TOP_SORTED
    outprops &= (K_ADD_ARC_PROPERTIES | K_ACCEPTOR | K_NO_EPSILONS |
                 K_NO_I_EPSILONS | K_NO_O_EPSILONS | K_ILABEL_SORTED |
                 K_OLABEL_SORTED | K_UNWEIGHTED | K_TOP_SORTED)
    if outprops & K_TOP_SORTED:
        outprops |= K_ACYCLIC | K_INITIAL_ACYCLIC
    return outprops


def delete_states_properties(inprops):
    return inprops & K_DELETE_STATES_PROPERTIES


def delete_all_states_properties(inprops, staticprops):
    return (inprops & K_ERROR) | K_NULL_PROPERTIES | staticprops


def delete_arcs_properties(inprops):
    return inprops & K_DELETE_ARCS_PROPERTIES


def invert_properties(inprops):
    outprops = ((K_EXPANDED | K_MUTABLE | K_ERROR | K_ACCEPTOR |
                 K_NOT_ACCEPTOR | K_EPSILONS | K_NO_EPSILONS | K_WEIGHTED |
                 K_UNWEIGHTED | K_WEIGHTED_CYCLES | K_UNWEIGHTED_CYCLES |
                 K_CYCLIC | K_ACYCLIC | K_INITIAL_CYCLIC | K_INITIAL_ACYCLIC |
                 K_TOP_SORTED | K_NOT_TOP_SORTED | K_ACCESSIBLE |
                 K_NOT_ACCESSIBLE | K_CO_ACCESSIBLE | K_NOT_CO_ACCESSIBLE |
                 K_STRING | K_NOT_STRING) & inprops)
    if K_I_DETERMINISTIC & inprops:
        outprops |= K_O_DETERMINISTIC
    if K_NON_I_DETERMINISTIC & inprops:
        outprops |= K_NON_O_DETERMINISTIC
    if K_O_DETERMINISTIC & inprops:
        outprops |= K_I_DETERMINISTIC
    if K_NON_O_DETERMINISTIC & inprops:
        outprops |= K_NON_I_DETERMINISTIC
    if K_I_EPSILONS & inprops:
        outprops |= K_O_EPSILONS
    if K_NO_I_EPSILONS & inprops:
        outprops |= K_NO_O_EPSILONS
    if K_O_EPSILONS & inprops:
        outprops |= K_I_EPSILONS
    if K_NO_O_EPSILONS & inprops:
        outprops |= K_NO_I_EPSILONS
    if K_ILABEL_SORTED & inprops:
        outprops |= K_OLABEL_SORTED
    if K_NOT_ILABEL_SORTED & inprops:
        outprops |= K_NOT_OLABEL_SORTED
    if K_OLABEL_SORTED & inprops:
        outprops |= K_ILABEL_SORTED
    if K_NOT_OLABEL_SORTED & inprops:
        outprops |= K_NOT_ILABEL_SORTED
    return outprops


# ---------------------------------------------------------------------------
# Mutable VectorFst with faithful incremental property updates.

class Arc:
    __slots__ = ('ilabel', 'olabel', 'weight', 'nextstate')

    def __init__(self, ilabel, olabel, weight, nextstate):
        self.ilabel = ilabel
        self.olabel = olabel
        self.weight = weight
        self.nextstate = nextstate


# Weight zero/one markers used by the incremental property updates.  Lattice
# weights are (w1, w2); compact weights are ((w1, w2), tid-string).  Property
# functions only compare against these markers.
W_ZERO_MARK = (INF, INF)
W_ONE_MARK = (0.0, 0.0)


def compact_weight(weight, string):
    return (weight, string)


class VectorFst:
    def __init__(self, weight_marks=None):
        self.start = None
        self.states = []  # list of [arcs list, final weight or None]
        self.props = K_NULL_PROPERTIES | K_STATIC_PROPERTIES
        # (zero, one) markers for the current weight type
        if weight_marks is None:
            self.zero_w = (INF, INF)
            self.one_w = (0.0, 0.0)
        else:
            self.zero_w, self.one_w = weight_marks

    def num_states(self):
        return len(self.states)

    def add_state(self):
        self.states.append([[], None])
        self.props = add_state_properties(self.props)
        return len(self.states) - 1

    def set_start(self, s):
        self.start = s
        self.props = set_start_properties(self.props)

    def set_final(self, s, weight):
        global W_ZERO_MARK, W_ONE_MARK
        old = self.states[s][1]
        if weight is not None and weight == self.zero_w:
            weight = None
        self.states[s][1] = weight
        W_ZERO_MARK, W_ONE_MARK = self.zero_w, self.one_w
        try:
            self.props = set_final_properties(
                self.props,
                self.zero_w if old is None else old,
                self.zero_w if weight is None else weight)
        finally:
            W_ZERO_MARK, W_ONE_MARK = (INF, INF), (0.0, 0.0)

    def final(self, s):
        w = self.states[s][1]
        return self.zero_w if w is None else w

    def add_arc(self, s, arc):
        global W_ZERO_MARK, W_ONE_MARK
        arcs = self.states[s][0]
        prev = arcs[-1] if arcs else None
        arcs.append(arc)
        W_ZERO_MARK, W_ONE_MARK = self.zero_w, self.one_w
        try:
            self.props = add_arc_properties(
                self.props, s,
                (arc.ilabel, arc.olabel, arc.weight, arc.nextstate),
                (prev.ilabel, prev.olabel, prev.weight, prev.nextstate)
                if prev is not None else None)
        finally:
            W_ZERO_MARK, W_ONE_MARK = (INF, INF), (0.0, 0.0)


    def set_value(self, s, index, arc):
        # MutableArcIterator::SetValue (OpenFst 1.5.3 vector-fst.h): the
        # trailing &= mask does not include kILabelSorted / kTopSorted, so any
        # SetValue clears them.
        self.states[s][0][index] = arc
        self.props &= (K_SET_ARC_PROPERTIES | K_ACCEPTOR | K_NOT_ACCEPTOR |
                       K_EPSILONS | K_NO_EPSILONS | K_I_EPSILONS |
                       K_NO_I_EPSILONS | K_O_EPSILONS | K_NO_O_EPSILONS |
                       K_WEIGHTED | K_UNWEIGHTED)

    def delete_arcs(self, s):
        self.states[s][0] = []
        self.props = delete_arcs_properties(self.props)

    def delete_states(self, keep):
        """OpenFst DeleteStates(dstates): removes the listed states and
        compacts the survivors (relative order kept).  Arcs whose target
        was deleted are DROPPED (vector-fst.h DeleteStates remaps kept
        targets and removes the rest) — leaving -1 nextstates would
        silently mis-index later DFS walks."""
        if not keep:
            self.states = []
            self.start = None
            self.props = delete_all_states_properties(
                self.props, K_STATIC_PROPERTIES)
            return
        newid = [-1] * len(self.states)
        for new, old in enumerate(keep):
            newid[old] = new
        kept = []
        for old in keep:
            arcs, final = self.states[old]
            kept_arcs = []
            for arc in arcs:
                target = newid[arc.nextstate]
                if target != -1:
                    arc.nextstate = target
                    kept_arcs.append(arc)
            kept.append([kept_arcs, final])
        self.states = kept
        if self.start is not None:
            self.start = newid[self.start]
        self.props = delete_states_properties(self.props)

    def delete_all_states(self):
        self.states = []
        self.start = None
        self.props = delete_all_states_properties(
            self.props, K_STATIC_PROPERTIES)


# ---------------------------------------------------------------------------
# DfsVisit / TopSort / StateSort / Connect / ArcSort / Invert

def dfs_visit(fst, visitor):
    """OpenFst 1.5.3 dfs-visit.h DfsVisit (AnyArcFilter), for expanded FSTs.

    visitor: object with init_visit(fst), init_state(s, root) -> bool,
    tree_arc(s, arc) -> bool, back_arc(s, arc), forward_or_cross_arc(s, arc),
    finish_state(s, parent, arc_or_None), finish_visit().
    """
    visitor.init_visit(fst)
    start = fst.start
    if start is None:
        visitor.finish_visit()
        return
    nstates = len(fst.states)
    color = [0] * nstates          # 0 white, 1 grey, 2 black
    root = start
    dfs = True
    while dfs and root < nstates:
        color[root] = 1
        # stack entries: [state, arc index]
        stack = [[root, 0]]
        dfs = visitor.init_state(root, root)
        while stack:
            entry = stack[-1]
            s = entry[0]
            if s >= len(color):
                color.extend([0] * (s + 1 - len(color)))
            arcs = fst.states[s][0]
            if not dfs or entry[1] >= len(arcs):
                color[s] = 2
                stack.pop()
                if stack:
                    parent = stack[-1]
                    parcs = fst.states[parent[0]][0]
                    visitor.finish_state(s, parent[0],
                                        parcs[parent[1]] if parcs else None)
                    parent[1] += 1
                else:
                    visitor.finish_state(s, None, None)
                continue
            arc = arcs[entry[1]]
            if arc.nextstate >= len(color):
                color.extend([0] * (arc.nextstate + 1 - len(color)))
            nxt = arc.nextstate
            c = color[nxt]
            if c == 0:
                dfs = visitor.tree_arc(s, arc)
                if not dfs:
                    continue
                color[nxt] = 1
                stack.append([nxt, 0])
                dfs = visitor.init_state(nxt, root)
            elif c == 1:
                dfs = visitor.back_arc(s, arc)
                entry[1] += 1
            else:
                dfs = visitor.forward_or_cross_arc(s, arc)
                entry[1] += 1
        if not stack:
            pass
        # find next tree root
        if root == start:
            root = 0
        else:
            root += 1
        while root < len(color) and color[root] != 0:
            root += 1
    visitor.finish_visit()


class TopOrderVisitor:
    def __init__(self):
        self.order = None
        self.acyclic = None
        self._finish = None

    def init_visit(self, fst):
        self._finish = []
        self.acyclic = True

    def init_state(self, s, root):
        return True

    def tree_arc(self, s, arc):
        return True

    def back_arc(self, s, arc):
        self.acyclic = False
        return False

    def forward_or_cross_arc(self, s, arc):
        return True

    def finish_state(self, s, parent, arc):
        self._finish.append(s)

    def finish_visit(self):
        if self.acyclic:
            n = len(self._finish)
            self.order = [-1] * n
            for i in range(n):
                # order[old] = new position; states pop in reverse finish
                # order, i.e. the first finished state goes last.
                self.order[self._finish[n - 1 - i]] = i


def state_sort(fst, order):
    """OpenFst 1.5.3 statesort.h StateSort: order[i] = new id of old state i."""
    if len(order) != len(fst.states):
        raise RuntimeError('StateSort: bad order size')
    if fst.start is None:
        return
    props = fst.props & K_STATE_SORT_PROPERTIES
    newid = [0] * len(order)
    for old, new in enumerate(order):
        newid[old] = new
    new_states = [None] * len(order)
    for old, new in enumerate(order):
        new_states[new] = fst.states[old]
    for entry in new_states:
        if entry is None:
            raise RuntimeError('StateSort: bad order permutation')
        for arc in entry[0]:
            arc.nextstate = newid[arc.nextstate]
    fst.states = new_states
    if fst.start is not None:
        fst.start = newid[fst.start]
    fst.props = props | 0  # SetProperties(props, kFstProperties)


def top_sort(fst):
    visitor = TopOrderVisitor()
    dfs_visit(fst, visitor)
    if visitor.acyclic:
        state_sort(fst, visitor.order)
        fst.props |= (K_ACYCLIC | K_INITIAL_ACYCLIC | K_TOP_SORTED)
    else:
        fst.props |= (K_CYCLIC | K_NOT_TOP_SORTED)
    return visitor.acyclic


class SccVisitor:
    """OpenFst 1.5.3 connect.h SccVisitor (access/coaccess only)."""

    def init_visit(self, fst):
        self.fst = fst
        self.start = fst.start
        self.access = []
        self.coaccess = []
        self.dfnumber = []
        self.lowlink = []
        self.onstack = []
        self.stack = []
        self.nstates = 0
        self.root_props = 0

    def init_state(self, s, root):
        self.stack.append(s)
        while len(self.dfnumber) <= s:
            self.access.append(False)
            self.coaccess.append(False)
            self.dfnumber.append(-1)
            self.lowlink.append(-1)
            self.onstack.append(False)
        self.dfnumber[s] = self.nstates
        self.lowlink[s] = self.nstates
        self.onstack[s] = True
        self.access[s] = (root == self.start)
        self.nstates += 1
        return True

    def tree_arc(self, s, arc):
        return True

    def back_arc(self, s, arc):
        t = arc.nextstate
        if self.dfnumber[t] < self.lowlink[s]:
            self.lowlink[s] = self.dfnumber[t]
        if self.coaccess[t]:
            self.coaccess[s] = True
        return True

    def forward_or_cross_arc(self, s, arc):
        t = arc.nextstate
        if self.dfnumber[t] < self.dfnumber[s] and self.onstack[t]:
            if self.dfnumber[t] < self.lowlink[s]:
                self.lowlink[s] = self.dfnumber[t]
        if self.coaccess[t]:
            self.coaccess[s] = True
        return True

    def finish_state(self, s, parent, arc):
        if self.fst.final(s) != self.fst.zero_w:
            self.coaccess[s] = True
        if self.dfnumber[s] == self.lowlink[s]:
            idx = len(self.stack)
            scc_coaccess = False
            while True:
                idx -= 1
                t = self.stack[idx]
                if self.coaccess[t]:
                    scc_coaccess = True
                if s == t:
                    break
            while True:
                t = self.stack.pop()
                if scc_coaccess:
                    self.coaccess[t] = True
                self.onstack[t] = False
                if s == t:
                    break
        if parent is not None:
            if self.coaccess[s]:
                self.coaccess[parent] = True
            if self.lowlink[s] < self.lowlink[parent]:
                self.lowlink[parent] = self.lowlink[s]

    def finish_visit(self):
        pass


def connect(fst):
    visitor = SccVisitor()
    dfs_visit(fst, visitor)
    keep = [s for s in range(len(fst.states))
            if s < len(visitor.access) and visitor.access[s]
            and visitor.coaccess[s]]
    fst.delete_states(keep)
    fst.props |= (K_ACCESSIBLE | K_CO_ACCESSIBLE)


def invert(fst):
    """ArcMap(fst, InvertMapper): swaps labels, recomputes properties via
    InvertProperties with the full kFstProperties mask."""
    for arcs, _ in fst.states:
        for arc in arcs:
            arc.ilabel, arc.olabel = arc.olabel, arc.ilabel
    fst.props = invert_properties(fst.props)


def arc_sort_ilabel(fst):
    """ArcSort(fst, ILabelCompare).  std::sort is unstable, but raw-lattice
    per-state arc counts are small enough that libc++ uses insertion sort
    (stable); a stable sort is used here.  Properties follow
    ILabelCompare::Properties."""
    for arcs, _ in fst.states:
        arcs.sort(key=lambda arc: arc.ilabel)
    fst.props = ((fst.props & K_ARC_SORT_PROPERTIES) | K_ILABEL_SORTED |
                 (K_OLABEL_SORTED if (fst.props & K_ACCEPTOR) else 0))


# ---------------------------------------------------------------------------
# libc++ std::priority_queue task heap (hole-based sift up/down)

class Task:
    __slots__ = ('state', 'label', 'subset', 'priority_cost')

    def __init__(self, state, label):
        self.state = state
        self.label = label
        self.subset = []
        self.priority_cost = math.inf


class TaskHeap:
    """std::priority_queue<Task*, vector, TaskCompare>: comp(a, b) is
    a.priority_cost > b.priority_cost (a worse than b)."""

    def __init__(self):
        self.c = []

    def __len__(self):
        return len(self.c)

    def _worse(self, a, b):
        return a.priority_cost > b.priority_cost

    def push(self, task):
        self.c.append(task)
        self._sift_up()

    def _sift_up(self):
        # libc++ __sift_up(first, last, comp, len)
        c = self.c
        length = len(c)
        if length > 1:
            length = (length - 2) // 2
            ptr = length
            last = len(c) - 1
            if self._worse(c[ptr], c[last]):
                t = c[last]
                while True:
                    c[last] = c[ptr]
                    last = ptr
                    if length == 0:
                        break
                    length = (length - 1) // 2
                    ptr = length
                    if not self._worse(c[ptr], t):
                        break
                c[last] = t

    def top(self):
        return self.c[0]

    def pop(self):
        # Modern libc++ pop_heap (LLVM 17+, as linked into the EAR binary:
        # Determinize calls std::__1::__floyd_sift_down + __sift_up).
        # __pop_heap: top saved, __floyd_sift_down over the full length moves
        # the hole to a leaf; the old last element fills the hole (or the top
        # if the hole is the last slot), the old top moves to the end, and
        # the moved element sifts up over [first, hole).
        c = self.c
        top = c[0]
        n = len(c)
        if n > 1:
            hole = 0
            child_i = 0
            child = 0
            while True:
                child_i += child + 1
                child = 2 * child + 1
                if (child + 1) < n and self._worse(c[child_i], c[child_i + 1]):
                    child_i += 1
                    child += 1
                c[hole] = c[child_i]
                hole = child_i
                if child > (n - 2) // 2:
                    break
            last = n - 1
            if hole == last:
                c[hole] = top
            else:
                c[hole] = c[last]
                hole += 1
                c[last] = top
                self._sift_up_length(hole)
        c.pop()
        return top

    def _sift_up_length(self, length):
        # __sift_up(first, first + length, comp, length): sifts the element
        # at index length - 1 up within the prefix of the given length.
        c = self.c
        if length > 1:
            level = (length - 2) // 2
            ptr = level
            last = length - 1
            if self._worse(c[ptr], c[last]):
                t = c[last]
                while True:
                    c[last] = c[ptr]
                    last = ptr
                    if level == 0:
                        break
                    level = (level - 1) // 2
                    ptr = level
                    if not self._worse(c[ptr], t):
                        break
                c[last] = t

    def _sift_down(self, length, start):
        # libc++ __sift_down(first, comp, len, start); indices relative to 0.
        c = self.c
        child = start
        if length < 2 or (length - 2) // 2 < child:
            return
        child = 2 * child + 1
        child_i = child
        if (child + 1) < length and self._worse(c[child_i], c[child_i + 1]):
            child_i += 1
            child += 1
        if self._worse(c[child_i], c[start]):
            return
        top = c[start]
        while True:
            c[start] = c[child_i]
            start = child_i
            if (length - 2) // 2 < child:
                break
            child = 2 * child + 1
            child_i = child
            if (child + 1) < length and self._worse(c[child_i],
                                                    c[child_i + 1]):
                child_i += 1
                child += 1
            if not self._worse(c[child_i], top):
                break
        c[start] = top


# ---------------------------------------------------------------------------
# LatticeDeterminizerPruned (kaldi 5.4 lat/determinize-lattice-pruned.cc)

def wstr_compare(wa, sa, wb, sb):
    """Compare(weight, string) used inside the determinizer: weight first,
    then the string (longer is 'smaller', then lexicographic)."""
    c = w_compare(wa, wb)
    if c != 0:
        return c
    if sa == sb:
        return 0
    la, lb = len(sa), len(sb)
    if la > lb:
        return -1
    if la < lb:
        return 1
    for x, y in zip(sa, sb):
        if x < y:
            return -1
        if x > y:
            return 1
    return 0


class TempArc:
    __slots__ = ('ilabel', 'string', 'nextstate', 'weight')

    def __init__(self, ilabel, string, nextstate, weight):
        self.ilabel = ilabel
        self.string = string
        self.nextstate = nextstate
        self.weight = weight


class OutputStateRec:
    __slots__ = ('minimal_subset', 'arcs', 'forward_cost')

    def __init__(self, minimal_subset, forward_cost):
        self.minimal_subset = minimal_subset
        self.arcs = []
        self.forward_cost = forward_cost


def _subset_signature(subset):
    return tuple((elem[0], elem[1]) for elem in subset)


def _subsets_equal(sub1, sub2, delta):
    if len(sub1) != len(sub2):
        return False
    for e1, e2 in zip(sub1, sub2):
        if e1[0] != e2[0] or e1[1] != e2[1]:
            return False
        if not w_approx_equal(e1[2], e2[2], delta):
            return False
    return True


class Determinizer:
    def __init__(self, ifst, beam, delta, max_mem=50000000):
        self.ifst = ifst
        self.beam = beam
        self.delta = delta
        self.max_mem = max_mem
        self.output_states = []
        self.minimal_hash = {}   # signature -> [(subset, state_id)]
        self.initial_hash = {}   # signature -> [(subset, elem)]
        self.queue = TaskHeap()
        self.backward = []
        self.cutoff = None
        self.isymbol_or_final = {}

    # -- helpers ---------------------------------------------------------
    def is_isymbol_or_final(self, state):
        cached = self.isymbol_or_final.get(state)
        if cached is not None:
            return cached
        result = False
        if not w_is_zero(self.ifst.final(state)):
            result = True
        else:
            for arc in self.ifst.states[state][0]:
                if arc.ilabel != 0 and not w_is_zero(arc.weight):
                    result = True
                    break
        self.isymbol_or_final[state] = result
        return result

    def convert_to_minimal(self, subset):
        subset[:] = [elem for elem in subset
                     if self.is_isymbol_or_final(elem[0])]

    def compute_backward_weight(self):
        fst = self.ifst
        self.backward = [0.0] * len(fst.states)
        for s in range(len(fst.states) - 1, -1, -1):
            cost = w_to_cost(fst.final(s))
            for arc in fst.states[s][0]:
                candidate = w_to_cost(arc.weight) + self.backward[
                    arc.nextstate]
                if candidate < cost:
                    cost = candidate
            self.backward[s] = cost
        if fst.start is None:
            return
        best = self.backward[fst.start]
        if best == math.inf:
            sys.stderr.write('phone_det: warning: total weight is zero\n')
        self.cutoff = best + self.beam

    def epsilon_closure(self, subset):
        # Fork semantics (validated against the binary): the closure walks its
        # cur_subset unordered_map and copies elements out in libc++
        # unordered_map iteration order == REVERSE of first-insertion order
        # (re-assignments do not move entries), and there is NO std::sort at
        # the end (Kaldi 5.4 sorts by state; the fork does not).
        cur = {}
        heap = []
        serial = 0
        sorted_arcs = (self.ifst.props & K_ILABEL_SORTED) != 0
        replaced = False
        insertion = []
        for elem in subset:
            heapq.heappush(heap, (elem[0], serial, elem))
            serial += 1
            cur[elem[0]] = elem
            insertion.append(elem[0])
        while heap:
            _, _, elem = heapq.heappop(heap)
            if replaced and cur[elem[0]] != elem:
                continue
            arcs = self.ifst.states[elem[0]][0]
            for index, arc in enumerate(arcs):
                if sorted_arcs and arc.ilabel != 0:
                    break
                if arc.ilabel != 0 or w_is_zero(arc.weight):
                    continue
                next_state = arc.nextstate
                next_weight = w_times(elem[2], arc.weight)
                string = elem[1] + (arc.olabel,) if arc.olabel else elem[1]
                existing = cur.get(next_state)
                if existing is None:
                    nelem = (next_state, string, next_weight)
                    cur[next_state] = nelem
                    insertion.append(next_state)
                    heapq.heappush(heap, (next_state, serial, nelem))
                    serial += 1
                else:
                    comp = w_compare(next_weight, existing[2])
                    if comp == 0:
                        comp = wstr_compare(next_weight, string,
                                            existing[2], existing[1])
                    if comp == 1:
                        nelem = (next_state, string, next_weight)
                        cur[next_state] = nelem
                        heapq.heappush(heap, (next_state, serial, nelem))
                        serial += 1
                        replaced = True
        subset[:] = [cur[state] for state in reversed(insertion)]

    def normalize_subset(self, subset):
        """Returns (tot_weight, common_string); mutates subset in place."""
        if not subset:
            sys.stderr.write('phone_det: warning: empty subset\n')
            return w_zero(), ()
        common = list(subset[0][1])
        weight = subset[0][2]
        for elem in subset[1:]:
            weight = w_plus(weight, elem[2])
            # ReduceToCommonPrefix(elem.string, &common): walk both from the
            # end; the earliest mismatch bounds the prefix.
            a = elem[1]
            b_len = min(len(a), len(common))
            pos = b_len
            while pos != 0:
                if a[pos - 1] != common[pos - 1]:
                    b_len = pos - 1
                pos -= 1
            if b_len != len(common):
                del common[b_len:]
        prefix_len = len(common)
        out = []
        for elem in subset:
            out.append((elem[0], elem[1][prefix_len:] if prefix_len else
                        elem[1], w_divide(elem[2], weight)))
        subset[:] = out
        return weight, tuple(common)

    def make_subset_unique(self, subset):
        # Elements arrive sorted on state; merge equal states keeping the
        # better (weight, string) by the internal Compare.
        out = []
        for elem in subset:
            if out and out[-1][0] == elem[0]:
                if wstr_compare(elem[2], elem[1], out[-1][2],
                                out[-1][1]) == 1:
                    out[-1] = elem
            else:
                out.append(elem)
        subset[:] = out

    def minimal_to_state_id(self, subset, forward_cost):
        """Fork semantics (binary-validated): a minimal-hash hit does NOT
        return the existing state.  The forward-cost check only emits the
        KALDI_WARN ("new cost is less"); every branch falls through to the
        create path.  Merging happens exclusively via initial_hash_."""
        sig = _subset_signature(subset)
        for cand_subset, state_id in self.minimal_hash.get(sig, ()):
            if _subsets_equal(cand_subset, subset, self.delta):
                if forward_cost < \
                        self.output_states[state_id].forward_cost - 0.1:
                    sys.stderr.write(
                        'phone_det: warn: new cost %r < stored %r\n'
                        % (forward_cost,
                           self.output_states[state_id].forward_cost))
                break
        state_id = len(self.output_states)
        record = OutputStateRec(list(subset), forward_cost)
        self.minimal_hash.setdefault(sig, []).append((list(subset),
                                                       state_id))
        self.output_states.append(record)
        self.process_final(state_id)
        self.process_transitions(state_id)
        return state_id

    def initial_to_state_id(self, subset_in, forward_cost):
        sig = _subset_signature(subset_in)
        for cand_subset, elem in self.initial_hash.get(sig, ()):
            if _subsets_equal(cand_subset, subset_in, self.delta):
                return elem[0], elem[1], elem[2]
        subset = list(subset_in)
        self.epsilon_closure(subset)
        self.convert_to_minimal(subset)
        weight, common = self.normalize_subset(subset)
        forward_cost += w_to_cost(weight)
        state_id = self.minimal_to_state_id(subset, forward_cost)
        self.initial_hash.setdefault(sig, []).append((list(subset_in),
                                                     (state_id, weight,
                                                      common)))
        return state_id, weight, common

    def process_final(self, ostate_id):
        state = self.output_states[ostate_id]
        final_weight = None
        final_string = ()
        is_final = False
        for elem in state.minimal_subset:
            this_weight = w_times(elem[2], self.ifst.final(elem[0]))
            this_string = elem[1]
            if not w_is_zero(this_weight) and (
                    not is_final or
                    wstr_compare(this_weight, this_string, final_weight,
                                 final_string) == 1):
                is_final = True
                final_weight = this_weight
                final_string = this_string
        if is_final and w_to_cost(final_weight) + \
                state.forward_cost <= self.cutoff:
            state.arcs.append(TempArc(0, final_string, None, final_weight))

    def process_transitions(self, ostate_id):
        state = self.output_states[ostate_id]
        all_elems = []
        for elem in state.minimal_subset:
            for arc in self.ifst.states[elem[0]][0]:
                if arc.ilabel == 0 or w_is_zero(arc.weight):
                    continue
                string = (elem[1] if arc.olabel == 0
                          else elem[1] + (arc.olabel,))
                all_elems.append((arc.ilabel,
                                  (arc.nextstate, string,
                                   w_times(elem[2], arc.weight))))
        all_elems.sort(key=lambda pair: (pair[0], pair[1][0]))
        index = 0
        while index < len(all_elems):
            ilabel = all_elems[index][0]
            task = Task(ostate_id, ilabel)
            while index < len(all_elems) and all_elems[index][0] == ilabel:
                elem = all_elems[index][1]
                task.subset.append(elem)
                task.priority_cost = min(
                    task.priority_cost,
                    w_to_cost(elem[2]) + self.backward[elem[0]])
                index += 1
            task.priority_cost += state.forward_cost
            if task.priority_cost > self.cutoff:
                continue
            self.make_subset_unique(task.subset)
            self.queue.push(task)

    def process_transition(self, ostate_id, ilabel, subset):
        forward_cost = self.output_states[ostate_id].forward_cost
        tot_weight, common_str = self.normalize_subset(subset)
        forward_cost += w_to_cost(tot_weight)
        nextstate, next_weight, next_common = self.initial_to_state_id(
            subset, forward_cost)
        common_str = common_str + next_common
        tot_weight = w_times(tot_weight, next_weight)
        self.output_states[ostate_id].arcs.append(
            TempArc(ilabel, common_str, nextstate, tot_weight))

    def initialize_determinization(self):
        self.compute_backward_weight()
        fst = self.ifst
        start = fst.start
        if start is None:
            return
        subset = [(start, (), w_one())]
        self.epsilon_closure(subset)
        self.convert_to_minimal(subset)
        record = OutputStateRec(list(subset), 0.0)
        self.minimal_hash.setdefault(_subset_signature(subset),
                                     []).append((list(subset), 0))
        self.output_states.append(record)
        self.process_final(0)
        self.process_transitions(0)

    def determinize(self):
        self.initialize_determinization()
        while len(self.queue):
            task = self.queue.top()
            self.queue.pop()
            self.process_transition(task.state, task.label, task.subset)
        if len(self.queue):
            effective = self.queue.top().priority_cost - \
                self.backward[self.ifst.start]
        else:
            effective = self.beam
        return effective

    # -- output ----------------------------------------------------------
    def output_arcs(self, ofst):
        """Output(MutableFst<Arc>*): strings become chained olabel arcs."""
        ofst.delete_all_states()
        nstates = len(self.output_states)
        if nstates == 0:
            ofst.start = None
            return
        for _ in range(nstates):
            ofst.add_state()
        ofst.set_start(0)
        for state_id, state in enumerate(self.output_states):
            for temp_arc in state.arcs:
                seq = temp_arc.string
                if temp_arc.nextstate is None:
                    cur = state_id
                    for i in range(len(seq)):
                        next_state = ofst.add_state()
                        weight = temp_arc.weight if i == 0 else w_one()
                        ofst.add_arc(cur, Arc(0, seq[i], weight, next_state))
                        cur = next_state
                    ofst.set_final(
                        cur, temp_arc.weight if not seq else w_one())
                else:
                    cur = state_id
                    for i in range(len(seq) - 1):
                        next_state = ofst.add_state()
                        weight = temp_arc.weight if i == 0 else w_one()
                        ilabel = temp_arc.ilabel if i == 0 else 0
                        ofst.add_arc(cur, Arc(ilabel, seq[i], weight,
                                              next_state))
                        cur = next_state
                    weight = temp_arc.weight if len(seq) <= 1 else w_one()
                    ilabel = temp_arc.ilabel if len(seq) <= 1 else 0
                    olabel = seq[-1] if seq else 0
                    ofst.add_arc(cur, Arc(ilabel, olabel, weight,
                                          temp_arc.nextstate))

    def output_compact(self, ofst):
        """Output(MutableFst<CompactArc>*): acceptor arcs (ilabel == olabel)
        with the string folded into the weight."""
        ofst.delete_all_states()
        nstates = len(self.output_states)
        if nstates == 0:
            ofst.start = None
            return
        for _ in range(nstates):
            ofst.add_state()
        ofst.set_start(0)
        for state_id, state in enumerate(self.output_states):
            for temp_arc in state.arcs:
                weight = (temp_arc.weight, temp_arc.string)
                if temp_arc.nextstate is None:
                    ofst.set_final(state_id, weight)
                else:
                    ofst.add_arc(state_id, Arc(temp_arc.ilabel,
                                               temp_arc.ilabel, weight,
                                               temp_arc.nextstate))

# ---------------------------------------------------------------------------
# DeterminizeLatticeInsertPhones / DeletePhones (kaldi 5.4)

def tid_to_phone(tid):
    return (tid + 1) // 2


def tid_is_self_loop(tid):
    return (tid % 2) == 1


def highest_numbered_input_symbol(fst):
    highest = 0
    for arcs, _ in fst.states:
        for arc in arcs:
            if arc.ilabel > highest:
                highest = arc.ilabel
    return highest


def insert_phones(fst):
    """First-pass transition model: one-state phones, tid 2(p-1)+1 = self
    loop, tid 2(p-1)+2 = exit; TransitionIdToHmmState(tid) == 0 always, so
    the insert predicate reduces to 'exit tid' (even tids)."""
    first_phone_label = highest_numbered_input_symbol(fst) + 1
    state = 0
    while state < len(fst.states):
        if state != fst.start:
            arcs = fst.states[state][0]
            index = 0
            while index < len(arcs):
                arc = arcs[index]
                if (arc.olabel != 0 and not tid_is_self_loop(arc.olabel)):
                    phone = tid_to_phone(arc.olabel)
                    if arc.ilabel == 0:
                        arc.ilabel = first_phone_label + phone
                    else:
                        additional = fst.add_state()
                        next_state = arc.nextstate
                        arc.nextstate = additional
                        fst.add_arc(additional,
                                    Arc(first_phone_label + phone, 0,
                                        w_one(), next_state))
                fst.set_value(state, index, arc)
                index += 1
        state += 1
    return first_phone_label


def delete_phones(fst, first_phone_label):
    for state in range(len(fst.states)):
        arcs = fst.states[state][0]
        for index in range(len(arcs)):
            arc = arcs[index]
            if arc.ilabel >= first_phone_label:
                arc.ilabel = 0
            fst.set_value(state, index, arc)


# ---------------------------------------------------------------------------
# Drivers

def known_topsorted(fst):
    if fst.props & K_TOP_SORTED:
        return True
    if fst.props & K_NOT_TOP_SORTED:
        return False
    ok = all(arc.nextstate > s
             for s, (arcs, _) in enumerate(fst.states) for arc in arcs)
    if ok:
        fst.props |= K_TOP_SORTED
    else:
        fst.props |= K_NOT_TOP_SORTED
    return ok


def determinize_lattice_pruned(ifst, beam, delta, compact):
    det = Determinizer(ifst, beam, delta)
    effective = det.determinize()
    if effective < beam * 0.5 and beam != math.inf:
        raise RuntimeError(
            'phone_det: retry path (PruneLattice) triggered, effective=%r'
            % effective)
    if compact:
        ofst = VectorFst(weight_marks=(((INF, INF), ()), ((0.0, 0.0), ())))
        det.output_compact(ofst)
    else:
        ofst = ifst
        det.output_arcs(ofst)
    return ofst


def determinize_word_lattice(raw, beam=5.0, delta=K_DELTA):
    """fst::DeterminizeLatticePhonePrunedWrapper semantics (5.4):
    Connect(raw) is the caller's job.  Returns the compact word lattice."""
    fst = raw
    invert(fst)
    if not known_topsorted(fst):
        if not top_sort(fst):
            raise RuntimeError('phone_det: TopSort of raw lattice failed')
    arc_sort_ilabel(fst)

    first_phone_label = insert_phones(fst)
    if not top_sort(fst):
        raise RuntimeError('phone_det: TopSort after InsertPhones failed')
    determinize_lattice_pruned(fst, beam, delta, compact=False)
    delete_phones(fst, first_phone_label)
    if not top_sort(fst):
        raise RuntimeError('phone_det: TopSort after DeletePhones failed')

    compact = determinize_lattice_pruned(fst, beam, delta, compact=True)
    connect(compact)
    return compact


def create_super_final(fst):
    # NOT called by the runtime pipeline (see run_pipeline): kept for
    # reference experiments only.  Stock kaldi semantics — single final +
    # One weight + no out-arcs -> no-op.
    num_states = len(fst.states)
    final_states = [s for s in range(num_states) if fst.final(s) != fst.zero_w]
    if len(final_states) == 1:
        if fst.final(final_states[0]) == fst.one_w:
            if not fst.states[final_states[0]][0]:
                return final_states[0]
    final_state = fst.add_state()
    fst.set_final(final_state, fst.one_w)
    for s in final_states:
        weight = fst.final(s)
        fst.set_final(s, fst.zero_w)
        fst.add_arc(s, Arc(0, 0, weight, final_state))
    return final_state


def top_sort_compact_if_needed(fst):
    if not (fst.props & K_TOP_SORTED):
        if not top_sort(fst):
            raise RuntimeError('phone_det: TopSortCompactLattice failed')


def scale_w2(fst, factor):
    for arcs, _ in fst.states:
        for arc in arcs:
            weight, string = arc.weight
            arc.weight = ((weight[0], f32(weight[1] * factor)), string)
    for state in range(len(fst.states)):
        final = fst.states[state][1]
        if final is not None:
            weight, string = final
            fst.states[state][1] = ((weight[0], f32(weight[1] * factor)),
                                    string)


# ---------------------------------------------------------------------------
# Capture loaders

def load_rawlat(path):
    """GetRawLattice capture -> VectorFst (LatticeWeight, tid ilabels)."""
    for line in open(path):
        record = json.loads(line)
        if record.get('event') != 'rawlat':
            continue
        lat = record['lat']
        fst = VectorFst()
        for _ in range(lat['n']):
            fst.add_state()
        for state, entry in enumerate(lat['states']):
            if entry is None:
                continue
            for arc in entry.get('arcs', ()):
                ilabel, olabel, w1, w2, nextstate = arc[:5]
                fst.add_arc(state, Arc(int(ilabel), int(olabel),
                                       (w1, w2), int(nextstate)))
        for state, entry in enumerate(lat['states']):
            if entry is None:
                continue
            final = entry.get('final')
            if final and final[0] != INF and final[1] != INF:
                fst.set_final(state, (final[0], final[1]))
        fst.set_start(lat['start'])
        return fst
    raise SystemExit('no rawlat event in ' + path)


def load_wordlat_capture(path, call=1):
    for line in open(path):
        record = json.loads(line)
        if record.get('event') == 'lattice_in' and record.get('call') == call:
            return record
    raise SystemExit('no lattice_in call=%d in %s' % (call, path))


def capture_paths(record):
    states = record['states']
    out = []

    def dfs(state, words, w1, w2, tids):
        entry = states[state]
        if entry is None:
            return
        final = entry.get('final')
        if final and final[0] != INF:
            out.append((tuple(words), w1 + final[0], w2 + final[1],
                        tuple(tids)))
        for arc in entry['arcs']:
            if len(arc) >= 7:
                ilabel, olabel, a1, a2, next_state, _slen, ids = arc
            else:
                ilabel, olabel, a1, a2, next_state = arc[:5]
                ids = []
            if not (0 <= next_state < len(states)):
                continue
            dfs(next_state,
                words + ([olabel] if olabel else []),
                w1 + a1, w2 + a2,
                tids + list(ids))

    dfs(record.get('start', 0) or 0, [], 0.0, 0.0, [])
    return out


# ---------------------------------------------------------------------------
# Compact lattice utilities

def compact_paths(fst):
    out = []

    def dfs(state, words, w1, w2, tids):
        arcs, final = fst.states[state]
        if final is not None:
            weight, string = final
            out.append((tuple(words), w1 + weight[0], w2 + weight[1],
                        tuple(tids) + tuple(string)))
        for arc in arcs:
            (weight, string) = arc.weight
            dfs(arc.nextstate,
                words + ([arc.olabel] if arc.olabel else []),
                w1 + weight[0], w2 + weight[1],
                tids + list(string))

    if fst.start is not None:
        dfs(fst.start, [], 0.0, 0.0, [])
    return out


def raw_paths_within_beam(fst, beam):
    """All complete raw-lattice paths, with the best (w1+w2, w1) variant per
    word sequence, filtered to w1+w2 <= best + beam."""
    from functools import lru_cache
    order = []

    def topo_order():
        # raw lattices are DAGs
        color = [0] * len(fst.states)

        def visit(s):
            if color[s]:
                return
            color[s] = 1
            for arc in fst.states[s][0]:
                visit(arc.nextstate)
            color[s] = 2
            order.append(s)

        for s in range(len(fst.states)):
            visit(s)

    topo_order()
    # best[(state)] -> dict wordseq -> (w1, w2) best variant by
    # (w1+w2, w1) [Kaldi LatticeWeight::Compare]
    best = {}

    def merge(target, words, weight):
        key = (words, weight)
        cur = target.get(words)
        if cur is None or w_compare(weight, cur) == 1:
            target[words] = weight

    for s in reversed(order):
        acc = {}
        arcs, final = fst.states[s]
        if final is not None and not w_is_zero(final):
            merge(acc, (), final)
        for arc in arcs:
            for words, weight in best.get(arc.nextstate, {}).items():
                merged = w_times(arc.weight, weight)
                merge(acc, ((arc.olabel,) if arc.olabel else ()) + words,
                      merged)
        best[s] = acc
    results = best.get(fst.start, {})
    if not results:
        return [], None
    best_total = min(w_to_cost(w) for w in results.values())
    kept = {words: w for words, w in results.items()
            if w_to_cost(w) <= best_total + beam}
    return sorted(kept.items()), best_total


# ---------------------------------------------------------------------------
# Pipeline

# doEverythingWithRawLattice tail (binary-validated, 2026-11-22): the
# CreateSuperFinal + TopSortCompactLatticeIfNeeded block at 0x3dc604-0x3dc700
# is gated by [decoder+0x299] == 1, and that flag is HARD-ZEROED — the only
# write in the whole binary is the constructor's `strb wzr` (0x1cbaa0); both
# readers (0x3dc5f8 in doEverythingWithRawLattice, 0x27201c in
# OnlineLmRescoringDecoder::runImpl) branch away on != 1.  So the runtime
# NEVER applies a superfinal here: captures confirm it (0011: 9 finals/31
# states, 0023: 4 finals/9 states, no eps arcs; 0039/0146: single real-weight
# final).  The word lattice = DeterminizeLatticePhonePrunedWrapper output
# (already forward-arc/topsorted by construction) + the property-gated
# TopSort at 0x3dc5f4.
def run_pipeline(raw_fst, beam=5.0, delta=K_DELTA, w2_scale=1.5,
                 superfinal=False):
    connect(raw_fst)
    compact = determinize_word_lattice(raw_fst, beam=beam, delta=delta)
    if not known_topsorted(compact):
        top_sort(compact)
    if superfinal:
        # Reference only (kaldi-stock tail); NOT what the runtime does.
        create_super_final(compact)
        top_sort_compact_if_needed(compact)
    if w2_scale is not None:
        scale_w2(compact, w2_scale)
    return compact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rawlat', required=True)
    parser.add_argument('--expect', help='cutoff fp jsonl with lattice_in')
    parser.add_argument('--expect-call', type=int, default=1)
    parser.add_argument('--beam', type=float, default=5.0)
    parser.add_argument('--w2-scale', type=float, default=1.5)
    parser.add_argument('--no-scale', action='store_true')
    parser.add_argument('--dump', help='write the compact lattice as JSON')
    parser.add_argument('--raw-beam-paths', action='store_true',
                        help='also list raw-lattice word sequences within '
                             'the beam but absent from the output')
    args = parser.parse_args()

    raw = load_rawlat(args.rawlat)
    print('raw lattice: %d states' % len(raw.states))
    compact = run_pipeline(raw, beam=args.beam,
                           w2_scale=None if args.no_scale else args.w2_scale)
    print('word lattice: %d states, start=%s' % (len(compact.states),
                                                 compact.start))
    mine = compact_paths(compact)
    mine.sort()
    print('paths: %d' % len(mine))

    if args.dump:
        states = []
        for arcs, final in compact.states:
            entry = {'arcs': [[arc.ilabel, arc.olabel, arc.weight[0][0],
                               arc.weight[0][1], arc.nextstate,
                               len(arc.weight[1]),
                               list(arc.weight[1])] for arc in arcs],
                     'final': ([final[0][0], final[0][1]]
                               if final is not None else
                               [INF, INF])}
            states.append(entry)
        json.dump({'start': compact.start, 'n': len(states),
                   'states': states}, open(args.dump, 'w'))

    if args.expect:
        record = load_wordlat_capture(args.expect, args.expect_call)
        expect = capture_paths(record)
        expect.sort()
        print('expect: %d paths, %d states' %
              (len(expect), len(record['states'])))
        mine_map = {p[0]: p for p in mine}
        exp_map = {p[0]: p for p in expect}
        common = set(mine_map) & set(exp_map)
        missing = set(exp_map) - set(mine_map)
        extra = set(mine_map) - set(exp_map)
        print('matched word sequences: %d/%d  missing=%d extra=%d' %
              (len(common), len(exp_map), len(missing), len(extra)))
        worst = 0.0
        worst_item = None
        for seq in sorted(common):
            _, mw1, mw2, mtids = mine_map[seq]
            _, ew1, ew2, etids = exp_map[seq]
            if mtids != etids:
                print('  TID MISMATCH %s:\n    mine   %s\n    expect %s'
                      % (seq, mtids, etids))
            d = max(abs(mw1 - ew1), abs(mw2 - ew2))
            if d > worst:
                worst, worst_item = d, (seq, (mw1, mw2), (ew1, ew2))
        print('max |w1/w2| diff over matched: %.3g %r'
              % (worst, worst_item))
        for seq in sorted(missing):
            _, ew1, ew2, etids = exp_map[seq]
            print('  MISSING %s w=(%r, %r) tids=%s' % (seq, ew1, ew2, etids))
        for seq in sorted(extra):
            _, mw1, mw2, mtids = mine_map[seq]
            print('  EXTRA   %s w=(%r, %r)' % (seq, mw1, mw2))

    if args.raw_beam_paths:
        raw = load_rawlat(args.rawlat)
        connect(raw)
        kept, best_total = raw_paths_within_beam(raw, args.beam)
        mine_seqs = {p[0] for p in mine}
        print('raw sequences within beam=%g (best total %r): %d'
              % (args.beam, best_total, len(kept)))
        for words, weight in kept:
            if words not in mine_seqs:
                print('  RAW-ONLY (pruned by determinize) %s w=%r'
                      % (words, weight))


if __name__ == '__main__':
    main()
