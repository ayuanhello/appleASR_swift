#!/usr/bin/env python3
"""Task-level replay comparison: run the phone_det port on a captured raw
lattice and compare its per-task (ostate, label, subset-elements) streams
against the runtime ProcessTransition capture (firstpass-*-pt2.jsonl).

The runtime PT stream contains, per pipeline segment, exactly three
LatticeDeterminizerPruned runs in order:
  pass1 (word-lattice determinize, Arc output; labels = words + phones)
  pass2 (word-lattice determinize, Compact output; labels = words only)
  rescore-stage DeterminizeCompactLattice (not replayed here)
This script splits the capture by the firstpass anchors + phone-label
marker and compares pass1/pass2 task-by-task, element-by-element, bit
level (float repr compare).

Usage: pt_task_cmp.py <rawlat.jsonl> <pt2.jsonl> [--show N]
"""
import argparse
import json
import struct
import sys

sys.path.insert(0, __file__.rsplit('/', 2)[0] + '/tools')
import phone_det as pd

FIRST_PHONE_HINT = 362389


def f32repr(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def run_with_trace(rawlat_path):
    raw = pd.load_rawlat(rawlat_path)
    traces = {'pass1': [], 'pass2': []}
    orig_pt1 = pd.Determinizer.process_transition
    orig_init = pd.Determinizer.__init__

    current = {'pass': 'pass1'}
    call = {'n': 0}

    def traced_process_transition(self, ostate_id, ilabel, subset):
        traces[current['pass']].append((
            ostate_id, ilabel,
            [(e[0], e[1], f32repr(e[2][0]), f32repr(e[2][1]))
             for e in subset]))
        return orig_pt1(self, ostate_id, ilabel, subset)

    def traced_init(self, ifst, beam, delta, max_mem=50000000):
        orig_init(self, ifst, beam, delta, max_mem)
        call['n'] += 1
        current['pass'] = 'pass1' if call['n'] == 1 else 'pass2'

    pd.Determinizer.process_transition = traced_process_transition
    pd.Determinizer.__init__ = traced_init
    try:
        compact = pd.run_pipeline(raw, beam=5.0, w2_scale=1.5)
    finally:
        pd.Determinizer.process_transition = orig_pt1
        pd.Determinizer.__init__ = orig_init
    return traces, compact


def load_runtime(pt2_path):
    events = [json.loads(line) for line in open(pt2_path)]
    pts = [d for d in events if d.get('event') == 'pt']
    anchors = []
    idx = 0
    for d in events:
        if d.get('event') == 'pt':
            idx += 1
        elif d.get('event') == 'firstpass':
            anchors.append(idx)
    if not anchors:
        raise SystemExit('no firstpass anchors in ' + pt2_path)
    pass1 = pts[0:anchors[0]]
    # pass2 = tasks after the first anchor until the first phone-label run
    # (the next pipeline determinize, the rescore stage, starts with word
    # labels too, so split at the second (0, first-word) restart: the pass2
    # wave is the run whose states are 0..n and ends before the next
    # state-0 restart that is followed by a growing new state sequence).
    rest = pts[anchors[0]:]
    # pass2's tasks: from position 0 until the last task before the stream
    # resets to state 0 with a different task order (the rescore wave).
    # Empirically pass2 ends at the second occurrence of the pass's first
    # task (ostate 0, label of the first task).
    first_label = rest[0]['label']
    restarts = [i for i, d in enumerate(rest)
                if d['ostate'] == 0 and d['label'] == first_label]
    if len(restarts) < 2:
        raise SystemExit('cannot locate pass2/rescore boundary')
    pass2 = rest[:restarts[1]]
    rescore = rest[restarts[1]:]
    return pass1, pass2, rescore, anchors


def elem_close(a, b):
    return a[0] == b[0] and a[1] == b[1] \
        and f32repr(a[2]) == f32repr(b[2]) and f32repr(a[3]) == f32repr(b[3])


def cmp_stream(name, mine, runtime, show):
    errs = 0
    n = min(len(mine), len(runtime))
    for i in range(n):
        m_state, m_label, m_elems = mine[i]
        r = runtime[i]
        # normalize strings to lists on both sides (JSON gives lists)
        m_elems = [(e[0], list(e[1]), e[2], e[3]) for e in m_elems]
        r_elems = [(e[0], list(e[1]), e[2], e[3])
                   for e in r['elements']]
        if m_state != r['ostate'] or m_label != r['label']:
            print(f'{name} task {i}: (state,label) mine=({m_state},'
                  f'{m_label}) runtime=({r["ostate"]},{r["label"]})')
            errs += 1
        elif m_elems != r_elems:
            # find first differing element
            for j, (a, b) in enumerate(zip(m_elems, r_elems)):
                if a != b:
                    print(f'{name} task {i} (state={m_state},label='
                          f'{m_label}) elem {j}: mine={a} runtime={b}')
                    break
            else:
                print(f'{name} task {i}: elem count mine={len(m_elems)} '
                      f'runtime={len(r_elems)}')
            errs += 1
        if errs >= show:
            print('... (stopping after first mismatches)')
            break
    if len(mine) != len(runtime):
        print(f'{name}: task count mine={len(mine)} '
              f'runtime={len(runtime)}')
        errs += 1
    if errs == 0:
        print(f'{name}: {len(mine)} tasks, all bit-identical '
              f'(state/label/elements)')
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rawlat')
    ap.add_argument('pt2')
    ap.add_argument('--show', type=int, default=8)
    args = ap.parse_args()
    traces, compact = run_with_trace(args.rawlat)
    pass1, pass2, rescore, anchors = load_runtime(args.pt2)
    print(f'runtime: pass1={len(pass1)} pass2={len(pass2)} '
          f'rescore-det={len(rescore)} anchors={len(anchors)}')
    print(f'mine:    pass1={len(traces["pass1"])} '
          f'pass2={len(traces["pass2"])}')
    bad = cmp_stream('pass1', traces['pass1'], pass1, args.show)
    bad += cmp_stream('pass2', traces['pass2'], pass2, args.show)
    print('PASS' if bad == 0 else f'FAIL ({bad} mismatch reports)')
    sys.exit(0 if bad == 0 else 1)


if __name__ == '__main__':
    main()
