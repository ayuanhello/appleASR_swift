#!/usr/bin/env python3
"""Reconstruct the runtime's incremental PruneForwardLinks timeline from a
gap6 trace (tools/Gap6Trace.py capture) and validate against the raw
lattice (CUTOFF_RAWLAT capture).

Inputs:
  gap6 trace   — pe_entry + expand + prune + linkextra events (frames >= 20
                 have full linkextra; earlier frames only pe_entry/expand)
  rawlat trace — the GetRawLattice dump (ground-truth end state)

Output:
  1. Per frame: the sequence of passes (walk, extra values per link), the
     link-deletion timeline, and the reconstructed end-state arc census.
  2. Validation: reconstructed end-state links (survivors whose source and
     target both stay live) vs the raw lattice per-frame arc multiset.
"""
import json
import sys

INF = float('inf')


def load_events(path):
    events = []
    for line in open(path):
        events.append(json.loads(line))
    return events


def build_walks(events):
    """Group prune calls into backward walks; each walk = list of
    (call_event_index, frame)."""
    prune_idx = [i for i, d in enumerate(events)
                 if d.get('event') == 'prune']
    walks = []
    current = []
    previous = None
    for i in prune_idx:
        f = events[i]['frame']
        if previous is not None and f > previous:
            walks.append(current)
            current = []
        current.append((i, f))
        previous = f
    if current:
        walks.append(current)
    return walks


def build_passes(events, walks):
    """pass[frame] = list over walks of (walk_no, [link decisions]).
    Only frames with linkextra enabled (>= link_frame_min) have decisions.
    A frame's pass events live between its prune call and the NEXT prune
    call globally (walks run back-to-back within an interval; between
    intervals only emission/closure events fire, never linkextra)."""
    flat = [item for walk in walks for item in walk]
    passes = {}
    for pos, (i, f) in enumerate(flat):
        j0 = i + 1
        j1 = flat[pos + 1][0] if pos + 1 < len(flat) else len(events)
        # The per-frame pass iterates a `while changed` fixpoint; each link
        # is re-evaluated once per iteration, so dedup by (tok, next) and
        # keep the LAST evaluation (its final extra for the pass).
        final = {}
        for d in events[j0:j1]:
            if d.get('event') == 'linkextra':
                final[(d['tok'], d['next'])] = d
        if final:
            passes.setdefault(f, []).append(
                (i, list(final.values())))
    return passes


def link_key(d):
    return (d['tok'], d['next'], d['il'], d['ac'], d['gr'])


def frame_layers(lat):
    states = lat['states']
    n = len(states)
    frame = [None] * n
    frame[lat['start']] = 0
    frontier = [lat['start']]
    while frontier:
        nxt = []
        for s in frontier:
            for a in states[s]['arcs']:
                nx = a[4]
                if 0 <= nx < n and nx != s and frame[nx] is None:
                    frame[nx] = frame[s] + (1 if a[0] != 0 else 0)
                    nxt.append(nx)
        frontier = nxt
    return frame


def load_rawlat(path):
    for line in open(path):
        d = json.loads(line)
        if d.get('event') == 'rawlat':
            return d['lat']
    raise SystemExit('no rawlat event in ' + path)


def main():
    gap6_path = sys.argv[1] if len(sys.argv) > 1 else \
        'traces/gap6-0039full.jsonl'
    rawlat_path = sys.argv[2] if len(sys.argv) > 2 else \
        'traces/cutoff-rawlat-0039.jsonl'

    events = load_events(gap6_path)
    walks = build_walks(events)
    print(f'{len(walks)} prune walks: ' + ', '.join(
        f'w{w}: {walk[0][1]}->{walk[-1][1]}({len(walk)})'
        for w, walk in enumerate(walks)))
    passes = build_passes(events, walks)

    lat = load_rawlat(rawlat_path)
    layers = frame_layers(lat)
    rt_counts = {}
    for s, st in enumerate(lat['states']):
        if not st or layers[s] is None:
            continue
        rt_counts[layers[s]] = rt_counts.get(layers[s], 0) + len(st['arcs'])

    print('\nframe | passes | last-pass links/kept | reconstructed '
          'end-state | raw lattice')
    total_end = 0
    total_rt = 0
    mismatch = []
    for f in sorted(passes):
        pass_list = passes[f]
        first_call, last_links = pass_list[-1]
        survivors = [d for d in last_links
                     if d['extra'] is not None and d['extra'] <= 5.0]
        # a link survives to the end iff it is in the last pass with
        # extra <= beam; earlier-pass deletions already removed the rest
        end = len(survivors)
        walk_nos = []
        for call_index, _ in pass_list:
            w = next((n for n, walk in enumerate(walks)
                      if walk[0][0] <= call_index
                      and call_index <= walk[-1][0]), None)
            walk_nos.append(w)
        rt = rt_counts.get(f, 0)
        total_end += end
        total_rt += rt
        mark = '' if end == rt else '  <--'
        if end != rt:
            mismatch.append(f)
        if f in (25, 40, 49, 54, 69, 79, 86, 96, 110, 120, 124) \
                or end != rt:
            print(f'{f:5d} | walks {walk_nos} '
                  f'| {len(last_links)}/{end} '
                  f'| {end} | {rt}{mark}')
    print(f'\nreconstructed end-state total (frames in passes): {total_end}; '
          f'raw lattice over the same frames: {total_rt}')
    print(f'mismatching frames: {mismatch}')


if __name__ == '__main__':
    main()
