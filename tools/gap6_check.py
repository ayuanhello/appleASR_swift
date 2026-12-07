#!/usr/bin/env python3
"""Gap-6 check: local first-pass link retention vs the runtime raw lattice.

Inputs:
  <local seq dump>  — AppleASR-sim APPLE_ASR_SEQ_DUMP output
                      (LINKCOUNTS / LARC / LCOUNT / LTOTAL / SEQ lines)
  <rawlat capture>  — traces/cutoff-rawlat-<tag>.jsonl (CUTOFF_RAWLAT)
  [fp cutoff capture] — traces/cutoff-<tag>fp.jsonl (lattice_in call=1),
                      optional: reports which sequences the runtime kept.

What it does:
  1. Recover each raw-lattice state's frame index (emitting-step BFS:
     arcs with ilabel != 0 advance one frame, ilabel == 0 stay).
  2. Per-frame runtime arc census vs local LCOUNT (locates frames where
     the global expansion cutoff keeps extra links).
  3. Enumerate all complete word sequences feasible in the raw lattice
     (DFS, capped) and compare with the local SEQ set: local-only
     sequences are link-retention supersets (runtime INFEASIBLE), and
     among them the ones inside the rescore beam (rescored <= min+5)
     are the ones that can change ms3 candidate sets.
"""
import json
import sys

INF = float('inf')


def load_rawlat(path):
    for line in open(path):
        d = json.loads(line)
        if d.get('event') == 'rawlat':
            return d['lat']
    raise SystemExit('no rawlat event in ' + path)


def load_wordlat(path):
    for line in open(path):
        d = json.loads(line)
        if d.get('event') == 'lattice_in' and d.get('call') == 1:
            return d
    return None


def frame_layers(lat):
    """state -> frame index via BFS over emitting steps."""
    states = lat['states']
    n = len(states)
    adj = [[] for _ in range(n)]
    for s in range(n):
        st = states[s]
        if not st:
            continue
        for a in st['arcs']:
            nx = a[4]
            if 0 <= nx < n and nx != s:
                adj[s].append(nx)
    frame = [None] * n
    start = lat['start']
    frame[start] = 0
    frontier = [start]
    while frontier:
        nxt = []
        for s in frontier:
            st = states[s]
            for a in st['arcs']:
                nx = a[4]
                if not (0 <= nx < n) or nx == s:
                    continue
                f = frame[s] + (1 if a[0] != 0 else 0)
                if frame[nx] is None:
                    frame[nx] = f
                    nxt.append(nx)
                elif frame[nx] != f:
                    raise SystemExit(
                        f'inconsistent layering: state {nx} '
                        f'{frame[nx]} vs {f}')
        frontier = nxt
    return frame


def runtime_sequences(lat, cap=2_000_000):
    """All complete word sequences (as olabel tuples) reachable start->final,
    with their best (w1+w2) totals.  Returns dict seq -> (w1, w2, n_paths)."""
    states = lat['states']
    n = len(states)
    # dist: state -> {seq: (w1, w2)} limited by cap
    # Use iterative DFS with memo on (state) -> dict of seqs; DAG so
    # process in reverse topological order.
    order = []
    state = [0] * n
    for root in range(n):
        if state[root] != 0:
            continue
        stack = [(root, 0)]
        while stack:
            node, cursor = stack[-1]
            if cursor < len(states[node]['arcs']) if states[node] else 0:
                stack[-1] = (node, cursor + 1)
                nxt = states[node]['arcs'][cursor][4]
                if 0 <= nxt < n and nxt != node:
                    if state[nxt] == 0:
                        state[nxt] = 1
                        stack.append((nxt, 0))
            else:
                state[node] = 2
                order.append(node)
                stack.pop()
    order.reverse()
    # best[state][seq] = (w1, w2) minimal (w1+w2, w1)
    best = [dict() for _ in range(n)]
    start = lat['start']
    best[start][()] = (0.0, 0.0)
    total_paths = 0
    for s in order:
        st = states[s]
        if not st or not best[s]:
            continue
        for a in st['arcs']:
            il, ol, w1, w2, nx = a[:5]
            if not (0 <= nx < n):
                continue
            if nx == s:
                continue
            for seq, (a1, a2) in best[s].items():
                key = seq + ((ol,) if ol else ())
                cand = (a1 + w1, a2 + w2)
                cur = best[nx].get(key)
                if cur is None or (cand[0] + cand[1], cand[0]) < \
                        (cur[0] + cur[1], cur[0]):
                    best[nx][key] = cand
    finals = {}
    for s in range(n):
        st = states[s]
        if not st:
            continue
        f1, f2 = st['final']
        if f1 == INF:
            continue
        for seq, (a1, a2) in best[s].items():
            total = (a1 + f1, a2 + f2)
            cur = finals.get(seq)
            if cur is None or (total[0] + total[1], total[0]) < \
                    (cur[0] + cur[1], cur[0]):
                finals[seq] = total
    return finals, total_paths


def load_local(path):
    lines = open(path).read().splitlines()
    seqs = {}
    lcounts = {}
    larcs = {}
    ltotal = None
    for line in lines:
        if line.startswith('LCOUNT f='):
            parts = dict(p.split('=') for p in line.split()[1:])
            lcounts[int(parts['f'])] = int(parts['links'])
        elif line.startswith('LARC f='):
            parts = dict(p.split('=') for p in line.split()[1:])
            f = int(parts['f'])
            larcs.setdefault(f, []).append(
                (int(parts['il']), int(parts['ol']),
                 float(parts['gr']), float(parts['lm']),
                 float(parts['ac']), float(parts['gn'])))
        elif line.startswith('LTOTAL'):
            ltotal = dict(p.split('=')
                          for p in line.split()[1:])
        elif line.startswith('SEQ words='):
            words = tuple(int(x) for x in
                          line[len('SEQ words=['):line.index(']')].split(',')
                          if x)
            syms = tuple(int(x) for x in
                         line[line.index('syms=[') + len('syms=['):
                         line.index(']', line.index('syms=['))].split(',')
                         if x)
            # Local words start with the BOS word id 2 (rescore DP
            # initialWords); runtime olabel sequences do not carry it.
            # `syms` is the raw olabel sequence — the space the runtime
            # lattice and word lattice live in.
            if words and words[0] == 2:
                words = words[1:]
            seq_key = syms
            rest = dict(
                (kv[0], kv[1]) for kv in
                (p.split('=', 1) for p in line.split('] ', 1)[1].split(' ')
                 if '=' in p))
            seqs[seq_key] = {
                'firstTotal': float(rest['firstTotal']),
                'sumGraph': float(rest['sumGraph']),
                'rescored': float(rest['rescored']),
                'text': rest.get('text', ''),
            }
    return seqs, lcounts, larcs, ltotal


def main():
    local_path = sys.argv[1]
    rawlat_path = sys.argv[2]
    fp_path = sys.argv[3] if len(sys.argv) > 3 else None

    lat = load_rawlat(rawlat_path)
    frame = frame_layers(lat)
    states = lat['states']

    # per-frame runtime arc census
    rt_counts = {}
    for s in range(len(states)):
        st = states[s]
        if not st or frame[s] is None:
            continue
        rt_counts[frame[s]] = rt_counts.get(frame[s], 0) + len(st['arcs'])
    rt_total = sum(rt_counts.values())

    seqs, lcounts, larcs, ltotal = load_local(local_path)
    print(f'runtime raw lattice: states={lat["n"]} arcs={rt_total} '
          f'frames={len(rt_counts)}')
    print(f'local: sequences={len(seqs)} links={ltotal["links"] if ltotal else "?"} '
          f'states={ltotal["states"] if ltotal else "?"} '
          f'frames={len(lcounts)}')

    # frame-by-frame link count diff
    max_f = max(list(rt_counts) + list(lcounts))
    print('\nframe | runtime arcs | local links | extra')
    extra_frames = []
    for f in sorted(set(range(max_f + 1))):
        rt = rt_counts.get(f, 0)
        lc = lcounts.get(f, 0)
        if lc != rt:
            extra_frames.append((f, rt, lc))
    if len(extra_frames) > 24:
        for f, rt, lc in extra_frames[:12]:
            print(f'{f:5d} | {rt:12d} | {lc:11d} | +{lc - rt}')
        print(f'... {len(extra_frames)} differing frames total '
              f'(first diff f={extra_frames[0][0]}, last f={extra_frames[-1][0]})')
    else:
        for f, rt, lc in extra_frames:
            print(f'{f:5d} | {rt:12d} | {lc:11d} | +{lc - rt}')

    # feasible sequences in runtime raw lattice
    finals, _ = runtime_sequences(lat)
    rt_seqs = set(finals)
    local_only = [s for s in seqs if s not in rt_seqs]
    rt_only = [s for s in rt_seqs if s not in seqs]
    print(f'\nruntime feasible sequences: {len(rt_seqs)}; '
          f'local: {len(seqs)}')
    print(f'local-only (runtime INFEASIBLE): {len(local_only)}; '
          f'runtime-only: {len(rt_only)}')

    # rescore-beam analysis on local-only sequences
    if seqs:
        best_rescored = min(v['rescored'] for v in seqs.values())
        beam = 5.0
        in_beam = [(s, seqs[s]) for s in local_only
                   if seqs[s]['rescored'] <= best_rescored + beam]
        print(f'\nlocal-only inside rescore beam (<= best+{beam}): '
              f'{len(in_beam)}')
        for s, v in sorted(in_beam, key=lambda kv: kv[1]['rescored'])[:16]:
            print(f'  rescored={v["rescored"]:.4f} '
                  f'(best+{v["rescored"] - best_rescored:.4f}) '
                  f'text={v["text"]}')
    if rt_only:
        print('\nruntime-only sequences (local MISSING links!):')
        for s in sorted(rt_only)[:16]:
            print(' ', s, finals[s])

    # word lattice (runtime kept) presence
    if fp_path:
        word = load_wordlat(fp_path)
        if word:
            wstates = word['states']
            wseqs = set()

            def dfs(s, seq):
                st = wstates[s]
                if not st:
                    return
                fin = st.get('final')
                if fin and fin[0] != INF:
                    wseqs.add(tuple(seq))
                for arc in st['arcs']:
                    nx = arc[4]
                    if 0 <= nx < len(wstates):
                        dfs(nx, seq + ([arc[1]] if arc[1] else []))
            dfs(0, [])
            missing = [s for s in wseqs if s not in seqs]
            print(f'\nruntime word-lattice sequences: {len(wseqs)}; '
                  f'missing locally: {len(missing)}')
            for s in missing[:10]:
                print('  MISSING', s)


if __name__ == '__main__':
    main()
