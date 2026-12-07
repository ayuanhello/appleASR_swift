#!/usr/bin/env python3
"""Gap-5 evidence: how does the runtime's word lattice (input to rescore
call-1) pick ONE alignment variant per word sequence out of the raw
first-pass lattice?

For every path (word sequence) in the captured word lattice, run a
constrained best-path search over the captured raw lattice with the same
word sequence, under several candidate criteria, and report which
criterion reproduces the word lattice's (w1, w2):

  tot    : min (w1 + w2), tie-break min w1   [Kaldi LatticeWeight::Compare]
  tot15  : min (w1 + 1.5*w2), tie min w1     [if determinize ran post-rescale]
  w1     : min w1, tie-break min (w1 + w2)

Usage:
  python3 tools/gap5_check.py <tag> <rawlat.jsonl> <cutoff.jsonl>
e.g.
  python3 tools/gap5_check.py 0039 traces/cutoff-rawlat-0039.jsonl \
      traces/cutoff-0039fp.jsonl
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
    """lattice_in call=1 = the word lattice fed to rescore call-1."""
    best = None
    for line in open(path):
        d = json.loads(line)
        if d.get('event') == 'lattice_in' and d.get('call') == 1:
            best = d
            break
    if best is None:
        raise SystemExit('no lattice_in call=1 in ' + path)
    return best


def wordlat_paths(d):
    states = d['states']
    out = []

    def dfs(s, seq, w1, w2):
        st = states[s]
        if st is None:
            return
        fin = st.get('final')
        if fin and fin[0] != INF:
            out.append((tuple(seq), round(w1 + fin[0], 6),
                        round(w2 + fin[1], 6)))
        for arc in st['arcs']:
            il, ol, a1, a2, nx = arc[:5]
            if not (0 <= nx < len(states)):
                continue
            dfs(nx, seq + ([ol] if ol else []), w1 + a1, w2 + a2)

    dfs(0, [], 0.0, 0.0)
    return out


def topo_order(states):
    """DFS post-order reversed; raises on cycles (raw lattice is a DAG)."""
    n = len(states)
    adj = [[] for _ in range(n)]
    for s in range(n):
        st = states[s]
        if st is None:
            continue
        for ai, a in enumerate(st['arcs']):
            nx = a[4]
            if 0 <= nx < n and nx != s:
                adj[s].append((nx, ai))
    order = []
    state = [0] * n
    for root in range(n):
        if state[root] != 0:
            continue
        stack = [(root, 0)]
        while stack:
            node, cursor = stack[-1]
            if cursor < len(adj[node]):
                stack[-1] = (node, cursor + 1)
                nxt = adj[node][cursor][0]
                if state[nxt] == 1:
                    raise SystemExit(f'cycle detected at {nxt}')
                if state[nxt] == 0:
                    state[nxt] = 1
                    stack.append((nxt, 0))
            else:
                state[node] = 2
                order.append(node)
                stack.pop()
    order.reverse()
    return order


CRITERIA = {
    'tot':   lambda w1, w2: (w1 + w2, w1),
    'tot15': lambda w1, w2: (w1 + 1.5 * w2, w1),
    'w1':    lambda w1, w2: (w1, w1 + w2),
}


def constrained_best(lat, seq, crit):
    """Best (w1, w2) full path over the raw lattice whose word sequence
    (arc olabels > 0, in order) equals seq.  Returns None if infeasible."""
    states = lat['states']
    n = len(states)
    order = topo_order(states)
    length = len(seq)
    key = CRITERIA[crit]
    # dist[i] = {state: (w1, w2)} best by criterion
    dist = [dict() for _ in range(length + 1)]
    dist[0][lat['start']] = (0.0, 0.0)

    def relax(table, s, cand):
        cur = table.get(s)
        if cur is None or key(*cand) < key(*cur):
            table[s] = cand

    for s in order:
        st = states[s]
        if st is None:
            continue
        for i in range(length + 1):
            if s not in dist[i]:
                continue
            w1, w2 = dist[i][s]
            for arc in st['arcs']:
                il, ol, a1, a2, nx = arc[:5]
                if not (0 <= nx < n):
                    continue
                if ol == 0:
                    relax(dist[i], nx, (w1 + a1, w2 + a2))
                elif i < length and ol == seq[i]:
                    relax(dist[i + 1], nx, (w1 + a1, w2 + a2))
    best = None
    for s in range(n):
        st = states[s]
        if st is None:
            continue
        fin = st['final']
        if fin is None or fin[0] == INF:
            continue
        if s in dist[length]:
            w1, w2 = dist[length][s]
            cand = (w1 + fin[0], w2 + fin[1])
            if best is None or key(*cand) < key(*best):
                best = cand
    return best


def main():
    tag = sys.argv[1]
    raw_path, cut_path = sys.argv[2], sys.argv[3]
    lat = load_rawlat(raw_path)
    word = load_wordlat(cut_path)
    paths = wordlat_paths(word)
    print(f'[{tag}] raw lattice: n={lat["n"]} start={lat["start"]}')
    print(f'[{tag}] word lattice: n={word["n"]} paths={len(paths)}')

    # detect direction + w2 scale on the winner path
    seq0, w1_0, w2_0 = paths[0]
    results = []
    for seq, w1w, w2w in paths:
        for direction, s in (('fwd', seq), ('rev', seq[::-1])):
            got = constrained_best(lat, list(s), 'tot')
            if got is not None:
                results.append((seq, direction, s, w1w, w2w))
                break
        else:
            results.append((seq, None, None, w1w, w2w))
    fwd = sum(1 for r in results if r[1] == 'fwd')
    rev = sum(1 for r in results if r[1] == 'rev')
    print(f'feasible: fwd={fwd} rev={rev} none={len(results) - fwd - rev}')

    # scale detection via the best 'tot' variant of each feasible path
    print()
    print('seq | wordlat(w1,w2) | ' + ' | '.join(
        f'{c}(w1,w2)' for c in CRITERIA) + ' | match')
    matched = {c: 0 for c in CRITERIA}
    feasible = 0
    for seq, direction, s, w1w, w2w in results:
        if direction is None:
            print(f'{seq} INFEASIBLE')
            continue
        feasible += 1
        crits = {}
        for c in CRITERIA:
            crits[c] = constrained_best(lat, list(s), c)
        # w2 scale factor from the tot criterion winner
        scale = w2w / crits['tot'][1] if crits['tot'][1] else 1.0
        verdicts = []
        for c, got in crits.items():
            if got is None:
                verdicts.append(f'{c}=INFEAS')
                continue
            ok = (abs(got[0] - w1w) < 0.02
                  and abs(got[1] * scale - w2w) < 0.05)
            verdicts.append(f'{c}=({got[0]:.4f},{got[1]:.4f})'
                            + ('✓' if ok else '✗'))
            if ok:
                matched[c] += 1
        print(f'{"-".join(str(x) for x in seq)[:70]} '
              f'| ({w1w:.4f},{w2w:.4f}) | '
              + ' | '.join(verdicts)
              + f' | w2scale={scale:.4f}')
    print()
    print(f'feasible={feasible}  matched: ' +
          ', '.join(f'{c}={matched[c]}' for c in CRITERIA))


if __name__ == '__main__':
    main()
