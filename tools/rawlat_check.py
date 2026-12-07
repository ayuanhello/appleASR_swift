#!/usr/bin/env python3
"""Analyze the captured first-pass raw lattice (CUTOFF_RAWLAT):
1. find the best (min w1+w2+final) path from start,
2. compare its arcs 1:1 against the local warc link chain,
3. dump per-arc mismatches (graph / acoustic)."""
import json, re, sys

ROOT = '/Users/a0000/test/1106/zh-cn-offline-asr'


def load_rawlat(trace):
    for line in open(trace):
        d = json.loads(line)
        if d.get('event') == 'rawlat':
            return d['lat']
    raise SystemExit('no rawlat event in ' + trace)


def best_path(lat):
    states = lat['states']
    n = len(states)
    # Topological order via iterative DFS (closure arcs may point to
    # lower state ids within the same frame, so index order is not enough).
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
    state = [0] * n  # 0 new, 1 in stack, 2 done
    for root in range(n):
        if state[root] != 0:
            continue
        stack = [(root, 0)]
        while stack:
            node, cursor = stack[-1]
            if cursor < len(adj[node]):
                stack[-1] = (node, cursor + 1)
                nxt = adj[node][cursor][0]
                if state[nxt] == 0:
                    state[nxt] = 1
                    stack.append((nxt, 0))
            else:
                state[node] = 2
                order.append(node)
                stack.pop()
    order.reverse()
    dist = [None] * n
    prev = [None] * n
    dist[lat['start']] = 0.0
    for s in order:
        if dist[s] is None:
            continue
        st = states[s]
        if st is None:
            continue
        for ai, a in enumerate(st['arcs']):
            il, ol, w1, w2, nx = a
            if nx < 0 or nx >= n:
                continue
            cost = dist[s] + w1 + w2
            if dist[nx] is None or cost < dist[nx]:
                dist[nx] = cost
                prev[nx] = (s, ai)
    best, best_state = None, None
    for s in range(n):
        st = states[s]
        if st is None:
            continue
        f1, f2 = st['final']
        if f1 is None or f1 == float('inf'):
            continue
        if dist[s] is None:
            continue
        total = dist[s] + f1 + f2
        if best is None or total < best:
            best, best_state = total, s
    path = []
    if best_state is None:
        return None, None, []
    s = best_state
    while prev[s] is not None:
        src, ai = prev[s]
        path.append((src, states[src]['arcs'][ai]))
        s = src
    path.reverse()
    return best, best_state, path


def parse_warcs(err_path, line_no):
    lines = open(err_path, errors='replace').read().splitlines()
    out = []
    for line in lines[line_no:]:
        m = re.match(r'warc il=(-?\d+) ol=(-?\d+) gr=(\S+) lm=(\S+) '
                     r'ac=(\S+) bg=(\S+) qn=(\S+) gn=(\S+)', line)
        if not m:
            break
        il, ol = int(m.group(1)), int(m.group(2))
        gr, lm, ac, bg, qn, gn = (float(m.group(i))
                                  for i in range(3, 9))
        out.append(dict(il=il, ol=ol, gr=gr, lm=lm, ac=ac))
    return out


def main():
    trace = sys.argv[1] if len(sys.argv) > 1 else (
        ROOT + '/traces/cutoff-rawlat-0039.jsonl')
    err = sys.argv[2] if len(sys.argv) > 2 else '/tmp/asr39.err'
    rline = int(sys.argv[3]) if len(sys.argv) > 3 else 8522
    lat = load_rawlat(trace)
    best, best_state, path = best_path(lat)
    warcs = parse_warcs(err, rline)
    print(f'raw lattice: n={lat["n"]} arcs={lat["arcs"]} '
          f'start={lat["start"]}')
    print(f'best raw path: total={best:.5f} final_state={best_state} '
          f'arcs={len(path)}')
    print(f'local warcs: {len(warcs)}')

    # Final weight of best path
    f1, f2 = lat['states'][best_state]['final']
    print(f'raw final weight: ({f1}, {f2})')
    print()
    # Compare arc-by-arc
    print('idx | raw (il, ol, w1, w2) | local (il, ol, gr, ac) '
          '| dw1=raw.w1-loc.gr  dw2=raw.w2-loc.ac')
    n = min(len(path), len(warcs))
    bad_w1 = bad_w2 = bad_ilol = 0
    for i in range(n):
        src, a = path[i]
        il, ol, w1, w2, nx = a
        w = warcs[i]
        dw1 = w1 - w['gr']
        dw2 = w2 - w['ac']
        match_io = (il == w['il'] and ol == w['ol'])
        if not match_io:
            bad_ilol += 1
        if abs(dw1) > 1e-4:
            bad_w1 += 1
        if abs(dw2) > 1e-4:
            bad_w2 += 1
        if (not match_io) or abs(dw1) > 1e-4 or abs(dw2) > 1e-4:
            print(f'{i:4d} | ({il},{ol},{w1:.4f},{w2:.4f}) '
                  f'| ({w["il"]},{w["ol"]},{w["gr"]:.4f},{w["ac"]:.4f}) '
                  f'| {dw1:+.4f} {dw2:+.4f}')
    print(f'\ncompared {n} arcs: il/ol mismatches={bad_ilol}, '
          f'w1 mismatches={bad_w1}, w2 mismatches={bad_w2}')
    if len(path) != len(warcs):
        print(f'LENGTH MISMATCH: raw {len(path)} vs local {len(warcs)}')
    raw_total_w1 = sum(a[2] for _, a in path) + f1
    raw_total_w2 = sum(a[3] for _, a in path) + f2
    loc_total_gr = sum(w['gr'] for w in warcs)
    loc_total_ac = sum(w['ac'] for w in warcs)
    print(f'raw path Σw1+final = {raw_total_w1:.5f}, '
          f'local Σgr = {loc_total_gr:.5f} '
          f'(diff {raw_total_w1 - loc_total_gr:+.5f})')
    print(f'raw path Σw2+final = {raw_total_w2:.5f}, '
          f'local Σac = {loc_total_ac:.5f} '
          f'(diff {raw_total_w2 - loc_total_ac:+.5f})')


if __name__ == '__main__':
    main()
