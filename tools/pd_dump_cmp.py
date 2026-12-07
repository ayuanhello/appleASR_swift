#!/usr/bin/env python3
"""Compare two word-lattice dumps (phone_det.py --dump / Swift
--phone-det-dump) bit-exactly, or compare a dump against a captured
lattice record (cutoff-*.jsonl lattice_in) at path level.

Usage:
  pd_dump_cmp.py --dump A.json B.json        # structural bit-exact
  pd_dump_cmp.py --paths A.json B.json       # path-level (words,w1,w2,tids)
"""
import argparse
import json
import struct
import sys

INF = float('inf')


def load(path):
    return json.load(open(path))


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def parse_dump(d, round_nd=None):
    states = []
    for st in d['states']:
        arcs = [(a[0], a[1], f32(a[2]), f32(a[3]), a[4], tuple(a[6]))
                for a in st['arcs']]
        final = (f32(st['final'][0]), f32(st['final'][1])) \
            if st['final'][0] != INF else None
        if round_nd is not None:
            def r(x):
                return f32(round(x, round_nd))
            arcs = [(a[0], a[1], r(a[2]), r(a[3]), a[4], a[5])
                    for a in arcs]
            if final is not None:
                final = (r(final[0]), r(final[1]))
        states.append((arcs, final))
    return d.get('start'), states


def dump_paths(start, states):
    out = []

    def dfs(s, words, w1, w2, tids):
        arcs, final = states[s]
        if final is not None:
            out.append((tuple(words), f32(w1 + final[0]),
                        f32(w2 + final[1]), tuple(tids)))
        for il, ol, a1, a2, nx, ids in arcs:
            dfs(nx, words + ([ol] if ol else []),
                f32(w1 + a1), f32(w2 + a2), tids + list(ids))

    if start is not None:
        dfs(start, [], 0.0, 0.0, [])
    return out


def cmp_structural(a, b):
    errs = []
    if a[0] != b[0]:
        errs.append(f'start: {a[0]} vs {b[0]}')
    if len(a[1]) != len(b[1]):
        errs.append(f'state count: {len(a[1])} vs {len(b[1])}')
        return errs
    for s, (sa, sb) in enumerate(zip(a[1], b[1])):
        if sa[1] != sb[1]:
            errs.append(f'state {s} final: {sa[1]} vs {sb[1]}')
        if len(sa[0]) != len(sb[0]):
            errs.append(f'state {s} arc count: {len(sa[0])} vs {len(sb[0])}')
            continue
        for i, (xa, xb) in enumerate(zip(sa[0], sb[0])):
            if xa != xb:
                errs.append(f'state {s} arc {i}: {xa} vs {xb}')
        if errs and len(errs) > 12:
            break
    return errs


def cmp_paths(a, b):
    errs = []
    pa = {p[0]: p for p in dump_paths(*a)}
    pb = {p[0]: p for p in dump_paths(*b)}
    if set(pa) != set(pb):
        for w in sorted(set(pa) - set(pb)):
            errs.append(f'only in A: {w}')
        for w in sorted(set(pb) - set(pa)):
            errs.append(f'only in B: {w}')
    worst = 0.0
    for w in sorted(set(pa) & set(pb)):
        _, w1a, w2a, ta = pa[w]
        _, w1b, w2b, tb = pb[w]
        d = max(abs(w1a - w1b), abs(w2a - w2b))
        worst = max(worst, d)
        if d > 0:
            errs.append(f'weight {w}: ({w1a}, {w2a}) vs ({w1b}, {w2b})')
        if ta != tb:
            errs.append(f'tids {w}:\n  A {ta}\n  B {tb}')
        if len(errs) > 12:
            break
    if worst:
        print(f'max path weight diff: {worst:g}')
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--paths', action='store_true')
    ap.add_argument('--round', type=int, default=None,
                    help='round w1/w2 to N decimals on both sides before '
                         'comparing (for captures stored rounded, e.g. '
                         'cutoff-0039fp lattice_in = 8 decimals, '
                         'cutoff-0011lat = 4 decimals)')
    args = ap.parse_args()
    a = parse_dump(load(args.a), round_nd=args.round)
    b = parse_dump(load(args.b), round_nd=args.round)
    errs = cmp_paths(a, b) if args.paths else cmp_structural(a, b)
    na = len(dump_paths(*a))
    nb = len(dump_paths(*b))
    print(f'A: start={a[0]} states={len(a[1])} paths={na}')
    print(f'B: start={b[0]} states={len(b[1])} paths={nb}')
    if errs:
        print(f'MISMATCH ({len(errs)} shown):')
        for e in errs:
            print(' ', e)
        sys.exit(1)
    print('IDENTICAL' if not args.paths else 'PATHS IDENTICAL')


if __name__ == '__main__':
    main()
