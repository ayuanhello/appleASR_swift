#!/usr/bin/env python3
"""Word-level comparison of the captured raw-lattice best path against a
local warc chain: per-word (graph+LM) and acoustic sums."""
import json, re, sys
sys.path.insert(0, '/Users/a0000/test/1106/zh-cn-offline-asr/tools')
from rawlat_check import load_rawlat, best_path, parse_warcs

ROOT = '/Users/a0000/test/1106/zh-cn-offline-asr'


def spans(pairs):
    """Split a sequence of (il, ol, w1, w2) into per-word spans; returns
    [(ol, span_w1, span_w2, n_links)] and a trailing span with ol=None."""
    out = []
    cur_w1 = cur_w2 = 0.0
    n = 0
    for il, ol, w1, w2 in pairs:
        cur_w1 += w1
        cur_w2 += w2
        n += 1
        if ol > 0:
            out.append((ol, cur_w1, cur_w2, n))
            cur_w1 = cur_w2 = 0.0
            n = 0
    if n:
        out.append((None, cur_w1, cur_w2, n))
    return out


def main():
    trace = sys.argv[1]
    err = sys.argv[2]
    rline = int(sys.argv[3])
    lat = load_rawlat(trace)
    best, best_state, path = best_path(lat)
    raw_pairs = [(a[0], a[1], a[2], a[3]) for _, a in path]
    warcs = parse_warcs(err, rline)
    loc_pairs = [(w['il'], w['ol'], w['gr'], w['ac']) for w in warcs]
    raw_spans = spans(raw_pairs)
    loc_spans = spans(loc_pairs)
    print(f'raw spans: {len(raw_spans)}, local spans: {len(loc_spans)}')
    if len(raw_spans) != len(loc_spans):
        print('WORD COUNT MISMATCH')
        print('raw :', [s[0] for s in raw_spans])
        print('loc :', [s[0] for s in loc_spans])
    n = min(len(raw_spans), len(loc_spans))
    print(f'{"ol":>10} {"raw_w1":>11} {"loc_w1":>11} {"dw1":>9} '
          f'{"raw_w2":>9} {"loc_w2":>9} {"dw2":>9}')
    for i in range(n):
        rol, rw1, rw2, rn = raw_spans[i]
        lol, lw1, lw2, ln = loc_spans[i]
        mark = '' if rol == lol else '  <<< DIFF WORD'
        print(f'{rol!s:>10} {rw1:>11.4f} {lw1:>11.4f} {rw1-lw1:>+9.4f} '
              f'{rw2:>9.4f} {lw2:>9.4f} {rw2-lw2:>+9.4f}{mark}')
    tot_rw1 = sum(s[1] for s in raw_spans)
    tot_lw1 = sum(s[1] for s in loc_spans)
    print(f'TOTAL w1: raw {tot_rw1:.4f} loc {tot_lw1:.4f} '
          f'diff {tot_rw1 - tot_lw1:+.4f}')


if __name__ == '__main__':
    main()
