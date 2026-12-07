#!/usr/bin/env python3
"""Gap-1 analysis: extract the runtime's per-word first-pass LM from the
captured raw lattice, compare with the local decoder's LM, and generate
QNNLMProbe commands to identify the runtime's true context window."""
import json, re, sys
sys.path.insert(0, '/Users/a0000/test/1106/zh-cn-offline-asr/tools')
from rawlat_check import load_rawlat, best_path, parse_warcs

ROOT = '/Users/a0000/test/1106/zh-cn-offline-asr'


def main():
    lat = load_rawlat(
        ROOT + '/traces/cutoff-rawlat-0039.jsonl')
    best, best_state, path = best_path(lat)
    warcs = parse_warcs('/tmp/asr39.err', 8354)

    # Word links from the local chain (rpath 8354).
    local_words = [w for w in warcs if w['ol'] > 0]
    # Enrich with bg/qn fields (parse_warcs keeps only gr/lm/ac).
    lines = open('/tmp/asr39.err', errors='replace').read().splitlines()
    chain = []
    for line in lines[8354:]:
        m = re.match(r'warc il=(-?\d+) ol=(-?\d+) gr=(\S+) lm=(\S+) '
                     r'ac=(\S+) bg=(\S+) qn=(\S+) gn=(\S+)', line)
        if not m:
            break
        chain.append(dict(ol=int(m.group(2)), gr=float(m.group(3)),
                          lm=float(m.group(4)), ac=float(m.group(5)),
                          bg=float(m.group(6)), qn=float(m.group(7))))
    for w, c in zip(warcs, chain):
        w['bg'], w['qn'] = c['bg'], c['qn']
    # Word arcs from the raw path.
    raw_words = [a for _, a in path if a[1] > 0]
    print(f'local word links: {len(local_words)}, '
          f'raw word arcs: {len(raw_words)}')
    assert len(local_words) == len(raw_words), 'word count mismatch'

    # symbol -> word id from the rarc debug lines.
    sym2word = {}
    for line in open('/tmp/asr39.err', errors='replace'):
        m = re.match(r'rarc out=(\d+) word=(\d+) ', line)
        if m:
            sym2word[int(m.group(1))] = int(m.group(2))

    print()
    print('word-symbol  wordid  loc_gr      loc_lm      raw_w1      '
          'arc_w(loc)   rt_lm       rtRNN-lm')
    history = [2]
    rows = []
    for lw, rw in zip(local_words, raw_words):
        assert lw['ol'] == rw[1], (lw['ol'], rw[1])
        ol = lw['ol']
        arc_w = lw['gr'] - lw['lm']
        rt_lm = rw[2] - arc_w
        wid = sym2word.get(ol, -1)
        rows.append(dict(sym=ol, word=wid, ctx=list(history),
                         rt_lm=rt_lm, loc_lm=lw['lm'],
                         loc_rnn=lw['qn'], loc_bg=lw['bg']))
        print(f'{ol:>10} {wid:>7} {lw["gr"]:>10.4f} {lw["lm"]:>10.4f} '
              f'{rw[2]:>10.4f} {arc_w:>10.4f} {rt_lm:>10.4f} '
              f'{rt_lm - lw["lm"]:>+10.4f}')
        history.append(wid)
    print()
    # Candidate context probes: for each word from the 4th on, try
    # suffix windows and BOS-pinned windows of several lengths.
    print('QNNLMProbe commands (find the context matching rt_lm):')
    for i, r in enumerate(rows):
        if r['rt_lm'] == r['loc_lm'] or i < 3:
            continue
        cands = {}
        hist = r['ctx']
        for k in (2, 3, 4, 5, 6):
            if len(hist) >= k:
                cands[f'suf{k}'] = hist[-k:]
        cands['bos3'] = [2] + hist[-2:]
        cands['bos4'] = [2] + hist[-3:]
        cands['bos5'] = [2] + hist[-4:]
        cands['full'] = hist
        parts = []
        for name, ctx in cands.items():
            parts.append(f'{name}={r["word"]}@' + ','.join(
                str(x) for x in ctx))
        print(f'word {r["word"]} rtRNN_delta={r["rt_lm"] - r["loc_lm"]:+.4f}'
              f'  try: ' + ' '.join(parts))


if __name__ == '__main__':
    main()
