#!/usr/bin/env python3
"""Compare captured first-pass compact-lattice arc w1 against the local
per-link (graphCost, lmCost) decomposition, word span by word span."""
import json, re, sys

ROOT = '/Users/a0000/test/1106/zh-cn-offline-asr'

def load_firstpass_lattice(trace):
    for line in open(trace):
        d = json.loads(line)
        if d.get('event') == 'lattice_in' and d.get('call') == 1:
            return d['states']
    raise SystemExit('no lattice_in call1 in ' + trace)

def parse_warcs(err_path, line_no):
    """Parse the warc chain following the rpath at line_no."""
    lines = open(err_path, errors='replace').read().splitlines()
    out = []
    for line in lines[line_no:]:  # line_no is 1-based; rpath itself skipped
        m = re.match(r'warc il=(-?\d+) ol=(-?\d+) gr=(\S+) lm=(\S+) '
                     r'ac=(\S+) bg=(\S+) qn=(\S+) gn=(\S+)', line)
        if not m:
            break
        il, ol = int(m.group(1)), int(m.group(2))
        gr, lm, ac, bg, qn, gn = (float(m.group(i)) for i in range(3, 9))
        out.append(dict(il=il, ol=ol, gr=gr, lm=lm, ac=ac, bg=bg,
                        qn=qn, gn=gn))
    return out

def main():
    trace = sys.argv[1] if len(sys.argv) > 1 else (
        ROOT + '/traces/cutoff-0039fp.jsonl')
    err = sys.argv[2] if len(sys.argv) > 2 else '/tmp/asr39.err'
    rline = int(sys.argv[3]) if len(sys.argv) > 3 else 8522
    states = load_firstpass_lattice(trace)
    warcs = parse_warcs(err, rline)

    # Walk the captured lattice along the local path's word sequence.
    words = [w['ol'] for w in warcs if w['ol'] > 0]
    # find path in captured lattice: from state 0, follow matching arcs
    # (verify the captured lattice is linear-chain compatible)
    path = []
    cur = 0
    for ol in words:
        st = states[cur]
        assert st is not None
        match = [a for a in st['arcs'] if a[1] == ol]
        if len(match) != 1:
            print(f'state {cur}: {len(match)} arcs for word {ol}')
            break
        path.append((cur, match[0]))
        cur = match[0][4]
    final = states[cur]['final'] if states[cur] else None

    # Split local links into word spans.
    spans = []
    cur_span = []
    for w in warcs:
        cur_span.append(w)
        if w['ol'] > 0:
            spans.append(cur_span)
            cur_span = []
    if cur_span:
        spans.append(cur_span)  # trailing epsilon links after last word

    print(f'{"word":>10} {"cap_w1":>12} {"loc gr":>10} {"loc lm":>10} '
          f'{"gr+lm":>11} {"diff":>9}  {"cap_w2":>9} {"loc ac":>9}')
    total_cap = 0.0
    total_gr = total_lm = 0.0
    total_capw2 = total_ac = 0.0
    for i, (span, (src, arc)) in enumerate(zip(spans, path)):
        il, ol, w1, w2, nx, slen, ids = arc
        gr = sum(l['gr'] for l in span)
        lm = sum(l['lm'] for l in span)
        ac = sum(l['ac'] for l in span)
        total_cap += w1; total_gr += gr; total_lm += lm
        total_capw2 += w2; total_ac += ac
        word = span[-1]['ol']
        print(f'{word:>10} {w1:>12.5f} {gr:>10.4f} {lm:>10.4f} '
              f'{gr+lm:>11.4f} {w1-(gr+lm):>9.4f}  {w2:>9.4f} {ac:>9.4f}')
    if len(spans) > len(path):
        tail = spans[len(path):]
        gr = sum(l['gr'] for l in tail[0]); lm = sum(l['lm'] for l in tail[0])
        ac = sum(l['ac'] for l in tail[0])
        total_gr += gr; total_lm += lm; total_ac += ac
        print(f'{"<tail>":>10} {"-":>12} {gr:>10.4f} {lm:>10.4f} '
              f'{gr+lm:>11.4f} {"-":>9}  {"-":>9} {ac:>9.4f}'
              f'  ({len(tail[0])} links)')
    if final:
        total_cap += final[0]
        print(f'{"<final>":>10} {final[0]:>12.5f}')
    print(f'{"TOTAL":>10} {total_cap:>12.5f} {total_gr:>10.4f} '
          f'{total_lm:>10.4f} {total_gr+total_lm:>11.4f} '
          f'{total_cap-(total_gr+total_lm):>9.4f}  {total_capw2:>9.4f} '
          f'{total_ac:>9.4f}')

if __name__ == '__main__':
    main()
