#!/usr/bin/env python3
"""Parse realigned-lattice tid lists into phone units and reconcile the
path-level w1 with the §3.4 cost model, to determine the 1-row unit cost.

Unit patterns (calibrated on verified 0039/0164 data):
  standard: [v1.B, next.A, v1.D x k]  -> phone v1 with k self-loops
  1-row:    [X.C]                      -> phone X squeezed to one row
"""
import json
import sys

ASSET = ('/Users/a0000/test/1106/zh-cn-offline-asr/models/'
         'EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData')
A_COST = 0.7625680
C_COST = 0.2 * 0.6931471805599453
WORD_CONST = 0.6933588


def load_phones():
    phones = {}
    for line in open(f'{ASSET}/AM-Conformer/am-fusion/phones.txt'):
        parts = line.split()
        if len(parts) >= 2:
            phones[parts[0]] = int(parts[1])
    byid = {v: k for k, v in phones.items()}
    return phones, byid


def parse_units(tids, byid):
    """Split a tid list into units: (phone_base, kind, k)."""
    units = []
    i = 0
    n = len(tids)
    while i < n:
        t = tids[i]
        if t % 4 == 2:
            units.append((byid[t // 4 + 1], 'C1', 1))
            i += 1
            continue
        # standard unit: [v1.B, next.A, v1.D x k]
        if i + 1 < n and tids[i] % 4 == 1 and tids[i + 1] % 4 == 0:
            base = byid[tids[i] // 4 + 1]
            j = i + 2
            k = 0
            while j < n and tids[j] % 4 == 3 \
                    and byid.get(tids[j] // 4 + 1) == base:
                k += 1
                j += 1
            units.append((base, 'STD', k))
            i = j
        else:
            units.append((byid.get(t // 4 + 1, '?'), '?', t % 4))
            i += 1
    return units


def main():
    trace = sys.argv[1]
    _, byid = load_phones()
    for line in open(trace):
        d = json.loads(line)
        if d.get('event') != 'lattice_in' or d.get('call') != 3:
            continue
        states = d['states']
        # collect all distinct arcs' units + w1
        total_w1_units = 0.0
        n_c1 = 0
        n_std = 0
        for si, s in enumerate(states):
            if not s:
                continue
            for a in s['arcs']:
                il, ol, w1, w2, nx, slen, ids = a
                if not ids:
                    continue
                units = parse_units(ids, byid)
                for base, kind, k in units:
                    if kind == 'STD':
                        n_std += 1
                        total_w1_units += 2 * A_COST + k * C_COST
                    elif kind == 'C1':
                        n_c1 += 1
        print(f'std units: {n_std}, 1-row units: {n_c1}')
        print(f'Σ std-unit w1 (A+D+kC) over ALL arcs: '
              f'{total_w1_units:.4f}')
        return


if __name__ == '__main__':
    main()
