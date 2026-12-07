#!/usr/bin/env python3
"""Decode realigned-lattice tid lists into (phone, transition-type) units.

Transition model: phones.txt ids 1..638 have triples (phone, state, pdf);
tid = 4*(phone_id-1) + k with k in {0,1,2,3}:
  k=0: state0 ->1 (A, enter), k=1: state0 ->2 (B, skip),
  k=2: state1 ->1 (C, self), k=3: state1 ->2 (D, exit).
"""
import json
import sys

ASSET = ('/Users/a0000/test/1106/zh-cn-offline-asr/models/'
         'EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData')

KINDS = ['A', 'B', 'C', 'D']


def load():
    phones = {}
    for line in open(f'{ASSET}/AM-Conformer/am-fusion/phones.txt'):
        parts = line.split()
        if len(parts) >= 2:
            phones[parts[0]] = int(parts[1])
    byid = {v: k for k, v in phones.items()}
    return phones, byid


def decode(tid, byid):
    p = tid // 4 + 1
    k = tid % 4
    if p not in byid:
        return f'?{tid}'
    return f'{byid[p]}.{KINDS[k]}'


def main():
    _, byid = load()
    trace = sys.argv[1]
    call = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    for line in open(trace):
        d = json.loads(line)
        if d.get('event') != 'lattice_in' or d.get('call') != call:
            continue
        for si, s in enumerate(d['states']):
            if not s:
                continue
            for a in s['arcs']:
                il, ol, w1, w2, nx, slen, ids = a
                if not ids:
                    continue
                units = ' '.join(decode(t, byid) for t in ids)
                print(f's{si} il={il} w1={w1:9.4f} w2={w2:9.4f} '
                      f'nx={nx} slen={slen}')
                print(f'     {units}')
        return


if __name__ == '__main__':
    main()
