#!/usr/bin/env python3
"""Compare local KH hash-chain dump against runtime emret chain order.

Usage: kh_emret_cmp.py <kh.log> <cutoff-0092.jsonl> [max_frame]
"""
import json
import re
import sys

kh_path, cutoff_path = sys.argv[1], sys.argv[2]
max_frame = int(sys.argv[3]) if len(sys.argv) > 3 else 19

kh = {}
for line in open(kh_path):
    m = re.match(r"^KH (\d+) (\d+) (\d+) (\d+)/(\d+) ([-\d.e+]+)$", line)
    if not m:
        continue
    frame = int(m.group(1))
    if frame > max_frame:
        continue
    key = int(m.group(2))
    state = int(m.group(3))
    gneg, rnn = int(m.group(4)), int(m.group(5))
    cost = float(m.group(6))
    kh.setdefault(frame, []).append((key, state, gneg, rnn, cost))

emret = [
    e for e in (json.loads(l) for l in open(cutoff_path) if l.strip())
    if e.get("event") == "emret"
]

for i, e in enumerate(emret[: max_frame + 1]):
    runtime = [(t[0], t[1], t[2]) for t in e["order"]]
    local = kh.get(i, [])
    lokal = [(t[0] >> 32, t[0] & 0xFFFFFFFF, t[4]) for t in local]
    same = runtime == lokal
    print("frame %2d value=%9.4f runtime=%d local=%d %s"
          % (i, e["value"], len(runtime), len(lokal),
             "OK" if same else "DIFF"))
    if same:
        continue
    rset = {(a, b) for a, b, _ in runtime}
    lset = {(a, b) for a, b, _ in lokal}
    for a, b in sorted(rset - lset):
        c = [c for x, y, c in runtime if (x, y) == (a, b)][0]
        print("   runtime-only (%d,%d) cost=%.4f" % (a, b, c))
    for a, b in sorted(lset - rset):
        c = [c for x, y, c in lokal if (x, y) == (a, b)][0]
        print("   local-only   (%d,%d) cost=%.4f" % (a, b, c))
    for idx, (r, l) in enumerate(zip(runtime, lokal)):
        if r != l and (r[0], r[1]) == (l[0], l[1]):
            print("   idx %d (%d,%d) cost rt=%.4f lo=%.4f"
                  % (idx, r[0], r[1], r[2], l[2]))
