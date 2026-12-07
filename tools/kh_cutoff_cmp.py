#!/usr/bin/env python3
"""Compare local KH hash-chain dump against runtime cutoff head arrays.

The runtime `cutoff` events are captured at GetCutoffHelper inside
ProcessEmitting entry, before this frame's emission cost is added, which
matches the local KH dump point (frontierCutoff on the just-closed frame).

Usage: kh_cutoff_cmp.py <kh.log> <cutoff-0092.jsonl> [max_frame]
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
    kh.setdefault(frame, []).append(
        (int(m.group(2)), int(m.group(3)), int(m.group(4)),
         int(m.group(5)), float(m.group(6))))

cutoffs = [
    e for e in (json.loads(l) for l in open(cutoff_path) if l.strip())
    if e.get("event") == "cutoff"
]

ok_frames = 0
for i, e in enumerate(cutoffs[: max_frame + 1]):
    runtime = [(t["key"] >> 32, t["key"] & 0xFFFFFFFF, t["cost"])
               for t in e["head"]]
    local = [(t[0] >> 32, t[0] & 0xFFFFFFFF, t[4])
             for t in kh.get(i, [])]
    same = runtime == local
    ok_frames += same
    print("frame %2d runtime=%d local=%d %s"
          % (i, len(runtime), len(local), "OK" if same else "DIFF"))
    if same:
        continue
    rmap = {(a, b): c for a, b, c in runtime}
    lmap = {(a, b): c for a, b, c in local}
    for k in sorted(set(rmap) - set(lmap)):
        print("   runtime-only %s cost=%.4f" % (k, rmap[k]))
    for k in sorted(set(lmap) - set(rmap)):
        print("   local-only   %s cost=%.4f" % (k, lmap[k]))
    for k in sorted(set(rmap) & set(lmap)):
        if abs(rmap[k] - lmap[k]) > 1e-3:
            print("   %s cost rt=%.4f lo=%.4f" % (k, rmap[k], lmap[k]))
    if [k for k in runtime] == [k[:2] for k in local]:
        print("   (chain order identical)")
print("OK frames: %d/%d" % (ok_frames, min(len(cutoffs), max_frame + 1)))
