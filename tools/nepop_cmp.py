#!/usr/bin/env python3
"""Diff the runtime closure pop stream (NePopTrace) against the local
APPLE_ASR_CLOSURE_TRACE "NE src" lines.

Runtime frame F pops == local "NE src f=F-1" lines (the runtime's
ProcessNonemitting frame arg is the new frame; the local's decodeFrameIndex
is the source frame).

Usage: nepop_cmp.py <nepop.jsonl> <ne.log> <runtime_frame> <cq.log>
"""
import json
import re
import sys

nepop_path, ne_path, rt_frame, cq_path = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])

id_to_pair = {}
for line in open(cq_path):
    m = re.match(
        r"^CQ f=(-?\d+) out=(\d+) src=(\d+)/(\d+)#(-?\d+) ok=1 "
        r"dst=(\d+)/(\d+)#(\d+)", line)
    if not m:
        continue
    dst_id = int(m.group(8))
    if dst_id not in id_to_pair:
        id_to_pair[dst_id] = (int(m.group(6)), int(m.group(7)))
    src_id = int(m.group(5))
    if src_id not in id_to_pair:
        id_to_pair[src_id] = (int(m.group(3)), int(m.group(4)))
id_to_pair[0] = (6, 0)

runtime = []
for line in open(nepop_path):
    d = json.loads(line)
    if d.get("event") != "pop" or d.get("frame") != rt_frame:
        continue
    key = d["key"]
    runtime.append((
        key & 0xFFFFFFFF,            # graph state
        key >> 32,                   # compose id
        d.get("cost"),
    ))

local = []
for line in open(ne_path):
    m = re.match(
        r"^NE src f=(\d+) state=(-?\d+) lm=(\d+)/(\d+) "
        r"cost=([-\d.e+]+)$", line)
    if not m or int(m.group(1)) != rt_frame - 1:
        continue
    local.append((
        int(m.group(2)),             # graph state
        (int(m.group(3)), int(m.group(4))),   # pair
        float(m.group(5)),
    ))

print("runtime pops: %d  local pops: %d" % (len(runtime), len(local)))
n = min(len(runtime), len(local))
for i in range(n):
    rt = runtime[i]
    lo = local[i]
    rt_pair = id_to_pair.get(rt[1])
    if rt[0] != lo[0] or rt_pair != lo[1] or (
            rt[2] is not None and lo[2] is not None
            and abs(rt[2] - lo[2]) > 5e-3):
        print("first divergence at pop %d:" % i)
        for j in range(max(0, i - 4), min(n, i + 10)):
            rt = runtime[j]
            lo = local[j]
            mark = "<<" if j == i else "  "
            print("%s [%d] rt frame? graph=%d id=%d pair=%s cost=%s"
                  " | lo graph=%d pair=%s cost=%.4f"
                  % (mark, j, rt[0], rt[1], id_to_pair.get(rt[1]),
                     ("%.4f" % rt[2]) if rt[2] is not None else "-",
                     lo[0], lo[1], lo[2]))
        break
else:
    print("no divergence in first %d pops" % n)
