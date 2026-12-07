#!/usr/bin/env python3
"""Positional diff of the local compose-query stream against the runtime's
clcompose capture.

The runtime decoder holds its compose LM behind a CacheDeterministicOnDemandFst
(the decoder's template parameter), so traces/clcompose-*.jsonl records only
cache MISSES == the distinct (compose-state, label) queries in first-occurrence
order.  The local CQ stream (APPLE_ASR_COMPOSE_SEQ=1) records every
advanceLMState call; dedupe it by (srcId, label) to compare like for like.

Usage: cq_diff.py <cq.log> <clcompose.jsonl>
"""
import json
import re
import sys

cq_path, rt_path = sys.argv[1], sys.argv[2]

local = []
for line in open(cq_path):
    m = re.match(
        r"^CQ f=(-?\d+) out=(\d+) src=(\d+)/(\d+)#(-?\d+) "
        r"ok=(\d)(?: dst=(\d+)/(\d+)#(-?\d+) w=([-\d.]+))?",
        line,
    )
    if not m:
        continue
    local.append({
        "frame": int(m.group(1)),
        "label": int(m.group(2)),
        "src_g": int(m.group(3)),
        "src_r": int(m.group(4)),
        "src_id": int(m.group(5)),
        "ok": int(m.group(6)),
        "dst_g": int(m.group(7)) if m.group(7) else None,
        "dst_r": int(m.group(8)) if m.group(8) else None,
        "dst_id": int(m.group(9)) if m.group(9) else None,
        "w": float(m.group(10)) if m.group(10) else None,
    })

runtime = []
pend = None
for line in open(rt_path):
    d = json.loads(line)
    if d.get("event") == "query":
        pend = d
    elif d.get("event") == "result" and pend is not None:
        runtime.append({
            "stage": pend.get("stage"),
            "src_id": pend.get("state"),
            "label": pend.get("label"),
            "ok": d.get("ok"),
            "w": d.get("weight"),
            "dst_id": d.get("next"),
        })
        pend = None

seen = set()
dedup = []
for q in local:
    key = (q["src_id"], q["label"])
    if key in seen:
        continue
    seen.add(key)
    dedup.append(q)

print("local total=%d dedup=%d runtime=%d"
      % (len(local), len(dedup), len(runtime)))

n = min(len(dedup), len(runtime))
for i in range(n):
    lo, rt = dedup[i], runtime[i]
    if (lo["src_id"], lo["label"]) != (rt["src_id"], rt["label"]) \
            or lo["ok"] != rt["ok"]:
        print("first divergence at position %d:" % i)
        for j in range(max(0, i - 3), min(n, i + 6)):
            lo, rt = dedup[j], runtime[j]
            mark = "<<" if j == i else "  "
            print("%s [%d] local f=%d src=%d/%d#%d out=%d ok=%d"
                  " dst=%s#%s w=%s | runtime stage=%s src=%s out=%s"
                  " ok=%s next=%s w=%s"
                  % (mark, j, lo["frame"], lo["src_g"], lo["src_r"],
                     lo["src_id"], lo["label"], lo["ok"],
                     lo["dst_g"], lo["dst_id"],
                     ("%.4f" % lo["w"]) if lo["w"] is not None else "-",
                     rt["stage"], rt["src_id"], rt["label"], rt["ok"],
                     rt["dst_id"],
                     ("%.4f" % rt["w"]) if rt["w"] is not None else "-"))
        break
else:
    print("no divergence in first %d positions" % n)
