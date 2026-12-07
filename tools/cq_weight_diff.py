#!/usr/bin/env python3
"""Full-arc weight diff of the local compose-query stream against the
runtime's clcompose capture (cache-miss dedup on both sides).

Usage: cq_weight_diff.py <cq.log> <clcompose.jsonl> [tolerance]

Prints every arc whose |local - runtime| weight exceeds the tolerance,
with (src_id, label) keys, plus a summary histogram of residuals.
"""
import json
import re
import sys

cq_path, rt_path = sys.argv[1], sys.argv[2]
tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 0.005

local = {}
order = []
for line in open(cq_path):
    m = re.match(
        r"^CQ f=(-?\d+) out=(\d+) src=(\d+)/(\d+)#(-?\d+) "
        r"ok=(\d)(?: dst=(\d+)/(\d+)#(-?\d+) w=([-\d.]+))?",
        line,
    )
    if not m:
        continue
    src_id, label, ok = int(m.group(5)), int(m.group(2)), int(m.group(6))
    key = (src_id, label)
    if key in local:
        continue
    local[key] = {
        "frame": int(m.group(1)), "ok": ok,
        "w": float(m.group(10)) if m.group(10) else None,
        "src_g": int(m.group(3)), "src_r": int(m.group(4)),
    }
    order.append(key)

runtime = {}
pend = None
for line in open(rt_path):
    d = json.loads(line)
    if d.get("event") == "query":
        pend = d
    elif d.get("event") == "result" and pend is not None:
        runtime[(pend.get("state"), pend.get("label"))] = {
            "ok": d.get("ok"),
            "w": d.get("weight"),
            "next": d.get("next"),
            "stage": pend.get("stage"),
        }
        pend = None

both_ok = 0
residuals = []
missing = []
for key, rt in runtime.items():
    if key not in local:
        missing.append(key)
        continue
    lo = local[key]
    if rt["ok"] != lo["ok"]:
        residuals.append((key, lo, rt, "ok-mismatch"))
        continue
    if not rt["ok"] or lo["w"] is None or rt["w"] is None:
        continue
    both_ok += 1
    diff = lo["w"] - rt["w"]
    if abs(diff) > tolerance:
        residuals.append((key, lo, rt, diff))

print("runtime arcs=%d  matched keys=%d  local-missing=%d  residual=%d"
      % (len(runtime), both_ok + len([r for r in residuals
                                       if r[3] != 'ok-mismatch']),
         len(missing), len(residuals)))
for key, lo, rt, diff in residuals[:80]:
    if isinstance(diff, str):
        print("OKMISMATCH %s local_ok=%s rt_ok=%s" % (key, lo["ok"], rt["ok"]))
    else:
        print("ARC src=%d lab=%d local=%.6f runtime=%.6f diff=%+.6f "
              "frame=%d" % (key[0], key[1], lo["w"], rt["w"], diff,
                            lo["frame"]))
if missing:
    print("missing-from-local (first 10):", missing[:10])
