#!/usr/bin/env python3
"""Delta-tracking merge of the local CQ stream against the runtime clcompose
stream.

Once one side allocates extra compose-pair ids, every subsequent id on that
side is shifted by a constant delta.  Match queries positionally by
(label, ok) with (srcId, dstId) compared modulo the current delta, and report
every position where the delta changes — those are the extra/missing id
allocations.

Usage: cq_delta.py <cq.log> <clcompose.jsonl> [max_reports]
"""
import json
import re
import sys

cq_path, rt_path = sys.argv[1], sys.argv[2]
max_reports = int(sys.argv[3]) if len(sys.argv) > 3 else 30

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
        "src": int(m.group(5)),
        "ok": int(m.group(6)),
        "dst": int(m.group(9)) if m.group(9) else None,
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
            "src": pend.get("state"),
            "label": pend.get("label"),
            "ok": d.get("ok"),
            "dst": d.get("next"),
            "w": d.get("weight"),
        })
        pend = None

seen = set()
dedup = []
for q in local:
    key = (q["src"], q["label"])
    if key in seen:
        continue
    seen.add(key)
    dedup.append(q)

i = j = 0
delta = 0
skipped_local = 0
reports = 0
while i < len(dedup) and j < len(runtime):
    lo, rt = dedup[i], runtime[j]
    if lo["label"] == rt["label"] and lo["ok"] == rt["ok"] \
            and lo["src"] + delta == rt["src"]:
        ok_match = True
        if lo["ok"] == 1:
            if (lo["dst"] is None) != (rt["dst"] is None):
                ok_match = False
            elif lo["dst"] is not None and lo["dst"] + delta != rt["dst"]:
                # delta changed inside this very query's result
                new_delta = rt["dst"] - lo["dst"]
                print("DELTA CHANGE at local pos %d (runtime %d): "
                      "%d -> %d via query f=%d src=%d(+d) out=%d ok=1 "
                      "local dst=%d runtime dst=%d"
                      % (i, j, delta, new_delta, lo["frame"], lo["src"],
                         lo["label"], lo["dst"], rt["dst"]))
                delta = new_delta
                reports += 1
                if reports >= max_reports:
                    break
            if lo["w"] is not None and rt["w"] is not None \
                    and abs(lo["w"] - rt["w"]) > 2e-3:
                print("WEIGHT DIFF at local pos %d (runtime %d): "
                      "f=%d src=%d out=%d local=%.4f runtime=%.4f"
                      % (i, j, lo["frame"], lo["src"], lo["label"],
                         lo["w"], rt["w"]))
        if ok_match:
            i += 1
            j += 1
            continue
    # bounded look-ahead: skip k local entries and/or m runtime entries so
    # the streams realign under the current delta
    WINDOW = 12
    found = None
    for k in range(0, WINDOW):
        for m in range(0, WINDOW):
            if i + k >= len(dedup) or j + m >= len(runtime):
                continue
            lo2 = dedup[i + k]
            rt2 = runtime[j + m]
            if lo2["label"] == rt2["label"] and lo2["ok"] == rt2["ok"] \
                    and lo2["src"] + delta == rt2["src"]:
                if lo2["ok"] != 1 or lo2["dst"] is None \
                        or rt2["dst"] is None \
                        or lo2["dst"] + delta == rt2["dst"]:
                    found = (k, m)
                    break
        if found:
            break
    if found:
        k, m = found
        for _ in range(k):
            lo = dedup[i]
            print("LOCAL-EXTRA at local pos %d (runtime %d): "
                  "f=%d src=%d out=%d ok=%d dst=%s"
                  % (i, j, lo["frame"], lo["src"], lo["label"],
                     lo["ok"], lo["dst"]))
            i += 1
            reports += 1
        for _ in range(m):
            rt = runtime[j]
            print("RUNTIME-EXTRA at local pos %d (runtime %d): "
                  "stage=%s src=%d out=%d ok=%s next=%s w=%s"
                  % (i, j, rt["stage"], rt["src"], rt["label"],
                     rt["ok"], rt["dst"], rt["w"]))
            j += 1
            reports += 1
        if reports >= max_reports:
            break
        continue
    print("HARD DIVERGENCE local=%d/%d runtime=%d/%d delta=%d"
          % (i, len(dedup), j, len(runtime), delta))
    print("  local  :", lo)
    print("  runtime :", rt)
    break

print("...done: local=%d/%d runtime=%d/%d delta=%d reports=%d"
      % (i, len(dedup), j, len(runtime), delta, reports))
