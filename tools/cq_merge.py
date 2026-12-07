#!/usr/bin/env python3
"""Merge-scan the local CQ stream against the runtime clcompose stream,
classifying every divergence as local-extra or runtime-extra queries.

Usage: cq_merge.py <cq.log> <clcompose.jsonl> [show_limit]
"""
import json
import re
import sys

cq_path, rt_path = sys.argv[1], sys.argv[2]
show_limit = int(sys.argv[3]) if len(sys.argv) > 3 else 40

local = []
for line in open(cq_path):
    m = re.match(
        r"^CQ f=(-?\d+) out=(\d+) src=(\d+)/(\d+)#(-?\d+) "
        r"ok=(\d)(?: dst=(\d+)/(\d+)#(-?\d+) w=([-\d.]+))?",
        line,
    )
    if not m:
        continue
    local.append((
        int(m.group(2)),            # label
        int(m.group(5)),            # src id
        int(m.group(6)),            # ok
        int(m.group(1)),            # frame
        int(m.group(9)) if m.group(9) else None,   # dst id
    ))

runtime = []
pend = None
for line in open(rt_path):
    d = json.loads(line)
    if d.get("event") == "query":
        pend = (d.get("state"), d.get("label"), d.get("stage"))
    elif d.get("event") == "result" and pend is not None:
        runtime.append((
            pend[1],                  # label
            pend[0],                  # src id
            d.get("ok"),
            pend[2],                  # stage
            d.get("next"),
        ))
        pend = None

seen = set()
dedup = []
for q in local:
    key = (q[1], q[0])
    if key in seen:
        continue
    seen.add(key)
    dedup.append(q)

i = j = 0
extra_local = []
extra_runtime = []
WINDOW = 12
while i < len(dedup) and j < len(runtime):
    lo = (dedup[i][0], dedup[i][1], dedup[i][2])
    rt = (runtime[j][0], runtime[j][1], runtime[j][2])
    if lo == rt:
        i += 1
        j += 1
        continue
    # bounded look-ahead: skip k local entries (local-extra) or m runtime
    # entries (runtime-extra) so that the streams realign
    found = None
    for k in range(0, WINDOW):
        for m in range(0, WINDOW):
            if i + k >= len(dedup) or j + m >= len(runtime):
                continue
            lo2 = (dedup[i + k][0], dedup[i + k][1], dedup[i + k][2]) \
                if i + k < len(dedup) else None
            rt2 = (runtime[j + m][0], runtime[j + m][1], runtime[j + m][2]) \
                if j + m < len(runtime) else None
            if lo2 is not None and rt2 is not None and lo2 == rt2:
                found = (k, m)
                break
        if found:
            break
    if found:
        k, m = found
        for _ in range(k):
            extra_local.append((i, j, dedup[i], runtime[j]))
            i += 1
        for _ in range(m):
            extra_runtime.append((i, j, dedup[i], runtime[j]))
            j += 1
        continue
    # hard divergence
    print("HARD DIVERGENCE local=%d/%d runtime=%d/%d"
          % (i, len(dedup), j, len(runtime)))
    print("  local :", dedup[i])
    print("  runtime:", runtime[j])
    break

print("local-extra queries: %d, runtime-extra: %d"
      % (len(extra_local), len(extra_runtime)))
ok1 = [e for e in extra_local if e[2][2] == 1]
print("local-extra with ok=1 (id-shifting): %d" % len(ok1))
for pos, rpos, lo, rt in extra_local[:show_limit]:
    print("  local extra  [local %d | runtime %d] f=%d src=%d out=%d ok=%d"
          " dst=%s | runtime had %s/%s ok=%s"
          % (pos, rpos, lo[3], lo[1], lo[0], lo[2], lo[4],
             rt[1], rt[0], rt[2]))
for pos, rpos, lo, rt in extra_runtime[:show_limit]:
    print("  runtime extra [local %d | runtime %d] local=%s/%s ok=%s"
          " | runtime stage=%s src=%d out=%d ok=%s next=%s"
          % (pos, rpos, lo[0], lo[1], lo[2], rt[3], rt[1], rt[0], rt[2], rt[4]))
