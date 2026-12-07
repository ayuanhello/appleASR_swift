#!/usr/bin/env python3
"""Parse pipe-en6.jsonl realign-stage lattices into readable paths."""
import json
import sys

WAV_WORDS = {}

def load(path):
    events = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events

def paths_of(lat):
    """Enumerate all paths (up to cap) as (words, w1, w2, tids_len list)."""
    states = lat["states"]
    out = []
    def walk(state, acc, w1, w2, slens, depth):
        if depth > 400 or len(out) > 600:
            return
        st = states[state]
        fin = st.get("final")
        if fin and fin[0] != float("inf"):
            out.append((list(acc), w1 + fin[0], w2 + fin[1], list(slens)))
        if not st["arcs"]:
            return
        for arc in st["arcs"]:
            il, ol, a1, a2, nxt, slen = arc
            acc.append(ol if ol else il)
            slens.append(slen)
            walk(nxt, acc, w1 + a1, w2 + a2, slens, depth + 1)
            acc.pop()
            slens.pop()
    walk(0, [], 0.0, 0.0, [], 0)
    return out

def show(ev_name, lat, wordmap, max_paths=30):
    print(f"=== {ev_name}: n={lat['n']} ===")
    ps = paths_of(lat)
    print(f"paths: {len(ps)}")
    for i, (words, w1, w2, slens) in enumerate(ps[:max_paths]):
        txt = " ".join(wordmap.get(w, str(w)) for w in words)
        print(f"  #{i:2d} w1={w1:9.4f} w2={w2:9.4f} slen={slens} :: {txt}")

def main():
    events = load(sys.argv[1] if len(sys.argv) > 1
                  else "traces/pipe-en6.jsonl")
    wordmap = {}
    if len(sys.argv) > 2:
        with open(sys.argv[2]) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    wordmap[int(parts[0])] = parts[1]
    for ev in events:
        if ev.get("event") in ("nshortest", "convert_nbest", "determinize",
                               "nbest_as_fsts", "rescore_compact"):
            if "states" not in ev:
                print(f"=== {ev['event']}: lat={ev.get('lat')} (no dump) ===")
                continue
            show(ev["event"], ev, wordmap)
            print()

if __name__ == "__main__":
    main()
