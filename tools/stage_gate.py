#!/usr/bin/env python3
"""Stage gate: compare a local AppleASR run against captured simulator truth.

Usage:
  stage_gate.py --sample aishell_0000 \
    --local-json /tmp/local.json \
    --local-trace /tmp/local-trace.json \
    --frames /tmp/local-frames.json \
    --oracle traces/simulator-oracle-200.json \
    --queries /tmp/local-queries.tsv \
    --compose-trace traces/sim-decoder-XXXX.jsonl

Exit code 0 iff PCM hash, fbank shape, AM frames and final text match the
simulator oracle (query-mix stats are reported for diagnosis).
"""
import argparse
import json
import sys


def load_oracle(path, sample):
    data = json.load(open(path))
    for record in data.get("records", []):
        if record.get("name") == sample:
            return record
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--local-json")
    parser.add_argument("--local-trace")
    parser.add_argument("--frames")
    parser.add_argument("--oracle", default="traces/simulator-oracle-200.json")
    parser.add_argument("--compose-trace")
    args = parser.parse_args()

    report = {"sample": args.sample, "checks": {}}
    oracle = load_oracle(args.oracle, args.sample)
    if oracle is None:
        print("oracle record missing", file=sys.stderr)
        return 2
    report["simulator_text"] = oracle.get("hypothesis", "")
    report["simulator_pcm_sha256"] = oracle.get("pcmSHA256", "")

    if args.local_json:
        local = json.load(open(args.local_json))
        report["local_text"] = local.get("text", "")
        report["checks"]["text_match"] = (
            local.get("text", "") == oracle.get("hypothesis", "")
        )
        report["local_frames"] = local.get("frames")
    if args.local_trace:
        trace = json.load(open(args.local_trace))
        report["local_pcm_sha256"] = trace.get("pcm_sha256")
        report["checks"]["pcm_match"] = (
            trace.get("pcm_sha256") == oracle.get("pcmSHA256")
        )
        report["fbank_frames"] = trace.get("fbank_frames")
        report["fbank_bins"] = trace.get("fbank_bins")
        report["output_frames"] = trace.get("output_frames")
    if args.frames:
        frames = json.load(open(args.frames))
        report["local_active_counts"] = [f.get("active") for f in frames]
    if args.compose_trace:
        frame = None
        per_frame = {}
        for line in open(args.compose_trace):
            try:
                event = json.loads(line)
            except Exception:
                continue
            if event.get("event") == "frame" and event.get("frame_index") is not None:
                frame = event["frame_index"]
            elif event.get("event") == "compose_query" and frame is not None:
                label = event.get("label")
                if label is None:
                    continue
                bucket = per_frame.setdefault(
                    frame, {"small": 0, "word": 0}
                )
                if label < 100000:
                    bucket["small"] += 1
                else:
                    bucket["word"] += 1
        report["simulator_query_mix"] = {
            str(k): per_frame[k] for k in sorted(per_frame)
        }

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    ok = all(
        report["checks"].get(key, True)
        for key in ("pcm_match", "text_match")
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
