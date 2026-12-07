#!/bin/bash
# PipeTrace wrapper (en locale): stage-by-stage lattice dumps after the first
# pass (nbest_as_fsts input = pruned rescore output, union, determinize ...).
set -euo pipefail
root=/Users/a0000/test/1106/zh-cn-offline-asr
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
tag="${1:-en}"
wav="${2:-$root/../data/en-sample/en6.wav}"
locale="${3:-en-US}"
max_seconds="${4:-60}"
single="$root/../ios27-speech-probe/SpeechTranscribeFileAny"
module="$root/tools/PipeTrace.py"
out="$root/traces/pipe-$tag.jsonl"
pkill -f localspeechrecognition 2>/dev/null || true
for _ in $(seq 1 3000000); do
  pgrep -f localspeechrecognition >/dev/null || break
  :
done
xcrun simctl spawn booted "$single" "$wav" "$locale" >/tmp/pipe-probe.log 2>&1 &
probe=$!
pid=""
for _ in $(seq 1 400); do
  pid=$(pgrep -f localspeechrecognition | sort -n | head -1 || true)
  [[ -n "$pid" ]] && break
  for _ in $(seq 1 200000); do :; done
done
[[ -z "$pid" ]] && { echo "no service"; kill $probe 2>/dev/null || true; exit 1; }
cmds=$(mktemp).lldb
{ echo "command script import $module";
  echo "pipetrace --out $out --max-seconds $max_seconds"; } > "$cmds"
: > "$out"
xcrun lldb -b -p "$pid" -s "$cmds" >/tmp/pipe-lldb.log 2>&1 &
lldb_pid=$!
for _ in $(seq 1 6000000); do kill -0 $probe 2>/dev/null || break; :; done
for _ in $(seq 1 6000000); do pgrep -f localspeechrecognition >/dev/null || break; :; done
for _ in $(seq 1 2000000); do kill -0 $lldb_pid 2>/dev/null || break; :; done
kill $lldb_pid 2>/dev/null || true
wait $lldb_pid 2>/dev/null || true
rm -f "$cmds"; kill $probe 2>/dev/null || true
echo "trace: $out"
tail -3 /tmp/pipe-probe.log 2>/dev/null || true
