#!/bin/bash
# EN-locale variant of sim_cutoff_trace.sh (zh original untouched): runs
# CutoffTrace against the en_US dictation path (SpeechTranscribeFileAny).
# Env switches (CUTOFF_RA_ONLY / CUTOFF_LATTICE / CUTOFF_RNN_LAT /
# CUTOFF_RNN_CTX / CUTOFF_RA_LIMIT / ...) pass straight through to
# CutoffTrace.py.
set -euo pipefail
root=/Users/a0000/test/1106/zh-cn-offline-asr
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
tag="$1"
wav="$2"
locale="${3:-en-US}"
max_seconds="${4:-150}"
single="$root/../ios27-speech-probe/SpeechTranscribeFileAny"
module="$root/tools/CutoffTrace.py"
out="$root/traces/cutoff-en-$tag.jsonl"
pkill -f localspeechrecognition 2>/dev/null || true
for _ in $(seq 1 3000000); do
  pgrep -f localspeechrecognition >/dev/null || break
  :
done
xcrun simctl spawn booted "$single" "$wav" "$locale" >/tmp/cutoff-en-probe.log 2>&1 &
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
  echo "cuttrace --out $out --max-seconds $max_seconds"; } > "$cmds"
: > "$out"
xcrun lldb -b -p "$pid" -s "$cmds" >/tmp/cutoff-en-lldb.log 2>&1 &
lldb_pid=$!
for _ in $(seq 1 6000000); do kill -0 $probe 2>/dev/null || break; :; done
for _ in $(seq 1 6000000); do pgrep -f localspeechrecognition >/dev/null || break; :; done
for _ in $(seq 1 2000000); do kill -0 $lldb_pid 2>/dev/null || break; :; done
kill $lldb_pid 2>/dev/null || true
wait $lldb_pid 2>/dev/null || true
rm -f "$cmds"; kill $probe 2>/dev/null || true
echo "trace: $out"
