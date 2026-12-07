#!/bin/bash
# RealignTrace4 wrapper: capture the EN realign candidate re-segmentation
# (RemoveEpsLocal pre/post + gate values) on the en_US dictation path.
set -euo pipefail
root=/Users/a0000/test/1106/zh-cn-offline-asr
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
tag="${1:-en6}"
wav="${2:-$root/../data/en-sample/en6.wav}"
locale="${3:-en-US}"
max_seconds="${4:-90}"
single="$root/../ios27-speech-probe/SpeechTranscribeFileAny"
module="$root/tools/RealignTrace4.py"
out="$root/traces/realign4-$tag.jsonl"
pkill -f localspeechrecognition 2>/dev/null || true
for _ in $(seq 1 3000000); do
  pgrep -f localspeechrecognition >/dev/null || break
  :
done
xcrun simctl spawn booted "$single" "$wav" "$locale" >/tmp/realign4-probe.log 2>&1 &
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
  echo "realign4 --out $out --max-seconds $max_seconds"; } > "$cmds"
: > "$out"
xcrun lldb -b -p "$pid" -s "$cmds" >/tmp/realign4-lldb.log 2>&1 &
lldb_pid=$!
for _ in $(seq 1 6000000); do kill -0 $probe 2>/dev/null || break; :; done
for _ in $(seq 1 6000000); do pgrep -f localspeechrecognition >/dev/null || break; :; done
for _ in $(seq 1 2000000); do kill -0 $lldb_pid 2>/dev/null || break; :; done
kill $lldb_pid 2>/dev/null || true
wait $lldb_pid 2>/dev/null || true
rm -f "$cmds"; kill $probe 2>/dev/null || true
echo "trace: $out"
cat /tmp/realign4-probe.log 2>/dev/null | tail -5 || true
