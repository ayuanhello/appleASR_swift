#!/bin/bash
# GapTrace capture: resolve NOTES.md gaps 2 (realign nbest source) and
# 3 (call-2 GetTotalCost scalar flow).  Pure polling, no sleep.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
single="$root/../ios27-speech-probe/SpeechTranscribeFile"
module="$root/tools/GapTrace.py"
out="$root/traces/gap-${1}.jsonl"
wav="$2"
max_seconds="${3:-60}"
pkill -f 'localspeechrecognition' 2>/dev/null || true
for _ in $(seq 1 3000000); do
  pgrep -f 'localspeechrecognition' >/dev/null || break
  :
done
xcrun simctl spawn booted "$single" "$wav" >/tmp/gap-probe.log 2>&1 &
probe=$!
pid=""
for _ in $(seq 1 400); do
  pid="$(pgrep -f 'localspeechrecognition' | sort -n | head -1 || true)"
  [[ -n "$pid" ]] && break
  for _ in $(seq 1 200000); do :; done
done
[[ -z "$pid" ]] && { echo "no service"; kill $probe 2>/dev/null || true; exit 1; }
commands="$(mktemp -t gaptrace).lldb"
{ echo "command script import $module";
  echo "gaptrace --out $out --max-seconds $max_seconds"; } > "$commands"
: > "$out"
xcrun lldb -b -p "$pid" -s "$commands" 2>&1 | tail -3
rm -f "$commands"
kill $probe 2>/dev/null || true
echo "trace: $out"
