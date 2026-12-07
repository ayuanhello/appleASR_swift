#!/bin/bash
# Capture GetCutoffHelper per-frame active-token counts from the simulator.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
single="$root/../ios27-speech-probe/SpeechTranscribeFile"
module="$root/tools/CutoffTrace.py"
out="$root/traces/cutoff-$1.jsonl"
wav="$2"
max_seconds="${3:-30}"
pkill -f 'localspeechrecognition' 2>/dev/null || true
# Poll until launchd has reaped the service (no sleep, per project rules).
for _ in $(seq 1 3000000); do
  pgrep -f 'localspeechrecognition' >/dev/null || break
  :
done
xcrun simctl spawn booted "$single" "$wav" >/tmp/cutoff-probe.log 2>&1 &
probe=$!
pid=""
for _ in $(seq 1 400); do
  pid="$(pgrep -f 'localspeechrecognition' | sort -n | head -1 || true)"
  [[ -n "$pid" ]] && break
  for _ in $(seq 1 200000); do :; done
done
[[ -z "$pid" ]] && { echo "no service"; kill $probe 2>/dev/null || true; exit 1; }
commands="$(mktemp -t cutoff).lldb"
{ echo "command script import $module";
  echo "cuttrace --out $out --max-seconds $max_seconds"; } > "$commands"
: > "$out"
xcrun lldb -b -p "$pid" -s "$commands" 2>&1 | tail -3
rm -f "$commands"
kill $probe 2>/dev/null || true
echo "trace: $out"
