#!/bin/bash
# Lean gap-6 capture: ProcessEmitting entry + PruneForwardLinks +
# per-link extra-cost decisions, at full first-pass speed.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
single="$root/../ios27-speech-probe/SpeechTranscribeFile"
module="$root/tools/Gap6Trace.py"
out="$root/traces/gap6-$1.jsonl"
wav="$2"
max_seconds="${3:-240}"
pkill -f 'localspeechrecognition' 2>/dev/null || true
for _ in $(seq 1 3000000); do
  pgrep -f 'localspeechrecognition' >/dev/null || break
  :
done
xcrun simctl spawn booted "$single" "$wav" >/tmp/gap6-probe.log 2>&1 &
probe=$!
pid=""
for _ in $(seq 1 400); do
  pid="$(pgrep -f 'localspeechrecognition' | sort -n | head -1 || true)"
  [[ -n "$pid" ]] && break
  for _ in $(seq 1 200000); do :; done
done
[[ -z "$pid" ]] && { echo "no service"; kill $probe 2>/dev/null || true; exit 1; }
commands="$(mktemp -t gap6).lldb"
{ echo "command script import $module";
  echo "gap6trace --out $out --max-seconds $max_seconds"; } > "$commands"
: > "$out"
xcrun lldb -b -p "$pid" -s "$commands" >/tmp/gap6-lldb.log 2>&1 &
lldb_pid=$!
# Wait for the probe to finish, then for the service to be reaped, then
# wind the tracer down (all polling, no sleep per project rules).
for _ in $(seq 1 6000000); do
  kill -0 $probe 2>/dev/null || break
  :
done
for _ in $(seq 1 6000000); do
  pgrep -f 'localspeechrecognition' >/dev/null || break
  :
done
for _ in $(seq 1 2000000); do
  kill -0 $lldb_pid 2>/dev/null || break
  :
done
kill $lldb_pid 2>/dev/null || true
wait $lldb_pid 2>/dev/null || true
rm -f "$commands"
kill $probe 2>/dev/null || true
echo "trace: $out"
