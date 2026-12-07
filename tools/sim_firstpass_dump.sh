#!/bin/bash
# Dump the runtime's first-pass (phone+word) determinized lattice for one wav,
# repeated in a batch directory so the lldb attach lands mid-batch.
# Usage: bash tools/sim_firstpass_dump.sh <tag> <wav> [max_seconds]
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
batch="$root/../ios27-speech-probe/BatchSpeechTranscribe"
module="$root/tools/FirstPassDump.py"
out="$root/traces/firstpass-$1.jsonl"
wav="$2"
max_seconds="${3:-90}"

# A directory with the same wav repeated (the batch keeps the XPC service
# alive across utterances, so an attach at ~3s lands before later copies).
dir="$root/traces/firstpass-batch-$1"
rm -rf "$dir"
mkdir -p "$dir"
ref="$root/traces/firstpass-batch-$1.tsv"
: > "$ref"
for i in $(seq 1 14); do
  cp "$wav" "$dir/copy-$(printf '%02d' $i).wav"
  printf 'copy-%02d\tcopy-%02d.wav\tsuite\t-\n' $i $i >> "$ref"
done
cp "$ref" "$dir/reference.tsv"

pkill -f 'localspeechrecognition' 2>/dev/null || true
for _ in $(seq 1 3000000); do
  pgrep -f 'localspeechrecognition' >/dev/null || break
  :
done
xcrun simctl spawn booted "$batch" "$dir" >/tmp/firstpass-probe.log 2>&1 &
probe=$!
pid=""
for _ in $(seq 1 400); do
  pid="$(pgrep -f 'localspeechrecognition' | sort -n | head -1 || true)"
  [[ -n "$pid" ]] && break
  for _ in $(seq 1 140000); do :; done
done
[[ -z "$pid" ]] && { echo "no service"; kill $probe 2>/dev/null || true; exit 1; }
# Busy-wait ~3s (python, per NOTES §2 limit 3) so the XPC handshake completes.
python3 - "$pid" <<'PYEOF'
import sys, time
end = time.monotonic() + 3.0
while time.monotonic() < end:
    pass
PYEOF
commands="$(mktemp -t firstpass).lldb"
{ echo "command script import $module";
  echo "firstpassdump --out $out --max-seconds $max_seconds --bps ${BPS:-all}"; } > "$commands"
: > "$out"
xcrun lldb -b -p "$pid" -s "$commands" 2>&1 | tail -3
rm -f "$commands"
kill $probe 2>/dev/null || true
echo "trace: $out"
