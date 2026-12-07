#!/bin/bash
# Minimal LabelTransformer::applyLabel capture (single breakpoint, service
# near full speed) for one wav file -- unlike sim_itn_trace.sh this keeps
# long multi-segment runs alive to the final accumulated-stream ITN/punc
# chunk passes.
#
#   ./tools/sim_apply_trace.sh [--wav AUDIO.wav] [--out FILE] [--max-seconds N]
#
# Defaults to the long-audio boundary sample.
set -euo pipefail

package_root="$(cd "$(dirname "$0")/.." && pwd)"
developer="/Applications/Xcode.app/Contents/Developer"
export DEVELOPER_DIR="$developer"
single="$package_root/../ios27-speech-probe/SpeechTranscribeFile"
module="$package_root/tools/TantorApplyTrace.py"

stamp="$(date +%Y%m%d-%H%M%S)"
out="$package_root/traces/apply-trace-$stamp.jsonl"
max_seconds=120
wav="$package_root/../data/long-audio/itn-boundary-2.wav"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) out="$2"; shift 2 ;;
        --max-seconds) max_seconds="$2"; shift 2 ;;
        --wav) wav="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$out" != /* ]]; then
    out="$package_root/$out"
fi
mkdir -p "$(dirname "$out")"
: > "$out"

wav="$(cd "$(dirname "$wav")" && pwd)/$(basename "$wav")"
probe_log="${out%.jsonl}-probe.log"

pkill -f 'localspeechrecognition' 2>/dev/null || true
# No sleep (project rule): busy-poll until launchd reaps the killed service.
for _ in $(seq 1 3000000); do
    pgrep -f 'localspeechrecognition' >/dev/null || break
    :
done

echo "starting probe: $wav" >&2
xcrun simctl spawn booted "$single" "$wav" > "$probe_log" 2>&1 &
probe_pid=$!

pid=""
for _ in $(seq 1 400); do
    pid="$(pgrep -f 'localspeechrecognition' | sort -n | tail -1 || true)"
    [[ -n "$pid" ]] && break
    for _ in $(seq 1 200000); do :; done
done
if [[ -z "$pid" ]]; then
    echo "localspeechrecognition did not start" >&2
    kill "$probe_pid" 2>/dev/null || true
    exit 1
fi

commands="$(mktemp -t apply-trace).lldb"
{
    echo "command script import $module"
    echo "applytrace --out $out --max-seconds $max_seconds"
} > "$commands"

echo "attaching to pid=$pid -> $out" >&2
xcrun lldb -b -p "$pid" -s "$commands" 2>&1 \
    | tee "${out%.jsonl}.lldb.log" || true
rm -f "$commands"

if kill -0 "$probe_pid" 2>/dev/null; then
    kill "$probe_pid" 2>/dev/null || true
fi

echo "trace: $out" >&2
echo "probe log: $probe_log" >&2
