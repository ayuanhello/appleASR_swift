#!/bin/bash
# Capture tantor ITN internals (feature matrices and nnet labels) from the
# simulator's localspeechrecognition service for one wav file.
#
#   ./tools/sim_itn_trace.sh [--wav AUDIO.wav] [--out FILE] [--max-seconds N]
#
# Defaults to aishell_0000.wav from the 200-sample suite.
set -euo pipefail

package_root="$(cd "$(dirname "$0")/.." && pwd)"
developer="/Applications/Xcode.app/Contents/Developer"
export DEVELOPER_DIR="$developer"
single="$package_root/../ios27-speech-probe/SpeechTranscribeFileAny"
module="$package_root/tools/TantorTrace.py"
suite="$package_root/../data/aishell1-suite200"

stamp="$(date +%Y%m%d-%H%M%S)"
out="$package_root/traces/itn-trace-$stamp.jsonl"
max_seconds=60
wav="$suite/aishell_0000.wav"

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
xcrun simctl spawn booted "$single" "$wav" en-US > "$probe_log" 2>&1 &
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

commands="$(mktemp -t itn-trace).lldb"
{
    echo "command script import $module"
    echo "itntrace --out $out --max-seconds $max_seconds"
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
