#!/bin/bash
# Capture a decoder ground-truth trace from the iOS Simulator's real speech
# decoder by attaching lldb to the localspeechrecognition XPC service.
#
#   ./tools/sim_decoder_trace.sh [--out FILE] [--max-seconds N]
#                                [--probe "COMMAND ..."] [--wav AUDIO.wav]
#
# Default probe: the BatchSpeechTranscribe simulator binary over the aishell1
# suite, which keeps producing complete utterances while lldb is attached.
# The output is JSONL: one checkpoint per decoder entry point, including
# per-frame ProcessEmitting entries and constructor memory blobs.
set -euo pipefail

package_root="$(cd "$(dirname "$0")/.." && pwd)"
developer="/Applications/Xcode.app/Contents/Developer"
export DEVELOPER_DIR="$developer"
simctl="$developer/usr/bin/simctl"
batch="$package_root/../ios27-speech-probe/BatchSpeechTranscribe"
suite="$package_root/../data/aishell1-suite200"
suite="$(cd "$suite" 2>/dev/null && pwd || echo "$suite")"
single="$package_root/../ios27-speech-probe/SpeechTranscribeFile"
module="$package_root/tools/SimulatorDecoderTrace.py"

stamp="$(date +%Y%m%d-%H%M%S)"
out="$package_root/traces/sim-decoder-$stamp.jsonl"
max_seconds=25
probe=""
deep=""
limit=200
attach_only=0
frame_stride=1
lm_args=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) out="$2"; shift 2 ;;
        --max-seconds) max_seconds="$2"; shift 2 ;;
        --probe) probe="$2"; shift 2 ;;
        --limit) limit="$2"; shift 2 ;;
        --frame-stride) frame_stride="$2"; shift 2 ;;
        --getarc-limit) lm_args="$lm_args --lm-only 1 --getarc-limit $2"; shift 2 ;;
        --lm-oracle) lm_args="--lm-only 1 --lm-oracle $2"; shift 2 ;;
        --ll-oracle) lm_args="--lm-only 1 --ll-oracle $2"; shift 2 ;;
        --decodable-out) lm_args="--lm-only 1 --decodable-out $2"; shift 2 ;;
        --compose-trace) lm_args="$lm_args --lm-only 1 --compose-trace 1"; shift ;;
        --compose-all) lm_args="$lm_args --lm-only 1 --compose-trace 1 --compose-all 1"; shift ;;
        --rnn-only) lm_args="$lm_args --lm-only 1 --rnn-only 1"; shift ;;
        --rnn-all) lm_args="$lm_args --lm-only 1 --rnn-only 1 --rnn-all 1"; shift ;;
        --label-filter) lm_args="--lm-only 1 --label-filter $2 --getarc-limit 100000000"; shift 2 ;;
        --fbank-out) lm_args="--fbank-out $2"; shift 2 ;;
        --window-out) lm_args="--window-out $2"; shift 2 ;;
        --decodable-frames) lm_args="$lm_args --decodable-frames $2"; shift 2 ;;
        --lm-only) lm_args="--lm-only 1"; shift ;;
        --deep) deep="--deep 1"; shift ;;
        --lean) lm_args="$lm_args --lean 1"; shift ;;
        --attach-only) attach_only=1; shift ;;
        --wav)
            probe="$simctl spawn booted $single $(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
            shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$probe" ]]; then
    probe="$simctl spawn booted $batch $suite --limit $limit --output /tmp/sim-decoder-batch.json"
fi
if [[ "$out" != /* ]]; then
    out="$package_root/$out"
fi
mkdir -p "$(dirname "$out")"
probe_log="${out%.jsonl}-probe.log"
batcher_log="/tmp/sim-decoder-batch-$stamp.log"
: > "$out"
: > "$probe_log"

service_pid() {
    pgrep -f 'localspeechrecognition' | sort -n | head -1 || true
}

probe_pid=""
if [[ "$attach_only" == "1" ]]; then
    pid="$(service_pid)"
    if [[ -z "$pid" ]]; then
        echo "--attach-only: localspeechrecognition is not running" >&2
        exit 1
    fi
    echo "attaching to running localspeechrecognition pid=$pid" >&2
else
    # Kill idle stale instances so the pid we attach to is the one this probe
    # will use. The service is on-demand and will be relaunched by launchd.
    pkill -f 'sim-decoder-trace' 2>/dev/null || true
    pkill -f 'localspeechrecognition' 2>/dev/null || true
    # Poll until launchd has reaped the service (no sleep, per project rules).
    for _ in $(seq 1 3000000); do
        pgrep -f 'localspeechrecognition' >/dev/null || break
        :
    done

    echo "starting probe: $probe" >&2
    # shellcheck disable=SC2086
    $probe > "$batcher_log" 2>&1 &
    probe_pid=$!

    pid=""
    for _ in $(seq 1 400); do
        pid="$(service_pid)"
        [[ -n "$pid" ]] && break
        for _ in $(seq 1 200000); do :; done
    done
    if [[ -z "$pid" ]]; then
        echo "localspeechrecognition did not start" >&2
        kill "$probe_pid" 2>/dev/null || true
        exit 1
    fi
    echo "attaching to localspeechrecognition pid=$pid" >&2
    echo "probe client pid=$probe_pid log=$batcher_log" >&2
fi

echo "output: $out" >&2

commands="$(mktemp -t sim-decoder-trace).lldb"
{
    echo "command script import $module"
    echo "sctrace --out $out --probe-log $probe_log --max-seconds $max_seconds $deep $lm_args --frame-stride $frame_stride --probe ''"
} > "$commands"

xcrun lldb -b -p "$pid" -s "$commands" 2>&1 | tee "${out%.jsonl}.lldb.log"
rm -f "$commands"

if [[ -n "$probe_pid" ]] && kill -0 "$probe_pid" 2>/dev/null; then
    kill "$probe_pid" 2>/dev/null || true
fi

hits="$(grep -c '"event": "hit"' "$out" || true)"
frames="$(grep -c '"event": "frame"' "$out" || true)"
echo >&2
echo "events=$hits process_emitting_frames=$frames" >&2
echo "trace: $out" >&2
echo "probe log: $batcher_log" >&2
