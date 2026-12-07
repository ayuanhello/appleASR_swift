#!/bin/bash
# Capture RecurrentNeuralDeterministicFst's object header (the OOV bias
# lives at [this+0x20]) from the simulator's localspeechrecognition service.
#
#   bash tools/sim_rnn_bias_probe.sh <tag> <wav> [locale] [seconds]
#
# locale defaults to zh-CN (SpeechTranscribeFile); any other value selects
# SpeechTranscribeFileAny with that locale.  Output: traces/rnnbias-<tag>.jsonl
set -euo pipefail

package_root="$(cd "$(dirname "$0")/.." && pwd)"
developer="/Applications/Xcode.app/Contents/Developer"
export DEVELOPER_DIR="$developer"
simctl="$developer/usr/bin/simctl"
single_any="$package_root/../ios27-speech-probe/SpeechTranscribeFileAny"
single="$package_root/../ios27-speech-probe/SpeechTranscribeFile"
module="$package_root/tools/RnnBiasProbe.py"

tag="${1:?tag}"
wav="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
locale="${3:-zh-CN}"
max_seconds="${4:-25}"
out="$package_root/traces/rnnbias-$tag.jsonl"
probe_log="${out%.jsonl}-probe.log"
mkdir -p "$(dirname "$out")"
: > "$out"
: > "$probe_log"

if [[ "$locale" == "zh-CN" ]]; then
    probe="$simctl spawn booted $single $wav"
else
    probe="$simctl spawn booted $single_any $wav $locale"
fi

service_pid() {
    pgrep -f 'localspeechrecognition' | sort -n | head -1 || true
}

pkill -f 'rnn-bias-probe' 2>/dev/null || true
pkill -f 'localspeechrecognition' 2>/dev/null || true
for _ in $(seq 1 3000000); do
    pgrep -f 'localspeechrecognition' >/dev/null || break
    :
done

echo "starting probe: $probe" >&2
probe_log_file="/tmp/rnn-bias-$tag-probe-client.log"
$probe > "$probe_log_file" 2>&1 &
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

commands="$(mktemp -t rnn-bias-probe).lldb"
{
    echo "command script import $module"
    echo "rnnbias --out $out --max-seconds $max_seconds"
} > "$commands"

xcrun lldb -b -p "$pid" -s "$commands" 2>&1 | tee "$probe_log"
rm -f "$commands"

if [[ -n "$probe_pid" ]] && kill -0 "$probe_pid" 2>/dev/null; then
    kill "$probe_pid" 2>/dev/null || true
fi
echo "trace: $out  probe client log: $probe_log_file" >&2
grep -h '^TRANSCRIPT\|^text' "$probe_log_file" 2>/dev/null || true
