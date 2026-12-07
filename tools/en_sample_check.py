#!/usr/bin/env python3
"""EN sample check: probe oracle (SpeechTranscribeFileAny en-US) vs the
local sim decoder (bin/AppleASR-sim, §4.4 certified path), per NOTES §4.1/§9."""
import json
import os
import subprocess
import sys

import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _paths
ROOT = _paths.project_root()
SAMPLES = _os.path.join(_paths.data_root(), "en-sample")
PROBE = _os.path.join(_paths.resource("ios27-speech-probe"),
                      "SpeechTranscribeFileAny")
ASSET = f"{ROOT}/models/EmbeddedSpeech-en_US/assistant.en_US/AssetData"
COREML = f"{ROOT}/models/CoreML-en_US/compiled"
WAVS = [
    os.path.abspath(arg) if os.sep in arg or arg.startswith(".")
    else os.path.join(SAMPLES, arg)
    for arg in (sys.argv[1:] or (
        [f"en{i}.wav" for i in range(1, 10)] + ["enlong1.wav"]))
]


def oracle(wav):
    env = dict(os.environ)
    env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
    out = subprocess.run(
        ["xcrun", "simctl", "spawn", "booted", PROBE, wav, "en-US"],
        capture_output=True, text=True, env=env,
        timeout=120).stdout
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def local(wav):
    env = dict(os.environ)
    env["SIMCTL_CHILD_APPLE_ASR_RESCORE"] = "1"
    env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
    out = subprocess.run(
        ["xcrun", "simctl", "spawn", "booted", f"{ROOT}/bin/AppleASR-sim",
         wav, "--mode", "tlg", "--json", "--am", "bnns",
         "--asset-data", ASSET, "--coreml-models", COREML],
        capture_output=True, text=True, env=env, timeout=180).stdout
    try:
        return json.loads(out).get("text", "")
    except Exception:
        return f"<parse error: {out[:200]}>"


def main():
    ok = 0
    for name in WAVS:
        wav = os.path.join(SAMPLES, name)
        expected = oracle(wav)
        actual = local(wav)
        match = expected == actual
        ok += match
        flag = "OK " if match else "DIFF"
        print(f"{flag} {name}: oracle=[{expected}] local=[{actual}]")
    print(f"\n{ok}/{len(WAVS)} exact")
    return 0 if ok == len(WAVS) else 1


if __name__ == "__main__":
    sys.exit(main())
