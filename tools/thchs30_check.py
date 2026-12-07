#!/usr/bin/env python3
"""Generalization check on NEW audio (THCHS-30 sample, disjoint from the
aishell1-suite200 gate set): run the simulator probe (oracle) and the
local AppleASR-sim on each wav and compare the texts exactly."""
import json
import os
import subprocess
import sys

import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _paths
ROOT = _paths.project_root()
DATA = (sys.argv[2] if len(sys.argv) > 2
        else _os.path.join(_paths.data_root(), 'thchs30-sample'))
TAG = sys.argv[1] if len(sys.argv) > 1 else 'thchs30'

ENV = {
    'DEVELOPER_DIR': '/Applications/Xcode.app/Contents/Developer',
    'HOME': _paths.home(),
    'PATH': '/usr/bin:/bin:/usr/sbin:/sbin',
    'SIMCTL_CHILD_APPLE_ASR_RESCORE': '1',
}

def simulator(wav):
    out = subprocess.run(
        ['xcrun', 'simctl', 'spawn', 'booted',
         ROOT + '/../ios27-speech-probe/SpeechTranscribeFile', wav],
        capture_output=True, text=True, timeout=300, env=ENV)
    lines = [line for line in out.stdout.splitlines() if line.strip()]
    return lines[-1].strip() if lines else '<no output>'

def local(wav):
    out = subprocess.run(
        ['xcrun', 'simctl', 'spawn', 'booted', ROOT + '/bin/AppleASR-sim',
         wav, '--mode', 'tlg', '--json', '--am', 'bnns',
         '--asset-data',
         ROOT + '/models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData',
         '--coreml-models', ROOT + '/models/CoreML-zh_CN/compiled'],
        capture_output=True, text=True, timeout=300, env=ENV)
    try:
        report = json.loads(out.stdout[out.stdout.index('{'):])
        return report.get('text', '')
    except Exception as error:
        return f'<error {error}: {out.stdout[:80]} {out.stderr[:80]}>'

def main():
    names = sorted(
        name for name in os.listdir(DATA) if name.endswith('.wav'))
    rows = []
    for name in names:
        wav = os.path.join(DATA, name)
        sim = simulator(wav)
        loc = local(wav)
        same = sim == loc
        rows.append({'name': name, 'sim': sim, 'local': loc,
                     'exact': same})
        print(f"{name} {'exact' if same else 'DIFF'}\n"
              f"  sim : {sim}\n  ours: {loc}", flush=True)
    os.makedirs(f'{ROOT}/eval', exist_ok=True)
    with open(f'{ROOT}/eval/{TAG}.jsonl', 'w') as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=1)
    matched = sum(1 for row in rows if row['exact'])
    print(f'EXACT {matched}/{len(rows)}')

if __name__ == '__main__':
    main()
