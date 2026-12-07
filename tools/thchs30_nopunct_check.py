#!/usr/bin/env python3
"""Control experiment: the simulator with transcriptionOptions.punctuation
DISABLED vs the local replica, on the THCHS-30 generalization sample."""
import json
import os
import subprocess
import sys

import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _paths
ROOT = _paths.project_root()
DATA = _os.path.join(_paths.data_root(), 'thchs30-sample')

ENV = {
    'DEVELOPER_DIR': '/Applications/Xcode.app/Contents/Developer',
    'HOME': _paths.home(),
    'PATH': '/usr/bin:/bin:/usr/sbin:/sbin',
    'SIMCTL_CHILD_APPLE_ASR_RESCORE': '1',
    # Same-mode comparison: the local replica must also disable the
    # neural punctuation layer.
    'SIMCTL_CHILD_APPLE_ASR_PUNCT': '0',
}

def simulator_no_punct(wav):
    out = subprocess.run(
        ['xcrun', 'simctl', 'spawn', 'booted',
         ROOT + '/bin/SpeechPunctuationOracle', wav, 'without'],
        capture_output=True, text=True, timeout=300, env=ENV)
    for line in out.stdout.splitlines():
        if line.startswith('TEXT='):
            return line[len('TEXT='):].strip()
    return '<no output>'

def local(wav):
    out = subprocess.run(
        ['xcrun', 'simctl', 'spawn', 'booted', ROOT + '/bin/AppleASR-sim',
         wav, '--mode', 'tlg', '--json', '--am', 'bnns',
         '--asset-data',
         ROOT + '/models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData',
         '--coreml-models', ROOT + '/models/CoreML-zh_CN/compiled'],
        capture_output=True, text=True, timeout=300, env=ENV)
    report = json.loads(out.stdout[out.stdout.index('{'):])
    return report.get('text', '')

def main():
    names = sorted(
        name for name in os.listdir(DATA) if name.endswith('.wav'))
    rows = []
    for name in names:
        wav = os.path.join(DATA, name)
        sim = simulator_no_punct(wav)
        loc = local(wav)
        same = sim == loc
        rows.append({'name': name, 'sim_nopunct': sim, 'local': loc,
                     'exact': same})
        print(f"{name} {'exact' if same else 'DIFF'}\n"
              f"  sim : {sim}\n  ours: {loc}", flush=True)
    with open(f'{ROOT}/eval/thchs30-nopunct.jsonl', 'w') as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=1)
    matched = sum(1 for row in rows if row['exact'])
    print(f'EXACT (punctuation disabled) {matched}/{len(rows)}')

if __name__ == '__main__':
    main()
