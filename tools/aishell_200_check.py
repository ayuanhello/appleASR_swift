#!/usr/bin/env python3
"""Re-certify the local AppleASR-sim against the stored aishell1-suite200
oracles (no simulator probe needed): default preset (punctuation on) vs
simulator-oracle-200-punct.json, and both-ends punctuation off vs
simulator-oracle-200.json."""
import json
import os
import subprocess
import sys

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _paths
ROOT = _paths.project_root()
DATA = _os.path.join(_paths.data_root(), 'aishell1-suite200')
MODE = sys.argv[1] if len(sys.argv) > 1 else 'punct'
TAG = sys.argv[2] if len(sys.argv) > 2 else 'recert-' + MODE

ORACLE = {
    'punct': ROOT + '/traces/simulator-oracle-200-punct.json',
    'nopunct': ROOT + '/traces/simulator-oracle-200.json',
}[MODE]

ENV = {
    'DEVELOPER_DIR': '/Applications/Xcode.app/Contents/Developer',
    'HOME': _paths.home(),
    'PATH': '/usr/bin:/bin:/usr/sbin:/sbin',
    'SIMCTL_CHILD_APPLE_ASR_RESCORE': '1',
}
if MODE == 'nopunct':
    ENV['SIMCTL_CHILD_APPLE_ASR_PUNCT'] = '0'

with open(ORACLE) as handle:
    records = json.load(handle)['records']

rows = []
matched = 0
for record in records:
    name = record['name']
    wav = os.path.join(DATA, name + '.wav')
    out = subprocess.run(
        ['xcrun', 'simctl', 'spawn', 'booted', ROOT + '/bin/AppleASR-sim',
         wav, '--mode', 'tlg', '--json', '--am', 'bnns',
         '--asset-data',
         ROOT + '/models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData',
         '--coreml-models', ROOT + '/models/CoreML-zh_CN/compiled'],
        capture_output=True, text=True, timeout=300, env=ENV)
    try:
        report = json.loads(out.stdout[out.stdout.index('{'):])
        text = report.get('text', '')
    except Exception as error:
        text = f'<error {error}: {out.stdout[:80]} {out.stderr[:80]}>'
    same = text == record['hypothesis']
    matched += same
    rows.append({'name': name, 'sim': record['hypothesis'], 'local': text,
                 'exact': same})
    if not same:
        print(f"{name} DIFF\n  sim : {record['hypothesis']}\n"
              f"  ours: {text}", flush=True)

os.makedirs(f'{ROOT}/eval', exist_ok=True)
with open(f'{ROOT}/eval/{TAG}.jsonl', 'w') as handle:
    json.dump(rows, handle, ensure_ascii=False, indent=1)
print(f'EXACT {matched}/{len(rows)} ({MODE})')
