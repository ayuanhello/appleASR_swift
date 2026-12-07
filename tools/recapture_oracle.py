#!/usr/bin/env python3
"""Re-capture the 200-sample oracle with the CURRENT simulator default
preset (punctuation enabled) and write traces/simulator-oracle-200-punct.json."""
import json
import subprocess

ROOT = '/Users/a0000/test/1106/zh-cn-offline-asr'
ENV = {
    'DEVELOPER_DIR': '/Applications/Xcode.app/Contents/Developer',
    'HOME': '/Users/a0000',
    'PATH': '/usr/bin:/bin:/usr/sbin:/sbin',
}

records = []
for index in range(200):
    name = f'aishell_{index:04d}'
    wav = f'/Users/a0000/test/1106/data/aishell1-suite200/{name}.wav'
    out = subprocess.run(
        ['xcrun', 'simctl', 'spawn', 'booted',
         ROOT + '/../ios27-speech-probe/SpeechTranscribeFile', wav],
        capture_output=True, text=True, timeout=300, env=ENV)
    lines = [line for line in out.stdout.splitlines() if line.strip()]
    hypothesis = lines[-1].strip() if lines else '<no output>'
    records.append({'name': name, 'hypothesis': hypothesis})
    print(f'{name} {hypothesis}', flush=True)

with open(ROOT + '/traces/simulator-oracle-200-punct.json', 'w') as handle:
    json.dump({'records': records}, handle, ensure_ascii=False, indent=1)
print('captured', len(records))
