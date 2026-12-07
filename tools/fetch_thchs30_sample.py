#!/usr/bin/env python3
"""Stream the THCHS-30 tarball (OpenSLR 18) and extract a small sample
of NEW utterances (wav + reference trn) without downloading the whole
1.34 GB archive.  Reads the tar stream from stdin (curl pipes it in;
urllib's TLS handshake fails on this host):

  curl -s https://www.openslr.org/resources/18/data_thchs30.tgz | \
      python3 fetch_thchs30_sample.py [count]
"""
import os
import sys
import tarfile

OUT = (sys.argv[3] if len(sys.argv) > 3
       else '/Users/a0000/test/1106/data/thchs30-sample')
COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 15
SKIP = int(sys.argv[2]) if len(sys.argv) > 2 else 0

os.makedirs(OUT, exist_ok=True)
wavs = {}
trns = {}
downloaded = 0
skipped = 0
skipped_stems = set()
try:
    stream = tarfile.open(fileobj=sys.stdin.buffer, mode='r|gz')
    for member in stream:
        name = member.name
        base = os.path.basename(name)
        if name.endswith('.wav'):
            stem = base[:-4]
            if stem in wavs or len(wavs) >= COUNT:
                continue
            if skipped < SKIP:
                skipped += 1
                skipped_stems.add(stem)
                continue
            data = stream.extractfile(member).read()
            with open(os.path.join(OUT, base), 'wb') as handle:
                handle.write(data)
            wavs[stem] = base
            downloaded += len(data)
        elif name.endswith('.trn'):
            stem = base[:-4]
            if stem in skipped_stems:
                continue
            if stem not in trns:
                text = stream.extractfile(member).read().decode(
                    'utf-8', 'replace')
                trns[stem] = ' '.join(text.split())
        if len(wavs) >= COUNT and all(s in trns for s in wavs):
            break
    stream.close()
except Exception as error:
    print(f'# stream ended early: {error}', file=sys.stderr)
print(f'extracted {len(wavs)} wavs ({downloaded/1e6:.1f} MB), '
      f'{len(trns)} trns')
for stem in sorted(wavs):
    print(f'{stem}\t{trns.get(stem, "?")}')
