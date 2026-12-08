# zh_CN / en_US Offline Dictation — Swift/CoreML Port (macOS + iOS Simulator)

> 中文版 / Chinese: [README.zh.md](README.zh.md)

Native Swift reproduction of Apple's offline dictation (`EmbeddedAcousticRecognition` /
Speech, the `localspeechrecognition` XPC service), targeting a **by-construction
reproduction** of the real recognizer's computation path and output.

> Everything was reverse-engineered via **dynamic debugging** (lldb attach to the running
> XPC, scripted breakpoints, runtime tensor capture), with local probes replaying the
> captured intermediates for bit-level comparison and by-construction equivalent
> implementations; all rules/tables/weights are parsed from the asset. Per-item evidence
> is in `NOTES.md`.

---

## Clone (Git LFS)

Models under `models/` are tracked with Git LFS — clone and pull them or nothing runs:

```bash
git lfs install
git clone git@github.com:ayuanhello/appleASR_swift.git && cd appleASR_swift
git lfs pull   # fetch the (large) models; required
```


## ⚠️ REQUIRED: use `APPLE_ASR_RESCORE=1` for certified / simulator-aligned runs

Without it only the **first-pass (last-pass) output** is produced and it does **not** match
the real simulator (en differs noticeably). `APPLE_ASR_RESCORE=1` is the certified path the
200-sample gate uses and **must** be enabled for alignment.

## Layout

```
build.sh  src/  tools/  models/  data/  bin/  NOTES.md
```
`src/` reimplementation; `tools/` probes and gate scripts; `models/` assets and compiled
models; `data/` test audio.

## Environment

- macOS (Apple Silicon), full Xcode; `build.sh` sets `DEVELOPER_DIR` (edit it if your Xcode
  path differs).
- iOS 26.3 simulator (runtime `23D8133`). `simctl` needs `DEVELOPER_DIR` pointing at a full
  Xcode (a CLT `xcode-select` makes simctl unavailable).

## Build

```bash
./build.sh   # builds bin/AppleASR (macOS), bin/AppleASR-sim (simulator), and probes
```

## Run (always with the rescore flag)

macOS (zh example; en below):
```bash
APPLE_ASR_RESCORE=1 ./bin/AppleASR /path.wav --mode tlg --am bnns --json \
  --asset-data models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData \
  --coreml-models models/CoreML-zh_CN/compiled
```

In-simulator certified build (`simctl spawn` requires absolute paths; `SIMCTL_CHILD_` passes
env into the target process):
```bash
SIMCTL_CHILD_APPLE_ASR_RESCORE=1 xcrun simctl spawn booted "$PWD/bin/AppleASR-sim" /abs.wav \
  --mode tlg --json --am bnns \
  --asset-data models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData \
  --coreml-models models/CoreML-zh_CN/compiled
```

English (en_US; rescore required; en assets + `--am bnns`):
```bash
SIMCTL_CHILD_APPLE_ASR_RESCORE=1 xcrun simctl spawn booted "$PWD/bin/AppleASR-sim" /abs.wav \
  --mode tlg --json --am bnns \
  --asset-data models/EmbeddedSpeech-en_US/assistant.en_US/AssetData \
  --coreml-models models/CoreML-en_US/compiled
```

Key options: `--mode tlg` (full pass + rescore + realign + ITN + punctuation; matches the
gate); `--am bnns` (certified acoustic backend); `--json` (structured result/diagnostics).
Others: `src/AppleASR.swift: parseOptions`.

## Validation (against the real simulator oracle)

- **zh**: `python3 tools/aishell_200_check.py` (`AppleASR-sim` + `APPLE_ASR_RESCORE=1` vs
  `traces/simulator-oracle-200*.json`) → 200/200.
- **en**: independent truth from the real Apple Speech probe
  (`ios27-speech-probe/SpeechTranscribeFileAny <wav> en-US`, or `bin/SimulatorOracle`); the
  local `AppleASR-sim` (with rescore) matches it → 10/10.
- Per-stage: `--json` `phase_timing`/`tlg_candidates`/`realign_diagnostics` plus probes
  (`FSTProbe`/`QNNLMProbe`/`MILEvaluatorProbe`/`CompareTrace` …) for bitwise comparison.

> ⚠️ When generating/comparing an oracle **without** `APPLE_ASR_RESCORE=1` you get the
> first-pass output — do **not** use it as the alignment baseline (this caused an earlier
> en misjudgement).

## Pipeline → code

| Stage | Implementation |
|---|---|
| fbank | `KaldiFbank.swift` / `kaldi_fbank.c` / `kaldi_srfft.cc` |
| VAD / Conformer AM | `AppleASR.swift`(`encodeWithTrace`), `BNNSAM.swift`, `MILEvaluator.swift`, `CoreMLGraphRunner.swift` |
| First-pass decode (TLG lattice-biglm) | `AppleFST.swift`(`QuantizedFST`/`TLGDecoder`), `AppleAssetConfig.swift` |
| QNN LM scoring / rescoring | `AppleQNNLM.swift`, `BNNSQNN.swift` |
| Word-lattice determinize | `ApplePhoneDet.swift` |
| Fusion realign | `AppleRealign.swift` |
| ITN / punctuation | `AppleTantor.swift`, `AppleTantorAssets.swift`, `AppleITN.swift` |
| Orchestration / CLI | `AppleASR.swift` (`main`/`parseOptions`) |

## Key environment variables

- `APPLE_ASR_RESCORE=1`: **required for certified / simulator-aligned output** (rescore + path
  selection through the rescore path).
- `APPLE_ASR_PUNCT=0`: disable the neural punctuation layer.
- The other ~120 `APPLE_ASR_*` vars are diagnostic switches (`*_DEBUG`/`*_DUMP`/`*_TRACE`);
  list with `grep -rhoE "APPLE_ASR_[A-Z_]+" src/ | sort -u`.

## Resources

- Assets `models/EmbeddedSpeech-{zh_CN,en_US}/.../AssetData/`; CoreML `models/CoreML-*/compiled/`;
  test audio `data/aishell1-suite200/`, `data/en-sample/`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `unable to find utility simctl` | point `DEVELOPER_DIR` at a full Xcode |
| Output differs from the real simulator | ensure `APPLE_ASR_RESCORE=1` and `--mode tlg --am bnns` |
| `simctl spawn` can't find the binary | pass an absolute path |
| SimulatorOracle `no compatible audio format` | `open -a Simulator` first (audio route) |
| Model not found | pass `--asset-data`/`--coreml-models` explicitly |
