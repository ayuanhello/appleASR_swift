# zh_CN / en_US 离线听写 —— Swift/CoreML 复刻（macOS + iOS 模拟器）

> English / 英文版: [README.md](README.md)

Apple `EmbeddedAcousticRecognition`/Speech 离线听写（`localspeechrecognition` XPC）的
**原生 Swift 复刻**，目标是对真实识别器**按构造复刻**计算路径与输出。

> 逆向全由**动态调试**得来：lldb 附加运行中的 XPC、脚本化断点、运行时张量抓取，再用
> 本地探针逐位回放对照、按构造等价实现；全部规则/表/权重从 asset 解析。逐项证据见
> `NOTES.md`。

---

## 克隆（Git LFS）

`models/` 下的模型用 Git LFS 管理，克隆后必须拉取，否则无法运行：

```bash
git lfs install
git clone git@github.com:ayuanhello/appleASR_swift.git && cd appleASR_swift
git lfs pull   # 拉取大模型；必需
```


## ⚠️ 运行必读：认证/对齐真实模拟器必须带 `APPLE_ASR_RESCORE=1`

不带该标志时只输出**首过(last-pass)结果**，与真实模拟器**不一致**（en 等会明显不同）。
`APPLE_ASR_RESCORE=1` 是 200 门禁所用的认证路径，**必须开启**才能与真实模拟器对齐。

## 目录

```
build.sh   src/   tools/   models/   data/   bin/   NOTES.md
```
`src/` 复刻实现；`tools/` 探针与门禁脚本；`models/` 资产与编译模型；`data/` 测试音频。

## 环境

- macOS（Apple Silicon），完整 Xcode；`build.sh` 会自设 `DEVELOPER_DIR`（路径不符请改脚本）。
- iOS 26.3 模拟器（runtime `23D8133`）。`simctl` 需 `DEVELOPER_DIR` 指向完整 Xcode
  （`xcode-select` 指向 CLT 时会报找不到 simctl）。

## 构建

```bash
./build.sh      # 产出 bin/AppleASR(macOS) / bin/AppleASR-sim(模拟器) / 各探针
```

## 运行（务必带 rescore 标志）

macOS（zh 示例；en 见下）：
```bash
APPLE_ASR_RESCORE=1 ./bin/AppleASR /path.wav --mode tlg --am bnns --json \
  --asset-data models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData \
  --coreml-models models/CoreML-zh_CN/compiled
```

模拟器内认证构建（`simctl spawn` 用绝对路径；`SIMCTL_CHILD_` 前缀把变量传进目标进程）：
```bash
SIMCTL_CHILD_APPLE_ASR_RESCORE=1 xcrun simctl spawn booted "$PWD/bin/AppleASR-sim" /abs.wav \
  --mode tlg --json --am bnns \
  --asset-data models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData \
  --coreml-models models/CoreML-zh_CN/compiled
```

英文（en_US，同样须带 rescore；用 en 资产与 `--am bnns`）：
```bash
SIMCTL_CHILD_APPLE_ASR_RESCORE=1 xcrun simctl spawn booted "$PWD/bin/AppleASR-sim" /abs.wav \
  --mode tlg --json --am bnns \
  --asset-data models/EmbeddedSpeech-en_US/assistant.en_US/AssetData \
  --coreml-models models/CoreML-en_US/compiled
```

关键选项：`--mode tlg`（完整一过+重打分+重对齐+ITN+标点，门禁一致）；`--am bnns`
（认证声学后端）；`--json`（结构化结果与诊断）。其余见 `src/AppleASR.swift: parseOptions`。

## 验证（对真实模拟器 oracle）

- **zh**：`python3 tools/aishell_200_check.py`（用 `AppleASR-sim` + `APPLE_ASR_RESCORE=1`
  对 `traces/simulator-oracle-200*.json`）→ 200/200。
- **en**：独立真值用**真实 Apple Speech** 探针生成（`ios27-speech-probe/SpeechTranscribeFileAny
  <wav> en-US`，或 `bin/SimulatorOracle`），本地 `AppleASR-sim`（带 rescore）对其 → 10/10。
- 分阶段核对：`--json` 的 `phase_timing`/`tlg_candidates`/`realign_diagnostics` 配合探针
  （`FSTProbe`/`QNNLMProbe`/`MILEvaluatorProbe`/`CompareTrace` 等）逐位比较。

> ⚠️ 对照/生成 oracle 时若**不加 `APPLE_ASR_RESCORE=1`**，得到的是首过结果，**不能**作为对齐基准（这正是此前 en 误判的原因）。

## 流水线 → 代码

| 阶段 | 实现 |
|---|---|
| fbank | `KaldiFbank.swift` / `kaldi_fbank.c` / `kaldi_srfft.cc` |
| VAD / Conformer AM | `AppleASR.swift`(`encodeWithTrace`)、`BNNSAM.swift`、`MILEvaluator.swift`、`CoreMLGraphRunner.swift` |
| 一过解码（TLG lattice-biglm） | `AppleFST.swift`(`QuantizedFST`/`TLGDecoder`)、`AppleAssetConfig.swift` |
| QNN LM 打分/重打分 | `AppleQNNLM.swift`、`BNNSQNN.swift` |
| 词格确定化 | `ApplePhoneDet.swift` |
| 融合重对齐 | `AppleRealign.swift` |
| ITN / 标点 | `AppleTantor.swift`、`AppleTantorAssets.swift`、`AppleITN.swift` |
| 编排/CLI | `AppleASR.swift`（`main`/`parseOptions`） |

## 关键环境变量

- `APPLE_ASR_RESCORE=1`：**认证/对齐真实模拟器必需**（重打分+并在重打分路径选择结果）。
- `APPLE_ASR_PUNCT=0`：关闭神经标点。
- 其余约 120 个 `APPLE_ASR_*` 为诊断开关（`*_DEBUG`/`*_DUMP`/`*_TRACE`）；清单：
  `grep -rhoE "APPLE_ASR_[A-Z_]+" src/ | sort -u`。

## 资源

- 资产 `models/EmbeddedSpeech-{zh_CN,en_US}/.../AssetData/`；CoreML `models/CoreML-*/compiled/`；
  测试音频 `data/aishell1-suite200/`、`data/en-sample/`。

## 排错

| 现象 | 处理 |
|---|---|
| `unable to find utility simctl` | `DEVELOPER_DIR` 指向完整 Xcode |
| 文本与真实模拟器不一致 | **确认已带 `APPLE_ASR_RESCORE=1`** 与 `--mode tlg --am bnns` |
| `simctl spawn` 找不到二进制 | 传绝对路径 |
| SimulatorOracle `no compatible audio format` | 先 `open -a Simulator` 提供音频路由 |
| 找不到模型 | 用 `--asset-data/--coreml-models` 显式指定 |
