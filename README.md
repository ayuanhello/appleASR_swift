# Apple 离线听写 —— Swift/CoreML 复刻（zh_CN / en_US；macOS / iOS）

本目录是 Apple 离线听写管线（zh_CN `com.apple.siri.asr.assistant.zh_CN` /
en_US `assistant.en_US`；MobileAsset `EmbeddedAcousticRecognition` /
Speech.framework 的 `localspeechrecognition`
XPC 服务）的 **原生 Swift 复刻**。目标是：在 macOS 上以 Swift + CoreML/BNNS
**按构造复现** Apple 端离线识别器的计算路径与输出，而非仅对齐最终文本。

> 逆向过程与逐项证据记录在 `NOTES.md`（100KB，按时间累积）。本 README 只做
> 「说明」：结构、构建、运行、流水线阶段与代码的对应、验证与排错。
> **本 port 的实现与结论均来自对运行中真实识别器的动态调试**（见 §0）。

## 仓库与获取（Git LFS）

本仓库自包含：代码在 `src/`、`tools/`，模型资源在 `models/`（zh_CN 与 en_US），测试音频在
`data/`，oracle 轨迹在 `traces/`，根目录脚本直接使用这些相对路径。`models/` 下的模型
文件**使用 Git LFS 管理**（规则见 `.gitattributes`），克隆时必须拉取 LFS 对象：

```bash
git lfs install                    # 一次性的本机安装
git clone <repo-url> swift-zh-asr
cd swift-zh-asr
git lfs pull                       # 拉取模型（否则只有指针文件，无法运行）
./build.sh                         # 编译
```

> 未安装 git-lfs 时，克隆只会得到指向 LFS 对象的文本指针，模型不可用。

## 0. 成果来源：动态调试（方法论）

本 port 的每一处行为结论、每一张表/权重/常量，都是对**运行中的真实识别器**做
**动态调试与运行时抓取**得到的成果——不是对二进制做静态推断，也不是靠试错调参：

- **目标进程**：系统中运行的 `localspeechrecognition` XPC（Speech.framework），其内部
  加载 `EmbeddedAcousticRecognition`（Kaldi/Quasar）、Espresso、CoreML。活跃解码器为
  `kaldi::quasar::OnlineLatticeBiglmFasterDecoder` +
  `LatticeBiglmFasterTraceBackDecoder`；活跃配置为 mini.json 的
  `8000|16000 :: Dictation :: * :: * :: *` → `lattice-biglm-lme-faster`
  （beam 16 / lattice-beam 5 / beam-delta 0.5 / max-active 1000 / min-active-v2 50 /
  prune-interval 10 …）。
- **lldb 附加 + 脚本化断点**：`tools/sim_decoder_trace.sh` 配合
  `SimulatorDecoderTrace.py`，在 Kaldi/Quasar 符号处按脚本下断点、读取实参与返回
  （例如 LM `GetArc` 的输入上下文与返回弧：`--lm-only --getarc-limit N`）。无 dSYM
  时也能解析反混淆的 C++ 符号。
- **运行时状态/内存探针**：通过运行时内存探针确认解码器真实配置；用
  `CutoffTrace.py`/`GapTrace.py`/`RescoreTrace.py`/`RealignTrace*.py`/
  `FirstPassDump.py`/`NePopTrace.py`/`HeadsTrace.py`/`PipeTrace.py`/
  `ClComposeTrace.py` 等抓取各阶段的内部张量、前向链、闭包展开、重打分与重对齐输入。
- **分阶段探针回放对照**：把抓到的中间量喂给本地探针（`AMProbe`/`FbankProbe`/
  `FSTArcProbe`/`ArcLabelScan`/`QNNScoreCheck`/`MILEvaluatorProbe`/`RealignTrace*`/
  `CompareTrace` 等），逐位比对以定位**首个偏离点**，再回代码修正——即用运行时真相
  驱动开发，而非猜测。
- **oracle 生成**：`tools/SimulatorOracle.swift` 直接调用 Apple 的
  `SpeechAnalyzer`/`DictationTranscriber`（真实 Apple Speech 栈）生成参考轨迹
  （`traces/simulator-oracle-200*.json`），作为端到端门禁。
- **以抓取为准、按构造等价**：每个阶段都以「运行时抓取到的真实量」为唯一裁判，用
  「按构造位级等价」的实现替代「拟合/猜测」；全部规则/表/权重从 asset 解析，代码只
  做忠实解码。

> 一句话：**成果是动态调试得来的**——先在运行中抓到「真相」，再用探针回放验证实现与其
> 逐位一致，最后用 200 条 oracle 门禁兜底。`NOTES.md` 即逐项调试记录。

---

## 1. 目录结构

```
swift-zh-asr/
├── build.sh            # 构建脚本：编译 AppleASR / AppleASR-sim 及各探针
├── src/                # Swift/C 源码（复刻实现本体，见 §6 模块表）
├── tools/              # Swift 探针 + Python 校验/抓取脚本（见 §5.4）
├── models/             # 模型与资源（zh_CN + en_US，Git LFS 管理，见 §8）
│   ├── EmbeddedSpeech-zh_CN/   # zh_CN MobileAsset（graph/*.fst、AM、itn2 等）
│   ├── CoreML-zh_CN/           # zh_CN 编译 CoreML（AM/VAD/QNNLM 等）
│   ├── EmbeddedSpeech-en_US/   # en_US MobileAsset（AM BNNS 图、G2P 等）
│   └── CoreML-en_US/           # en_US 编译 CoreML（apple-vad 等）
├── data/               # 测试音频：aishell1-suite200（zh）+ en-sample（en）
├── traces/             # 仅含 200 套件 oracle（simulator-oracle-200*.json）
├── bin/                # 构建产物（运行 ./build.sh 生成；已 gitignore）
├── README.md           # 本说明
├── NOTES.md            # 逆向/动态调试日志与决策记录
├── .gitattributes      # Git LFS 规则（models/）
└── .gitignore          # 忽略构建产物与系统杂项
```

> 与逆向开发树相比，此包已剔除体量巨大的 `traces/`（原始 28G 抓取，仅保留 oracle
> 两个 json）以及 `eval/`、`golden/` 等中间产物；只保留运行/验证所需内容。

## 2. 环境与依赖

- macOS（Apple Silicon），完整 **Xcode**（本机 `/Applications/Xcode.app`）。
  构建脚本会自行 `export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`；
  若你的 Xcode 不在该路径，请改 `build.sh` 顶部的 `xcode_developer` 变量。
- iOS 侧目标为 iOS 26.3（runtime `23D8133`），需对应 iOS 运行环境已安装。
- 模型/资源已随仓库提供（`models/`，Git LFS 管理）；克隆时用 `git lfs pull` 拉取，见开头「仓库与获取」。
- 无需第三方 Swift Package（纯 `swiftc` 直编）。

> 注意：若 `xcode-select -p` 指向 `/Library/Developer/CommandLineTools`，
> `xcrun simctl` 会报 "unable to find utility simctl"。本目录所有 `simctl` 命令都需要
> `DEVELOPER_DIR` 指向完整 Xcode（见 §5.2）。

## 3. 构建

```bash
cd zh-cn-offline-asr
./build.sh
```

`build.sh` 会编译以下产物到 `bin/`（每个 swiftc 调用的源文件组即其依赖）：

| 产物 | 用途 | 关键源 |
|---|---|---|
| `AppleASR` | **macOS 原生识别器**（CoreML 声学后端），主工具 | `src/*.swift`, `kaldi_fbank.*` |
| `AppleASR-sim` | **iOS target 构建**，200 门禁使用（`--am bnns`） | 同 AppleASR，target `arm64-apple-ios26.2-simulator` |
| `SimulatorOracle` | 调用**真实 Apple Speech** 生成 oracle | `tools/SimulatorOracle.swift` |
| `FSTProbe`/`FSTClosureProbe` | FST 解析/闭包探针 | `AppleFST` + `tools/FST*Probe.swift` |
| `QNNLMProbe`/`BNNSQNNProbe` | QNN LM 打分/上下文探针 | `AppleQNNLM`/`BNNSQNN` |
| `TLGSymbolProbe`/`MILEvaluatorProbe`/`ArcDump`/`CompareTrace` 等 | 各阶段逐位对照探针 | 见 `build.sh` |
| `CoreMLProbe`/`PunctuationProbe`/`PunctuationDump`/`SpeechPunctuationOracle` | CoreML/标点模型探针 | 对应 `tools/` 源码 |

## 4. 运行：macOS 原生 AppleASR

默认 `--asset-data`/`--coreml-models` 解析为「二进制所在目录的上一级的 `models/`」，
即本目录下 `models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData` 与
`models/CoreML-zh_CN/compiled`。下面用显式参数，便于自定义。

```bash
ASSET="$PWD/models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData"
CML="$PWD/models/CoreML-zh_CN/compiled"

# 完整 lattice-biglm + 重打分 + 重对齐 + ITN + 标点（对齐配置）
./bin/AppleASR /path/to.wav --mode tlg --json \
  --asset-data "$ASSET" --coreml-models "$CML"

# 指定声学后端（coreml | bnns），默认 coreml
./bin/AppleASR /path/to.wav --mode tlg --am bnns \
  --asset-data "$ASSET" --coreml-models "$CML"
```

常用选项（完整见 `src/AppleASR.swift` 的 `parseOptions`）：

- `--mode ctc|tlg|quality`：`ctc` 为纯 CTC top‑K 文本（默认，快速）；`tlg`/`quality`
  为完整一过 lattice-biglm 解码 + 后续阶段（`--mode tlg` 与 200 门禁一致）。
- `--am coreml|bnns`：声学后端选择，写 `amBackend`。
- `--json`：输出结构化结果（含 `phase_timing`、`tlg_candidates`、`realign_diagnostics`、
  `decoder_config`、`lm_diagnostics` 等，用于逐项对照）。
- `--trace-output / --tlg-trace / --features-output / --ids-output`：导出 fbank、
  logits、逐帧候选、FST/LM trace 等中间量。
- 其它：`--beam/--lattice-beam/--lm-weight/--top-k/--max-active/--candidates/
  --max-frames/--compute-units/--compiled-models/--trailing-silence/
  --record-cap-multiplier/--phone-det-check/--phone-det-dump`。

### 运行英文（en_US）

英文走 **BNNS 声学后端**（en_US 的 CoreML 目录仅含 `apple-vad`，声学模型用资产内的
BNNS 图；macOS 默认的 `--am coreml` 会因缺少 `apple-encoder.mlpackage` 而报错）。指定
en_US 的资产/编译目录即可：

```bash
./bin/AppleASR data/en-sample/en1.wav --mode tlg --am bnns --json \
  --asset-data models/EmbeddedSpeech-en_US/assistant.en_US/AssetData \
  --coreml-models models/CoreML-en_US/compiled
# => The quick brown fox jumps over the lazy dog
```

## 5. 运行：iOS 目标构建 / oracle / 200 门禁

以下命令都需要 `DEVELOPER_DIR`，并需先启动/boot 一台 iOS 设备（`simctl`）。

### 5.1 启动 iOS 运行环境
```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun simctl list devices available            # 选择一台 iPhone 17 Pro(iOS 26.3)
xcrun simctl boot <UDID>
xcrun simctl bootstatus <UDID> -b              # 等待 boot 完成
```

### 5.2 iOS 目标构建（AppleASR-sim）
`simctl spawn` 要求使用**绝对路径**：
```bash
ASR="$PWD"
xcrun simctl spawn booted "$ASR/bin/AppleASR-sim" /abs/path.wav \
  --mode tlg --json --am bnns \
  --asset-data "$ASR/models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData" \
  --coreml-models "$ASR/models/CoreML-zh_CN/compiled"
```
（该二进制直接读 wav，不需要音频路由，headless 也可运行。）

### 5.3 真实 Apple Speech oracle（SimulatorOracle）
`SimulatorOracle` 走 Apple 的 `SpeechAnalyzer`/`DictationTranscriber`，**需要音频路由**：
须先 `open -a Simulator` 打开 Simulator.app，否则
`SpeechAnalyzer.bestAvailableAudioFormat` 返回 nil（`Fatal error: no compatible audio format`）。

输入是一个**目录**，需含 `<name>.wav` 与 `reference.tsv`（首行为表头
`utt\twav\tspk\ttext`，`references()` 会 `dropFirst()` 跳过表头）：
```bash
D=/tmp/oracle_xxx; mkdir -p "$D"
cp /abs/aishell_0012.wav "$D/"
{ echo -e "utt\twav\tspk\ttext"; printf 'aishell_0012\taishell_0012.wav\tsuite\t<参考文本>\n'; } > "$D/reference.tsv"
open -a Simulator
xcrun simctl spawn booted "$PWD/bin/SimulatorOracle" "$D" --output "$D/out.json"
# 结果在 out.json 的 records[].hypothesis
```

### 5.4 200 套件门禁与检查脚本
- `python3 tools/aishell_200_check.py`：用 `AppleASR-sim`（`--mode tlg --json --am bnns`）
  跑 200 条，与 `traces/simulator-oracle-200-punct.json` / `-200.json` 对照，
  结果写 `eval/*.jsonl`。这是「本地 Swift 复刻 vs 参考 oracle」的认证门禁。
- 其它检查：`stage_gate.py`、`thchs30_check.py`、`en_sample_check.py`、`gap5_check.py`、
  `gap6_check.py`、`realign_check.py`、`rawlat_check.py`、`lmwindow_check.py`、
  `QNNScoreCheck.swift` 等（用于分阶段逐位核对）。
- 抓取/对照工具：`CutoffTrace.py`、`GapTrace.py`、`RescoreTrace.py`、`RealignTrace*.py`、
  `FirstPassDump.py`、`compare*` 系列等（配合 `sim_decoder_trace.sh` + lldb 抓运行时内部状态）。

## 6. 识别流水线与代码映射

一次「完整模式」识别的阶段与 `src/` 中的实现（阶段顺序即运行时顺序）：

| # | 阶段 | 关键实现 | 说明 |
|---|---|---|---|
| 1 | WAV/PCM 读入 | `AppleASR.swift: readPCM` | 解析 wav → int16 PCM |
| 2 | fbank 前端 | `KaldiFbank.swift`、`kaldi_fbank.c`、`kaldi_srfft.cc` | Kaldi 风格 80 维 fbank（含 srfft） |
| 3 | VAD | `AppleASR.swift`（`encodeWithTrace` 内 `apple-vad` CoreML） | 分段/静音检测 |
| 4 | Conformer AM | `BNNSAM.swift`(`BNNSAcousticModel`)、`MILEvaluator.swift`(`MILProgram`/`MILEngine`)、`CoreMLGraphRunner.swift` | CoreML/BNNS/MIL 执行声学模型 |
| 5 | 一过解码（CTC / TLG lattice-biglm） | `AppleFST.swift`(`QuantizedFST`/`TLGDecoder`/`TransitionAcousticMap`/`LexicalWordResolver`)、`AppleAssetConfig.swift`(`AppleDecoderConfig`) | Kaldi/Quasar 解码器忠实复刻 |
| 6 | QNN LM 打分 / 重打分 | `AppleQNNLM.swift`(`AppleQNNLM`/`AppleWordMap`)、`BNNSQNN.swift`(`BNNSQNN`) | 神经 LM 上下文/打分 |
| 7 | 词格确定化（phone det） | `ApplePhoneDet.swift`(`PDFst`/`PDTask`…) | 移植自 `tools/phone_det.py`（`DeterminizeLatticePhonePruned`） |
| 8 | 融合重对齐 | `AppleRealign.swift`(`AppleFusionRealigner`/`AppleLexicon`/`KaldiFusionTransitionModel`) | 以发音/转移模型重打路径分 |
| 9 | ITN（逆文本规整） | `AppleITN.swift`(`applyITN` 文本启发) + `AppleTantor.swift`(`TantorITN`/`TantorClassifier`…) + `AppleTantorAssets.swift`(asset 解析) | 运行时以 token 驱动、用 asset nnet/FST；文本启发仅旧模式回退 |
| 10 | 标点 | `AppleTantor.swift`(`TantorPunctuator`) | 在 pre‑ITN token 上预测、附到 post‑ITN 末尾 |
| 11 | 组装 / 后处理 | `TantorITN.assemble` + `postITNHammers`(偏移改写 FST) | 全角化等 |
| 12 | 编排 / CLI | `AppleASR.swift`（`main`、`parseOptions`、并行初始化） | 各阶段调度、计时、trace 输出 |

> 运行时的最终文本取自解码器最优路径；重对齐器只计算对齐代价，不改写词序列
> （见 `AppleASR.swift` 中 realign 段注释）。

## 7. 关键配置与环境变量

- 解码器配置来自 asset（`AppleDecoderConfig.dictation`），非写死：beam=16、
  lattice-beam=5、beam-delta=0.5、max-active=1000、min-active-v2=50、
  prune-interval=10、lm-weight、context-size 等（见 `--json` 的 `decoder_config`）。
- 功能型环境变量（少量，影响行为）：
  - `APPLE_ASR_PUNCT=0`：关闭神经标点层。
  - `APPLE_ASR_SERIAL_INIT=1`：串行初始化（A/B 对照；默认并行）。
  - `APPLE_ASR_BIGG_FILES=stage`：选择 big‑G 车道集合。
  - `APPLE_ASR_VAD_DUMP`：把 VAD 分帧 dump 到 stderr。
- 其余约 120 个 `APPLE_ASR_*` 均为**诊断开关**，命名以 `*_DEBUG`/`*_DUMP`/`*_TRACE`/
  `*_ORACLE` 结尾，用于把某阶段的中间量与抓取轨迹对照；生产运行无需设置。
  完整清单：`grep -rhoE "APPLE_ASR_[A-Z_]+" src/ | sort -u`。

## 8. 模型 / 资源 / 数据位置

以下路径均在本仓库内、随 `./build.sh` 与运行命令的相对路径直接生效（`tools/_paths.py`
按包根解析）。`models/` 由 **Git LFS** 管理，克隆后需 `git lfs pull`。

- 资产（zh_CN）：`models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData/`
  （含 `graph/production/*.fst`、`AM-Conformer/`、itn2/tantor、punctuation 资源等）。
- 资产（en_US）：`models/EmbeddedSpeech-en_US/assistant.en_US/AssetData/`
  （含 AM BNNS 图、`G2P/`、`TP/` 等）。
- CoreML 编译模型：`models/CoreML-zh_CN/compiled/`（`AM-Conformer.mlmodelc`、
  `apple-vad`、`apple-context-encoder` 等）与 `models/CoreML-en_US/compiled/`（`apple-vad`）。
- 测试音频：`data/aishell1-suite200/`（zh，200 条 wav + `reference.tsv`）、
  `data/en-sample/`（en，`en1`…`enlong1`）。
- oracle 轨迹：`traces/simulator-oracle-200-punct.json`、`traces/simulator-oracle-200.json`
  （供 `tools/aishell_200_check.py` 门禁使用）。

> 说明：本包同时包含 **zh_CN** 与 **en_US** 资源。英语须用 `--am bnns`（en_US 的 CoreML
> 目录仅含 `apple-vad`，声学模型用资产内 BNNS 图），见 §4「运行英文」。`tools/en_sample_check.py`
> 的 oracle 对比另依赖外部探针 `ios27-speech-probe`（可选；本地英文识别本身不依赖它）。
>
> 资产来源：Apple MobileAsset `com.apple.siri.asr.assistant.zh_CN`
> （版本 `3100.4000.68.13.301455,0`）与 `assistant.en_US`，从 iOS 26.3 运行环境中提取，仅用于本复刻。

## 9. 动态调试驱动的对齐与验证方法

本节把 §0 的动态调试流程落成可执行的门禁步骤。

1. **文本对齐**：用 `tools/aishell_200_check.py` 以 `AppleASR-sim --am bnns` 跑 200 条，
   与 oracle 逐条比 `hypothesis`，产物在 `eval/*.jsonl`。
2. **阶段对齐**：用 `--json` 的 `phase_timing`/`tlg_candidates`/`realign_diagnostics`
   与探针（`FSTProbe`/`QNNLMProbe`/`MILEvaluatorProbe`/`CompareTrace`）逐位比较中间量。
3. **运行时内部抓取**：`tools/sim_decoder_trace.sh` + `SimulatorDecoderTrace.py`
   （lldb checkpoint），或 `SimulatorOracle` 生成干净参考。
4. **golden 回归**：`golden/` 下保存特征/logits 基线用于快速回归。

## 10. 已知差异与注意事项

- **声学后端敏感性**：`--am coreml`（macOS 默认）与 `--am bnns`（iOS 目标/门禁用）
  在极少数难样本上可能给出不同最终文本（例如 `aishell_0012` 这类同音混淆句，
  CoreML 构建与参考 oracle 一致，而 `--am bnns` 构建可能不同）。此类分歧应以
  oracle 轨迹为准，并用 §9 的探针定位到具体阶段。
- SimulatorOracle 需音频路由（`open -a Simulator`）；`AppleASR-sim` 不需要。
- 默认参数与对齐参数不同：不加 `--mode tlg` 时走 `ctc` 快速路径，文本会不同；
  与门禁/参考 oracle 对照时务必带 `--mode tlg --am bnns`。

## 11. 排错

| 现象 | 原因/处理 |
|---|---|
| `xcrun: unable to find utility simctl` | `xcode-select` 指向 CLT；设 `DEVELOPER_DIR` 指向完整 Xcode |
| SimulatorOracle `no compatible audio format` | 未打开 Simulator.app（无音频路由）；先 `open -a Simulator` |
| `simctl spawn` 找不到二进制 | 用绝对路径传二进制 |
| Oracle 处理了 0 条 | `reference.tsv` 缺表头（解析会 `dropFirst`）；补上 `utt\twav\tspk\ttext` 表头行 |
| 文本与 oracle 不一致 | 确认 `--mode tlg --am bnns`；再按 §9 逐阶段定位（可能是后端数值差异） |
| 找不到模型 | 默认 `models/` 相对二进制位置解析；可用 `--asset-data/--coreml-models` 显式指定 |
