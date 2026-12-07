# zh-cn-offline-asr 项目笔记（唯一权威文档 · 2026-11-24 版）

本文档是项目当前的**唯一权威认知**：项目背景、环境、可用的分析工具
及其用法、运行时算法结构（全部经捕获验证）、当前进展与下一步。
原则：**不猜、不调参**；每条结论必须有模拟器捕获（lldb trace）或资产
文件读取作证据；与模拟器 100% 一致（实现路径与结果）是唯一目标。
历史过程、中间实验与已证伪路线一律不记录（过期结论随版本删除）。

## 0. 目标与方法论

1. **目标**：用 Swift 在本地复刻 iOS 模拟器（iOS 26.3
   `EmbeddedAcousticRecognition`，EAR 框架 + `localspeechrecognition`
   XPC 服务）的离线听写识别器（Dictation 预设：默认开启神经标点层、
   长音频分段、ITN），输出与模拟器**逐条完全一致**；支持 zh_CN 与
   en_US 双语言（同一方法论，en 差异见 §3.14-§3.16）。
2. **方法**：调试/逆向模拟器计算的每一步，使本地
   （Swift/BNNS/CoreML）精确复刻；**不是调参和猜**。
3. **纪律**：不引入任何与模拟器不一致的路径；不清楚就去逆向捕获。
4. **不做逐条调参**：目标是与模拟器实现路径和结果一次做对，整套通过。
5. **对齐基准**：以模拟器输出为准（不是数据集的人工标注文本）。
6. **调试约束**：调试脚本不准 `sleep`（等待一律轮询）。

## 1. 项目背景与当前状态

- **评测集**：
  - zh 主集：`../data/aishell1-suite200`（200 条 wav，逐条 exact 对比）；
  - zh 泛化：`../data/thchs30-sample`（15 条 THCHS-30 全新长音频
    7-12s）；zh 长音：`../data/long-audio/`；
  - en_US 样本：`../data/en-sample/`（10 条 TTS 合成 + 12s 三段拼接）；
  - oracle：zh 无标点 `traces/simulator-oracle-200.json`、zh 默认预设
    （含标点）`traces/simulator-oracle-200-punct.json`；en_US oracle 由
    多 locale 探针即时抓取（§4.1）。
- **当前状态（全部 sim 版认证；realign 再分段闭合（§3.16）后 EN
  10/10，基线见 §9）**：
  - zh：aishell 无标点/含标点 **200/200 ×2** + THCHS-30
    默认预设/双端关标点 **15/15 ×2**；long2（22.4s/2 段）、long3
    （31.6s/3 段）、itn-boundary-1/2（ITN 跨块判别样本）**逐字一致**；
    `RNNPairsCheck` 477 对拍不变（453 exact + 24 OOV + 0 未解释）。
  - en_US：**10 条样本 10/10 exact**（含标点、$25/May 3/9:30/412/1992/
    -15° ITN、New York City 复合词、12s 多段长音含句号+句首大写+条件
    尾句角）；**en6 第一遍 compose 查询流 2463/2463 位级全对齐**；
    **en6 ① rescore 全 24 路径 w1 与运行时捕获差 ≤1e-4（§3.15）**；
    **en6 realign 词序列再分段复刻（§3.16）：4/5/6-five 候选全部重分段
    为音频真实 3-five 序列，"My phone number is 555-1234" exact**。
  - **EN 压力集（`../data/en-stress/`，13 条 TTS：连续重复词/数字串/
    多段长音）：13/13 exact（2026-11-26；mask 修复 + 段首大写归一化后
    由 10/13 升）**——数字串再分段全部正确；已修：句尾词丢失 enstress6/
    enstress11（§6.5 流式 mask）、enstresslong1 段首大写（§6.6 追加句末
    标点归一化）、⑥ DODF 插值 mix（§3.15）、post-ITN hammer（§3.12）。
  - **EN 真实语料（LibriSpeech test-clean 子集，`../data/en-librispeech/`
    35 条多说话人）：35/35 exact（2026-11-27；§6.7-2094 收口后由 34/35
    升）**。2094 真因=两处**非 AM** 的路径细节（AM 逐位一致已铁证）：
    ① decodable 层不可对 AM log-posterior 再做 log-softmax（多减一个
    f32 log(Σexp) 残差 ~1e-5/帧，累积漂移）；② 第一遍 raw-lattice 终剪
    必须复用解码期 PruneForwardLinks 收敛的 token.extraCost（运行时
    PruneActiveTokensFinal 末尾正是 delta=0 的全帧 PruneForwardLinks
    扫描），重建全新 frame-map DP 会让被 PruneTokensForFrame 移出哈希、
    但仍作为 link target 存活的 token extra=+inf → "name" 弧被丢。

  - **AM 位级一致铁证（2026-11-27）**：给 2094 全 60 chunk 的 AM 图输入
    与运行时 `gap6/bn2` 捕获逐 arg 做全量位型校验和，**全部逐位相同**
    （含 786KB attention K/V 缓存、mask/offset），且 chunk0 输出 first8
    与运行时 decodable 行完全一致（blank −1e-5 等）→ 本地 BNNS 执行图
    == 运行时 CPU Graph 执行；§6.7 曾推断的"AM 输出差 ~1e-5"是 decodable
    二次归一化伪差，已证伪。
  - **新音频泛化（2026-11-27 / 12-05，算法级修复后一次过）**：
    THCHS-30 三批未见样本各 10 条（`../data/thchs30-new10/` 跳 15、
    `thchs30-new10b/` 跳 25、`thchs30-new10c/` 跳 35）**10/10 ×3**；
    LibriSpeech test-clean 未见说话人 1995（`en-librispeech-new10/`）**10/10**，
    另取 **dev-clean** 另一 split 的未见说话人 2277
    （`en-librispeech-new10c/`，10 条）**10/10**（dev 与 test 说话人不相交）。
    期间发现并修复 §6.7-渲染 overlap 规则误删 "it"。累计未见新音频
    50 条全 exact；自包含包（§9）在同样新数据上复跑亦全 exact。
  - 性能（200 条全套对比）：模拟器探针 0.968s/条；本地 sim 认证版
    1.027s/条（持平）；**本地 macOS 原生版 0.642s/条——快 34%**
    （199/200，唯一差异 = 已知 BNNS 噪声近平票；认证一律用 sim 版）。

## 2. 环境

- macOS + Xcode（`export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`）。
- iOS 26.3 模拟器运行时（保持一个 booted 设备，`xcrun simctl list
  devices booted` 确认）。
- **EAR 二进制**（带符号 arm64，反汇编/符号查询用）：
  `/Library/Developer/CoreSimulator/Volumes/iOS_23D8133/Library/Developer/
  CoreSimulator/Profiles/Runtimes/iOS 26.3.simruntime/Contents/Resources/
  RuntimeRoot/System/Library/PrivateFrameworks/
  EmbeddedAcousticRecognition.framework/EmbeddedAcousticRecognition`
  - 反汇编：`xcrun llvm-objdump -d --start-address=A --stop-address=B
    --arch=arm64 "$EAR"`；符号表：`xcrun llvm-nm -arch arm64 "$EAR" |
    rg <name>` + `c++filt`；地址均为文件偏移；只读数据可按 mach-o 段
    映射直读文件（`__cstring` 段直接给配置键名/日志串——比追静态初始
    化链快得多，§8 附速查表）。
- **识别服务**：`localspeechrecognition` XPC（launchd 按需拉起，**跑完
  即退、无保活**；`pgrep -f localspeechrecognition`）。不被断点拖慢时
  整条识别 ~3s 内完成（含 31.6s 长音）。
- **探针**（`../ios27-speech-probe/`）：
  - 单条：`SpeechTranscribeFile <wav>`（zh-CN）；
  - **多 locale**：`SpeechTranscribeFileAny <wav> [locale=zh-CN]`
    （en-US oracle 与 EN 捕获都用它）；
  - 批量：`BatchSpeechTranscribe <suite> --limit N`；
  - `SpeechTranscribeFileIndexed <wav>`（逐 result 打印——Dictation
    longDictation 只回 1 个最终 result，已实测）。
- **资产**（`models/`）：
  - zh：`EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData`（mini.json
    配置、TLG/Gneg FST、qnnlm MIL+wordmap、AM-Conformer、am-fusion
    final.mdl/phones.txt、TP/tantor ITN+标点）+
    `CoreML-zh_CN/compiled`（apple-vad.mlmodelc 等）。
  - en_US：`EmbeddedSpeech-en_US/assistant.en_US/AssetData`（
    `com.apple.siri.asr.assistant.en_US` 3100.4000.200，从模拟器设备
    容器 MobileAsset 目录导出；**勿用宿主机 /System/Library/AssetsV2/
    的同族旧版 3100.3400.183**）+ `CoreML-en_US/compiled`（**VAD 与 zh
    字节级相同**，复用 zh 的 apple-vad.mlmodelc；label_pdf_map.i32
    本地生成、经运行时捕获逐项验证，§3.14）。
  - 通用模拟器资产路径：`<sim device>/data/private/var/MobileAsset/
    AssetsV2/com_apple_MobileAsset_UAF_Siri_Understanding/purpose_auto/
    <hash>.asset`（Info.plist 的 AssetSpecifier 区分语言/组件）。
- **构建**：`./build.sh`（产出 `bin/AppleASR`（macOS）、
  `bin/AppleASR-sim`（模拟器）及探针；不含 `QNNLMProbe-sim`/
  `RNNPairsCheck-sim`——改过 `AppleQNNLM.swift` 后按 §4.6 手动重编）。
- **限制 1（数值）**：macOS 与模拟器的 BNNS 数值不同（±1/128 级）。
  数值校验/认证必须用 `xcrun simctl spawn booted bin/xxx-sim`；
  macOS 版仅性能参考（199/200）。**认证一律用 sim 版**。
- **限制 2（路径）**：`simctl spawn` 进程看不到宿主相对路径——wav/
  asset 参数传绝对路径；模拟器把 `/tmp` 映射到自己的容器。
- **限制 3（lldb 时序）**：attach 太早打断 XPC 握手（探针报 4099）、
  太晚错过事件；可靠捕获协议见 §4.1。
- **限制 4（lldb 数值噪声）**：断点会改变线程调度 → BNNS 多线程归约
  次序变化 → 解码近平票翻转（EN 上实测 round fuck/brown fox 类）；捕获
  后先看探针文本是否干净再判读。

## 3. 运行时算法结构（经捕获验证；未闭合项在节内标注）

Dictation 识别器在 `mini.json` 里映射到 decoder **`msg-conformer`**
（不是 siri-conformer）。decoder_config（beam=16、beam-delta=0.5、
max-active=1000、min-active-v2=50(zh)/20(en)、lattice-beam=5、
prune-interval=10、prune-scale=0.1、small-lm-prune-beam-diff=5.0、
rnnlm-max-context-size=3、rnnlm-empty-hyp-cost=3.0(zh)/2.2(en)、
lm-weight 1(zh)/0.94(en)）与 msg-conformer 的 stage 配置一致。
**注意**：en 的 recognizers 有 `:: true`（atypical-msg-conformer）与
`:: *`（msg-conformer）两条 Dictation 映射，选择器必须取第 5 字段为
`*` 的条目（zh 只有后者；字典迭代序不定，不能取 first）。

### 3.1 管线编排与调用链（zh）

`SpeechRecognizer::runSyncUtterance → Decoder::runChain` 依次跑各 pass：

```
第一遍 pass：OnlineLatticeBiglmFasterDecoder::runImpl (0x3e3d58)
   → decodeNextFrames (0x3e7d14，逐帧循环；长音频在循环内做
      BasicEndPointer 分段判定，§3.13)
   → finishDecoding (0x3e64dc) → GetRawLattice (0x3e7568)
   → doEverythingWithRawLattice (0x3dc4ec)：产出词 lattice（§3.11）
→ rescore pass：OnlineLmRescoringDecoder::rescoreLatticeWithLanguageModels
   (0x272528) 内调 kaldi::quasar::RescoreLatticeWithLanguageModels (0x5eed18):
     [先] GetBestInterpWeights (0x5ed9a0)：逐音频 EM 估计 rescore 插值
        权重（§3.15）——zh 实测有效权重 (1.0, 1.0) 无需复刻；EN 的 λ
        逐音频变化（必须复刻）
     构造 rescore DODF（Cache 包装；返回值 = 新 LM − 首遍 LM 的逐词差，
        共享的 Gneg 相消，§3.3/§3.15）
     ① RescoreCompactLatticeWithDeterministicOnDemandFst (0x8f7f2c)
        —— 全词 lattice 重打分（输出弧 = 输入弧 + s8）
     ② quasar::DeterminizeCompactLattice (0x5edd94)——非剪枝 determinize
     ③ CompactLatticeShortestPath (0x8f76d4)（1-best，按 w1+w2 总值选优）
     ④ GetTotalCostFromLinearCompactLattice (0x5ed438)
     ⑤ 再次 RescoreCompactLattice（③④ 产物上逐词加 QNN8 + QNN</s>）
     ④' GetTotalCost（④'−④ = 1-best 的 QNN 总分，§3.7）
     [尾] ①输出按 lattice-beam=5 弧级剪枝
→ realign pass：RealignAmFusionDecoder::runImpl (0x56b464)
     NbestAsFsts(剪枝后 lattice, n=32) → 逐路径 am-fusion HMM 重对齐
     → realigned lattice
→ ⑥ 第三次 RescoreCompactLattice：realigned lattice 的 w1 逐词加 QNN8
→ Determinize → NShortestPath → 最终 lattice
→ 最终文本 = argmin(0.8·s1 + 0.2·s3)（公式 §3.5）
→ writeFinalResults → calculateNBest → CalculateJoinedNBest<1>
   （wrapper determinize + NShortestPath(n=10)）
```

`WordHypLattice::getWordHypLattice/doUnion` 只被 HwcnConfidence 用，
与词 lattice 无关。长音频分段在第一遍 pass 内部触发整链重启（每段独立
跑完后续全部 pass）。文本后处理（ITN+神经标点）见 §3.12。

### 3.2 第一遍解码（zh）

- **主 LM = Compose(Backoff(Gneg)@1.0, LeftContext(QNN-ctx4)@1.0)**。
  证据：`traces/scales2-0092.jsonl`（[this+0x70]/[this+0x74]=(1.0,1.0)）、
  `traces/rnntrace-0010.jsonl`（分量分解：Gneg −10.849278 + RNN
  12.484375 = 1.635098）。compose GetArc：A 弧 olabel≠0 才查 RNN
  （失败整弧拒收）；olabel==0 不查 LM。
- **QNN 窗口 = [BOS]+前词 suffix(4)**（config 3 为词数，窗口=3+1）。
  证据：`traces/rnntrace-0039.jsonl`。本地：contextSize=config+1。
- **第一遍 final = QNN</s>(suffix(4) 含末词)**（TLG.Final + Gneg.Final
  相消）。本地：composeFinalCost 用 history + 尾段词滚动 suffix(4)。
- Gneg 资产读取与 BackoffDeterministicOnDemandFst::GetArc **位精确**
  （`bin/FSTProbe --arc 6:275092` 对拍捕获值）。LME 模板符号在
  compose 与 RNN 层一致拒收，本地"从不尝试"等价。
- **声学前端**：decodable scale=2.0、threshold=12.0；AM scale 2。
  ilabel 偏置：zh 8 项全零（无效果）；en 见 §3.14。
- **ProcessEmitting 展开门控（0x3f2150-0x3f2ac0 闭合）**：帧级截断 s9
  贯穿全部 source token；token 门 = 入口浮点参数（GetCutoffHelper
  结果）+ [decoder+0x110] 门（+inf 恒关）；GetArcs(state,label) 的
  label 仅为缓存键；[decoder+0x10c]=INT_MAX 恒关；seed =
  GetCutoffHelper best token（哈希链序先到者）各弧 cost+adaptiveBeam
  的 min；发射预 LM 门 = `(cost+arcW+acoustic−5.0) > s9 → 跳过且不查
  LM`；插入门 `total > s9 → 丢弃`，过门后 `s9=min(s9, total+
  adaptiveBeam)`。
- **首帧 InitDecoding 闭包**：24 token（start+hub+22 class-tag 目标）；
  class-tag 经 TLG state 2 的 blank 自环逐帧携带；运行时全部 class-tag
  compose 查询都在闭包段（`traces/clcompose-0039.jsonl`）。本地：起始
  token 置 closurePending 后跑 processNonemitting(initialFrame)。
- **raw lattice 逐弧位级验证**（`CUTOFF_RAWLAT=1` 捕获 + `tools/
  rawlat_check.py` 对拍）：0039/0011 赢家路径词弧 w1 逐弧 1e-4 内相等。
- **QNN 位精确性**：`bin/RNNPairsCheck-sim` 对 477 条捕获 RNN 弧
  453 位精确 + 24 OOV 偏置 + 0 未解释。

### 3.3 lattice-lm-rescore 阶段（①⑤⑥ 的 RNN 语义）

配置：am-scale=3.0，rnnlm-max-context-size=7，lattice-beam=5，
nbest-size=5，rnnlm-empty-hyp-cost=3.0。

- **RNN 窗口 = [BOS]+前词 suffix(8)**（contextSize=7+1）。
- **rescore 词映射 = symbolToWord 平表**，OOV 哨兵路径：符号→词 1，
  打分加资产派生偏置 `wordMap.oovBias` = **f32(ln(#symbolToWord==1))**
  （zh 174376→12.068968772888184、en 642402→13.372969627380371，
  均经 lldb 实读 [this+0x20] 位级确认，tools/RnnBiasProbe.py）。
- **① 增量公式（zh/EN 统一，§3.15）**：① 输出弧 w1 = 输入弧 w1 + s8
  （0x8f8284 `fadd s0,s8,s10`——① 内部无任何减法，差值由 rescore
  DODF 返回）；s8 = W_rescore − W_first（Gneg 相消；zh 单 lane 退化为
  QNN(suffix8) − QNN(suffix4) 窗口差）。
- **realign 候选集 = ① 输出中 (w1+w2) 距最优 ≤ lattice-beam=5 的全部
  路径，cap 32**（`traces/gap-0039.jsonl`）。本地：realignBeam 排序
  去重词序列、cap 32。
- **① 输入词 lattice**：每词序列一条对齐变体 = raw 尺度 min(w1+w2)、
  tie-break min(w1)（Kaldi LatticeWeight::Compare，`tools/gap5_check.py`
  约束 DP 对拍）；w2 = 1.5×raw w2（am-scale 3/decodable-scale 2 重缩放
  后进 ①，w1 不变）。本地默认 = §3.11 determinize 本体（PHONE_DET）；
  `APPLE_ASR_PHONE_DET=0` 保留超集规则作对照。
- **stage-1 w1（存储图公式）= Σ(graphCost) − Σ_词(lmCost) + Σ_词
  (Gneg + W_rescore) + final 项**（zh 的 W_rescore = QNN8；本地
  FinalPath 累计器）。
- **① final = 阶段 LM 的 </s> 项**（zh：QNN</s>(suffix8 含末词)；EN：
  W_rescore</s> mix，输出 final = 输入 final + (W_rescore</s> −
  W_first</s>)）。本地 eos 用 rescoreModel + suffix(contextSize)；
  ms3 两阶段都加 </s> 项。
- **QNN 缓存键 FNV-1a**（位打包键会碰撞）。

### 3.4 realign-am-fusion 阶段（公式闭合，位级验证）

配置：am-scale=0.5，pre-aligned-scale=0.8，post-aligned-scale=0.2，
nbest-size=32，self-loop-scale=0.1，transition-scale=1，silence-prob=0.5。

- **行空间**：R = floor((padded−6)/3)+1，padded = fbank+20（trailing
  silence）；本地经 §3.6 flush 产出恰好 R 行。
- **HMM 结构**：[可选 sil] 词1音素 [可选 sil] 词2音素 …；每词尝试
  lexicon 全部发音（BIES 变体；词表未收录词无音素）；音素拓扑 =
  A + k×C 自环 + D，k≥−1（k=−1 = 压缩 1 行单元，代价 A+D−C =
  1.3865064）；音素不可跳过。junction/首/尾 sil = phones.txt phone 1。
- **多发音取最优**（`tools/realign_check.py`：全发音全路径 dw1≤0.001）。
- **代价**：A/D 各 0.7625680（=1.1×ln2+1.06e-4）；C 各 0.2×ln2；
  单元公式 = 2A + k×C；每词 +0.6933588（=ln2+2.12e-4）×(N_words+1)；
  发射 = am_scale×(lnPrior[pdf] − phone_act[row,pdf])，lnPrior =
  ln(count/Σ)（本资产均匀 = ln(1/158)；**en 的 phone_act 为 [1,8,51]**）。
- **w1（转移）/w2（发射）分离**；弧级记账规则（复现逐弧权用）：普通弧
  z=r；弧首为上一弧 C 续延 z=r+0.1ln2、被续延弧 z=r−0.1ln2；弧尾 sil
  组 z=2r、其后继弧 z=0。
- 弧 tid 列表可在词中间切断；tid→音素：tid = 4×(phone_id−1)+k，
  k∈{A,B,C,D}（`tools/tid_decode.py`）。
- **本地实现**：`AppleFusionRealigner.evaluateExactTotal`
  （src/AppleRealign.swift，按词分段 DP，全发音，sil 可选）。
  独立验证器 `tools/realign_check.py`：0039/0146 全路径 w1 残差 0.0000。
- **EN 例外（§3.16）**：运行时在 realign 内对候选词序列做**再分段**
  后重排；zh 语料无连续重复词，再分段恒等，故上述 zh 验证即全量
  行为，本地 zh 路径不受影响。

### 3.5 最终选择公式（路径级精确验证）

```
final_w1 = 0.8 × stage1_w1 + 0.2 × stage3_w1
final_w2 = 0.8 × stage1_w2 + 0.2 × stage3_w2
最终文本 = argmin(final_w1 + final_w2)
```

stage1 = ① 重打分后 lattice 路径值（含 final = QNN</s>(suffix8)）；
stage3 = realign + ⑥QNN 重打分后路径值（realigned lattice 自身 final
全 0）。0039 验证：4 路径全部精确 1e-4，argmin = 模拟器输出 ✓。
本地（`rescoreWithTokens` 尾部）：combined = 0.8×(stage1W1+acRaw) +
0.2×(realignTotal+ΣQNN+QNN</s>) 取 argmin。0039 端到端差 = fp32 噪声级。

### 3.6 尾部 AM flush（行数公式与实现）

- **行数公式**（padded = fbank+20）：第一遍帧 N = floor((padded−6)/6)+1
  （0039:125、0164:90、0092:89）；realign 行 R = floor((padded−6)/3)+1
  （0039:250）。证据：① 输出路径 tid 总数 = N；ProcessEmitting 帧索引
  0..N−1。
- **flush 机制**：流式 AM 每 24 帧窗口产 4 行（wordpiece）/8 行
  （phone）；满窗口数不足时运行时静音填充多发一个 flush 窗口，按公式
  截断。本地（`encodeWithTrace`，src/AppleASR.swift）：算 N/R →
  neededChunks = max(ceil(N/4), ceil(R/8)) → 静音填充 → 截断。
  验证：0039 帧 123→125、发射弧 125=125、gate 全量无回归。

### 3.7 call-2（⑤）标量流向（闭合，无消费者）

`RescoreLatticeWithLanguageModels` 的调用方 `float&` 入口值 1.0，≤0
时 ③④⑤④' 跳过。④ 返回 ③ 赢家 w1；⑤ 加 QNN8+QNN</s>；④'−④ =
1-best 的 QNN 总分，累加回 floatRef（1.0→91.5234），存 pass-data。
**不影响文本选择**；本地未实现（对齐 score 字段时再补）。

### 3.8 token 容器 = HashList<uint64>（完全逆向，默认实现）

- **key = (compose 态 id << 32) | graph state**（0x3f29b4）。compose
  态 id = ComposeDeterministicOnDemandFst 按查询序分配（初始对 0；
  帧 0 head：start=(0,0)、hub=(1,0)、class-tag 目标=(2,1..22)）。
- **bucket = key % count；count 初始 1000、只增不减**。增长 =
  GetCutoffHelper 报数后按 `(size_t)(count × [decoder+0xd0]=2.0)`，
  **count = [decoder+8] 全链长度（含超 cutoff token）**；SetSize 只增桶
  向量、无 rehash。
- **链构造**（0x3f2a50-0x3f2ac0）：新桶首项追加链尾；同桶后续插到该
  桶最新项之后（Kaldi `HashList::Insert`：插点在链尾时 list_tail_
  必须前移）。Find 沿全局链桶内比较 key。
- **遍历点**：GetCutoffHelper（平局取链序先到者）、ProcessEmitting
  源序（s9 演化）走全链；闭包扫描压入工作向量后从尾弹（反链序）；
  prune/物理删除走每帧 token 数组链（LIFO）。
- **本地实现**（src/AppleFST.swift，默认；`APPLE_ASR_HASH_ORDER=0`
  退回旧列表序对照）：DecoderFrame.hashHead/hashTail/hashBucketLatest
  复刻链构造；composeStateIds 按查询序分配；桶数增长用全链计数。
- **验证**：0039 全 125 帧集合逐 id 相等、成本 ≤0.0024、链序 117/125
  （8 帧重排 = 噪声平票，§3.10）；compose 查询流全程对齐。

### 3.9 闭包工作向量语义（反汇编闭合，已实现）

ProcessNonemitting（0x3eff48–0x3f055c）：
- **向量构建**：扫全链把全部帧 token 压入工作向量；gate=[+0x110]=
  +inf → 全部入队。
- **pop 循环（0x3f00c8）**：从尾弹（反链序）；pop 门 `token.cost > s8
  跳过`（s8 = ProcessEmitting 期末 s9）；弹出先清 [token+0x14]。
- **弧处理**：GetArcs(state,−1) 全弧表；ε 弧 olabel≥0 走
  `(cost+arcW−5.0) > s8 → 跳过`；olabel==0 不查 LM；olabel≠0 查
  compose GetArc（失败整弧跳）；候选门 `cand ≥ s8 跳过`。
- **插入与重入队（0x3f0358-0x3f03fc）**：FindOrAdd 命中且更小 → 写
  成本置 w22=1；新建同 w22=1；**w22=1 → push_back 回工作向量**并写
  回溯字段（新建或改良都重入队被重新展开；无 per-key processed 集）。
  前向链接无条件添加。本地：`created || changed → queue.append`。
- **验证**：0092 帧 0-19 闭包前沿 20/20；gate 200/200 ×3。

### 3.10 闭包弧过滤等价性与噪声平票（等价性定案）

- **弧循环语义**：ilabel≠0 且 [decoder+0x127]&1=1 时查 [decoder+
  0x118]，表为 NULL（实测）→ 只展开 ε 块。本地过滤
  `inputLabel==0 || classMarkers.contains(outputLabel)` 与之等价。
- **休眠机制**（`tools/Probe118.py`）：[+0x118]=NULL、token flags、
  [+0x4]bit0 传播全部休眠，无需复刻。
- **8 帧链内重排（0039 f50-53/f97-100）= 噪声级平票**：同一 (pair,
  graph) token 有两条到达路线，路径值理论相等、±4e-6 BNNS 噪声累积
  翻转 FindOrAdd improve 决策 → 重入队交错 → 链序。最终集合/成本在
  噪声内一致；无算法缺口。

### 3.11 词 lattice 的产生（机制完全逆向，弧级闭合）

```
finishDecoding → GetRawLattice → doEverythingWithRawLattice：
  fst::Connect(raw)
  → DeterminizeLatticePhonePrunedWrapper (0x32b3b0)
       = Invert(ArcMap) → TopSort → ArcSort(ilabel)
       → DeterminizeLatticePhonePruned (0x32b0c4)：
            [beam=cfg+0x10]=5.0, delta=1/1024, max_mem=5e7,
             phone_determinize=word_determinize=1, minimize=0]
            ① DeterminizeLatticePhonePrunedFirstPass (0x32b324)：
               DeterminizeLatticeInsertPhones (0x33266c)
               → TopSort → DeterminizeLatticePruned<Arc>(0x32a9f4)
               → DeterminizeLatticeDeletePhones (0x3328cc) → TopSort
            ② DeterminizeLatticePruned<Compact>(0x32a1b4)
       → Connect(ofst)
  → TopSort(按需)
  → [CreateSuperFinal + TopSortIfNeeded 整块被 [decoder+0x299]==1
     门控关闭（构造器恒 0，全二进制唯一写入）⇒ 本资产从不 superfinal 化]
→ ① 的输入 = 该词 lattice，w2 进 rescore 前 ×1.5
```

**基准版本**：kaldi 5.1–5.4 `lat/determinize-lattice-pruned.cc` +
OpenFst 1.5.x。其上 **fork 有 3 处关键改动（反汇编+内存 dump 双验）**：

1. **闭包不排序**（EpsilonClosure 末尾）：fork 按 libc++
   `unordered_map` 迭代序复制 = 首插入序的逆序。因为 SubsetKey 哈希
   按 (state, string) 序拼接，元素顺序是子集相等性的一部分。
2. **MinimalToStateId 命中不合并**（0x3320d4）：查找纯用于告警；状态
   合并只发生在 InitialToStateId 的 initial_hash_（任务归一化子集层）。
3. **现代 libc++ 堆**：`__floyd_sift_down`（LLVM 17+ Floyd pop_heap
   变体）——任务队列平票极多，必须逐位复刻（Python 参考 `TaskHeap`，
   `tools/phone_det.py`）。

**第一遍 tid/phone 模型**（final.mdl）：tid = 2(p−1)+1 自环 / 2(p−1)+2
出口；`TransitionIdToPhone(tid)=(tid+1)/2`、HmmState==0 恒真 ⇒
InsertPhones 在全部出口 tid（偶数）上插 phone 标签，
`first_phone_label = max(word)+1`（0039=362388）。

**验证阶梯（0039/0011 全部通过）**：
- `tools/firstpass_replay.cc`（真 STL C++ 复现器）：TempArc 集合与
  DeletePhones 入口捕获（`traces/firstpass-0039.jsonl`）多重集完全相等。
- `tools/pt_task_cmp.py`：PT 断点捕获逐任务 (ostate,label,子集含
  w1/w2) 全部位同（135+58 任务）。
- 两遍各为单波，retry 循环从不触发。
- **弧级全闭合**：词 lattice 与运行时 ① 输入捕获逐弧一致（0039
  @8dec、0011 @4dec IDENTICAL——注意捕获精度不同须 `pd_dump_cmp.py
  --round N`）；路径级 0039 14/14、0011 9/9。
- Swift 移植（`src/ApplePhoneDet.swift`）与 phone_det.py 逐位一致；
  管线内 0039 = 运行时 14 路径集合（零缺失零多余）。

本地参考实现：`tools/phone_det.py`（fork 全语义）、`tools/pt_task_cmp.py`
（任务级重放）、`tools/firstpass_replay.cc`、`src/ApplePhoneDet.swift`
（管线默认本体）。集成（`rescoreWithTokens`，默认 `PHONE_DET`，
`APPLE_ASR_PHONE_DET=0` 对照）：本地 raw lattice（surviving tokens +
prune-mode-3 链接 + 末帧 final）→ `runPhoneDetPipeline`（beam=5）→
紧凑词 lattice 路径；① 语义按 s8 增量重构（stage-1 w1 = 词 lattice
w1 + Σ_词 s8 + s8_final）。

### 3.12 TantorITN + 神经标点层（全链路闭合）

管线位置：ITN 分类/改写之后、post-ITN hammer 之前——**分类器跑在
PRE-ITN token 流上，标签动作应用在 POST-ITN token 上**（`origins`：
实体合并 token 继承 span 末词标签）。`APPLE_ASR_PUNCT=0` 关闭标点。
实现 = `src/AppleTantor.swift` 的 `TantorITN`/`TantorPunctuator`。
**post-ITN hammer 列表资产驱动（2026-11-24 LibriSpeech 修正）**：
`mini.json text-proc.post-itn-hammer.default.rule-fst` —— zh =
[hammer00, hammer01]；**en_US default = [hammer00, hammer02, hammer03,
hammer04]（hammer01 是英式拼写改写 color→colour/valour→valour/
cozier→cosier，只属于 en_CA preset！）**。旧实现硬编码 [00,01] 导致
LibriSpeech 1284/8224/6930 输出英式拼写；改从 mini.json 读取后 3 条
exact（zh 配置读取结果与旧硬编码一致，200/200 保持）。

- **punc 模型**：`punc_model.mlmodelc`（CoreML CPU），输入 `input_1`
  [1,53,C]（**C 从模型 metadata.json 读：zh 49、en_US 32**，shape 是
  字符串）+ `keras_learning_phase`[1]=0，输出 [1,53,16+]= 逐行 softmax
  概率（图内已 softmax，勿再 softmax）。行布局：row0=`<s>`、rows 1..n
  = token、row n+1 = `</s>`、其余 `<PAD>`；col0 = token id、cols 1..C-1
  = 特征 id（−1 填充）。
- **分类器 token = 带 tag 的词表符号串**：解码器输出符号做 display
  同款清理但**保留反斜杠 tag**（如 `一\number`）；vocab 行 id 用全串
  （WordMultiVec 嵌入不同，概率可差 0.2 翻转标签）；特征/动作/输出流
  用裸词（`TantorAssets.bareWord`）。
- **marisa trie 无需实现**：`*.marisa.trie` + relabel 与 source.vocab
  直查恒等（marisa-trie v0.2.6 官方工具 dump 逐 key 验证）——Swift
  直接 `vocab.indices[token]`。
- **阈值门控**（label_threshold.tsv）：有阈值的标签 p < 阈值 → 回退
  默认标签 4（无标点）。zh：逗号类 0.75、其余列出的为 0.0；en 见 §3.14。
- **分块**：chunk-length=51/overlap=5（ITN 同构），单块 ≤ 53 行。
  **多块合并（>51 token）**（捕获定案，`punc-long3.jsonl` +
  itn-boundary-2 双向复证）：
  - 分块边界：chunk k = tokens[k·46 .. k·46+51)；
  - 捕获的标签数组 = 阈值前 argmax（阈值在合并后另做）；
  - **punc 标签 later-wins**（块 2 覆写重叠区 5 token）、**ITN 改写
    first-wins**（块 1 出全段、块 2 跳过 overlap）；
  - 阈值门控在合并之后、用胜出块的概率。
- **EN 特有语义（捕获定案）**：见 §3.14。
- **验证**：aishell_0001 逐位（p=0.8047584 vs 0.804759）；含标点 oracle
  200/200；long2/long3/itn-boundary-2 exact；TantorNnet 对捕获矩阵
  重放 12/12 标签一致（en6）。

### 3.13 长音频分段机制（BasicEndPointer，已实现并全量验证）

Dictation（msg-conformer）对长音频做**流式分段独立解码**：`mini.json`
`inter-utt-sil=30`、`max-utt-length=250`、`max-utt-sil=100`。证据 =
`tools/UtterTrace.py` 断 `BasicEndPointer::evalEndPoint` 的捕获。

- **架构**：decodeNextFrames 的逐帧循环内每 AM 行调一次
  `quasar::BasicEndPointer::evalEndPoint(float& out, int wordCount,
  int silFrames, int totalFrames, float score, ...)`——分段发生在
  同一 runImpl 内部；每段独立跑完后续全部 pass。
- **silFrames 来源（PartialTraceback，0x3e9aa0）**：从 best token 的
  回溯链算出——沿链逐弧 `TransitionIdToPhone(tid)→isSilencePhone`，
  **silFrames = 尾部连续静音 token 数**。wordCount 来自粘性词跟踪，
  不参与切断判定。
- **fire 判据（返回值捕获定案）**：`silFrames >= threshold`，threshold
  = totalFrames < 250 ? 30 : 30×250/totalFrames（整数除法），**AND**
  VAD 静音后验滑动平均（窗口 30）≥ 0.2。静音后验 = decodable 逐行缓存
  的 `OnlineFeatureMatrix::GetSilencePosterior`（VAD 模型逐 fbank 帧
  输出；语音 ~1e-5、静音 ~1.0）。
- **fire 后 drain 到 4 行 AM 批尾**（fire@202 → 段终于 204）；段间无
  pre-roll、无重叠；硬上限 250 行未触发。静音判定按 AM 行（≈59ms）。
- **Swift 实现**（默认，`APPLE_ASR_SEGMENTS=0` 关闭）：
  `TLGDecoder.decode(onFrame:)` 逐行回调（best 路径尾静音数，
  156/156 行位级验证）；fire → drain → 每段独立 decode +
  rescoreWithTokens（phone 行切片）→ 文本/token 拼接 → ITN+punc
  一次性跑（累计显示流，分块跨段边界）；VAD 后验窗口按全局行号。
- **验证**：long2/long3/itn-boundary-1/2 默认预设逐字一致；单句音频
  行为恒等（无 fire → 单段）。

### 3.14 en_US 英文管线（第一遍 compose 流位级全对齐；10/10 exact；
zh 全量回归全绿）

资产结构与 zh 同构；以下只列**差异**（全部内容驱动：配置键/文件
存在性门控，zh 无对应键时路径逐位不变）。

- **decoder 配置差异**：min-active-v2=**20**、rnnlm-empty-hyp-cost=
  **2.2**、rescore max-arcs=7000、recognizer 须选 `:: *` 条目（§3 开头）。
- **第一遍 LM = Compose(Backoff(Gneg)@1, LeftContext(Interpolate(
  vccom@0.01, 1shot@0.05, RNN@0.94)))**。
  结构经三路证据定案：① `traces/en-lm-oracle-en1.txt`（每标签按序
  四路 Backoff 查询：Gneg(start=9)→vccom(start=0)→1shot(start=35)→RNN）；
  ② `tools/InterpProbe.py` 实读插值构造函数（0x18bc4c）组件表 =
  (vccom, 1shot, RNN)、WeightType=0、输入 λ=(0.01, 0.05, 0.94)，
  存储 lane λ' = **f32(−logf(f32(w)))**（0.01→0x40935d8e、
  0.05→0x403fba14、0.94→0x3d7d7117；双精度 log 差 7 ulp 已排除——
  必须用 f32 输入）；③ `GetInterpolatedWeight` 反汇编（0x18c940）：
  - v_i = −(λ'_i + w_i)，无弧组件推 +inf 并跳过（缺失侧保状态）；
  - W = −(max(v) + logf(Σ exp(v − max)))，项 v − max <
    **−15.9423847**（0xc17f1402，`__const`@0x9cf390）跳过；
  - **compose 弧 = g + W**（Backoff(Gneg) 在组合 A 侧线性叠加，
    **不进混合**——这是旧"0.94·e^−(Gneg+QNN)"公式错误的根源）。
  证据：en1/en6 状态 0 全部弧位级吻合（如 en6 (0,12194)：g=−8.610517、
  q=3.464844、v=2.637866、o=7.436608 → W=−5.108808 = 运行时位）。
  **en6 第一遍 compose 查询流 2463/2463 位级全对齐**（标签/接受/权重）。
  zh λ=1 单 lane 退化为线性 Gneg+QNN——同一公式覆盖两资产（饱和样本
  extra = −ln(0.94) = 0.061875）。
- **OOV 弧**：symbolToWord==1 的符号（非 piece）由 RNN 打分
  −score(ctx+[1]) + [this+0x20]，偏置 = **f32(ln(#symbolToWord==1))**
  = 13.372969627380371（en 642402 个 OOV 符号；lldb 实读见
  `traces/rnnbias-en1.jsonl`）。
- **en piece 标签（/X_B/ 等，12,193 个全部→1）**：RNN 的标签映射
  拒绝（en-rnn 捕获中 inner RNN 从未查询 slashed 符号）⇒ 主组件缺席、
  双侧状态不动，弧 = **Gneg 门（权重 0）+ 仅 lane 混合**（en6 (1,647)
  = −ln(0.05·e^−19.9773445) = 22.973076 位级）。zh 无 lane，piece 弧
  在组合处被拒收。
- **rescore 阶段（EN，已闭合 §3.15）**：stage big-g-fst-file-list =
  vccom + 1shot_datapatch；插值 ctor3 的 λ 由 GetBestInterpWeights
  EM 逐音频估计（en6 = (7.86e-08, 7.69e-18, 1)）；① 增量 s8 =
  W_rescore − W_first；⑥ 逐词加 W_rescore mix（见下，en6 特例曾误读为
  原始 QNN8）。en6 的 rescore-stage
  compose 查询 38 条（clcompose 尾段）。
- **ilabel_scores（internal LM subtraction，EN 独有）**：decodables
  conformer-msg 有 `ilabel-score-file` + flag=1。公式（0x688b40 +
  decodable 捕获）：raw = score[map[label]] + **offset[label]**（blank
  的 label 1/2 各 −0.5），≤−12 丢弃，×2.0。offsets = `AM-Conformer/
  ilabel_scores.txt`（23999 项：1/2=−0.5、483-490=+2.5 =
  \new-line/\new-paragraph 罚），与运行时 offsets 捕获逐位一致；
  本地逐帧分数与运行时 decodable 捕获逐位吻合。
- **label→unit 映射**：EN 第一遍 ilabel = position×(maxPhone+1)+phone
  （final.mdl <Triples> 11999 phone→unit 0..5999，period 12000）；
  `unit(label) = (label+1)/4`（与 zh 捕获 map 同式）。EN 的
  `label_pdf_map.i32` 本地生成，与运行时捕获 map 0..23999 **逐项零差
  异**。
- **AM 形状差异**（BNNSAM 已改为 MIL 文本解析形状）：wordpiece
  [1,4,6000]、phone_act [1,8,**51**]（zh 8143/158）、新增 wp_h/wp_c
  cache [2,128] 与 ep_act [1,4,4]（端点化头，不消费）。
- **Tantor 层差异**（全部捕获验证 + zh 全量回归）：
  - 正则特征 = **全串匹配**（子串搜索会让 EN 裸 `[A-Z]+`（isAllCaps）
    误触 Lincoln/President 并连带翻转 delivered 标签；zh 正则自带
    `.*` 包装两语义等价）；
  - **尾句号条件剥离**：special-formal-puncs（EN `.`）仅当前面文本
    无其他句末标点时剥离（enlong1 保留 "...overnight."，en4 剥；
    zh 语料无句中 。，等价）；
  - **\*CapitalizePunc 上下文门**：rewriteApplyCapitalizePunc/
    UppercasePunc 仅当前一 token 以 end-of-sentence-puncs（[".","?"]）
    结尾时生效（en9 delivered@标签7 不大写 vs enlong1 she/The 大写）；
  - **rewriteApplyDefault（内建）= `_`→空格**：运行时 applyLabel 收到
    'New_York_City'（标签3）输出 "New York City"（复合词在 token 层
    完成，非 displayText 层）；
  - 实体合并继承 span 首成员前导空格（" $25"）；
  - EN ITN 381 标签（电话号码 RewriteCardinalDigit+AppendHyphen=25、
    MarkStartMajorCurrency 等）；本地 TantorNnet 对运行时捕获矩阵重放
    12/12 标签一致。
- **EN 捕获注意**：重型 TantorTrace（`tools/sim_itn_trace_en.sh`）短
  音频干净；applyLabel-only tracer 会被 lldb 拖到 BNNS 近平票翻转
  （捕获后先看探针文本）。EN compose/decodable/RNN 捕获用
  `tools/sim_clcompose_trace_en.sh` 和 `sim_decoder_trace.sh --probe
  ".../SpeechTranscribeFileAny <wav> en-US"`。
- **验证**：`../data/en-sample/`（en1-en9 + enlong1）oracle 对拍
  **10/10**（en6 经 §3.16 再分段复刻后 exact）；① 全 24 路径 w1 与运行
  时捕获差 ≤1e-4（§3.15）。

### 3.15 en_US ① rescore 语义 + GetBestInterpWeights（已闭合）

证据链：`traces/cutoff-en-en6ra.jsonl`（CutoffTrace `CUTOFF_RA_ONLY=1
+LATTICE+RNN_LAT+RNN_CTX`，en6 en-US：①/⑤/⑥ 三段 ra（每弧增量 s8、
输入 w1/w2）+ ① 输入/输出/⑤/⑥ lattice dump + 187 条 rescore RNN 查询）；
`traces/pipe-en6.jsonl`（PipeTrace 管线全景）。

- **① 的增量公式（Gneg 相消，zh/EN 统一）**：0x8f8284 处
  `fadd s0,s8,s10` = 输出弧 w1 = 输入弧 w1 + s8，① 内部无任何减法——
  增量由 rescore DODF 返回。语义 = **s8 = W_rescore − W_first**：
  两边都是 GetInterpolatedWeight 重放（vccom,1shot,RNN 三 lane、
  λ'、−15.9423847 地板、W=−(max+logf(Σ)))，区别只在 λ 与 RNN 窗口：
  - W_first：lane 权重 (vccom,1shot) 沿历史的链弧 + RNN4@0.94，首遍
    存在规则（Gneg 弧缺席/piece→主 lane 缺席）照搬；
  - W_rescore：同样的 lane 弧 + RNN8@λ_rescore；
  - 共享的 A 侧 Backoff(Gneg) 在 DODF 内部两边相消（zh 单 lane 退化为
    QNN8−QNN4，即 §3.3 的 zh 退化式；EN 数值验证：
    s8(my|BOS) = −0.0582852 = 5.328125 − 5.386410）。
  - ① final：输出 final = 输入 final + (W_rescore</s> − W_first</s>)
    （en6 捕获：1.704898→1.7109375）。
  - ⑤ = 无文本影响的标量通道（en6 捕获其 s8 = QNN8 绝对值）；
    **⑥ = 与 ① W_rescore 同语义的插值 mix（2026-11-24 enstress4 修正：
    ⑥ 的 DODF = [chainoutput+0x290]，与 ⑤ 共用同一 rescore 阶段对象；
    en6 的 λ=(7.86e-08, 7.69e-18, 1) 使 mix 退化为原始 RNN8 —— 旧结论
    "⑥=逐词加原始 QNN8" 是该特例的误推）。enstress4 证据：EM λ'=
    (2.82, inf, 0.0615) → 逐弧 lm = RNN8+0.0615 基线，vccom lane@0.0596
    在 that#1/that#3 上显著下拉（traces/cutoff-en-enstress4rnn2.jsonl
    ra[76-113] vs RNN8 raws）；zh（无 lane）保持原始 RNN 语义。本地
    stage3 ⑥ 循环已改为 interpolateMixWeight（复用 ① 的 lane 状态跟踪
    与 EM λ；</s> 终态同为 lane FinalEos 的 mix）。**复刻后 enstress4
    exact**（此前 2-that 近平票胜出）。
  - **全量验证**：本地 PHONE_DET+① 的 24 条路径 stage1W1 与运行时
    ① 输出捕获 w1 全部差 ≤1e-4（常量 0.0023 = 两运行声学噪声）。
- **λ_rescore = GetBestInterpWeights（0x5ed9a0，逐音频 EM）**：
  构造器 dump 证明 ctor3 的 λ=(7.86e-08, 7.69e-18, 1)（en6）与
  (2.19e-29, 2.34e-22, 1)（en1b）**随音频变化**——不能硬编码。
  算法（反汇编全闭合）：
  - ShortestPath(① 输入词 lattice, n=nbest-size=5) → ConvertNbestTo
    Vector → 逐路径 ProcessOneSentence；en6 的 5 条 = lattice 按总
    (w1+w2) 排序的 top-5（Python 枚举精确吻合捕获的 RNN 链）。
  - 逐 lane（vccom/1shot/RNN8）逐词链 `GetArc` 取
    **score[t] = −arc.weight**（fneg！把代价翻成 logp），末位再
    `−= FinalEos(state)`（0x5efed0 fsub；RNN 的 FinalEos = </s> 代价
    −logp、Backoff 的 = backoff 最终值）。
  - EstimateLinearWeights（0x5eccf4）：EM，A₀=float(1.0/double(3))，
    eps=0.0009765625，maxIter=20；E 步 C[t][i]=A[i]+data[i][t]、
    D[t]=max+logf(Σexp(·−max))；M 步 B[i]=LSE_t；B 归一化 LSE_i；
    收敛 |B[i]−A[i]|≤eps；**三个 LSE 都带 −15.9423847 地板**——这
    解释了 λ_rnn 精确 =1.0（其余 lane 掉到地板下 → Σ=1 → A=0 →
    expf(0)=1）。out[i]=expf(A[i])，ctor 存 λ'=f32(−logf(f32(w)))。
  - **本地复刻位级对齐（2026-11-27 收口）**：此前"λ' 差 ~1e-4"的真因
    不是 f32 求和序，而是 `estimateRescoreInterpWeights` 对
    **selected.count ≤ 1 的 lattice 直接返回 nil → 走了 (1e-8,1e-30,1)
    退化回退**（en1 的 determinize 后 compact 只有 1 条路径）。运行时
    `EstimateLinearWeights` 对 1 条路径照常估计；放宽后本地对
    **抓取到的 ctor3 权重**逐位一致（新抓
    `interp-en1new/en2new` + 既有 en6）：
    - en1 w=(2.1853603815e-29, 2.3355331504e-22, 1) →
      λ'=(65.993187, 49.8086319, −0) == 本地；
    - en2 w=(0.13453823, 1.8687117e-20, 0.8654617) →
      λ'=(2.00590682, 45.4264526, 0.144492149) == 本地；
    - en6 w=(7.8605979e-8, 7.6906927e-18, 1) →
      λ'=(16.3588181, 39.4065208, −0) == 本地（9 位）。
    E/M 步、三处 LSE、−15.9423847 地板、收敛 |B−A|≤eps=0.0009765625
    均与反汇编一致（0x5eccf4-0x5ed25c：E 步按 lane 外/位内，C−=D，
    M 步列 LSE，归一化后再判收敛、A←B，末 expf）。`Float(-log(Double(w)))`
    与 `f32(−logf(f32(w)))` 在全部实测值上同一 f32。

### 3.16 realign 词序列再分段（机制全闭合；zh 恒等、EN 已复刻 10/10）

证据链：`traces/pipe-en6.jsonl`（管线全景：NbestAsFsts→候选→union→
determinize(200)→⑥）；`traces/realign2-en6.jsonl`（门控值 + 每候选
RemoveEpsLocal 前后 FST dump，24 对 pre/post）；`traces/realign3-en6.jsonl`
（getInfoFromLinearLattice 输出的 tids/词 id/Word 表 + merge 位表）。

**0x56b7b0 不是替代分支**：`RealignTrace.py` 曾因 run() 被同名方法遮蔽
（从不 Continue）而 0 命中，导致"门控短路"的误判；实测（RealignTrace2
gate 断点）**en6 上 `TransitionIdToPhone(1)==[passData+0x340]==1 相等**，
`getInfoFromLinearLattice` 对每个候选都会调用，0x56b7b0 仅在 phone(1)
≠blank 配置时打警告 "Unexpected transition ID for blank" 并跳过（本资产
不走）。真实流程（runImpl 0x56b464，逐候选）：

1. **候选 = NbestAsFsts(① 输出按 lattice-beam=5 弧级剪枝后, n=[this+
   0x3b8]=32)**（内部 = Reverse 副本 → NShortestPath → ConvertNbestTo
   Vector；en6 24 条线性路径）。
2. **blank 弧清零**：ilabel==[WBI+0x18]（=742344 `<oos>`）的弧 il=ol=0
   （en6 候选无此类弧，0 命中）。
3. **getInfoFromLinearLattice（0x571320）**：走路径收集 tid 流（弧串
   接 + 末态 Final 串，值 ≥1）与词 id 表 v2（olabel>0）；扫描 tid 流：
   phone=(tid+1)/2，跳过 blankPhone=1 与自环 tid（奇数），**phone 的
   WordBoundary 类型（`AM-Conformer/word_boundary.int`，第一遍音素表）
   为 begin 时开新词**——Word.start=该 tid 序数、end=下一 begin 序数−1
   （末词 end=tids.size−1）、vecA=词内非自环 phone 表。词 id 按序回填
   v2。en6 实测 15 词：my[7,9) phone[10,12) number[13,17) is[18,23)
   five[24,27)[28,28)[29,31)[32,32)[33,43) one[44,46) two[47,49)
   three[50,50)[51,53) four[54,54)[55,57)。
4. **merge 位**（0x56b960-0x56ba64）：word k（0 基，k≥1）可并入 k−1
   ⟺ id 相同 && 双方 vecA 均单元素且相等 && prev.end∈[0,tids.size) &&
   **phone(tids[prev.end]) != blank**（空 span 的"幽灵词"边界序数上是
   真实音素 ⟹ 音频里没有这个词的独立空间）。tid 流的 blank 分布即
   音频真值信号：en6 的 five 边界 tid 交替 1/1004，产生 4→{1},{2},{3,4}、
   5→{1},{2+3},{4+5}、6→{1+2},{3+4},{5+6} 的分组。
5. **弧改写**（0x56bb6c-0x56bd80）：逐弧（跳过 ε 弧的位图检查，wordIdx
   只数非 ε 弧）——若 bit[wordIdx] 置位则把该词弧的 {il,ol} 清零成 ε；
   同时把可合并词 span 内、phone≠blank 的 tid 重写为 1（串在弧内改写，
   序数按拼接流全局计数）。
6. **RemoveEpsLocal（0x5736c4）**：ε 弧被前驱吸收——权重 (w1,w2) 相加、
   tid 串接；尾部 final-ε 弧（末权重）并入最后词弧。**路径总 w1/w2 不变**
   （数值验证：five#2=−31.4904=候选 −3.0339+−28.4565、four=−3.1743=
   −2.1652−2.7434+1.7344(final)）。
7. **union**（首候选 impl 为底 + Union 其余）→ **DeterminizeCompact
   Lattice**（同序列路径去重；en6 24 候选再分段后全部同一条 3-five
   序列）→ ConvertLatticeSkinny → redecodeLattice（am-fusion DP 跑
   **再分段后**的词序）→ ⑥ 逐词加 QNN8 → 最终选择。
8. tid 串在 DP 前被 ConvertLatticeSkinny 丢弃，故本地复刻只需词序层
   （`AppleFusionRealigner.resegmentWordIndices`，src/AppleRealign.swift：
   扫描+merge 位+丢弃被并入词；扫描词数与符号数不符时恒等回退）。
   zh 语料无连续重复词 → merge 位全 0 → 恒等（200×2+15×2+长音回归
   不变）；en6 复刻后 3-five 路径出现并胜出，**EN 10/10**。
9. ⑥ 之后 event26/27 的 determinize/nshortest（含 `<oos>` 弧、w1≈QNN
   增量的形态）= writeFinalResults 的结果 lattice 构造（MinimumBayes
   Risk + updateResultLatticeWithRescoreLatticeNew + CompactLattice
   ShortestPath），不影响文本选择（§3.7 同类记账）。


## 4. 分析工具与用法

**常用操作速查**（细节见 §4.1-4.6）：

- **抓 en-US oracle**：`xcrun simctl spawn booted
  ../ios27-speech-probe/SpeechTranscribeFileAny <绝对路径wav> en-US`。
- **本地认证跑法**：§4.4 命令行（bin/AppleASR-sim + `--am bnns` +
  `SIMCTL_CHILD_APPLE_ASR_RESCORE=1`）；改过 src 先按 §4.4 重编 sim。
- **zh 全量重认证**：`python3 tools/aishell_200_check.py punct|nopunct
  <tag>`（产出 eval/<tag>.jsonl，免模拟器探针）。
- **EN 样本对拍**：`python3 tools/en_sample_check.py`（10 条一次性
  oracle+本地对拍）。
- **跑 tracer**：一律按 §4.1 协议经 shell 包装脚本执行（自带轮询
  收尾）；自定义断点先看 §4.1 的时序/噪声警告。

### 4.1 捕获协议（所有模拟器端 tracer 通用；脚本已内置纯轮询无 sleep）

杀服务（localspeechrecognition）→ 轮询等它消失 → 起探针（后台）→
轮询 pid → python 纯忙等再 attach（`while time.monotonic()<end:
pass`）→ `xcrun lldb -b -p <pid> -s <cmds>`（commands 里
`command script import <abs>/<Module>.py` + 启动命令）。脚本跑完自动
收尾（等探针退出 → kill lldb）。

- attach 太早（≲1s，XPC 握手期间）→ 探针 4099、0 hits；太晚 → 错过
  事件（服务 ~3s 完成）。轻量 tracer 忙等 ~0.3s；重型断点集 ~3s。
- 断点过多拖垮 XPC：rescore 阶段研究一律 `CUTOFF_RA_ONLY=1`；全速跑
  第一遍用 ≤4 断点的精简 tracer。
- C++ 符号断点用 **regex**（`BreakpointCreateByRegex`，mangled 名子串）
  而非全名；纯命令模式（`-o continue`）下 continue 后进程易被信号终止，
  脚本回调模式（回调 return False 自动继续 + watchdog 收尾）才可靠。
- 每段只触发一次的早期事件用长拼接 wav：`data/long_x4.wav`（≈94s）。
- oracle 抓取：zh 用 `tools/recapture_oracle.py`（重抓 200 条）；
  **en-US 用 `xcrun simctl spawn booted ../ios27-speech-probe/
  SpeechTranscribeFileAny <abs wav> en-US`**。
- 本地解码器采样：`sample <pid> N -file out.txt`（sim 版先
  `pgrep -x AppleASR-sim` 拿容器内 pid）。

### 4.2 模拟器端 tracer（tools/，均经 §4.1 协议运行）

第一遍解码研究（全速，断点 ≤4）：

- `bash tools/sim_gap6_trace.sh <tag> <wav> [seconds]`（Gap6Trace）——
  第一遍全速主力：pe_entry（每帧 ProcessEmitting 入口：token 数/
  cutoff/adaptive）、prune、linkextra、expand（发射插入记录）。
  产出 `traces/gap6-<tag>.jsonl`；重建对拍 `tools/gap6_timeline.py`。
  Gap6Trace 命令支持 `--link-frames a-b`（仅该帧区间开 linkextra 热点断点）
  与 `--no-expand`（跳过 expand 断点）——用于只抓某段 prune 决策
  （如 2094 的 185-195）而不被全量事件拖慢。
- `bash tools/sim_clcompose_trace.sh <tag> <wav> [seconds]`（zh）/
  `bash tools/sim_clcompose_trace_en.sh <tag> <wav> [locale] [seconds]`
  （en）——**全部 compose LM 查询真值**：断
  ComposeDeterministicOnDemandFst::GetArc 入口；事件 query(state,
  label)/result(ok,weight,next)。注意 Cache 包装：trace 只记录 miss；
  trace 同时含第一遍与 rescore-stage 查询（靠 stage 字段/查询序区分）。
  **wav 必须传绝对路径（§2 限制 2）。**
- `tools/sim_decoder_trace.sh`（SimulatorDecoderTrace）——第一遍符号
  断点万能器：`--compose-trace/--compose-all`、`--rnn-only/--rnn-all`
  （RNN GetArc+上下文；--rnn-only 会加 `$x2 & 3 == 0` 条件断点过滤掉
  全部命中，EN 抓 RNN 用 `--rnn-all`）、`--label-filter a,b,c`、
  `--lm-oracle FILE`（Backoff (state,label)→(weight,next) 存取）、
  `--decodable-out FILE [--decodable-frames N]`、`--fbank-out/--window-out`。
  **自定义探针**：`--probe "xcrun simctl spawn booted
  .../SpeechTranscribeFileAny <wav> en-US"`（EN 全部捕获走这个）。用法模板：
  ```bash
  export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
  root=/Users/a0000/test/1106/zh-cn-offline-asr
  bash tools/sim_decoder_trace.sh \
    --out traces/<tag>.jsonl \
    --probe "xcrun simctl spawn booted $root/../ios27-speech-probe/SpeechTranscribeFileAny $root/<wav> en-US" \
    --decodable-out traces/<tag>-dec.jsonl --decodable-frames 100 \
    --max-seconds 30
  ```
  **判读警告**：`lm_return` 的返回断点有 LR 碰撞——1shot 弧
  （权重 19.977/29.55/32.54）会混入 piece 标签条目；判读前先按权重
  过滤，或以 `lm_getarc` 入口事件与 interp/oracle 捕获交叉验证。
- `bash tools/sim_cutoff_trace.sh`（CutoffTrace）——第一遍+rescore/
  realign 断点集。环境开关：`CUTOFF_RA_ONLY=1`（rescore 研究必开）、
  `CUTOFF_LATTICE=1`（①⑤⑥ 输入/输出 lattice）、`CUTOFF_LAT_IDS=1`
  （弧带 tid）、`CUTOFF_LAT_FULLPREC=1`、`CUTOFF_RNN_LAT=1` +
  `CUTOFF_RNN_CTX=1`、`CUTOFF_RAWLAT=1`（GetRawLattice 全量——第一遍
  对拍数据源）、`CUTOFF_NBEST=1`、`CUTOFF_NEPOP=1`。
  **EN 用 `bash tools/sim_cutoff_trace_en.sh <tag> <wav> [locale]
  [seconds]`**（SpeechTranscribeFileAny 探针；ra 事件字段：lm=s8、
  graph/acoustic=输入弧 w1/w2、srcpair[0]=输出源状态、dstpair=[输入
  目的状态,输出目的状态]；`CUTOFF_RA_LIMIT`（默认 400）覆盖 ra 条数
  上限）。

词 lattice determinize / ITN / 标点 / 长音频分段：

- `tools/PipeTrace.py`——管线阶段编排追踪（10 个关键函数断点 + 各阶段
  lattice dump；§3.16 的 determinize(200) 输入即来自它）。
- `tools/RealignTrace.py`——断 getInfoFromLinearLattice（0x571320）dump
  每候选路径的弧+tid 串与输出 tids/Word 表（2026-11-24 修复 run() 遮蔽
  bug：原版从不 Continue 导致 0 命中、"门控短路"误判；en6 实际每次都
  调用，见 §3.16）。
- `tools/RealignTrace2.py` + `bash tools/sim_realign2_trace.sh <tag> <wav>
  [locale] [seconds]`——realign 再分段定位 tracer：gate 断点（0x56b6d4
  实读 phone(1)/cfg[0x340]/WBI[0x18]/eager 位）、blank 弧清零命中
  （0x56b614）、RemoveEpsLocal 前/后候选 FST 全量 dump（0x56c204/0x56c208，
  x1/x23）。产出 `traces/realign2-<tag>.jsonl`。
- `tools/RealignTrace3.py` + `bash tools/sim_realign3_trace.sh <tag> <wav>
  [locale] [seconds]`——getInfo 输出表 dump：tids/词 id/list<Word>（0x56b740
  返回点）+ merge 位表与 vector<Word>（0x56ba68）。产出
  `traces/realign3-<tag>.jsonl`；`tools/parse_pipe_en6.py` 可解析
  pipe-en6 的各阶段 lattice 为路径表。
- `tools/RealignTrace4.py` + `bash tools/sim_realign4_trace.sh <tag> <wav>
  [locale] [seconds]`——⑥ 调用点（0x56c790 前/0x56c794 后）dump x2 =
  realign DP 输出（⑥ 输入）与 ⑥ 输出。产出 `traces/realign4-<tag>.jsonl`
  （enstress4 定案 ⑥ mix 语义的数据源）。
- `tools/sim_pipe_trace_en.sh <tag> <wav> [locale] [seconds]`——PipeTrace
  的 EN 包装：nbest_as_fsts 输入（= ① 输出剪枝后候选，含 w1/w2）+
  union/determinize/最终 lattice 全景。产出 `traces/pipe-<tag>.jsonl`。
- `tools/TantorTrace.py`——ITN/标点阶段重型 tracer（getFeatures 的
  word/wordB + 特征矩阵、doInference 输入矩阵 + 输出标签、applyLabel、
  nnet PropagateFnc）。zh 用 `bash tools/sim_itn_trace.sh [--wav X]`;
  **EN 用 `bash tools/sim_itn_trace_en.sh [--wav X]`**（短音频干净；
  长音频会被拖慢——改用 applyLabel-only）。
- `tools/TantorApplyTrace.py` + `bash tools/sim_apply_trace.sh [--wav X]
  [--out F] [--max-seconds N]`——**极简 applyLabel 单断点 tracer**：
  多段长音频可跑到最终累计流 pass（探针正常收尾）；zh ITN first-wins
  判别证据源。注意 lldb 数值噪声（§2 限制 4）。
- `tools/UtterTrace.py`——长音频分段 tracer（evalEndPoint 配置/逐行
  silFrames/返回值 fire 决策 + decodable 静音后验）。用法：
  `utttrace --out <abs>.jsonl --max-seconds N`（attach 延时 ≤0.3s）。
- `tools/FirstPassDump.py` + `bash tools/sim_firstpass_dump.sh`——词
  lattice determinize 第一遍研究（DeletePhones 入口 fst dump、
  ProcessTransition 任务流、minimal/initial hash 全表）。
- `tools/WordLatProbe.py`/`tools/DetSites.py`/`tools/RescoreTrace.py`/
  `tools/PhoneDetBeam.py`——determinize/rescore 调用点定位与回溯。

极简/专用捕获器（少断点近全速）：

- `tools/HeadsTrace.py`——2 断点：闭包前沿全量 + s9。
- `tools/NePopTrace.py`——单断点：闭包工作向量逐次 pop（对拍
  `tools/nepop_cmp.py`；运行时 frame F == 本地 f=F−1）。
- `tools/Probe118.py`——[0x118]/[0xd0]/[0x127] 与 token 位域实读。
- `tools/HashProbe.py`——ProcessEmitting 入口容器字段实读（改容器
  语义前先用它）。

### 4.3 LLDB 轻量结构探针（对象字段/混合输入实读）

- `tools/RnnBiasProbe.py` + `bash tools/sim_rnn_bias_probe.sh <tag>
  <wav> [locale] [seconds]`——单断点 RecurrentNeuralDeterministicFst::
  GetArc，按 this 指针去重后 dump [this+0x18]=窗口、[this+0x1c]=OOV 词、
  **[this+0x20]=OOV 偏置**。产出 `traces/rnnbias-<tag>.jsonl`。
  zh 大音频断点过密会拖慢（超时前值已落盘）；EN 用短 wav（en1 ~10s）。
- `tools/InterpProbe.py` + `bash tools/sim_interp_probe.sh <tag> <wav>
  [locale] [seconds] [mix-limit]`——断插值构造（0x18bc4c，dump 组件表
  (shared_ptr,λ)+WeightType+flag）与 GetInterpolatedWeight（0x18c940，
  dump 每次混合的 λ 数组与输入权重向量；+inf = 该 lane 无弧）。
  产出 `traces/interp-<tag>.jsonl`。判读：输入权重向量序 = 组件序
  (vccom, 1shot, RNN)。

### 4.4 本地主解码器（bin/AppleASR-sim，模拟器内跑——认证路径）

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
root=/Users/a0000/test/1106/zh-cn-offline-asr
SIMCTL_CHILD_APPLE_ASR_RESCORE=1 \
  xcrun simctl spawn booted $root/bin/AppleASR-sim <绝对路径wav> \
  --mode tlg --json --am bnns \
  --asset-data $root/models/<EmbeddedSpeech-zh_CN/assistant.zh_CN|\
EmbeddedSpeech-en_US/assistant.en_US>/AssetData \
  --coreml-models $root/models/<CoreML-zh_CN|CoreML-en_US>/compiled
```

`--am bnns` 是认证路径（QNN/AM 数值 = 模拟器）；`--am coreml/mil` 为
对照后端。macOS 版 `bin/AppleASR` 参数相同（数值非认证，§2 限制 1）。
只改 src 后快速重编 sim 版（build.sh 全量较慢）：

```bash
xcrun --sdk iphonesimulator swiftc -O -whole-module-optimization \
  -parse-as-library -target arm64-apple-ios26.2-simulator \
  -import-objc-header src/kaldi_fbank.h -lc++ \
  src/AppleFST.swift src/ApplePhoneDet.swift src/AppleQNNLM.swift \
  src/AppleAssetConfig.swift src/AppleRealign.swift src/AppleITN.swift \
  src/MILEvaluator.swift src/AppleTantorAssets.swift src/AppleTantor.swift \
  src/BNNSQNN.swift src/BNNSAM.swift src/KaldiFbank.swift \
  src/qnn_options_shim.c src/kaldi_fbank.c src/kaldi_srfft.cc \
  src/AppleASR.swift -o bin/AppleASR-sim
```
（macOS 版把 `--sdk/--target` 换成 `xcrun --sdk macosx swiftc` 去掉
target 即可。）

关键环境变量（sim 版经 `SIMCTL_CHILD_` 前缀传入）：

- `APPLE_ASR_RESCORE=1`：启用 rescore + realign + 最终选择（gate 用）。
- `APPLE_ASR_SEGMENTS`：**默认开启**（非 "0" 即开）——长音频分段；
  `=0` 退回整段单次解码对照。
- `APPLE_ASR_PUNCT=0`：关闭神经标点层；`APPLE_ASR_PUNCT_DEBUG=1`：
  逐 token punc 标签/概率/阈值判定；`APPLE_ASR_ITN_DEBUG=1`：逐 token
  ITN 标签/改写；`APPLE_ASR_ITN_ROWS=1` / `APPLE_ASR_PUNC_ROWS=1`：
  逐行分类器输入（id:feats）——对拍运行时捕获矩阵。
- `APPLE_ASR_SEGMENT_TRACE=1`：逐帧 SEG 行（best 路径词数/尾静音——
  对拍 UtterTrace 捕获，运行时 row F == 本地 frame F-1）；
  `APPLE_ASR_VAD_DUMP=1`：逐 chunk VAD 静音后验。
- `APPLE_ASR_PHONE_DET`：**默认开启**——词 lattice determinize 本体；
  `=0` 退回旧 DP 超集路径对照。`APPLE_ASR_PHONE_DET_BEAM`（默认 5.0）
  覆盖；`APPLE_ASR_PHONE_DET_DUMP=<绝对路径>` dump determinize 输出。
- `APPLE_ASR_HASH_ORDER`：**默认开启** HashList 桶序；`=0` 对照。
- `APPLE_ASR_KEYDUMP=1`：逐帧 KH/K/P 行（对拍 cutoff head）；
  `APPLE_ASR_COMPOSE_SEQ=1`：逐 compose 查询 CQ 行（对拍
  clcompose 捕获，`tools/cq_weight_diff.py` 全量弧级比对）；
  `APPLE_ASR_RNN_TRACE=1`：逐 RNN 弧行（对拍 en-rnn 捕获）；
  `APPLE_ASR_CLOSURE_TRACE=<frame>`/`APPLE_ASR_ARC_TRACE=<frame>`：
  该帧闭包/发射明细。
- `APPLE_ASR_RESCORE_DEBUG=1` / `APPLE_ASR_MULTISTAGE_DEBUG=1`：rescore/
  最终选择逐弧/逐路径调试（EN 下另打印 `rescore-λ` 行：首遍与 EM
  估计的 λ' 数组，对拍 interp 捕获；`pdpath` 行含逐路径
  rescored/w1/w2/s8）。
- `APPLE_ASR_RAW_PATHS=1`：phoneDet 分支打印 raw lattice 全部路径
  （词分布 + first-pass w1/w2；realign 候选研究用）。
- `APPLE_ASR_PHONE_DUMP=-1`：dump phone_act 逐帧 + 先验（→
  `tools/realign_check.py`）。
- `APPLE_ASR_SEQ_DUMP=<绝对路径>`：rescore 可见 lattice 全量明细；
  `APPLE_ASR_PRUNE_TRACE=<绝对路径>`：逐 prune pass 逐链接决策。
- `APPLE_ASR_AM_INPUT_DUMP=1`：逐 chunk 打 AMD/AMDO（每 arg 全量位型
  校验和 + 前 8 值）——对拍 bnnsx/bnnsx_ret 捕获，验证 AM 输入/输出
  逐位一致（§6.7-2094）。`APPLE_ASR_AM_LOGSOFTMAX=1`：恢复 decodable 层
  对 AM log-posterior 的二次归一化（旧行为，仅 A/B）。
- `APPLE_ASR_LINK_DEBUG=<label>`：raw-lattice 终剪时打印该 output label
  的每条链接（survived/extra/e/子链接）；`APPLE_ASR_DP_DEBUG=<label>`：
  沿该 label 的 token 链递归打印 extra DP 视图。
- `APPLE_ASR_FINAL_FRESH_DP=1`：终剪改回"全新 frame-map 反向 DP"（旧
  行为，会丢 name 类弧，仅 A/B）；`APPLE_ASR_DP_REACH=1`：DP 走 link
  闭包而非仅 frame-map；`APPLE_ASR_PRUNE_ALL=1`：每次 prune 走全帧
  PruneForwardLinks（对照 mustPrune 标志优化）。
- `APPLE_ASR_FINAL_SYMS=1`：多阶段最终选择时打印被选路径的 wordIDs/
  输出符号/显示串/tokens（定位渲染丢词一类问题）。
- `APPLE_ASR_EM_DEBUG=1`：EM 估计（GetBestInterpWeights 复刻）打印
  路径总数/选中数/每条 nil 原因（laneArc/wordMap/logp/laneFinal）。
  `APPLE_ASR_EM_SINGLE_DISABLE=1`：恢复旧的 selected>1 守卫。
- `APPLE_ASR_ORACLE_START=<n>`：`--lm-oracle` 的初始 compose 状态
  （默认 0；见 §7-6 的捕获限制说明）。
- `APPLE_ASR_SERIAL_INIT=1`：关闭资产并行初始化（A/B 对照）。
- 计时诊断：JSON 输出 `phase_timing`（encode_vad/encode_am/init_* 分解）
  与 `tlg_timing`。
- 其余实验开关见源码（`APPLE_ASR_LM_LANES`/`APPLE_ASR_BIGG_FILES`/
  `APPLE_ASR_FAITHFUL_SEED`/`APPLE_ASR_PIECE_LM` 等）。

### 4.5 对拍/分析脚本（python3 tools/）

- `aishell_200_check.py [punct|nopunct] [tag]`：zh 200 条本地版 vs
  存量 oracle 全量重认证（免模拟器探针；产出 `eval/<tag>.jsonl`）。
- `thchs30_check.py <tag> [dir]` / `thchs30_nopunct_check.py`：THCHS
  泛化对拍（sim oracle + 本地；`dir` 可选，如 `../data/thchs30-new10`）。
  新样本：`tools/fetch_thchs30_sample.py [count] [skip] [outdir]`（curl
  流式 OpenSLR 18，免整包下载）。
- `en_sample_check.py [wav ...]`：EN 10 样本对拍（探针 oracle
  SpeechTranscribeFileAny en-US vs 本地 sim，逐条 exact；绝对路径即可
  跑任意新语料）。LibriSpeech 新样本：OpenSLR 12 test-clean.tar.gz 流式
  取 flac（16 kHz 单声道）+ `ffmpeg -ar 16000 -ac 1 -sample_fmt s16`。
- `cq_weight_diff.py <cq.log> <clcompose.jsonl> [tol]`：本地 compose 流
  vs 运行时捕获的全量弧级权重对拍（cache-miss 去重）。**注意**：运行时
  trace 含 rescore-stage 查询、无 result 的 query 会错位配对——分歧须
  回原始 query/result 序列复核。
- `cq_diff.py` / `cq_merge.py` / `cq_delta.py <cq.log> <clcompose.jsonl>`：
  compose 查询流对拍（首个分歧定位）。
- `gap6_check.py <SEQ_DUMP> <rawlat.jsonl>`：本地 rescore 可见 lattice
  vs CUTOFF_RAWLAT。
- `gap6_timeline.py <gap6.jsonl>`：从捕获重建运行时逐 pass 链接决策。
- `gap5_check.py <tag> <rawlat.jsonl> <cutoff.jsonl>`：词 lattice 变体
  选择对拍（约束 DP）。
- `rawlat_check.py` / `rawlat_span_cmp.py`：raw lattice 最优路径逐弧/
  按词 span 对拍。
- `realign_check.py <tag> <phone_dump> <cutofffp.jsonl>`：§3.4 公式
  独立验证器。
- `tid_decode.py` / `unit_parse.py`：realigned tid→音素/单元解析。
- `kh_cutoff_cmp.py <kh.log> <cutoff-0092.jsonl>`：本地 KH vs 运行时
  闭包前沿。
- `nepop_cmp.py <nepop.jsonl> <ne.log> <runtime_frame> <cq.log>`：闭包
  pop 流对拍。
- `w1_span_check.py`：compact 弧词级对拍。
- `pd_dump_cmp.py A.json B.json [--round N]`（**--round 按捕获精度舍入
  后比**，否则双重舍入误报）+ `--paths`：determinize dump 逐位/路径
  级对拍；`pt_task_cmp.py <rawlat.jsonl> <pt2.jsonl>`：任务级位级重放。
- `recapture_oracle.py`：重抓 zh 200 条含标点 oracle。

### 4.6 资产/模型探针

- `bin/FSTProbe <fst> [--arc state:label]`：读任意量化 FST 确定性弧
  （backoff 语义，与运行时 Backoff GetArc 位精确）。
- `bin/TLGSymbolProbe [--asset-data DIR] sym=<id>|word=<id>|<文本>`：
  wordmap 符号 id ↔ 原始符号串/displayText。
- `bin/QNNLMProbe(-sim)`：QNN 探针。`--lookup 名字`；`#<wordId>` 按 id
  打分；`--context a,b,c --word X --context-size N`（第一遍窗口 3、
  rescore 窗口 8；EN 打分传显式 [2]=BOS 上下文）。改过
  `AppleQNNLM.swift` 后手动重编（build.sh 不含）：
  ```bash
  xcrun --sdk iphonesimulator swiftc -O -parse-as-library \
    -target arm64-apple-ios26.2-simulator \
    -import-objc-header $root/src/kaldi_fbank.h \
    $root/src/AppleQNNLM.swift $root/src/BNNSQNN.swift \
    $root/src/qnn_options_shim.c $root/tools/QNNLMProbe.swift \
    -o $root/bin/QNNLMProbe-sim
  ```
- `bin/RNNPairsCheck(-sim) <pairs.json>`：批量校验捕获 RNN 弧
  （`traces/rnn-pairs-0010-first.json`，应得 453+24+0）。
- `bin/PunctuationProbe`：punc 模型直接对拍（stdin JSON：{model,
  tokens, features, tokenPosition} → 逐行 logits）。
- `bin/TantorProbe`：Tantor 资产结构探针（VOCAB_OUT=/TOKENS_OUT= 导出）。
- `bin/TantorNnetCheck <asset> <trace.jsonl>`：Tantor nnet 对捕获矩阵
  重放校验（注意 punc 53 行矩阵的 expected 标签有 lazy-emit 错位，
  判读以 11/12 行 ITN 矩阵为准）。
- `bin/HammerProbe`：post-ITN hammer FST 改写探针。
- `tools/ActionFSTProbe.swift`：枚举 ITN/punc 全部 action FST 对给定
  token 的改写结果（编译命令见文件头注释，链接 Tantor 源）。
- `bin/ArcLabelScan <tlg.fst> <map.i32>`：TLG 全弧 ilabel 统计。
- marisa trie 验证工具链（按需重建于 /tmp）：marisa-trie v0.2.6 官方源
  （jsdelivr/codeload，直连 GitHub 会失败）编出 dump/lookup/rev，
  配 relabel 向量逐 key 对拍 source.vocab。
- **EAR `__cstring` 直读**：mach-o 段映射（VMA 0xae1da0 起）+ NUL
  分割建 addr→string 表，再按反汇编 adrp/add 引用查串。
- determinize 对拍：`bin/AppleASR dummy.wav --phone-det-check <rawlat.
  jsonl> --phone-det-dump <out.json>`（macOS 版即可作 oracle 宿主）。

## 5. 当前进展（已实现并经捕获验证）

源码入口：`src/AppleASR.swift`（管线编排 + 尾部 flush §3.6 + 分段段
循环 + `--phone-det-check` 自测入口 + NativeModels VAD/AM 并行）、
`src/AppleFST.swift`（第一遍解码（HashList §3.8 + 闭包 §3.9/3.10 +
分段回调）+ rescore DP + PHONE_DET 候选生成 + **bigGMix 三 lane 插值
（位精确 GetInterpolatedWeight 复刻 §3.14：lane λ=f32(−logf(f32(w)))、
项序 (vccom,1shot,RNN)、阈值 −15.9423847、Gneg 线性外置、piece 标签
主组件缺席/RNN 状态不动）+ ilabelOffsets 声学前端 + 最终选择 ms3 块 +
classifierToken + **① EN 增量（§3.15：interpolateMixWeight 共用混放
重放、estimateRescoreInterpWeights = GetBestInterpWeights EM 复刻、
s8=W_rescore−W_first、final 同式、⑥ 原始 QNN8 权重）**）、
`src/ApplePhoneDet.swift`（determinize 本体 §3.11）、
`src/AppleRealign.swift`（realign DP + **resegmentWordIndices = §3.16
再分段复刻：tid 流扫描（begin 音素开词、span/end/vecA）+ merge 位 +
被并入词丢弃；词数不符恒等回退**）、`src/AppleQNNLM.swift`（QNN +
FNV-1a 缓存 + displayText 复合词 `_`→空格 + **wordMap.oovBias =
f32(ln(#symbolToWord==1)) 资产派生 OOV 偏置**）、`src/AppleTantor.swift`
（TantorITN + TantorPunctuator + punc 维度动态读取 + 全串正则 +
尾句号条件剥离 + CapitalizePunc 门 + rewriteApplyDefault `_`→空格）、
`src/AppleTantorAssets.swift`（资产加载）、`src/BNNSAM.swift`（MIL 文本
形状解析）、`src/AppleAssetConfig.swift`（decoder 配置 + recognizer
`*` 选择 + bigG/ilabel 键解析）。

1. **zh 第一遍解码**：Compose(Backoff(Gneg), QNN-ctx4) 主 LM、声学前
   端、RNN suffix(4) 窗口、final、展开门控、首帧闭包、尾部 flush——
   raw lattice 赢家路径逐弧位级；477 RNN 对拍不变。
2. **HashList 桶序（默认）**：容器语义完全逆向；0039 全 125 帧集合逐
   id、compose 查询流全程对齐。
3. **闭包工作向量**：反汇编全闭合（新建或改良均重入队）。
4. **prune 语义**：22.9 万条捕获决策重建对账闭合。
5. **词 lattice determinize（PHONE_DET，默认）**：fork 全部语义位级验
   证（无排序闭包/always-create/Floyd 堆/superfinal 门控关闭）；弧级
   逐弧一致（0039/0011）；超集规则保留为 `=0` 对照。
6. **rescore/realign RNN**：8 项窗口 + FNV-1a 缓存；逐词增量位级。
7. **fusion realign**：行数 R、HMM 结构、A/C/D 单价、每词常数、先验
   发射全部闭合（realign_check 全路径 w1 残差 0.0000）。
8. **最终选择**：argmin 0.8·s1+0.2·s3；0039 端到端差 = fp32 噪声级。
9. **TantorITN + TantorPunctuator**：全链路（带 tag token 流 + 阈值
   门控 + action FST + 多块合并 ITN first-wins/punc later-wins）；
   aishell_0001 逐位。
10. **长音频分段（§3.13）**：逐行尾静音回调（156/156 位级）+ fire 判据
    + VAD 门控 + 批尾 drain + 每段独立全管线；long2/long3 逐字一致。
11. **en_US 英文支持（§3.14/§3.15/§3.16）**：位精确插值 LM（Gneg 线性外置 +
    RNN@0.94 主 lane + vccom/1shot lane）、piece 标签 lane-only 弧、
    OOV 偏置资产驱动、label_pdf_map 公式、ilabel_scores、BNNSAM 动态
    形状、Tantor EN 全部语义；① rescore EN 语义（s8=W_rescore−
    W_first + GetBestInterpWeights EM 复刻 + ⑥ 原始 QNN8）；**realign
    词序列再分段（§3.16：tid 流 begin 扫描 + merge 位 + ε 吸收，
    4/5/6-five → 3-five）**；**10 样本 10/10**（第一遍 compose 流位级 +
    ① 24/24 路径 w1 ≤1e-4 + 再分段逐弧数值验证）。
12. **性能**：sim 认证版持平模拟器；macOS 原生版快 34%。
    已实施优化全部逐位一致：VAD/AM 并行、VAD 延迟 join、wordmap 惰性
    symbolIDs、TLGDecoder.init 单遍分类、wordID symbolIndex 快路径、
    闭包热路径、发射源配对化、LM advance 每标签缓存、并行初始化、
    词典懒解析、displayCache 按需化。
13. **端到端认证**：zh 200/200 ×2 + THCHS 15/15 ×2 + long2/long3 +
    itn-boundary-1/2 逐字一致 + RNN 477；EN 10/10（§3.16 再分段闭合后
    复跑，enreseg1 基线：zh 双 200/200 保持 + long/itn-boundary 逐字 +
    EN 全 10 样本 exact）。

## 6. 剩余差距（距"100% 一致"的构成）

1. **fp/BNNS 噪声边界（不可消除）**：逐弧 ±4e-6 执行噪声 + 求和次序
   差 → 路径级 ~2.4e-3；闭包 8 帧链内重排（§3.10）；macOS 版 1/200
   近平票翻转即其宿主投影——**认证用 sim 版不受影响**。
2. **①⑤⑥ 弧级 w2 切分 vs tid 行归属（无后果记账差）**：0164 观察到
   弧对在两弧间互补挪移 w2（路径总值不变）。
3. **call-2（⑤）float& 标量记账（无消费者，§3.7）**：对齐 score 字段
   时再补。
4. **EN 泛化集小**：10 条 TTS 样本 + 13 条压力样本；真实语音未覆盖。
5. **EN 句尾词丢失（2026-11-24 发现；2026-11-26 定位到 AM 尾帧）**：
   enstress6（"by then"→"by"）/enstress11（"showed up"→"showed"）——
   本地**第一遍 raw lattice 即缺末词**。2026-11-26 逐层对拍（全部有证据）：
   - **rawlat tracer 已可用**（旧结论"EN dump 未出"作废）：
     `traces/cutoff-en-enstress6raw.jsonl` 完整 rawlat（271 states/385 arcs，
     无截断）。rawlat 的 il/ol = 大 LM 词 id，解码须用
     `qnnlm/words.symmap`（EN 742436 项；**非** TLG/lexicon——故
     `TLGSymbolProbe word=705616` 报 <no-word> 是查错表）。运行时最优路径
     = `she had had enough of the noise by then`（含 then=词721404/片1480）；
     本地文本 `…by`（7 条 RAW_PATHS 无一含 1480/721404）。
   - **非帧数/flush 差**：两侧均解码 **N=35** 片帧（§3.6 公式：
     fbank=193→padded=213→N=35），35 token 序列仅**第 33 号发射帧**不同：
     运行时=片 1480（收尾 then），本地=blank；其余 34 帧逐 token 相同。
   - **分歧在 AM 侧，非解码/图/剪枝**：把运行时 decodable 行经
     `--decodable-oracle`（capture_decodable 的 {frame,scores} jsonl 直接
     可喂）覆盖本地 AM → 本地输出 `She had had enough of the noise by then`
     **exact**，raw paths 止于 `…1016,1,1,1480`。
   - **结构性而非近平票**：运行时 frame 33 对 then 片极自信——label1480→
     pdf370，raw score **−0.132**（×2=−0.264），blank(pdf0)=−9.09；阈值
     −12。故 enstress6/11 属**可修**（非 §6.1 噪声类），根因在本地 AM 该
     尾帧的输出与运行时不同。
   - **边界敏感性**：给 enstress6 尾部追加 ≥100ms 静音再解码 → 本地即
     恢复 `…by then`（0/100/200/300/500ms：0 丢、其余全对）。末词恰压
     flush 窗边界时触发。
   - **根因=流式 mask 的位置/截断错（2026-11-26 定案，已修复）**：
     用 `CUTOFF_LEAN=1` 抓运行时 `BNNSGraphContextExecute`（bnnsx/bnnsx_ret，
     9 次 = 9 个 conformer chunk，与本地一致）。9 个 chunk 的输入 feat
     逐帧相同（call7 row0=fbank168、call8 row0=fbank192，silence 填充
     `silence-fbank.txt`=[5.47,6.65,…] 两侧一致），chunk0-7 输出 rows0-31
     与本地**逐位相同**（then pdf370：−17.656/−18.250/−15.656/−13.500；
     blank 仅差恒定 ilabel offset −0.5）。分歧仅在**第 8 chunk（rows32-35）**。
     真因：运行时 `wp_masks`/`ph_masks` 每 chunk 置 1 区间为
     `[128−full, 128−full+min(full, limit))`（full=4(k+1)/8(k+1)，
     limit=N(35)/R(70)）；被 limit 截断时**尾部留 0**。实测 chunk8：
     wp 从 92 起 35 个（92..126，127=0），ph 从 56 起 70 个（56..125）。
     本地旧 `fill(valid:)` 是"末对齐 min(full,limit)"（chunk8=93..127 或
     58..127）→ 位置偏 1/2，把 padding 位置 mask 进来、真实位 mask 掉，
     污染 chunk8 注意力 → then 丢。仅当 `full>limit`（末 flush chunk）才
     偏位，故只影响贴边界样本（enstress6/11），其余无差。
   - **修复**（`src/BNNSAM.swift` `run(feat:wordpieceLimit:phoneLimit:)`，
     `AppleASR.swift` 传 decodeRows/realignRows）：mask 改为
     `fill(start:128−full, count:min(full,limit))`。**门控全过**：zh
     200/200 nopunct + 200/200 punct；en-sample 10/10；en-stress
     10/13→**12/13**（enstress6/11 转 exact，仅余 enstresslong1=§6.6
     大写，与本修无关）；THCHS-30 15/15。
6. **EN 多段段首大写 — 已修复（2026-11-26）**：enstresslong1 "0. no no
   no" → 运行时 "0. No no no"，本地 "no"。**根因=句首大写归一化**：抓
   enstresslong1 的 ITN/punc 输入矩阵，本地与运行时**逐行零差**（ITN
   0/33、punc 0/34）；两者第一个 "no" argmax 都是 label 9（大写+逗号，
   含 RewriteCapitalizePunc），阈值(0.7) 掉为默认→丢大写。真因是运行时
   有一个**跟随"真实追加的句末标点"的大小写归一化**：对紧随"punc 模型
   **追加**（非词内缩写点）的句末标点（. ?）之后的 token 改写首字母
   大写——第一个 "no" 紧随 "0."（label5 追加）→"No"，后两个 "no" 前驱
   非句末→"no"；"Mr. never" 的 "Mr." 是词内点（不追加）→"never" 保持小写。
   修复：`AppleTantor.swift` punctuate 末尾按"appended 句末标点"判定加
   归一化大写（与 §6.7 的剥离同一"追加 vs 词内"判据）；阈值门控、label、
   ITN/punc 输入均不变。**en-stress 13/13**（全集）。
7. **EN 真实语料近平票（LibriSpeech，2026-11-24 起）— 大半已修复
   （2026-11-26）**：
   - **8455（"Mr." 后尾句号剥离）—已修复**：真因=剥离判据把"前文含
     `.` 即视为已有句末标点"，而 "Mr." 的词内点是缩写非句末。改为
     "earlier 句末 = 某前 token **追加**了句末标点（值以句末标点结尾而
     原文不以之结尾）" →"Mr." 不算→剥 "Brown."。`AppleTantor.swift`
     剥离块。
   - **4970（"him. Ruth" vs "him Ruth"）—已修复**：根因=正则特征表**第三
     列是 token 反斜杠 TAG 上的类**（`((letter)|(uppercase-letter)|
     (pronoun))`），本地误当"后词正则"→"I\pronoun"（单字符 "I"）漏掉
     feature 9 → 上下文 punc 模型把 "him" 推到 0.767>0.75 追加句号。
     修复：`AppleTantorAssets.tag()` + 两处特征器把第三列匹配到 tag
     （zh 第三列全 ".*"，安全无回归）。
   - **2094（name vs neck）—已修复（2026-11-27）**：真因两条，均非 AM：
     - **AM 位级一致（铁证）**：2094 全 60 chunk 的 AM 图全部输入与运行时
       bnnsx 捕获逐 arg 位型校验和**全部相同**（含 786KB attention K/V、
       mask/offset），chunk0 输出 first8 == 运行时 decodable 行（blank −1e-5
       …）。本地 BNNS 执行图 == 运行时 CPU Graph 执行。
     - **decodable 二次归一化（已修）**：AM 输出本就是 log-posterior，
       `TransitionAcousticMap` 还无条件做了一遍 log-softmax，等于每帧多减
       一个 f32 log(Σexp) 残差（~1e-5；6000 项 float 求和序差），解码
       cost_min 逐帧累积漂移。运行时 OnlineDecodableMatrixScaledMapped 只
       做 offset/−12 阈值/×2.0。修复：默认直接用 AM 行
       （`APPLE_ASR_AM_LOGSOFTMAX` 恢复旧行为）。
     - **raw-lattice 终剪 extra 来源（已修）**：第一遍 raw lattice 终剪原先
       重建一个 frame-map 反向 DP；但 PruneTokensForFrame 会把一批 token
       移出 per-frame 哈希却仍保留为 link target，DP 跳过它们 → 目标 extra
       =+inf → 其弧（ol=665054 "name"，解码期 extra=0 本该保留）被丢。
       运行时 PruneActiveTokensFinal 末尾是 **delta=0 的全帧 PruneForwardLinks
       扫描**，用的正是解码期已收敛的 token.extraCost。修复：mode-3 默认
       以 `token.extraCost` 填充 extraCost（`APPLE_ASR_FINAL_FRESH_DP`
       恢复旧 DP）。
     - 证伪旧结论："AM 输出差 ~1e-5 / BNNS 编译图不同"——那 1e-5 即上面的
       log-softmax 伪差；"喂真 AM 漂移降到 1e-6" 亦因此。运行时 rawlat 的
       name 路径 gap=4.822（< lattice-beam 5.0）与本地现一致。
     - 门控（2026-11-27 全绿）：zh 200/200 punct+nopunct、THCHS 15/15、
       en-sample 10/10、en-stress 13/13、**LibriSpeech 35/35**。
     - 附带保留（2026-11-26 已按反汇编精确化、门控安全）：ProcessEmitting
       与 PruneForwardLinks 的 f32 结合序（graph 先于 acoustic；combined
       弧权单次 fadd）。
   - **渲染 overlap 规则误删词（2026-11-27，新音频发现）**：`renderOutput
     Text`/`renderOutputTokens` 的"不同符号但显示文本是前文后缀 → 视为
     BPE B/I 边界重发而跳过"（例子 情况 + /况_B/）没有限定"BPE 片段"，
     于是 en_US "admit" + "it" 中 "it" 恰是 "admit" 的字符串后缀 → 被
     丢弃（first-pass/rescore 命中 "admit it the"，输出成 "admit the"，
     并连带标点断句错位）。修复：仅当**当前符号是带标签的 BPE 片段**
     （`/X_B/`、`X_I`…，`isBpePieceSymbol`）才允许跳过。修复后未见
     LibriSpeech 说话人 1995 的 0010 exact，全部门控不变。

## 7. 接下来做什么

**zh 无待办算法差距**（§6.1-6.3 为不可消除/无后果项）。按优先级：

1. **EN 句尾词丢失（§6.5）—已修复（2026-11-26）**：根因=流式 conformer
   的 `wp_masks`/`ph_masks` 位置在末 flush chunk（`full>limit`）被本地
   末对齐而非运行时的 `[128−full, 128−full+min(full,limit))`，把 padding
   位 mask 进来污染注意力 → 丢末词。已在 `BNNSAM.swift` 按
   `fill(start:count:)` 修复，传 decodeRows/realignRows。enstress6/11
   exact；门控 zh 200/200×2、en-sample 10/10、en-stress 12/13、
   THCHS-30 15/15 全过。**完成**。
2. **EN 段首大写（§6.6）—已修复（2026-11-26）**：真因=运行时"跟随真实
   追加句末标点的首字母大写归一化"（非 \*CapitalizePunc 标签，ITN/punc
   输入均零差）。`AppleTantor.swift` punctuate 末尾加归一化（追加 vs
   词内点判据）；en-stress 13/13。**完成**。
3. **EN 标点近平票/缩写句点（§6.7）—8455、4970、2094 全修复**：
   8455=剥离判据改"追加句末点"排除缩写词内点；4970=正则特征第三列按
   token TAG（class）匹配（feature 9）；**2094（2026-11-27）=decodable
   二次 log-softmax + raw-lattice 终剪 extra 来源（改用解码期
   token.extraCost）两处修复**，见 §6.7-2094。**LibriSpeech 35/35**。
4. **EM 位级精化—已收口（2026-11-27）**：真因=单路径 lattice 被
   `selected.count>1` 的守卫挡掉→退化回退（非求和序）。放宽后 en1/en2/
   en6 的 λ' 与运行时 ctor3 捕获**逐位一致**（§3.15）。回退开关：
   `APPLE_ASR_EM_SINGLE_DISABLE=1`。
5. **EN 泛化扩充**：真实英文语料（LibriSpeech 35 条 **35/35**；另未见
   说话人 1995 的 10 条 **10/10**）+ ITN 长尾（货币/日期/电话/度量）+
   多段长音/连续重复词压力样本（`../data/en-stress/` 13 条 13/13）。
   新语料抓取：LibriSpeech test-clean（OpenSLR 12，flac 16k 单声道，
   ffmpeg 转 s16 wav），THCHS 用 `fetch_thchs30_sample.py count skip out`。
6. **EN oracle 模式适配验证—已定位为工具/捕获限制（2026-11-27）**：
   - 既有 `en-lm-oracle-*.txt` **不是第一遍 LM oracle**：统计 en6 文件
     9856 条中 label 12205 占 9596、state 6084 占 7207，是 piece 语义
     的一次 Backoff dump；且 jsonl 的 `lm_getarc` 显示**至少 3 个不同
     `BackoffDeterministicOnDemandFst` 实例**（不同 `this`，起始 state
     0/9/35…）被合并进单表 → 单一 (state,label) 键空间不成立。
     旧硬编码初始 state=6 即来自更早的另一份 dump，喂新文件 1391 miss、
     空输出。
   - **compose 级**捕获（`clcompose-en-*.jsonl`，含 state/label/weight/
     next）才是与 `lmGraphState.first`（compose 状态，起始 0）同空间的
     oracle。转成 tsv 格式（weight→f32 位型）后传入可解出 en6 主文
     "My phone number is …"，但仍有 ~1500 个 (state,label) miss——因为
     clcompose 只记 cache-miss，运行时后续走缓存命中/跨阶段未重查的键
     不在表中，且 oracle 替换整段 LM 后本地会探到运行时从未查询的组合。
   - 结论：`--lm-oracle` 只能作近似反查（初始 state 默认改为 compose
     起始 0，`APPLE_ASR_ORACLE_START` 可覆盖）；要“完全复刻”需新增
     按实例键控的**全量** Backoff/Compose 捕获，超出生产路径范围
     （生产路径不依赖 oracle）。
7. **zh 泛化抽查继续**（方法同 THCHS-30：新音频 → oracle → 逐条 exact）。
   2026-11-27 已加 THCHS-30 新 10 条（未见）**10/10**；
   THCHS-30 默认预设 15/15 不变。
8. **性能（可选）**：sim 版剩余 6% = closure 热路径 Swift 常量因子，
   深度微优化风险/收益比转差，暂缓。
9. 纪律：每次结论写回本文件；不引入未经捕获验证的路径。

## 8. 关键地址速查（EAR framework 文件偏移，arm64）

| 功能 | 偏移 |
|---|---|
| quasar::RescoreLatticeWithLanguageModels | 0x5eed18 |
| RescoreCompactLatticeWithDeterministicOnDemandFst（①⑤⑥） | 0x8f7f2c |
| （rescore 每弧成本断点 ra/rarc） | 0x8f8284 |
| CompactLatticeShortestPath | 0x8f76d4 |
| quasar::DeterminizeCompactLattice | 0x5edd94 |
| GetTotalCostFromLinearCompactLattice | 0x5ed438 |
| OnlineLmRescoringDecoder::rescoreLatticeWithLanguageModels | 0x272528 |
| OnlineLatticeBiglmFasterDecoder::runImpl / finishDecoding | 0x3e3d58 / 0x3e64dc |
| OnlineLatticeBiglmFasterDecoder::decodeNextFrames（逐帧循环+分段判定） | 0x3e7d14 |
| （decodeNextFrames 内 PartialTraceback 调用——silFrames/wordCount 源） | 0x3e8200 |
| （decodeNextFrames 内 evalEndPoint 虚调用点） | 0x3e8b4c |
| OnlineLatticeBiglmFasterDecoder::PartialTraceback | 0x3e9aa0 |
| OnlineDecodableMatrixScaledMapped::GetSilencePosterior | 0x688c30 |
| OnlineFeatureMatrix::GetSilencePosterior | 0x5611a0 |
| OnlineLatticeBiglmFasterDecoder::doEverythingWithRawLattice | 0x3dc4ec |
| （词 lattice determinize 调用点，beam=[cfg+0x10]=5.0） | 0x3dc5cc |
| fst::DeterminizeLatticePhonePrunedWrapper | 0x32b3b0 |
| fst::DeterminizeLatticePhonePruned | 0x32b0c4 |
| RealignAmFusionDecoder::runImpl | 0x56b464 |
| **quasar::GetBestInterpWeights（rescore λ 的逐音频 EM，§3.15）** | **0x5ed9a0** |
| EstimateLinearWeights（EM 主循环：eps=1/1024、maxIter=20、三处 −15.94 地板） | 0x5eccf4 |
| InterpolateLmWeightEstimator::ProcessOneSentence | 0x5edc0c |
| CalculateSequenceScores…（逐词 −arcWeight 链 + 末位 −= FinalEos） | 0x5efd9c |
| **quasar::getInfoFromLinearLattice（realign 逐候选词界重导：tid 流 begin 扫描 + Word 表；调用点 0x56b73c，门控 0x56b6d4 在 en6 上相等——每次都调用）** | **0x571320** |
| **（候选内 merge 位计算循环：同 id+vecA+边界 tid 非 blank）** | **0x56b960** |
| **（弧改写：bit[wordIdx] → {il,ol} 清零；可合并词内 tid→1）** | **0x56bb6c** |
| **fst::RemoveEpsLocalClass（ε 弧吸收进前驱：权和+串接）** | **0x5736c4** |
| （候选循环 blank 弧清零：ilabel==WBI[0x18]=<oos> → ε；SetValue 0x56b654） | 0x56b5e4 |
| **quasar::BasicEndPointer::evalEndPoint（长音频分段判定）** | **0x5c1a30** |
| quasar::BasicEndPointer::info | 0x5c1b60 |
| quasar::NnetEndPointer::evalEndPoint（非 Dictation 路径） | 0x5c2c28 |
| quasar::HybridEndpointer::evalEndPoint（非 Dictation 路径） | 0xb69e8 |
| kaldi::UtteranceDetector::IsUtteranceBoundary（transducer 路径） | 0x904894 |
| fst::ComposeDeterministicOnDemandFst::GetArc（compose 漏斗） | 0x3ee764 |
| **fst::InterpolateDeterministicOnDemandFst 构造（组件表+WeightType）** | **0x18bc4c** |
| **InterpolateDeterministicOnDemandFst::GetArc** | **0x18c300** |
| **InterpolateDeterministicOnDemandFst::GetInterpolatedWeight（混合公式）** | **0x18c940** |
| InterpolateDeterministicOnDemandFst::FinalEos | 0x18c854 |
| （GetInterpolatedWeight 跳项阈值常量 __const@0x9cf390 = −15.9423847） | 0x9cf390 |
| fst::BackoffDeterministicOnDemandFst::GetArc（A 侧） | 0x1810c4 |
| RecurrentNeuralDeterministicFst::GetArc（RNN） | 0x188804 |
| GetCutoffHelper | 0x3f3084 |
| ProcessEmitting 入口（pe_entry）/返回（s9→闭包 s8） | 0x3f2150 / 0x3f2be0 |
| SetSize 调用点（count×[+0xd0]=2.0，count=全链长） | 0x3f2154 |
| HashList::SetSize（只增长桶向量，无 rehash） | 0x2059b4 |
| ProcessEmitting 发射插入+s9 收紧（expand 断点） | 0x3f29a8 |
| ProcessNonemitting 入口 | 0x3eff48 |
| 闭包 pop（尾弹 + cost>s8 门 + 清 [+0x14]） | 0x3f00c8 |
| 闭包候选门（neclamp） | 0x3f023c |
| 闭包重入队判定（w22=1）/push_back | 0x3f03c0 / 0x3f03ec |
| 闭包 class-tag 路径（[0x118]==NULL → 下一 pop） | 0x3f0410 |
| 第一遍 GetRawLattice | 0x3e7568 |
| PruneForwardLinks（linkextra 断点 0x3f1948） | 0x3f17fc |
| fst::NbestAsFsts / ConvertNbestToVector / NShortestPath | 0x126b0 / 0x1ab80 / 0x20d40 |

解码器关键字段（lldb 实读/反汇编确认）：[decoder+0x8]=token 链头、
[+0x10]=已用桶链头、[+0x18]=桶数（初始 1000 只增，增长用全链计数）、
[+0x20]=桶数组、[+0x38]=回收链、[+0x58]=每帧头 index 数组、
[+0x70..0x78]=闭包工作向量（pop 从 [0x78] 端）、[+0xd0]=桶数倍率(2.0)、
[+0xd4]=compose 弧 olabel≠0 附加项、[+0xe8]=small-lm-prune-beam-diff
(5.0)、[+0x108]=500.0、[+0x110]=per-state 门（实测 +inf 恒关）、
[+0x10c]=max-active 门（实测 INT_MAX 恒关）、[+0x118]=ε 弧跳过表
（**实测 NULL**，flags/bit32 机制休眠）、[+0x127] bit0=闭包 class-tag
路径开关（实测 1 但依赖 [+0x118]）、[+0x148]=token 数组（32 字节：
[+0x0..8]=bit0 | ilabel<<1 | bit32 | olabel<<33、[+0x8]=
flags(6bit,实测恒0)|predIdx<<6、[+0xc]=cost、[+0x10]=extra、[+0x14]=
前向链表头、[+0x18]=帧内 next、[+0x1c]=compose 态）、分段字段
（decodeNextFrames）：[+0xa10]=silFrames、[+0xa14]=score、
[+0xa38]/[+0xa3c]=wordCount 相关。

RNN FST（RecurrentNeuralDeterministicFst）关键字段：[this+0x18]=
contextSize、[this+0x1c]=OOV 词 id（恒 1）、**[this+0x20]=OOV 偏置**
（= f32(ln(#symbolToWord==1))：zh 12.068968772888184、en
13.372969627380371）。

插值 FST（InterpolateDeterministicOnDemandFst）关键字段：[this+0x20]=
WeightType（0=概率混合/1=线性加权和；Dictation=0）、[this+0x8]=组件表
（24 字节 pair：shared_ptr(16) + λ'@+16；λ' = f32(−logf(f32(w)))）、
组件 GetArc 无弧 → 输入权重推 +inf。

BasicEndPointer 关键字段：[this+0x78]=inter_utt_sil(30)、[+0x7c]=
max_utt_length(250)、[+0x80]=max_utt_sil(100)、[+0xac]/[+0xb0] 与
[+0x90..0x98]/[+0xa0..0xa4] = 自适应窗口/MovingAverage 相关
（0x138 起 MovingAverage 对象）。

RealignAmFusionDecoder 关键字段（runImpl 0x56b464）：[DecoderPassData+
0x340] = blank phone 门值（与 TransitionIdToPhone(1) 比较；zh/en 实测
**相等**=1——0x56b7b0 警告分支不走）、[this+0x3b8] = NbestAsFsts 的
n（=32）；realign 输入 lattice = DecoderChainOutput[+0xa8]（= ① 输出按
lattice-beam=5 弧级剪枝后）。shared_ptr<WordBoundaryInfo> =
[DecoderPassData+0xd8]，[WBI+0x18] = blank 符号（=742344 `<oos>`，
blank 弧清零用）；[WBI+0x28] = 词 id 特例 map（en6 无命中）。quasar::
Word（88 字节）：id(+0)、vecA vector<int>(+0x08)、start(+0x50)、
end(+0x54)。

## 9. 关键资产索引

- **源码入口**：见 §5 头部。**determinize 参考实现与逆向工具**：
  `tools/phone_det.py`（fork 语义完整参考 + 对拍 CLI）、
  `tools/pd_dump_cmp.py`、`tools/pt_task_cmp.py`、
  `tools/firstpass_replay.cc`（C++ 复现器：`xcrun --sdk macosx clang++
  -std=c++17 -O2 -o /tmp/fpreplay tools/firstpass_replay.cc`）、
  `tools/kaldi-ref/`（Kaldi 5.1/5.4 参考源、OpenFst 1.5.3 头文件、
  libc++ 4.0 堆实现——引用勿改）。
- **oracle**：zh `traces/simulator-oracle-200.json`（无标点）、
  `traces/simulator-oracle-200-punct.json`（含标点，
  `tools/recapture_oracle.py` 重抓）；en_US 逐条即时抓（§4.1）。
- **评测基线（当前权威）**：
  - zh：`eval/recert-final-punct.jsonl` / `eval/recert-final-nopunct.jsonl`
    （200/200 ×2）、`eval/thchs30-final-oov.jsonl` /
    `eval/thchs30-final-oov-np.jsonl`（15/15 ×2）、
    long2/long3/itn-boundary-1/2 逐字一致 + RNN 477（453+24+0）；
    **当前（hammer 列表资产驱动后复跑）**：`eval/hammerfix1-punct.jsonl` /
    `eval/hammerfix1-nopunct.jsonl`（200/200 ×2 保持）；
  - en：`../data/en-sample/` **10 条 10/10** + **`../data/en-stress/`
    13 条 10/13** + **`../data/en-librispeech/`（LibriSpeech test-clean
    35 条多说话人真实语音）31/35**（`python3 tools/en_sample_check.py
    <wav...>`；残留分歧见 §6.5-6.7）；
  - 性能参考（非认证）：`eval/macos-perf4.jsonl`（199/200 +
    0.642s/条）。
- **zh 关键捕获（证据集，均在 traces/）**：
  - 管线结构：`pipe-0039.jsonl`、`gap-0039.jsonl`。
  - determinize：`firstpass-0039.jsonl`、`firstpass-0039-pt2.jsonl`、
    `firstpass-0039-mts2/mts3.jsonl`、`rawlat-0039.txt`。
  - 三段 lattice：`cutoff-0039fp.jsonl`（① 输入 @8dec）、
    `cutoff-0146fp.jsonl`、`cutoff-0023fp.jsonl`、`cutoff-0011lat.jsonl`
    （@4dec）、`cutoff-0039lat.jsonl`（最终选择）、
    `pd-pipeline-0039.json`。
  - 第一遍：`cutoff-rawlat-0039/0011.jsonl`、`rnntrace-0039.jsonl`、
    `rnn-pairs-0010-first.json`（477 对拍集）、`dec-0092-native.jsonl`、
    `dec-0039-native.jsonl`、`scales2-0092.jsonl`、
    `gap6-0039full.jsonl`、`cutoff-0092.jsonl`。
  - 闭包/查询流：`heads-0039.jsonl`、`clcompose-0039.jsonl`（28402
    条 compose 真值）、`nepop-0039.jsonl`。
  - realign：`cutoff-0039ids.jsonl`、`cutoff-ids-0164.jsonl`、
    `cutoff-gap2-0164.jsonl`。
  - rescore RNN：`cutoff-0039rnn.jsonl`、`cutoff-rnnctx-0011.jsonl`。
- **zh ITN/标点/分段捕获**：`punc-aishell0001.jsonl`（tag 机制）、
  `punc-{aishell0009,0011,0100,0183,B7_428,C22_624,C22_624b,C7_726}.jsonl`、
  `itn-{0027,0039,0111,0137,0155,0161,0164,0166,0182}.jsonl`、
  `punc-long3.jsonl`（punc 多块 later-wins）、
  `apply-boundary-2.jsonl`（ITN first-wins 判别）、
  `utt-long3.jsonl`/`utt-long3b.jsonl`/`utt-0001p.jsonl`/`utt-long3p.jsonl`
  （分段判定/静音后验）、`cutoff-long3.jsonl`/`cutoff-long2.jsonl`。
- **en_US 关键捕获（§3.14/§3.15）**：
  - 插值 LM 定案：`interp-en1b.jsonl`/`interp-en6.jsonl`（组件表 +
    逐次混合输入向量：组件序 (vccom,1shot,RNN)、λ'=f32(−logf(f32(w)))、
    piece 主组件缺席）、`clcompose-en-en1.jsonl` + `en-lm-oracle-en1.txt`
    + `en-rnn-en1.jsonl`（三路结构证据）、
    `clcompose-en-en6.jsonl`（**2463/2463 位级对拍基准**；含 38 条
    rescore-stage 查询）。
  - **① rescore 语义（§3.15）**：`cutoff-en-en6ra.jsonl`（①⑤⑥ 每弧
    s8/输入 w1/w2 + 四段 lattice dump + 187 条 rescore RNN（ctx8 滑窗
    与权重））、`pipe-en6.jsonl`（PipeTrace 管线全景：realign 的
    determinize(200) 输入 = 候选再分段 union，§3.16 证据）。
  - **realign 再分段（§3.16）**：`pipe-en6.jsonl` 的 determinize(200)
    输入（200 状态树：24 候选全部再分段为同一条 3-five 序列）+
    `cutoff-en-en6ra.jsonl` 的 call-3 lattice（⑥ 输入 = 单路径）+
    **机制定案**：`realign2-en6.jsonl`（gate 实读 phone(1)=1=cfg340
    相等、WBI[0x18]=742344、blank 清零 0 命中、24 对候选 RemoveEpsLocal
    pre/post 全量弧级 dump——ε 化弧吸收、权和、tid 串接逐项验证）+
    `realign3-en6.jsonl`（getInfo 输出：tids 流/词 id 表/Word span+vecA
    + merge 位表——begin 扫描、end=下一 begin−1、边界 tid 判据逐项验证）。
  - **⑥ mix 语义定案（§3.15 修正）**：`cutoff-en-enstress4rnn2.jsonl`
    （①⑤⑥ 全部 ra 逐弧 lm + 142 条 RNN 查询带上下文——⑥ 的 lm =
    RNN8+λ'_rnn(0.0615) 基线 + vccom lane 在 that#1/that#3 下拉；
    与本地 ms3q 的 RNN8 raws 对拍分离出 mix 语义）+
    `realign4-enstress4.jsonl`（⑥ 输入 = realign DP 输出：与本地 ra
    仅差常数 0.219，排除 DP）+ `pipe-enstress4.jsonl`（4 候选 1:1 对应
    + 最终 lattice 反解 s3）+ `realign3-enstress4.jsonl`（words_vec 含
    "he" 词——旧 list 走链少 1 节点的解析陷阱已记录）。
  - **句尾词丢失证据（§6.5）**：`pipe-enstress6.jsonl`（运行时候选
    均含 then/of-of/had×3 变体）vs 本地 RAW_PATHS（路径止于 by）；
    `cutoff-en-enstress6raw.jsonl`（rawlat 事件未 dump 内容——tracer
    待修）。
  - OOV 偏置：`rnnbias-en1.jsonl`/`rnnbias-zh0039.jsonl`（[this+0x20]
    实读：en 13.372969627380371 / zh 12.068968772888184，全 RNN 实例
    一致）。
  - piece 语义：`en-lm-oracle-en6.txt`（piece 标签四路行为：Gneg 全
    状态 ok=0、1shot@21 自环 19.977、1shot@5677→21 = 29.551）。
  - 其余：`en-rnn-en6.jsonl`（**lm_return 有 LR 碰撞污染**——1shot 弧
    （19.977/29.55/32.54）会混入 piece 标签条目，判读须过滤）、
    `en-dec-en1-decodable.jsonl`（decodable ctor map/offsets + 逐帧
    scores——label_pdf_map 与 ilabel_offsets 逐位验证源）、
    `itn-en9-1.jsonl`/`itn-en7.jsonl`/`itn-en6.jsonl`（EN ITN/punc
    标签与特征矩阵）、`apply-en9*.jsonl`（lldb 数值噪声实证）。
- **数据集**：`../data/aishell1-suite200/`（zh 主集）、
  `../data/thchs30-sample/`（15 条；勿混入实验 wav——按 *.wav 全量
  对拍）、`../data/long-audio/`（long2/long3/itn-boundary-1/2 +
  seg1/seg2/seg3/junction_test/b7_off*）、`../data/en-sample/`
  （en1-en9 + enlong1；`data/long_x4.wav` = 94s 四段拼接，一次性早期
  事件捕获用）、`../data/en-stress/`（13 条：enstress1-12 TTS 连续
  重复词/数字串 + enstresslong1 三段拼接）、`../data/en-librispeech/`
  （LibriSpeech test-clean 35 条多说话人，afconvert FLAC→WAVE 后
  **须重写为纯 PCM 头**（afconvert 输出 WAVE_FORMAT_EXTENSIBLE，
  本地解析器只认 fmt tag=1）。EN 样本生成：
  `say -v Samantha -o /tmp/x.aiff "<text>"` + `afconvert -f WAVE
  -d LEI16@16000 -c 1`。

## 9. 交付整理包与性能（2026-11-27）

- **自包含目录** `zh-cn-offline-asr-package/`：`README.md`、`NOTES.md`、
  `build.sh`、`src/`、`tools/`、`bin/`、`models/`、`data/`、
  `ios27-speech-probe/`、`traces/`（仅认证 oracle JSON）、
  `scripts/{run_gates.sh,bench.sh}`。`models`/`data` 用 APFS
  clone（`cp -cR`）复制，物理空间不重复；包内可直接 `./build.sh` 重建。
- **路径相对化/可读性**：
  - 新增 `tools/_paths.py`（`project_root`/`data_root`/`resource`，
    支持 `APPLE_ASR_ROOT`/`APPLE_ASR_DATA` 覆盖）；4 个 gate 脚本
    （aishell/thchs30/thchs30_nopunct/en_sample）改用之，并在写
    `eval/` 前自动建目录。
  - 18 个 `tools/sim_*_trace.sh`：`root` 改为脚本相对解析，
    `../data`/`../ios27-speech-probe` 经 `_res` 回退（包内资源在
    root 下、开发树在 `../`）。
  - 移除 `src/*.bak`、`__pycache__`；`QNNReuseTest.swift` 默认 root
    改为当前目录。
- **性能优化（macOS 原生，单条进程含初始化约 0.7–1.0 s，随系统负载）**：
  - 闭包队列 `closure(_:)`：原「每步 `sort` + `removeFirst`（O(n log n)+O(n)）」
    改为每次 O(n) 扫最小 + `swapAt/removeLast`；因 (cost, serial) 为全序，
    弹出序列（进而闭包内容）不变。门控 zh 200/200、en-sample 10/10 验证。
    `closure_records` ~1.184→1.143 s/8 条。
  - `words.symmap` 逐符号 `String(decoding: raw[..<nul], as: UTF8.self)`
    替代 `String(data:encoding:)`（省 Data 拷贝；742k 符号）。
  - 初始化本已并行（wordmap/QNN/FST 并发）；典型分解：decoder init
    ~0.43 s、models_load ~0.21 s、encode ~0.18 s、decode ~0.19 s。
- **复现认证**：`scripts/run_gates.sh`（zh 用随包 oracle JSON；
  THCHS/EN 需 booted 模拟器与已装语音资产）。

## Punctuation net (espresso legacy NN) — investigation log 2026-12-06
- Exact oracle FOUND: `src/PunctuationDump.swift` + `bin/PunctuationDump` runs the real
  `punc_model.mlmodelc` via CoreML (CPU) and dumps all outputs incl. `punc_label/Reshape_1`.
  Its per-row softmax probs match the simulator capture bit-for-bit (0183: 六 label5=0.9208,
  港元 label6=0.9847). This is the authoritative ground truth for the torch port.
- Model = Keras BiLSTM tagger: Embedding(81133,64) + feat onehot(100)→Dense16 → concat80 →
  Dense256+tanh → Bidirectional(LSTM256) → concat512 → Dense256+leaky0.02 → norm → affine(γ,β)
  → Dense256+relu → Dense16 → softmax. Rows=53, token id in col0, 48 feature ids, -1 pad (masked).
- Classes: 2=<s>(BOS), 3=</s>(EOS), 4=none, 5=comma, 6=period, 7=qmark, etc. Applied to
  PRE-ITN token rows, mapped to POST-ITN text via ITN origins.
- NOT yet bit-exact in torch. Best principled config (all matmuls transposed = CoreML
  BatchedMatmul [nC,nB] layout, LayerNorm over feat, gate order i,f,o,c) reaches content-row
  L1≈0.020; a hard floor that no gate-permutation/orientation/norm/fp16 variant breaks.
  Argmax mostly right but the period-at-last-content and BOS rows fail.
- Impact scope: 33/200 aishell samples change text due to punctuation (commas/qmarks/periods).
  The other 167 match without punctuation.

## NOTES: punc status — RESOLVED, BIT-EXACT (2026-12-07)
The espresso legacy-NN punctuation model is fully reverse-engineered and reproduced in the
PyTorch port to ~1e-6. Exact torch recipe:
- All nd inner_product (-> CoreML BatchedMatmul) weights are OUTPUT-MAJOR [nC,nB]; apply x@W^T.
- Token embedding table is [dim=64, vocab=81133]; gather by COLUMN (E[:, token]).
- LSTM: gates = x@Wx^T + h@Wh^T + b (BOTH transposed); gate order i,f,g,o; mask to the N real
  rows (not the 53 padded); forward over rows, backward over reversed rows.
- Head: dense_2(leaky 0.02) -> LayerNorm(feature axis, popvar, eps 1e-3) -> *gamma(blob99)+
  beta(blob101) -> dense_4(relu) -> out(blob109) + OUTPUT BIAS blob107[:16] -> softmax.
  (blob107 = [-1.01,-0.92,-0.97,-1.21, 2.27,1.85,0.55,-0.48,-1.32,...])
- Punctuation width: append FSTs emit ASCII ,/; the iOS runtime renders model-APPENDED CJK
  punctuation full-width (U+FF0C/U+FF1F) while ITN thousands-commas stay ASCII — localize only
  the trailing appended run.
Validated exact (max|dp|~1e-6): 49 solo tokens, aishell_0100 (多少 0.891, 套 0.688), 0183
(19/19); engine end-to-end 16/16 golden samples. Ground-truth oracle: src/PunctuationDump.swift
runs the real mlmodelc on CoreML CPU and dumps punc_label + fake_exit states.
