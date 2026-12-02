# NeuroChimera-Stream 全里程碑实验评估与物理边界白皮书（M0 – M4 收官版）

> **系统架构**：[00_Architecture_Design.md](./00_Architecture_Design.md)（`2 × 2` 双流神经解码 × 双可插拔合成后端 + `Mode C` 双流融合）  
> **实测硬件环境**：Apple MacBook Pro（M3 Pro · 12-Core CPU · 18-Core MPS GPU · 36 GB Unified Memory · macOS Sonoma）  
> **因果与防泄露准则**：全链路 `0` 未来帧前瞻（禁用 `filtfilt` 与双向 RNN），所有归一化器、伪迹回归矩阵、分位数极值映射与 3-gram 语言模型严格仅在顺时序训练切分（`train`）上拟合。

---

## 一、核心成果全景总览（M0 → M4）

| 里程碑 | 核心模块与临床数据集 | 关键定量实测结果（未见测试集） | 延迟实测（Apple M3 Pro CPU 单核） |
| :--- | :--- | :--- | :--- |
| **M0** | 64B `NVCS` 二进制协议、`2×2` 类型安全路由门控、`CHIMERA` Rust/Wasm + `Piper VITS ONNX` 底座 | `Stream B -> Backend 2` 非法路由 100% 静态/运行时双拦截；双后端同步发声与静音口型镜像贯通 | 协议编解码 `< 5 μs`；`Piper` 首块音频 `TTFA ~13.8 ms` |
| **M1** | **Stream A**：`Brain-to-Text '25`（`T15` · 256 导 Area 6v 微电极 · 1,589 句）因果 `CausalPhonemeCTCNet` | 118 句未见测试集原始流式 ONNX **音素错误率 `PER = 12.07%`**，多条整句达到 `0.0% PER` | `LSL -> ONNX` 单步 `P50 = 1.87 ms`、`P99 = 4.67 ms` |
| **M1.5** | `< 2 ms` 扁平 `CMUdict` 前缀树（`71,685` 词）+ 零泄露 3-gram 流式束搜索与 `SIL` 词边界标准音素回填 | 未见测试集 **`PER` 降至 `9.46%`（重打分 `9.33%`）**，流式 **词错误率 `WER = 15.97%`** | P2G 单步耗时 **`P50 = 0.023 ms`、`P99 = 0.153 ms`** |
| **M1 / M1.5<br>45-Session 扩容** | **Colab CUDA 全量 `T15` 45-Session 纵向扩展**（`722` 条跨 16 个月未见测试句，`71,688` 词 / `151,548` 节点零泄露前缀树） | 原始 ONNX **`PER = 19.26%`**（高置信样例 `0.0% PER`）$\to$ 流式 P2G **`PER = 17.26%`（重打分 `16.45%`）**、**流式 `WER = 26.61%`（重打分 `24.66%`）** | Colab VM CPU：`P2G P50 = 0.082 ms`（`P99 = 0.495 ms`）；`ONNX + P2G P50 = 5.34 ms`（`P99 = 6.60 ms`） |
| **M2 / M2.5** | **Stream B**：CHIMERA 连续声门外展/VOT 物理升级 + 自监督 `SPARCToChimera8DNet` + `sub-03` sEEG & `T15` 256 导纯连续 8D 回归 | · CHIMERA 8D 物理往返 `MCD = 1.888 dB`<br>· 荷兰语 sEEG `sub-03`（18 导左侧 vSMC）：**`mean_r = 0.3085 (p = 0.001)`**，`Oracle-vs-Brain MCD = 4.61 dB`<br>· `T15` 256 导纯连续 8D（零音素分类、零 CTC、零 LM）：118 句未见测试集 **`mean_r = 0.6724`**（纯发声段 `r = 0.5808`） | 20 ms 步长 ONNX 推理 `P50 = 0.55 ms`；`LSL -> WS` 闭环 `P50 = 2.94 ms`、`P95 = 5.58 ms` |
| **M3** | **Tier 2 无创头皮 EEG**：多伦多大学 `KaraOne`（62 导 `1000 Hz` EEG + 专用 `EMG/EOG` + Kinect 光学追踪 + 默想对照）四档诚实性消融 | · `0.5–30 Hz` 表面拉普拉斯 + 因果除肌电：`mean_r = 0.2530 (p = 0.001)`，但快速 **`tongue_tip r = 0.090 (NS)`**<br>· 纯 `8–30 Hz` $\mu/\beta$ 节律：构音维度归零（`mean_r = 0.031 NS`），**唯一显著存活为发声门控 `lung r = 0.320 (p = 0.001)`** | 头皮 DSP + ONNX `P50 = 0.90 ms`、`P99 = 2.58 ms`；`LSL -> WS P50 = 2.25 ms` |
| **M4** | **统一 `DualStreamRuntime` 热切换引擎 + `Mode C Hybrid`（`0x01` 音素构音骨架 + `0x03` 脑控呼吸压/基频语调）** | 保持 Stream A+P2G 的整句清晰咬字（首句 `Wav2Vec2 ASR WER = 0.0%`），同时将发声基频动态范围从平调 `4.48` 半音扩展至 **`5.76` 半音**（首句 `1.64 -> 5.07` 半音） | 双流并行单步 `P50 = 2.02 ms`；`LSL -> WS` 闭环 `P50 = 3.39 ms`、`P95 = 10.97 ms` |

---

## 二、四模式同台帕累托权衡矩阵（M4 同源 `T15` 脑电实测）

通过 `DualStreamRuntime` 在单进程内零重启热切换四种合法模式，测得下述性能与可懂度权衡关系：

```mermaid
flowchart LR
    LSL["50 Hz (20 ms) 皮层内 512D 神经脉冲流"] --> RT["DualStreamRuntime (单核 CPU ONNX)"]
    RT -->|"Mode A1 (0x01)"| M_A1["Stream A + P2G -> CHIMERA 物理声道<br/>计算 P95: 2.38 ms | 咬字清晰 + 60 FPS 解剖可视化"]
    RT -->|"Mode A2 (TTS + 0x01 静音同步)"| M_A2["Stream A + P2G -> Piper 神经音素 TTS<br/>计算 P95: 2.21 ms | 拟真人声色 + 同步口型动画"]
    RT -->|"Mode B1 (0x02)"| M_B1["Stream B 纯连续 8D -> CHIMERA 寄存器<br/>计算 P95: 0.89 ms | 零词表延迟、自由非词发声与音节轮廓"]
    RT -->|"Mode C Hybrid (0x01 + 0x03)"| M_C["Stream A 口腔骨架 + Stream B 呼吸/基频语调<br/>计算 P95: 7.03 ms | 清晰英文吐词 + 5.76 半音脑控抑扬顿挫"]
```

### 同源未见测试句四模式 `Wav2Vec2` 客观声学识别与语调对比（节选）

| 未见测试句真值 (`Ground Truth`) | **Mode A1**：Stream A+P2G → CHIMERA | **Mode A2**：Stream A+P2G → Piper TTS | **Mode B1**：纯连续 8D（无音素/无 LM） | **Mode C Hybrid**：双流融合（口腔 `0x01` + 脑控语调 `0x03`） |
| :--- | :--- | :--- | :--- | :--- |
| `I guess I like to take care of it.` | `I GUESS I LIKE TO TAKE CARE OF IT`<br>(`F0` 跨度 `1.64 st`) | `I GUES I LIKE DO TAKE CARE OV ES` | `I TO I ALACK A BARA DE AGA WITHOUT A T` | **`I GUESS I LIKE TO TAKE CARE OF IT`**<br>(`F0` 跨度 **`5.07 st`**，标准差 `4.55 -> 12.09 Hz`) |
| `For me, I had no choice but to move.` | `FOR ME I HAD NO TROICE BUT TO MOVE`<br>(`F0` 跨度 `5.47 st`) | `FOUR ME I HAD NO CHOICE BUT TWO MOVE` | `E BORIM I ATANEARLY AJUSTBUT` (`r = 0.735`) | **`FAR ME I HAD NO TROICE BUT TOU MUV`**<br>(`F0` 跨度 **`7.04 st`**) |
| `Then it's twice as hard.` | `THEN IT TO ACTS AS HARD` | `THEN IT'S TWICE HAILES HUR` | `IT OVATATANT` | **`THEN IT TWICE AS HARD`** |

---

## 三、跨模态三阶空间分辨率标度律（3-Tier Spatial Resolution Scaling Law）

本项目在同一套归一化物理声道坐标系（`CHIMERA [0, 1]^8`）和统一的 1,000 次循环移位置换检验下，首次在同一代码库内跑通了**从皮层内微电极 → 颅内深部 sEEG → 无创头皮 EEG** 的严格对比标尺：

| 空间层级 | 传感器模态与代表受试者 | 8D 总体平均 $r$ | 发声门控 `lung_pressure` $r$ | 外显唇颌 `jaw / lip` $r$ | 精细舌尖 `tongue_tip` $r$ | 物理声学与临床能力边界定论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | **皮层内微电极阵列**<br>(`T15` · 256 导植入左侧 Area 6v) | **`0.6724`** | **`0.9085`** | **`0.6517`** | **`0.6915`** | 单神经元群落直接分辨舌尖/双唇/声门精细运动；支持 `Stream A` 整句清晰语音（`PER 9.33%`）及 `Mode C` 脑控语调发声 |
| **Tier 1** | **颅内立体定向脑电 sEEG**<br>(`sub-03` · 18 导左侧 vSMC 触点) | **`0.3085`**<br>(`p = 0.001`) | **`0.6305`** | **`0.3464`** | **`0.4607`** | 毫米级场电位可稳定捕获发声启停、软腭耦合（`0.591`）与粗粒度舌尖/唇颌包络，但前后舌位细微共振峰区分受限 |
| **Tier 2a** | **无创头皮 EEG（低频 `0.5–30 Hz`）**<br>(`MM15` · 62 导拉普拉斯 + 除肌电) | **`0.2530`**<br>(`p = 0.001`) | **`0.5596`** | **`0.3536`** | `0.0896`<br>(`p = 0.124` **NS**) | `< 8 Hz` 慢运动准备电位与舌偶极子漂移仍与张口包络耦合，但**决定辅音清晰度的快速舌尖闭塞已彻底淹没在颅骨滤波噪底之下** |
| **Tier 2b** | **无创头皮 EEG（纯 `8–30 Hz` $\mu/\beta$）**<br>(`MM15` / `MM16` · 剥离慢漂移与肌电) | `0.0314`<br>(`p = 0.320` **NS**) | **`0.3202`**<br>(**`p = 0.001`**) | `-0.0532`<br>(**NS**) | `0.0758`<br>(**NS**) | **纯皮层感觉运动振荡仅能可靠解码宏观发声启停门控（VAD），自由构音位置信息归零**；任何宣称无创头皮脑电直接连续合成清晰自由语音的结果均须优先排查 `> 30 Hz` 肌电与 `< 8 Hz` 运动伪迹 |

---

## 四、软件工程与复现验证清单

* **全套自动化测试门禁（`25 / 25` Passed）**：
  - `tests/test_protocol_and_routing_gate.py`：64B Little-Endian 帧编解码与 `2×2` 路由门控非法拦截校验；
  - `tests/test_causal_equivalence.py`：`CausalPhonemeCTCNet` 批处理 vs. 20 ms 状态保持 ONNX 逐帧流式等价误差 `< 1e-5` 及延迟预算校验；
  - `tests/test_streaming_p2g.py`：`CMUdict` 前缀树 3-gram 流式纠错与 `< 2 ms` P99 延迟微基准校验；
  - `tests/test_stream_b_articulatory.py`：因果 sEEG SOS 滤波器任意分块流式误差 `< 1e-6`、`VSMCCausalArticulatoryNet` 批处理-流式等价、分位数校准器与 Viterbi 强制对齐校验；
  - `tests/test_m3_scalp_eeg_ablation.py`：3D 表面拉普拉斯共模归零、因果头皮 EEG 多频带分块等价与 `85 Hz` 颞肌肌电抑制校验；
  - `tests/test_m4_hybrid_runtime.py`：`DualStreamRuntime` 四模式零重启热切换、`0x01 + 0x03` 并发发包与 `chimera render hybrid` 基频调制校验。
