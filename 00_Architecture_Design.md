# NeuroChimera-Stream 系统架构设计文档（v2.1 · 双流解码 × 双后端版）
## —— 基于“双流神经解码”与“物理声道 / 神经音素双可插拔合成后端”的实时闭环语音系统

> **项目代号**：`NeuroChimera-Stream v2.1`（Dual-Stream Neural Decoding × Pluggable Dual Synthesis Backends）  
> **目标硬件平台**：Apple MacBook Pro（M3 Pro · 12-Core CPU [6P + 6E] · 18-Core GPU · 36 GB Unified Memory）  
> **架构核心原则**：**解码层解耦为“音素流（Stream A）+ 构音器官流（Stream B）”双轨；合成层解耦为“CHIMERA 物理声道后端（Backend 1，全路线通用）+ 神经音素合成后端（Backend 2，仅 Stream A 可选）”双引擎，通过类型安全路由表按需热切换**  
> **工程对标模块**：直接贯通母仓 [BCI-Research 12 周总纲](https://github.com/INNVATION1/BCI-Research/blob/main/00_Master_Plan_12_Weeks.md) 第 2 周（因果滤波）、第 6 周（防泄露基准与 ONNX 加速）、第 7 周（脉冲阈值穿越与 SBP 特征）、第 9 周（GRU-CTC 语音假体）与第 10 周（LSL 时钟同步与毫秒级闭环软件工程）

---

## 一、架构演进动机与 2 × 2 能力路由矩阵

在单流“直接回归连续发声器官参数”方案下，纯连续回归面临**语音恐怖谷痛点**——元音共振峰轮廓容易学准，但快速清辅音（`/p/`, `/t/`, `/k/`, `/s/`）需要 10–20 ms 级精准闭塞与爆破，连续平滑输出易将其“糊”成含混滑音；反过来，即使切换到音素流式解码，纯物理空气动力学声道（CHIMERA）在“拟真人自然音色”上仍天然弱于现代神经语音合成器（这也是 Neuralink、脑虎科技、北脑一号等商业公司最终全部采用神经发声后端的根本原因）。

因此，v2.1 在**解码层双流并轨**的基础上，进一步将**合成后端抽象为两个可插拔实现**：
* **Backend 1（物理声道后端 · CHIMERA Rust/Wasm）**：全路线通用，既负责纯物理流体发声，也承担全系统的 **60 FPS 矢状面舌唇气流可解释可视化**。
* **Backend 2（神经音素语音合成后端 · Piper ONNX / Kokoro-82M MLX）**：**仅当解码层处于 Stream A（音素流式解码路线）时激活可选**，直接消费 Stream A 输出的 **IPA 音素 ID 流（完全跳过文本转音素 G2P）**，实时输出接近真人的高自然度语音；此时 Backend 1 可自动退居**静音伴随可视化模式（Visual-Only Sync）**，实现“真人音色实时播报 + 同步物理声道解剖动画”的顶级演示体验。

### 1.1 类型安全路由矩阵（2 × 2 Decoder × Backend Matrix）

| 解码层（Decoder） \ 合成后端（Backend） | **Backend 1：物理声道引擎（CHIMERA）** | **Backend 2：神经音素合成后端（Piper ONNX / Kokoro-82M MLX）** |
| :--- | :--- | :--- |
| **Stream A：音素流式解码路线**<br>(`CausalPhonemeCTCNet`, 输出 IPA 音素事件流) | ✅ **可用（调用接口 1：高层 IPA 手势队列）**<br>纯物理空气动力学发声 + 60 FPS 头骨舌唇气流动画 | ✅ **Stream A 专属可选（直通 IPA Token 接口，跳过 G2P）**<br>· 极速档 **`Piper ONNX`**（CPU，TTFA `~40 ms`，RTF `~0.03`）<br>· 拟真档 **`Kokoro-82M MLX`**（Apple Metal，MOS `~4.45`，TTFA `~90–150 ms`）<br>*可选联动 CHIMERA 静音伴随动画* |
| **Stream B：直接发声器官参数路线**<br>(`CausalArticulatoryNet`, 输出 50 Hz 8D 参数流) | ✅ **唯一匹配（调用接口 2：底层 8D 物理参数直驱）**<br>`< 25 ms` 端到端低延迟连续控制 + `375 Hz` 斜坡插值 | ❌ **系统级禁用（不可选）**<br>Stream B 输出为连续无词/音素边界的 8 维解剖参数流，与离散 IPA 合成后端类型不兼容；控制面与前端 UI 自动锁定置灰 |

### 1.2 双解码路线核心技术规格对照

| 对比维度 | **Stream A：音素流式解码路线（Symbolic Phoneme Stream）** | **Stream B：直接发声器官参数路线（Direct Articulatory Stream）** |
| :--- | :--- | :--- |
| **核心目标** | **高可懂度清晰吐词 / 完整流利英文句子输出（物理音色 / 拟真人声双切）** | **超低延迟连续物理控制 / 副语言语调还原 / 头皮 EEG 肌电边界探测** |
| **首选开源数据集** | **Brain-to-Text '25 / '24**（Card et al., *NEJM* 2024，10,948 句 × 256 导；Willett et al., *Nature* 2023，12,100 句 × 128 导） | Tier 1：`SingleWordProductionDutch-iBIDS`（sEEG + `SPARC` 反演）<br>Tier 2：SWISSUbase 同步 `EEG + 真实 EMA + Audio`（Friedrichs et al., 2026） |
| **神经特征输入** | 皮层内阈值穿越率（Threshold Crossings）+ 脉冲频带功率（SBP, 300–1000 Hz）@ `50 Hz` | 颅内 High-Gamma 多子带包络（70–150 Hz）+ LMP / 头皮 $\mu$-$\beta$ 节律 @ `50 Hz` |
| **因果解码器架构** | Day-Specific 跨日对齐层 + 因果多层单向 GRU + **流式 CTC 音素发射器**（39 音素 + Silence + Blank） | 空间瓶颈 Group Lasso + 因果空洞 TCN + 状态保持 GRU + VAD 门控 + **差异化带宽卡尔曼平滑** |
| **端到端延迟 SLO** | · 接 Backend 1（逐音素触发）：**`80 – 160 ms`**<br>· 接 Backend 2（词/短音素群触发）：**`120 – 280 ms`**（视档位与词长） | 接 Backend 1 底层直驱：P99 **`< 25 ms`**（`20 ms` 块 + 推理 `< 3 ms` + `2.67 ms` 音频块） |
| **可选混合模式（Hybrid）** | **Stream A 驱动 CHIMERA 口腔构音骨架** + **Stream B 实时叠加 `vocal_fold_tension` / `lung_pressure` 语调** | 与 Backend 1 物理引擎原生兼容 |

---

## 二、总体系统拓扑架构（双流解码 × 双可插拔合成后端）

系统严格划分为 **离线双流训练平面**、**在线毫秒级双流推理与类型安全路由平面** 以及 **双可插拔合成后端平面（Backend 1 物理声道 + Backend 2 神经音素发声）**。

```mermaid
flowchart TD
    subgraph Offline["离线校准与双流训练平面 (Apple M3 Pro 18-Core MPS GPU)"]
        DA["数据集 A: Brain-to-Text 25/24 (万句皮层内脉冲 + 音素序列)"] --> TR_A["Stream A 训练: Day-Specific Linear + 因果 GRU + CTC Loss"]
        TR_A --> ONNX_A["导出 stream_a_phoneme.onnx + 音素转移先验"]

        DB["数据集 B: iEEG Dutch / SWISSUbase EEG+EMA"] --> SPARC["SPARC 声学反演 (15D) 或真实 EMA -> 8D CHIMERA 标定"]
        DB --> CDSP_OFF["因果 DSP 特征提取器 (与在线完全同源)"]
        CDSP_OFF --> TR_B["Stream B 训练: 因果 TCN-GRU + 位置/速度/VAD 复合损失 + KF 拟合"]
        SPARC --> TR_B
        TR_B --> ONNX_B["导出 stream_b_articulatory.onnx + 卡尔曼增益矩阵"]
    end

    subgraph Online["在线实时流式解码与路由平面 (M3 Pro P-Core + Apple AMX)"]
        LSL["进程 1: LSL 硬件级时钟回放器 (E-Core, 20 ms 步长推流)"] --> ROUTER["进程 2: 统一因果预处理与双流调度器 (P-Core)"]

        ROUTER -->|"路线 1: 脉冲/SBP/HG 特征"| DEC_A["Stream A: 状态保持 GRU-CTC 流式音素发射器 (39 IPA + SIL)"]
        ROUTER -->|"路线 2: 多子带 HG + LMP 特征"| DEC_B["Stream B: 因果 TCN-GRU + VAD 门控 + 稳态卡尔曼平滑"]

        DEC_A -->|"MSG_TYPE=0x01 音素手势帧"| GATE{"后端路由门控 (仅 Stream A 允许选 Backend 2)"}
        DEC_B -->|"MSG_TYPE=0x02 连续物理参数帧 (50 Hz)"| GATE
        DEC_A -.->|"旁路异步词级字幕纠错 (不阻塞发声)"| SUB["轻量级 N-gram/LM 字幕流"]
    end

    subgraph Backend1["Backend 1: 物理声道合成后端 (CHIMERA Rust/Wasm · 全路线通用)"]
        DISP["前端双接口协议分发器 (支持 Visual-Only 静音伴随模式)"]
        DISP -->|"接口 1: 高层 IPA 手势队列 API"| Q_API["CHIMERA IPA Gestural Score Planner"]
        DISP -->|"接口 2: 底层 8D 参数直驱 API"| D_API["AudioWorklet 375 Hz 斜坡插值寄存器"]
        Q_API --> WASM["核心 Rust FDTD 气道与湍流求解器 (crates/chimera-wasm)"]
        D_API --> WASM
        WASM --> VIS["60 FPS 矢状面舌唇气流动画 + 物理发声音频输出"]
    end

    subgraph Backend2["Backend 2: 神经音素语音合成后端 (仅 Stream A 可选)"]
        BURST["音素脉冲聚合器 (SIL 词边界 / 6 音素上限触发 + 直通 IPA ID 跳过 G2P)"]
        BURST --> TTS["本地引擎热切换: Piper ONNX (CPU ~40 ms) / Kokoro-82M MLX (Metal MOS 4.45)"]
        TTS --> XFADE["15 ms Hann 窗交叉淡入淡出缓冲 -> CoreAudio 拟真人声输出"]
    end

    GATE -->|"WebSocket 64B (主发声 或 Visual-Only 动画镜像)"| DISP
    GATE -->|"仅 Stream A 激活: 本地进程内零拷贝 IPA 队列"| BURST
```

### 2.1 Apple M3 Pro（36 GB）算力与进程隔离规划

| 运行单元 | 绑定硬件资源 | 内存预算 | 关键性能工程策略 |
| :--- | :--- | :--- | :--- |
| **离线双流模型训练 & `SPARC` 反演** | 18-Core MPS GPU + 6 P-Cores | `6 – 16 GB` | 万句级 `Brain-to-Text '25` 特征序列（256 导 @ 50 Hz，约 1–3 GB）全量常驻内存，单 Epoch 仅需数秒至十余秒 |
| **在线进程 1：`lsl_replayer`** | E-Core（能效核） | `< 500 MB` | 高精度单调时钟 `time.perf_counter_ns()` 定时发包，统一支持 `.xdf` / `.nwb` / `.hdf5` / `.pkl` 回放 |
| **在线进程 2：`dual_stream_decoder`** | P-Core（性能核 + AMX） | `< 400 MB` | `batch_size = 1` 单帧推理**固定走 CPU 单线程 ONNX Runtime**（规避 MPS 调度抖动），Stream A/B 单帧合计 `< 3.0 ms` |
| **Backend 1：CHIMERA 浏览器引擎** | 独立 P-Core（AudioWorklet 实时线程） | `< 400 MB` | 核心 Rust 求解器零堆分配；启用 Backend 2 时可一键切为 `visual_only=true` 仅同步渲染 60 FPS 舌唇气流动画 |
| **Backend 2：神经音素合成进程** | · `Piper ONNX`：独立 P-Core（CPU EP）<br>· `Kokoro-82M`：18-Core **Apple MLX / Metal** | `300 MB – 1.2 GB` | 独立异步推理线程，与神经解码主循环解耦；M3 Pro 36 GB 统一内存可同时热驻留两档模型实现零延迟切换 |

---

## 三、双流神经特征预处理与跨空间数据层设计

### 3.1 Stream A（音素路线）数据与因果特征管线

* **主力公开数据集**：
  * **Brain-to-Text '25（首选）**：Card et al. (*NEJM*, 2024; Dryad DOI `10.5061/dryad.dncjsxm85`)，受试者 `T15` 在 45 个 Session 中记录的 **256 导皮层内微电极 × 10,948 条完整英文句子**，已提供标准 `20 ms` 分箱的阈值穿越率（Threshold Crossings, TC）与脉冲频带功率（SBP, 300–1000 Hz），每帧 512 维神经特征（`50 Hz`）。
  * **Brain-to-Text '24（补充验证）**：Willett et al. (*Nature*, 2023)，受试者 `T12` 的 **128 导 × 12,100 句**。
* **在线因果预处理（严格 `20 ms` 步长）**：
  1. **块级因果平滑**：对每个通道的 `20 ms` 分箱脉冲计数施加短窗因果指数移动平均（$\tau \approx 40\text{ ms}$）抑制泊松计数方差，严禁使用双向高斯核 `gaussian_filter1d`！
  2. **块级因果滚窗 Z-Score（Block-wise Causal Normalization）**：模拟真实临床场景中每说几分钟发生的微电极微米级漂移，以指数滑动统计量（$\tau \approx 60\text{ s}$）在线更新均值与方差，并辅以 Day-Specific 输入仿射对齐层。

### 3.2 Stream B（发声器官参数路线）数据、因果 DSP 与 `15D → 8D` 桥接器

* **双阶梯数据集**：
  * **Tier 1（高信噪比颅内基线）**：`SingleWordProductionDutch-iBIDS`（Verwoert et al., *Scientific Data* 2022; OSF `nrgx6`，10 受试者 sEEG/ECoG @ `1024/2048 Hz` + `48 kHz` 同步音频），用 `SPARC` 从录音反演 `50 Hz` 15 维运动学真值。
  * **Tier 2（无创头皮 EEG + 真实物理 EMA 边界探测）**：SWISSUbase 多模态语音产生语料库（Friedrichs et al., *Scientific Data* 2026; DOI `10.1038/s41597-026-07704-3`，29 受试者，`2048 Hz` EEG + `1250 Hz` 真实电磁发音仪 EMA 肉点坐标 + `48 kHz` 音频，TTL 亚毫秒同步）。
* **因果神经 DSP 流水线（`neuro_dsp/`，全链路严禁 `filtfilt`）**：
  * 空间重参考（sEEG 局部双极导联 / ECoG 共中位数 CMR / EEG 表面拉普拉斯）→ 级联因果 50/100/150 Hz SOS 陷波器 → **双通路并行提取**：
    * **通路 1（High-Gamma 多子带包络）**：拆分为 `70–105 Hz` 与 `105–150 Hz` 两个 4 阶 Butterworth SOS 子带（对抗皮层 $1/f^\chi$ 频谱衰减掩盖效应），平方检波 + `20 ms` 因果平滑 + 对数压缩 $\log(E_t + \epsilon)$。
    * **通路 2（低频运动节律）**：`0.5–30 Hz` 因果低通抽取至 `50 Hz`（在 Tier 2 头皮 EEG 中重点保留经 Anastasopoulou et al. 2024 证实独立于高频肌电的 $\mu$ `8–12 Hz` 与 $\beta$ `13–30 Hz` 运动节律）。
  * 全程严格维护滤波器状态向量 `zi`：`y_chunk, zi = sosfilt(sos, x_chunk, axis=-1, zi=zi)`。
* **声道物理空间桥接规范（`SPARC 15D / 真实 EMA` → `CHIMERA 8D`）**：

| 序号 | CHIMERA 控制量 $u_{t,k}$ | 值域 | 物理声学作用 | 源特征输入 | 几何解耦与标定变换 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `tongue_x`（舌体前后） | `[0, 1]` | 调制第二共振峰 $F_2$ | `TBX`, `TDX` | $\sigma_{\text{clip}}\big(a_0 (0.6\,\tilde{x}_{\text{TB}} + 0.4\,\tilde{x}_{\text{TD}}) + b_0\big)$ |
| `1` | `tongue_y`（舌体高低） | `[0, 1]` | 调制第一共振峰 $F_1$ | `TBY`, `TDY`, `LIY` | 扣除下颌连带位移：$\sigma_{\text{clip}}\big(a_1 (\tilde{y}_{\text{TB}} - \gamma_{\text{jaw}} \tilde{y}_{\text{LI}}) + b_1\big)$ |
| `2` | `tongue_tip`（舌尖抬举） | `[0, 1]` | 齿龈狭窄/闭塞（`/t, d, s, n, l/`） | `TTX`, `TTY`, `LIY` | $\sigma_{\text{clip}}\big(a_2 (\tilde{y}_{\text{TT}} - \tilde{y}_{\text{LI}}) + b_2\big)$ |
| `3` | `jaw_open`（下颌开度） | `[0, 1]` | 口腔垂直开合孔径 | 下切牙 `LIY` | $\sigma_{\text{clip}}\big(-a_3 \tilde{y}_{\text{LI}} + b_3\big)$ |
| `4` | `lip_aperture`（双唇开度） | `[0, 1]` | 双唇爆破（`/p, b, m/`）与辐射阻抗 | `ULY`, `LLY`, `ULX` | $\sigma_{\text{clip}}\big(a_4 (\tilde{y}_{\text{UL}} - \tilde{y}_{\text{LL}}) + b_4\big)$ |
| `5` | `velum`（鼻咽耦合门） | `[0, 1]` | 软腭分流鼻腔气流（`/m, n, ŋ/`） | 鼻音特征 / 辅助头 | 默认口音闭合 `0.02`，鼻音段平滑打开 |
| `6` | `lung_pressure`（声门下压） | `[0, 1]` | 气道总流体驱动压与摩擦强度 | `loudness` + `VAD` | $g_{\text{vad}}(t) \cdot \sigma_{\text{clip}}\big(a_6 \tilde{L}_t + b_6\big)$（静息强制归零） |
| `7` | `vocal_fold_tension`（声带张力） | `[0, 1]` | 声带自激基频 $F_0$ 与清浊切换 | `pitch`, `periodicity` | 被试内对数基频映射（清音段松弛声门） |

---

## 四、双流因果神经解码器架构详设

### 4.1 Stream A：`CausalPhonemeCTCNet`（音素流式解码路线）

借鉴 Willett et al. (*Nature* 2023) 与 Card et al. (*NEJM* 2024) 的临床冠军结构，并针对**低延迟流式发声**做严格单向因果改造（参数量约 `4M – 8M`）：

1. **跨日输入仿射适配器（Day-Specific Input Adapter）**：
   $$\tilde{\mathbf{x}}_t = \text{Softsign}\big(\mathbf{W}_{\text{day}} \mathbf{x}_t + \mathbf{b}_{\text{day}}\big), \quad \mathbf{W}_{\text{day}} \in \mathbb{R}^{C \times C}$$
   每个实验日独立学习轻量级线性变换，吸收电极阻抗与神经元漂移，共享后端全部深层时序参数。
2. **因果帧堆叠卷积降采样前端（Causal Strided Unfolding）**：
   采用核宽 $K = 7$（`140 ms` 因果历史感受野）、步长 $S = 2$（降采样至 `25 Hz`，每帧 `40 ms`）的严格左侧填充卷积层，将高维通道压缩至 `256` 维。
3. **状态保持多层单向 GRU（3–5 层 Unidirectional GRU, hidden=384）**：
   **严禁使用双向 BiGRU**，确保在线推理仅依赖过去与当前神经活动。ONNX 导出显式暴露 `h_in / h_out`，在 M3 Pro CPU 单核上每 `40 ms` 前向耗时 `< 1.8 ms`。
4. **流式 CTC 音素发射器（Streaming CTC Emission Logic）**：
   - 输出 41 维 Log-Softmax 分布：`39 ARPAbet 音素 + SIL(词间静音) + BLANK`。
   - **双轨解耦解码（发声不卡顿的关键工程设计！）**：
     - **实时发声快轨（Fast Audio Path，延迟 `80–160 ms`）**：基于 CTC 滞回峰值检测（Hysteresis Peak Triggering）与短窗口前缀束搜索（Beam Width = 8，附带音素 Bigram 转移惩罚），一旦某个非 Blank 音素连续 2 帧后验概率超过阈值（如 `p > 0.55`）或发生状态转移，立即查表转为 **IPA 编码 + 实时统计估计时长 `duration_ms`**，封装为 `MSG_TYPE=0x01` 帧推送给 CHIMERA 立即发声！
     - **高准确字幕与词边界词典回填（`< 2 ms` CMUdict Trie + 3-gram Streaming P2G -> G2P）**：构建扁平整数索引的 `CMUdict` 前缀树（`71,685` 词 / `151,545` 节点）与零泄露 Jelinek-Mercer 插值 3-gram 语言模型（M3 Pro 单步耗时 P50 `0.023 ms`、P99 `0.153 ms`）。支持双模热切换：① `snap_phonemes_to_lexicon=False` 保持零等待原始音素直推，旁路实时输出英文字幕；② `snap_phonemes_to_lexicon=True` 在每个 `SIL` 词边界将带噪预测音素吸附回词典标准 IPA 音素（同时恢复 CMUdict 主重音 `ˈ` 标记）再推入双合成后端，在零前瞻词延迟下显著消除错音。

### 4.2 Stream B：`CausalArticulatoryNet`（直接发声器官参数路线）

保留并精炼 v1.0 的低维物理连续回归架构（参数量约 `1.8M`）：

1. **空间瓶颈 + Group Lasso 稀疏选通道**：$\mathbf{z}_t^{(0)} = \text{LayerNorm}(\mathbf{W}_{\text{spatial}} \mathbf{f}_t + \mathbf{b}_0)$，自动锁定腹侧运动皮层（vSMC）高贡献通道。
2. **因果空洞深度可分离 TCN（2 层，$K=5, d \in \{1, 2\}$）**：聚合过去 `260 ms` 运动准备电位。
3. **状态保持双层单向 GRU（hidden=128）+ 双头输出**：
   - **构音参数头**：输出 $\hat{\mathbf{u}}_t \in [0, 1]^8$。
   - **发声门控头（VAD Gate）**：带双阈值施密特触发器（开 `0.60` / 关 `0.35`）控制 `lung_pressure` 启停，杜绝静息态喘息底噪。
4. **物理感知复合损失函数**：
   $$\mathcal{L}_B = \frac{1}{T}\sum_{t=1}^{T} \| \mathbf{w}_{\text{art}} \odot (\hat{\mathbf{u}}_t - \mathbf{u}_t) \|_1 + \lambda_{\text{vel}} \frac{1}{T-1}\sum_{t=2}^{T} \| \Delta \hat{\mathbf{u}}_t - \Delta \mathbf{u}_t \|_2^2 + \lambda_{\text{vad}} \mathcal{L}_{\text{BCE}}(\hat{g}_t, g_t) + \lambda_{\text{group}} \|\mathbf{W}_{\text{spatial}}\|_{2,1}$$
5. **差异化带宽稳态卡尔曼平滑器（16 维位置-速度状态空间）**：
   - **快通道（高过程噪声 $Q_{\text{fast}}$）**：`tongue_tip`, `lip_aperture`, `lung_pressure`（保辅音闭塞瞬态）。
   - **慢通道（低过程噪声 $Q_{\text{slow}}$）**：`jaw_open`, `tongue_x`, `tongue_y`, `velum`（平滑元音共振峰）。

---

## 五、双可插拔合成后端、类型安全路由与接口协议设计

系统在解码层与合成层之间建立**统一的抽象后端契约（`BaseSynthesisBackend`）与类型安全路由门控（Routing Gate）**：
* 切换至 **Stream B（器官参数直驱）** 时，路由层强制锁定 **Backend 1（CHIMERA 底层接口）**，拒绝一切路由到 Backend 2 的请求并自动置灰前端对应选项；
* 切换至 **Stream A（音素流式解码）** 时，支持在运行时一键无损切换 **Backend 1（CHIMERA 高层物理发声）** 与 **Backend 2（神经音素拟真人声）**，且勾选 `visual_only_sync=True` 时可同时保留 CHIMERA 静音伴随动画。

### 5.1 统一二进制 WebSocket 协议头（Little-Endian，64 Bytes 固定对齐帧）

统一复用 `ws://127.0.0.1:8765` 与固定 **64 字节二进制帧**（零 JSON 序列化、零 GC 抖动），通过 `msg_type` 与 `flags` 协同控制后端模式与静音同步：

| 字节偏移 | 字段名 | 类型 | 长度 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `0..3` | `magic` | `uint32` | 4 B | 协议魔数 `0x4E564353`（`"NVCS"`） |
| `4` | `msg_type` | `uint8` | 1 B | **`0x01` = Stream A 音素手势帧**；**`0x02` = Stream B 连续物理参数帧**；**`0x03` = Hybrid 语调覆盖帧** |
| `5` | `flags` | `uint8` | 1 B | Bit 0: `flush_queue`；Bit 1: `is_word_boundary`；Bit 2: `is_stressed`；**Bit 3: `chimera_visual_only`（Backend 2 发声时静音 CHIMERA 仅渲染舌唇动画）** |
| `6..7` | `seq_id_lo` | `uint16` | 2 B | 滚动帧序号（配合丢包与乱序监测） |
| `8..15` | `lsl_timestamp` | `float64` | 8 B | 原始神经采样块末尾 LSL 硬件时间戳（秒） |
| `16..23` | `send_monotonic_s` | `float64` | 8 B | 解码器发包单调时钟（用于计算端到端 IPC 延迟） |
| `24..59` | `payload` | `union (36 B)` | 36 B | 按 `msg_type` 解析（见下表 A / B 双载荷布局） |
| `60..63` | `dsp_infer_us` | `uint32` | 4 B | Python 端本帧 DSP + ONNX 推理总耗时（微秒） |

#### 载荷布局 A：`msg_type == 0x01`（Stream A 音素流 → 驱动 Backend 1 高层接口 或 Backend 2 神经音素引擎）

| 相对偏移（`payload` 内） | 字段名 | 类型 | 说明 |
| :--- | :--- | :--- | :--- |
| `0..7` | `ipa_utf8[8]` | `uint8[8]` | UTF-8 编码的 IPA 音素符号（以 `\0` 补齐，如 `"t\0"`, `"ʃ\0"`, `"aɪ\0"`, `"SIL\0"`） |
| `8..9` | `arpabet_id` | `uint16` | 内部标准音素 ID（`0–40`） |
| `10..11` | `duration_ms` | `uint16` | 目标发音持续时长（默认由 CTC 发射跨度估计，限幅 `[45, 280] ms`） |
| `12..15` | `confidence` | `float32` | 音素后验置信度 `[0.0, 1.0]` |
| `16..19` | `pitch_hz` | `float32` | 可选基频提示（`0.0` 表示交由合成器默认自然语调曲线控制） |
| `20..35` | `reserved` | `uint8[16]` | 预留扩展区（如词级重打分文本片段 ID） |

#### 载荷布局 B：`msg_type == 0x02`（Stream B 直驱流 → 仅路由至 Backend 1 底层物理参数接口）

| 相对偏移（`payload` 内） | 字段名 | 类型 | 说明 |
| :--- | :--- | :--- | :--- |
| `0..31` | `tract_params[8]` | `float32[8]` | `[tongue_x, tongue_y, tongue_tip, jaw_open, lip_aperture, velum, lung_pressure, vocal_fold_tension]` |
| `32..35` | `vad_prob` | `float32` | 发声门控置信度 `[0.0, 1.0]` |

### 5.2 Backend 1：CHIMERA 物理声道后端（双接口适配 + 静音伴随可视化）

`crates/chimera` 底层 Rust 物理引擎与 `crates/chimera-wasm` 编译产物**保持单一实例完全不变**；所有双流差异均收敛在前端 TypeScript 分发适配层：

```mermaid
sequenceDiagram
    participant DEC as Python 双流解码与路由进程
    participant B2 as Backend 2: 神经音素后端 (仅 Stream A 可选)
    participant DISP as Backend 1: CHIMERA 双接口分发器
    participant AW as CHIMERA AudioWorklet (375 Hz)
    participant WASM as Rust chimera-wasm 求解器

    alt 组合 1: Stream A + Backend 1 (纯物理音素发声)
        DEC->>DISP: MSG_TYPE=0x01 (IPA + duration, visual_only=0)
        DISP->>AW: 高层接口 enqueue_ipa_gesture() 压入协同发音手势队列
    else 组合 2: Stream A + Backend 2 (拟真人声 + 同步声道动画)
        par 拟真人声主音频流
            DEC->>B2: 本地零拷贝队列推送 IPA 音素事件
            B2->>B2: 词边界/6音素聚合 -> Piper ONNX 或 Kokoro MLX -> 15 ms Crossfade 播音
        and 伴随解剖可视化镜像
            DEC->>DISP: MSG_TYPE=0x01 (IPA + duration, visual_only=1)
            DISP->>AW: 高层接口驱动舌唇与气压动画 (音频主增益置 0.0)
        end
    else 组合 3: Stream B + Backend 1 (底层物理参数超低延迟直驱)
        DEC->>DISP: MSG_TYPE=0x02 (50 Hz, float32[8], visual_only=0)
        DISP->>AW: 底层接口 set_tract_params() 直接覆盖目标寄存器
    end

    loop 每 2.67 ms (128 samples @ 48 kHz)
        AW->>WASM: 统一调用底层 C ABI 求解气道状态 (Zero Heap Alloc)
        WASM-->>AW: 返回波形与气道气压快照供 60 FPS 头骨剖面渲染
    end
```

* **Stream A 队列防漂移保护（Jitter Buffer Cap）**：音素入队堆积超过 `3` 个音素（约 `250 ms`）时，自动按比例加速 `duration_ms`（最高 `1.25×`）或丢弃低置信度过时帧。
* **Stream B 防拉链杂音与看门狗**：`AudioWorklet` 内以 `375 Hz` 执行 $\mathbf{u}_{\text{curr}} \leftarrow \mathbf{u}_{\text{curr}} + 0.25(\mathbf{u}_{\text{target}} - \mathbf{u}_{\text{curr}})$ 连续过渡；断流超 `100 ms` 自动衰减 `lung_pressure` 至 `0.0`。
* **Hybrid 模式（可选进阶）**：前端切至 `Mode C` 时，由 Stream A 高层接口驱动口腔构音器官，Stream B 底层接口覆写声门源参数（`vocal_fold_tension`、`lung_pressure`）。

### 5.3 Backend 2：神经音素语音合成后端详设（Stream A 专属）

为解决纯物理引擎音色机械化问题，Backend 2 直接对接 Stream A 的 IPA 音素输出，**完全跳过传统 TTS 的文本转音素（G2P）前端**，提供面向 Apple M3 Pro 的**双档本地零云端合成引擎**：

| 引擎档位 | 底层模型与推理框架 | 输入接口 | M3 Pro 实测特征 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **极速档（Low-Latency）** | **`Piper-TTS`（VITS ONNX, ~20M）** | 直通映射到词表 `phoneme_id_map` 的 IPA Token 序列 | CPU Execution Provider；**TTFA `~40 ms`**，**RTF `~0.03`**（约 30 倍实时），内存 `< 300 MB` | 追求极致闭环跟手响应、模拟临床低延迟播报 |
| **拟真档（High-Fidelity）** | **`Kokoro-82M`（Apple `MLX` / Metal 原生）** | 直通映射至 `config.json` 的 IPA Token ID（绕过 `espeak-ng` / `misaki`） | Apple Silicon Metal GPU 加速；**MOS `~4.45`（逼近真人录音棚音色）**，RTF `~0.08`，TTFA `~90–150 ms` | 高质量开源演示 Demo、与商业级原声合成对标 |

#### Backend 2 实时流式防卡顿三大工程机制
1. **音素脉冲聚合器（Phoneme Burst Assembler）**：VITS / StyleTTS 类神经声学模型需要短音素上下文才能预测自然重音与时长。聚合器实时缓存 Stream A 发射的 IPA 符号，满足以下任一条件立即触发一次合成：① 收到 `flags.is_word_boundary`（`SIL` 词间静音，最优自然边界）；② 连续缓冲达到 **6 个音素**（防止长复合词延迟过高）；③ 距上一个音素超时 **`220 ms`**（句尾自然收口）。
2. **无缝音频拼接（15 ms Hann Crossfade）**：将每次合成的 `24 kHz` PCM 波形尾部 `15 ms` 与下一词头部做 Hann 窗重叠相加（Overlap-Add），写入独立 `sounddevice` / `CoreAudio` 播放环形缓冲，彻底消除词间截断爆音。
3. **声画同步微调偏移（A/V Sync Offset）**：因为 Backend 2 存在词级聚合缓冲延迟，当同时开启 CHIMERA 静音伴随动画（`chimera_visual_only=1`）时，自动对 CHIMERA 的 IPA 队列施加与 Backend 2 实际 TTFA 匹配的微小视觉延迟补偿，保证“屏幕上嘴唇动的那一毫秒，音箱里正好发出对应的拟真人声”。

---

## 六、双流横评基准与零泄露实验协议（Zero-Leakage Evaluation）

严格遵循顺时序切分原则（Chronological Split：前 `70%` 训练 / 中 `15%` 验证 / 后 `15%` 测试，边界留 `2 s` 死区），建立**两套路线的统一横评面板**：

1. **Stream A（音素路线）定量指标**：
   - **音素错误率（PER, Phoneme Error Rate）**：衡量流式因果 CTC 原始解码精度（对比离线 BiGRU 上限以量化“严格因果化”的精度代价）。
   - **词错误率（WER, Word Error Rate）**：旁路轻量语言模型纠错后的句子可懂度（对标 Brain-to-Text 基准）。
   - **流式首音素与音素间发射延迟（P50 / P95 / P99）**。
2. **Stream B（器官参数路线）定量指标**：
   - **8 维声道参数皮尔逊相关性 $r$ 与 RMSE**（附 1,000 次循环移位置换检验 $p < 0.01$ 显著性门槛）。
   - **声学保真度**：合成音频与真值音频的**梅尔倒谱失真（MCD, dB）**与共振峰误差（$\Delta F_1, \Delta F_2$）。
   - **Tier 2 头皮 EEG 肌电诚实性消融实验**：对比 `全频带 (0.5–150 Hz)` vs. `纯运动低频节律 (0.5–30 Hz)` vs. `在线肌电回归剔除后` 的相关性变化，以及参照 Csapó (2023) 拆解“静息/构音门控（VAD）”与“精细舌位轨迹”的分层表现。
3. **2 × 2 双流 × 双后端同台对照实验（核心展示亮点）**：
   - **同源 Stream A 跨后端横评**：同一份脑解码 IPA 音素流，横向对比 **Backend 1（CHIMERA 物理声道）** vs. **Backend 2 极速档（Piper ONNX）** vs. **Backend 2 拟真档（Kokoro-82M MLX）** 的首字延迟（TTFA）、Whisper 自动语音识别回译词准确率（ASR-WER）与主观自然度；
   - **同源 Backend 1 跨解码流横评**：在 CHIMERA 物理引擎上对比 **Stream A（高层 IPA 接口）** 与 **Stream B（底层物理参数直驱接口）** 在“端到端延迟 vs. 辅音可懂度（MCD）vs. 语调表现力”上的帕累托权衡曲线。
4. **实时软件工程 CI 强校验**：
   - 离线批处理 vs. `20 ms` 分块流式推理最大绝对误差 `< 1e-6`；
   - 路由门控单元测试：断言 `Stream B → Backend 2` 路由抛出严格类型拒绝异常；
   - M3 Pro CPU 单核连续 `10,000` 帧压测 P99 耗时 `< 3.0 ms`。

---

## 七、工程目录结构与分阶段落地里程碑

### 7.1 项目标准目录布局

```text
BCI-Research/
└── Project_NeuroVocal_Stream/
    ├── 00_Architecture_Design.md              # 本架构设计文档（v2.1 双流 × 双后端版）
    ├── pyproject.toml                         # Python 依赖 (mne, pylsl, torch, onnxruntime, websockets, pynwb, piper-tts, mlx-audio)
    ├── configs/
    │   ├── stream_a_b2t25_intracortical.yaml  # Brain-to-Text '25 256导音素流配置
    │   ├── stream_b_tier1_ieeg_dutch.yaml     # SingleWordProductionDutch sEEG+SPARC 配置
    │   └── stream_b_tier2_eeg_ema_swiss.yaml  # SWISSUbase EEG+EMA 肌电消融配置
    ├── src/
    │   ├── datasets/                          # Brain-to-Text / XDF / NWB / EMA 统一加载器与顺时序切分
    │   ├── neuro_dsp/                         # 因果脉冲平滑 + Stateful SOS 多子带 High-Gamma / LMP 提取
    │   ├── articulatory_bridge/               # SPARC 反演封装 + 15D -> 8D 标定器 + ARPAbet <-> IPA 映射表
    │   ├── decoders/
    │   │   ├── stream_a_phoneme_ctc.py        # Stream A: Day-Specific Linear + 因果 GRU + 流式 CTC 发射器
    │   │   └── stream_b_articulatory.py       # Stream B: CausalArticulatoryNet + VAD + 稳态卡尔曼平滑
    │   ├── synthesizers/
    │   │   ├── base_router.py                 # BaseSynthesisBackend 抽象接口与 2x2 类型安全路由门控
    │   │   ├── backend1_chimera_ws.py         # Backend 1: CHIMERA 64B 二进制 WebSocket 适配器 (含 visual_only 标志)
    │   │   └── backend2_phoneme_tts.py        # Backend 2 (Stream A 专属): 音素脉冲聚合 + Piper ONNX / Kokoro MLX + Crossfade
    │   ├── streaming/
    │   │   ├── lsl_replayer.py                # 进程 1: 硬件级时钟 LSL 回放器
    │   │   ├── dual_stream_runtime.py         # 进程 2: 双流 ONNX 实时推理与后端调度器
    │   │   └── protocol_64b.py                # 统一 64 字节二进制协议编解码器 (MSG_TYPE 0x01/0x02/0x03)
    │   └── evaluation/                        # 流式等价性校验、PER/WER、ASR-WER、MCD、置换检验与 P99 延迟遥测
    ├── vendor/
    │   └── chimera-vocal-synth/               # 上游 CHIMERA 物理引擎 + 前端双接口 WebSocket 分发与静音伴随动画扩展
    └── tests/
        ├── test_protocol_and_routing_gate.py  # 64B 协议与 2x2 路由门控 (含禁用 Stream B -> Backend 2 校验)
        ├── test_causal_equivalence.py         # 离线与流式逐样本误差 < 1e-6 强校验
        └── test_latency_budget.py             # M3 Pro 单核双流推理 P99 < 3 ms 与 Backend 2 TTFA 压测
```

### 7.2 五阶段渐进开发里程碑（按“最快出惊艳效果”排序）

| 里程碑 | 阶段名称 | 预计工时 | 核心任务 | 验收红线（Exit Criteria） |
| :--- | :--- | :--- | :--- | :--- |
| **M0** | **双后端底座与 2×2 路由门控打通** | `5 – 7 h` | 补装 Rust + `wasm-pack`，跑通 CHIMERA 双接口 WebSocket 适配层（含 `visual_only` 静音伴随模式）；同步集成 Backend 2（`Piper ONNX` + `Kokoro-82M MLX` 直通 IPA 接口与 15 ms Crossfade） | Python 模拟发送同一串 IPA 流，可一键切换“CHIMERA 纯物理发声”与“Kokoro/Piper 拟真人声 + CHIMERA 同步嘴型动画”，且 Stream B 路由至 Backend 2 被强校验拦截 |
| **M1** | **Stream A 率先出王炸效果（Brain-to-Text '25 双后端清晰说整句）** | `8 – 10 h` | 接入 `Brain-to-Text '25` 公开皮层内数据，在 M3 Pro MPS 训练因果 `CausalPhonemeCTCNet`，导出 ONNX 接 LSL 实测 | 测试集实时逐音素流式驱动双后端说出**清晰可懂的完整英文句子**，支持现场一键对比“物理气道音色 vs. 拟真人声” |
| **M1.5** | **超低延迟流式 P2G 与词典音素回填纠错** | `2 – 3 h` | 嵌入 `< 2 ms` 扁平 `CMUdict` 前缀树 + 零泄露 3-gram 流式束搜索，支持实时英文字幕转写与 `SIL` 词边界标准音素回填（含主重音恢复） | 单步 P99 `< 2.0 ms`（实测 `0.15 ms`），未见测试集 PER 降至 `< 10%` 并输出纠错前后双后端对比音频 |
| **M2** | **Stream B 底层直驱与 Oracle 上限标定** | `6 – 8 h` | 实现 `neuro_dsp` 因果多子带提取器与 `SPARC 15D → 8D` 标定器；在 `SingleWordProductionDutch` 上训练 `CausalArticulatoryNet` 并通过离线-流式 `< 1e-6` 等价性单测 | 打通 `< 25 ms` 端到端连续直驱闭环，完成与 Stream A 的同台延迟/可懂度对比 |
| **M2.5** | **Stream B 物理声门/辅音闭塞拯救与 256 导 vSMC 纯连续 8D 验证** | `4 – 6 h` | 修复 CHIMERA 双重声门压衰减并引入连续声门外展（`breathiness`）VOT 机制（8D 往返 `MCD = 1.89 dB`）；构建自监督 `SPARCToChimera8DNet` 非线性逆标定 + 高 vSMC 覆盖受试者 `sub-03` 解码；在 `T15` 256 导微电极上训练零音素/零语言模型的纯连续 `VSMCCausalArticulatoryNet`（`50 Hz × 8D`）+ 25 节点分位数极值恢复 | `sub-03` 测试集 `mean_r = 0.3085 (p = 0.001)`；`T15` 118 句未见测试集纯连续流式 ONNX `mean_r = 0.6724`（分位数恢复 `0.6593`）、单步耗时 `P50 = 0.55 ms` |
| **M3** | **Tier 2 头皮 EEG+光学/EMA 构音边界消融审计** | `5 – 6 h` | 接入免登录公开 **KaraOne**（62 导 `1000 Hz` 头皮 EEG + 专用 `EMG/EOG` 导联 + Kinect 光学唇颌追踪 + 同步发音/默想试次，兼容 SWISSUbase EMA），执行 `0.5–145 Hz` 全频带 vs. `0.5–30 Hz` 3D 表面拉普拉斯 + 因果肌电回归 vs. `8–30 Hz` 纯 $\mu/\beta$ 四档消融及 `1000 Hz` LSL 闭环验证 | 实测单步 `P50 = 0.90 ms`、`LSL -> WS P50 = 2.25 ms`；完整确立三阶空间分辨率定律（微电极 `r=0.672` → sEEG `r=0.309` → 头皮 `0.5–30 Hz r=0.253` [舌尖 `p=0.12` NS] → 纯 `8–30 Hz` 仅保留发声门控 `lung r=0.320, p=0.001`） |
| **M4** | **Hybrid 模式与全系统热切换收官** | `4 – 6 h` | 实现统一 `DualStreamRuntime` 四模式热切换主控与 `chimera render hybrid`（`0x01` Stream A+P2G 口腔构音骨架 + `0x03` Stream B 50 Hz 脑控呼吸压/基频语调叠加），汇总全里程碑白皮书 [01_Final_Evaluation_Report.md](./01_Final_Evaluation_Report.md) | 四模式单核实时闭环全绿通过（`Mode C` 并行单步 `P50 = 2.02 ms`、`LSL -> WS P50 = 3.39 ms`，基频跨度扩展至 `5.76` 半音且首句 `ASR WER = 0.0%`） |

---

## 八、权威核验参考文献与开源资源表

1. **Card, N. S., Wairagkar, M., Iacobacci, C., Hou, X., Singer-Clark, T., Willett, F. R., Kunz, E. M., Fan, C., Vahdati Nia, M., Deo, D. R., Srinivasan, A., Choi, E. Y., Glasser, M. F., Hochberg, L. R., Henderson, J. M., Shahlaie, K., Stavisky, S. D., & Brandman, D. M. (2024).** An Accurate and Rapidly Calibrating Speech Neuroprosthesis. *New England Journal of Medicine*, 391(7), 609–618. DOI: `10.1056/NEJMoa2314132` | Dryad Dataset DOI: `10.5061/dryad.dncjsxm85`.（Stream A 首选主力万句级皮层内数据集 *Brain-to-Text '25*）
2. **Willett, F. R., Kunz, E. M., Fan, C., et al., Shenoy, K. V., & Henderson, J. M. (2023).** A high-performance speech neuroprosthesis. *Nature*, 620(7976), 1031–1036. DOI: `10.1038/s41586-023-06377-x` | PMCID: `PMC10468393`.（Day-Specific 对齐层 + GRU-CTC 音素解码范式奠基工作）
3. **Anumanchipalli, G. K., Chartier, J., & Chang, E. F. (2019).** Speech synthesis from neural decoding of spoken sentences. *Nature*, 568(7753), 493–498. DOI: `10.1038/s41586-019-1119-1`.（Stream B 神经→声道运动学→语音合成两阶段范式基石）
4. **Littlejohn, K. T., Cho, C. J., Liu, J. R., et al., Chang, E. F., & Anumanchipalli, G. K. (2025).** A streaming brain-to-voice neuroprosthesis to restore naturalistic communication. *Nature Neuroscience*, 28(4), 902–912. DOI: `10.1038/s41593-025-01905-6`.（80 ms 增量流式脑到语音闭环假体里程碑）
5. **Wairagkar, M., Card, N. S., Singer-Clark, T., et al., Brandman, D. M., & Stavisky, S. D. (2025).** An instantaneous voice-synthesis neuroprosthesis. *Nature*, 644, 145–152. DOI: `10.1038/s41586-025-09127-3`.（毫秒级瞬时闭环语音与语调副语言合成）
6. **Cho, C. J., Wu, P., Prabhune, T. S., Agarwal, D., & Anumanchipalli, G. K. (2024).** Coding Speech through Vocal Tract Kinematics. *IEEE Journal of Selected Topics in Signal Processing*, 18(8), 1427–1440. DOI: `10.1109/JSTSP.2024.3497655` | arXiv: `2406.12998`.（开源工具库 `SPARC`）
7. **Verwoert, M., Ottenhoff, M. C., Goulis, S., et al., & Herff, C. (2022).** Dataset of Speech Production in intracranial Electroencephalography. *Scientific Data*, 9, 434. DOI: `10.1038/s41597-022-01542-9` | OSF: `10.17605/OSF.IO/NRGX6`.（Stream B Tier 1 开源 sEEG 数据集）
8. **Friedrichs, D., Vyshnevetska, V., Lancheros, M., & Moran, S. (2026).** A multimodal speech-production dataset with time-aligned articulography, EEG, audio, and vocal-tract anatomy. *Scientific Data*. DOI: `10.1038/s41597-026-07704-3`（同期配准方法见 *Interspeech* 2024, DOI: `10.21437/Interspeech.2024-1299`）.（Stream B Tier 2 同步 EEG + EMA 开源语料）
9. **Anastasopoulou, I., Cheyne, D. O., van Lieshout, P., & Johnson, B. W. (2024).** Decoding kinematic information from beta-band motor rhythms of speech motor cortex: a methodological/analytic approach using concurrent speech movement tracking and magnetoencephalography. *Frontiers in Human Neuroscience*. DOI: `10.3389/fnhum.2024.1305058`.（证实无创低频 $\mu/\beta$ 运动节律独立于高频肌电携带构音动力学信息）
10. **Csapó, T. G., Arthur, F. V., Nagy, P., & Boncz, Á. (2023).** Towards Ultrasound Tongue Image prediction from EEG during speech production. *Interspeech 2023*. DOI: `10.21437/Interspeech.2023-40` | arXiv: `2306.05374`.（头皮 EEG 预测构音器官粗/细粒度物理上限实证）
11. **Bocquelet, F., Hueber, T., Girin, L., Savariaux, C., & Yvert, B. (2016).** Real-Time Control of an Articulatory-Based Speech Synthesizer for Brain Computer Interfaces. *PLOS Computational Biology*, 12(11), e1005119. DOI: `10.1371/journal.pcbi.1005119`.（实时闭环发音合成 BCI 先驱研究）
12. **Kothe, C., Shirazi, S. Y., Stenner, T., et al., & Makeig, S. (2025).** The lab streaming layer for synchronized multimodal recording. *Imaging Neuroscience*, 3, IMAG.a.136. DOI: `10.1162/IMAG.a.136`.（LSL 行业标准时间同步协议）
13. **Hodge, J. (`jamesondh`).** *CHIMERA: Physical-Modeling Voice Synthesizer (`chimera-vocal-synth`)*. GitHub Repository: https://github.com/jamesondh/chimera-vocal-synth .（纯 Rust/Wasm 零采样物理气道与湍流语音合成引擎）
14. **Zhao, S., & Rudzicz, F. (2015).** Classifying phonological categories in imagined and articulated speech. *Proceedings of IEEE ICASSP 2015*, 992–996. DOI: `10.1109/ICASSP.2015.7178118`.（M3 免登录同步 64 导头皮 EEG + 专用 EMG/EOG + Kinect 光学唇颌追踪 + 发音/默想双模态开源语料 *Kara One*）
