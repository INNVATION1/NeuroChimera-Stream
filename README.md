# NeuroChimera-Stream：双流神经解码 × 双可插拔语音合成实时闭环系统

![Python 3.10+](https://img.shields.io/badge/Python-3.10%20--%203.12-3776AB?logo=python&logoColor=white)
![Backends: CHIMERA Rust/Wasm + Piper ONNX](https://img.shields.io/badge/Synth-CHIMERA%20FDTD%20%2B%20Piper%20ONNX-ff69b4)
![Zero Future Leakage](https://img.shields.io/badge/Causality-Zero%20Lookahead-success)

本项目包含架构设计说明书 [00_Architecture_Design.md](./00_Architecture_Design.md)（v2.1）与全里程碑实测评估白皮书 [01_Final_Evaluation_Report.md](./01_Final_Evaluation_Report.md)，构建了一套**严格零时间泄露、毫秒级低延迟**的“双流神经解码 → 物理声道（`CHIMERA` Rust/Wasm FDTD）/ 神经音素（`Piper VITS ONNX`）双可插拔后端 + `Mode C` 脑控语调融合”实时脑机语音合成系统。

> 🔗 **系列开源仓库矩阵导航（Ecosystem Cross-Links）**：
> * 📚 **全栈理论与实验母仓**：[BCI-Research（面向 EE + SWE 的 12 周脑机接口从零入门课程库）](https://github.com/INNVATION1/BCI-Research)（本项目亦以 `git subtree` 方式同步维护于母仓 `Project_NeuroVocal_Stream/` 子目录）
> * 🎙️ **当前独立镜像仓**：[NeuroChimera-Stream](https://github.com/INNVATION1/NeuroChimera-Stream)（双流解码 × `CHIMERA` 2D 物理声道 FDTD 与 `Piper` 神经合成）
> * 🚀 **姊妹旗舰语音基座仓**：[NeuroFlow-Voice](https://github.com/INNVATION1/NeuroFlow-Voice)（`45D SAPPI` × `LibriTTS-R` 40 真人 `1-Step MeanFlow` × 45-Session 纵向与 11 被试 3D 跨脑基座）

* **跨硬件开箱即用**：训练脚本自动识别 **NVIDIA GPU (`CUDA`) / Apple Silicon (`MPS`) / 纯 `CPU`**；实时流式合成与 WebSocket 声道推演在普通笔记本 CPU 上即可流畅运行。云端复现请见母仓 [Colab_GPU_Cloud_Reproduction_Guide.md](https://github.com/INNVATION1/BCI-Research/blob/main/docs/Colab_GPU_Cloud_Reproduction_Guide.md) 与 [colab_reproduce_all.py](https://github.com/INNVATION1/BCI-Research/blob/main/scripts/colab_reproduce_all.py)。
* **全公开免审批数据集**：所有脑电与语音包拉取脚本均为**免注册直连下载 + SHA256 断点校验**，无需申请受控权限。

---

## 一、三档渐进式爽跑指南（Quickstart：从 1 分钟自检到完整脑电复现）

### 0. 系统前置依赖准备（Prerequisites）

在进入项目前，请确认系统已安装以下基础工具（如果只跑 **Tier 1 纯 Python 单元测试**，只需 Python 即可）：

| 依赖项 | 用途 | 一行安装命令（macOS / Linux） |
| :--- | :--- | :--- |
| **Python `3.10–3.12`** | 核心解码、训练与流式引擎 | 推荐使用 [`uv`](https://docs.astral.sh/uv/)（`curl -LsSf https://astral.sh/uv/install.sh \| sh`）或系统自带 `python3 -m venv` |
| **`liblsl`** *(Tier 3 M1/M3 需要)* | `pylsl` 实时脑电传输底层 C++ 动态库 | **macOS**: `brew install labstreaminglayer/tap/lsl`<br>**Linux / Conda**: `conda install -c conda-forge liblsl`（或从 [liblsl Releases](https://github.com/sccn/liblsl/releases) 安装 `.deb`） |
| **Rust + `wasm32` target** *(Tier 2+ 需要)* | 编译 `CHIMERA` 物理声道 Wasm 与原生 CLI | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh` 后执行：<br>`rustup target add wasm32-unknown-unknown` |
| **Node.js `>= 18` & `npm`** *(Tier 2+ 需要)* | `CHIMERA` Web 声道前端与 TypeScript 桥接检查 | **macOS**: `brew install node` / **Linux**: 通过 `nvm` 或包管理器安装 |

> 💡 **大文件外置磁盘重定向（可选）**：默认数据与权重保存在项目根目录 `{data,models,outputs}` 下（已被 `.gitignore` 忽略）。若本机内置硬盘空间紧张，可在运行任何脚本前设置：
> ```bash
> export NEUROVOCAL_STORAGE_ROOT="/Volumes/ExternalSSD/neurovocal_assets"   # Linux 可填 $HOME/ssd/neurovocal_assets
> ```

---

### ⚡ Tier 1：1 分钟零数据极速验证（无需下载任何数据集、无需 Rust/GPU）

刚克隆完仓库，想立刻确认环境、64 字节二进制流协议、因果滤波器与 `2 × 2` 类型安全路由全部正常？只需 4 行命令：

```bash
# 若独立克隆镜像仓：git clone https://github.com/INNVATION1/NeuroChimera-Stream.git && cd NeuroChimera-Stream
# 若从母仓 BCI-Research 进入：cd Project_NeuroVocal_Stream

# 方式 A：使用 uv（极速推荐，约 15 秒装完）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,tts,m1,m2]"

# 方式 B：如果没有装 uv，使用标准 venv + pip 一样丝滑：
# python3 -m venv .venv
# .venv/bin/pip install --upgrade pip
# .venv/bin/pip install -e ".[dev,tts,m1,m2]"

# 运行代码规范、严格类型检查与全套因果等价性/延迟基准单元测试
.venv/bin/ruff check src tests scripts
.venv/bin/mypy --config-file pyproject.toml src tests scripts
.venv/bin/pytest -v
```

---

### 🎹 Tier 2：3 分钟听声 + 浏览器实时 2D 物理声道动画（零脑电数据，仅 ~65 MB 语音包）

无需下载 GB 级脑电数据，即可编译 `CHIMERA` 物理声道引擎、拉取轻量 `Piper` 神经语音包，一键生成双后端对比 `.wav` 并在浏览器里实时观看发声器官运动！

#### 2.1 无头双后端发声验收（生成 `outputs/` 下的对比 `.wav`）

```bash
# 1. 自动克隆锁定版本的 CHIMERA 引擎、注入双流桥接补丁并编译 Rust CLI + Wasm
./scripts/setup_chimera_vendor.sh

# 2. 下载轻量 Piper VITS ONNX 语音包 (~65 MB)
.venv/bin/python scripts/download_piper_voice.py

# 3. 渲染同一句解码音素流 ("Hello, can you hear me?") 的物理声道 vs. 神经 TTS 双后端音频
.venv/bin/python scripts/m0_verify_and_demo.py --mode headless-verify
```

运行完成后，直接播放 `outputs/` 目录中新生成的 `.wav` 文件即可对比物理声道合成与神经音素合成的音质与延迟报告（`outputs/m0_report.json`）。

#### 2.2 浏览器实时 2D 声道动画交互 Demo（强烈推荐体验！）

打开**两个终端窗口**（均位于本项目根目录）：

```bash
# 终端 1：启动 CHIMERA 本地 Web 物理声道可视化界面
npm --prefix vendor/chimera-vocal-synth run dev

# 终端 2：启动 50 Hz 实时双流 WebSocket 推流器 (ws://127.0.0.1:8765)
.venv/bin/python scripts/m0_verify_and_demo.py --mode live-ws
```

在浏览器打开终端 1 打印的本地地址（通常为 `http://localhost:5173`），点击页面音频激活按钮，即可实时看到并听到由 `Stream A`（音素队列）与 `Stream B`（`50 Hz` 8D 连续舌位/声门轨迹）交替驱动的物理声道发声！

---

### 🧠 Tier 3：真实公开脑电数据集端到端训练与全里程碑复现（`M1 → M4`）

各里程碑相互解耦，可按兴趣单独挑选运行，也可从 `M1` 到 `M4` 顺序通关：

| 里程碑 | 神经模态与公开数据集（均免登录直连） | 下载体积 | 典型耗时 (M 系列芯片 / GPU) |
| :--- | :--- | :---: | :---: |
| **M1 & M1.5** | 256 导皮层内微电极（`Brain-to-Text '25` `T15` 子集）+ 流式 `CMUdict` 3-gram 纠错 | ~1.5 GB | ~5–10 分钟 |
| **M2 & M2.5** | 立体定向脑电 `sEEG`（`SingleWordProductionDutch-iBIDS` `sub-01..03`）+ `SPARC` 8D 连续声道解码 | ~1.8 GB | ~10–18 分钟 |
| **M3** | 62 导 1000 Hz 无创头皮 `EEG` + 肌电/光学唇颌同步（多伦多大学 `KaraOne` `MM15, MM16`） | ~2.2 GB | ~8–12 分钟 |
| **M4** | `DualStreamRuntime` 四模式零重启热切换 + `Mode C` 脑控语调融合收官矩阵 | 复用上述缓存 | ~2 分钟 |

```bash
# --- Milestone M1：拉取 Brain-to-Text '25 临床皮层内子集 + 训练因果 GRU-CTC + LSL 双后端真实发声 ---
.venv/bin/python scripts/download_b2t25_subset.py
.venv/bin/python scripts/train_stream_a_ctc.py --steps 1600 --batch-size 32
.venv/bin/python scripts/m1_verify_real_brain_to_voice.py --num-trials 3

# --- Milestone M1.5：< 2 ms CMUdict 前缀树 + 3-gram 流式 P2G 词边界回填纠错 A/B 验收 ---
.venv/bin/python scripts/m1_5_verify_streaming_p2g.py --num-ab-trials 5

# --- Milestone M2：拉取 Dutch sEEG 数据 + Stream B 连续 8D 器官参数训练与双流横评 ---
.venv/bin/python scripts/download_dutch_ibids_subset.py --subjects sub-01 sub-02 sub-03
.venv/bin/python scripts/train_stream_b_articulatory.py --subjects sub-01 sub-02 --steps 900
.venv/bin/python scripts/m2_verify_stream_b_and_compare.py --subjects sub-01 sub-02

# --- Milestone M2.5：Stream B 物理闭塞拯救升级（8D 逆映射往返 MCD = 1.89 dB + sub-03 / T15 纯连续流式发声）---
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/m2_5_rescue_train_and_verify.py --dutch-subjects sub-03 sub-01

# --- Milestone M3：KaraOne 无创头皮 EEG 四档肌电/慢电位诚实性消融审计 + 1000 Hz LSL 实时闭环 ---
.venv/bin/python scripts/download_karaone_subset.py --subjects MM15 MM16
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/m3_scalp_eeg_ablation_and_verify.py --subjects MM15 MM16 --steps 850

# --- Milestone M4：DualStreamRuntime 四模式零重启热切换 + Mode C 脑控语调融合全矩阵验收 ---
.venv/bin/python scripts/m4_verify_hybrid_and_full_matrix.py
```

---

## 二、目录与大体积资产隔离规范（Storage Conventions）

所有原始神经数据集、模型权重（`.onnx` / `.pt` / `.safetensors`）、合成音频（`.wav`）与上游 `CHIMERA` 编译目录均被 `.gitignore` 严格隔离，保持代码仓轻量纯净：

```text
NeuroChimera-Stream/             # (母仓内对应 Project_NeuroVocal_Stream/)
├── .github/workflows/ci.yml     # 独立仓 GitHub Actions 自动化单测与静态检查
├── .gitignore / LICENSE         # 独立仓大体积资产隔离规则与开源协议
├── 00_Architecture_Design.md    # 系统架构与 64B 协议设计说明书 (v2.1)
├── 01_Final_Evaluation_Report.md# M0–M4 全里程碑实测指标与诚实性审计白皮书
├── pyproject.toml               # 包配置、可选依赖组与 ruff / mypy 静态检查规则
├── src/neurovocal/              # 核心 Python 源码包 (neuro_dsp / streaming / synthesizers / decoders)
├── scripts/                     # 自动数据拉取、上游构建与 M0–M4 训练验收脚本
├── tests/                       # 因果零泄露、环形缓冲、安全路由与延迟基准单测
├── data/                        # [Git Ignored] 原始只读数据 (raw/)、中间特征 (interim/) 与顺时序切分集 (processed/)
├── models/                      # [Git Ignored] 模型检查点、CMUdict 词典缓存、SPARC 与 Piper 语音包
├── outputs/                     # [Git Ignored] 评测 JSON 报告、延迟日志与对比音频 (.wav)
└── vendor/                      # [Git Ignored] 锁定 Commit SHA 的上游源码 (chimera-vocal-synth)
```

---

## 三、工程红线与常见问题排障（Standards & Troubleshooting）

### 核心实时因果工程红线
1. **严格零未来泄露（Zero Lookahead）**：`neuro_dsp/` 与 `streaming/` 中严禁使用 `scipy.signal.filtfilt`、双向 RNN 或跨全集 `fit_transform`；所有流式算子必须显式传递状态。
2. **2 × 2 类型安全路由**：`Stream B`（连续 8D 发声器官轨迹）严禁路由至 `Backend 2`（离散音素神经 TTS），非法路由显式抛出 `IncompatibleRouteError`。
3. **提交前合规与独立仓完整性校验**：运行 `python3 scripts/verify_project.py` 确保零本地绝对路径泄露、零断链且无越界父目录引用。

### 常见报错一秒排障（FAQ）
* **报错 `RuntimeError: LSL binary library file was not found`**：说明系统缺少 `liblsl` C++ 动态库。macOS 执行 `brew install labstreaminglayer/tap/lsl`；若安装在自定义路径，可导出 `export PYLSL_LIB=/opt/homebrew/lib/liblsl.dylib`（Intel Mac 为 `/usr/local/lib/liblsl.dylib`）。
* **运行 `./scripts/setup_chimera_vendor.sh` 提示找不到 `wasm32-unknown-unknown`**：执行 `rustup target add wasm32-unknown-unknown` 后重跑即可。
* **国内网络拉取 HuggingFace / GitHub 较慢**：可在运行下载脚本前设置镜像环境变量 `export HF_ENDPOINT=https://hf-mirror.com`。
* **macOS 14 Sonoma 上 PyTorch MPS 兼容性**：`pyproject.toml` 已自动锁定 `torch>=2.2.0,<2.6.0` 以保障原生 MPS 加速稳定运行。
