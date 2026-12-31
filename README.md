# Hourly Wind and Solar Generator (F-eL + A_r)

**English** | [中文](#风速--太阳辐射逐小时生成器f-el--a_r)

A hierarchical coarse-to-fine generative model for synthesizing hourly 50 m wind speed (`WS50M`) and surface solar irradiance (`GHI`) at **Kassø, Denmark (55.03°N, 9.28°E)** from NASA POWER data (2005–2025, UTC). Given the monthly statistics of a historical source year, the model produces arbitrarily many distinct hourly realizations that preserve the same monthly climate while varying the timing and sequence of storms, fronts, and calm spells.

**Contents:** [1 Model Architecture](#1-model-architecture) · [2 Performance at Kassø](#2-performance-at-kassø) · [3 Quick Start](#3-quick-start) · [4 Limitations](#4-limitations) · [5 Future Work](#5-future-work) · [6 Repository, Retraining, and References](#6-repository-retraining-and-references)

---

## 1 Model Architecture

The generator (`~3.9M` parameters in total) disaggregates monthly climate statistics down to hourly values across **five hierarchical stages**: discrete-token Transformers (32 × 32 coarse-to-fine quantile bins with adaptive LayerNorm conditioning) handle temporal scales down to 3 hours, and a conditional 1-D diffusion model generates the final hourly wind and solar fluctuations. Because each stage splits an already-fixed parent mean or solves exact log-space scale parameters (`solve_log`), monthly wind means, daily spreads, and solar totals are preserved by construction.

```text
Monthly source-year statistics (wind mean/std, clearness mean/std, calm-hour hint)
        │
  1  TopM          month block → 6-day segments    segment wind & clearness means/spreads
  2  TopJ          6-day segment → daily means     daily mean wind (log-space exact fit)
        │
  3  State         per day                         count n_L ∈ [0, 8] of low 3-h blocks (< 4.47 m/s)
        │
  4  W3 / W4 / W5  1 d → 12 h → 6 h → 3 h          wind halving around DailyRhythm M (F + eL + boundary weights)
     K (K1–K5)     6 d → 3 d/2 d → 1 d → ... → 3 h solar energy splitting
        │
  5  Cubic spline  through 3-h wind means (mean-preserving)
     AR-A          per 6 h                         hourly residual RMS amplitude A_r
     AR-D          3 h → 1 h (100-step diffusion)  hourly wind residual & clearness deviation
        ▼
Hourly wind speed (m/s) & GHI (W/m²)  ──►  seamless roll-forward to next month block
```

### Stage Breakdown

| Stage | Module & Weights | Resolution | Role & Implementation Details |
|---|---|---|---|
| **1. TopM** | `month.py` (`topm.pt`) | Month block → 6 d | Splits each month block (five 6-day segments; six for block 12, 61 segments = 366 days) via DCT shape tokens. Pretrained on 52 European sites (`sites/sites.csv`) and fine-tuned on Kassø. |
| **2. TopJ** | `month.py` (`topj.pt`) | 6 d → 1 d | Generates 6-day daily wind shapes and solves exact segment mean/spread via `solve_log`. Pretrained on the 52 European sites (kept without Kassø fine-tuning, as fine-tuning gave no holdout gain). |
| **3. State** | `state.py` (`state.pt`) | Daily | Two small MLPs (`pc`, `pv`) read daily means in a ±3-day window, 6-day stats, and season to sample feasible low-block counts `n_L` (3-h mean `< 4.47 m/s`), carrying the final block state into the next day. |
| **4. Splits** | `splits.py`, `inputs.py` (`wind.pt`, `solar.pt`, `daily_rhythm.pt`, `boundary.pt`) | 1 d → 12 h → 6 h → 3 h | Halving Transformers (`d=96`, 4 heads, 3 blocks). Wind splits (`W3–W5`) model deviations from a seasonal/diurnal baseline MLP (`DailyRhythm` `M`); `K` splits solar energy across `6 d → 3 h`. |
| **5. Hourly** | `splits.py`, `hourly.py` (`amplitude.pt`, `hourly.pt`) | 3 h → 1 h | Fits a mean-preserving cubic spline (`interp_means`) through 3-h wind means. `AR-A` predicts 6-h residual RMS amplitude `A_r`; `AR-D` (6 ConvNeXt blocks with banded ±24 h RoPE attention, `v`-prediction cosine diffusion) generates hourly wind residuals and clearness deviations, projecting onto exact 3-h wind means (`v ≥ 0`) and daytime solar energy at every step. |

### Key Design Mechanisms

- **What `F-eL + A_r` means:**
  - **`F` (frequency-only calm conditioning):** `W3–W5` receive only the daily count `n_L / 8` rather than fixed low-block positions, avoiding artificial wind jumps across `4.47 m/s`.
  - **`eL` (all-low preservation):** On days with `n_L = 8` and daily mean `< 4.47 m/s`, candidate splits that would push either child `≥ 4.47 m/s` are masked out so stray gusts do not break long calm spells.
  - **`A_r` (residual amplitude guidance):** Decoupling smooth inter-block interpolation from the 6-h residual amplitude `A_r` stabilizes hourly ramps.
- **Continuity across boundaries (`blocks.py`):** Every coarser level is generated ahead of the next finer level across month boundaries (`TopM` +2 blocks, `TopJ` +12 d, `State` +9 d, `W3/W4/W5` +6/5/4 d, `AR-A` +4 d) so splits always see bidirectional context. In `W3–W5`, fitted boundary weights (`boundary.pt`) adjust candidate token log-probabilities to match training step statistics. When advancing to the next month block, `AR-D` holds accepted prefix hours fixed throughout denoising.
- **Monthly calm-hours safeguard (`blocks.py`):** Because stages below the daily mean do not enforce monthly calm-hour totals, each completed month block is checked against the source year (`±12%` of mean monthly calm hours and `±2%` cumulative annual error). If outside tolerance, the block is redrawn together with the final 3–8 days of the previous block (`REDO`) so transitions remain organically generated (up to 50 attempts; closest attempt kept and logged in `manifest.csv`).

---

## 2 Performance at Kassø

All benchmarks are evaluated at **Kassø, Denmark (`55.03°N, 9.28°E`)** with a strict chronological split: **2005–2018** for training, **2019–2020** holdout for checkpoint selection, and **2021–2025** strictly unseen evaluation. No post-hoc filtering or output correction is applied.

Note that annual mean wind, daily mean spread, calm-hour totals, and annual GHI totals are **conditioned inputs**; the substantive tests are calm-spell lengths, strong-wind persistence, hourly ramps, and short-term variability.

### Benchmark Summary (51 samples per source year)

| Metric | All 21 yr (Real / Gen) | Unseen 2021–2025 (Real / Gen) |
|---|---|---|
| **Generative Tests** | | |
| Calm spells ≥ 48 h (per year) | 1.95 / 1.87 | 1.60 / 1.71 |
| Longest calm spell of the year (h) | 66.6 / 65.4 | 64.4 / 63.1 |
| Share of calm hours in spells ≥ 48 h | 0.081 / 0.079 | 0.063 / 0.069 |
| Calm spells of 1–2 h (per year) | 20.8 / 24.3 | 22.2 / 24.0 |
| Calm spells ≤ 6 h (per year) | 60.7 / 67.6 | 62.4 / 68.1 |
| Std of hourly wind changes (vs real) | +1.6% | −0.5% |
| Large hourly jumps > 1.585 m/s, up (per year) | 69.4 / 68.9 | 72.5 / 66.6 |
| Large hourly jumps > 1.585 m/s, down (per year) | 38.1 / 39.1 | 43.4 / 36.8 |
| Variability 3–6 h (vs real) | +4.0% | −2.3% |
| Variability < 3 h (vs real) | −21.9% | −28.1% |
| Strong-wind events ≥ 12 h (> 11.78 m/s, per year) | 25.0 / 25.7 | 23.6 / 25.2 |
| Longest strong-wind event (h) | 58.2 / 60.2 | 58.4 / 55.7 |
| **Conditioned Climate Quantities** | | |
| Annual mean wind (m/s) | 7.627 / 7.627 | 7.566 / 7.568 |
| Std of daily mean wind (m/s) | 2.818 / 2.821 | 2.786 / 2.787 |
| Calm hours per year (< 4.47 m/s) | 1448 / 1447 | 1485 / 1483 |
| Annual GHI total (vs real) | 0.0% | 0.0% |

Full breakdowns across all splits (including 2019–2020 holdout) are in [results/metrics.md](results/metrics.md), and year-by-year results are in [results/yearly.csv](results/yearly.csv).

### Key Highlights

- **Multi-day persistence and ramps:** Long calm spells (≥ 48 h frequency and annual maximum duration), strong-wind events, and hourly ramp magnitudes/frequencies closely match Kassø observations on both historical and unseen 2021–2025 years.
- **High sample diversity (no memorization):** After removing seasonal and diurnal cycles, hourly correlation between a sample and its source year (`0.072`) matches inter-sample correlation (`0.074`). The nearest real year is the source year in only `4.8%` of cases (chance level), and the onset of the longest calm spell shifts by ~70 days across samples.
- **Reliable monthly climate tracking:** Monthly and annual wind/solar totals match the source year, with `48.1%` of month blocks passing the calm-hours check on the first attempt and an average of `4.0` attempts per block.

**Definitions:** *Calm hour* = wind `< 4.47 m/s`; *Low block* = 3-h mean `< 4.47 m/s`; *Large jump* = `|Δv| > 1.585 m/s` in 1 h; *Month block* = 12 blocks of five 6-day segments (six for block 12); *Clearness `k`* = `GHI / clear-sky GHI`.

---

## 3 Quick Start

Requires Python 3.12+ and **one NVIDIA CUDA GPU**. Run from the repository root:

```bash
pip install -r requirements.txt
python -m windgen.generate --years 2024 --n 4 --seed 1
```

On a Slurm cluster (uses `singularity` if `CONTAINER` is set, otherwise the environment's `python`):

```bash
mkdir -p logs
CONTAINER=/path/to/image.sif sbatch -p <partition> slurm/job.sbatch windgen.generate --years 2024 --n 4
```

| Option | Description | Default |
|---|---|---|
| `--years` | Source years in `2005–2025` (e.g. `2024`, `2019,2021`, `2005-2018`) | `2024` |
| `--n` | Synthetic years per source year | `4` |
| `--seed` | Random seed | `1` |
| `--out` | Output directory | `samples` |

**Outputs & runtime:**
- Writes one CSV per synthetic year at `<out>/<year>/<year>_s<seed>_<idx:02d>.csv` with columns `time_utc,wind_ms,ghi_wm2`, plus `<out>/manifest.csv` (`file,source_year,seed,sample,passed,blocks_not_passed,tries_per_block`).
- All samples are written—even when a month block misses the calm-hours tolerance after 50 retries—so check the `passed` column in `manifest.csv` before downstream analysis.
- Throughput is ~16 s per synthetic year in large batches (e.g. 168 at once) or ~5–10 min for small runs of 2–4 years. The first run unpacks `weights/data.pkl.gz` (~90 MB on disk).

---

## 4 Limitations

- **Single-site scope & conditioning:** Trained and validated solely for Kassø, Denmark on 2005–2025 monthly climate statistics. It is not a weather forecast model, does not extrapolate to out-of-sample climate regimes or other sites without retraining, and outputs wind speed and GHI rather than electrical power.
- **Unbounded solar peaks:** Clearness `k` has no upper cap in the hourly diffusion stage. While annual GHI totals are exact (`0.0%` error), extreme hourly peaks are overestimated (mean annual max `~2081 W/m²` vs `860 W/m²` real; ~`7.7` hours/year exceed `1.5×` clear-sky when solar elevation > 10° vs `0.05` real). Cap or post-process peak GHI hours before PV peak/inverter studies.
- **Sub-3h smoothness & excess short calm spells:** Wind variability below 3 h is `~22%` lower than real (`~28%` on unseen 2021–2025 years), and short calm spells occur more often (`+17%` for 1–2 h, `+11%` for ≤ 6 h), reflecting the tension between keeping multi-day calms intact (`eL`) and hourly crossings around `4.47 m/s`.
- **Extreme tails & safeguard misses:** Rare multi-day extremes (such as 2020's `122 h` calm spell) can be underrepresented, and `~12%` of synthetic years contain at least one month block that remains outside the calm-hours tolerance after 50 attempts (`passed = False` in `manifest.csv`).
- **Retraining sensitivity & fixed inference flag:** Because only 14 single-site training years are available, retraining `W3–W5` and `AR-A`/`AR-D` with new seeds shifts hourly metrics beyond sampling noise and requires re-evaluation. In addition, `windgen/splits.py` passes constant values marked as present for six unavailable 24-day background features into `W3–W5` during generation; this behavior is retained as-is to reproduce the published benchmarks.

---

## 5 Future Work

- **Multi-site and cross-region generalization:** Extend the generator beyond Kassø to cover multiple regions, unseen target locations, and spatially coherent multi-site synthesis (building on the multi-site pretraining currently used only in `TopM` and `TopJ`).
- **Physically bounded solar peaks:** Enforce clear-sky/physical upper bounds on hourly clearness `k` during diffusion so peak GHI statistics match observations alongside energy totals.
- **High-frequency wind dynamics:** Recover sub-3h wind variability and reduce excess 1–2 h calm spells without degrading multi-day calm persistence.
- **End-to-end site rebuild & evaluation suite:** Add standalone data-preparation scripts for `data.pkl.gz`, `DailyRhythm` (`M`), and `boundary.pt`, together with reproducible evaluation scripts for arbitrary new sites.

---

## 6 Repository, Retraining, and References

### Codebase (`windgen/`)

| File | Role |
|---|---|
| `generate.py` | CLI entry point; runs `Blocks` and writes hourly CSVs + `manifest.csv` |
| `blocks.py` | Month-by-month generation orchestrator, rolling look-ahead, and calm-hours safeguard |
| `splits.py` | `W3–W5`, `K1–K5`, `AR-A` sampling, `eL` masking, and boundary log-weight scoring |
| `month.py` | `TopM` and `TopJ` networks, DCT shape tokens, and `solve_log` |
| `state.py` | Low-block state MLPs (`pc`, `pv`), feasibility masks, and standalone training |
| `inputs.py` | Split Transformer (`SplitNet`), `DailyRhythm` (`M`), token assembly, and boundary weights |
| `hourly.py` | Mean-preserving cubic spline, `HourlyNet` (ConvNeXt + banded RoPE), and diffusion sampler |
| `tokens.py`, `segments.py`, `data.py` | Quantile bins, shared `TokenNet`, segment geometry, and Kassø data loader |
| `train_month.py`, `train_start.py`, `train_wind.py`, `train_hourly.py`, `training.py` | GPU training pipelines and shared utilities |
| `sites.py` | Download and preprocessing for the 52 European pretraining sites in `sites/sites.csv` |

### Weights (`weights/`)

| Component | File | Parameters |
|---|---|---|
| TopM / TopJ | `topm.pt`, `topj.pt` | 173,568 / 170,432 |
| State (`pc`, `pv`) | `state.pt` | ~12k (two 2-layer MLPs) |
| Daily rhythm `M` | `daily_rhythm.pt` | 7,551 |
| Wind splits (`W3–W5`) | `wind.pt` | 3 × 537,376 |
| Solar splits (`K`) | `solar.pt` | 537,280 |
| Amplitude (`AR-A`) | `amplitude.pt` | 537,376 |
| Hourly diffusion (`AR-D`) | `hourly.pt` | 840,194 |
| Boundary factors & metadata | `boundary.pt`, `constants.json`, `month_bins.pt` | Small coefficient/bin tables |

`weights/data.pkl.gz` contains the preprocessed Kassø 2005–2025 series and token bins; `weights/start/` holds initial checkpoints for retraining (unused during generation). Only load `.pt` and `.pkl` files from trusted sources.

### Retraining

Training scripts **overwrite files in `weights/`**—back them up first. Set `WINDGEN_QUICK=1` to run a short smoke test that writes into `weights/quick/`.

| Step | Command | Prerequisite | Output |
|---|---|---|---|
| 1. Download sites | `python -m windgen.sites download` | Internet (~160 MB) | `sites/power/` |
| 2. Prepare sites | `python -m windgen.sites prepare` | Step 1 | `sites/daily/` |
| 3. TopM & TopJ | `python -m windgen.train_month M` then `... J` | Step 2 | `topm.pt`, `topj.pt`, `month_bins.pt` |
| 4. State | `python -m windgen.state` | – | `state.pt` |
| 5. Base networks | `python -m windgen.train_start splits` & `... hourly` | – | `solar.pt`, `start/` |
| 6. W3–W5 | `python -m windgen.train_wind` | Step 5 (`splits`) | `wind.pt` |
| 7. Residual diffusion | `python -m windgen.train_hourly residual` | Step 5 (`hourly`) | `start/residual.pt` |
| 8. AR-A & AR-D | `python -m windgen.train_hourly amplitude` & `... final` | Steps 5 & 7 | `amplitude.pt`, `hourly.pt` |

To retrain only `W3–W5` and the hourly stage, steps 6 and 8 suffice (minutes on one GPU). `data.pkl.gz`, `daily_rhythm.pt`, and `boundary.pt` are shipped prebuilt and cannot be rebuilt from this repository alone; evaluation scripts are not included.

### References & Data

| Building Block | Used In | Reference |
|---|---|---|
| Transformer | `TopM`, `TopJ`, `W3–W5`, `K`, `AR-A` | Vaswani et al. (2017), *Attention Is All You Need*, arXiv:1706.03762 |
| Adaptive LayerNorm (AdaLN) | All Transformers, `AR-D` | Peebles & Xie (2023), *Scalable Diffusion Models with Transformers*, arXiv:2212.09748 |
| ConvNeXt blocks | `AR-D` | Liu et al. (2022), *A ConvNet for the 2020s*, arXiv:2201.03545 |
| Rotary Position Embedding (RoPE) | `AR-D` | Su et al. (2021), *RoFormer*, arXiv:2104.09864 |
| `v`-prediction | `AR-D` | Salimans & Ho (2022), *Progressive Distillation for Fast Sampling of Diffusion Models*, arXiv:2202.00512 |

**Data:** Wind speed (`WS50M`, MERRA-2) and solar irradiance (`ALLSKY_SFC_SW_DWN`, CERES SYN1deg) come from the [NASA Langley Research Center POWER project](https://power.larc.nasa.gov/). Clear-sky irradiance is computed using the Ineichen model in `pvlib`.

---

# 风速 + 太阳辐射逐小时生成器（F-eL + A_r）

[English](#hourly-wind-and-solar-generator-f-el--a_r) | **中文**

这是一个由粗到细的层次化生成模型，用于合成**丹麦 Kassø 站点（55.03°N, 9.28°E）**的逐小时 50 m 风速（`WS50M`）与水平面太阳辐射（`GHI`），基于 NASA POWER 2005–2025 年数据（UTC）。给定任意历史源年的月统计量，模型可以生成任意多条不同的逐小时序列：它们保持与源年一致的月气候特征，同时在静风期、大风过程与天气转折的时间安排上各不相同。

**目录：** [1 模型结构](#1-模型结构) · [2 Kassø 站点表现](#2-kassø-站点表现) · [3 快速开始](#3-快速开始) · [4 局限性](#4-局限性) · [5 未来工作](#5-未来工作) · [6 代码结构、重新训练与参考文献](#6-代码结构重新训练与参考文献)

---

## 1 模型结构

整个生成器总参数量约 **390 万**，通过**五个由粗到细的层级**将月统计量逐步细化到逐小时序列：3 小时及以上尺度由离散 token Transformer（32 × 32 粗细两级分位数分格 + 自适应层归一化条件输入）完成，3 小时到 1 小时则由条件一维扩散模型完成。由于每一步都在已锁定的父级均值内拆分，或通过 `solve_log` 在对数坐标中精确求解尺度参数，月风速均值、日均值离散度与太阳辐射总量在结构上严格守恒。

```text
源年月统计量（日均风速均值/标准差、晴空指数均值/标准差；静风小时数仅作提示）
        │
  1  TopM          月块 → 6 天段                   各 6 天段的风速与晴空指数均值/离散度
  2  TopJ          6 天段 → 日均值                 逐日平均风速（对数坐标精确匹配）
        │
  3  State         每天                            8 个 3 小时块中的低块个数 n_L ∈ [0, 8]（< 4.47 m/s）
        │
  4  W3 / W4 / W5  1 天 → 12 h → 6 h → 3 h         围绕日变化基线 M 对半拆分风速（F + eL + 边界权重）
     K (K1–K5)     6 天 → 3 天/2 天 → 1 天 → … → 3 h 太阳辐射能量逐级分配
        │
  5  三次样条曲线  过 3 小时风速均值（严格保均值）
     AR-A          每 6 小时                       小时残差的均方根幅度 A_r
     AR-D          3 h → 1 h（100 步扩散）         逐小时风速残差与晴空指数偏差
        ▼
逐小时风速 (m/s) 与 GHI (W/m²)  ──►  无缝衔接并继续生成下一个月块
```

### 各阶段拆解

| 阶段 | 代码与权重 | 时间尺度 | 功能与实现细节 |
|---|---|---|---|
| **1. TopM** | `month.py`（`topm.pt`） | 月块 → 6 天 | 将每个月块（前 11 块各 5 个 6 天段，第 12 块 6 个，共 61 段 = 366 天）通过 DCT 形状 token 拆分为 6 天段。先在欧洲 52 个站点（`sites/sites.csv`）预训练，再在 Kassø 微调。 |
| **2. TopJ** | `month.py`（`topj.pt`） | 6 天 → 1 天 | 生成 6 天段内的逐日风速形状，并通过 `solve_log` 精确匹配该段均值与离散度。在 52 个欧洲站点预训练后直接使用（Kassø 微调未带来验证集增益）。 |
| **3. 状态层** | `state.py`（`state.pt`） | 逐日 | 两个小型 MLP（`pc`、`pv`）读取前后 ±3 天日均风速、6 天段统计与季节信息，采样可行的低块个数 `n_L`（3 小时均风 `< 4.47 m/s`），并将当天末块状态传递至次日。 |
| **4. 对半分层** | `splits.py`、`inputs.py`（`wind.pt`、`solar.pt`、`daily_rhythm.pt`、`boundary.pt`） | 1 天 → 12 h → 6 h → 3 h | 对半分 Transformer（`d=96`，4 头，3 层）。风速网络 `W3–W5` 预测相对季节/日变化基线 MLP（`DailyRhythm` `M`）的偏差；`K` 负责 `6 天 → 3 小时` 的太阳能量分配。 |
| **5. 逐小时层** | `splits.py`、`hourly.py`（`amplitude.pt`、`hourly.pt`） | 3 h → 1 h | 先过 3 小时风速均值构造保均值三次样条曲线（`interp_means`）。`AR-A` 预测每 6 小时的残差幅度 `A_r`；`AR-D`（6 层 ConvNeXt + 隔层 ±24 h 带状 RoPE 注意力，`v`-prediction 余弦扩散）联合生成风速残差与晴空指数偏差，并在每一步投影以恢复精确的 3 小时风速均值（`v ≥ 0`）与白天太阳能量。 |

### 核心设计机制

- **`F-eL + A_r` 的含义：**
  - **`F`（仅传频次）：** `W3–W5` 只接收当天低块总数 `n_L / 8`，不指定低块位置，避免在固定边界强行穿越 `4.47 m/s` 造成不自然跳变。
  - **`eL`（全低日保持）：** 当一天满足 `n_L = 8` 且日均风速 `< 4.47 m/s` 时，屏蔽会导致任一子段 `≥ 4.47 m/s` 的候选拆分，防止偶发阵风切断长静风过程。
  - **`A_r`（残差幅度引导）：** 将平滑样条趋势与 6 小时残差幅度 `A_r` 解耦，使小时级爬坡分布更稳定。
- **跨边界连续性（`blocks.py`）：** 每个较粗层级都会跨过月末提前画到更远的位置（`TopM` 提前 2 个月块，`TopJ` 提前 12 天，状态层 9 天，`W3/W4/W5` 分别为 6/5/4 天，`AR-A` 4 天），保证每次拆分都能同时读取左右两侧上下文；`W3–W5` 结合预拟合的边界系数（`boundary.pt`）对候选概率重新加权，使跨边界台阶统计贴近训练年；推进到下一月块时，`AR-D` 在去噪全过程中固定已接受的前缀小时，不存在硬拼接。
- **月静风小时保险机制（`blocks.py`）：** 日均值以下的网络不直接约束月静风小时总数，因此每月块生成后仅核对静风小时总数（单月误差不超过平均月的 `±12%`，年累计误差不超过 `±2%`）。超出容差时连同上一月块末尾 3–8 天（`REDO`）一起重画，保证衔接处重新生成（最多尝试 50 次，保留最接近结果并在 `manifest.csv` 中记录）。

---

## 2 Kassø 站点表现

所有评估均在**丹麦 Kassø（55.03°N, 9.28°E）**上按严格时间划分完成：**2005–2018** 用于训练，**2019–2020** 作为 holdout 选择训练步数，**2021–2025** 作为完全未见过的评估集。结果未做样本筛选或事后修正。

需要区分的是：年均风速、日均值标准差、年静风小时数与年 GHI 总量属于**给定条件**；真正检验生成质量的是静风持续时长、强风持续性、小时级爬坡以及短时波动特征。

### 指标汇总（每个源年 51 条样本）

| 指标 | 全部 21 年（真实 / 生成） | 未见评估年 2021–2025（真实 / 生成） |
|---|---|---|
| **生成质量检验** | | |
| ≥ 48 h 静风次数（次/年） | 1.95 / 1.87 | 1.60 / 1.71 |
| 年最长静风时长 (h) | 66.6 / 65.4 | 64.4 / 63.1 |
| ≥ 48 h 静风占全部静风小时比例 | 0.081 / 0.079 | 0.063 / 0.069 |
| 1–2 h 短静风次数（次/年） | 20.8 / 24.3 | 22.2 / 24.0 |
| ≤ 6 h 静风次数（次/年） | 60.7 / 67.6 | 62.4 / 68.1 |
| 小时风速变化量标准差（对真实） | +1.6% | −0.5% |
| 大步上涨 > 1.585 m/s（次/年） | 69.4 / 68.9 | 72.5 / 66.6 |
| 大步下跌 > 1.585 m/s（次/年） | 38.1 / 39.1 | 43.4 / 36.8 |
| 3–6 h 波动强度（对真实） | +4.0% | −2.3% |
| 3 h 以内波动强度（对真实） | −21.9% | −28.1% |
| ≥ 12 h 强风事件 > 11.78 m/s（次/年） | 25.0 / 25.7 | 23.6 / 25.2 |
| 最长强风持续时长 (h) | 58.2 / 60.2 | 58.4 / 55.7 |
| **给定气候约束** | | |
| 年均风速 (m/s) | 7.627 / 7.627 | 7.566 / 7.568 |
| 日均值标准差 (m/s) | 2.818 / 2.821 | 2.786 / 2.787 |
| 年静风小时数（< 4.47 m/s） | 1448 / 1447 | 1485 / 1483 |
| GHI 年总量（对真实） | 0.0% | 0.0% |

按年份组（含 2019–2020 holdout）的完整指标见 [results/metrics.md](results/metrics.md)，逐年结果见 [results/yearly.csv](results/yearly.csv)。

### 表现要点

- **长静风与小时级爬坡贴近真实：** 无论在全部 21 年还是未见的 2021–2025 评估年，≥ 48 h 长静风频次、年最长静风时长、强风持续性以及小时级大步涨跌的次数与幅度均与 Kassø 观测接近。
- **样本多样性充分（无记忆复制）：** 去除常规季节与日变化循环后，样本与源年的小时相关性（`0.072`）与样本彼此之间的相关性（`0.074`）一致；最相似真实年恰好是源年的比例仅为 `4.8%`（随机水平）；年最长静风的起始日期在样本间平均错开约 70 天。
- **月气候约束稳定：** 年均风速、日均值离散度与年 GHI 总量与源年一致；静风小时保险机制在 `48.1%` 的月块上首次即通过，平均每个月块尝试约 `4.0` 次。

**术语说明：** *静风小时* = 风速 `< 4.47 m/s`；*低块* = 3 小时均风 `< 4.47 m/s`；*大步* = 单小时风速变化 `|Δv| > 1.585 m/s`；*月块* = 一年按 12 块划分，每块 5 个 6 天段（第 12 块为 6 个）；*晴空指数 `k`* = `GHI / 无云 GHI`。

---

## 3 快速开始

需要 Python 3.12+ 与**一张 NVIDIA CUDA GPU**，在仓库根目录运行：

```bash
pip install -r requirements.txt
python -m windgen.generate --years 2024 --n 4 --seed 1
```

在 Slurm 集群上运行（设置 `CONTAINER` 时通过 `singularity` 执行，否则直接调用当前环境的 `python`）：

```bash
mkdir -p logs
CONTAINER=/path/to/image.sif sbatch -p <partition> slurm/job.sbatch windgen.generate --years 2024 --n 4
```

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--years` | 源年，范围 `2005–2025`（如 `2024`、`2019,2021`、`2005-2018`） | `2024` |
| `--n` | 每个源年生成的合成年条数 | `4` |
| `--seed` | 随机种子 | `1` |
| `--out` | 输出目录 | `samples` |

**输出与耗时：**
- 每个合成年输出一个 CSV 文件：`<out>/<year>/<year>_s<seed>_<idx:02d>.csv`，包含列 `time_utc,wind_ms,ghi_wm2`；同时生成 `<out>/manifest.csv`（含 `file,source_year,seed,sample,passed,blocks_not_passed,tries_per_block`）。
- 所有样本都会写出（即便某些月块在 50 次重试后仍未落入容差），下游使用前请检查 `manifest.csv` 的 `passed` 列。
- 大批量（如一次 168 条）时平均每条合成年约 16 秒，小批量（2–4 条）约需 5–10 分钟；首次运行会自动解压 `weights/data.pkl.gz`（约占 90 MB 磁盘）。

---

## 4 局限性

- **单站点与条件适用范围：** 当前权重仅针对丹麦 Kassø 站点训练与验证，基于 2005–2025 历史月统计量生成天气情景，并非天气预报模型，也不会外推历史以外的气候态或直接输出发电功率；迁移到其他站点需要重新训练。
- **太阳辐射峰值无上限：** 逐小时扩散阶段未对晴空指数 `k` 设置上限。年 GHI 总量准确（误差 `0.0%`），但极端小时峰值明显偏高（生成年最大 GHI 均值约 `2081 W/m²`，真实约 `860 W/m²`；太阳高度 > 10° 时超过 `1.5×` 无云值的小时每年约 `7.7` 个，真实为 `0.05` 个）。若用于光伏峰值或逆变器限幅分析，需先对峰值小时做截断或后处理。
- **3 小时以内偏平滑与短静风偏多：** 3 小时以内风速波动平均偏弱约 `22%`（未见评估年约 `28%`），1–2 h 与 ≤ 6 h 短静风分别偏多约 `17%` 与 `11%`。这源于 `4.47 m/s` 阈值附近的固有权衡：保护长静风（`eL`）与抑制小时级短穿越难以同时完全消除。
- **极端长静风与容差未通过率：** 极罕见事件（如 2020 年真实 `122 h` 极端静风）可能被低估；约 `12%` 的合成年至少包含一个月块在 50 次尝试后仍超出静风小时容差（在 `manifest.csv` 中标为 `passed = False`）。
- **重训波动与推理输入标志：** 受限于单站点仅 14 年训练数据，换随机种子重训 `W3–W5` 与 `AR-A`/`AR-D` 会使小时级指标变化超过采样误差，新权重需重新评估。此外，`windgen/splits.py` 在生成时向 `W3–W5` 传入了六个缺失 24 天背景特征的常数值并标为有效；为保证本仓库已发布结果可复现，代码维持原样。

---

## 5 未来工作

- **多站点与跨区域泛化：** 将模型从单一的 Kassø 站点扩展到更多地理区域、未见目标站点以及具有空间一致性的多站点联合生成（进一步延伸目前仅用于 `TopM`/`TopJ` 的多站点预训练框架）。
- **太阳辐射峰值物理约束：** 在逐小时扩散阶段引入基于晴空辐射的物理上界约束，使小时级 GHI 峰值分布与年总量同时准确。
- **高频风速与短静风改进：** 在不削弱多日长静风持续性的前提下，提升 3 小时以内的风速高频波动并减少多余的 1–2 h 短静风。
- **端到端重建与评估工具链：** 补充 `data.pkl.gz`、`DailyRhythm`（`M`）和 `boundary.pt` 的完整构建脚本及标准评估脚本，便于从原始 NASA POWER 数据快速复现与迁移至新站点。

---

## 6 代码结构、重新训练与参考文献

### 代码文件（`windgen/`）

| 文件 | 作用 |
|---|---|
| `generate.py` | 命令行入口：调用 `Blocks` 并写出逐小时 CSV 与 `manifest.csv` |
| `blocks.py` | 逐月块生成调度、跨月提前生成（look-ahead）与静风小时保险检查 |
| `splits.py` | `W3–W5`、`K1–K5`、`AR-A` 采样、`eL` 约束掩码与边界对数权重打分 |
| `month.py` | `TopM`、`TopJ` 网络、DCT 形状 token 与 `solve_log` |
| `state.py` | 低块状态层 MLP（`pc`、`pv`）、可行性掩码及独立训练入口 |
| `inputs.py` | 对半分 Transformer（`SplitNet`）、日变化基线 `DailyRhythm`（`M`）、输入构造与边界权重 |
| `hourly.py` | 保均值三次样条、`HourlyNet`（ConvNeXt + 带状 RoPE）与扩散采样器 |
| `tokens.py`、`segments.py`、`data.py` | 分位数分格、通用 `TokenNet`、时间段定义与 Kassø 数据加载 |
| `train_month.py`、`train_start.py`、`train_wind.py`、`train_hourly.py`、`training.py` | 各阶段 GPU 训练脚本与共享训练工具 |
| `sites.py` | `sites/sites.csv` 中 52 个欧洲预训练站点的数据下载与预处理 |

### 权重文件（`weights/`）

| 模块 | 文件 | 参数量 |
|---|---|---|
| TopM / TopJ | `topm.pt`、`topj.pt` | 173,568 / 170,432 |
| 状态层（`pc`、`pv`） | `state.pt` | 约 1.2 万（两个 2 层 MLP） |
| 日变化基线 `M` | `daily_rhythm.pt` | 7,551 |
| 风速对半分（`W3–W5`） | `wind.pt` | 3 × 537,376 |
| 太阳辐射拆分（`K`） | `solar.pt` | 537,280 |
| 残差幅度（`AR-A`） | `amplitude.pt` | 537,376 |
| 逐小时扩散（`AR-D`） | `hourly.pt` | 840,194 |
| 边界系数与元数据 | `boundary.pt`、`constants.json`、`month_bins.pt` | 少量系数与分格表 |

`weights/data.pkl.gz` 保存预处理后的 Kassø 2005–2025 序列与分格；`weights/start/` 保存训练起点权重（生成时不需要）。`.pt` 和 `.pkl` 文件加载时可能执行代码，请仅使用可信来源。

### 重新训练

训练脚本会**直接覆盖 `weights/` 下的文件**，运行前请先备份。设置 `WINDGEN_QUICK=1` 可只运行少量步数并输出到 `weights/quick/`，用于快速验证环境安装。

| 步骤 | 命令 | 依赖 | 输出 |
|---|---|---|---|
| 1. 下载站点 | `python -m windgen.sites download` | 网络（约 160 MB） | `sites/power/` |
| 2. 预处理站点 | `python -m windgen.sites prepare` | 步骤 1 | `sites/daily/` |
| 3. TopM 与 TopJ | `python -m windgen.train_month M`，再 `... J` | 步骤 2 | `topm.pt`、`topj.pt`、`month_bins.pt` |
| 4. 状态层 | `python -m windgen.state` | – | `state.pt` |
| 5. 基础网络 | `python -m windgen.train_start splits` 与 `... hourly` | – | `solar.pt`、`start/` |
| 6. W3–W5 | `python -m windgen.train_wind` | 步骤 5（`splits`） | `wind.pt` |
| 7. 残差扩散 | `python -m windgen.train_hourly residual` | 步骤 5（`hourly`） | `start/residual.pt` |
| 8. AR-A 与 AR-D | `python -m windgen.train_hourly amplitude` 与 `... final` | 步骤 5、7 | `amplitude.pt`、`hourly.pt` |

若只需重训 `W3–W5` 与逐小时阶段，运行步骤 6 和 8 即可（单卡数分钟至十余分钟）。`data.pkl.gz`、`daily_rhythm.pt` 与 `boundary.pt` 直接随仓库提供，无法仅凭本仓库重建；评估脚本未收录。

### 参考文献与数据来源

| 通用部件 | 使用位置 | 参考文献 |
|---|---|---|
| Transformer | `TopM`、`TopJ`、`W3–W5`、`K`、`AR-A` | Vaswani et al. (2017), *Attention Is All You Need*, arXiv:1706.03762 |
| 自适应层归一化（AdaLN） | 上述全部 Transformer、`AR-D` | Peebles & Xie (2023), *Scalable Diffusion Models with Transformers*, arXiv:2212.09748 |
| ConvNeXt 模块 | `AR-D` | Liu et al. (2022), *A ConvNet for the 2020s*, arXiv:2201.03545 |
| 旋转位置编码（RoPE） | `AR-D` | Su et al. (2021), *RoFormer*, arXiv:2104.09864 |
| `v`-prediction | `AR-D` | Salimans & Ho (2022), *Progressive Distillation for Fast Sampling of Diffusion Models*, arXiv:2202.00512 |

**数据来源：** 风速（`WS50M`，MERRA-2）与太阳辐射（`ALLSKY_SFC_SW_DWN`，CERES SYN1deg）来自 [NASA Langley Research Center POWER 项目](https://power.larc.nasa.gov/)；无云晴空辐射由 `pvlib` 的 Ineichen 模型计算。
