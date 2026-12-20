# Hourly wind and solar generator (F + A_r)

**English** | [中文](#风速--太阳辐射逐小时生成器f--a_r)

Given monthly statistics of one source year, this model generates any number of hourly series that match that year statistically but follow a different course of weather: 50 m wind speed and global horizontal irradiance (GHI). The site is Kassø, Denmark (55.03°N, 9.28°E). The data are NASA POWER 2005–2025, and all times are UTC.

Generation runs **from coarse to fine, level by level**: month → 6 days → 1 day → 12 h → 6 h → 3 h → 1 h. Down to 3 hours, small Transformers draw discrete tokens; a diffusion model then adds the hourly texture. Every level exactly keeps the means set by the level above, so monthly means, standard deviations and solar totals do not drift on the way down.

**Result in one sentence:** hourly variability, large steps and long lulls are all close to the real data and clearly better than the old version; the main weaknesses are about 22% too little variability below 3 h and too many short lulls.

| Mean over 21 source years | Real | **F + A_r** | **F-eL + A_r (recommended)** | Old version S1 |
|---|---|---|---|---|
| Lulls ≥ 48 h (per year) | 1.95 | 1.67 | 1.86 | 1.84 |
| Lulls of 1–2 h (per year) | 20.8 | 23.3 | 24.4 | 51.2 |
| Std of 1 h changes (vs real) | – | +1.6% | +1.7% | +14.1% |
| Large steps up / down (per year) | 69.4 / 38.1 | 67.9 / 39.4 | 69.0 / 39.3 | 117.8 / 88.9 |

F-eL and F use **the same weights**. F-eL only adds one constraint during sampling (see [3.4](#34-w3w4w5-1-day--3-h-column-f)); switch it on with `--col F-eL`.

Contents: [1 Terms](#1-terms) · [2 Quick start](#2-quick-start) · [3 Structure](#3-structure) · [4 Test results](#4-test-results) · [5 Known problems](#5-known-problems) · [6 Weights](#6-weights) · [7 Retraining](#7-retraining) · [8 Code guide](#8-code-guide)

---

## 1 Terms

| Term | Meaning |
|---|---|
| Calm / lull | An hour with wind speed < 4.47 m/s is calm; consecutive calm hours form one lull |
| Low block | A 3-hour block with mean wind < 4.47 m/s |
| n_L | Number of low blocks among the 8 three-hour blocks of a day, 0–8 |
| Large step | A wind speed change of more than 1.585 m/s within 1 hour (3 × the std of real 1 h changes in the training years), counted separately up and down |
| Month block | The year is cut into 12 blocks of five 6-day segments each (the last has six); roughly a month, but not a calendar month |
| Source year | The real year that supplies the monthly statistics |
| k | Clearness: GHI ÷ clear-sky GHI (pvlib Ineichen at the middle of the hour). Clear-sky GHI ≤ 20 W/m² counts as night |
| F | The version in which W3/W4/W5 know only how many low blocks the day has, not where they are |
| F-eL | F plus the "all-low day" sampling constraint |
| A_r | The amplitude of the hourly residual; also the name of the last stage, which is conditioned on it |
| S1 | Old baseline: W3–W5 read the exact positions of the low blocks; the hourly stage is the old A6 + DF3 |
| C24s | Another comparison version, in which the low-block count is also split down to 12 h and 6 h (its weights are not in this repository) |
| R-tail / R-m1 | Two rules for redrawing a month block that fails its check |

Names such as `B15`, `B20` and `B23` in code and result files are experiment round numbers.

## 2 Quick start

You need one NVIDIA GPU (the code assumes `cuda`). Run from the repository root:

```bash
pip install -r requirements.txt
python -m b1.generate --years 2024 --n 4 --seed 1 --col F-eL
```

On a Slurm cluster:

```bash
mkdir -p logs
CONTAINER=/path/to/image.sif sbatch -p <partition> slurm/job.sbatch b1.generate --years 2024 --n 4 --col F-eL
```

| Option | Meaning | Default |
|---|---|---|
| `--years` | Source years, 2005–2025, e.g. `2024`, `2019,2021`, `2005-2018` | 2024 |
| `--n` | Synthetic years per source year | 4 |
| `--seed` | Random seed | 1 |
| `--col` | `F` or `F-eL` | F |
| `--rule` | `rtail` or `rm1` (also checks the within-day standard deviation) | rtail |
| `--out` | Output folder | samples |

The output is `samples/<column>-Ar_<rule>/<year>/*.csv` with the columns `time_utc, wind_ms, ghi_wm2`. A `manifest.csv` records whether all 12 month blocks of each sample passed, which ones did not, and how many attempts each block took. **Samples that did not pass are written too, so check the `passed` column before use.**

- **Time:** about 16 s per synthetic year in large batches (168 at once). Small runs are less efficient: 2–4 samples still take about 5–10 minutes.
- **First run:** unpacks `b1/out/b4prep.pkl.gz` and builds a cache, together about 420 MB on disk.

## 3 Structure

```
Statistics of each month block of the source year:
mean and std of daily wind, mean and std of solar k, calm hours (soft condition)
        │
   TopM │ month → 6 days     mean and std of each 6-day segment (wind and solar)
   TopJ │ 6 days → 1 day     daily mean wind and daily k
        │
  State │ number of low blocks per day, n_L (0–8)
        │
 W3 W4 W5│ 1 day → 12 h → 6 h → 3 h   wind, split in two each time
   K net│ the same splits             shares of solar energy
        │
        ├─ f: smooth mean-preserving curve through the 3 h means
  AR-A  │ residual amplitude A_r (one number per 6 h)
  AR-D  │ diffusion model that draws the hourly residual around f
        ▼
   hourly wind and GHI ──► check the calm hours of this month block; redraw it if it fails
```

### 3.1 Why it is split this way

- **Conservation comes from the coordinates, not from the loss.** Each step only generates how a total is divided, and the total is already fixed by the level above. No auxiliary loss or rescaling afterwards is needed.
- **Each level learns one small problem.** There are only 14 training years for the site, and each network has between 0.17 and 0.84 M parameters.
- **Training uses only cross-entropy (discrete levels) and the diffusion loss (hourly level).** There are no lookup tables and no hand-written weather rules.

### 3.2 TopM and TopJ (month → 6 days → 1 day)

The segment means and standard deviations inside a month block are written in exact log coordinates, `x_j = exp(a + b·w_j)`. The network generates only the standardised shape `w`; `a` and `b` are solved from the given mean and standard deviation, so the result matches the monthly statistics exactly.

- **TopM** first draws how much of the variance lies between segments (RHO), then the shape of the segment means (T1–T4 and the sign S) and the division of the within-segment variance (V1–V5). Solar uses the same tokens with the prefix K.
- **TopJ** expands one 6-day segment into 6 daily means. Its tokens are the DCT coefficients of the shape and a sign.
- **Calm hours** are only a soft condition, dropped with 50% probability during training.

Both networks were first pretrained on 52 other sites (without Kassø) and then fine-tuned on Kassø:

| | Pretraining steps | Fine-tuning | Holdout cross-entropy |
|---|---|---|---|
| TopM | 31000 | learning rate 3e-5, 100 steps | 6.2480 → 6.2423 |
| TopJ | 14500 | step 0 was selected, i.e. fine-tuning did not help | 5.5679 |

### 3.3 State layer (low blocks per day)

Two small MLPs read the daily mean wind of the day and of the 3 days on either side, the season and so on. One gives the distribution of n_L, the other the positions of the low blocks within the day. Physically impossible values of n_L get probability 0 (for example, all 8 blocks low on a day with a high mean).

**F passes only n_L to the next level.** The positions only link the state to the following day; W3–W5 never see them. The old version S1 also passed the exact positions down, which forced the lower levels to cross 4.47 at prescribed places and produced many unrealistic hourly jumps and short lulls. This is the key change from S1 to F.

### 3.4 W3/W4/W5 (1 day → 3 h, column F)

Each step splits a mean into a left and a right half. From the logit of the left share, the diurnal baseline given by a small model M is subtracted, and the result is divided by M's standard deviation. The remaining residual z is put into 32 × 32 two-stage bins (coarse, then fine) and drawn by a Transformer.

- **Inputs of F:** the 4 inputs that used to hold the low-block positions are all replaced by n_L / 8, plus one new zero-initialised n_L / 8 input.
- **Training:** starts from the old weights, cross-entropy only, learning rate 1e-4, at most 6000 steps. Step 500 had the lowest holdout loss and is used (sum of the three levels 20.699 → 20.380).
- **The F-eL constraint:** when all 8 blocks of a day are low (n_L = 8) and the daily mean is < 4.47, both halves of every split must be < 4.47 during sampling. Other days are not constrained, and the weights are unchanged. This stops lulls that should be continuous from being interrupted.
- **Solar:** split in the same way, but by energy share, with the old weights unchanged.

### 3.5 The A_r line (3 h → 1 h)

1. **Smooth baseline f.** Mean-preserving cubic interpolation of the 3 h means; the mean of every 3 h block is unchanged.
2. **Residual r = (v − f) / V3,** where V3 is the 3 h mean. The diffusion model only has to draw the departure from the smooth curve, not the trend itself.
3. **AR-A predicts the amplitude A_r,** the root mean square of r over each 6 h. It has one extra input, A_I (the variation of the baseline itself). Holdout cross-entropy 7.261 → 6.679.
4. **AR-D draws the residual.** ConvNeXt-1D with ±24 h band attention, v-prediction, 100 sampling steps, conditioned on f and A_r; wind and solar are generated together. Holdout loss 0.2737 → 0.0956.
5. **Projection.** Every denoising step projects the result back to "exact 3 h means, wind speed ≥ 0".

Both networks were trained for 1000 steps. AR-A starts from the old A6 network, and AR-D from DR-c (a diffusion model that also draws the residual but still uses the old amplitude).

### 3.6 Checking and redrawing month blocks

Calm hours are only a soft condition, so each month block is checked at the hourly level as soon as it is generated, in order from the first block to the twelfth:

| Rule | What is checked |
|---|---|
| R-tail | Calm error of the block ≤ 12% of (annual calm hours ÷ 12); cumulative error ≤ 2% of the annual calm hours |
| R-m1 | R-tail, plus block and cumulative error of the within-day standard deviation both ≤ 1% |

A block that fails is redrawn from TopM down, together with the fine detail of the last days of the previous block (states 3 days, W3 5, W4 6, W5 and amplitude 7, hourly 8) so that the join looks natural. Each block gets at most 50 attempts. If none passes, the attempt with the smallest error is kept and marked in `manifest.csv`.

## 4 Test results

**How the numbers were made**
- Training 2005–2018, holdout 2019–2020 (used to choose steps and hyperparameters), evaluation 2021–2025 (never used for training or for choosing weights).
- Each synthetic year is compared with its own source year, then averaged over the 21 source years. No samples were picked and nothing was post-processed.
- Annual mean wind, the standard deviation of daily means, total calm hours and total GHI **are given as conditions**. A match there only shows that conservation works, not that the model predicts well. The real tests are the distribution of lull lengths, the hourly changes and the variability energy.
- The comparisons between versions use all 21 years, including the evaluation years.

### 4.1 Main table

± is the sampling error, computed from the spread of the samples within each source year. The rule is R-tail throughout.

| Metric | Real | F + A_r | F-eL + A_r | S1 | C24s + A_r |
|---|---|---|---|---|---|
| Samples per source year | – | 24 | 59 | 32 | 32 |
| Lulls ≥ 48 h (per year) | 1.95 | 1.67 ± 0.05 | **1.86 ± 0.03** | 1.84 ± 0.04 | 1.48 ± 0.04 |
| Longest lull of the year (h) | 66.6 | 63.8 ± 0.8 | **65.2 ± 0.5** | 65.1 ± 0.6 | 62.0 ± 0.7 |
| Lulls of 1–2 h (per year) | 20.8 | **23.3 ± 0.2** | 24.4 ± 0.1 | 51.2 ± 0.3 | 23.4 ± 0.2 |
| Lulls ≤ 6 h (per year) | 60.7 | **65.4 ± 0.3** | 67.8 ± 0.2 | 104.4 ± 0.4 | 66.8 ± 0.3 |
| Std of 1 h changes (vs real) | – | +1.6% ± 0.1 | +1.7% ± 0.1 | +14.1% ± 0.1 | −1.3% ± 0.1 |
| Large steps up / down (per year) | 69.4 / 38.1 | 67.9 / 39.4 | 69.0 / 39.3 | 117.8 / 88.9 | 61.0 / 32.6 |
| Variability energy below 3 h (vs real) | – | −21.4% ± 0.6 | −21.6% ± 0.4 | +13.0% ± 0.7 | −23.3% ± 0.6 |

- **Against S1:** lull counts, large steps and 1 h changes are much closer to real, and long lulls are about the same. Energy below 3 h is the exception: S1 is 13% too high, F + A_r 21% too low.
- **F-eL against F:** 0.19 ± 0.06 more lulls ≥ 48 h per year, closer to real, at the cost of about 1 more 1–2 h lull per year. Hourly variability is unchanged.

### 4.2 Other metrics of F + A_r

Mean of three sampling seeds with 8 samples per source year each.

| Metric | Real | F + A_r |
|---|---|---|
| Annual mean wind speed (m/s) | 7.627 | 7.628 |
| Std of daily means (m/s) | 2.818 | 2.821 |
| Calm hours per year | 1448 | 1446 |
| Within-day std (vs real) | – | +0.9% |
| Variability energy 3–6 h (vs real) | – | +4.4% |
| Skewness of 1 h changes | 0.394 | 0.345 |
| Large steps crossing 4.47, down / up (per year) | 3.52 / 8.80 | 4.86 / 9.34 |
| Strong-wind events ≥ 12 h (> 11.78 m/s, per year) | 25.0 | 25.6 |
| Longest strong wind (h) | 58.2 | 59.2 |
| Annual GHI total (vs real) | – | 0.0% |
| First-pass rate of month blocks / mean attempts | – | 47% / 4.1 |
| Month blocks still failing after 50 attempts (per year) | – | 0.165 |

### 4.3 Robustness

| | Std of 1 h changes | Energy below 3 h |
|---|---|---|
| Training years (14) | +2.6% | −19.1% |
| Other years (7) | −0.4% | −27.6% |

These are for F-eL + A_r. **Years the model has not seen come out somewhat smoother overall;** lulls, strong wind and the number of large steps show no distinguishable difference.

F and A_r retrained with other training seeds, again generated as F-eL + A_r with 8 samples per source year:

| Metric | Weights in this repository | Retrained 1 | Retrained 2 | Sampling error of one column |
|---|---|---|---|---|
| Lulls ≥ 48 h (per year) | 1.89 | 1.76 | 2.32 | ± 0.09 |
| Std of 1 h changes (vs real) | +1.8% | −0.5% | −3.3% | ± 0.2 |
| Energy below 3 h (vs real) | −22.3% | −28.2% | −29.5% | ± 0.9 |

### 4.4 Diversity (F-eL + A_r)

- **The source year is not copied.** The hourly correlation between a sample and its source year (0.072) equals that between samples (0.074). The nearest real year is the source year in 4.8% of cases, which is chance level.
- **Lulls fall at different times.** The start date of the longest lull of the year differs by about 70 days between samples (circular standard deviation).
- Diversity is the same as for S1, so the new structure costs none.

### 4.5 The two redraw rules (F-eL + A_r, 51 samples per source year)

| | R-tail | R-m1 |
|---|---|---|
| Synthetic years with all 12 month blocks passed | 88% | 65% |
| Mean attempts | 4.0 | 10.2 |
| Time per synthetic year | 15.8 s | 27.6 s |
| Within-day std (vs real) | +0.6% | 0.0% |
| Lulls ≥ 48 h (per year) | 1.87 | 1.75 |

The full tables are in [results/](results/) (the reports are in Chinese): [full.md](results/full.md) (report), [tables.md](results/tables.md) (all metrics, split into training, holdout and evaluation years), [div.md](results/div.md) (diversity), [k.md](results/k.md) (solar k), and csv files by year.

## 5 Known problems

1. **Variability below 3 h is about 22% too low,** and about 28% too low in years the model has not seen.
2. **Too many short lulls:** 12–17% too many of 1–2 h, and 8–12% too many of ≤ 6 h.
3. **Sensitive to retraining:** with another training seed, the hourly metrics move by much more than the sampling noise. Newly trained weights must be evaluated again; the numbers above do not carry over.
4. **GHI has no upper limit.** k is not clipped in training, sampling or export. The generated annual maximum GHI averages about 2080 W/m², against about 860 in reality. With the sun above 10°, about 7.7 hours per year exceed 1.5 × clear sky, against about 0.05 in reality; most come from the energy split from 12 h to 3 h. Annual totals are correct. **Treat these hours before any analysis of PV peaks or inverter clipping.**
5. **Years with extreme lulls may be underestimated:** the longest real lull of 2020 lasted 122 h, and no generated sample reached that.
6. **For Kassø only.** Apart from the pretraining of TopM and TopJ, every level has seen only this site.

## 6 Weights

Weights that do the work during generation (all under `b1/out/`):

| Level | File | Parameters |
|---|---|---|
| TopM | `b15/m/M_A_s0.pt` | 173,568 |
| TopJ | `b15/m/J_A_s0.pt` | 170,432 |
| State layer | `b15/m/nb3_s0.pkl` | two small MLPs |
| Diurnal baseline M | `b6_M_v3.pt` | 7,551 |
| **F**: W3, W4, W5 | `b20/m/F.pt` | 3 × 538,354 |
| Solar splits | `b13/m/K_low_K_s0_K.pt` | 538,048 |
| **AR-A** amplitude | `b21/ar/AR-A@1000.pt` | 538,354 |
| **AR-D** diffusion | `b21/ar/AR-D@1000.pt` | 840,194 |

Other files:

- **Starting points for fine-tuning:** `b13/m/K_low_K_s0_{W3,W4,W5,A6}.pt`, `b13/m/K_df_K_s0_all.pt`, `b19/m/DR-c.pt`.
- **Weights and statistics from earlier rounds:** `B3_top_best.pt`, `b6_low_*_best.pt`, `df_best.pt`, `b9_*.pkl` and others. They are read at start-up (normalisation constants, feasible ranges and so on) and must not be deleted.
- **Training logs:** the matching `.json` files, with the loss at every holdout evaluation.
- **Data:** `b4prep.pkl.gz`, the Kassø hourly series 2005–2025 and the segment quantities of every level.

`.pt` and `.pkl` files are Python pickles, and loading one runs the code inside it. Only use files from a source you trust.

## 7 Retraining

The training scripts skip work whose result already exists, so **move the matching `.pt` and `.json` files away before retraining**. Steps in order of dependency:

| Step | Command | Needs |
|---|---|---|
| 1. Site data | `cd b1/multisite-power && python download_power.py candidate-sites.csv power_data` | internet; about 213 MB |
| 2. Site preprocessing | for every site name: `python -m b1.b13_data prep NAME`, then `python -m b1.b15_train data NAME` | step 1 |
| 3. TopM, TopJ | `python -m b1.b15_train top M A 0`, `python -m b1.b15_train top J A 0` | step 2 |
| 4. State layer | `python -m b1.b15_train nb 0` | – |
| 5. Old lower levels (starting point) | `python -m b1.b13_train run K 0 low,df,pv,pc` | – |
| 6. **F** | `python -m b1.b20_w F` | `low` from step 5 |
| 7. DR-c | `python -m b1.b19_dr DR-c` | `df` from step 5 |
| 8. **A_r line** | `python -m b1.b21_ar train` | `low` from step 5, step 7 |

- **Retraining only F and A_r:** steps 6 and 8 are enough, a few minutes to a quarter of an hour on one GPU. For another seed use `python -m b1.b23_train <seed>`, which also generates samples after training.
- **What cannot be rebuilt from this repository:** `b4prep.pkl.gz` was computed from earlier raw arrays that are not included. It already holds every Kassø series needed for training and generation.
- **Evaluation:** `python -m b1.b23_gen F rtail 1 a` generates 21 source years × 8 samples (about 45–50 minutes). The metrics are defined in `b1/b23_met.py`, diversity in `b1/b23_div.py`.

## 8 Code guide

| File | Content |
|---|---|
| `b1/generate.py` | **Entry point**: generates and writes csv files |
| `b1/b23_gen.py` | Assembles the levels into columns (F, F-eL, S1, …); batch generation for evaluation |
| `b1/b15s_gen.py`, `b1/b15r_gen.py` | Generation, checking and redrawing by month block (R-tail); R-m1 is in `b1/b18_gen.py` |
| `b1/b15core.py`, `b1/b15_train.py` | Coordinates, tokens, networks and training of TopM and TopJ |
| `b1/b15_state.py`, `b1/b10_pv2.py` | State layer |
| `b1/b6core.py`, `b1/b6_m.py` | Diurnal baseline M and z tokens |
| `b1/b20_lib.py`, `b1/b20_w.py` | Inputs and training of column F |
| `b1/b22_lib.py` | The F-eL constraint (rule U) |
| `b1/b19_dr.py`, `b1/b21_ar.py` | Smooth baseline, residual diffusion, A_r line |
| `b1/b13_train.py`, `b1/b13_data.py`, `b1/b12_sites.py` | Original training of the lower levels, multi-site data |
| `b1/multisite-power/` | Site list and NASA POWER download script |

The other modules in `b1/` are experiment code from earlier rounds. They are kept because the files above import functions from them.

## Data source

Wind speed (WS50M, MERRA-2) and solar irradiance (ALLSKY_SFC_SW_DWN, CERES SYN1deg) come from the [POWER project](https://power.larc.nasa.gov/) of the NASA Langley Research Center. Clear-sky irradiance is computed with pvlib's Ineichen model.

---

# 风速 + 太阳辐射逐小时生成器（F + A_r）

[English](#hourly-wind-and-solar-generator-f--a_r) | **中文**

给定一个源年每个月的统计量，生成任意多条"统计上像这一年、但天气过程不同"的逐小时序列：50 m 风速和水平面太阳辐射 GHI。站点是丹麦 Kassø（55.03°N, 9.28°E），数据为 NASA POWER 2005–2025，时间全部为 UTC。

做法是**从粗到细逐层生成**：月 → 6 天 → 1 天 → 12 h → 6 h → 3 h → 1 h。3 小时及以上由小型 Transformer 抽离散 token，最后的小时纹理由扩散模型补上。每一层都严格保持上一层给定的均值，所以月均值、标准差、太阳辐射总量不会在往下走的过程中漂移。

**一句话结果：** 小时级起伏、大步涨跌和长静风都接近真实，明显好于旧版；主要不足是 3 h 以内的波动弱约 22%，以及短静风偏多。

| 21 个源年平均 | 真实 | **F + A_r** | **F-eL + A_r（推荐）** | 旧版 S1 |
|---|---|---|---|---|
| ≥ 48 h 静风（次/年） | 1.95 | 1.67 | 1.86 | 1.84 |
| 1–2 h 静风（次/年） | 20.8 | 23.3 | 24.4 | 51.2 |
| 1 h 变化量标准差（对真实） | – | +1.6% | +1.7% | +14.1% |
| 大步上涨 / 下跌（次/年） | 69.4 / 38.1 | 67.9 / 39.4 | 69.0 / 39.3 | 117.8 / 88.9 |

F-eL 和 F **用同一套权重**，只在采样时多一条约束（见 [3.4](#34-w3w4w51-天--3-h列-f)），用 `--col F-eL` 打开。

目录：[1 术语](#1-术语) · [2 快速开始](#2-快速开始) · [3 结构](#3-结构) · [4 测试结果](#4-测试结果) · [5 已知问题](#5-已知问题) · [6 权重清单](#6-权重清单) · [7 重新训练](#7-重新训练) · [8 代码导航](#8-代码导航)

---

## 1 术语

| 词 | 意思 |
|---|---|
| 静风（calm / lull） | 风速 < 4.47 m/s 的小时；连续的静风小时组成一次 lull |
| 低块 | 均值 < 4.47 m/s 的 3 小时块 |
| n_L | 一天 8 个 3 小时块里低块的个数，0–8 |
| 大步 | 1 小时内风速变化超过 1.585 m/s（训练年真实 1 h 变化量标准差的 3 倍），分上涨和下跌 |
| 月块 | 一年分成 12 块，每块 5 个 6 天段，最后一块 6 个；近似一个月，但不等于日历月 |
| 源年 | 提供月统计量的真实年份 |
| k | 晴空指数，GHI ÷ 晴空 GHI（pvlib Ineichen，取小时中点）。晴空 GHI ≤ 20 W/m² 算夜间 |
| F | W3/W4/W5 只知道"当天有几个低块"，不知道具体位置的版本 |
| F-eL | F 加"全低日"采样约束 |
| A_r | 小时残差的幅度，也指用它作条件的最后一级 |
| S1 | 旧版基线：W3–W5 直接读低块的具体位置，小时级用旧的 A6 + DF3 |
| C24s | 另一种对照：低块数也逐级二分到 12 h 和 6 h（本仓库不含它的权重） |
| R-tail / R-m1 | 月块不合格时重抽的两种规则 |

代码和结果文件里的 `B15`、`B20`、`B23` 等是实验轮次编号。

## 2 快速开始

需要一张 NVIDIA GPU（代码写死 `cuda`），从仓库根目录运行：

```bash
pip install -r requirements.txt
python -m b1.generate --years 2024 --n 4 --seed 1 --col F-eL
```

在 Slurm 集群上：

```bash
mkdir -p logs
CONTAINER=/path/to/image.sif sbatch -p <partition> slurm/job.sbatch b1.generate --years 2024 --n 4 --col F-eL
```

| 参数 | 含义 | 默认 |
|---|---|---|
| `--years` | 源年，2005–2025，如 `2024`、`2019,2021`、`2005-2018` | 2024 |
| `--n` | 每个源年生成几条 | 4 |
| `--seed` | 随机种子 | 1 |
| `--col` | `F` 或 `F-eL` | F |
| `--rule` | `rtail` 或 `rm1`（多检查日内标准差） | rtail |
| `--out` | 输出目录 | samples |

输出是 `samples/<列>-Ar_<规则>/<年>/*.csv`，列为 `time_utc, wind_ms, ghi_wm2`；另有 `manifest.csv`，写明每条的 12 个月块是否全部合格、哪些没过、每块试了几次。**没过的样本也会写出，使用前请看 `passed` 列。**

- **耗时：** 大批量时每个合成年约 16 s（一次 168 条）。条数少时平摊不开，2–4 条也要约 5–10 分钟。
- **第一次运行：** 会自动解压 `b1/out/b4prep.pkl.gz` 并生成一个缓存，共占约 420 MB 磁盘。

## 3 结构

```
源年每个月块的统计量：风日均值的均值和标准差、太阳 k 的均值和标准差、静风小时数（软条件）
        │
   TopM │ 月 → 6 天        每个 6 天段的均值、标准差（风和太阳）
   TopJ │ 6 天 → 1 天      每天的日均风速和日 k
        │
  状态层 │ 每天有几个低块 n_L（0–8）
        │
 W3 W4 W5│ 1 天 → 12 h → 6 h → 3 h   风，每次一分为二
   K 网络│ 同样的二分                 太阳能量份额
        │
        ├─ f：过 3 h 均值的保均值平滑曲线
  AR-A  │ 残差幅度 A_r（每 6 h 一个数）
  AR-D  │ 扩散模型，画出围绕 f 的小时残差
        ▼
   逐小时风速、GHI ──► 检查这个月块的静风小时数；不合格就重抽这一块
```

### 3.1 为什么这样拆

- **守恒靠坐标，不靠损失函数。** 每一步只生成"怎么分"，总量已经由上一层定死，所以不需要辅助损失，也不做事后缩放。
- **每层只学一个小问题。** 单站点训练数据只有 14 年，每个网络在 0.17–0.84 M 参数之间。
- **训练只用交叉熵（离散层）和扩散损失（小时层）。** 没有查找表，也没有手写的天气规则。

### 3.2 TopM、TopJ（月 → 6 天 → 1 天）

月块内各段的均值和标准差写成精确的对数坐标 `x_j = exp(a + b·w_j)`：网络只生成标准化的形状 `w`，`a`、`b` 由给定的均值和标准差解出，因此生成结果严格满足月统计量。

- **TopM** 先抽"方差里有多少来自段间差别"（RHO），再抽段均值的形状（T1–T4、符号 S）和段内方差的分配（V1–V5）。太阳用同样的 token，前缀 K。
- **TopJ** 把一个 6 天段展开成 6 个日均值，token 是形状的 DCT 系数和符号。
- **静风小时数**只作为软条件输入，训练时有 50% 概率丢掉。

这两个网络先在 52 个其他站点上预训练（不含 Kassø），再在 Kassø 上微调：

| | 预训练步数 | 微调 | holdout 交叉熵 |
|---|---|---|---|
| TopM | 31000 | 学习率 3e-5，100 步 | 6.2480 → 6.2423 |
| TopJ | 14500 | 选中第 0 步，即微调没有带来改善 | 5.5679 |

### 3.3 状态层（每天几个低块）

两个小 MLP，输入当天和前后各 3 天的日均风速、季节等：一个给出 n_L 的分布，另一个给出低块在一天内的位置。物理上不可能的 n_L 概率为 0（例如日均值很高却 8 块全低）。

**F 只把 n_L 交给下一层。** 位置只用来把状态连到第二天，不告诉 W3–W5。旧版 S1 把具体位置也交下去，下层被迫在指定位置穿越 4.47，造成大量不真实的小时跳变和短静风。这是 F 相对 S1 的核心改动。

### 3.4 W3/W4/W5（1 天 → 3 h，列 F）

每次把一段均值分成左右两半。左半占比的 logit 先减去一个小模型 M 给出的日变化基准，再除以它的标准差，剩下的残差 z 分成 32 × 32 的粗细两级 bin，由 Transformer 抽取。

- **F 的输入：** 原来放低块位置的 4 个输入位全部换成 n_L / 8，另加一个零初始化的 n_L / 8 输入。
- **训练：** 从旧版权重出发，只用交叉熵，学习率 1e-4，最多 6000 步，取 holdout 最低的第 500 步（三层合计 20.699 → 20.380）。
- **F-eL 的约束：** 当一天 8 块全低（n_L = 8）且日均值 < 4.47 时，采样中每次二分的两半都必须 < 4.47。其他天不加约束。权重不变。它让本该连续的静风不被中途打断。
- **太阳：** 同样二分，分的是能量份额，用旧版权重，没有改动。

### 3.5 A_r 线（3 h → 1 h）

1. **平滑基线 f。** 对 3 h 均值做保均值三次插值，每个 3 h 块的均值不变。
2. **残差 r = (v − f) / V3。** V3 是 3 h 均值。扩散模型只需画偏离平滑曲线的部分，不用再画趋势本身。
3. **AR-A 预测幅度 A_r，** 即每 6 h 内 r 的均方根。它多读一个输入 A_I（基线自身的起伏），holdout 交叉熵 7.261 → 6.679。
4. **AR-D 画残差。** ConvNeXt-1D 加 ±24 h 的带状注意力，v-prediction，100 步采样，以 f 和 A_r 为条件；风和太阳一起生成。holdout 损失 0.2737 → 0.0956。
5. **投影。** 去噪的每一步都把结果投影回"3 h 均值精确、风速 ≥ 0"。

两个网络都训练 1000 步，分别从旧版的 A6 网络和 DR-c（同样画残差、但仍用旧幅度的扩散模型）出发。

### 3.6 月块检查和重抽

静风小时数只是软条件，所以每生成完一个月块就在小时级核对一次，从第 1 块做到第 12 块：

| 规则 | 检查内容 |
|---|---|
| R-tail | 单块静风误差 ≤ 全年静风 ÷ 12 的 12%；累计误差 ≤ 全年的 2% |
| R-m1 | 在 R-tail 之上，日内标准差的单块和累计误差都 ≤ 1% |

不合格就从 TopM 起重抽这一块，同时重画上一块末尾几天的细节（状态 3 天、W3 5 天、W4 6 天、W5 和幅度 7 天、小时 8 天），让接缝自然。每块最多 50 次；全都不合格时保留误差最小的一次，并在 `manifest.csv` 标出。

## 4 测试结果

**口径**
- 训练 2005–2018，holdout 2019–2020（选步数和超参数），评估 2021–2025（不参与训练和选权重）。
- 每条合成年都和自己的源年比，再对 21 个源年平均。没有挑样本，没有后处理。
- 年均风速、日均值标准差、静风总小时数、GHI 总量**是给定的条件**，对得上只说明守恒正确，不代表预测能力。真正的检验是静风的长短分布、小时变化和波动能量。
- 各结构之间的比较用了全部 21 年，包括评估年。

### 4.1 主表

± 是采样误差，由同一源年内各样本的离散程度算出。规则均为 R-tail。

| 指标 | 真实 | F + A_r | F-eL + A_r | S1 | C24s + A_r |
|---|---|---|---|---|---|
| 每个源年的样本数 | – | 24 | 59 | 32 | 32 |
| ≥ 48 h 静风（次/年） | 1.95 | 1.67 ± 0.05 | **1.86 ± 0.03** | 1.84 ± 0.04 | 1.48 ± 0.04 |
| 年最长静风 (h) | 66.6 | 63.8 ± 0.8 | **65.2 ± 0.5** | 65.1 ± 0.6 | 62.0 ± 0.7 |
| 1–2 h 静风（次/年） | 20.8 | **23.3 ± 0.2** | 24.4 ± 0.1 | 51.2 ± 0.3 | 23.4 ± 0.2 |
| ≤ 6 h 静风（次/年） | 60.7 | **65.4 ± 0.3** | 67.8 ± 0.2 | 104.4 ± 0.4 | 66.8 ± 0.3 |
| 1 h 变化量标准差（对真实） | – | +1.6% ± 0.1 | +1.7% ± 0.1 | +14.1% ± 0.1 | −1.3% ± 0.1 |
| 大步上涨 / 下跌（次/年） | 69.4 / 38.1 | 67.9 / 39.4 | 69.0 / 39.3 | 117.8 / 88.9 | 61.0 / 32.6 |
| < 3 h 波动能量（对真实） | – | −21.4% ± 0.6 | −21.6% ± 0.4 | +13.0% ± 0.7 | −23.3% ± 0.6 |

- **对 S1：** 静风次数、大步和 1 h 变化量都更接近真实，长静风持平。3 h 以内的能量是例外：S1 偏高 13%，F + A_r 偏低 21%。
- **F-eL 对 F：** ≥ 48 h 静风每年多 0.19 ± 0.06 次，更接近真实；代价是 1–2 h 静风每年多约 1 次。小时级起伏不变。

### 4.2 F + A_r 的其他指标

三个采样种子的平均，每个种子每年 8 条。

| 指标 | 真实 | F + A_r |
|---|---|---|
| 年平均风速 (m/s) | 7.627 | 7.628 |
| 日均值的标准差 (m/s) | 2.818 | 2.821 |
| 年静风小时数 | 1448 | 1446 |
| 日内标准差（对真实） | – | +0.9% |
| 3–6 h 波动能量（对真实） | – | +4.4% |
| 1 h 变化量的偏度 | 0.394 | 0.345 |
| 穿越 4.47 的大步，跌 / 涨（次/年） | 3.52 / 8.80 | 4.86 / 9.34 |
| ≥ 12 h 强风事件（> 11.78 m/s，次/年） | 25.0 | 25.6 |
| 最长强风 (h) | 58.2 | 59.2 |
| GHI 年总量（对真实） | – | 0.0% |
| 月块首次通过率 / 平均尝试次数 | – | 47% / 4.1 |
| 50 次仍未通过的月块（个/年） | – | 0.165 |

### 4.3 稳不稳

| | 1 h 变化量标准差 | < 3 h 能量 |
|---|---|---|
| 训练年（14 年） | +2.6% | −19.1% |
| 非训练年（7 年） | −0.4% | −27.6% |

以上为 F-eL + A_r。**没见过的年份整体更平一些；** 静风、强风和大步次数没有可分辨的差别。

换训练种子重训 F 和 A_r，同样以 F-eL + A_r 生成，每年 8 条：

| 指标 | 本仓库权重 | 重训 1 | 重训 2 | 一列的采样误差 |
|---|---|---|---|---|
| ≥ 48 h 静风（次/年） | 1.89 | 1.76 | 2.32 | ± 0.09 |
| 1 h 变化量标准差（对真实） | +1.8% | −0.5% | −3.3% | ± 0.2 |
| < 3 h 能量（对真实） | −22.3% | −28.2% | −29.5% | ± 0.9 |

### 4.4 多样性（F-eL + A_r）

- **没有复制源年。** 样本和源年的小时相关（0.072）与样本之间的相关（0.074）相同；最近的真实年恰好是源年的比例是 4.8%，等于随机水平。
- **静风位置各不相同。** 年最长静风的起始日在样本间相差约 70 天（圆周标准差）。
- 多样性和 S1 相同，新结构没有带来损失。

### 4.5 两种重抽规则（F-eL + A_r，每年 51 条）

| | R-tail | R-m1 |
|---|---|---|
| 12 个月块全部合格的合成年 | 88% | 65% |
| 平均尝试次数 | 4.0 | 10.2 |
| 每个合成年耗时 | 15.8 s | 27.6 s |
| 日内标准差（对真实） | +0.6% | 0.0% |
| ≥ 48 h 静风（次/年） | 1.87 | 1.75 |

完整表格在 [results/](results/)：[full.md](results/full.md)（报告）、[tables.md](results/tables.md)（分训练/holdout/评估年的全部指标）、[div.md](results/div.md)（多样性）、[k.md](results/k.md)（太阳 k），以及逐年的 csv。

## 5 已知问题

1. **3 h 以内的波动弱约 22%，** 没见过的年份弱约 28%。
2. **短静风偏多：** 1–2 h 的多 12–17%，≤ 6 h 的多 8–12%。
3. **对重训敏感：** 换训练种子后小时级指标的移动远大于采样噪声。新训练的权重要重新评估，不能直接套用上面的数字。
4. **GHI 没有上限。** k 在训练、采样、导出中都没有截断，生成的年最大 GHI 平均约 2080 W/m²，真实约 860。太阳高度 10° 以上时，超过晴空 1.5 倍的小时每年约 7.7 个，真实约 0.05 个；主要来自 12 h → 3 h 的能量分配。年总量正确。**用于光伏峰值或逆变器限幅分析前，需要先处理这些小时。**
5. **极端长静风的年份可能低估：** 2020 年真实最长 122 h，生成的样本都没有达到。
6. **只适用于 Kassø。** 除 TopM/TopJ 的预训练外，其余各层只见过这个站点。

## 6 权重清单

生成时真正起作用的权重（都在 `b1/out/` 下）：

| 层 | 文件 | 参数量 |
|---|---|---|
| TopM | `b15/m/M_A_s0.pt` | 173,568 |
| TopJ | `b15/m/J_A_s0.pt` | 170,432 |
| 状态层 | `b15/m/nb3_s0.pkl` | 两个小 MLP |
| 日变化基准 M | `b6_M_v3.pt` | 7,551 |
| **F**：W3、W4、W5 | `b20/m/F.pt` | 3 × 538,354 |
| 太阳二分 | `b13/m/K_low_K_s0_K.pt` | 538,048 |
| **AR-A** 幅度 | `b21/ar/AR-A@1000.pt` | 538,354 |
| **AR-D** 扩散 | `b21/ar/AR-D@1000.pt` | 840,194 |

其余文件：

- **微调起点：** `b13/m/K_low_K_s0_{W3,W4,W5,A6}.pt`、`b13/m/K_df_K_s0_all.pt`、`b19/m/DR-c.pt`。
- **早期轮次的权重和统计：** `B3_top_best.pt`、`b6_low_*_best.pt`、`df_best.pt`、`b9_*.pkl` 等。初始化时会被读取（归一化常数、可行域等），不能删。
- **训练记录：** 同名 `.json`，含每次 holdout 评估的损失。
- **数据：** `b4prep.pkl.gz`，Kassø 2005–2025 的小时序列和各层的分段量。

`.pt` 和 `.pkl` 是 Python pickle，加载时会执行其中的代码，请只使用可信来源的文件。

## 7 重新训练

训练脚本发现已有结果会直接跳过，所以**重训前先把对应的 `.pt` 和 `.json` 移走**。下表按依赖顺序排列：

| 步骤 | 命令 | 需要 |
|---|---|---|
| 1. 站点数据 | `cd b1/multisite-power && python download_power.py candidate-sites.csv power_data` | 网络；约 213 MB |
| 2. 站点预处理 | 对每个站点名：`python -m b1.b13_data prep 名称`，再 `python -m b1.b15_train data 名称` | 步骤 1 |
| 3. TopM、TopJ | `python -m b1.b15_train top M A 0`、`python -m b1.b15_train top J A 0` | 步骤 2 |
| 4. 状态层 | `python -m b1.b15_train nb 0` | – |
| 5. 旧版下层（起点） | `python -m b1.b13_train run K 0 low,df,pv,pc` | – |
| 6. **F** | `python -m b1.b20_w F` | 步骤 5 的 low |
| 7. DR-c | `python -m b1.b19_dr DR-c` | 步骤 5 的 df |
| 8. **A_r 线** | `python -m b1.b21_ar train` | 步骤 5 的 low、步骤 7 |

- **只重训 F 和 A_r：** 只需步骤 6 和 8，单卡几分钟到十几分钟。换种子可用 `python -m b1.b23_train <种子>`，它训练完会接着生成。
- **不能从本仓库重建的部分：** `b4prep.pkl.gz` 由更早的原始数组算出，那些数组不在仓库里。它已包含训练和生成所需的全部 Kassø 序列。
- **评估：** `python -m b1.b23_gen F rtail 1 a` 生成 21 个源年 × 8 条（约 45–50 分钟），指标定义在 `b1/b23_met.py`，多样性在 `b1/b23_div.py`。

## 8 代码导航

| 文件 | 内容 |
|---|---|
| `b1/generate.py` | **入口**：生成并写 csv |
| `b1/b23_gen.py` | 把各层组装成列（F、F-eL、S1……）；评估用的批量生成 |
| `b1/b15s_gen.py`、`b1/b15r_gen.py` | 逐月块生成、检查、重抽（R-tail）；R-m1 在 `b1/b18_gen.py` |
| `b1/b15core.py`、`b1/b15_train.py` | TopM、TopJ 的坐标、token、网络和训练 |
| `b1/b15_state.py`、`b1/b10_pv2.py` | 状态层 |
| `b1/b6core.py`、`b1/b6_m.py` | 日变化基准 M 和 z token |
| `b1/b20_lib.py`、`b1/b20_w.py` | 列 F 的输入和训练 |
| `b1/b22_lib.py` | F-eL 的约束（规则 U） |
| `b1/b19_dr.py`、`b1/b21_ar.py` | 平滑基线、残差扩散、A_r 线 |
| `b1/b13_train.py`、`b1/b13_data.py`、`b1/b12_sites.py` | 下层原始训练、多站点数据 |
| `b1/multisite-power/` | 站点清单、NASA POWER 下载脚本 |

`b1/` 里其他模块是前几轮的实验代码，上面这些文件会导入其中的函数，所以一并保留。

## 数据来源

风速（WS50M，MERRA-2）和太阳辐射（ALLSKY_SFC_SW_DWN，CERES SYN1deg）来自 NASA Langley Research Center 的 [POWER 项目](https://power.larc.nasa.gov/)。晴空辐射由 pvlib 的 Ineichen 模型计算。
