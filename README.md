# Hourly wind and solar generator (F-eL + A_r)

**English** | [中文](#风速--太阳辐射逐小时生成器f-el--a_r)

Give the model the monthly statistics of one real year, and it writes as many different hourly years as you like. Each one has the same monthly climate as the real year, but a different course of weather. It produces wind speed at 50 m and solar irradiance (GHI) for one site: Kassø, Denmark (55.03°N, 9.28°E). It was built on NASA POWER data for 2005–2025; all times are UTC.

**Result in one sentence:** long calm spells, large hourly jumps and the size of hourly changes are close to the real data; the main weaknesses are about 22% too little variability below 3 hours and about 17% too many calm spells of 1–2 hours.

| Mean over 21 years | Real | Generated |
|---|---|---|
| Calm spells ≥ 48 h (per year) | 1.95 | 1.86 |
| Longest calm spell of the year (h) | 66.6 | 65.2 |
| Calm spells of 1–2 h (per year) | 20.8 | 24.4 |
| Large hourly jumps, up / down (per year) | 69.4 / 38.1 | 69.0 / 39.3 |
| Standard deviation of hourly changes (vs real) | – | +1.7% |
| Variability below 3 h (vs real) | – | −21.6% |

Contents: [1 What it does](#1-what-it-does) · [2 Quick start](#2-quick-start) · [3 How it works](#3-how-it-works) · [4 Test results](#4-test-results) · [5 Limits and trade-offs](#5-limits-and-trade-offs) · [6 References](#6-references) · [7 Files and retraining](#7-files-and-retraining)

---

## 1 What it does

**Why it exists.** For wind and solar planning, one historical year is one possible course of events. Storage size, backup needs and the worst calm spell depend on the order of the hours, not only on the averages. This model supplies many plausible orders for the same climate.

| Function | Details |
|---|---|
| Generate synthetic years | Hourly wind speed and GHI together, any number per source year |
| Choose the climate | Any real year from 2005 to 2025 can be the source year |
| Keep the monthly climate | Mean and spread of daily wind and the solar total follow the source year; calm hours stay within a tolerance |
| Vary the weather | Calm spells, storms and fronts fall at different times in every sample |
| Repeat a run | Fixed random seed |
| Report quality | `manifest.csv` marks every month whose calm hours stayed outside the tolerance |
| Retrain | Training code for all large networks is included |

**What it does not do.** It does not forecast. It does not invent climates beyond the source years, such as a year windier than any from 2005 to 2025. It does not work for another site without retraining. It outputs wind speed and irradiance, not power.

**Words used below**

| Word | Meaning |
|---|---|
| Calm hour / calm spell | An hour with wind < 4.47 m/s / consecutive calm hours |
| Low block | A 3-hour block whose mean wind is < 4.47 m/s |
| Large jump | A change of more than 1.585 m/s within one hour |
| Month block | The year is cut into 12 blocks of five 6-day segments (the last has six). Roughly a month, not a calendar month |
| Source year | The real year that supplies the monthly statistics |
| Clearness k | GHI divided by the GHI of a cloudless sky |

## 2 Quick start

You need one NVIDIA GPU. Run from the repository root:

```bash
pip install -r requirements.txt
python -m b1.generate --years 2024 --n 4 --seed 1
```

On a Slurm cluster:

```bash
mkdir -p logs
CONTAINER=/path/to/image.sif sbatch -p <partition> slurm/job.sbatch b1.generate --years 2024 --n 4
```

| Option | Meaning | Default |
|---|---|---|
| `--years` | Source years, 2005–2025, e.g. `2024`, `2019,2021`, `2005-2018` | 2024 |
| `--n` | Synthetic years per source year | 4 |
| `--seed` | Random seed | 1 |
| `--out` | Output folder | samples |

The output is one file per synthetic year, `samples/<year>/<year>_s<seed>_<number>.csv`, with the columns `time_utc, wind_ms, ghi_wm2`, plus `samples/manifest.csv`. **All samples are written, including those with a month outside the tolerance. Check the `passed` column before use**, and read the note on GHI peaks in [5.2](#52-known-problems).

- **Time:** about 16 s per synthetic year in large batches (168 at once). Two to four samples take about 5–10 minutes.
- **First run:** unpacks the data and builds a cache, about 420 MB on disk.

## 3 How it works

### 3.1 The idea: from coarse to fine

The model works like a painter who starts with a rough sketch. It first decides how the month is divided into 6-day segments, then into days, then half days, and so on down to single hours.

Each step answers one small question: *this stretch has a mean of 8 m/s; how is it shared between its first and second half?* The total is already fixed, so the two halves always add up to it. This is why monthly totals cannot drift, and why no correction is needed afterwards.

Two kinds of neural network do the work:

- **Small Transformers**, the type of network behind language models, for everything down to 3 hours. The possible answers are sorted into numbered bins. The network gives a probability to every bin, and one is drawn at random. Such a drawn bin is called a **token**. The random draw is what makes every sample different.
- **A diffusion model**, the type of network behind image generators, for the last step to single hours. It starts from random noise and turns it step by step into a realistic hourly pattern.

### 3.2 The structure

```
 Monthly statistics of the source year
 (mean and spread of daily wind, mean and spread of clearness; calm hours as a hint)
        │
 1  TopM      month  → 6 days     mean and spread of every 6-day segment
 2  TopJ      6 days → 1 day      daily mean wind and clearness
        │
 3  State     per day             how many of the 8 three-hour blocks are low (0–8)
        │
 4  W3 W4 W5  1 day → 12 h → 6 h → 3 h    wind, halved three times
    K         the same steps              solar energy, shared out in the same way
        │
 5  Smooth line through the 3-hour means
    AR-A      per 6 h             how strongly the hours scatter around this line (A_r)
    AR-D      3 h → 1 h           the hourly scatter itself
        ▼
 Hourly wind and GHI  ──►  go on with the next month from what is already drawn
                           (safeguard on the month's calm hours, see 3.5)
```

The name says what is special: in step 4 the wind networks only know **how many** low blocks the day has (F), days that are low all day are kept low all day (eL), and step 5 is guided by the amplitude A_r.

### 3.3 Step by step

**Step 1 and 2: the shape of the month (TopM, TopJ).** The networks generate only the *shape*: which segments and days are windier than others. Level and spread are then calculated, not guessed, so that they match the given monthly values exactly. Calm hours are an extra hint that the networks may use; half of the training was done without it. Both networks learned from 52 other sites in Europe. TopM was then adjusted to Kassø; for TopJ this adjustment brought no gain, so it is used as it was.

**Step 3: how many low blocks (State).** Two very small networks look at the mean wind of the day and of the three days before and after. They draw how many of the 8 three-hour blocks are low. Impossible counts are excluded; a day with a high mean cannot be low all day. The day's last state is passed on to the next day.

**Step 4: from the day to 3 hours (W3, W4, W5, K).** Each network halves a stretch. A small helper model M first supplies the usual daily rhythm of the season, so that the network only has to draw the departure from it.

- *Only the number of low blocks is passed on, not their position.* If the exact positions were prescribed, the wind would be forced across 4.47 m/s at fixed places, which creates unnatural jumps.
- *All-low days stay low.* If all 8 blocks are low and the daily mean is below 4.47 m/s, choices that would put one half above 4.47 m/s cannot be drawn. Otherwise one accidental gust would cut a long calm spell in two.
- *Solar energy* is shared out in the same steps by the network K.

**Step 5: the single hours (AR-A, AR-D).** A smooth curve is drawn through the 3-hour means without changing any of them. The network AR-A predicts how strongly the hours scatter around it (A_r, one number per 6 hours). The diffusion model AR-D draws this scatter for wind, together with the hourly clearness. At every step of the diffusion, the 3-hour means are restored and negative wind is removed.

### 3.4 Continuity: looking back, across and ahead

The question at every step is "given what is already there, how does the weather go on?", not "does the finished piece fit?". Four things make the series continuous:

1. **Every token sees both sides.** When W3, W4 or W5 halves a stretch, it reads the stretch itself, the one before and **the one after** it, the four values already drawn on the left, and the neighbours at all coarser levels. It draws a likely continuation of the left side that also leads towards the right side.
2. **Looking ahead.** Every level is drawn further into the future than the next finer one, across the end of the month. No level ever faces an empty future:

   | Level | Already drawn ahead |
   |---|---|
   | TopM (6-day segments) | 2 months |
   | TopJ (daily means) | 12 days |
   | State (low blocks) | 9 days |
   | W3 / W4 / W5 | 6 / 5 / 4 days |
   | Amplitude A_r | 4 days |
   | Single hours | 0 days; the diffusion model sees the 3-hour values 4 days ahead |

3. **The next month goes on from there.** It continues the part already drawn. The diffusion model keeps the hours already accepted fixed while it draws the new ones. Nothing is cut or glued at the end of a month.
4. **Looking across a boundary.** The stretches to the left and right of a boundary are halved at different times. For W3–W5, the probability of each candidate is therefore multiplied by a factor between 1/20 and 20, which depends on the steps it would create towards its neighbours. These factors were fitted once, so that the steps are as large and as frequent as in the training years.

### 3.5 The calm-hours check is only a safeguard

The continuity above does not depend on a test at the end. The check has one narrow purpose: the networks below the daily mean do not aim at a monthly number of calm hours, so this total scatters.

Each finished month is compared with the source year. Its calm hours may be off by at most 12% of an average month, and the running total by at most 2% of the year. **Only the total is checked**, not the transitions, the shape of the wind or the length of calm spells. If it is outside, the month is drawn again together with the last 3–8 days of the previous month, so that the transition is newly generated. After 50 attempts the closest version is kept and marked.

An earlier version of the generator was run with and without this check (evaluation years):

| | Without check | With check |
|---|---|---|
| Calm spells ≥ 48 h (per year) | 1.70 | 1.63 |
| Calm spells ≤ 6 h (per year) | 105.7 | 103.9 |
| 99th percentile of hourly changes (m/s) | 2.01 | 1.99 |
| Longest calm spell of the year (h) | 67.8 | 62.4 |
| **Error of annual calm hours, median** | **3.7%** | **0.9%** |

The hourly behaviour hardly changes; the longest spell gets somewhat shorter; the annual total becomes much more accurate. The check is not a rare event, though: 48% of the months are inside the tolerance at the first attempt, and a month takes about 4 attempts on average. This comparison has not been repeated for the current version, and the version without the check was run with one random seed only.

### 3.6 Training

- **Data split:** 2005–2018 for training, 2019–2020 for choosing the number of training steps, 2021–2025 only for evaluation.
- **Objectives:** the Transformers learn to give the real bin a high probability (cross-entropy); the diffusion model learns to remove noise. There are no extra penalties for particular statistics and no hand-written weather rules.
- **Size:** about 3.9 million parameters in total. The networks are small on purpose, because one site offers only 14 training years.

## 4 Test results

Each synthetic year is compared with its own source year, then averaged over the 21 source years. No samples were selected and nothing was corrected afterwards.

**Read this first.** Annual mean wind, the spread of daily means, calm hours and the GHI total are *given* to the model. Agreement there shows that the bookkeeping works, not that the model is good. The real tests are the length of calm spells, the hourly changes and the variability.

### 4.1 Main results

| Metric | Real | Generated |
|---|---|---|
| **Tests** | | |
| Calm spells ≥ 48 h (per year) | 1.95 | 1.86 ± 0.03 |
| Longest calm spell of the year (h) | 66.6 | 65.2 ± 0.5 |
| Calm spells of 1–2 h (per year) | 20.8 | 24.4 ± 0.1 |
| Calm spells ≤ 6 h (per year) | 60.7 | 67.8 ± 0.2 |
| Standard deviation of hourly changes (vs real) | – | +1.7% ± 0.1 |
| Large jumps, up / down (per year) | 69.4 / 38.1 | 69.0 / 39.3 |
| Large jumps across 4.47 m/s, down / up (per year) | 3.52 / 8.80 | 4.72 / 9.47 |
| Variability 3–6 h (vs real) | – | +4.3% |
| Variability below 3 h (vs real) | – | −21.6% ± 0.4 |
| Standard deviation within the day (vs real) | – | +0.6% |
| Strong-wind events ≥ 12 h (> 11.78 m/s, per year) | 25.0 | 25.7 |
| Longest strong wind (h) | 58.2 | 60.2 |
| **Given to the model** | | |
| Annual mean wind (m/s) | 7.627 | 7.627 |
| Standard deviation of daily means (m/s) | 2.818 | 2.821 |
| Calm hours per year | 1448 | 1447 |
| Annual GHI total (vs real) | – | 0.0% |

Rows with ± use 59 samples per source year, and ± is the sampling error. The other rows use 32.

### 4.2 Years the model has not seen

51 samples per source year; real / generated or difference from real.

| Metric | Training 2005–2018 | Holdout 2019–2020 | Evaluation 2021–2025 |
|---|---|---|---|
| Calm spells ≥ 48 h (per year) | 2.21 / 1.98 | 1.00 / 1.47 | 1.60 / 1.71 |
| Longest calm spell (h) | 64.7 / 66.9 | 85.0 / 60.3 | 64.4 / 63.1 |
| Calm spells of 1–2 h (per year) | 20.5 / 24.6 | 19.5 / 23.6 | 22.2 / 24.0 |
| Standard deviation of hourly changes | +2.6% | 0.0% | −0.5% |
| Variability below 3 h | −19.1% | −26.3% | −28.1% |

Unseen years come out somewhat smoother. The holdout has only two years, one of them with an extreme calm spell of 122 h, so its column is very uncertain.

### 4.3 Variety

- **No copying.** A sample resembles its source year no more than it resembles another sample (hourly correlation 0.072 and 0.074, after removing the usual seasonal and daily cycle). The most similar real year is the source year in 4.8% of cases, which is chance level.
- **Different timing.** The start of the longest calm spell differs by about 70 days between samples.

### 4.4 Training again

The wind networks and the last stage were trained again with two other random seeds (8 samples per source year):

| Metric | This repository | Retrained 1 | Retrained 2 | Sampling error |
|---|---|---|---|---|
| Calm spells ≥ 48 h (per year) | 1.89 | 1.76 | 2.32 | ± 0.09 |
| Standard deviation of hourly changes | +1.8% | −0.5% | −3.3% | ± 0.2 |
| Variability below 3 h | −22.3% | −28.2% | −29.5% | ± 0.9 |

All metrics by year group are in [results/metrics.md](results/metrics.md), and by year in [results/yearly.csv](results/yearly.csv).

## 5 Limits and trade-offs

### 5.1 Trade-offs: what was gained and what it costs

| Choice | Gain | Cost |
|---|---|---|
| **All-low days are kept low** | 0.19 more calm spells ≥ 48 h per year, closer to real | About 1.1 more spells of 1–2 h and 2.3 more of ≤ 6 h per year, although there were already too many |
| **Hours are drawn around a smooth line, and the position of low blocks is not prescribed** | Hourly changes 1.7% instead of 14% too large; about half as many false 1–2 h calm spells as in the previous version | Variability below 3 h is 22% too low; it was 13% too high before |
| **Calm hours are only a hint, followed by a check** | The wind is not bent towards a target hour by hour | About 4 attempts per month; annual calm hours are within about 2%, not exact; 12% of the synthetic years have at least one month outside the tolerance |
| **The check looks at calm hours only** | Fast, and little influence on the weather | A stricter check that also covered the spread within the day needed 10 attempts instead of 4 and gave fewer long calm spells (1.75 instead of 1.87), so it was not adopted |
| **Monthly statistics are given exactly** | Every sample has the right climate, and totals cannot drift | The samples vary the weather, not the climate. For the range between years, use many source years |
| **Small networks for one site** | Trainable with 14 years of data on one GPU | Unseen years are smoother, retraining changes the hourly results, and other sites need new training |

**The central conflict: long against short calm spells.** Long spells need the wind to stay below 4.47 m/s for days. Natural hourly variation needs it to move, and near 4.47 m/s every small movement starts or ends a spell. What keeps long spells together therefore does not remove the short ones, and the all-low constraint even adds some. No version tested so far matches both exactly.

**Which use suits it?** It suits studies that depend on the length and timing of calm spells, on daily to monthly balances and on hourly ramps. Be careful with anything that depends on fluctuations below 3 hours or on solar peaks.

### 5.2 Known problems

1. **Solar peaks are wrong.** Clearness k has no upper limit. The generated annual maximum of GHI is about 2080 W/m² on average, against about 860 in reality. With the sun above 10°, about 7.7 hours per year exceed 1.5 times the cloudless sky, against 0.05 in reality. Annual totals are correct. **Treat these hours before you study PV peaks or inverter limits.**
2. **Variability below 3 h is too low,** by 22% on average and by about 28% in unseen years.
3. **Too many short calm spells:** 17% too many of 1–2 h, 12% too many of ≤ 6 h.
4. **Extreme calm spells can be missed.** The longest real spell of 2020 lasted 122 h. The longest of 51 generated samples reached 107 h, and their average was 66 h.
5. **Retraining changes the result** by more than the sampling error ([4.4](#44-training-again)). New weights must be evaluated again.
6. **One input flag is wrong during generation.** W3, W4 and W5 were trained with a "value missing" flag for six background inputs. During generation these inputs are missing, but the three networks receive constant values marked as present. All results here were made this way, and the code keeps this behaviour so that they can be reproduced. The size of the effect has not been measured.

## 6 References

### 6.1 Looking ahead and across: ideas from other fields

*This table is not complete. Entries marked "to be added" have not been verified yet.*

| Idea | Where it is used here | Field | Reference |
|---|---|---|---|
| Draw ahead, keep the beginning, go on from there | [3.4](#34-continuity-looking-back-across-and-ahead), points 2 and 3 | to be added | to be added |
| Read the context on both sides of a gap | [3.4](#34-continuity-looking-back-across-and-ahead), point 1 | to be added | to be added |
| Hold known values fixed during diffusion | [3.4](#34-continuity-looking-back-across-and-ahead), point 3 | to be added | to be added |
| Reweight candidates so that the steps at a boundary have the right statistics | [3.4](#34-continuity-looking-back-across-and-ahead), point 4 | to be added | to be added |
| Weight each token by the chance of still reaching a target | Only in an earlier version ("Ctrl-G style"); **not used any more** | to be added | Ctrl-G; full citation to be added |

### 6.2 Standard building blocks

| Block | Used in | Reference |
|---|---|---|
| Transformer | TopM, TopJ, W3–W5, K, AR-A | Vaswani et al. 2017, *Attention Is All You Need*, arXiv 1706.03762 |
| Conditioning by adaptive layer norm | All networks above, AR-D | Peebles & Xie 2023, *Scalable Diffusion Models with Transformers*, arXiv 2212.09748 |
| ConvNeXt blocks | AR-D | Liu et al. 2022, *A ConvNet for the 2020s*, arXiv 2201.03545 |
| Rotary position embedding | AR-D | Su et al. 2021, *RoFormer*, arXiv 2104.09864 |
| v-prediction | AR-D | Salimans & Ho 2022, *Progressive Distillation for Fast Sampling of Diffusion Models*, arXiv 2202.00512 |

### 6.3 Data

Wind speed (WS50M, MERRA-2) and solar irradiance (ALLSKY_SFC_SW_DWN, CERES SYN1deg) come from the [POWER project](https://power.larc.nasa.gov/) of the NASA Langley Research Center. Cloudless-sky irradiance is computed with the Ineichen model of pvlib.

## 7 Files and retraining

### 7.1 Weights

All under `b1/out/`:

| Part | File | Parameters |
|---|---|---|
| TopM | `b15/m/M_A_s0.pt` | 173,568 |
| TopJ | `b15/m/J_A_s0.pt` | 170,432 |
| State | `b15/m/nb3_s0.pkl` | two very small networks |
| Daily rhythm M | `b6_M_v3.pt` | 7,551 |
| W3, W4, W5 | `b20/m/F.pt` | 3 × 538,354 |
| K (solar) | `b13/m/K_low_K_s0_K.pt` | 538,048 |
| AR-A | `b21/ar/AR-A@1000.pt` | 538,354 |
| AR-D | `b21/ar/AR-D@1000.pt` | 840,194 |
| Boundary factors ([3.4](#34-continuity-looking-back-across-and-ahead)) | `b6_w_r1.pkl` | a few coefficients |

- **Constants:** `b15/bins.pkl`, `b6_site_stats.json`, `b10_site.json`, `df_sd.pt`.
- **Starting points for training:** `b13/m/K_low_K_s0_{W3,W4,W5,A6}.pt`, `b13/m/K_df_K_s0_all.pt`, `b19/m/DR-c.pt`. The W3–W5 files are also read when generation starts.
- **Data:** `b4prep.pkl.gz`, the Kassø series 2005–2025 with the values of every level.

`.pt` and `.pkl` files can run code when they are loaded. Only use files from a source you trust.

### 7.2 Code

| File | Content |
|---|---|
| `b1/generate.py` | **Start here**: generates and writes the csv files |
| `b1/blocks.py` | Month by month: steps 1–3 and 5, drawing ahead, continuing, the safeguard |
| `b1/skeleton.py` | Step 4: halving of wind and solar, boundary factors, all-low days; amplitude A_r |
| `b1/b15core.py`, `b1/b15_train.py` | TopM and TopJ |
| `b1/b15_state.py`, `b1/b10_*.py`, `b1/b9_state.py` | State |
| `b1/b20_lib.py`, `b1/b20_w.py` | W3–W5: inputs and training |
| `b1/b19_dr.py`, `b1/b21_ar.py` | Smooth line, AR-A, AR-D |
| `b1/b6core.py`, `b1/b6_m.py`, `b1/b9_low.py` | Daily rhythm M and inputs of the halving networks |
| `b1/b13_train.py`, `b1/b13_data.py`, `b1/b12_sites.py` | Starting networks, data of the other sites |
| Other files in `b1/` | Shared parts: data, bins, network types |
| `b1/multisite-power/` | Site list and NASA POWER download script |

The numbers in file names are development rounds. The stored weights refer to these names.

### 7.3 Retraining

The training scripts skip work whose result already exists, so **move the matching `.pt`, `.pkl` and `.json` files away first**.

| Step | Command | Needs |
|---|---|---|
| 1. Download sites | `cd b1/multisite-power && python download_power.py candidate-sites.csv power_data` | internet; about 213 MB |
| 2. Prepare sites | `python -m b1.b13_data NAME...`, then `python -m b1.b15_train data Kasso NAME...` (names: `GROUPS['ALL']` in `b1/b12_sites.py`) | step 1 |
| 3. TopM, TopJ | `python -m b1.b15_train top M A 0`, `python -m b1.b15_train top J A 0` | step 2 |
| 4. State | `python -m b1.b15_train nb 0` | – |
| 5. Starting networks | `python -m b1.b13_train low`, `python -m b1.b13_train df` | – |
| 6. W3–W5 | `python -m b1.b20_w` | `low` from step 5 |
| 7. Residual diffusion | `python -m b1.b19_dr` | `df` from step 5 |
| 8. AR-A, AR-D | `python -m b1.b21_ar` | steps 5 and 7 |

- **Only W3–W5 and the last stage:** steps 6 and 8 are enough, a few minutes to a quarter of an hour on one GPU.
- **Not rebuildable from here:** `b4prep.pkl.gz` (computed from raw arrays that are not included), the daily rhythm M and the boundary factors. They are supplied ready to use.
- **Evaluation scripts** are not included, only their results.

---

# 风速 + 太阳辐射逐小时生成器（F-eL + A_r）

[English](#hourly-wind-and-solar-generator-f-el--a_r) | **中文**

给模型一个真实年份的月统计量，它就能写出任意多条不同的逐小时序列：每一条的月气候都和这个真实年份相同，但天气过程不一样。输出是 50 m 风速和水平面太阳辐射（GHI），站点只有一个：丹麦 Kassø（55.03°N, 9.28°E）。数据来自 NASA POWER 2005–2025，时间全部为 UTC。

**一句话结果：** 长静风、小时级的大幅跳变和小时变化的幅度都接近真实；主要不足是 3 小时以内的波动弱约 22%，1–2 小时的短静风多约 17%。

| 21 年平均 | 真实 | 生成 |
|---|---|---|
| ≥ 48 h 静风（次/年） | 1.95 | 1.86 |
| 年最长静风 (h) | 66.6 | 65.2 |
| 1–2 h 静风（次/年） | 20.8 | 24.4 |
| 小时级大步，涨 / 跌（次/年） | 69.4 / 38.1 | 69.0 / 39.3 |
| 小时变化量的标准差（对真实） | – | +1.7% |
| 3 h 以内的波动（对真实） | – | −21.6% |

目录：[1 功能](#1-功能) · [2 快速开始](#2-快速开始) · [3 工作原理](#3-工作原理) · [4 测试结果](#4-测试结果) · [5 局限与取舍](#5-局限与取舍) · [6 参考文献](#6-参考文献) · [7 文件与重新训练](#7-文件与重新训练)

---

## 1 功能

**为什么需要它。** 做风光规划时，一个历史年份只是一种可能的过程。储能要多大、备用要多少、最糟的一次静风有多长，取决于各小时的先后顺序，而不只是平均值。这个模型为同一种气候提供许多种合理的顺序。

| 功能 | 说明 |
|---|---|
| 生成合成年 | 风速和 GHI 一起逐小时生成，每个源年要多少条都可以 |
| 选择气候 | 2005–2025 的任何一个真实年份都可以作源年 |
| 保持月气候 | 日均风速的均值和离散程度、太阳总量都跟随源年；静风小时数保持在容差内 |
| 天气各不相同 | 静风、大风、天气转折在每条样本里出现的时间都不同 |
| 结果可重复 | 固定随机种子 |
| 标明质量 | `manifest.csv` 标出静风小时数超出容差的月份 |
| 重新训练 | 包含所有主要网络的训练代码 |

**它不做什么。** 它不是天气预报。它不会编出源年以外的气候，例如比 2005–2025 任何一年都大的风。不重新训练就不能用于其他站点。输出是风速和辐射，不是发电功率。

**下文用到的词**

| 词 | 意思 |
|---|---|
| 静风小时 / 一次静风 | 风速 < 4.47 m/s 的小时 / 连续的静风小时 |
| 低块 | 平均风速 < 4.47 m/s 的 3 小时块 |
| 大步 | 1 小时内风速变化超过 1.585 m/s |
| 月块 | 一年分成 12 块，每块 5 个 6 天段（最后一块 6 个）。近似一个月，但不等于日历月 |
| 源年 | 提供月统计量的真实年份 |
| 晴空指数 k | GHI 除以无云时的 GHI |

## 2 快速开始

需要一张 NVIDIA GPU，从仓库根目录运行：

```bash
pip install -r requirements.txt
python -m b1.generate --years 2024 --n 4 --seed 1
```

在 Slurm 集群上：

```bash
mkdir -p logs
CONTAINER=/path/to/image.sif sbatch -p <partition> slurm/job.sbatch b1.generate --years 2024 --n 4
```

| 参数 | 含义 | 默认 |
|---|---|---|
| `--years` | 源年，2005–2025，如 `2024`、`2019,2021`、`2005-2018` | 2024 |
| `--n` | 每个源年生成几条 | 4 |
| `--seed` | 随机种子 | 1 |
| `--out` | 输出目录 | samples |

每个合成年一个文件：`samples/<年>/<年>_s<种子>_<序号>.csv`，列为 `time_utc, wind_ms, ghi_wm2`；另有 `samples/manifest.csv`。**所有样本都会写出，包括有月份超出容差的。使用前请看 `passed` 列**，并阅读 [5.2](#52-已知问题) 里关于 GHI 峰值的说明。

- **耗时：** 大批量时每个合成年约 16 s（一次 168 条）。只生成 2–4 条约需 5–10 分钟。
- **第一次运行：** 会解压数据并建立缓存，约占 420 MB 磁盘。

## 3 工作原理

### 3.1 思路：从粗到细

模型像画家先打草稿：先定一个月怎么分成 6 天段，再定每一天，再定半天，一直细化到每个小时。

每一步只回答一个小问题：*这一段平均 8 m/s，前半段和后半段各占多少？* 总量已经定好，两半加起来一定等于它。所以月总量不会走样，事后也不需要修正。

用到两类神经网络：

- **小型 Transformer**（语言模型用的那类网络），负责 3 小时及以上的各层。把可能的答案分成带编号的小格，网络给每一格一个概率，再按概率随机抽一格。抽到的这一格就叫一个 **token**。正因为是随机抽取，每条样本才各不相同。
- **扩散模型**（图像生成用的那类网络），负责最后细化到每小时。它从随机噪声出发，一步步变成像真实天气的小时起伏。

### 3.2 结构

```
 源年的月统计量
（日均风速、晴空指数的均值和离散程度；静风小时数只作提示）
        │
 1  TopM      月 → 6 天      每个 6 天段的均值和离散程度
 2  TopJ      6 天 → 1 天    每天的平均风速和晴空指数
        │
 3  状态层    每天           8 个 3 小时块里有几个低块（0–8）
        │
 4  W3 W4 W5  1 天 → 12 h → 6 h → 3 h    风，三次对半分
    K         同样的步骤                 太阳能量按同样方式分配
        │
 5  过 3 小时均值的平滑曲线
    AR-A      每 6 h         各小时偏离这条曲线的幅度（A_r）
    AR-D      3 h → 1 h      具体的小时起伏
        ▼
 逐小时风速和 GHI ──► 从已经画好的部分接着画下一个月
                      （对当月静风小时数另有一道保险，见 3.5）
```

名字对应三个特点：第 4 步的风网络只知道当天有**几个**低块（F）；全天都低的日子保持全天都低（eL）；第 5 步由幅度 A_r 引导。

### 3.3 逐步说明

**第 1、2 步：一个月的形状（TopM、TopJ）。** 网络只生成*形状*，即哪些段、哪些天的风更大。整体高低和离散程度是算出来的，不是猜的，所以和给定的月统计量完全一致。静风小时数是额外的提示，训练时有一半情况不给。两个网络都在欧洲 52 个其他站点上学习。TopM 之后又针对 Kassø 调整过；TopJ 调整后没有改善，所以保持原样。

**第 3 步：有几个低块（状态层）。** 两个很小的网络根据当天和前后各三天的平均风速，抽出 8 个 3 小时块里有几个低块。不可能的个数会被排除，例如平均风速很高的一天不可能全天都低。当天最后的状态会传给下一天。

**第 4 步：从一天到 3 小时（W3、W4、W5、K）。** 每个网络把一段对半分。小模型 M 先给出这个季节通常的日变化，网络只需要抽出与它的差别。

- *只传低块的个数，不传位置。* 如果连位置都规定死，风就被迫在指定的地方穿越 4.47 m/s，产生不自然的跳变。
- *全天都低的日子保持全低。* 当 8 块全低且日均风速低于 4.47 m/s 时，会让某一半高于 4.47 m/s 的选项不能被抽到。否则偶然的一阵风就会把一次长静风切成两段。
- *太阳能量* 由网络 K 按同样的步骤分配。

**第 5 步：每个小时（AR-A、AR-D）。** 先过 3 小时均值画一条平滑曲线，不改变任何一个均值。网络 AR-A 预测各小时偏离曲线的幅度（A_r，每 6 小时一个数）。扩散模型 AR-D 画出风的具体起伏，同时画出逐小时的晴空指数。扩散的每一步都会恢复 3 小时均值，并去掉负风速。

### 3.4 连续性：往回看、往两边看、往前看

每一步要回答的是"前面已经是这样，天气接下来怎么走"，而不是"做完的这一段合不合格"。连续性靠四点：

1. **每个 token 都看两边。** W3、W4、W5 对半分一段时，会读到这一段自己、它的前一段和**后一段**、左边已经抽好的四个值，以及所有更粗层级的邻居。抽出来的是左边的一种合理延续，同时也朝着右边走。
2. **往前看（look-ahead）。** 每一层都比下一层画得更远，并且跨过月末。没有哪一层会面对空白的未来：

   | 层 | 已经提前画好 |
   |---|---|
   | TopM（6 天段） | 2 个月 |
   | TopJ（日均值） | 12 天 |
   | 状态层（低块） | 9 天 |
   | W3 / W4 / W5 | 6 / 5 / 4 天 |
   | 幅度 A_r | 4 天 |
   | 逐小时 | 0 天；但扩散模型能看到后面 4 天的 3 小时值 |

3. **下个月从这里接着画。** 直接延续已经画好的部分；扩散模型画新的小时时，已接受的小时保持不动。月末没有剪切，也没有拼接。
4. **跨边界看（look-across）。** 一个边界左右两侧的段是先后对半分的。所以在 W3–W5，每个候选的概率会乘上 1/20 到 20 之间的系数，系数取决于它会和邻居形成多大的台阶。这些系数只拟合过一次，目标是让台阶的大小和频率与训练年一致。

### 3.5 静风小时检查只是保险

上面的连续性不依赖结尾的检查。检查只有一个很窄的用途：日均值以下的网络不会去凑当月的静风小时数，所以这个总数会有散布。

每个月做完后和源年比较：当月静风小时的误差最多为平均月的 12%，累计误差最多为全年的 2%。**只查这个总数**，不查衔接、风形，也不查静风的长短。超出时，连同上个月最后 3–8 天一起重新画，所以衔接处也是重新生成的。50 次之后保留最接近的一次并标出。

较早的一个版本做过有检查和没有检查的对照（评估年）：

| | 不检查 | 检查 |
|---|---|---|
| ≥ 48 h 静风（次/年） | 1.70 | 1.63 |
| ≤ 6 h 静风（次/年） | 105.7 | 103.9 |
| 小时变化量的 99 分位 (m/s) | 2.01 | 1.99 |
| 年最长静风 (h) | 67.8 | 62.4 |
| **全年静风小时误差，中位数** | **3.7%** | **0.9%** |

小时级的表现几乎不变，最长静风略短，全年总数准确得多。不过检查并不少见：第一次就在容差内的月份占 48%，平均每个月约试 4 次。这个对照没有在当前版本上重做，其中不检查的一组只跑了一个随机种子。

### 3.6 训练

- **数据划分：** 2005–2018 用于训练，2019–2020 用于选训练步数，2021–2025 只用于评估。
- **目标：** Transformer 学习给真实的那一格高概率（交叉熵），扩散模型学习去噪。没有针对某个统计量的额外惩罚，也没有手写的天气规则。
- **规模：** 总共约 390 万参数。网络特意做小，因为一个站点只有 14 年训练数据。

## 4 测试结果

每条合成年都和自己的源年比，再对 21 个源年平均。没有挑选样本，事后也没有修正。

**先看这一点。** 年均风速、日均值的离散程度、静风小时数和 GHI 总量是*给定*的，对得上只说明计算正确，不说明模型好。真正的检验是静风的长短、小时变化和波动强弱。

### 4.1 主要结果

| 指标 | 真实 | 生成 |
|---|---|---|
| **检验** | | |
| ≥ 48 h 静风（次/年） | 1.95 | 1.86 ± 0.03 |
| 年最长静风 (h) | 66.6 | 65.2 ± 0.5 |
| 1–2 h 静风（次/年） | 20.8 | 24.4 ± 0.1 |
| ≤ 6 h 静风（次/年） | 60.7 | 67.8 ± 0.2 |
| 小时变化量的标准差（对真实） | – | +1.7% ± 0.1 |
| 大步，涨 / 跌（次/年） | 69.4 / 38.1 | 69.0 / 39.3 |
| 穿越 4.47 m/s 的大步，跌 / 涨（次/年） | 3.52 / 8.80 | 4.72 / 9.47 |
| 3–6 h 的波动（对真实） | – | +4.3% |
| 3 h 以内的波动（对真实） | – | −21.6% ± 0.4 |
| 日内标准差（对真实） | – | +0.6% |
| ≥ 12 h 强风（> 11.78 m/s，次/年） | 25.0 | 25.7 |
| 最长强风 (h) | 58.2 | 60.2 |
| **给定的量** | | |
| 年均风速 (m/s) | 7.627 | 7.627 |
| 日均值的标准差 (m/s) | 2.818 | 2.821 |
| 年静风小时数 | 1448 | 1447 |
| GHI 年总量（对真实） | – | 0.0% |

带 ± 的行每个源年用 59 条样本，± 是采样误差；其余行用 32 条。

### 4.2 模型没见过的年份

每个源年 51 条样本；表中为"真实 / 生成"或与真实的差别。

| 指标 | 训练 2005–2018 | holdout 2019–2020 | 评估 2021–2025 |
|---|---|---|---|
| ≥ 48 h 静风（次/年） | 2.21 / 1.98 | 1.00 / 1.47 | 1.60 / 1.71 |
| 年最长静风 (h) | 64.7 / 66.9 | 85.0 / 60.3 | 64.4 / 63.1 |
| 1–2 h 静风（次/年） | 20.5 / 24.6 | 19.5 / 23.6 | 22.2 / 24.0 |
| 小时变化量的标准差 | +2.6% | 0.0% | −0.5% |
| 3 h 以内的波动 | −19.1% | −26.3% | −28.1% |

没见过的年份整体更平一些。holdout 只有两年，其中一年有一次 122 h 的极端静风，所以这一列很不确定。

### 4.3 多样性

- **没有复制。** 样本和源年的相似程度不高于样本彼此之间（去掉通常的季节和日变化后，小时相关分别为 0.072 和 0.074）。最相似的真实年恰好是源年的比例为 4.8%，等于随机水平。
- **时间各不相同。** 年最长静风的开始日期在样本之间相差约 70 天。

### 4.4 重新训练

风网络和最后一步用另外两个随机种子重新训练（每个源年 8 条样本）：

| 指标 | 本仓库 | 重训 1 | 重训 2 | 采样误差 |
|---|---|---|---|---|
| ≥ 48 h 静风（次/年） | 1.89 | 1.76 | 2.32 | ± 0.09 |
| 小时变化量的标准差 | +1.8% | −0.5% | −3.3% | ± 0.2 |
| 3 h 以内的波动 | −22.3% | −28.2% | −29.5% | ± 0.9 |

分年份组的全部指标见 [results/metrics.md](results/metrics.md)，逐年结果见 [results/yearly.csv](results/yearly.csv)。

## 5 局限与取舍

### 5.1 取舍：得到什么，付出什么

| 选择 | 得到 | 付出 |
|---|---|---|
| **全天都低的日子保持全低** | ≥ 48 h 静风每年多 0.19 次，更接近真实 | 1–2 h 静风每年多约 1.1 次，≤ 6 h 的多约 2.3 次，而短静风本来就偏多 |
| **小时值围绕平滑曲线画，低块位置不规定死** | 小时变化量只偏大 1.7%，上一版偏大 14%；1–2 h 的静风比上一版少一半左右 | 3 h 以内的波动偏弱 22%，上一版是偏强 13% |
| **静风小时数只作提示，最后再核对** | 不会逐小时把风往目标上掰 | 每个月约试 4 次；全年静风小时数误差约在 2% 以内，不是完全相等；12% 的合成年至少有一个月超出容差 |
| **只核对静风小时数** | 快，对天气本身影响小 | 更严的检查（加上日内离散程度）要试 10 次而不是 4 次，长静风也更少（1.75 对 1.87），所以没有采用 |
| **月统计量严格给定** | 每条样本的气候都对，总量不会走样 | 样本之间变的是天气，不是气候。要看年与年的差别，请用多个源年 |
| **单站点小网络** | 14 年数据、一张 GPU 就能训练 | 没见过的年份偏平，重训后小时级结果会变，换站点要重新训练 |

**核心矛盾：长静风和短静风。** 长静风要求风连续几天低于 4.47 m/s；自然的小时起伏又要求风在变，而在 4.47 m/s 附近，每一次小变化都会开始或结束一次静风。所以，让长静风保持完整的办法并不能去掉短静风，"全低"约束还会多出一些。试过的版本里，没有一个能让两者同时完全对上。

**适合什么用途？** 适合取决于静风长短和时间、日到月尺度的平衡、小时级爬坡的研究。凡是取决于 3 小时以内波动或太阳峰值的用途，都要小心。

### 5.2 已知问题

1. **太阳峰值不对。** 晴空指数 k 没有上限。生成的年最大 GHI 平均约 2080 W/m²，真实约 860。太阳高度 10° 以上时，超过无云值 1.5 倍的小时每年约 7.7 个，真实为 0.05 个。年总量正确。**研究光伏峰值或逆变器限幅之前，请先处理这些小时。**
2. **3 h 以内的波动偏弱，** 平均弱 22%，没见过的年份弱约 28%。
3. **短静风偏多：** 1–2 h 的多 17%，≤ 6 h 的多 12%。
4. **可能漏掉极端静风。** 2020 年真实最长一次为 122 h；51 条生成样本里最长 107 h，平均 66 h。
5. **重新训练会改变结果，** 幅度超过采样误差（[4.4](#44-重新训练)）。新权重要重新评估。
6. **生成时有一个输入标志不对。** W3、W4、W5 训练时，六个背景输入配有"缺失"标志。生成时这些输入本来就没有，但这三个网络收到的是标成"有值"的常数。这里的结果全部是这样得到的；为了能复现，代码保持原样。影响有多大还没有测过。

## 6 参考文献

### 6.1 往前看、跨边界看：借鉴其他领域的思路

*这张表还没有完成，"待补"的条目尚未核实。*

| 思路 | 用在哪里 | 领域 | 文献 |
|---|---|---|---|
| 先往前画，只保留开头，再从那里接着画 | [3.4](#34-连续性往回看往两边看往前看) 第 2、3 点 | 待补 | 待补 |
| 同时读取空缺两侧的上下文 | [3.4](#34-连续性往回看往两边看往前看) 第 1 点 | 待补 | 待补 |
| 扩散过程中固定已知的值 | [3.4](#34-连续性往回看往两边看往前看) 第 3 点 | 待补 | 待补 |
| 给候选重新加权，让边界台阶的统计正确 | [3.4](#34-连续性往回看往两边看往前看) 第 4 点 | 待补 | 待补 |
| 按"还能不能达到目标"的概率给 token 加权 | 只用于较早的版本（"Ctrl-G 式"），**现在不用** | 待补 | Ctrl-G，完整出处待补 |

### 6.2 通用部件

| 部件 | 用在哪里 | 文献 |
|---|---|---|
| Transformer | TopM、TopJ、W3–W5、K、AR-A | Vaswani et al. 2017, *Attention Is All You Need*, arXiv 1706.03762 |
| 自适应层归一化（条件输入） | 以上各网络、AR-D | Peebles & Xie 2023, *Scalable Diffusion Models with Transformers*, arXiv 2212.09748 |
| ConvNeXt 模块 | AR-D | Liu et al. 2022, *A ConvNet for the 2020s*, arXiv 2201.03545 |
| 旋转位置编码 | AR-D | Su et al. 2021, *RoFormer*, arXiv 2104.09864 |
| v-prediction | AR-D | Salimans & Ho 2022, *Progressive Distillation for Fast Sampling of Diffusion Models*, arXiv 2202.00512 |

### 6.3 数据

风速（WS50M，MERRA-2）和太阳辐射（ALLSKY_SFC_SW_DWN，CERES SYN1deg）来自 NASA Langley Research Center 的 [POWER 项目](https://power.larc.nasa.gov/)。无云辐射由 pvlib 的 Ineichen 模型计算。

## 7 文件与重新训练

### 7.1 权重

都在 `b1/out/` 下：

| 部分 | 文件 | 参数量 |
|---|---|---|
| TopM | `b15/m/M_A_s0.pt` | 173,568 |
| TopJ | `b15/m/J_A_s0.pt` | 170,432 |
| 状态层 | `b15/m/nb3_s0.pkl` | 两个很小的网络 |
| 日变化 M | `b6_M_v3.pt` | 7,551 |
| W3、W4、W5 | `b20/m/F.pt` | 3 × 538,354 |
| K（太阳） | `b13/m/K_low_K_s0_K.pt` | 538,048 |
| AR-A | `b21/ar/AR-A@1000.pt` | 538,354 |
| AR-D | `b21/ar/AR-D@1000.pt` | 840,194 |
| 边界系数（[3.4](#34-连续性往回看往两边看往前看)） | `b6_w_r1.pkl` | 少数几个系数 |

- **常数：** `b15/bins.pkl`、`b6_site_stats.json`、`b10_site.json`、`df_sd.pt`。
- **训练起点：** `b13/m/K_low_K_s0_{W3,W4,W5,A6}.pt`、`b13/m/K_df_K_s0_all.pt`、`b19/m/DR-c.pt`。其中 W3–W5 的文件在生成启动时也会读取。
- **数据：** `b4prep.pkl.gz`，Kassø 2005–2025 的序列和各层的值。

`.pt` 和 `.pkl` 文件在加载时可以执行代码，请只使用可信来源的文件。

### 7.2 代码

| 文件 | 内容 |
|---|---|
| `b1/generate.py` | **从这里开始**：生成并写 csv |
| `b1/blocks.py` | 逐月生成：第 1–3 步和第 5 步、往前画、接着画、保险检查 |
| `b1/skeleton.py` | 第 4 步：风和太阳的对半分、边界系数、全低日；幅度 A_r |
| `b1/b15core.py`、`b1/b15_train.py` | TopM、TopJ |
| `b1/b15_state.py`、`b1/b10_*.py`、`b1/b9_state.py` | 状态层 |
| `b1/b20_lib.py`、`b1/b20_w.py` | W3–W5 的输入和训练 |
| `b1/b19_dr.py`、`b1/b21_ar.py` | 平滑曲线、AR-A、AR-D |
| `b1/b6core.py`、`b1/b6_m.py`、`b1/b9_low.py` | 日变化 M、对半分网络的输入 |
| `b1/b13_train.py`、`b1/b13_data.py`、`b1/b12_sites.py` | 起点网络、其他站点的数据 |
| `b1/` 里的其他文件 | 公用部件：数据、分格、网络结构 |
| `b1/multisite-power/` | 站点清单、NASA POWER 下载脚本 |

文件名里的数字是开发轮次，存好的权重会引用这些名字。

### 7.3 重新训练

训练脚本发现已有结果会直接跳过，所以**先把对应的 `.pt`、`.pkl` 和 `.json` 移走**。

| 步骤 | 命令 | 需要 |
|---|---|---|
| 1. 下载站点 | `cd b1/multisite-power && python download_power.py candidate-sites.csv power_data` | 网络；约 213 MB |
| 2. 处理站点 | `python -m b1.b13_data 名称...`，再 `python -m b1.b15_train data Kasso 名称...`（名称见 `b1/b12_sites.py` 的 `GROUPS['ALL']`） | 步骤 1 |
| 3. TopM、TopJ | `python -m b1.b15_train top M A 0`、`python -m b1.b15_train top J A 0` | 步骤 2 |
| 4. 状态层 | `python -m b1.b15_train nb 0` | – |
| 5. 起点网络 | `python -m b1.b13_train low`、`python -m b1.b13_train df` | – |
| 6. W3–W5 | `python -m b1.b20_w` | 步骤 5 的 low |
| 7. 残差扩散 | `python -m b1.b19_dr` | 步骤 5 的 df |
| 8. AR-A、AR-D | `python -m b1.b21_ar` | 步骤 5、7 |

- **只重训 W3–W5 和最后一步：** 步骤 6 和 8 就够，单卡几分钟到十几分钟。
- **不能从本仓库重建的：** `b4prep.pkl.gz`（由未收录的原始数组算出）、日变化 M 和边界系数，这三项直接提供成品。
- **评估脚本** 没有收录，只有结果。
