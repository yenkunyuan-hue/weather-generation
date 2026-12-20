# F-eL + A_r: all metrics | 全部指标

Each cell: real / generated, or the difference from the source year. 51 samples per source year (3 random seeds × 17).
每格为"真实 / 生成"，或与源年的差别。每个源年 51 条样本（3 个随机种子 × 17）。

| Metric | 指标 | All 21 years 全部 | Training 训练 2005–2018 | Holdout 2019–2020 | Evaluation 评估 2021–2025 |
|---|---|---|---|---|---|
| Annual mean wind (m/s) | 年均风速 | 7.627 / 7.627 | 7.624 / 7.625 | 7.799 / 7.796 | 7.566 / 7.568 |
| Std of daily means (m/s) | 日均值标准差 | 2.818 / 2.821 | 2.829 / 2.834 | 2.820 / 2.817 | 2.786 / 2.787 |
| Calm hours per year | 年静风小时数 | 1448 / 1447 | 1457 / 1457 | 1287 / 1283 | 1485 / 1483 |
| Calm-hour error of a month block, mean (h) | 月块静风误差均值 | 6.970 | 6.857 | 6.333 | 7.539 |
| Calm-hour error of a month block, largest (h) | 月块静风误差最大值 | 13.9 | 13.4 | 12.1 | 16.0 |
| Std within the day, vs real | 日内标准差 | +0.6% | +1.8% | −3.0% | −1.4% |
| Calm spells ≥ 48 h per year | ≥ 48 h 静风次数 | 1.951 / 1.867 | 2.213 / 1.981 | 0.999 / 1.468 | 1.599 / 1.709 |
| Longest calm spell (h) | 年最长静风 | 66.6 / 65.4 | 64.7 / 66.9 | 85.0 / 60.3 | 64.4 / 63.1 |
| Share of calm hours in spells ≥ 48 h | ≥ 48 h 静风占静风小时的比例 | 0.081 / 0.079 | 0.090 / 0.084 | 0.065 / 0.068 | 0.063 / 0.069 |
| Calm spells of 1–2 h per year | 1–2 h 静风次数 | 20.8 / 24.3 | 20.5 / 24.6 | 19.5 / 23.6 | 22.2 / 24.0 |
| Calm spells ≤ 6 h per year | ≤ 6 h 静风次数 | 60.7 / 67.6 | 59.8 / 67.8 | 62.9 / 65.5 | 62.4 / 68.1 |
| Std of hourly changes, vs real | 小时变化量标准差 | +1.6% | +2.6% | 0.0% | −0.5% |
| Skewness of hourly changes | 小时变化量偏度 | 0.394 / 0.347 | 0.406 / 0.352 | 0.420 / 0.340 | 0.350 / 0.336 |
| Large jumps up per year | 大步上涨 | 69.4 / 68.9 | 67.8 / 69.6 | 72.9 / 69.7 | 72.5 / 66.6 |
| Large jumps down per year | 大步下跌 | 38.1 / 39.1 | 36.7 / 39.8 | 35.0 / 39.8 | 43.4 / 36.8 |
| Large jumps down across 4.47 per year | 大步跌穿 4.47 | 3.522 / 4.666 | 3.498 / 4.739 | 3.496 / 4.856 | 3.598 / 4.386 |
| Large jumps up across 4.47 per year | 大步涨穿 4.47 | 8.804 / 9.405 | 8.568 / 9.443 | 9.988 / 8.979 | 8.992 / 9.469 |
| Variability 3–6 h, vs real | 3–6 h 波动 | +4.0% | +6.6% | +1.9% | −2.3% |
| Variability below 3 h, vs real | 3 h 以内波动 | −21.9% | −19.1% | −26.3% | −28.1% |
| Strong-wind events ≥ 12 h per year | ≥ 12 h 强风次数 | 25.0 / 25.7 | 25.0 / 25.8 | 28.5 / 26.3 | 23.6 / 25.2 |
| Longest strong wind (h) | 最长强风 | 58.2 / 60.2 | 59.7 / 60.5 | 47.5 / 69.2 | 58.4 / 55.7 |
| Annual GHI total, vs real | GHI 年总量 | 0.0% | 0.0% | 0.0% | 0.0% |
| Annual maximum GHI (W/m²) | GHI 年最大值 | 859.6 / 2081 | 860.5 / 2054 | 863.8 / 2138 | 855.2 / 2134 |
| Month blocks within tolerance at the first attempt | 月块首次在容差内的比例 | 0.481 | 0.494 | 0.435 | 0.462 |
| Attempts per month block | 每个月块的尝试次数 | 4.040 | 3.597 | 4.319 | 5.171 |
| Month blocks still outside after 50 attempts, per year | 50 次后仍超出的月块 | 0.183 | 0.118 | 0.127 | 0.388 |
