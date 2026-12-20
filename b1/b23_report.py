"""Assemble b1/out/b23/full.md (answers on top, then tables cut from tables.md / yearly csv). stdlib."""
import csv, json
O = 'b1/out/b23/'
T = open(O + 'tables.md').read().split('\n')
def cut(h, n=None):
    i = next(k for k, l in enumerate(T) if l.startswith(h)); j = next((k for k in range(i + 1, len(T)) if T[k].startswith('#')), len(T))
    return '\n'.join(T[i:j]).rstrip()
def cuts(h, nth):
    I = [k for k, l in enumerate(T) if l.startswith(h)]; i = I[nth]; j = next((k for k in range(i + 1, len(T)) if T[k].startswith('#')), len(T)); return '\n'.join(T[i:j]).rstrip()
R = json.load(open(O + 'met/_real.json'))
def near():
    D = {}
    for r in ('rtail', 'rm1'):
        for x in csv.DictReader(open(O + f'yearly_{r}.csv')):
            if x['metric'] in ('near1', 'near2'): D[r, x['metric'], x['year']] = x
    L = ['| 年 | 源年最长 lull 的月份 | 源年 (h) | R-tail ±1 月：均值 [p10–p90] | 真实分位 | R-tail ±2 月 | 真实分位 | R-m1 ±1 月 | 真实分位 | R-m1 ±2 月 | 真实分位 |', '|' + '---|' * 11]
    for y in map(str, range(2005, 2026)):
        c = [y + ('' if int(y) < 2019 else '*'), str(int(R[y]['mlong']) + 1), f"{float(D['rtail', 'near1', y]['source']):.0f}"]
        for r in ('rtail', 'rm1'):
            for k in ('near1', 'near2'):
                x = D[r, k, y]; c += [f"{float(x['mean']):.0f} [{float(x['p10']):.0f}–{float(x['p90']):.0f}]", f"{float(x['quantile']):.2f}"]
        L.append('| ' + ' | '.join(c) + ' |')
    return '\n'.join(L)
A = open(O + 'answers.md').read()
out = [A, '\n---\n\n# 附表\n\n## A. seed 表\n\n' + cut('### 全部 21 年'), cut('### 训练年'), cut('### holdout'), cut('### 评估年'), cut('### F-eL + A_r 减其他列'), cut('## 2.4'),
       '## B. 源年最长 lull 所在月附近的最长 lull（* = 非训练年；每年 51 样本）\n\n' + near(), '## C. 真实值在 51 个样本里的位置\n', cut('### 分位汇总（rtail'), cut('### 分位汇总（rm1'),
       '## D. 训练年和非训练年\n', cuts('## 3.4', 0), cuts('## 3.4', 1), '## E. 卡住的月块\n', cuts('## 卡住', 0), cuts('## 卡住', 1),
       '\n## F. 逐年逐指标表\n\n全部在 tables.md（3.2 两节）和 yearly_rtail.csv / yearly_rm1.csv；多样性全表在 div.md / div.csv；晴空比在 k.md。\n']
open(O + 'full.md', 'w').write('\n\n'.join(out) + '\n')
print(len('\n\n'.join(out).split('\n')))
