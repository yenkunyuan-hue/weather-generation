"""yearly position of the real year among the pooled samples: python3 b1/b23_year.py NAME..."""
import json, sys
P = 'b1/out/b23/met/'
R = {int(k): v for k, v in json.load(open(P + '_real.json')).items()}
X = [o for n in sys.argv[1:] for o in json.load(open(P + f'wind_{n}.json'))]
K = ['sig', 'B+', 'B-', 'Xdn', 'Xup', 'e36', 'e3', 'intra', 'n48', 'longest', 'l12', 'l6', 'hw12', 'hwmax']
print('samples per year', len(X) / 21)
for k in K:
    q = []; out = []
    for y in range(2005, 2026):
        s = [o[k] for o in X if o['y'] == y]; r = R[y][k]
        q.append((sum(a < r - 1e-9 for a in s) + .5 * sum(abs(a - r) <= 1e-9 for a in s)) / len(s))
        if r < min(s) - 1e-9 or r > max(s) + 1e-9: out.append(f"{y}{'-' if r < min(s) else '+'}")
    print(k, 'below median', sum(a < .5 for a in q), 'train', sum(a < .5 for a in q[:14]), 'outside', out, '| q', ' '.join('%.2f' % a for a in q))
