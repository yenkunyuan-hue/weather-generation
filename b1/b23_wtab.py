"""print means of wind_* files: python3 b1/b23_wtab.py NAME..."""
import json, sys
P = 'b1/out/b23/met/'
R = {int(k): v for k, v in json.load(open(P + '_real.json')).items()}
rel = {'intra', 'sig', 'e36', 'e3', 'W3', 'W4', 'W5'}
import os
X = [json.load(open(P + (f'wind_{n}.json' if os.path.exists(P + f'wind_{n}.json') else f'{n}.json'))) for n in sys.argv[1:]]
print('metric real', *sys.argv[1:])
for k in ['intra', 'sig', 'skew', 'B+', 'B-', 'Xdn', 'Xup', 'e36', 'e3', 'W3', 'W4', 'W5', 'n48', 'longest', 'c48', 'l12', 'l6', 'hw12', 'hwmax']:
    print(k, '-' if k in rel else round(sum(o[k] for o in R.values()) / 21, 3), *[round(sum((100 * (o[k] / R[o['y']][k] - 1) if k in rel else o[k]) for o in x) / len(x), 3) for x in X])
