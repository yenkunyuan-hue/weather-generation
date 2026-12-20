"""B13 multisite data for the modules below the daily mean (Kasso procedure, Kasso normalisers / bins / M).

Per site: the B12 SiteSeries (POWER csv, hours < 2021 only, pvlib Ineichen clear sky) -> train_seqs (6 phases of 2005-2018,
6 phases of 2019-2020) -> add_derived (Kasso stats) -> b2_real -> b3_real -> z tokens of W3 / W4 / W5 with the Kasso M
(b6 z_seq; M is part of the tokeniser and is never retrained) -> full sequences kept (hourly v / ghi / cs for DF3).

python -m b1.b13_data prep NAME...     -> b1/out/b13/data/NAME.pkl
python -m b1.b13_data verify           -> target_DK_Kasso.csv through this code vs the existing Kasso training data (6.2)
python -m b1.b13_data share            -> low-state share per site vs screening.csv calm_share (6.2)
"""
import csv
import json
import os
import pickle
import sys

import numpy as np

from b1.b12_sites import D, SiteSeries, all_sites, build, site_file
from b1.b6core import WT, load_m, z_seq
from b1.core import CALM
from b1.prep import OUT

ODIR = f'{OUT}/b13/data'
KASSO = 'Kasso'


def add_z(seqs, m, st):
    for q in seqs:
        Z = z_seq(m, q, st)
        q['b6'] = Z
        for t, s in WT.items():
            q['b3']['tok'][t] = dict(x=Z[s]['z'], ok=Z[s]['ok'])


def kasso_ref():
    """the existing Kasso training data (b6prep: same objects the B6 / B9 lower nets were trained on)."""
    from b1.b4_prep import load
    from b1.b6core import prep6, site_stats
    return prep6(load(), load_m('cpu'), site_stats())


def prep(name):
    from b1.b4_prep import load
    st = load()['st']
    m = load_m('cpu')
    from b1.b6core import site_stats
    sst = site_stats()
    f = f'{D}/power_data/target_DK_Kasso.csv' if name == KASSO else site_file(name)
    S = SiteSeries(f)
    tr, ho = build(S, st)
    from b1.b2core import b2_real
    from b1.b3core import b3_real
    from b1.prep import eval_seq
    yr = {}
    for Y in range(2005, 2021):                       # calendar years for p_V / p_V2 (2005-2018 train, 2019-2020 holdout)
        q = eval_seq(S, Y, st)
        b2_real(q, 'B')
        b3_real(q)
        yr[Y] = q
    add_z(tr + ho + list(yr.values()), m, sst)
    os.makedirs(ODIR, exist_ok=True)
    out = dict(name=name, meta=S.meta, tr=tr, ho=ho, yr=yr)
    tmp = f'{ODIR}/{name}.pkl.{os.getpid()}'
    pickle.dump(out, open(tmp, 'wb'), protocol=4)
    os.replace(tmp, f'{ODIR}/{name}.pkl')
    print(name, 'tr', [q['H'] // 24 for q in tr], 'ho', [q['H'] // 24 for q in ho], S.meta, flush=True)


def load_site(name):
    """Kasso -> the existing training data (tr, ho of b6prep), anything else -> the B13 pkl."""
    if name == KASSO:
        d = kasso_ref()
        yr = dict(zip(d['yr_tr_years'] + [2019, 2020], d['yr_tr'] + d['yr_ho']))
        return dict(name=KASSO, tr=d['tr'], ho=d['ho'], yr=yr)
    return pickle.load(open(f'{ODIR}/{name}.pkl', 'rb'))


def _cmp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float('inf')
    return float(np.abs(a - b).max()) if a.size else 0.


def verify():
    """6.2: Kasso through this code (target csv) vs the existing training arrays, item by item."""
    from b1.b2_df import targets
    from b1.b6core import LOW_TYPES
    ref = kasso_ref()
    new = pickle.load(open(f'{ODIR}/{KASSO}.pkl', 'rb'))
    R = {}
    for nm in ('tr', 'ho'):
        worst = {}
        for qa, qb in zip(new[nm], ref[nm]):
            assert qa['H'] == qb['H'] and qa['t0'] == qb['t0']
            items = dict(v=(qa['v'], qb['v']), ghi=(qa['ghi'], qb['ghi']), cs_rel=(qa['cs'] / np.maximum(qb['cs'], 1e-9) * (qb['cs'] > 0),
                                                                                     (qb['cs'] > 0).astype(float)),
                         given=(qa['given'], qb['given']), knob=(qa['knob'], qb['knob']))
            for K in (144, 24, 12, 6, 3):
                for c in ('V', 'E'):
                    items[f'h{K}{c}'] = (qa['h'][K][c], qb['h'][K][c])
            for t in LOW_TYPES:
                da, db = qa['b3']['tok'][t], qb['b3']['tok'][t]
                items[f'tok_{t}_ok'] = (da['ok'], db['ok'])
                for k in da:
                    if k != 'ok' and k in db:
                        items[f'tok_{t}_{k}'] = (np.where(db['ok'], da[k], 0), np.where(db['ok'], db[k], 0))
            items['A6'] = (qa['b3']['A6'], qb['b3']['A6'])
            items['b2A6'] = (qa['b2']['A6'], qb['b2']['A6'])
            ta = targets(qa['v'], qa['ghi'], qa['cs'], qa['h'][3]['V'], qa['h'][3]['E'], qa['h'][3]['Ecs'])
            tb = targets(qb['v'], qb['ghi'], qb['cs'], qb['h'][3]['V'], qb['h'][3]['E'], qb['h'][3]['Ecs'])
            items['df_target_d'], items['df_target_k'] = (ta[0], tb[0]), (ta[1], tb[1])
            items['state3'] = ((qa['h'][3]['V'] < CALM), (qb['h'][3]['V'] < CALM))
            for k, (a, b) in items.items():
                worst[k] = max(worst.get(k, 0.), _cmp(a, b))
        R[nm] = worst
    worst = {}
    for Y, qb in zip(ref['yr_tr_years'] + [2019, 2020], ref['yr_tr'] + ref['yr_ho']):
        qa = new['yr'][Y]
        for k, (a, b) in dict(v=(qa['v'], qb['v']), h3V=(qa['h'][3]['V'], qb['h'][3]['V']), given=(qa['given'], qb['given']),
                              knob=(qa['knob'], qb['knob']), doya=(qa['doya'], qb['doya'])).items():
            worst[k] = max(worst.get(k, 0.), _cmp(a, b))
    R['calendar_years'] = worst
    json.dump(R, open(f'{OUT}/b13/verify.json', 'w'), indent=1)
    for nm in R:
        bad = {k: v for k, v in R[nm].items() if v > 1e-6}
        print(nm, 'items', len(R[nm]), 'max diff overall', max(R[nm].values()), 'items > 1e-6:', bad, flush=True)


def share():
    scr = {r['name']: r for r in csv.DictReader(open(f'{D}/screening.csv'))}
    key = lambda n: next((k for k in scr if k == n or k.split('_', 1)[-1] == n), None)
    R = {}
    for nm in [KASSO] + all_sites():
        d = pickle.load(open(f'{ODIR}/{nm}.pkl', 'rb'))
        q = d['tr'][0]
        low3 = float((q['h'][3]['V'] < CALM).mean())
        calm_h = float((q['v'] < CALM).mean())
        k = key(nm) if nm != KASSO else key('DK_Kasso') or key('target_DK_Kasso')
        R[nm] = dict(low3h_share=low3, calm_hour_share_train=calm_h, screening_calm_share=float(scr[k]['calm_share']) if k else None)
    json.dump(R, open(f'{OUT}/b13/share.json', 'w'), indent=1)
    for nm, r in R.items():
        print(nm, r, flush=True)


if __name__ == '__main__':
    os.makedirs(f'{OUT}/b13', exist_ok=True)
    if sys.argv[1] == 'prep':
        for nm in sys.argv[2:]:
            prep(nm)
    elif sys.argv[1] == 'verify':
        verify()
    elif sys.argv[1] == 'share':
        share()
