"""Data of the training stages. Kasso: b4_prep + the z tokens of W3 / W4 / W5 (b6core.prep6). Other sites (only for the pretraining of
TopM / TopJ, b15_train): NASA POWER csv, hours before 2021 only -> the same sequences, with the Kasso normalisers and diurnal model.
python -m b1.b13_data NAME...   -> b1/out/b13/data/NAME.pkl   (reads b1/multisite-power/power_data/*_NAME.csv)"""
import os
import pickle
import sys

from b1.b12_sites import SiteSeries, build, site_file
from b1.b6core import WT, load_m, prep6, site_stats, z_seq
from b1.prep import OUT

ODIR = f'{OUT}/b13/data'
KASSO = 'Kasso'


def kasso_ref():
    from b1.b4_prep import load
    return prep6(load(), load_m('cpu'), site_stats())


def prep(name):
    from b1.b4_prep import load
    m, sst = load_m('cpu'), site_stats()
    S = SiteSeries(site_file(name))
    tr, ho = build(S, load()['st'])
    for q in tr + ho:
        q['b6'] = Z = z_seq(m, q, sst)
        for t, s in WT.items():
            q['b3']['tok'][t] = dict(x=Z[s]['z'], ok=Z[s]['ok'])
    os.makedirs(ODIR, exist_ok=True)
    tmp = f'{ODIR}/{name}.pkl.{os.getpid()}'
    pickle.dump(dict(name=name, meta=S.meta, tr=tr, ho=ho), open(tmp, 'wb'), protocol=4)
    os.replace(tmp, f'{ODIR}/{name}.pkl')
    print(name, 'tr', [q['H'] // 24 for q in tr], 'ho', [q['H'] // 24 for q in ho], S.meta, flush=True)


def load_site(name):
    if name == KASSO:
        d = kasso_ref()
        return dict(name=KASSO, tr=d['tr'], ho=d['ho'])
    return pickle.load(open(f'{ODIR}/{name}.pkl', 'rb'))


if __name__ == '__main__':
    for nm in sys.argv[1:]:
        prep(nm)
