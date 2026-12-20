"""B12 multisite data: per-site 6-d sequences built with exactly the Kasso procedure (make_seq -> add_derived with the
Kasso stats -> b2_real -> b3_real). Only hours up to 2020-12-31 are ever read from the csv files.
Clear sky = pvlib Ineichen at the hour midpoint (the same as the existing Kasso clear-sky array, checked in b12_check).

python -m b1.b12_sites prep NAME...      -> b1/out/b12/site_NAME.pkl  (tr = 6 phases of 2005-2018, ho = 6 phases of 2019-2020)
python -m b1.b12_sites verify            -> runs target_DK_Kasso.csv through the same code and compares with the Kasso arrays
python -m b1.b12_sites bins              -> b1/out/b12_bins_outer.json (share of top tokens in the outermost Kasso bins)
"""
import csv
import glob
import json
import os
import pickle
import sys

import numpy as np

from b1.b2core import b2_real
from b1.b3core import b3_real, targets_np
from b1.core import NIGHT, TRAIN_END, HOLD_END, make_seq, train_seqs, add_derived
from b1.prep import OUT

D = 'b1/multisite-power'
ODIR = f'{OUT}/b12'
TOPT = ['T1', 'T2', 'T3', 'T4', 'S5']
LAST = np.datetime64('2021-01-01T00', 'h')      # nothing at or after this hour is read

GROUPS = {
    'N8': ['DK_North_Jutland', 'DK_West_Jutland', 'DK_Djursland', 'DK_Zealand', 'DE_Schleswig-Holstein_west',
           'DE_Lower_Saxony_north', 'SE_Skane', 'NL_Groningen'],
    'S4': ['UK_Humber', 'FR_Normandy', 'PL_Masuria', 'IE_Donegal'],
    'C8': ['DE_Eifel', 'DE_Saxony-Anhalt', 'DE_Franconia', 'CZ_Bohemia', 'NO_Lista', 'SE_Kalmar', 'SE_Uppland', 'FI_southwest'],
    'F8': ['ES_Ebro_valley', 'ES_Galicia', 'ES_La_Mancha', 'FR_Languedoc', 'IT_Po_valley', 'GR_Evia', 'RO_Dobrogea', 'NO_Finnmark'],
}
GROUPS['N10'] = GROUPS['N8'] + ['DK_Funen', 'DE_Mecklenburg']
GROUPS['S8'] = GROUPS['S4'] + ['UK_Aberdeenshire', 'NL_Zeeland', 'LT_west', 'FR_Brittany']
GROUPS['S16'] = GROUPS['S8'] + ['UK_East_Anglia', 'UK_Northumberland', 'UK_Galloway', 'UK_Cornwall', 'IE_Wexford', 'PL_Kuyavia',
                                'EE_west', 'FR_Picardy']
GROUPS['S23'] = GROUPS['S16'] + ['UK_Caithness', 'UK_Mid_Wales', 'IE_Mayo', 'PL_West_Pomerania', 'PL_Slupsk', 'LV_Kurzeme', 'SE_Gotland']
GROUPS['N10+S23'] = GROUPS['N10'] + GROUPS['S23']
GROUPS['ALL'] = GROUPS['N10'] + GROUPS['S23'] + GROUPS['C8'] + GROUPS['F8'] + ['DE_Lusatia', 'SE_Vastergotland', 'NO_Bergen_region']


def all_sites():
    return sorted(set(GROUPS['ALL']))


def site_file(name):
    fs = [f for f in glob.glob(f'{D}/power_data/*_{name}.csv') if os.path.basename(f).split('_', 1)[1][:-4] == name]
    assert len(fs) == 1, (name, fs)
    return fs[0]


def read_site(f):
    """-> t0, v, ghi_raw, lat, lon, alt for hours < 2021-01-01 only."""
    lat = lon = alt = None
    rows = []
    with open(f) as fh:
        hdr = True
        for line in fh:
            if hdr:
                if line.startswith('Location:'):
                    p = line.split()
                    lat, lon = float(p[2]), float(p[4])
                elif line.startswith('Elevation'):
                    alt = float(line.split('=')[-1].split()[0])
                elif line.startswith('YEAR,'):
                    cols = line.strip().split(',')
                    hdr = False
                continue
            x = line.strip().split(',')
            if int(x[0]) >= 2021:
                break
            rows.append([float(a) for a in x])
    A = np.array(rows)
    c = {k: A[:, i] for i, k in enumerate(cols)}
    t0 = np.datetime64(f'{int(c["YEAR"][0]):04d}-{int(c["MO"][0]):02d}-{int(c["DY"][0]):02d}T{int(c["HR"][0]):02d}', 'h')
    t = t0 + np.arange(len(A)).astype('timedelta64[h]')
    tt = (np.array([f'{int(y):04d}-{int(m):02d}-{int(d):02d}' for y, m, d in zip(c['YEAR'], c['MO'], c['DY'])],
                   dtype='datetime64[h]') + c['HR'].astype(int).astype('timedelta64[h]'))
    assert (tt == t).all() and t[-1] < LAST
    assert (c['WS50M'] > -900).all() and (c['ALLSKY_SFC_SW_DWN'] > -900).all()
    return t0, c['WS50M'], c['ALLSKY_SFC_SW_DWN'], lat, lon, alt


def clearsky(t0, n, lat, lon, alt):
    import pandas as pd
    import pvlib
    loc = pvlib.location.Location(lat, lon, tz='UTC', altitude=alt)
    times = pd.date_range(str(t0), periods=n, freq='h', tz='UTC') + pd.Timedelta(minutes=30)
    return loc.get_clearsky(times, model='ineichen')['ghi'].values


class SiteSeries:
    """same interface as b1.core.Series (t0, v, ghi, cs, at, span), built from a POWER csv (hours < 2021 only)."""

    def __init__(self, f):
        self.t0, v, g, lat, lon, alt = read_site(f)
        c = clearsky(self.t0, len(v), lat, lon, alt)
        self.v = v.astype(np.float64)
        day = c > NIGHT
        self.cs = np.where(day, c, 0.)
        self.ghi = np.where(day, np.clip(g, 0, None), 0.)
        self.meta = dict(lat=lat, lon=lon, alt=alt)

    def at(self, t):
        return int((np.datetime64(t, 'h') - self.t0).astype(int))

    def span(self, a, b, pad=False):
        assert b <= len(self.v)
        return [x[a:b].copy() for x in (self.v, self.ghi, self.cs)]


KEEP = ('t0', 'H', 'h', 'given', 'knob', 'doya', 'hoda', 'doyi', 'run')


def strip(q):
    o = {k: q[k] for k in KEEP}
    b = q['b3']
    o['b3'] = dict(g=b['g'], tau=b['tau'], sig=b['sig'], A6=b['A6'], A3=b['A3'], cn=b['cn'], Ntot=b['Ntot'],
                   tok={t: b['tok'][t] for t in TOPT})
    return o


def build(S, st):
    assert S.t0 == np.datetime64('2005-01-01T00', 'h')
    tr = train_seqs(S, TRAIN_END)
    ho = train_seqs(S, HOLD_END, start='2019-01-01T00')
    for q in tr + ho:
        add_derived(q, st)
        b2_real(q, 'B')
        b3_real(q)
    return tr, ho


def prep(name):
    from b1.b4_prep import load
    st = load()['st']
    S = SiteSeries(site_file(name))
    tr, ho = build(S, st)
    os.makedirs(ODIR, exist_ok=True)
    out = dict(name=name, meta=S.meta, tr=[strip(q) for q in tr], ho=[strip(q) for q in ho])
    tmp = f'{ODIR}/site_{name}.pkl.{os.getpid()}'
    pickle.dump(out, open(tmp, 'wb'), protocol=4)
    os.replace(tmp, f'{ODIR}/site_{name}.pkl')
    print(name, 'tr', [q['H'] // 24 for q in tr], 'ho', [q['H'] // 24 for q in ho], S.meta, flush=True)


def load_site(name):
    return pickle.load(open(f'{ODIR}/site_{name}.pkl', 'rb'))


def verify():
    """target_DK_Kasso.csv through this code vs the existing Kasso sequences (tokens, given, knob, hk)."""
    from b1.b4_prep import load
    d = load()
    S = SiteSeries(f'{D}/power_data/target_DK_Kasso.csv')
    tr, ho = build(S, d['st'])
    R = {}
    for nm, A, B in (('tr', tr, d['tr']), ('ho', ho, d['ho'])):
        r = {}
        for p, (qa, qb) in enumerate(zip(A, B)):
            assert qa['H'] == qb['H'] and qa['t0'] == qb['t0']
            dd = dict(given=np.abs(qa['given'] - qb['given']).max(), knob=np.abs(qa['knob'] - qb['knob']).max(),
                      V144=np.abs(qa['h'][144]['V'] - qb['h'][144]['V']).max(),
                      k144=np.abs(qa['h'][144]['E'] / np.maximum(qa['h'][144]['Ecs'], 1e-9)
                                  - qb['h'][144]['E'] / np.maximum(qb['h'][144]['Ecs'], 1e-9)).max(),
                      Ecs144_rel=np.abs(qa['h'][144]['Ecs'] / np.maximum(qb['h'][144]['Ecs'], 1e-9) - 1).max(),
                      tau=np.abs(qa['b3']['tau'] - qb['b3']['tau']).max(), sig=np.abs(qa['b3']['sig'] - qb['b3']['sig']).max())
            r[p] = {k: float(v) for k, v in dd.items()}
        R[nm] = r
    json.dump(R, open(f'{OUT}/b12_verify.json', 'w'), indent=1)
    for nm in R:
        print(nm, {k: max(R[nm][p][k] for p in R[nm]) for k in R[nm][0]}, flush=True)


def bins_outer():
    from b1.b4_prep import load
    d = load()
    bins = d['bins3']
    R = {}

    def share(seqs):
        out = {}
        for t in TOPT[:4]:
            cs = []
            for q in seqs:
                dd = q['b3']['tok'][t]
                i = np.nonzero(dd['ok'])[0]
                c, f = targets_np(bins, t, dd, i)
                cs.append(np.asarray(c))
            c = np.concatenate(cs)
            nb = int(c.max()) + 1 if len(c) else 32
            out[t] = dict(lo=float((c == 0).mean()), hi=float((c == 31).mean()), n=len(c))
        out['mean_lo_hi'] = float(np.mean([out[t]['lo'] + out[t]['hi'] for t in TOPT[:4]]))
        return out
    R['Kasso'] = share(d['tr'])
    for nm in all_sites():
        R[nm] = share(load_site(nm)['tr'])
    json.dump(R, open(f'{OUT}/b12_bins_outer.json', 'w'), indent=1)
    for k, v in R.items():
        print(k, round(v['mean_lo_hi'], 4), {t: (round(v[t]['lo'], 4), round(v[t]['hi'], 4)) for t in TOPT[:4]})


if __name__ == '__main__':
    if sys.argv[1] == 'prep':
        for nm in sys.argv[2:]:
            prep(nm)
    elif sys.argv[1] == 'verify':
        verify()
    elif sys.argv[1] == 'bins':
        bins_outer()
