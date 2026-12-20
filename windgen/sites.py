"""The 52 other sites on which TopM and TopJ are pretrained (sites/sites.csv; NASA POWER, hourly wind at 50 m and GHI, UTC).
python -m windgen.sites download            -> sites/power/NAME.csv (files that are there are skipped, so it can be run again)
python -m windgen.sites prepare [NAME ...]  -> sites/daily/NAME.pkl (CPU): what TopM and TopJ read; only hours up to 2020-12-31 are used"""
import csv
import os
import pickle
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

from windgen.data import six_day
from windgen.segments import NIGHT

DIR = 'sites'
ROWS = list(csv.DictReader(open(f'{DIR}/sites.csv')))
SITES = [r['name'] for r in ROWS]                # the order is the order of the site embeddings


def download():
    for r in ROWS:
        f = f'{DIR}/power/{r["name"]}.csv'
        if os.path.exists(f):
            continue
        q = dict(parameters='WS50M,ALLSKY_SFC_SW_DWN', community='RE', longitude=r['lon'], latitude=r['lat'], start='20050101', end='20201231',
                 format='CSV')
        q['time-standard'] = 'UTC'
        url = 'https://power.larc.nasa.gov/api/temporal/hourly/point?' + urllib.parse.urlencode(q)
        for k in range(5):
            try:
                text = urllib.request.urlopen(url, timeout=600).read().decode()
                break
            except OSError as e:                 # network error or HTTP 429 / 5xx: wait and try again
                print(r['name'], 'attempt', k + 1, 'failed:', e, flush=True)
                time.sleep(30 * (k + 1))
        else:
            sys.exit(f'{r["name"]}: download failed')
        os.makedirs(f'{DIR}/power', exist_ok=True)
        open(f, 'w').write(text)
        print(r['name'], len(text.splitlines()), 'lines', flush=True)
        time.sleep(5)


def read(name):
    """-> hourly wind, GHI, clear-sky GHI (pvlib, Ineichen, middle of the hour) from 2005-01-01 to 2020-12-31."""
    import pandas as pd
    import pvlib
    rows, cols = [], None
    for line in open(f'{DIR}/power/{name}.csv'):
        if cols is None:
            p = line.split()
            if line.startswith('Location:'):
                lat, lon = float(p[2]), float(p[4])
            elif line.startswith('Elevation'):
                alt = float(line.split('=')[-1].split()[0])
            elif line.startswith('YEAR,'):
                cols = line.strip().split(',')
            continue
        x = line.strip().split(',')
        if int(x[0]) >= 2021:
            break
        rows.append([float(a) for a in x])
    A = dict(zip(cols, np.array(rows).T))
    t = pd.date_range('2005-01-01', '2020-12-31T23', freq='h', tz='UTC')
    assert all((A[c] == getattr(t, k)).all() for c, k in (('YEAR', 'year'), ('MO', 'month'), ('DY', 'day'), ('HR', 'hour'))), f'{name}: hours missing'
    v, g = A['WS50M'], A['ALLSKY_SFC_SW_DWN']
    assert (v > -900).all() and (g > -900).all(), f'{name}: missing values'
    cs = pvlib.location.Location(lat, lon, tz='UTC', altitude=alt).get_clearsky(t + pd.Timedelta(minutes=30), model='ineichen')['ghi'].values
    return v, np.where(cs > NIGHT, np.clip(g, 0, None), 0.), np.where(cs > NIGHT, cs, 0.)


def prepare(name):
    """six runs of 6-day segments for training (2005-2018) and for holdout (2019-2020), shifted by one day each."""
    X, o, t00 = read(name), dict(name=name), np.datetime64('2005-01-01T00', 'h')
    for part, a, b in (('train', '2005', '2019'), ('holdout', '2019', '2021')):
        o[part] = []
        for p in range(6):
            t0, end = np.datetime64(f'{a}-01-01T00', 'h') + 24 * p, np.datetime64(f'{b}-01-01T00', 'h')
            nd = int((end - t0).astype(int)) // 144 * 6
            t = t0 + np.arange(nd * 24)
            y = t.astype('datetime64[Y]')
            y0, y1 = y.astype('datetime64[h]'), (y + 1).astype('datetime64[h]')
            season = 2 * np.pi * ((t - y0).astype(np.float64) / (y1 - y0).astype(np.float64))
            i = int((t0 - t00).astype(int))
            o[part].append(six_day(*(x[i:i + nd * 24] for x in X), season, t0, nd))
    os.makedirs(f'{DIR}/daily', exist_ok=True)
    pickle.dump(o, open(f'{DIR}/daily/{name}.pkl', 'wb'))
    print(name, 'segments', [len(s['m6']) for s in o['train'] + o['holdout']], flush=True)


def load_site(name):
    return pickle.load(open(f'{DIR}/daily/{name}.pkl', 'rb'))


if __name__ == '__main__':
    if sys.argv[1] == 'download':
        download()
    elif sys.argv[1] == 'prepare':
        for n in sys.argv[2:] or SITES:
            prepare(n)
