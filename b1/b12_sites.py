"""Other sites (pretraining of TopM / TopJ): NASA POWER csv -> 6-d sequences built exactly as for Kasso (make_seq -> add_derived with the
Kasso normalisers -> b2_real -> b3_real). Only hours up to 2020-12-31 are read. Clear sky = pvlib Ineichen at the hour midpoint."""
import glob
import os

import numpy as np

from b1.b2core import b2_real
from b1.b3core import b3_real
from b1.core import NIGHT, TRAIN_END, HOLD_END, train_seqs, add_derived

D = 'b1/multisite-power'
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


def build(S, st):
    assert S.t0 == np.datetime64('2005-01-01T00', 'h')
    tr = train_seqs(S, TRAIN_END)
    ho = train_seqs(S, HOLD_END, start='2019-01-01T00')
    for q in tr + ho:
        add_derived(q, st)
        b2_real(q, 'B')
        b3_real(q)
    return tr, ho
