"""The Kasso data, weights/data.pkl.gz (unpacked on first use).
  train, holdout   the training years and 2019-2020 as continuous runs of 6-day segments, 6 runs each, shifted by one day
  years            {2005 .. 2025: one calendar year of 366 days}
  norm             normalisers and quantile tables of the training years;  amp_norm: mean and std of the log amplitude;  bins: token bins
A run holds hourly v, ghi, cs (clear sky), time angles, and h[level] = means V, energies E, Ecs and the splits' distance from even (dw, dk);
given = spread of the daily means in every 6-day segment (wind, clearness); tok = the training tokens of every split."""
import gzip
import os
import pickle
import shutil
from types import SimpleNamespace

import numpy as np

from windgen.segments import CALM, WEIGHTS


def load():
    f = f'{WEIGHTS}/data.pkl'
    if not os.path.exists(f):
        tmp = f'{f}.{os.getpid()}'
        with gzip.open(f'{f}.gz', 'rb') as a, open(tmp, 'wb') as b:
            shutil.copyfileobj(a, b)
        os.replace(tmp, f)
    D = pickle.load(open(f, 'rb'))
    D['norm'] = SimpleNamespace(**D['norm'])
    return D


def six_day(v, ghi, cs, doya, t0, ndays):
    """hourly arrays -> what TopM and TopJ read: per 6-day segment mean and spread of the daily wind, the same for the clearness, calm
    quarter hours, hours inside the year, season; and the daily means."""
    n6 = len(v) // 144
    cal = np.arange(len(v)) < ndays * 24
    E, Ec = ghi.reshape(n6, 144).sum(1), cs.reshape(n6, 144).sum(1)
    Ed, Cd = ghi.reshape(-1, 24).sum(1), cs.reshape(-1, 24).sum(1)
    kd = np.where(Cd > 0, Ed / np.where(Cd > 0, Cd, 1), 0.)
    return dict(m6=v.reshape(n6, 144).sum(1) / 144, s6=v.reshape(-1, 24).mean(1).reshape(n6, 6).std(1), k6=np.where(Ec > 0, E / np.where(Ec > 0, Ec, 1), 0.),
                sk6=kd.reshape(n6, 6).std(1), ecs=Ec, days=(v.reshape(-1, 24).sum(1) / 24).reshape(n6, 6),
                calm=4 * ((v < CALM) & cal).reshape(n6, 144).sum(1).astype(float), hrs=cal.reshape(n6, 144).sum(1).astype(float),
                doy=doya[72::144][:n6].astype(float), t0=str(t0))


def six_day_of(q):
    return six_day(q['v'], q['ghi'], q['cs'], q['doya'], q['t0'], q.get('ndays', q['H'] // 24))
