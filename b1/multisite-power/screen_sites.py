"""Screen the downloaded NASA POWER sites against the target site (first row of the site list).

Usage:  python3 screen_sites.py candidate-sites.csv power_data screening.csv
Reads only; writes one file (the output csv). Standard library only.
"""
import csv, datetime, math, os, sys

U = 4.47                                  # calm threshold, m/s

def load(path):
    ws, ghi = [], []; iw = ig = None
    with open(path) as f:
        for line in f:
            if iw is None:
                if line.startswith("YEAR"):
                    h = line.strip().split(","); iw = h.index("WS50M"); ig = h.index("ALLSKY_SFC_SW_DWN")
                    first = None
                continue
            p = line.split(",")
            if first is None: first = tuple(int(x) for x in p[:4])
            ws.append(float(p[iw])); ghi.append(float(p[ig]))
    return first, ws, ghi

def mean(x): return sum(x) / len(x)
def corr(a, b):
    ma, mb = mean(a), mean(b); sa = sb = sab = 0.0
    for x, y in zip(a, b):
        dx, dy = x - ma, y - mb; sa += dx * dx; sb += dy * dy; sab += dx * dy
    return sab / math.sqrt(sa * sb) if sa > 0 and sb > 0 else float("nan")
def runs(mask):                            # list of (start, length) of True runs
    out = []; s = None
    for i, m in enumerate(mask):
        if m and s is None: s = i
        elif not m and s is not None: out.append((s, i - s)); s = None
    if s is not None: out.append((s, len(mask) - s))
    return out

def site_stats(ws, ghi, d0):
    n = len(ws); nd = n // 24; ny = nd / 365.25
    days = [d0 + datetime.timedelta(days=i) for i in range(nd)]
    md = [mean(ws[i * 24:(i + 1) * 24]) for i in range(nd)]
    m3 = [mean(ws[i * 3:(i + 1) * 3]) for i in range(n // 3)]
    calm = [v < U for v in ws]; rr = runs(calm); ncalm = sum(calm)
    s = {}
    s["mean_ws"] = mean(ws); s["calm_share"] = ncalm / n
    s["lulls48_per_yr"] = sum(1 for _, L in rr if L >= 48) / ny
    s["lulls72_per_yr"] = sum(1 for _, L in rr if L >= 72) / ny
    s["calm_in_lull24"] = sum(L for _, L in rr if L >= 24) / max(ncalm, 1)
    s["calm_in_lull48"] = sum(L for _, L in rr if L >= 48) / max(ncalm, 1)
    low3 = [v < U for v in m3]; a = sum(1 for i in range(len(low3) - 1) if low3[i]); b = sum(1 for i in range(len(low3) - 1) if low3[i] and low3[i + 1])
    s["p_stay_low_3h"] = b / a if a else float("nan")
    s["days_lt447_per_yr"] = sum(1 for v in md if v < U) / ny
    s["days_lt3_per_yr"] = sum(1 for v in md if v < 3.0) / ny
    s["pairs_lt3_per_yr"] = sum(1 for i in range(nd - 1) if md[i] < 3.0 and md[i + 1] < 3.0) / ny
    s["min_daily"] = min(md)
    mon = [[] for _ in range(12)]
    for d, v in zip(days, md): mon[d.month - 1].append(v)
    mm = [mean(x) for x in mon]
    s["season_amp"] = (mean([mm[11], mm[0], mm[1]]) - mean([mm[5], mm[6], mm[7]])) / s["mean_ws"]
    hh = [0.0] * 24
    for i, v in enumerate(ws): hh[i % 24] += v
    hh = [x / nd for x in hh]
    s["diurnal_amp"] = (max(hh) - min(hh)) / s["mean_ws"]; s["hour_of_max_utc"] = hh.index(max(hh))
    s["ghi_mean_wm2"] = mean(ghi)
    gh = [0.0] * 24
    for i, v in enumerate(ghi): gh[i % 24] += v
    s["ghi_peak_hour_utc"] = gh.index(max(gh))
    anom = [v - mm[d.month - 1] for d, v in zip(days, md)]     # daily mean minus the site's own monthly climatology
    long_lull = [False] * n
    for st, L in rr:
        if L >= 48:
            for i in range(st, st + L): long_lull[i] = True
    return s, md, anom, calm, long_lull

def main(sites_csv, data_dir, out_csv):
    rows = list(csv.DictReader(open(sites_csv)))
    res = []; tgt = None
    for r in rows:
        name = f"{r['ring']}_{r['name'].replace(' ', '_')}"
        first, ws, ghi = load(os.path.join(data_dir, name + ".csv"))
        assert first[3] == 0 and len(ws) % 24 == 0, (name, first, len(ws))
        d0 = datetime.date(first[0], first[1], first[2])
        s, md, anom, calm, ll = site_stats(ws, ghi, d0)
        s["bad_values"] = sum(1 for v in ws if v < 0) + sum(1 for v in ghi if v < 0)
        cur = dict(name=name, ring=r["ring"], km=int(r["km_from_Kasso"]), lat=r["lat"], lon=r["lon"], hours=len(ws), s=s, md=md, anom=anom, calm=calm, ws=ws)
        if tgt is None: tgt = dict(cur, ll=ll)
        n = min(len(anom), len(tgt["anom"]))
        s["r_day_raw"] = corr(md[:n], tgt["md"][:n])
        s["r_day_anom"] = corr(anom[:n], tgt["anom"][:n])
        k = n // 6
        s["r_6d_anom"] = corr([mean(anom[i * 6:(i + 1) * 6]) for i in range(k)], [mean(tgt["anom"][i * 6:(i + 1) * 6]) for i in range(k)])
        idx = [i for i, m in enumerate(tgt["ll"]) if m and i < len(calm)]
        s["calm_when_target_in_lull48"] = sum(1 for i in idx if calm[i]) / max(len(idx), 1)
        s["lull_lift"] = s["calm_when_target_in_lull48"] / s["calm_share"] if s["calm_share"] > 0 else float("nan")
        res.append(cur); print("done", name, flush=True)
    # near-duplicate check: daily-mean correlation > 0.995 between any two sites (same grid cell)
    dup = []
    for i in range(len(res)):
        for j in range(i + 1, len(res)):
            c = corr(res[i]["md"], res[j]["md"])
            if c > 0.995: dup.append((res[i]["name"], res[j]["name"], round(c, 4)))
    keys = ["mean_ws", "calm_share", "lulls48_per_yr", "lulls72_per_yr", "calm_in_lull24", "calm_in_lull48", "p_stay_low_3h",
            "days_lt447_per_yr", "days_lt3_per_yr", "pairs_lt3_per_yr", "min_daily", "season_amp", "diurnal_amp", "hour_of_max_utc",
            "ghi_mean_wm2", "ghi_peak_hour_utc", "r_day_raw", "r_day_anom", "r_6d_anom", "calm_when_target_in_lull48", "lull_lift", "bad_values"]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "ring", "km", "lat", "lon", "hours"] + keys)
        for c in res: w.writerow([c["name"], c["ring"], c["km"], c["lat"], c["lon"], c["hours"]] + [round(c["s"][k], 4) for k in keys])
    print("\n" + open(out_csv).read())
    print("near-duplicate pairs (daily-mean correlation > 0.995):", dup if dup else "none")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
