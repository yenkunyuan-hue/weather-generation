"""Download NASA POWER hourly WS50M + GHI for every row of candidate-sites.csv.

Usage:  python download_power.py candidate-sites.csv out_dir
Hourly point data, WS50M (MERRA-2) and ALLSKY_SFC_SW_DWN (CERES SYN1deg),
2005-01-01 .. 2025-12-31, time standard UTC. One CSV per site: out_dir/<ring>_<name>.csv
Only the standard library is used. Existing complete files are skipped, so the script can be re-run.
"""
import csv, os, sys, time, urllib.parse, urllib.request

BASE = "https://power.larc.nasa.gov/api/temporal/hourly/point"
START, END = "20050101", "20251231"
EXPECTED_HOURS = 7670 * 24          # 2005-01-01 .. 2025-12-31 = 7670 days

def url(lat, lon):
    q = {"parameters": "WS50M,ALLSKY_SFC_SW_DWN", "community": "RE", "longitude": lon, "latitude": lat,
         "start": START, "end": END, "format": "CSV", "time-standard": "UTC"}
    return BASE + "?" + urllib.parse.urlencode(q)

def data_rows(text):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("YEAR"):
            return lines[i], lines[i + 1:]
    return None, []

def main(sites_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    report = []
    for r in csv.DictReader(open(sites_csv)):
        name = f"{r['ring']}_{r['name'].replace(' ', '_')}"
        path = os.path.join(out_dir, name + ".csv")
        if os.path.exists(path):
            head, rows = data_rows(open(path).read())
            if len(rows) == EXPECTED_HOURS:
                report.append((name, "already there", len(rows), 0)); continue
        text = None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url(r["lat"], r["lon"]), timeout=600) as resp:
                    text = resp.read().decode()
                break
            except Exception as e:                      # network error or HTTP 429 / 5xx: wait and retry
                print(name, "attempt", attempt + 1, "failed:", e); time.sleep(30 * (attempt + 1))
        if text is None:
            report.append((name, "FAILED", 0, 0)); continue
        head, rows = data_rows(text)
        missing = sum(1 for x in rows if "-999" in x)
        open(path, "w").write(text)
        report.append((name, "ok" if len(rows) == EXPECTED_HOURS else "WRONG LENGTH", len(rows), missing))
        print(report[-1], "| columns:", head)
        time.sleep(5)                                   # be polite to the server
    print("\nsite, status, hours (expected %d), rows with -999" % EXPECTED_HOURS)
    for x in report:
        print(*x, sep=", ")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
