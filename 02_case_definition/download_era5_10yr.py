import urllib.parse
from pathlib import Path
import requests
import cdsapi

# 1. Extract remaining part of Gogorenko & Nemchenko (2026)
txt_g = Path("01_literature/Ref2026_01_extracted.txt").read_text(encoding="utf-8", errors="ignore")
print("=== GOGORENKO & NEMCHENKO (2026) RESULTS & TRENDS (29000..end) ===")
print(txt_g[29000:39000])

# 2. Query OpenAlex for medium-speed 4-stroke marine engine CAC specs (Wartsila 32/34DF, MAN 32/44CR)
print("\n=== MEDIUM-SPEED MARINE CAC SPECS SEARCH (OpenAlex) ===")
for q in [
    "Wartsila 32 charge air temperature pressure",
    "MAN 32/44CR charge air cooler",
    "medium-speed marine diesel two-stage turbocharging charge air cooler",
]:
    r = requests.get(f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page=3", timeout=15)
    for w in (r.json().get("results", []) if r.status_code == 200 else []):
        print(f"  [{w.get('publication_year')}] {w.get('doi')} | {str(w.get('title'))[:75]}")

# 3. Resumable adaptive 10-year hourly ERA5 download (2016-2025, offshore Bonny 4.25 N, 7.00 E)
c = cdsapi.Client()
out_dir = Path("02_case_definition/era5_raw")

def fetch_period(year, months, tag):
    out_nc = out_dir / f"era5_bonny_{tag}.nc"
    if out_nc.exists() and out_nc.stat().st_size > 10000:
        print(f"[SKIP] {out_nc.name} ({out_nc.stat().st_size} bytes)")
        return True
    print(f"[FETCH] {tag} (months {months[0]}..{months[-1]})...", flush=True)
    try:
        c.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": ["reanalysis"],
                "variable": ["2m_temperature", "2m_dewpoint_temperature", "surface_pressure", "sea_surface_temperature"],
                "year": [str(year)],
                "month": months,
                "day": [f"{d:02d}" for d in range(1, 32)],
                "time": [f"{h:02d}:00" for h in range(24)],
                "data_format": "netcdf",
                "area": [4.30, 6.95, 4.20, 7.05],
            },
            str(out_nc),
        )
        print(f"[OK] {out_nc.name} ({out_nc.stat().st_size} bytes)", flush=True)
        return True
    except Exception as ex:
        if "403" in str(ex) or "cost limits" in str(ex).lower():
            print(f"[403 SPLIT] {tag} exceeded CDS cost limit -> splitting...", flush=True)
            return False
        raise

all_months = [f"{m:02d}" for m in range(1, 13)]
use_halves = False
for yr in range(2016, 2026):
    if not use_halves:
        ok = fetch_period(yr, all_months, f"{yr}")
        if ok:
            continue
        use_halves = True
    # Try 6-month halves
    h1_ok = fetch_period(yr, all_months[:6], f"{yr}_H1")
    h2_ok = fetch_period(yr, all_months[6:], f"{yr}_H2")
    if not (h1_ok and h2_ok):
        # Fallback to 3-month quarters if needed
        for qi, qm in enumerate([all_months[0:3], all_months[3:6], all_months[6:9], all_months[9:12]], 1):
            if not fetch_period(yr, qm, f"{yr}_Q{qi}"):
                raise RuntimeError(f"Even 3-month chunk {yr}_Q{qi} exceeded CDS limit")

print("ALL 10 YEARS (2016-2025) ERA5 DOWNLOAD COMPLETE!")
