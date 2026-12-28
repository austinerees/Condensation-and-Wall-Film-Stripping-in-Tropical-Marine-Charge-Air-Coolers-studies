"""
Process 10-year (2016-2025) hourly ERA5 Offshore Bonny (4.25 N, 7.00 E) dataset
into marine CAC psychrometric & tropical condensation risk statistics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "08_postprocessing"))
from cacpost.psychrometrics import dew_point_hw, humidity_ratio_sat_hw


def load_era5_bonny(raw_dir: Path = REPO_ROOT / "02_case_definition/era5_raw") -> pd.DataFrame:
    files = sorted(raw_dir.glob("era5_bonny_*.nc"))
    if not files:
        raise FileNotFoundError(f"No ERA5 NetCDF files found in {raw_dir}")
    dfs = []
    for f in files:
        ds = xr.open_dataset(f)
        # Spatial mean over the small 0.1 x 0.1 deg offshore Bonny box
        spatial_dims = [d for d in ds.dims if d not in ("valid_time", "time")]
        if spatial_dims:
            ds = ds.mean(dim=spatial_dims)
        df = ds.to_dataframe().reset_index()
        tcol = "valid_time" if "valid_time" in df.columns else "time"
        df = df.rename(columns={tcol: "timestamp"})
        dfs.append(df[["timestamp", "t2m", "d2m", "sp", "sst"]])
        ds.close()

    full = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    full["timestamp"] = pd.to_datetime(full["timestamp"])
    full["T_amb_C"] = full["t2m"] - 273.15
    full["T_dp_amb_C"] = full["d2m"] - 273.15
    full["p_amb_Pa"] = full["sp"]
    full["SST_C"] = full["sst"] - 273.15

    # Exact ambient humidity ratio W [kg_v / kg_da] from ambient dew point & surface pressure
    W_vals = np.array([
        humidity_ratio_sat_hw(td, p) for td, p in zip(full["T_dp_amb_C"].to_numpy(), full["p_amb_Pa"].to_numpy())
    ])
    W_sat_amb = np.array([
        humidity_ratio_sat_hw(ta, p) for ta, p in zip(full["T_amb_C"].to_numpy(), full["p_amb_Pa"].to_numpy())
    ])
    full["W_kg_per_kg"] = W_vals
    full["W_g_per_kg"] = W_vals * 1000.0
    full["RH_pct"] = np.clip(W_vals / np.maximum(W_sat_amb, 1e-12) * 100.0, 0.0, 100.0)

    # Pressurised dew point at representative marine CAC boost pressures (2, 3, 4, 5 bar(a))
    for p_bar in [2.0, 3.0, 4.0, 5.0]:
        p_pa = p_bar * 1e5
        full[f"T_dp_{int(p_bar)}bar_C"] = [dew_point_hw(w, p_pa) for w in W_vals]

    # Typical LT cooling-water inlet temperature T_cw,in = SST + 4 C (central cooler approach)
    full["T_cw_in_C"] = full["SST_C"] + 4.0
    return full


def summarize_era5(df: pd.DataFrame, out_dir: Path = REPO_ROOT / "02_case_definition") -> dict:
    years = sorted(df["timestamp"].dt.year.unique().tolist())
    n_hours = len(df)
    q_cols = ["T_amb_C", "T_dp_amb_C", "RH_pct", "W_g_per_kg", "SST_C", "T_cw_in_C",
              "T_dp_2bar_C", "T_dp_3bar_C", "T_dp_4bar_C", "T_dp_5bar_C"]
    pcts = {}
    for col in q_cols:
        s = df[col].dropna()
        pcts[col] = {
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "p05": round(float(s.quantile(0.05)), 3),
            "p50": round(float(s.quantile(0.50)), 3),
            "p90": round(float(s.quantile(0.90)), 3),
            "p95": round(float(s.quantile(0.95)), 3),
            "p99": round(float(s.quantile(0.99)), 3),
            "max": round(float(s.max()), 3),
        }

    # Fraction of annual hours with condensation risk (T_dp_boost > T_rec_setpoint)
    cond_risk = {}
    for p_bar in [2, 3, 4, 5]:
        col = f"T_dp_{p_bar}bar_C"
        cond_risk[f"{p_bar}bar"] = {}
        for T_rec in [40, 45, 50, 55]:
            frac = float((df[col] > T_rec).mean() * 100.0)
            cond_risk[f"{p_bar}bar"][f"T_rec_{T_rec}C_pct_hours"] = round(frac, 2)
        # Fraction where pressurised dew point exceeds LT coolant inlet (wall condensation inevitable!)
        cond_risk[f"{p_bar}bar"]["T_dp_gt_Tcw_pct_hours"] = round(float((df[col] > df["T_cw_in_C"]).mean() * 100.0), 2)

    # Monthly climatology
    df["month"] = df["timestamp"].dt.month
    monthly = df.groupby("month")[["T_amb_C", "RH_pct", "W_g_per_kg", "SST_C", "T_dp_4bar_C"]].mean().round(3)
    monthly.to_csv(out_dir / "era5_bonny_monthly.csv")
    df.to_parquet(out_dir / "era5_bonny_hourly.parquet", index=False)

    summary = {
        "site": "Offshore Bonny / Niger Delta (4.25 N, 7.00 E)",
        "years_covered": years,
        "n_years": len(years),
        "n_hours": n_hours,
        "percentiles": pcts,
        "condensation_risk_hours_pct": cond_risk,
    }
    (out_dir / "era5_bonny_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    df = load_era5_bonny()
    s = summarize_era5(df)
    print(f"Processed {s['n_hours']} hourly records across years {s['years_covered']}")
    print("4 bar(a) dew point percentiles [C]:", s["percentiles"]["T_dp_4bar_C"])
    print("Condensation risk [% hours]:", json.dumps(s["condensation_risk_hours_pct"], indent=2))
