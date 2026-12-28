"""
Stage 13 Peer-Review Revision Quantitative Calculations:
  1. Direct HDF5 3-D wall-film & row-by-row condensation extraction (T2_02, T2_04, T2_13, T2_14) -> proves H1 + 3-D contours.
  2. Conservative formal-order GCI (p_eff <= 2.0) and medium-mesh GCI_med^32 (Celik et al., 2008).
  3. Year-by-year Offshore Bonny ERA5 inter-annual variability (2016-2019).
  4. Full-engine condensate production scaling [kg/h & L/h] for 4 MW and 10 MW marine engines
     (6-row CFD wall-condensation vs. full-core thermodynamic bulk upper bound).
  5. CuNi 90/10 (k=48 W/mK) vs. Al 3003 (k=180 W/mK) 1-mm tube-wall thermal resistance check.
  6. Film-equilibration timescale tau_eq & equilibrium We_strip scaling estimate.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "08_postprocessing"))

from cacpost.psychrometrics import humidity_ratio_coolprop
from extract_3d_field_and_rowwise import extract_case_film_faces

OUT_DIR = REPO_ROOT / "08_postprocessing"
RES_DIR = REPO_ROOT / "07_doe/results"


def compute_conservative_gci() -> dict:
    g = json.loads((REPO_ROOT / "06_verification/gci_results.json").read_text(encoding="utf-8"))
    out = {}
    for q, row in g["gci_table"].items():
        r21, r32 = row["r21"], row["r32"]
        f1, f2, f3 = row["phi_fine"], row["phi_med"], row["phi_coarse"]
        p_cons = 2.0  # formal 2nd-order solver accuracy cap (conservative vs p_eff=3.0)
        e21 = abs(f1 - f2) / max(abs(f1), 1e-18)
        e32 = abs(f2 - f3) / max(abs(f2), 1e-18)
        gci_fine_21 = 1.25 * e21 / (r21 ** p_cons - 1.0) * 100.0
        gci_med_32 = 1.25 * e32 / (r32 ** p_cons - 1.0) * 100.0
        # Also extrapolate fine-to-medium GCI on medium grid: GCI_med^21 = r21^p * GCI_fine^21
        gci_med_21 = (r21 ** p_cons) * gci_fine_21
        phi_ext = (r21 ** p_cons * f1 - f2) / (r21 ** p_cons - 1.0)
        out[q] = {
            "phi_coarse": f3,
            "phi_med": f2,
            "phi_fine": f1,
            "phi_ext_21_p2": phi_ext,
            "convergence": row["convergence"],
            "p_apparent": row["p_apparent"],
            "p_formal": p_cons,
            "e_a_21_pct": round(e21 * 100.0, 3),
            "e_a_32_pct": round(e32 * 100.0, 3),
            "GCI_fine_21_pct": round(gci_fine_21, 3),
            "GCI_med_21_pct": round(gci_med_21, 3),
            "GCI_med_32_pct": round(gci_med_32, 3),
        }
    return out


def compute_era5_annual() -> dict:
    era5 = pd.read_parquet(REPO_ROOT / "02_case_definition/era5_bonny_hourly.parquet")
    tcol = [c for c in era5.columns if "time" in c.lower() or "date" in c.lower()]
    if tcol:
        era5["year"] = pd.to_datetime(era5[tcol[0]]).dt.year
    elif isinstance(era5.index, pd.DatetimeIndex):
        era5["year"] = era5.index.year
    yrs = {}
    for yr, g in era5.groupby("year"):
        yrs[int(yr)] = {
            "n_hours": int(len(g)),
            "T_amb_mean_C": round(float(g["T_amb_C"].mean()), 2),
            "SST_mean_C": round(float(g["SST_C"].mean()), 2),
            "W_mean_g_kg": round(float(g["W_g_per_kg"].mean()), 2),
            "T_dp_4bar_mean_C": round(float(g["T_dp_4bar_C"].mean()), 2),
            "T_dp_4bar_p95_C": round(float(np.percentile(g["T_dp_4bar_C"], 95)), 2),
            "T_dp_5bar_p95_C": round(float(np.percentile(g["T_dp_5bar_C"], 95)), 2),
        }
    tdp4_means = [v["T_dp_4bar_mean_C"] for v in yrs.values()]
    tdp4_p95s = [v["T_dp_4bar_p95_C"] for v in yrs.values()]
    sst_means = [v["SST_mean_C"] for v in yrs.values()]
    return {
        "by_year": yrs,
        "interannual_std_Tdp4_mean_K": round(float(np.std(tdp4_means, ddof=1)), 3),
        "interannual_std_Tdp4_p95_K": round(float(np.std(tdp4_p95s, ddof=1)), 3),
        "interannual_range_Tdp4_p95_K": round(float(max(tdp4_p95s) - min(tdp4_p95s)), 2),
        "interannual_std_SST_mean_K": round(float(np.std(sst_means, ddof=1)), 3),
    }


def compute_full_engine_scaling() -> list[dict]:
    """
    Scale 6-row CFD wall-condensation (Offshore Bonny P95 plain fin) and compute full-core
    thermodynamic bulk condensation upper bound for representative 4 MW and 10 MW engines.
    Specific air consumption for 4-stroke medium-speed marine diesel: ~6.8 kg/(kW*h) at 100% MCR
    -> 4 MW: m_air_100 = 7.56 kg/s; 10 MW: m_air_100 = 18.89 kg/s.
    Mass flow scales approximately with p_boost * V_face / T_in.
    """
    risk = pd.read_csv(REPO_ROOT / "09_design_rules/era5_bonny_cac_risk_table.csv")
    era5_s = json.loads((REPO_ROOT / "02_case_definition/era5_bonny_summary.json").read_text(encoding="utf-8"))
    W_bonny_p95 = era5_s["percentiles"]["W_g_per_kg"]["p95"] * 1e-3  # kg_v / kg_da

    plain_risk = risk[risk["fin_type"] == "plain"].set_index("load_pct_MCR")
    # Relative air mass flow factor vs 100% MCR (5 bar, 6.0 m/s, 118 C)
    rho_v_100 = 5.0 * 6.0 / (118.0 + 273.15)
    rows = []
    for load_pct, p_bar, v_face, t_in, t_rec in [
        (50, 3.0, 3.2, 95.0, 45.0),
        (75, 4.0, 4.5, 105.0, 45.0),
        (100, 5.0, 6.0, 118.0, 45.0),
        (100, 5.0, 6.0, 118.0, 50.0),
    ]:
        frac = (p_bar * v_face / (t_in + 273.15)) / rho_v_100
        m_air_4mw = 7.56 * frac
        m_air_10mw = 18.89 * frac
        cond_6row_g_kg = float(plain_risk.loc[load_pct, "cond_p95_g_per_kg"])
        # Thermodynamic full-core bulk condensation upper bound if cooled to T_rec at Bonny P95 humidity
        W_sat_rec = humidity_ratio_coolprop(t_rec, 1.0, p_bar * 1e5)
        dW_bulk_g_kg = max(0.0, (W_bonny_p95 - W_sat_rec) * 1000.0)
        rows.append({
            "load_pct_MCR": load_pct,
            "p_boost_bar": p_bar,
            "T_rec_C": t_rec,
            "m_air_4MW_kg_s": round(m_air_4mw, 2),
            "m_air_10MW_kg_s": round(m_air_10mw, 2),
            "cond_6row_p95_g_kg": round(cond_6row_g_kg, 3),
            "rate_6row_4MW_L_h": round(m_air_4mw * cond_6row_g_kg * 3.6, 1),
            "rate_6row_10MW_L_h": round(m_air_10mw * cond_6row_g_kg * 3.6, 1),
            "dW_fullcore_bulk_g_kg": round(dW_bulk_g_kg, 2),
            "rate_fullcore_4MW_L_h": round(m_air_4mw * dW_bulk_g_kg * 3.6, 1),
            "rate_fullcore_10MW_L_h": round(m_air_10mw * dW_bulk_g_kg * 3.6, 1),
        })
    return rows


def compute_cuni_wall_check() -> dict:
    # 1-mm tube wall (Do=12 mm, Di=10 mm), h_cw=8120 W/m2K, typical air-side h_o_eff ~ 160 W/m2K (referenced to tube outer area with fin area ratio ~14 -> U_o ~ 1100 W/m2K on tube outer area)
    ro, ri = 0.006, 0.005
    h_cw = 8120.0
    # Reference to outer tube area A_to: R_tot = 1/h_air_to + ro*ln(ro/ri)/k_w + ro/(ri*h_cw)
    # Typical finned-tube h_air_to = eta_o * h_a * (A_tot/A_tube_o) ~ 0.85 * 140 * 14 ~ 1666 W/m2K
    h_air_to = 1666.0
    r_air = 1.0 / h_air_to
    r_cw = ro / (ri * h_cw)
    r_al = ro * math.log(ro / ri) / 180.0
    r_cuni = ro * math.log(ro / ri) / 48.0
    u_al = 1.0 / (r_air + r_al + r_cw)
    u_cuni = 1.0 / (r_air + r_cuni + r_cw)
    return {
        "U_Al3003_W_m2K": round(u_al, 2),
        "U_CuNi9010_W_m2K": round(u_cuni, 2),
        "delta_U_pct": round((u_cuni / u_al - 1.0) * 100.0, 2),
        "R_wall_Al_share_pct": round(r_al / (r_air + r_al + r_cw) * 100.0, 2),
        "R_wall_CuNi_share_pct": round(r_cuni / (r_air + r_cuni + r_cw) * 100.0, 2),
    }


def compute_film_timescale() -> dict:
    # For T2_02 (plain 4 bar, 4.5 m/s): m_cond = 1.149e-6 kg/s, A_tot = 4.65e-3 m2, wet area ~ 40% -> A_wet ~ 1.86e-3 m2
    # Time to grow mean equilibrium film thickness h_eq = 100 um: tau_eq = rho_l * h_eq * A_wet / m_cond
    rho_l = 988.0
    A_wet = 1.86e-3
    m_cond = 1.149e-6
    tau_50um = rho_l * 50e-6 * A_wet / m_cond
    tau_150um = rho_l * 150e-6 * A_wet / m_cond
    # Linear scaling of We_strip from h_max(0.30s) = 1.71 um (We = 3.36e-7) to h_eq = 150-300 um at V_face = 8 m/s (T2_04: h=2.59 um, We=1.70e-6)
    we_scale_8ms_200um = 1.70e-6 * (200.0 / 2.59)
    return {
        "tau_eq_50um_s": round(tau_50um, 1),
        "tau_eq_150um_s": round(tau_150um, 1),
        "We_strip_8ms_at_200um_est": round(we_scale_8ms_200um, 5),
    }


def main():
    # 1. Extract 3-D row-wise fields from chunk-1 safe Tier-2 cases
    rowwise = {}
    npz_data = {}
    for cid in ["T2_02", "T2_04", "T2_13", "T2_14"]:
        cas = RES_DIR / f"{cid}.cas.h5"
        dat = RES_DIR / f"{cid}.dat.h5"
        if cas.exists() and dat.exists():
            try:
                res = extract_case_film_faces(cas, dat)
                arrs = res.pop("arrays")
                rowwise[cid] = res
                for k, v in arrs.items():
                    npz_data[f"{cid}_{k}"] = v
                print(f"[OK] Extracted {cid}: m_cond={res['m_cond_extracted_mg_s']} vs {res['m_cond_ref_mg_s']} mg/s | "
                      f"Rows 4-6 share = {sum(r['cond_share_pct'] for r in res['rows'][3:]):.1f}%")
            except Exception as ex:
                print(f"[SKIP] {cid}: {ex}")

    if npz_data:
        np.savez_compressed(OUT_DIR / "field_slices.npz", **npz_data)
    (OUT_DIR / "rowwise_condensation_summary.json").write_text(json.dumps(rowwise, indent=2), encoding="utf-8")

    bundle = {
        "conservative_gci": compute_conservative_gci(),
        "era5_annual": compute_era5_annual(),
        "full_engine_scaling": compute_full_engine_scaling(),
        "cuni_wall_check": compute_cuni_wall_check(),
        "film_timescale": compute_film_timescale(),
    }
    (OUT_DIR / "stage13_revision_metrics.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print("\n=== CONSERVATIVE GCI (p_formal=2.0) ===")
    for k, v in bundle["conservative_gci"].items():
        print(f"  {k:20s}: GCI_fine^21={v['GCI_fine_21_pct']:5.2f}%, GCI_med^32={v['GCI_med_32_pct']:5.2f}%, conv={v['convergence']}")
    print("\n=== ERA5 INTER-ANNUAL (2016-2019) ===")
    print(json.dumps(bundle["era5_annual"], indent=2))
    print("\n=== FULL-ENGINE CONDENSATE SCALING (4 MW & 10 MW) ===")
    print(pd.DataFrame(bundle["full_engine_scaling"]).to_string(index=False))
    print("\n=== CuNi 90/10 vs Al 3003 TUBE WALL CHECK ===")
    print(bundle["cuni_wall_check"])
    print("\n=== FILM EQUILIBRATION TIMESCALE ===")
    print(bundle["film_timescale"])


if __name__ == "__main__":
    main()
