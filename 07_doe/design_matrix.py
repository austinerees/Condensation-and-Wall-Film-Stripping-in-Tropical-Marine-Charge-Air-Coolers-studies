"""
Stage 7 Option-A Two-Tier DOE Design Matrix Generator (HC-1 Approved, D-003/D-004).

Produces:
  - 9 reusable CAD/mesh geometries (plain, wavy, louvered, Fp sweep, Nr sweep, 3-Fp drainage),
    all strictly <= 450k cells for the 5.89 GB RAM workstation constraint (B-001).
  - Tier 1: 45 steady-EWF condensation screening runs (structured factorial + Latin Hypercube).
  - Tier 2: 16 targeted transient EWF+DPM carry-over & multi-fin drainage runs.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import qmc

DOE_DIR = Path(__file__).resolve().parent

GEOMETRIES = {
    "G01_plain_Nr6_Fp2p5":     dict(fin_type="plain",    Nr=6, Fp_mm=2.5, n_fin_pitches=1),
    "G02_wavy_Nr6_Fp2p5":      dict(fin_type="wavy",     Nr=6, Fp_mm=2.5, n_fin_pitches=1),
    "G03_louvered_Nr6_Fp2p5":  dict(fin_type="louvered", Nr=6, Fp_mm=2.5, n_fin_pitches=1),
    "G04_plain_Nr6_Fp2p0":     dict(fin_type="plain",    Nr=6, Fp_mm=2.0, n_fin_pitches=1),
    "G05_plain_Nr6_Fp3p5":     dict(fin_type="plain",    Nr=6, Fp_mm=3.5, n_fin_pitches=1),
    "G06_plain_Nr4_Fp2p5":     dict(fin_type="plain",    Nr=4, Fp_mm=2.5, n_fin_pitches=1),
    "G07_plain_Nr8_Fp2p5":     dict(fin_type="plain",    Nr=8, Fp_mm=2.5, n_fin_pitches=1),
    "G08_wavy_Nr6_Fp2p0":      dict(fin_type="wavy",     Nr=6, Fp_mm=2.0, n_fin_pitches=1),
    "G09_plain_Nr6_Fp2p5_3Fp": dict(fin_type="plain",    Nr=6, Fp_mm=2.5, n_fin_pitches=3),
}


def build_doe_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    t1_rows = []
    cid = 1

    def add_t1(geom_id: str, p_bar: float, v_face: float, t_in: float, t_amb: float, rh: float, t_cw: float, block: str):
        nonlocal cid
        g = GEOMETRIES[geom_id]
        t1_rows.append({
            "case_id": f"T1_{cid:02d}",
            "tier": "Tier1_SteadyEWF",
            "block": block,
            "geom_id": geom_id,
            "fin_type": g["fin_type"],
            "Nr": g["Nr"],
            "Fp_mm": g["Fp_mm"],
            "n_fin_pitches": g["n_fin_pitches"],
            "p_boost_bar": round(p_bar, 2),
            "V_face_m_s": round(v_face, 2),
            "T_in_C": round(t_in, 1),
            "T_amb_C": round(t_amb, 1),
            "RH_amb": round(rh, 3),
            "T_cw_in_C": round(t_cw, 1),
        })
        cid += 1

    # Block A: Baseline Operating Envelope Sweep on G01 (12 cases)
    # Load/Boost pressure sweep (2, 3, 4, 5 bar) at Bonny P95 tropical air (32 C, 85% RH, T_cw=33 C)
    for p_b, t_in in [(2.0, 85.0), (3.0, 95.0), (4.0, 105.0), (5.0, 118.0)]:
        add_t1("G01_plain_Nr6_Fp2p5", p_b, 4.5, t_in, 32.0, 0.85, 33.0, "A_boost_sweep")
    # Face velocity sweep at 4 bar(a)
    for v_f in [2.0, 3.0, 6.0, 8.0]:
        add_t1("G01_plain_Nr6_Fp2p5", 4.0, v_f, 105.0, 32.0, 0.85, 33.0, "A_velocity_sweep")
    # Humidity & coolant sweep (including dry/temperate Gogorenko plateau & tropical extremes)
    for t_amb, rh, t_cw in [
        (25.0, 0.35, 33.0),   # Dry plateau reference
        (28.0, 0.85, 32.0),   # Bonny P50 typical
        (34.0, 0.92, 30.0),   # Severe tropical high condensation
        (32.0, 0.85, 25.0),   # Temperate seawater (25 C) + tropical humid air
    ]:
        add_t1("G01_plain_Nr6_Fp2p5", 4.0, 4.5, 105.0, t_amb, rh, t_cw, "A_psych_coolant_sweep")

    # Block B: Fin Geometry Comparison (Plain vs Wavy vs Louvered) across V_face & p_boost (12 cases)
    for gid in ["G02_wavy_Nr6_Fp2p5", "G03_louvered_Nr6_Fp2p5"]:
        for v_f in [2.0, 3.5, 4.5, 6.0, 8.0]:
            add_t1(gid, 4.0, v_f, 105.0, 32.0, 0.85, 33.0, "B_fin_type_velocity")
        add_t1(gid, 5.0, 4.5, 118.0, 34.0, 0.92, 31.0, "B_fin_type_extreme")

    # Block C: Fin Pitch & Row Count Parametric Sweep (9 cases)
    for gid in ["G04_plain_Nr6_Fp2p0", "G05_plain_Nr6_Fp3p5", "G06_plain_Nr4_Fp2p5", "G07_plain_Nr8_Fp2p5"]:
        add_t1(gid, 4.0, 4.5, 105.0, 32.0, 0.85, 33.0, "C_geom_nominal")
        add_t1(gid, 4.0, 7.0, 105.0, 32.0, 0.85, 33.0, "C_geom_highvel")
    add_t1("G08_wavy_Nr6_Fp2p0", 4.0, 4.5, 105.0, 32.0, 0.85, 33.0, "C_wavy_dense")

    # Block D: Space-Filling Latin Hypercube (12 cases) across continuous operating space for surrogate fitting
    sampler = qmc.LatinHypercube(d=5, seed=2026)
    u = sampler.random(n=12)
    # Bounds: p_boost [2.2, 5.0], V_face [2.2, 7.8], T_amb [24, 35], RH [0.55, 0.95], T_cw [26, 36]
    l_bounds = [2.2, 2.2, 24.0, 0.55, 26.0]
    u_bounds = [5.0, 7.8, 35.0, 0.95, 36.0]
    pts = qmc.scale(u, l_bounds, u_bounds)
    geom_cycle = [
        "G01_plain_Nr6_Fp2p5", "G02_wavy_Nr6_Fp2p5", "G03_louvered_Nr6_Fp2p5",
        "G04_plain_Nr6_Fp2p0", "G05_plain_Nr6_Fp3p5", "G06_plain_Nr4_Fp2p5",
        "G07_plain_Nr8_Fp2p5", "G08_wavy_Nr6_Fp2p0",
    ]
    for i, row in enumerate(pts):
        p_b, v_f, t_amb, rh, t_cw = row
        t_in = 70.0 + 10.0 * p_b  # realistic HT->LT inlet scaling with boost pressure
        gid = geom_cycle[i % len(geom_cycle)]
        add_t1(gid, p_b, v_f, t_in, t_amb, rh, t_cw, "D_lhs_surrogate")

    df_t1 = pd.DataFrame(t1_rows)

    # Tier 2: 16 Targeted Transient EWF + DPM Carry-Over & Multi-Fin Drainage Runs
    t2_specs = [
        # Plain vs Wavy vs Louvered velocity sweep at 4 bar(a), Bonny P95 (32 C, 85% RH, T_cw=33 C)
        ("T2_01", "G01_plain_Nr6_Fp2p5",     4.0, 2.5, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_02", "G01_plain_Nr6_Fp2p5",     4.0, 4.5, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_03", "G01_plain_Nr6_Fp2p5",     4.0, 6.5, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_04", "G01_plain_Nr6_Fp2p5",     4.0, 8.0, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_05", "G02_wavy_Nr6_Fp2p5",      4.0, 2.5, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_06", "G02_wavy_Nr6_Fp2p5",      4.0, 4.5, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_07", "G02_wavy_Nr6_Fp2p5",      4.0, 6.5, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_08", "G02_wavy_Nr6_Fp2p5",      4.0, 8.0, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_09", "G03_louvered_Nr6_Fp2p5",  4.0, 2.5, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_10", "G03_louvered_Nr6_Fp2p5",  4.0, 4.5, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_11", "G03_louvered_Nr6_Fp2p5",  4.0, 6.5, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        ("T2_12", "G03_louvered_Nr6_Fp2p5",  4.0, 8.0, 105.0, 32.0, 0.85, 33.0, "fin_vel_carryover"),
        # High-boost extreme tropical & fin-pitch bridging tests
        ("T2_13", "G01_plain_Nr6_Fp2p5",     5.0, 6.0, 118.0, 34.0, 0.92, 31.0, "extreme_tropical"),
        ("T2_14", "G04_plain_Nr6_Fp2p0",     4.0, 6.0, 105.0, 32.0, 0.85, 33.0, "tight_pitch_bridging"),
        # Multi-fin-pitch (3-Fp) gravity drainage verification
        ("T2_15", "G09_plain_Nr6_Fp2p5_3Fp", 4.0, 4.5, 105.0, 32.0, 0.85, 33.0, "drainage_3fp_nominal"),
        ("T2_16", "G09_plain_Nr6_Fp2p5_3Fp", 4.0, 7.5, 105.0, 34.0, 0.92, 31.0, "drainage_3fp_highvel"),
    ]
    t2_rows = []
    for cid2, gid, p_b, v_f, t_in, t_amb, rh, t_cw, blk in t2_specs:
        g = GEOMETRIES[gid]
        t2_rows.append({
            "case_id": cid2,
            "tier": "Tier2_TransientEWF_DPM",
            "block": blk,
            "geom_id": gid,
            "fin_type": g["fin_type"],
            "Nr": g["Nr"],
            "Fp_mm": g["Fp_mm"],
            "n_fin_pitches": g["n_fin_pitches"],
            "p_boost_bar": p_b,
            "V_face_m_s": v_f,
            "T_in_C": t_in,
            "T_amb_C": t_amb,
            "RH_amb": rh,
            "T_cw_in_C": t_cw,
        })
    df_t2 = pd.DataFrame(t2_rows)

    df_t1.to_csv(DOE_DIR / "doe_tier1_matrix.csv", index=False)
    df_t2.to_csv(DOE_DIR / "doe_tier2_matrix.csv", index=False)
    (DOE_DIR / "geometries.json").write_text(json.dumps(GEOMETRIES, indent=2), encoding="utf-8")
    return df_t1, df_t2


if __name__ == "__main__":
    d1, d2 = build_doe_tables()
    print(f"Generated DOE design matrices: Tier 1 = {len(d1)} cases, Tier 2 = {len(d2)} cases, Geometries = {len(GEOMETRIES)}")
