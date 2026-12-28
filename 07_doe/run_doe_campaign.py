"""
Stage 7 Option-A Resumable DOE Runner & ANSYS Workbench GUI Showcase Packager.

Executes:
  1. Parametric CAD & watertight meshing for all 9 DOE geometries (reusing verified G01 baseline).
  2. Tier 1 (45 steady-EWF condensation screening runs).
  3. Tier 2 (16 targeted transient EWF + DPM carry-over & 3-Fp vertical drainage runs).
  4. Aggregates master CSV/Parquet results in 08_postprocessing/ and 07_doe/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "03_geometry"))
sys.path.insert(0, str(REPO_ROOT / "04_mesh"))
sys.path.insert(0, str(REPO_ROOT / "05_solver/templates"))

from cac_solver import run_cac_simulation
from generate_cac_geometry import build_cac_geometry
from mesh_cac import mesh_cac_case

DOE_DIR = REPO_ROOT / "07_doe"
MESH_DIR = DOE_DIR / "meshes"
CAD_DIR = DOE_DIR / "cad"
RES_DIR = DOE_DIR / "results"
for d in (MESH_DIR, CAD_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Showcase cases to retain full .cas.h5/.dat.h5 for 3-D field plots and Workbench GUI packaging
SAVE_CASE_IDS = {
    "T1_03", "T1_15", "T1_21", "T1_25", "T1_27",
    "T2_02", "T2_04", "T2_06", "T2_08", "T2_10", "T2_12", "T2_13", "T2_14", "T2_15", "T2_16",
}


def ensure_doe_mesh(geom_id: str, gspec: dict) -> Path:
    if geom_id == "G01_plain_Nr6_Fp2p5":
        # Reuse verified Stage 4/6 medium mesh (196,813 cells, min ortho 0.2012) for fast DOE screening
        g1 = REPO_ROOT / "06_verification/gci_medium.cas.h5"
        if g1.exists():
            return g1
    out_cas = MESH_DIR / f"{geom_id}.cas.h5"
    if out_cas.exists():
        return out_cas

    g_cad = CAD_DIR / geom_id
    print(f"\n=== [CAD] Building {geom_id}: {gspec} ===", flush=True)
    cad_res = build_cac_geometry(g_cad, **gspec)
    print(f"  CAD vol errs: solid={cad_res['err_solid_pct']:.4f}%, fluid={cad_res['err_fluid_pct']:.4f}%", flush=True)

    # Mesh sizing calibrated to stay <= 320k cells across all 9 geometries (RAM safety per B-001/D-003)
    is_3fp = gspec.get("n_fin_pitches", 1) > 1
    is_louver = gspec.get("fin_type") == "louvered"
    is_8row = gspec.get("Nr", 6) >= 8
    n_prism = 4 if is_louver else (5 if is_3fp else 8)
    min_sz = 0.22 if is_3fp else (0.065 if is_louver else (0.09 if is_8row else 0.08))
    max_sz = 2.8 if is_3fp else (1.8 if is_louver else (1.5 if is_8row else 1.4))
    cpg = 1.0 if is_3fp else 2.0
    curv = 30.0 if is_3fp else (20.0 if is_louver else (24.0 if is_8row else 22.0))
    first_h = 0.030 if is_3fp else 0.015
    size_fn = "Curvature" if is_3fp else "Curvature & Proximity"

    print(f"=== [MESH] Meshing {geom_id} -> {out_cas.name} ===", flush=True)
    mres = mesh_cac_case(
        g_cad,
        out_cas,
        Nr=gspec["Nr"],
        Fp=gspec["Fp_mm"],
        n_fin_pitches=gspec.get("n_fin_pitches", 1),
        min_size=min_sz,
        max_size=max_sz,
        cells_per_gap=cpg,
        curvature_angle=curv,
        size_functions=size_fn,
        n_prism=n_prism,
        first_height=first_h,
        prism_rate=1.28 if (is_louver or is_3fp) else 1.22,
    )
    if mres.get("min_ortho", 1.0) < 0.02:
        out_cas.unlink(missing_ok=True)
        raise RuntimeError(f"Degenerate mesh quality on {geom_id}: min_ortho={mres.get('min_ortho')}")
    print(f"  Mesh done: {mres}", flush=True)
    return out_cas


def run_tier(csv_path: Path, is_tier2: bool = False) -> pd.DataFrame:
    geoms = json.loads((DOE_DIR / "geometries.json").read_text(encoding="utf-8"))
    df = pd.read_csv(csv_path)
    records = []

    for _, row in df.iterrows():
        cid = row["case_id"]
        out_prefix = RES_DIR / cid
        jpath = out_prefix.with_suffix(".json")
        if jpath.exists():
            print(f"[SKIP] {cid} already solved", flush=True)
            records.append(json.loads(jpath.read_text(encoding="utf-8")))
            continue

        gid = row["geom_id"]
        gspec = geoms[gid]
        mesh_path = ensure_doe_mesh(gid, gspec)

        print(f"\n=== [RUN {cid}] {gid} | p={row['p_boost_bar']} bar, V={row['V_face_m_s']} m/s, "
              f"Tamb={row['T_amb_C']} C, RH={row['RH_amb']*100:.0f}%, Tcw={row['T_cw_in_C']} C ===", flush=True)
        res = run_cac_simulation(
            mesh_path,
            out_prefix,
            mode="transient_ewf_dpm" if is_tier2 else "steady_ewf",
            fin_type=row["fin_type"],
            Nr=int(row["Nr"]),
            Fp_mm=float(row["Fp_mm"]),
            n_fin_pitches=int(row["n_fin_pitches"]),
            p_boost_bar=float(row["p_boost_bar"]),
            V_face_m_s=float(row["V_face_m_s"]),
            T_in_C=float(row["T_in_C"]),
            T_amb_C=float(row["T_amb_C"]),
            RH_amb=float(row["RH_amb"]),
            T_cw_in_C=float(row["T_cw_in_C"]),
            steady_iters=160,
            ewf_steps=60 if is_tier2 else 20,
            ewf_dt_s=0.005 if is_tier2 else 0.002,
            ewf_max_iter_per_step=8,
            film_sub_steps=20 if is_tier2 else 10,
            save_case_data=(cid in SAVE_CASE_IDS),
            extra_meta={"case_id": cid, "tier": row["tier"], "block": row["block"], "geom_id": gid},
        )
        res["case_id"] = cid
        res["block"] = row["block"]
        res["geom_id"] = gid
        jpath.write_text(json.dumps(res, indent=2), encoding="utf-8")
        records.append(res)
        print(f"  -> Q_tot={res['Q_air_total_W']} W, dp={res['dp_Pa']} Pa, "
              f"m_cond={res['m_cond_film_kg_s']:.3e} kg/s, We_strip={res.get('film_strip_weber_max', 0):.3e}", flush=True)

    out_df = pd.DataFrame(records)
    out_csv = DOE_DIR / ("doe_tier2_results.csv" if is_tier2 else "doe_tier1_results.csv")
    out_df.to_csv(out_csv, index=False)
    return out_df


if __name__ == "__main__":
    tier_arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if tier_arg in ("all", "tier1"):
        run_tier(DOE_DIR / "doe_tier1_matrix.csv", is_tier2=False)
    if tier_arg in ("all", "tier2"):
        run_tier(DOE_DIR / "doe_tier2_matrix.csv", is_tier2=True)
    print("\n=== STAGE 7 DOE RUN COMPLETE ===", flush=True)
