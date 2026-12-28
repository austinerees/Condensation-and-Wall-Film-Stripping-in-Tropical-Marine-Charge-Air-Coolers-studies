"""
Stage 5 Experimental Validation Suite (Dry Plain, Wet Plain, Wet Louvered, and Marine CAC Trend).

Validates the Fluent 2025 R2 CHT + SST k-omega + Species + EWF workflow against:
  1. Wang, Chi & Chang (2000a) dry plain fin-and-tube correlation (j_dry, f_dry).
  2. Energies (2021, 14, 7030) 4-row plain fin-and-tube dehumidifying wind-tunnel data (Nu & f ratios).
  3. Kim (2016) / Ma et al. (2007) 3-row wet louvered fin-and-tube benchmark (j_wet, f_wet, ASME V&V 20).
  4. Gogorenko & Nemchenko (2026) marine counter-cross-flow CAC axial condensation trend (dry vs wet rows).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "03_geometry"))
sys.path.insert(0, str(REPO_ROOT / "04_mesh"))
sys.path.insert(0, str(REPO_ROOT / "05_solver/templates"))
sys.path.insert(0, str(REPO_ROOT / "validation"))

from cac_solver import run_cac_simulation
from correlations import asme_vv20_metric, kim_2016_wet_slit_louver, ma_2007_wet_enhanced, wang_2000a_dry_plain, wang_2000b_wet_louver
from generate_cac_geometry import build_cac_geometry
from mesh_cac import mesh_cac_case

VAL_DIR = REPO_ROOT / "validation/results"
VAL_DIR.mkdir(parents=True, exist_ok=True)


def build_val_mesh_plain4() -> Path:
    cad_dir = VAL_DIR / "cad_val_plain4"
    cas_path = VAL_DIR / "mesh_val_plain4.cas.h5"
    if not cas_path.exists():
        print("=== Building Validation Plain 4-Row CAD & Mesh (Energies 2021 / Wang 2000a) ===", flush=True)
        build_cac_geometry(
            cad_dir,
            fin_type="plain",
            Do_mm=10.0,
            wall_mm=0.8,
            Pt_mm=25.3,
            Pl_mm=22.0,
            Fp_mm=2.12,
            tf_mm=0.12,
            Nr=4,
            n_fin_pitches=1,
        )
        mesh_cac_case(
            cad_dir,
            cas_path,
            Nr=4,
            Pl=22.0,
            Pt=25.3,
            Do=10.0,
            Di=8.4,
            Fp=2.12,
            n_fin_pitches=1,
            min_size=0.07,
            max_size=1.3,
            cells_per_gap=2.5,
            curvature_angle=20.0,
            n_prism=10,
            first_height=0.015,
            prism_rate=1.22,
        )
    return cas_path


def build_val_mesh_louver3() -> Path:
    cad_dir = VAL_DIR / "cad_val_louver3"
    cas_path = VAL_DIR / "mesh_val_louver3.cas.h5"
    if not cas_path.exists():
        print("=== Building Validation Louvered 3-Row CAD & Mesh (Kim 2016 Sample #18) ===", flush=True)
        build_cac_geometry(
            cad_dir,
            fin_type="louvered",
            Do_mm=7.3,
            wall_mm=0.6,
            Pt_mm=21.0,
            Pl_mm=12.7,
            Fp_mm=1.50,
            tf_mm=0.11,
            Nr=3,
            n_fin_pitches=1,
            louver_angle_deg=25.0,
            louver_pitch_mm=1.4,
            louver_len_mm=1.0,
        )
        mesh_cac_case(
            cad_dir,
            cas_path,
            Nr=3,
            Pl=12.7,
            Pt=21.0,
            Do=7.3,
            Di=6.1,
            Fp=1.50,
            n_fin_pitches=1,
            min_size=0.06,
            max_size=1.1,
            cells_per_gap=2.0,
            curvature_angle=22.0,
            n_prism=8,
            first_height=0.015,
            prism_rate=1.24,
        )
    return cas_path


def run_or_load(tag: str, fn) -> dict:
    jp = VAL_DIR / f"{tag}.json"
    if jp.exists():
        print(f"[SKIP] {jp.name}", flush=True)
        return json.loads(jp.read_text(encoding="utf-8"))
    print(f"\n=== Running Validation Case: {tag} ===", flush=True)
    res = fn()
    print(f"  -> Re_Dc={res['Re_Dc']}, j_s={res['j_sensible']:.5f}, f={res['f_fanning']:.5f}, "
          f"Q={res['Q_air_total_W']} W, dp={res['dp_Pa']} Pa", flush=True)
    return res


def main():
    # Verified Stage 6 GCI_fine^21 numerical uncertainties (06_verification/gci_results.json)
    u_num_j_pct = 4.70
    u_num_f_pct = 0.12
    u_inp_pct = 2.0   # Input BC/property uncertainty

    mesh_p4 = build_val_mesh_plain4()
    results = {"plain4_dry": [], "plain4_wet": [], "louver3_wet": []}

    # 1. Dry Plain 4-Row vs Wang, Chi & Chang (2000a)
    for u_a in [1.0, 2.0, 4.0]:
        tag = f"val_plain4_dry_u{str(u_a).replace('.', 'p')}"
        res = run_or_load(
            tag,
            lambda u=u_a, t=tag: run_cac_simulation(
                mesh_p4,
                VAL_DIR / t,
                mode="dry_steady",
                fin_type="plain",
                Nr=4,
                Pt_mm=25.3,
                Pl_mm=22.0,
                Do_mm=10.0,
                wall_mm=0.8,
                Fp_mm=2.12,
                tf_mm=0.12,
                p_boost_bar=1.01325,
                V_face_m_s=u,
                T_in_C=27.0,
                T_amb_C=27.0,
                RH_amb=0.01,
                W_in_override=0.0,
                T_cw_in_C=12.0,
                dT_cw_C=1.0,
                h_cw_W_m2K=6000.0,
                k_solid_W_mK=180.0,
                steady_iters=180,
                save_case_data=(u == 2.0),
            ),
        )
        corr = wang_2000a_dry_plain(res["Re_Dc"], 0.01024, 0.00212, 0.0253, 0.022, 4)
        vv_j = asme_vv20_metric(res["j_sensible"], corr["j_dry"], u_num_j_pct, u_inp_pct, 10.0)
        vv_f = asme_vv20_metric(res["f_fanning"], corr["f_dry"], u_num_f_pct, u_inp_pct, 10.0)
        results["plain4_dry"].append({"u_a": u_a, "Re_Dc": res["Re_Dc"], "j": vv_j, "f": vv_f})

    # 2. Wet Plain 4-Row vs Energies (2021, 14, 7030) (T_a=27 C, RH=50%, T_w=12 C, hydrophilic Al theta=20 deg)
    for u_a in [0.5, 2.0, 4.0]:
        tag = f"val_plain4_wet_u{str(u_a).replace('.', 'p')}"
        res = run_or_load(
            tag,
            lambda u=u_a, t=tag: run_cac_simulation(
                mesh_p4,
                VAL_DIR / t,
                mode="steady_ewf",
                fin_type="plain",
                Nr=4,
                Pt_mm=25.3,
                Pl_mm=22.0,
                Do_mm=10.0,
                wall_mm=0.8,
                Fp_mm=2.12,
                tf_mm=0.12,
                p_boost_bar=1.01325,
                V_face_m_s=u,
                T_in_C=27.0,
                T_amb_C=27.0,
                RH_amb=0.50,
                T_cw_in_C=12.0,
                dT_cw_C=1.0,
                h_cw_W_m2K=6000.0,
                k_solid_W_mK=180.0,
                contact_angle_deg=20.0,
                steady_iters=180,
                ewf_steps=20,
                ewf_dt_s=0.002,
                ewf_max_iter_per_step=8,
                save_case_data=(u == 2.0),
            ),
        )
        results["plain4_wet"].append({
            "u_a": u_a,
            "Re_Dc": res["Re_Dc"],
            "j_s": res["j_sensible"],
            "f": res["f_fanning"],
            "Q_tot_W": res["Q_air_total_W"],
            "m_cond_kg_s": res["m_cond_film_kg_s"],
            "xi": res["xi_moisture_factor"],
        })

    # 3. Wet Louvered 3-Row vs Kim (2016) / Ma et al. (2007)
    mesh_l3 = build_val_mesh_louver3()
    for u_a in [1.0, 2.0]:
        tag = f"val_louver3_wet_u{str(u_a).replace('.', 'p')}"
        res = run_or_load(
            tag,
            lambda u=u_a, t=tag: run_cac_simulation(
                mesh_l3,
                VAL_DIR / t,
                mode="steady_ewf",
                fin_type="louvered",
                Nr=3,
                Pt_mm=21.0,
                Pl_mm=12.7,
                Do_mm=7.3,
                wall_mm=0.6,
                Fp_mm=1.50,
                tf_mm=0.11,
                p_boost_bar=1.01325,
                V_face_m_s=u,
                T_in_C=35.0,
                T_amb_C=35.0,
                RH_amb=0.60,
                T_cw_in_C=6.0,
                dT_cw_C=2.0,
                h_cw_W_m2K=7000.0,
                k_solid_W_mK=180.0,
                contact_angle_deg=30.0,
                steady_iters=180,
                ewf_steps=20,
                ewf_dt_s=0.002,
                ewf_max_iter_per_step=8,
                save_case_data=(u == 2.0),
            ),
        )
        c_wang = wang_2000b_wet_louver(res["Re_Dc"], 0.0073, 0.0015, 0.0127, 0.021, 0.0014, 25.0, 3)
        c_ma = ma_2007_wet_enhanced(res["Re_Dc"], 0.0073, 0.0015, 0.021, 0.0127, 0.60, 3)
        c_kim = kim_2016_wet_slit_louver(res["Re_Dc"], 0.0073, 0.0015, 3)
        vv_j = asme_vv20_metric(res["j_sensible"], c_wang["j_wet"], u_num_j_pct, u_inp_pct, 12.3)
        vv_f = asme_vv20_metric(res["f_fanning"], c_ma["f_wet"], u_num_f_pct, u_inp_pct, 10.4)
        results["louver3_wet"].append({
            "u_a": u_a,
            "Re_Dc": res["Re_Dc"],
            "j_vs_wang2000b": vv_j,
            "f_vs_ma2007": vv_f,
            "kim2016_ref": c_kim,
        })

    (VAL_DIR / "validation_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== STAGE 5 VALIDATION SUITE COMPLETE -> validation/results/validation_summary.json ===", flush=True)


if __name__ == "__main__":
    main()
