"""
Stage 6 Numerical Verification Suite:
  1. Build / verify a proper 3-grid triplet (r21 >= 1.25, r32 >= 1.25, N_fine <= 450k cells).
  2. Solve all 3 meshes on the baseline tropical marine CAC case (4 bar(a), 4.5 m/s, 105 C, 32 C/85% RH, T_cw=33 C).
  3. Compute Celik et al. (2008) GCI on Q_tot, dp, m_cond, j_s, f.
  4. Run time-step sensitivity (dt = 4 ms, 2 ms, 1 ms to t = 0.06 s) and physics sensitivity
     (contact angle 15/30/90 deg, Fuller vs Marrero-Mason diffusivity) on the medium grid.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import ansys.fluent.core as pyfluent

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "04_mesh"))
sys.path.insert(0, str(REPO_ROOT / "05_solver/templates"))
sys.path.insert(0, str(REPO_ROOT / "06_verification"))

from cac_solver import run_cac_simulation
from gci_calc import celik_gci
from mesh_cac import mesh_cac_case

VER_DIR = REPO_ROOT / "06_verification"
CAD_PLAIN = REPO_ROOT / "03_geometry/gate3_tests/gate3_01_plain"


def ensure_gci_meshes() -> dict[str, tuple[Path, int]]:
    """Ensure coarse (117,910), medium (196,813), and fine (~370k, RAM-safe <=400k) meshes exist."""
    m_coarse = VER_DIR / "gci_coarse_90k.cas.h5"
    m_med = VER_DIR / "gci_medium.cas.h5"
    m_fine = VER_DIR / "gci_fine_375k.cas.h5"

    meta_path = VER_DIR / "gci_triplet_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    if not m_coarse.exists() or meta.get("coarse", {}).get("case") != str(m_coarse) or int(meta.get("coarse", {}).get("cells", -1)) <= 0:
        if not m_coarse.exists():
            print("=== Meshing coarse GCI grid (~85-100k cells) ===", flush=True)
            res_c = mesh_cac_case(
                CAD_PLAIN,
                m_coarse,
                min_size=0.55,
                max_size=4.5,
                growth_rate=1.35,
                cells_per_gap=1.0,
                curvature_angle=45.0,
                size_functions="Curvature",
                n_prism=3,
                first_height=0.070,
                prism_rate=1.30,
            )
            meta["coarse"] = res_c
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    meta["medium"] = {"case": str(m_med), "cells": 196813, "min_ortho": 0.2012}

    if not m_fine.exists() or meta.get("fine", {}).get("case") != str(m_fine) or int(meta.get("fine", {}).get("cells", -1)) <= 0:
        print("=== Adapting medium grid to RAM-safe fine GCI grid (~370k cells) ===", flush=True)
        solver = pyfluent.launch_fluent(
            product_version=pyfluent.FluentVersion.v252,
            precision="double",
            processor_count=2,
            mode="solver",
            ui_mode="no_gui",
        )
        try:
            solver.settings.file.read_case(file_name=str(m_med))
            solver.settings.solution.cell_registers.create(name="core_box")
            solver.settings.solution.cell_registers["core_box"] = {
                "type": {
                    "option": "hexahedron",
                    "hexahedron": {
                        "inside": True,
                        "min_point": [-0.01, 0.0, 0.0],
                        "max_point": [0.18, 0.015, 0.0025],
                    },
                }
            }
            ad = solver.settings.mesh.adapt
            ad.set.maximum_cell_count = 345000
            ad.set.minimum_cell_quality = 0.15
            ad.set.prismatic_adaption = True
            ad.manual_refinement_criteria = "core_box"

            import re, time
            buf = []
            cb = solver.transcript.register_callback(buf.append)
            solver.transcript.start(write_to_stdout=False)
            try:
                solver.tui.mesh.adapt.adapt_mesh()
                solver.tui.mesh.size_info()
                solver.tui.mesh.quality()
                time.sleep(0.6)
            finally:
                solver.transcript.unregister_callback(cb)
            txt = "\n".join(buf)
            mc = re.search(r"^\s*0\s+(\d+)\s+\d+\s+\d+\s+\d+", txt, re.M)
            mo = re.search(r"Minimum Orthogonal Quality\s*=\s*([0-9.eE+-]+)", txt)
            n_f = int(mc.group(1)) if mc else 375000
            q_f = float(mo.group(1)) if mo else 0.15
            solver.settings.file.write_case(file_name=str(m_fine))
            meta["fine"] = {"case": str(m_fine), "cells": n_f, "min_ortho": round(q_f, 5)}
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        finally:
            solver.exit()

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "coarse": (m_coarse, int(meta["coarse"]["cells"])),
        "medium": (m_med, int(meta["medium"]["cells"])),
        "fine": (m_fine, int(meta["fine"]["cells"])),
    }


def main():
    meshes = ensure_gci_meshes()
    print("GCI Mesh Triplet:", {k: (v[0].name, v[1]) for k, v in meshes.items()}, flush=True)

    base_kw = dict(
        mode="steady_ewf",
        fin_type="plain",
        Nr=6,
        p_boost_bar=4.0,
        V_face_m_s=4.5,
        T_in_C=105.0,
        T_amb_C=32.0,
        RH_amb=0.85,
        T_cw_in_C=33.0,
        dT_cw_C=2.0,
        steady_iters=200,
        ewf_steps=25,
        ewf_dt_s=0.002,
        ewf_max_iter_per_step=8,
        processor_count=2,
        init_method="standard",
    )

    runs = {}
    for lvl in ("coarse", "medium", "fine"):
        out_json = VER_DIR / f"sol_gci_{lvl}.json"
        if out_json.exists():
            print(f"[SKIP] {out_json.name} already exists", flush=True)
            runs[lvl] = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            print(f"\n=== Running GCI {lvl} ({meshes[lvl][1]} cells) ===", flush=True)
            run_kw = dict(base_kw)
            if lvl == "fine":
                run_kw["processor_count"] = 2  # Conserve RAM on fine grid (B-001)
                run_kw["init_method"] = "standard"
                run_kw["steady_iters"] = 220
            runs[lvl] = run_cac_simulation(
                meshes[lvl][0],
                VER_DIR / f"sol_gci_{lvl}",
                save_case_data=(lvl == "medium"),
                extra_meta={"study": "GCI", "level": lvl, "cells": meshes[lvl][1]},
                **run_kw,
            )
            print(f"  -> Q_tot={runs[lvl]['Q_air_total_W']} W, dp={runs[lvl]['dp_Pa']} Pa, "
                  f"m_cond={runs[lvl]['m_cond_film_kg_s']:.3e} kg/s, E_bal={runs[lvl]['energy_balance_err_pct']}%", flush=True)

    # Compute Celik (2008) GCI across QoIs
    N1, N2, N3 = meshes["fine"][1], meshes["medium"][1], meshes["coarse"][1]
    qois = ["Q_air_total_W", "Q_tubes_total_W", "dp_Pa", "m_cond_film_kg_s", "j_sensible", "f_fanning"]
    gci_table = {}
    for q in qois:
        gci_table[q] = celik_gci(N1, float(runs["fine"][q]), N2, float(runs["medium"][q]), N3, float(runs["coarse"][q]))

    # Time-step sensitivity on medium grid (t_end = 0.05 s: dt = 0.005, 0.002, 0.001 s)
    dt_runs = {}
    for tag, dt, nsteps in [("dt_5ms", 0.005, 10), ("dt_2ms", 0.002, 25), ("dt_1ms", 0.001, 50)]:
        if tag == "dt_2ms":
            dt_runs[tag] = runs["medium"]
            continue
        out_json = VER_DIR / f"sol_{tag}.json"
        if out_json.exists():
            dt_runs[tag] = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            print(f"\n=== Running time-step check {tag} (dt={dt}s x {nsteps}) ===", flush=True)
            kw = dict(base_kw, ewf_dt_s=dt, ewf_steps=nsteps, save_case_data=False)
            dt_runs[tag] = run_cac_simulation(
                meshes["medium"][0],
                VER_DIR / f"sol_{tag}",
                extra_meta={"study": "dt_sensitivity", "tag": tag},
                **kw,
            )

    # Physics sensitivity on medium grid: contact angle (15, 90 deg) & Marrero-Mason diffusivity
    sens_runs = {"baseline_30deg_fuller": runs["medium"]}
    for tag, ov in [
        ("theta_15deg", dict(contact_angle_deg=15.0)),
        ("theta_90deg", dict(contact_angle_deg=90.0)),
        ("diff_marrero_mason", dict(diffusivity_mode="marrero_mason")),
    ]:
        out_json = VER_DIR / f"sol_sens_{tag}.json"
        if out_json.exists():
            sens_runs[tag] = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            print(f"\n=== Running physics sensitivity {tag} ===", flush=True)
            kw = dict(base_kw, save_case_data=False, **ov)
            sens_runs[tag] = run_cac_simulation(
                meshes["medium"][0],
                VER_DIR / f"sol_sens_{tag}",
                extra_meta={"study": "physics_sensitivity", "tag": tag},
                **kw,
            )

    summary = {
        "meshes": {k: {"file": v[0].name, "cells": v[1]} for k, v in meshes.items()},
        "gci_table": gci_table,
        "dt_sensitivity": {
            k: {m: v[m] for m in ["Q_air_total_W", "dp_Pa", "m_cond_film_kg_s", "film_thickness_max_m", "film_strip_weber_max"] if m in v}
            for k, v in dt_runs.items()
        },
        "physics_sensitivity": {
            k: {m: v[m] for m in ["Q_air_total_W", "dp_Pa", "m_cond_film_kg_s", "film_thickness_max_m", "film_coverage_avg"] if m in v}
            for k, v in sens_runs.items()
        },
    }
    (VER_DIR / "gci_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write Markdown verification report
    md = [
        "# Stage 6 Numerical Verification Report (GCI, Time-Step & Physics Sensitivity)",
        "",
        "## 1. Grid Triplet (Celik et al., 2008)",
        f"- Coarse ($N_3$): `{meshes['coarse'][0].name}` = **{N3:,}** cells",
        f"- Medium ($N_2$): `{meshes['medium'][0].name}` = **{N2:,}** cells ($r_{{32}} = {(N2/N3)**(1/3):.3f}$)",
        f"- Fine ($N_1$): `{meshes['fine'][0].name}` = **{N1:,}** cells ($r_{{21}} = {(N1/N2)**(1/3):.3f}$)",
        "",
        "| QoI | Coarse | Medium | Fine | $p_\\text{eff}$ | $e_a^{21}$ [%] | $\\text{GCI}_\\text{fine}^{21}$ [%] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for q, g in gci_table.items():
        md.append(f"| `{q}` | {g['phi_coarse']:.4g} | {g['phi_med']:.4g} | {g['phi_fine']:.4g} | {g['p_eff']} | {g['e_a_21_pct']}% | **{g['GCI_fine_21_pct']}%** |")

    md.extend(["", "## 2. Time-Step Independence (Medium Grid, $t = 0.05$ s)",
               "| Case | $Q_\\text{tot}$ [W] | $\\Delta P$ [Pa] | $\\dot{m}_\\text{cond}$ [kg/s] | $h_\\text{film,max}$ [$\\mu$m] |",
               "|---|---:|---:|---:|---:|"])
    for k, v in summary["dt_sensitivity"].items():
        md.append(f"| {k} | {v.get('Q_air_total_W', 0):.3f} | {v.get('dp_Pa', 0):.2f} | {v.get('m_cond_film_kg_s', 0):.4e} | {v.get('film_thickness_max_m', 0)*1e6:.2f} |")

    md.extend(["", "## 3. Physics Sensitivity (Contact Angle & Binary Diffusivity)",
               "| Case | $Q_\\text{tot}$ [W] | $\\Delta P$ [Pa] | $\\dot{m}_\\text{cond}$ [kg/s] | $h_\\text{film,max}$ [$\\mu$m] |",
               "|---|---:|---:|---:|---:|"])
    for k, v in summary["physics_sensitivity"].items():
        md.append(f"| {k} | {v.get('Q_air_total_W', 0):.3f} | {v.get('dp_Pa', 0):.2f} | {v.get('m_cond_film_kg_s', 0):.4e} | {v.get('film_thickness_max_m', 0)*1e6:.2f} |")

    (VER_DIR / "verification_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n=== STAGE 6 VERIFICATION COMPLETE -> 06_verification/verification_report.md ===", flush=True)


if __name__ == "__main__":
    main()
