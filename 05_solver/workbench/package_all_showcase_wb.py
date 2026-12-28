"""
Package all final converged marine CAC showcase simulations into inspectable
ANSYS Workbench 2025 R2 GUI projects (.wbpj + self-contained .wbpz) and write
WORKBENCH_GUI_GUIDE.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "05_solver/workbench"))
from pack_wb_project import pack_workbench_project

WB_DIR = REPO_ROOT / "05_solver/workbench"


def package_all():
    packages = []

    # 1. Baseline 6-Row Plain CAC (Converged GCI Medium + Transient EWF/DPM)
    p1_cases = []
    gci_med_cas = REPO_ROOT / "06_verification/sol_gci_medium.cas.h5"
    gci_med_dat = REPO_ROOT / "06_verification/sol_gci_medium.dat.h5"
    step_plain = REPO_ROOT / "03_geometry/gate3_tests/gate3_01_plain/assembly_unfrag.step"
    if gci_med_cas.exists():
        p1_cases.append({
            "name": "CAC_Baseline_Plain_SteadyEWF",
            "step_path": str(step_plain),
            "case_path": str(gci_med_cas),
            "data_path": str(gci_med_dat) if gci_med_dat.exists() else "",
            "attach_results": True,
        })
    t2_plain_cas = REPO_ROOT / "07_doe/results/T2_02.cas.h5"
    t2_plain_dat = REPO_ROOT / "07_doe/results/T2_02.dat.h5"
    if t2_plain_cas.exists():
        p1_cases.append({
            "name": "CAC_Baseline_Plain_Transient_EWF_DPM",
            "step_path": "",
            "case_path": str(t2_plain_cas),
            "data_path": str(t2_plain_dat) if t2_plain_dat.exists() else "",
            "attach_results": True,
        })
    if p1_cases:
        out1 = pack_workbench_project(p1_cases, WB_DIR / "01_CAC_Baseline_Plain_6Row.wbpj")
        packages.append(("01_CAC_Baseline_Plain_6Row", out1))

    # 2. Fin-Geometry Comparison (Plain vs Herringbone Wavy vs Louvered at 4 bar, 4.5 m/s, Bonny P95)
    p2_cases = []
    for label, cid, gid in [
        ("Plain_6Row", "T2_02", "G01_plain_Nr6_Fp2p5"),
        ("Wavy_6Row", "T2_06", "G02_wavy_Nr6_Fp2p5"),
        ("Louvered_6Row", "T2_10", "G03_louvered_Nr6_Fp2p5"),
    ]:
        cas = REPO_ROOT / f"07_doe/results/{cid}.cas.h5"
        dat = REPO_ROOT / f"07_doe/results/{cid}.dat.h5"
        step = (
            step_plain if gid == "G01_plain_Nr6_Fp2p5"
            else REPO_ROOT / f"07_doe/cad/{gid}/assembly_unfrag.step"
        )
        if cas.exists():
            p2_cases.append({
                "name": label,
                "step_path": str(step) if step.exists() else "",
                "case_path": str(cas),
                "data_path": str(dat) if dat.exists() else "",
                "attach_results": True,
            })
    if p2_cases:
        out2 = pack_workbench_project(p2_cases, WB_DIR / "02_CAC_Fin_Geometry_Comparison.wbpj")
        packages.append(("02_CAC_Fin_Geometry_Comparison", out2))

    # 3. Multi-Fin-Pitch (3-Fp) Vertical Drainage Case
    p3_cases = []
    for label, cid in [("Drainage_3Fp_Nominal_4p5ms", "T2_15"), ("Drainage_3Fp_HighVel_7p5ms", "T2_16")]:
        cas = REPO_ROOT / f"07_doe/results/{cid}.cas.h5"
        dat = REPO_ROOT / f"07_doe/results/{cid}.dat.h5"
        step = REPO_ROOT / "07_doe/cad/G09_plain_Nr6_Fp2p5_3Fp/assembly_unfrag.step"
        if cas.exists():
            p3_cases.append({
                "name": label,
                "step_path": str(step) if (step.exists() and not p3_cases) else "",
                "case_path": str(cas),
                "data_path": str(dat) if dat.exists() else "",
                "attach_results": True,
            })
    if p3_cases:
        out3 = pack_workbench_project(p3_cases, WB_DIR / "03_CAC_Drainage_3FinPitch.wbpj")
        packages.append(("03_CAC_Drainage_3FinPitch", out3))

    # 4. Experimental Validation Benchmarks (Plain 4-Row & Louvered 3-Row)
    p4_cases = []
    for label, cas_rel, step_rel in [
        ("Val_Plain4_Wet_2ms", "validation/results/val_plain4_wet_u2p0.cas.h5", "validation/results/cad_val_plain4/assembly_unfrag.step"),
        ("Val_Louver3_Wet_2ms", "validation/results/val_louver3_wet_u2p0.cas.h5", "validation/results/cad_val_louver3/assembly_unfrag.step"),
    ]:
        cas = REPO_ROOT / cas_rel
        dat = Path(str(cas).replace(".cas.h5", ".dat.h5"))
        step = REPO_ROOT / step_rel
        if cas.exists():
            p4_cases.append({
                "name": label,
                "step_path": str(step) if step.exists() else "",
                "case_path": str(cas),
                "data_path": str(dat) if dat.exists() else "",
                "attach_results": True,
            })
    if p4_cases:
        out4 = pack_workbench_project(p4_cases, WB_DIR / "04_CAC_Validation_Benchmarks.wbpj")
        packages.append(("04_CAC_Validation_Benchmarks", out4))

    guide = [
        "# ANSYS Workbench 2025 R2 GUI Inspection Guide",
        "",
        "All showcase marine CAC simulations are packaged as both native Workbench projects (`.wbpj` + `_files`) "
        "and portable single-file archives (`.wbpz`, open via **File -> Restore Archive...** in ANSYS Workbench 2025 R2).",
        "",
        "## Packaged Projects",
    ]
    for name, path in packages:
        guide.append(f"- **`{name}.wbpj` / `{name}.wbpz`**: `{path.name}` (CAD Geometry + Fluent Setup/Solution + linked CFD-Post Results)")
    guide.extend([
        "",
        "## Inspecting Results in GUI",
        "1. Open any `.wbpj` (or restore `.wbpz`) in **ANSYS Workbench 2025 R2**.",
        "2. Double-click **Geometry** to inspect the conformal fluid/solid STEP CAD in SpaceClaim/Discovery.",
        "3. Double-click **Setup** or **Solution** to open **ANSYS Fluent 2025 R2 GUI** with the mesh, boundary conditions, "
        "SST k-omega + Species Transport + Eulerian Wall Film (EWF) + DPM settings, and converged flow/film solution loaded.",
        "4. In Fluent GUI (**Results -> Graphics -> Contours**), inspect:",
        "   - `Temperature` on `wall_cht_*` and mid-plane slice (`z = Fp/2`),",
        "   - `Species -> Mass fraction of h2o` across Rows 1–6,",
        "   - `Wall Film -> Film Thickness`, `Film Coverage`, `Film Phase Change Rate`, and `Film Stripping Weber Number`.",
        "5. Double-click **Results** to launch **CFD-Post** directly from the linked Fluent Solution cell.",
    ])
    (WB_DIR / "WORKBENCH_GUI_GUIDE.md").write_text("\n".join(guide) + "\n", encoding="utf-8")
    print(f"Packaged {len(packages)} Workbench GUI projects and wrote WORKBENCH_GUI_GUIDE.md")


if __name__ == "__main__":
    package_all()
