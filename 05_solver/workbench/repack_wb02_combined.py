"""
Rebuild 02_CAC_Fin_Geometry_Comparison.wbpj / .wbpz cleanly with:
  - Plain_6Row (CAD + Fluent + Results)
  - Wavy_6Row (CAD + Fluent + Results)
  - Louvered_6Row (CAD + Fluent + Results)
  - AllGeometries_PublicationFigures (Combined multi-case Results cell linked to all 3 Fluent Solutions)
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

RUNWB2 = Path(r"C:\Program Files\ANSYS Inc\v252\Framework\bin\Win64\RunWB2.exe")
REPO = Path(__file__).resolve().parents[2]
WB_DIR = REPO / "05_solver/workbench"


def main():
    out_wbpj = (WB_DIR / "02_CAC_Fin_Geometry_Comparison.wbpj").resolve()
    out_wbpz = (WB_DIR / "02_CAC_Fin_Geometry_Comparison.wbpz").resolve()
    out_files = WB_DIR / "02_CAC_Fin_Geometry_Comparison_files"
    log_file = (WB_DIR / "02_CAC_Fin_Geometry_Comparison.wb.log").resolve()

    # Clear stale lock / partial files before fresh build
    if out_wbpj.exists():
        out_wbpj.unlink()
    if out_wbpz.exists():
        out_wbpz.unlink()
    if out_files.exists():
        shutil.rmtree(out_files, ignore_errors=True)

    step_plain = REPO / "03_geometry/gate3_tests/gate3_01_plain/assembly_unfrag.step"
    cases = [
        ("Plain_6Row", str(step_plain), str(REPO / "07_doe/results/T2_02.cas.h5"), str(REPO / "07_doe/results/T2_02.dat.h5")),
        ("Wavy_6Row", str(REPO / "07_doe/cad/G02_wavy_Nr6_Fp2p5/assembly_unfrag.step"), str(REPO / "07_doe/results/T2_06.cas.h5"), str(REPO / "07_doe/results/T2_06.dat.h5")),
        ("Louvered_6Row", str(REPO / "07_doe/cad/G03_louvered_Nr6_Fp2p5/assembly_unfrag.step"), str(REPO / "07_doe/results/T2_10.cas.h5"), str(REPO / "07_doe/results/T2_10.dat.h5")),
    ]

    lines = [
        "# encoding: utf-8",
        "import traceback",
        f'log_f = open(r"{log_file}", "w")',
        "def log(m):",
        '    log_f.write(str(m) + "\\n")',
        "    log_f.flush()",
        "try:",
        '    log("=== Fresh Workbench 2025 R2 Multi-Geometry Packaging Started ===")',
        "    sol_comps = []",
    ]
    for idx, (name, step_p, cas_p, dat_p) in enumerate(cases, 1):
        lines.extend([
            f'    sys_g{idx} = GetTemplate(TemplateName="Geometry").CreateSystem()',
            f'    sys_g{idx}.DisplayText = "{name}_CAD"',
            f'    sys_g{idx}.GetContainer(ComponentName="Geometry").SetFile(FilePath=r"{step_p}")',
            f'    sys_f{idx} = GetTemplate(TemplateName="FLUENT").CreateSystem()',
            f'    sys_f{idx}.DisplayText = "{name}_Fluent"',
            f'    setup_{idx} = sys_f{idx}.GetContainer(ComponentName="Setup")',
            f'    sol_{idx} = sys_f{idx}.GetContainer(ComponentName="Solution")',
            f'    setup_{idx}.Import(FilePath=r"{cas_p}", FileType="Case")',
            f'    Fluent.ImportFinalData(Container=sol_{idx}, FilePath=r"{dat_p}")',
            f'    sys_r{idx} = GetTemplate(TemplateName="Results").CreateSystem(Position="Right", RelativeTo=sys_f{idx})',
            f'    sys_r{idx}.DisplayText = "{name}_Results"',
            f'    sc_{idx} = sys_f{idx}.GetComponent(Name="Solution")',
            f'    sc_{idx}.TransferData(TargetComponent=sys_r{idx}.GetComponent(Name="Results"))',
            f'    sol_comps.append(sc_{idx})',
            f'    log("[OK] Packaged {name} (CAD + Fluent + Results)")',
        ])

    lines.extend([
        '    sys_comb = GetTemplate(TemplateName="Results").CreateSystem(Position="Below", RelativeTo=sys_r3)',
        '    sys_comb.DisplayText = "AllGeometries_PublicationFigures"',
        '    comb_res = sys_comb.GetComponent(Name="Results")',
        '    for sc in sol_comps:',
        '        sc.TransferData(TargetComponent=comb_res)',
        '    log("[OK] Linked all 3 Fluent Solutions into AllGeometries_PublicationFigures combined Results cell")',
        f'    Save(FilePath=r"{out_wbpj}", Overwrite=True)',
        f'    log("[OK] Saved {out_wbpj}")',
        f'    Archive(FilePath=r"{out_wbpz}", IncludeExternalImportedFiles=True)',
        f'    log("[OK] Archived {out_wbpz}")',
        "except Exception:",
        '    log("FATAL:\\n" + traceback.format_exc())',
        "finally:",
        "    log_f.close()",
    ])

    wbjn = WB_DIR / "02_CAC_Fin_Geometry_Comparison.wbjn"
    wbjn.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rel_wbjn = str(wbjn.relative_to(REPO))
    subprocess.run([str(RUNWB2), "-B", "-R", rel_wbjn], check=True)
    print(log_file.read_text(encoding="utf-8"))
    print(f"WBPZ size: {out_wbpz.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
