"""
Reusable ANSYS Workbench 2025 R2 GUI project packager (.wbpj + self-contained .wbpz).

Packages one or more marine CAC simulation cases (optional CAD .step + Fluent .cas.h5 + .dat.h5)
into an inspectable Workbench 2025 R2 project with linked CFD-Post Results systems.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

RUNWB2 = Path(r"C:\Program Files\ANSYS Inc\v252\Framework\bin\Win64\RunWB2.exe")


def build_wb_journal(
    cases: list[dict],
    out_wbpj: Path,
    out_wbpz: Path | None = None,
    log_file: Path | None = None,
) -> str:
    """
    Generate a Workbench 2025 R2 .wbjn script.
    Each item in `cases` is a dict:
      {
        "name": "Baseline_6Row_Plain",
        "step_path": "optional/path/to/assembly_unfrag.step",
        "case_path": "path/to/case.cas.h5",
        "data_path": "optional/path/to/case.dat.h5",
        "attach_results": True,
      }
    """
    out_wbpj = Path(out_wbpj).resolve()
    out_wbpz = Path(out_wbpz).resolve() if out_wbpz else out_wbpj.with_suffix(".wbpz")
    log_file = Path(log_file).resolve() if log_file else out_wbpj.with_suffix(".wb.log")

    lines = [
        "# encoding: utf-8",
        "import traceback",
        f'log_f = open(r"{log_file}", "w")',
        "def log(m):",
        '    log_f.write(str(m) + "\\n")',
        "    log_f.flush()",
        "try:",
        '    log("=== Workbench 2025 R2 Project Packaging Started ===")',
    ]

    for idx, c in enumerate(cases, 1):
        name = c["name"]
        step_p = str(Path(c["step_path"]).resolve()) if c.get("step_path") else ""
        case_p = str(Path(c["case_path"]).resolve())
        data_p = str(Path(c["data_path"]).resolve()) if c.get("data_path") else ""
        attach_res = bool(c.get("attach_results", True))

        if step_p:
            lines.extend([
                f'    sys_g{idx} = GetTemplate(TemplateName="Geometry").CreateSystem()',
                f'    sys_g{idx}.DisplayText = "{name}_CAD"',
                f'    sys_g{idx}.GetContainer(ComponentName="Geometry").SetFile(FilePath=r"{step_p}")',
                f'    log("[OK] Geometry attached: {name}_CAD")',
            ])

        lines.extend([
            f'    sys_f{idx} = GetTemplate(TemplateName="FLUENT").CreateSystem()',
            f'    sys_f{idx}.DisplayText = "{name}_Fluent"',
            f'    setup_{idx} = sys_f{idx}.GetContainer(ComponentName="Setup")',
            f'    sol_{idx} = sys_f{idx}.GetContainer(ComponentName="Solution")',
            f'    setup_{idx}.Import(FilePath=r"{case_p}", FileType="Case")',
            f'    log("[OK] setup.Import(Case): {name}")',
        ])

        if data_p:
            lines.extend([
                f'    try:',
                f'        Fluent.ImportFinalData(Container=sol_{idx}, FilePath=r"{data_p}")',
                f'        log("[OK] Fluent.ImportFinalData: {name}")',
                f'    except Exception as ex_d1:',
                f'        log("[INFO] Fluent.ImportFinalData fallback: " + str(ex_d1))',
                f'        try:',
                f'            sol_{idx}.ImportInitialData(FilePath=r"{data_p}")',
                f'            log("[OK] sol.ImportInitialData: {name}")',
                f'        except Exception as ex_d2:',
                f'            log("[WARN] Data import skipped: " + str(ex_d2))',
            ])

        if attach_res:
            lines.extend([
                f'    try:',
                f'        sys_r{idx} = GetTemplate(TemplateName="Results").CreateSystem(Position="Right", RelativeTo=sys_f{idx})',
                f'        sys_r{idx}.DisplayText = "{name}_Results"',
                f'        sol_comp_{idx} = sys_f{idx}.GetComponent(Name="Solution")',
                f'        res_comp_{idx} = sys_r{idx}.GetComponent(Name="Results")',
                f'        sol_comp_{idx}.TransferData(TargetComponent=res_comp_{idx})',
                f'        log("[OK] Linked Results (CFD-Post): {name}")',
                f'    except Exception as ex_r:',
                f'        log("[WARN] Results link skipped: " + str(ex_r))',
            ])

    lines.extend([
        f'    Save(FilePath=r"{out_wbpj}", Overwrite=True)',
        f'    log("[OK] Saved project: {out_wbpj}")',
        f'    Archive(FilePath=r"{out_wbpz}", IncludeExternalImportedFiles=True)',
        f'    log("[OK] Archived project: {out_wbpz}")',
        "except Exception:",
        '    log("FATAL:\\n" + traceback.format_exc())',
        "finally:",
        "    log_f.close()",
    ])
    return "\n".join(lines) + "\n"


def pack_workbench_project(
    cases: list[dict],
    out_wbpj: Path | str,
    out_wbpz: Path | str | None = None,
) -> Path:
    out_wbpj = Path(out_wbpj).resolve()
    out_wbpj.parent.mkdir(parents=True, exist_ok=True)
    out_wbpz = Path(out_wbpz).resolve() if out_wbpz else out_wbpj.with_suffix(".wbpz")
    wbjn = out_wbpj.with_suffix(".wbjn")
    log_f = out_wbpj.with_suffix(".wb.log")

    wbjn.write_text(build_wb_journal(cases, out_wbpj, out_wbpz, log_f), encoding="utf-8")
    # Pass path relative to CWD if possible (avoids spaces in RunWB2 -R CLI parsing)
    try:
        rel_wbjn = str(wbjn.relative_to(Path.cwd()))
    except ValueError:
        rel_wbjn = str(wbjn)
    subprocess.run([str(RUNWB2), "-B", "-R", rel_wbjn], check=True)
    return out_wbpj


if __name__ == "__main__":
    # Smoke test packing stage5_probe_steady into CAC_Baseline_Probe.wbpj/.wbpz
    cases = [
        {
            "name": "Baseline_6Row_Plain",
            "step_path": "03_geometry/gate3_tests/gate3_01_plain/assembly_unfrag.step",
            "case_path": "05_solver/cases/stage5_probe_steady.cas.h5",
            "data_path": "05_solver/cases/stage5_probe_steady.dat.h5",
            "attach_results": True,
        }
    ]
    out = pack_workbench_project(
        cases,
        out_wbpj="05_solver/workbench/CAC_Baseline_Probe.wbpj",
        out_wbpz="05_solver/workbench/CAC_Baseline_Probe.wbpz",
    )
    print("Packaged:", out)
    print(out.with_suffix(".wb.log").read_text(encoding="utf-8"))
