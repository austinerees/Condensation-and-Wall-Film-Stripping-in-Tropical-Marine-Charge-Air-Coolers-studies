"""
Master ANSYS CFD-Post 2025 R2 Publication Figure Extractor, CSV Exporter & Persistent State Builder.

Strictly reads existing converged .cas.h5 / .dat.h5 archives (Cases 2, 4, 5, 6, 8) without
altering domain geometry, locks identical camera/zoom/colormap/min-max across Plain, Herringbone
Wavy, and Louvered fin cores, exports raw ultra-high-resolution renders for Figs 2, 3, 7, 8, and 9,
exports fin-surface node coordinates & wall temperatures (Tw [degC]) to CSVs directly from CFD-Post,
and persists named CFD-Post locations, contours, legends, and camera views into:
  - 05_solver/workbench/postprocessing_states/Case2_Plain_PublicationFigures.cst
  - 05_solver/workbench/postprocessing_states/Case4_Wavy_PublicationFigures.cst
  - 05_solver/workbench/postprocessing_states/Case5_Louvered_PublicationFigures.cst
  - 05_solver/workbench/postprocessing_states/Case6_Extreme_Plain_PublicationFigures.cst
  - 05_solver/workbench/postprocessing_states/Case8_ThreePitch_Plain_PublicationFigures.cst
  - 05_solver/workbench/postprocessing_states/AllGeometries_PublicationFigures.cst
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

CFDPOST = r"C:\Program Files\ANSYS Inc\v252\CFD-Post\bin\cfdpost.exe"
REPO = Path(__file__).resolve().parents[1]
RES_DIR = REPO / "07_doe/results"
OUT_RAW = REPO / "10_figures/ansys_pub_panels"
POST_DIR = REPO / "08_postprocessing"
STATES_DIR = REPO / "05_solver/workbench/postprocessing_states"

for d in (OUT_RAW, POST_DIR, STATES_DIR):
    d.mkdir(parents=True, exist_ok=True)

TUBES = "tube_inner_r1, tube_inner_r2, tube_inner_r3, tube_inner_r4, tube_inner_r5, tube_inner_r6"


def get_cfdpost_cht_walls(cas_path: Path) -> list[str]:
    dc = netCDF4.Dataset(str(cas_path), "r")
    try:
        names = str(dc["meshes"]["1"]["faces"]["zoneTopology"]["name"][0]).split(";")
        cht = [
            n.replace("-", " ")
            for n in names
            if ("wall_cht_" in n or ("solid-" in n and "interior" not in n)) and not n.endswith("-shadow")
        ]
        return sorted(cht)
    finally:
        dc.close()


def hardcopy(out_png: Path, w: int = 3200, h: int = 860) -> str:
    return f"""
HARDCOPY:
  Antialiasing = On
  Hardcopy Filename = {out_png.as_posix()}
  Hardcopy Format = png
  Hardcopy Tolerance = 0.0001
  Image Height = {h}
  Image Scale = 100
  Image Width = {w}
  Screen Capture = Off
  Use Screen Size = Off
  White Background = On
END
> print
"""


def run_cse(tag: str, cse_text: str):
    p = OUT_RAW / f"{tag}.cse"
    p.write_text(cse_text, encoding="utf-8")
    res = subprocess.run([CFDPOST, "-batch", str(p)], capture_output=True, text=True)
    if res.returncode != 0 or "-- ERROR --" in res.stdout:
        print(f"[WARN] {tag} CFD-Post:\n{res.stdout[-1500:]}\n{res.stderr[-800:]}")
    else:
        print(f"[OK] CFD-Post batch {tag} succeeded")


# Locked identical camera for Fig 7 (a)-(d) across Plain, Wavy, Louvered (tight on 6-row active core + buffer)
CAM_FIG7_CORE = """
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00050
    Scale = 23.8
    Pan = 0.0, 0.0
    Rotation Quaternion = 0, 0, 0, 1
  END
END
"""

# Locked identical camera for Fig 8 (a)-(d) across Plain, Wavy, Louvered, Extreme (full 6-row core + white extension frame)
CAM_FIG8_FILM = """
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 24.5
    Pan = 0.0, 0.0
    Rotation Quaternion = 0, 0, 0, 1
  END
END
"""

# Locked identical shallow 3-D isometric camera for Fig 2 (b)-(d) across Plain, Wavy, Louvered
CAM_FIG2_ZOOM = """
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 34.5
    Pan = 0.0, 0.0
    Rotation Quaternion = 0.25, -0.17, 0.04, 0.952
  END
END
"""


def run_all_cfdpost_batches():
    cht_plain = ", ".join(get_cfdpost_cht_walls(RES_DIR / "T2_02.cas.h5"))
    cht_wavy = ", ".join(get_cfdpost_cht_walls(RES_DIR / "T2_06.cas.h5"))
    cht_louver = ", ".join(get_cfdpost_cht_walls(RES_DIR / "T2_10.cas.h5"))
    cht_3fp = ", ".join(get_cfdpost_cht_walls(RES_DIR / "T2_15.cas.h5"))

    # =========================================================================
    # 1. CASE 2 — PLAIN PLATE FIN (T2_02: 4 bar(a), 4.5 m/s, t = 0.30 s)
    # =========================================================================
    csv_tw_plain = (POST_DIR / "fin_surface_Tw_Plain_cfdpost.csv").as_posix()
    csv_mg_plain = (POST_DIR / "midgap_fields_Plain_cfdpost.csv").as_posix()
    cst_plain = (STATES_DIR / "Case2_Plain_PublicationFigures.cst").as_posix()

    cse_plain = f"""
> load filename={(RES_DIR / 'T2_02.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
END

# --- Fig 2a: Full 3-D Tilted Shallow Isometric Domain & Color-Coded BCs ---
SURFACE GROUP:Fig02a_Domain_CHT_Core
  Location List = {cht_plain}
  Colour Mode = Constant
  Colour = 0.65, 0.44, 0.24
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Specular Lighting = On
  Visibility = On
END
SURFACE GROUP:Fig02a_Domain_Coolant_Tubes
  Location List = {TUBES}
  Colour Mode = Constant
  Colour = 0.04, 0.46, 0.90
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Visibility = On
END
SURFACE GROUP:Fig02a_Domain_Inlet
  Location List = inlet
  Colour Mode = Constant
  Colour = 0.84, 0.14, 0.12
  Draw Faces = On
  Draw Lines = On
  Line Width = 4
  Visibility = On
END
SURFACE GROUP:Fig02a_Domain_Outlet
  Location List = outlet
  Colour Mode = Constant
  Colour = 0.05, 0.58, 0.54
  Draw Faces = On
  Draw Lines = On
  Line Width = 4
  Visibility = On
END
SURFACE GROUP:Fig02a_Domain_Fluid_Ext
  Location List = sym_01, sym_02, sym_03, sym_04, sym_05, sym_06, sym_07, sym_08, sym_09, sym_10, sym_11, sym_12
  Colour Mode = Constant
  Colour = 0.66, 0.80, 0.90
  Transparency = 0.68
  Draw Faces = On
  Draw Lines = Off
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.108, 0.0075, 0.00125
    Scale = 12.2
    Pan = 0.0, 0.0
    Rotation Quaternion = 0.21, -0.15, 0.03, 0.966
  END
END
> show /SURFACE GROUP:Fig02a_Domain_CHT_Core, /SURFACE GROUP:Fig02a_Domain_Coolant_Tubes, /SURFACE GROUP:Fig02a_Domain_Inlet, /SURFACE GROUP:Fig02a_Domain_Outlet, /SURFACE GROUP:Fig02a_Domain_Fluid_Ext, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig02a_Domain.png", 3600, 960)}

# --- Fig 2b: Zoomed 3-D Isometric Plain Plate Fin Core ---
> hide /SURFACE GROUP:Fig02a_Domain_Fluid_Ext, /SURFACE GROUP:Fig02a_Domain_Inlet, /SURFACE GROUP:Fig02a_Domain_Outlet, view=/VIEW:View 1
{CAM_FIG2_ZOOM}
> update
{hardcopy(OUT_RAW / "Fig02b_Plain_Zoom.png", 2400, 900)}

# --- Fig 3a & 3b: Conformal Poly-Hexcore & Row-3 Prism BL Mesh ---
> hide /SURFACE GROUP:Fig02a_Domain_CHT_Core, /SURFACE GROUP:Fig02a_Domain_Coolant_Tubes, view=/VIEW:View 1
PLANE:Fig03a_Mesh_Full
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Constant
  Colour = 0.92, 0.94, 0.96
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.22, 0.24, 0.28
  Line Width = 1
  Lighting = Off
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.088, 0.0075, 0.00050
    Scale = 19.5
    Pan = 0.0, 0.0
    Rotation Quaternion = 0, 0, 0, 1
  END
END
> show /PLANE:Fig03a_Mesh_Full, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig03a_Mesh_Full.png", 3600, 820)}

VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.065, 0.0052, 0.00050
    Scale = 112.0
    Pan = 0.0, 0.0
    Rotation Quaternion = 0, 0, 0, 1
  END
END
> update
{hardcopy(OUT_RAW / "Fig03b_Mesh_Prism_Zoom.png", 2400, 1280)}

# --- Persistent z = Hz/2 Reference Plane (1.25 mm) & Fluid Mid-Gap Plane (0.50 mm) ---
> hide /PLANE:Fig03a_Mesh_Full, view=/VIEW:View 1
PLANE:MidPlane_z_Hz2_Plain
  Option = XY Plane
  Z = 0.00125 [m]
  Colour Mode = Variable
  Colour Variable = Temperature
  Range = User Specified
  Min = 315.0 [K]
  Max = 375.0 [K]
  Visibility = Off
END

# --- Fig 7a-c (Plain): Locked Fluid Mid-Gap (z = 0.50 mm, clear across all 3 geometries) ---
PLANE:Fig07a_Vel_Plain
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = Velocity
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m s^-1]
  Max = 12.0 [m s^-1]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
{CAM_FIG7_CORE}
> show /PLANE:Fig07a_Vel_Plain, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07a_Vel_Plain.png", 2600, 620)}

> hide /PLANE:Fig07a_Vel_Plain, view=/VIEW:View 1
PLANE:Fig07b_Temp_Plain
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = Temperature
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 315.0 [K]
  Max = 375.0 [K]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
> show /PLANE:Fig07b_Temp_Plain, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07b_Temp_Plain.png", 2600, 620)}

> hide /PLANE:Fig07b_Temp_Plain, view=/VIEW:View 1
PLANE:Fig07c_H2O_Plain
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = h2o.Mass Fraction
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0210
  Max = 0.0250
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
> show /PLANE:Fig07c_H2O_Plain, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07c_H2O_Plain.png", 2600, 620)}

# --- Fig 7d (Plain): 3-D Coupled CHT Surface Wall Shear Stress (0.0 - 3.5 Pa) ---
> hide /PLANE:Fig07c_H2O_Plain, view=/VIEW:View 1
SURFACE GROUP:Fig07d_Shear_Plain
  Location List = {cht_plain}
  Colour Mode = Variable
  Colour Variable = Wall Shear
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [Pa]
  Max = 3.5 [Pa]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
> show /SURFACE GROUP:Fig07d_Shear_Plain, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07d_Shear_Plain.png", 2600, 620)}

# --- Fig 8a (Plain): 3-D Eulerian Wall-Film Thickness (0.0 - 1.6 um) ---
> hide /SURFACE GROUP:Fig07d_Shear_Plain, view=/VIEW:View 1
SURFACE GROUP:Fig08a_Film_Plain
  Location List = {cht_plain}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
{CAM_FIG8_FILM}
> show /SURFACE GROUP:Fig08a_Film_Plain, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08a_Film_Plain.png", 3600, 760)}

# --- Fig 9a (Plain): Persistent Fin-Surface Wall Temperature Contour (42 - 72 C) + CSV Export ---
SURFACE GROUP:Fig09a_Tw_Plain
  Location List = {cht_plain}
  Colour Mode = Variable
  Colour Variable = Temperature
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 315.15 [K]
  Max = 345.15 [K]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = Off
END
EXPORT:
  Export File = {csv_tw_plain}
  Export Type = Generic
  Location List = /SURFACE GROUP:Fig09a_Tw_Plain
  Variable List = Temperature, Film Thickness, Wall Shear
  Export Geometry = On
  Export Connectivity = Off
  Export Node Numbers = Off
  Include Header = On
  Overwrite = On
  Separator = ", "
END
> export
EXPORT:
  Export File = {csv_mg_plain}
  Export Type = Generic
  Location List = /PLANE:Fig07a_Vel_Plain
  Variable List = Velocity, Temperature, h2o.Mass Fraction
  Export Geometry = On
  Export Connectivity = Off
  Export Node Numbers = Off
  Include Header = On
  Overwrite = On
  Separator = ", "
END
> export

# Save standalone interactive state for Case 2 (Plain) with Fig08a visible & all objects organized
DEFAULT LEGEND:Default Legend View 1
  Visibility = On
  Legend Plot = /SURFACE GROUP:Fig08a_Film_Plain
END
> update
> savestate filename={cst_plain}
> quit
"""
    run_cse("pub_case2_plain", cse_plain)

    # =========================================================================
    # 2. CASE 4 — HERRINGBONE WAVY FIN (T2_06: 4 bar(a), 4.5 m/s, t = 0.30 s)
    # =========================================================================
    csv_tw_wavy = (POST_DIR / "fin_surface_Tw_Wavy_cfdpost.csv").as_posix()
    csv_mg_wavy = (POST_DIR / "midgap_fields_Wavy_cfdpost.csv").as_posix()
    cst_wavy = (STATES_DIR / "Case4_Wavy_PublicationFigures.cst").as_posix()

    cse_wavy = f"""
> load filename={(RES_DIR / 'T2_06.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
END

# --- Fig 2c: Zoomed 3-D Isometric Herringbone Wavy Fin Core ---
SURFACE GROUP:Fig02c_Wavy_Core
  Location List = {cht_wavy}
  Colour Mode = Constant
  Colour = 0.65, 0.44, 0.24
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Specular Lighting = On
  Visibility = On
END
SURFACE GROUP:Fig02c_Wavy_Coolant
  Location List = {TUBES}
  Colour Mode = Constant
  Colour = 0.04, 0.46, 0.90
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Visibility = On
END
{CAM_FIG2_ZOOM}
> show /SURFACE GROUP:Fig02c_Wavy_Core, /SURFACE GROUP:Fig02c_Wavy_Coolant, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig02c_Wavy_Zoom.png", 2400, 900)}

# --- Fig 3c: 3-D Angled Surface-Mesh Zoom of Herringbone Wavy Fin ---
SURFACE GROUP:Fig03c_Mesh_Wavy
  Location List = {cht_wavy}
  Colour Mode = Constant
  Colour = 0.92, 0.94, 0.96
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.22, 0.24, 0.28
  Line Width = 1
  Lighting = On
  Visibility = On
END
> hide /SURFACE GROUP:Fig02c_Wavy_Core, view=/VIEW:View 1
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.065, 0.0075, 0.00125
    Scale = 48.0
    Pan = 0.0, 0.0
    Rotation Quaternion = 0.24, -0.20, 0.05, 0.948
  END
END
> show /SURFACE GROUP:Fig03c_Mesh_Wavy, /SURFACE GROUP:Fig02c_Wavy_Coolant, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig03c_Mesh_Wavy.png", 2400, 1280)}

# --- Persistent z = Hz/2 Reference Plane & Locked Mid-Gap Fluid Plane (z = 0.50 mm) ---
> hide /SURFACE GROUP:Fig03c_Mesh_Wavy, /SURFACE GROUP:Fig02c_Wavy_Coolant, view=/VIEW:View 1
PLANE:MidPlane_z_Hz2_Wavy
  Option = XY Plane
  Z = 0.00125 [m]
  Colour Mode = Variable
  Colour Variable = Temperature
  Range = User Specified
  Min = 315.0 [K]
  Max = 375.0 [K]
  Visibility = Off
END

# Constant-offset conformal surface following the wavy fin mid-gap (z - 0.5*Aw*sin(2*pi*x/Pl) = 0.55 mm)
LIBRARY:
  CEL:
    EXPRESSIONS:
      WavyMidGapOffset = z - 0.000325 [m] * sin(2 * pi * x / 0.026 [m])
    END
  END
END
USER SCALAR VARIABLE:WavyMidGapCoord
  Expression = WavyMidGapOffset
  Recipe = Expression
END
ISOSURFACE:MidGap_Conformal_Wavy
  Variable = WavyMidGapCoord
  Value = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = Velocity
  Range = User Specified
  Min = 0.0 [m s^-1]
  Max = 12.0 [m s^-1]
  Visibility = Off
END

# --- Fig 7a-c (Wavy): Identical Locked Camera/Zoom/Ranges ---
PLANE:Fig07a_Vel_Wavy
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = Velocity
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m s^-1]
  Max = 12.0 [m s^-1]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
{CAM_FIG7_CORE}
> show /PLANE:Fig07a_Vel_Wavy, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07a_Vel_Wavy.png", 2600, 620)}

> hide /PLANE:Fig07a_Vel_Wavy, view=/VIEW:View 1
PLANE:Fig07b_Temp_Wavy
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = Temperature
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 315.0 [K]
  Max = 375.0 [K]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
> show /PLANE:Fig07b_Temp_Wavy, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07b_Temp_Wavy.png", 2600, 620)}

> hide /PLANE:Fig07b_Temp_Wavy, view=/VIEW:View 1
PLANE:Fig07c_H2O_Wavy
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = h2o.Mass Fraction
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0210
  Max = 0.0250
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
> show /PLANE:Fig07c_H2O_Wavy, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07c_H2O_Wavy.png", 2600, 620)}

# --- Fig 7d (Wavy): 3-D Coupled CHT Wall Shear Stress (0.0 - 3.5 Pa) ---
> hide /PLANE:Fig07c_H2O_Wavy, view=/VIEW:View 1
SURFACE GROUP:Fig07d_Shear_Wavy
  Location List = {cht_wavy}
  Colour Mode = Variable
  Colour Variable = Wall Shear
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [Pa]
  Max = 3.5 [Pa]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
> show /SURFACE GROUP:Fig07d_Shear_Wavy, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07d_Shear_Wavy.png", 2600, 620)}

# --- Fig 8b (Wavy): 3-D Eulerian Wall-Film Thickness (0.0 - 1.6 um) ---
> hide /SURFACE GROUP:Fig07d_Shear_Wavy, view=/VIEW:View 1
SURFACE GROUP:Fig08b_Film_Wavy
  Location List = {cht_wavy}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
{CAM_FIG8_FILM}
> show /SURFACE GROUP:Fig08b_Film_Wavy, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08b_Film_Wavy.png", 3600, 760)}

# --- Fig 9a (Wavy): Persistent Fin-Surface Wall Temperature Contour + CSV Export ---
SURFACE GROUP:Fig09a_Tw_Wavy
  Location List = {cht_wavy}
  Colour Mode = Variable
  Colour Variable = Temperature
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 315.15 [K]
  Max = 345.15 [K]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = Off
END
EXPORT:
  Export File = {csv_tw_wavy}
  Export Type = Generic
  Location List = /SURFACE GROUP:Fig09a_Tw_Wavy
  Variable List = Temperature, Film Thickness, Wall Shear
  Export Geometry = On
  Export Connectivity = Off
  Export Node Numbers = Off
  Include Header = On
  Overwrite = On
  Separator = ", "
END
> export
EXPORT:
  Export File = {csv_mg_wavy}
  Export Type = Generic
  Location List = /PLANE:Fig07a_Vel_Wavy
  Variable List = Velocity, Temperature, h2o.Mass Fraction
  Export Geometry = On
  Export Connectivity = Off
  Export Node Numbers = Off
  Include Header = On
  Overwrite = On
  Separator = ", "
END
> export

DEFAULT LEGEND:Default Legend View 1
  Visibility = On
  Legend Plot = /SURFACE GROUP:Fig08b_Film_Wavy
END
> update
> savestate filename={cst_wavy}
> quit
"""
    run_cse("pub_case4_wavy", cse_wavy)

    # =========================================================================
    # 3. CASE 5 — LOUVERED FIN (T2_10: 4 bar(a), 4.5 m/s, t = 0.30 s)
    # =========================================================================
    csv_tw_louver = (POST_DIR / "fin_surface_Tw_Louvered_cfdpost.csv").as_posix()
    csv_mg_louver = (POST_DIR / "midgap_fields_Louvered_cfdpost.csv").as_posix()
    cst_louver = (STATES_DIR / "Case5_Louvered_PublicationFigures.cst").as_posix()

    cse_louver = f"""
> load filename={(RES_DIR / 'T2_10.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
END

# --- Fig 2d: Zoomed 3-D Isometric Louvered Fin Core ---
SURFACE GROUP:Fig02d_Louvered_Core
  Location List = {cht_louver}
  Colour Mode = Constant
  Colour = 0.65, 0.44, 0.24
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Specular Lighting = On
  Visibility = On
END
SURFACE GROUP:Fig02d_Louvered_Coolant
  Location List = {TUBES}
  Colour Mode = Constant
  Colour = 0.04, 0.46, 0.90
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Visibility = On
END
{CAM_FIG2_ZOOM}
> show /SURFACE GROUP:Fig02d_Louvered_Core, /SURFACE GROUP:Fig02d_Louvered_Coolant, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig02d_Louvered_Zoom.png", 2400, 900)}

# --- Fig 3d: 3-D Angled Surface-Mesh Zoom of Louvered Fin ---
SURFACE GROUP:Fig03d_Mesh_Louvered
  Location List = {cht_louver}
  Colour Mode = Constant
  Colour = 0.92, 0.94, 0.96
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.22, 0.24, 0.28
  Line Width = 1
  Lighting = On
  Visibility = On
END
> hide /SURFACE GROUP:Fig02d_Louvered_Core, view=/VIEW:View 1
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.052, 0.0075, 0.00125
    Scale = 54.0
    Pan = 0.0, 0.0
    Rotation Quaternion = 0.24, -0.20, 0.05, 0.948
  END
END
> show /SURFACE GROUP:Fig03d_Mesh_Louvered, /SURFACE GROUP:Fig02d_Louvered_Coolant, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig03d_Mesh_Louvered.png", 2400, 1280)}

# --- Persistent z = Hz/2 Reference Plane & Locked Mid-Gap Fluid Plane (z = 0.50 mm, clear of 25-deg louvers) ---
> hide /SURFACE GROUP:Fig03d_Mesh_Louvered, /SURFACE GROUP:Fig02d_Louvered_Coolant, view=/VIEW:View 1
PLANE:MidPlane_z_Hz2_Louvered
  Option = XY Plane
  Z = 0.00125 [m]
  Colour Mode = Variable
  Colour Variable = Temperature
  Range = User Specified
  Min = 315.0 [K]
  Max = 375.0 [K]
  Visibility = Off
END
PLANE:MidGap_UpperOffset_Louvered
  Option = XY Plane
  Z = 0.00200 [m]
  Colour Mode = Variable
  Colour Variable = Velocity
  Range = User Specified
  Min = 0.0 [m s^-1]
  Max = 12.0 [m s^-1]
  Visibility = Off
END

# --- Fig 7a-c (Louvered): Identical Locked Camera/Zoom/Ranges ---
PLANE:Fig07a_Vel_Louvered
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = Velocity
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m s^-1]
  Max = 12.0 [m s^-1]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
{CAM_FIG7_CORE}
> show /PLANE:Fig07a_Vel_Louvered, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07a_Vel_Louvered.png", 2600, 620)}

> hide /PLANE:Fig07a_Vel_Louvered, view=/VIEW:View 1
PLANE:Fig07b_Temp_Louvered
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = Temperature
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 315.0 [K]
  Max = 375.0 [K]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
> show /PLANE:Fig07b_Temp_Louvered, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07b_Temp_Louvered.png", 2600, 620)}

> hide /PLANE:Fig07b_Temp_Louvered, view=/VIEW:View 1
PLANE:Fig07c_H2O_Louvered
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = h2o.Mass Fraction
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0210
  Max = 0.0250
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
> show /PLANE:Fig07c_H2O_Louvered, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07c_H2O_Louvered.png", 2600, 620)}

# --- Fig 7d (Louvered): 3-D Coupled CHT Wall Shear Stress (0.0 - 3.5 Pa) ---
> hide /PLANE:Fig07c_H2O_Louvered, view=/VIEW:View 1
SURFACE GROUP:Fig07d_Shear_Louvered
  Location List = {cht_louver}
  Colour Mode = Variable
  Colour Variable = Wall Shear
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [Pa]
  Max = 3.5 [Pa]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
> show /SURFACE GROUP:Fig07d_Shear_Louvered, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07d_Shear_Louvered.png", 2600, 620)}

# --- Fig 8c (Louvered): 3-D Eulerian Wall-Film Thickness (0.0 - 1.6 um) ---
> hide /SURFACE GROUP:Fig07d_Shear_Louvered, view=/VIEW:View 1
SURFACE GROUP:Fig08c_Film_Louvered
  Location List = {cht_louver}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
{CAM_FIG8_FILM}
> show /SURFACE GROUP:Fig08c_Film_Louvered, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08c_Film_Louvered.png", 3600, 760)}

# --- Fig 9a (Louvered): Persistent Fin-Surface Wall Temperature Contour + CSV Export ---
SURFACE GROUP:Fig09a_Tw_Louvered
  Location List = {cht_louver}
  Colour Mode = Variable
  Colour Variable = Temperature
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 315.15 [K]
  Max = 345.15 [K]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = Off
END
EXPORT:
  Export File = {csv_tw_louver}
  Export Type = Generic
  Location List = /SURFACE GROUP:Fig09a_Tw_Louvered
  Variable List = Temperature, Film Thickness, Wall Shear
  Export Geometry = On
  Export Connectivity = Off
  Export Node Numbers = Off
  Include Header = On
  Overwrite = On
  Separator = ", "
END
> export
EXPORT:
  Export File = {csv_mg_louver}
  Export Type = Generic
  Location List = /PLANE:Fig07a_Vel_Louvered
  Variable List = Velocity, Temperature, h2o.Mass Fraction
  Export Geometry = On
  Export Connectivity = Off
  Export Node Numbers = Off
  Include Header = On
  Overwrite = On
  Separator = ", "
END
> export

DEFAULT LEGEND:Default Legend View 1
  Visibility = On
  Legend Plot = /SURFACE GROUP:Fig08c_Film_Louvered
END
> update
> savestate filename={cst_louver}
> quit
"""
    run_cse("pub_case5_louvered", cse_louver)

    # =========================================================================
    # 4. CASE 6 — EXTREME TROPICAL PLAIN (T2_13: 5 bar(a), 6.0 m/s)
    # =========================================================================
    cst_ext = (STATES_DIR / "Case6_Extreme_Plain_PublicationFigures.cst").as_posix()
    cse_ext = f"""
> load filename={(RES_DIR / 'T2_13.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
SURFACE GROUP:Fig08d_Film_Extreme
  Location List = {cht_plain}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 4.5e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
{CAM_FIG8_FILM}
> show /SURFACE GROUP:Fig08d_Film_Extreme, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08d_Film_Extreme.png", 3600, 760)}
DEFAULT LEGEND:Default Legend View 1
  Visibility = On
  Legend Plot = /SURFACE GROUP:Fig08d_Film_Extreme
END
> update
> savestate filename={cst_ext}
> quit
"""
    run_cse("pub_case6_extreme", cse_ext)

    # =========================================================================
    # 5. CASE 8 — THREE-PITCH SPANWISE PLAIN (T2_15: 488,375 cells, Hz = 7.5 mm)
    # =========================================================================
    cst_3fp = (STATES_DIR / "Case8_ThreePitch_Plain_PublicationFigures.cst").as_posix()
    cse_3fp = f"""
> load filename={(RES_DIR / 'T2_15.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
SURFACE GROUP:Fig08e_Film_3Pitch
  Location List = {cht_3fp}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = Off
  Visibility = On
END
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.088, 0.0075, 0.00375
    Scale = 21.5
    Pan = 0.0, 0.0
    Rotation Quaternion = 0.21, -0.18, 0.04, 0.960
  END
END
> show /SURFACE GROUP:Fig08e_Film_3Pitch, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08e_Film_3Pitch.png", 3600, 860)}
DEFAULT LEGEND:Default Legend View 1
  Visibility = On
  Legend Plot = /SURFACE GROUP:Fig08e_Film_3Pitch
END
> update
> savestate filename={cst_3fp}
> quit
"""
    run_cse("pub_case8_3fp", cse_3fp)

    # =========================================================================
    # 6. COMBINED MULTI-CASE COMPARISON STATE (Plain + Wavy + Louvered in 1 .cst)
    # =========================================================================
    cst_all = (STATES_DIR / "AllGeometries_PublicationFigures.cst").as_posix()
    cse_all = f"""
> load filename={(RES_DIR / 'T2_02.dat.h5').as_posix()}, force_reload=true
> load filename={(RES_DIR / 'T2_06.dat.h5').as_posix()}, keep_current_cases=true
> load filename={(RES_DIR / 'T2_10.dat.h5').as_posix()}, keep_current_cases=true

PLANE:Fig07a_Vel_AllGeoms
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = Velocity
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m s^-1]
  Max = 12.0 [m s^-1]
  Visibility = On
END
PLANE:Fig07b_Temp_AllGeoms
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = Temperature
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 315.0 [K]
  Max = 375.0 [K]
  Visibility = Off
END
PLANE:Fig07c_H2O_AllGeoms
  Option = XY Plane
  Z = 0.00050 [m]
  Colour Mode = Variable
  Colour Variable = h2o.Mass Fraction
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0210
  Max = 0.0250
  Visibility = Off
END
PLANE:MidPlane_z_Hz2_AllGeoms
  Option = XY Plane
  Z = 0.00125 [m]
  Colour Mode = Variable
  Colour Variable = Temperature
  Range = User Specified
  Min = 315.0 [K]
  Max = 375.0 [K]
  Visibility = Off
END
SURFACE GROUP:Fig08_Film_Plain
  Domain List = /DOMAIN GROUP:All Domains
  Location List = {cht_plain}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Visibility = Off
END
SURFACE GROUP:Fig08_Film_Wavy
  Domain List = /DOMAIN GROUP:All Domains
  Location List = {cht_wavy}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Visibility = Off
END
SURFACE GROUP:Fig08_Film_Louvered
  Domain List = /DOMAIN GROUP:All Domains
  Location List = {cht_louver}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Visibility = Off
END
{CAM_FIG7_CORE}
VIEWPORT MANAGER:
  Viewport Layout = Horizontal Split
  Synchronize Visibility = On
END
> update
> savestate filename={cst_all}
> quit
"""
    run_cse("pub_all_geometries_combined", cse_all)


def clean_exported_tw_csvs():
    """Parse raw CFD-Post Generic CSVs into clean standardized fin-surface CSVs (x_mm, y_mm, z_mm, Tw_degC)."""
    for label, raw_name, clean_name in [
        ("Plain", "fin_surface_Tw_Plain_cfdpost.csv", "fin_surface_Tw_Plain.csv"),
        ("Wavy", "fin_surface_Tw_Wavy_cfdpost.csv", "fin_surface_Tw_Wavy.csv"),
        ("Louvered", "fin_surface_Tw_Louvered_cfdpost.csv", "fin_surface_Tw_Louvered.csv"),
    ]:
        rp = POST_DIR / raw_name
        if not rp.exists():
            print(f"[WARN] Missing raw CFD-Post CSV: {rp}")
            continue
        lines = rp.read_text(encoding="utf-8", errors="ignore").splitlines()
        # Find header line starting with X [ m ]
        hdr_idx = None
        for idx, ln in enumerate(lines):
            if ln.strip().startswith("X ["):
                hdr_idx = idx
                break
        if hdr_idx is None:
            print(f"[WARN] Could not parse header in {rp}")
            continue
        cols = [c.strip() for c in lines[hdr_idx].split(",")]
        rows = []
        for ln in lines[hdr_idx + 1:]:
            s = ln.strip()
            if not s or s.startswith("[") or s.startswith("X ["):
                continue
            parts = s.split(",")
            if len(parts) < len(cols):
                continue
            try:
                rows.append([float(p) for p in parts[:len(cols)]])
            except ValueError:
                continue
        df = pd.DataFrame(rows, columns=cols)
        x_col = [c for c in cols if c.startswith("X ")][0]
        y_col = [c for c in cols if c.startswith("Y ")][0]
        z_col = [c for c in cols if c.startswith("Z ")][0]
        t_col = [c for c in cols if "Temperature" in c][0]
        h_col = [c for c in cols if "Film Thickness" in c][0]
        s_col = [c for c in cols if "Wall Shear" in c][0]

        x_mm = df[x_col].to_numpy() * 1e3
        y_mm = df[y_col].to_numpy() * 1e3
        z_mm = df[z_col].to_numpy() * 1e3
        tw_c = df[t_col].to_numpy() - 273.15
        h_um = df[h_col].to_numpy() * 1e6
        sh_pa = df[s_col].to_numpy()

        # Filter strictly to coupled fin-surface nodes inside [0, 156] x [0, 15] mm (excluding tube cylinder walls R=6.0 mm)
        in_tube = np.zeros(len(x_mm), dtype=bool)
        for r in range(6):
            tx = (r + 0.5) * 26.0
            ty = 0.0 if (r % 2 == 0) else 15.0
            in_tube |= ((x_mm - tx) ** 2 + (y_mm - ty) ** 2) < (6.05 ** 2)
        in_core = (x_mm >= 0.0) & (x_mm <= 156.0) & (y_mm >= 0.0) & (y_mm <= 15.0) & (~in_tube)

        out_df = pd.DataFrame({
            "x_mm": np.round(x_mm[in_core], 4),
            "y_mm": np.round(y_mm[in_core], 4),
            "z_mm": np.round(z_mm[in_core], 4),
            "Tw_degC": np.round(tw_c[in_core], 3),
            "h_film_um": np.round(h_um[in_core], 5),
            "wall_shear_Pa": np.round(sh_pa[in_core], 4),
        })
        out_p = POST_DIR / clean_name
        out_df.to_csv(out_p, index=False)
        print(
            f"[CSV-CFDPOST] {clean_name:28s}: {len(out_df):6,} nodes | "
            f"x=[{out_df.x_mm.min():.2f},{out_df.x_mm.max():.2f}] y=[{out_df.y_mm.min():.2f},{out_df.y_mm.max():.2f}] "
            f"z=[{out_df.z_mm.min():.3f},{out_df.z_mm.max():.3f}] mm | "
            f"Tw=[{out_df.Tw_degC.min():.2f}, {out_df.Tw_degC.max():.2f}] C"
        )


if __name__ == "__main__":
    run_all_cfdpost_batches()
    clean_exported_tw_csvs()
    print("=== CFD-POST PUBLICATION EXTRACTION, CSV EXPORT & PERSISTENT CST STATES COMPLETE ===")
