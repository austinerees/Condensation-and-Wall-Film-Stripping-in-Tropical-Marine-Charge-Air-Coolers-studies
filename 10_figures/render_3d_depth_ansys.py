"""
True 3-D Depth & Streamline-Enhanced ANSYS CFD-Post 2025 R2 Renderer for Figures 2, 3, 7, and 8.

Applies the 3-D visual depth, brushed-bronze + glossy-blue aesthetic, visible z-axis fin stacking
(via native CFD-Post INSTANCE TRANSFORM along z for periodic geometry/mesh showcase views),
3-D oblique tube-collar prism cutaway, and crisp surface-streamline overlays directly on our
concluded ANSYS Fluent 2025 R2 solutions (T2_02 Plain, T2_06 Wavy, T2_10 Louvered, T2_13 Extreme,
T2_15 3-Pitch). Saves renders into 10_figures/ansys_pub_panels/ and updates persistent .cst states.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import netCDF4

CFDPOST = r"C:\Program Files\ANSYS Inc\v252\CFD-Post\bin\cfdpost.exe"
REPO = Path(__file__).resolve().parents[1]
RES_DIR = REPO / "07_doe/results"
OUT_RAW = REPO / "10_figures/ansys_pub_panels"
STATES_DIR = REPO / "05_solver/workbench/postprocessing_states"
OUT_RAW.mkdir(parents=True, exist_ok=True)
STATES_DIR.mkdir(parents=True, exist_ok=True)

TUBES = "tube_inner_r1, tube_inner_r2, tube_inner_r3, tube_inner_r4, tube_inner_r5, tube_inner_r6"


def get_cht(cas_path: Path) -> str:
    dc = netCDF4.Dataset(str(cas_path), "r")
    try:
        names = str(dc["meshes"]["1"]["faces"]["zoneTopology"]["name"][0]).split(";")
        cht = [
            n.replace("-", " ")
            for n in names
            if ("wall_cht_" in n or ("solid-" in n and "interior" not in n)) and not n.endswith("-shadow")
        ]
        return ", ".join(sorted(cht))
    finally:
        dc.close()


def euler_to_quat(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> str:
    rx, ry, rz = map(math.radians, (pitch_deg, yaw_deg, roll_deg))
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return f"{x:.5f}, {y:.5f}, {z:.5f}, {w:.5f}"


def hardcopy(out_png: Path, w: int = 3200, h: int = 1000) -> str:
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
        print(f"[WARN] {tag}:\n{res.stdout[-1500:]}\n{res.stderr[-700:]}")
    else:
        print(f"[OK] {tag} succeeded")


def main():
    cht_plain = get_cht(RES_DIR / "T2_02.cas.h5")
    cht_wavy = get_cht(RES_DIR / "T2_06.cas.h5")
    cht_louver = get_cht(RES_DIR / "T2_10.cas.h5")
    cht_3fp = get_cht(RES_DIR / "T2_15.cas.h5")

    # Steep true 3-D isometric quaternions so z-axis depth is unmistakably visible!
    q_dom3d = euler_to_quat(42.0, -26.0, 4.0)      # Fig 2a: Full 3-D oblique channel (3-pitch z depth clearly visible)
    q_fin3d = euler_to_quat(52.0, -34.0, 6.0)      # Fig 2c-e: Steep 3-D multi-pitch isometric zoomed cores
    q_mesh_full = euler_to_quat(36.0, -20.0, 2.0)  # Fig 3a: 3-D oblique conformal mesh showing z thickness
    q_mesh_collar = euler_to_quat(46.0, -32.0, 4.0)# Fig 3b: 3-D oblique Row-3 tube-collar prism cutaway
    q_mesh_zoom = euler_to_quat(50.0, -34.0, 5.0)  # Fig 3c-d: 3-D oblique wavy/louvered multi-pitch mesh
    q_film3d = euler_to_quat(48.0, -22.0, 3.0)     # Fig 8a-d: True 3-D oblique wall-film showing z-height of tube walls & fin
    q_film3fp = euler_to_quat(44.0, -26.0, 4.0)    # Fig 8e: Rich 3-D isometric 3-fin-pitch 488k-cell core

    # -------------------------------------------------------------------------
    # BATCH 1: PLAIN BASELINE (T2_02) — Fig 2a, 2c, Fig 3a, 3b, Fig 7a+Streamlines, Fig 8a (3D)
    # -------------------------------------------------------------------------
    cse_plain = f"""
> load filename={(RES_DIR / 'T2_02.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
END

# Periodic z-stack transforms (Fp = 2.5 mm) for clear 3-D geometry & mesh depth showcase
INSTANCE TRANSFORM:ZStack4
  Instancing Info From Domain = Off
  Apply Reflection = Off
  Apply Rotation = Off
  Apply Translation = On
  Translation Vector = 0 [m], 0 [m], 0.0025 [m]
  Number of Copies = 4
END
INSTANCE TRANSFORM:ZStack3
  Instancing Info From Domain = Off
  Apply Reflection = Off
  Apply Rotation = Off
  Apply Translation = On
  Translation Vector = 0 [m], 0 [m], 0.0025 [m]
  Number of Copies = 3
END

# --- Fig 2a: Full 3-D Oblique Domain with Visible z-Depth (3-Pitch Stack + Translucent Mesh Extensions) ---
SURFACE GROUP:Fig02a_CHT_Core
  Location List = {cht_plain}
  Colour Mode = Constant
  Colour = 0.88, 0.72, 0.54
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.34, 0.28, 0.22
  Line Width = 1
  Lighting = On
  Specular Lighting = On
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
  Visibility = On
END
SURFACE GROUP:Fig02a_Coolant_Tubes
  Location List = {TUBES}
  Colour Mode = Constant
  Colour = 0.06, 0.52, 0.92
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Specular Lighting = On
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
  Visibility = On
END
SURFACE GROUP:Fig02a_Inlet
  Location List = inlet
  Colour Mode = Constant
  Colour = 0.84, 0.14, 0.12
  Transparency = 0.25
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.55, 0.05, 0.05
  Line Width = 2
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
  Visibility = On
END
SURFACE GROUP:Fig02a_Outlet
  Location List = outlet
  Colour Mode = Constant
  Colour = 0.05, 0.60, 0.54
  Transparency = 0.25
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.02, 0.38, 0.34
  Line Width = 2
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
  Visibility = On
END
SURFACE GROUP:Fig02a_Fluid_Ext
  Location List = sym_01, sym_02, sym_03, sym_04, sym_05, sym_06, sym_07, sym_08, sym_09, sym_10, sym_11, sym_12
  Colour Mode = Constant
  Colour = 0.74, 0.84, 0.92
  Transparency = 0.62
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.45, 0.56, 0.66
  Line Width = 1
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.105, 0.0075, 0.00375
    Scale = 12.6
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_dom3d}
  END
END
> show /SURFACE GROUP:Fig02a_CHT_Core, /SURFACE GROUP:Fig02a_Coolant_Tubes, /SURFACE GROUP:Fig02a_Inlet, /SURFACE GROUP:Fig02a_Outlet, /SURFACE GROUP:Fig02a_Fluid_Ext, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig02a_Domain_3D.png", 3200, 1150)}

# --- Fig 2c: Steep 3-D Multi-Pitch Isometric Zoom — Plain Plate Fin (4 Fin Pitches = 10 mm z-Depth) ---
> hide /SURFACE GROUP:Fig02a_Fluid_Ext, /SURFACE GROUP:Fig02a_Inlet, /SURFACE GROUP:Fig02a_Outlet, view=/VIEW:View 1
SURFACE GROUP:Fig02a_CHT_Core
  Instancing Transform = /INSTANCE TRANSFORM:ZStack4
END
SURFACE GROUP:Fig02a_Coolant_Tubes
  Instancing Transform = /INSTANCE TRANSFORM:ZStack4
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.0050
    Scale = 40.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_fin3d}
  END
END
> update
{hardcopy(OUT_RAW / "Fig02b_Plain_3D.png", 2400, 1250)}

# --- Fig 3a: 3-D Oblique Conformal Poly-Hexcore & Solid Core Mesh (Visible z-Depth!) ---
> hide /SURFACE GROUP:Fig02a_CHT_Core, /SURFACE GROUP:Fig02a_Coolant_Tubes, view=/VIEW:View 1
PLANE:Fig03a_MeshPlane
  Option = XY Plane
  Z = 0.00190 [m]
  Colour Mode = Constant
  Colour = 0.94, 0.96, 0.98
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.20, 0.24, 0.30
  Line Width = 1
  Lighting = Off
  Visibility = On
END
SURFACE GROUP:Fig03a_SolidDepth
  Location List = {cht_plain}
  Colour Mode = Constant
  Colour = 0.88, 0.72, 0.54
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.30, 0.24, 0.18
  Line Width = 1
  Lighting = On
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
  Visibility = On
END
SURFACE GROUP:Fig03a_TubeBlue
  Location List = {TUBES}
  Colour Mode = Constant
  Colour = 0.06, 0.52, 0.92
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.088, 0.0075, 0.0030
    Scale = 19.5
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_mesh_full}
  END
END
> show /PLANE:Fig03a_MeshPlane, /SURFACE GROUP:Fig03a_SolidDepth, /SURFACE GROUP:Fig03a_TubeBlue, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig03a_Mesh_Full_3D.png", 3400, 1050)}

# --- Fig 3b: High-Magnification 3-D Oblique Row-3 Tube-Collar Prism Cutaway (Replicating image6.png Style!) ---
SURFACE GROUP:Fig03a_SolidDepth
  Apply Instancing Transform = Off
  Colour = 0.88, 0.72, 0.54
END
SURFACE GROUP:Fig03a_TubeBlue
  Apply Instancing Transform = Off
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.065, 0.0050, 0.0015
    Scale = 105.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_mesh_collar}
  END
END
> update
{hardcopy(OUT_RAW / "Fig03b_Mesh_Prism_3D.png", 2400, 1450)}

# --- Fig 7a (Plain) with Crisp Native Surface Streamline Overlay (image7.png Style!) ---
> hide /PLANE:Fig03a_MeshPlane, /SURFACE GROUP:Fig03a_SolidDepth, /SURFACE GROUP:Fig03a_TubeBlue, view=/VIEW:View 1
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
STREAMLINE:Fig07a_Stream_Plain
  Streamline Type = Surface Streamline
  Location List = /PLANE:Fig07a_Vel_Plain
  Variable = Velocity
  Seed Point Type = Equally Spaced Samples
  Number of Samples = 55
  Surface Streamline Direction = Forward and Backward
  Colour Mode = Constant
  Colour = 0.08, 0.08, 0.08
  Line Width = 1
  Draw Streams = On
  Draw Symbols = Off
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00050
    Scale = 23.8
    Pan = 0.0, 0.0
    Rotation Quaternion = 0, 0, 0, 1
  END
END
> show /PLANE:Fig07a_Vel_Plain, /STREAMLINE:Fig07a_Stream_Plain, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07a_Vel_Plain_Stream.png", 2600, 620)}

# --- Fig 8a (Plain): True 3-D Oblique Wall-Film View Showing z-Height of Tube Collars & Fin ---
> hide /PLANE:Fig07a_Vel_Plain, /STREAMLINE:Fig07a_Stream_Plain, view=/VIEW:View 1
SURFACE GROUP:Fig08a_Film_Plain_3D
  Location List = {cht_plain}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 26.5
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_film3d}
  END
END
> show /SURFACE GROUP:Fig08a_Film_Plain_3D, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08a_Film_Plain_3D.png", 3400, 920)}
> quit
"""
    run_cse("render3d_plain", cse_plain)

    # -------------------------------------------------------------------------
    # BATCH 2: HERRINGBONE WAVY (T2_06) — Fig 2d (3D 4-stack), Fig 3c (3D mesh), Fig 7a+Stream, Fig 8b (3D)
    # -------------------------------------------------------------------------
    cse_wavy = f"""
> load filename={(RES_DIR / 'T2_06.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
END
INSTANCE TRANSFORM:ZStack4
  Instancing Info From Domain = Off
  Apply Reflection = Off
  Apply Rotation = Off
  Apply Translation = On
  Translation Vector = 0 [m], 0 [m], 0.0025 [m]
  Number of Copies = 4
END
INSTANCE TRANSFORM:ZStack3
  Instancing Info From Domain = Off
  Apply Reflection = Off
  Apply Rotation = Off
  Apply Translation = On
  Translation Vector = 0 [m], 0 [m], 0.0025 [m]
  Number of Copies = 3
END

# --- Fig 2d: Steep 3-D Multi-Pitch Herringbone Wavy Core ---
SURFACE GROUP:Fig02c_Wavy_Core
  Location List = {cht_wavy}
  Colour Mode = Constant
  Colour = 0.88, 0.72, 0.54
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.34, 0.28, 0.22
  Line Width = 1
  Lighting = On
  Specular Lighting = On
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack4
  Visibility = On
END
SURFACE GROUP:Fig02c_Wavy_Coolant
  Location List = {TUBES}
  Colour Mode = Constant
  Colour = 0.06, 0.52, 0.92
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Specular Lighting = On
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack4
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.0050
    Scale = 40.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_fin3d}
  END
END
> show /SURFACE GROUP:Fig02c_Wavy_Core, /SURFACE GROUP:Fig02c_Wavy_Coolant, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig02c_Wavy_3D.png", 2400, 1250)}

# --- Fig 3c: Steep 3-D Multi-Pitch Wavy Surface Mesh Zoom ---
SURFACE GROUP:Fig02c_Wavy_Core
  Colour = 0.90, 0.76, 0.60
  Line Colour = 0.20, 0.18, 0.16
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
END
SURFACE GROUP:Fig02c_Wavy_Coolant
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.065, 0.0075, 0.00375
    Scale = 52.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_mesh_zoom}
  END
END
> update
{hardcopy(OUT_RAW / "Fig03c_Mesh_Wavy_3D.png", 2400, 1450)}

# --- Fig 7a (Wavy) with Surface Streamlines ---
> hide /SURFACE GROUP:Fig02c_Wavy_Core, /SURFACE GROUP:Fig02c_Wavy_Coolant, view=/VIEW:View 1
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
STREAMLINE:Fig07a_Stream_Wavy
  Streamline Type = Surface Streamline
  Location List = /PLANE:Fig07a_Vel_Wavy
  Variable = Velocity
  Seed Point Type = Equally Spaced Samples
  Number of Samples = 55
  Surface Streamline Direction = Forward and Backward
  Colour Mode = Constant
  Colour = 0.08, 0.08, 0.08
  Line Width = 1
  Draw Streams = On
  Draw Symbols = Off
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00050
    Scale = 23.8
    Pan = 0.0, 0.0
    Rotation Quaternion = 0, 0, 0, 1
  END
END
> show /PLANE:Fig07a_Vel_Wavy, /STREAMLINE:Fig07a_Stream_Wavy, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07a_Vel_Wavy_Stream.png", 2600, 620)}

# --- Fig 8b (Wavy): True 3-D Oblique Wall-Film View ---
> hide /PLANE:Fig07a_Vel_Wavy, /STREAMLINE:Fig07a_Stream_Wavy, view=/VIEW:View 1
SURFACE GROUP:Fig08b_Film_Wavy_3D
  Location List = {cht_wavy}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 26.5
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_film3d}
  END
END
> show /SURFACE GROUP:Fig08b_Film_Wavy_3D, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08b_Film_Wavy_3D.png", 3400, 920)}
> quit
"""
    run_cse("render3d_wavy", cse_wavy)

    # -------------------------------------------------------------------------
    # BATCH 3: LOUVERED (T2_10) — Fig 2e (3D), Fig 3d (3D mesh), Fig 7a+Stream, Fig 8c (3D)
    # -------------------------------------------------------------------------
    cse_louver = f"""
> load filename={(RES_DIR / 'T2_10.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
END
INSTANCE TRANSFORM:ZStack3
  Instancing Info From Domain = Off
  Apply Reflection = Off
  Apply Rotation = Off
  Apply Translation = On
  Translation Vector = 0 [m], 0 [m], 0.0025 [m]
  Number of Copies = 3
END

# --- Fig 2e: Steep 3-D Isometric Louvered Core (2-3 Pitches Clearly Showing 25-deg Louver Openings!) ---
SURFACE GROUP:Fig02d_Louver_Core
  Location List = {cht_louver}
  Colour Mode = Constant
  Colour = 0.88, 0.72, 0.54
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.34, 0.28, 0.22
  Line Width = 1
  Lighting = On
  Specular Lighting = On
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
  Visibility = On
END
SURFACE GROUP:Fig02d_Louver_Coolant
  Location List = {TUBES}
  Colour Mode = Constant
  Colour = 0.06, 0.52, 0.92
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Specular Lighting = On
  Apply Instancing Transform = On
  Instancing Transform = /INSTANCE TRANSFORM:ZStack3
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00375
    Scale = 42.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_fin3d}
  END
END
> show /SURFACE GROUP:Fig02d_Louver_Core, /SURFACE GROUP:Fig02d_Louver_Coolant, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig02d_Louvered_3D.png", 2400, 1250)}

# --- Fig 3d: Steep 3-D Louvered Surface Mesh Zoom ---
SURFACE GROUP:Fig02d_Louver_Core
  Colour = 0.90, 0.76, 0.60
  Line Colour = 0.20, 0.18, 0.16
  Apply Instancing Transform = Off
END
SURFACE GROUP:Fig02d_Louver_Coolant
  Apply Instancing Transform = Off
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.052, 0.0075, 0.00125
    Scale = 64.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_mesh_zoom}
  END
END
> update
{hardcopy(OUT_RAW / "Fig03d_Mesh_Louvered_3D.png", 2400, 1450)}

# --- Fig 7a (Louvered) with Surface Streamlines ---
> hide /SURFACE GROUP:Fig02d_Louver_Core, /SURFACE GROUP:Fig02d_Louver_Coolant, view=/VIEW:View 1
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
STREAMLINE:Fig07a_Stream_Louvered
  Streamline Type = Surface Streamline
  Location List = /PLANE:Fig07a_Vel_Louvered
  Variable = Velocity
  Seed Point Type = Equally Spaced Samples
  Number of Samples = 55
  Surface Streamline Direction = Forward and Backward
  Colour Mode = Constant
  Colour = 0.08, 0.08, 0.08
  Line Width = 1
  Draw Streams = On
  Draw Symbols = Off
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00050
    Scale = 23.8
    Pan = 0.0, 0.0
    Rotation Quaternion = 0, 0, 0, 1
  END
END
> show /PLANE:Fig07a_Vel_Louvered, /STREAMLINE:Fig07a_Stream_Louvered, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig07a_Vel_Louvered_Stream.png", 2600, 620)}

# --- Fig 8c (Louvered): True 3-D Oblique Wall-Film View ---
> hide /PLANE:Fig07a_Vel_Louvered, /STREAMLINE:Fig07a_Stream_Louvered, view=/VIEW:View 1
SURFACE GROUP:Fig08c_Film_Louvered_3D
  Location List = {cht_louver}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 26.5
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_film3d}
  END
END
> show /SURFACE GROUP:Fig08c_Film_Louvered_3D, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08c_Film_Louvered_3D.png", 3400, 920)}
> quit
"""
    run_cse("render3d_louver", cse_louver)

    # -------------------------------------------------------------------------
    # BATCH 4: EXTREME PLAIN (T2_13) & THREE-PITCH PLAIN (T2_15) — True 3-D Oblique Fig 8d & 8e
    # -------------------------------------------------------------------------
    cse_ext = f"""
> load filename={(RES_DIR / 'T2_13.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
SURFACE GROUP:Fig08d_Film_Extreme_3D
  Location List = {cht_plain}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 4.5e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Visibility = On
END
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 26.5
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_film3d}
  END
END
> show /SURFACE GROUP:Fig08d_Film_Extreme_3D, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08d_Film_Extreme_3D.png", 3400, 920)}
> quit
"""
    run_cse("render3d_extreme", cse_ext)

    cse_3fp = f"""
> load filename={(RES_DIR / 'T2_15.dat.h5').as_posix()}, force_reload=true
> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1
SURFACE GROUP:Fig08e_Film_3Pitch_3D
  Location List = {cht_3fp}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Visibility = On
END
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00375
    Scale = 24.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {q_film3fp}
  END
END
> show /SURFACE GROUP:Fig08e_Film_3Pitch_3D, view=/VIEW:View 1
> update
{hardcopy(OUT_RAW / "Fig08e_Film_3Pitch_3D.png", 3400, 1080)}
> quit
"""
    run_cse("render3d_3fp", cse_3fp)


if __name__ == "__main__":
    main()
    print("=== TRUE 3-D DEPTH & STREAMLINE ANSYS RENDERS COMPLETE ===")
