"""
Native ANSYS CFD-Post 2025 R2 Post-Processing Animation & Interactive Workbench State Builder.

Generates:
  1. Four publication-grade HD CFD animations in 08_postprocessing/animations/
     (both universal .gif and 24-bit full-color .webp):
       - Anim01_Spanwise_BoundaryLayer_Sweep      (Velocity & Temperature XY-plane Z-sweep)
       - Anim02_Streamwise_RowByRow_Condensation  (3-D YZ cross-section X-sweep + live row share)
       - Anim03_3D_Streamlines_WallFilm_Orbit     (3-D streamlines + wall film across Plain/Wavy/Louvered)
       - Anim04_3Pitch_Spanwise_WallFilm_Turntable(3-D orbital turntable of 3-fin-pitch 488k-cell core)
  2. Pre-configured interactive ANSYS CFD-Post State (.cst) files in
     05_solver/workbench/postprocessing_states/ ready to load via File -> Load State...
     inside ANSYS Workbench 2025 R2 Results (CFD-Post) for live 3-D animation playback.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

CFDPOST = r"C:\Program Files\ANSYS Inc\v252\CFD-Post\bin\cfdpost.exe"
REPO = Path(__file__).resolve().parents[1]
RES_DIR = REPO / "07_doe/results"
VAL_DIR = REPO / "validation/results"
HQ_DIR = REPO / "10_figures/ansys_raw_hq"
ANIM_DIR = REPO / "08_postprocessing/animations"
FRAMES_DIR = ANIM_DIR / "_frames"
STATES_DIR = REPO / "05_solver/workbench/postprocessing_states"

for d in (ANIM_DIR, FRAMES_DIR, STATES_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})


def load_ansys_cmap() -> mcolors.ListedColormap:
    lut = np.load(HQ_DIR / "ansys_rainbow_lut.npy")
    return mcolors.ListedColormap(lut, name="ansys_cfdpost_rainbow")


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


def euler_to_quat(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> tuple[float, float, float, float]:
    """Convert Euler angles (X=pitch, Y=yaw, Z=roll) in degrees to unit quaternion (x, y, z, w)."""
    rx, ry, rz = map(math.radians, (pitch_deg, yaw_deg, roll_deg))
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return (x, y, z, w)


def hardcopy_cmd(out_png: Path, w: int = 1400, h: int = 380) -> str:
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
    cse_p = FRAMES_DIR / f"{tag}.cse"
    cse_p.write_text(cse_text, encoding="utf-8")
    res = subprocess.run([CFDPOST, "-batch", str(cse_p)], capture_output=True, text=True)
    if res.returncode != 0 or "-- ERROR --" in res.stdout:
        print(f"[WARN] CFD-Post {tag}:\n{res.stdout[-1200:]}\n{res.stderr[-600:]}")
    else:
        print(f"[OK] CFD-Post animation batch {tag} finished cleanly")


def crop_strip(img_path: Path, pad: int = 6) -> np.ndarray:
    arr = np.asarray(Image.open(img_path).convert("RGB")).copy()
    H, W = arr.shape[:2]
    # Remove isolated corner Ansys badge
    arr[0:int(0.16 * H), int(0.80 * W):W] = 255
    mask = np.any(arr < 246, axis=2)
    if not mask.any():
        return arr
    ys, xs = np.where(mask)
    return arr[max(0, ys.min() - pad):min(H, ys.max() + pad),
               max(0, xs.min() - pad):min(W, xs.max() + pad)]


def encode_animation(frame_paths: list[Path], out_stem: Path, fps: int = 10):
    """Save universal animated GIF + full 24-bit animated WebP from high-res PNG frames."""
    imgs = [Image.open(p).convert("RGB") for p in frame_paths]
    dur_ms = int(round(1000.0 / fps))

    # 1. Full 24-bit color animated WebP (crisp gradients, tiny file)
    webp_p = out_stem.with_suffix(".webp")
    imgs[0].save(
        webp_p,
        format="WEBP",
        save_all=True,
        append_images=imgs[1:],
        duration=dur_ms,
        loop=0,
        quality=90,
        method=4,
    )

    # 2. Universal animated GIF (adaptive palette per frame for smooth colormaps)
    gif_p = out_stem.with_suffix(".gif")
    gif_frames = [im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG) for im in imgs]
    gif_frames[0].save(
        gif_p,
        format="GIF",
        save_all=True,
        append_images=gif_frames[1:],
        duration=dur_ms,
        loop=0,
        optimize=True,
    )
    print(
        f"[ANIM] {out_stem.name}: {len(imgs)} frames @ {fps} fps | "
        f"gif={gif_p.stat().st_size/1e6:.2f} MB | webp={webp_p.stat().st_size/1e6:.2f} MB"
    )


# ---------------------------------------------------------------------------
# 1. Render all raw animation frames & save interactive Workbench .cst states
# ---------------------------------------------------------------------------
def render_raw_frames_and_states():
    cht_02 = ", ".join(get_cfdpost_cht_walls(RES_DIR / "T2_02.cas.h5"))
    cht_06 = ", ".join(get_cfdpost_cht_walls(RES_DIR / "T2_06.cas.h5"))
    cht_10 = ", ".join(get_cfdpost_cht_walls(RES_DIR / "T2_10.cas.h5"))
    cht_15 = ", ".join(get_cfdpost_cht_walls(RES_DIR / "T2_15.cas.h5"))

    # === BATCH A: T2_02 (Plain Baseline) — Anim01 (Z-Sweep), Anim02 (X-Sweep), Anim03-Plain (Streamlines), + Workbench State ===
    d_a1 = FRAMES_DIR / "a1_zsweep"
    d_a2 = FRAMES_DIR / "a2_xsweep"
    d_a3 = FRAMES_DIR / "a3_orbit"
    for d in (d_a1, d_a2, d_a3):
        d.mkdir(parents=True, exist_ok=True)

    # Smooth ping-pong Z values across fluid channel: z = 0.05 mm -> 1.10 mm -> 0.05 mm
    z_half = np.linspace(0.00005, 0.00110, 14)
    z_vals = np.concatenate([z_half, z_half[-2:0:-1]])  # 26 smooth frames

    # Streamwise X sweep across the 6 tube rows: x = 2 mm -> 154 mm
    x_vals = np.linspace(0.002, 0.154, 28)

    lines_02 = [
        f"> load filename={(RES_DIR / 'T2_02.dat.h5').as_posix()}, force_reload=true",
        "> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1",
        """
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.088, 0.0075, 0.00055
    Scale = 19.8
    Pan = 0.0, 0.0
    Rotation Quaternion = 0, 0, 0, 1
  END
END
PLANE:SweepXY
  Option = XY Plane
  Z = 0.00055 [m]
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
> show /PLANE:SweepXY, view=/VIEW:View 1
""",
    ]

    # Anim01 frames: Velocity & Temperature at each Z
    for i, zv in enumerate(z_vals):
        lines_02.append(f"""
PLANE:SweepXY
  Z = {zv:.6f} [m]
  Colour Variable = Velocity
  Range = User Specified
  Min = 0.0 [m s^-1]
  Max = 12.0 [m s^-1]
END
> update
{hardcopy_cmd(d_a1 / f"vel_{i:02d}.png", 1400, 340)}
PLANE:SweepXY
  Colour Variable = Temperature
  Range = User Specified
  Min = 314.0 [K]
  Max = 378.2 [K]
END
> update
{hardcopy_cmd(d_a1 / f"temp_{i:02d}.png", 1400, 340)}
""")

    # Anim02 frames: 3-D Wall Film + sweeping YZ cross-section (Temperature) in isometric view
    lines_02.append(f"""
> hide /PLANE:SweepXY, view=/VIEW:View 1
SURFACE GROUP:WallFilm3D
  Location List = {cht_02}
  Colour Mode = Variable
  Colour Variable = Film Thickness
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 0.0 [m]
  Max = 1.6e-6 [m]
  Transparency = 0.22
  Draw Faces = On
  Draw Lines = Off
  Lighting = On
  Visibility = On
END
PLANE:SweepYZ
  Option = YZ Plane
  X = 0.002 [m]
  Colour Mode = Variable
  Colour Variable = Temperature
  Colour Variable Boundary Values = Conservative
  Range = User Specified
  Min = 314.0 [K]
  Max = 378.2 [K]
  Draw Faces = On
  Draw Lines = On
  Line Colour = 0.1, 0.1, 0.1
  Line Width = 2
  Lighting = Off
  Visibility = On
END
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 23.0
    Pan = 0.0, 0.0
    Rotation Quaternion = 0.18, -0.22, 0.04, 0.958
  END
END
> show /SURFACE GROUP:WallFilm3D, /PLANE:SweepYZ, view=/VIEW:View 1
""")
    for i, xv in enumerate(x_vals):
        lines_02.append(f"""
PLANE:SweepYZ
  X = {xv:.5f} [m]
END
> update
{hardcopy_cmd(d_a2 / f"xsweep_{i:02d}.png", 1400, 460)}
""")

    # Anim03 (Plain segment): 3-D Velocity Streamlines colored by Temperature over 3-D Wall Film + gentle camera orbit
    lines_02.append("""
> hide /PLANE:SweepYZ, view=/VIEW:View 1
SURFACE GROUP:WallFilm3D
  Transparency = 0.0
END
STREAMLINE:ChargeAirStreamlines
  Streamline Type = 3D Streamline
  Location List = inlet
  Variable = Velocity
  Locator Sampling Method = Equally Spaced
  Number of Samples = 42
  Streamline Direction = Forward
  Colour Mode = Variable
  Colour Variable = Temperature
  Range = User Specified
  Min = 314.0 [K]
  Max = 378.2 [K]
  Line Width = 2
  Visibility = On
END
> show /SURFACE GROUP:WallFilm3D, /STREAMLINE:ChargeAirStreamlines, view=/VIEW:View 1
""")
    # Save interactive Workbench CFD-Post state for Project 01 (Plain Baseline) with ALL objects + Quick Animation preset!
    cst_01 = (STATES_DIR / "01_Plain_Baseline_Interactive_PostAndAnim.cst").as_posix()
    lines_02.append(f"""
PLANE:MidPlane_Velocity
  Option = XY Plane
  Z = 0.00055 [m]
  Colour Mode = Variable
  Colour Variable = Velocity
  Range = User Specified
  Min = 0.0 [m s^-1]
  Max = 12.0 [m s^-1]
  Visibility = Off
END
PLANE:MidPlane_H2O
  Option = XY Plane
  Z = 0.00055 [m]
  Colour Mode = Variable
  Colour Variable = h2o.Mass Fraction
  Range = User Specified
  Min = 0.0210
  Max = 0.0254
  Visibility = Off
END
SURFACE GROUP:WallShear3D
  Location List = {cht_02}
  Colour Mode = Variable
  Colour Variable = Wall Shear
  Range = User Specified
  Min = 0.0 [Pa]
  Max = 3.5 [Pa]
  Visibility = Off
END
ANIMATION:
  QAnim Object List = /STREAMLINE:ChargeAirStreamlines
  QAnim Frames = 30
  QAnim Looping = Loop
  QAnim Override Symbol = On
  QAnim Symbol Type = Ball
  QAnim Symbol Size = 0.85
  QAnim Symbol Spacing = 0.45
  Animation Frame Rate = 24
  White Background = On
  Antialiasing = On
END
> update
> savestate filename={cst_01}
""")

    # 12 smooth orbit frames for Plain core
    yaws = np.linspace(-26.0, 26.0, 12)
    pitches = 18.0 + 7.0 * np.sin(np.linspace(0, math.pi, 12))
    for i, (p_deg, y_deg) in enumerate(zip(pitches, yaws)):
        qx, qy, qz, qw = euler_to_quat(p_deg, y_deg, 0.0)
        lines_02.append(f"""
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 23.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {qx:.5f}, {qy:.5f}, {qz:.5f}, {qw:.5f}
  END
END
> update
{hardcopy_cmd(d_a3 / f"plain_{i:02d}.png", 1400, 480)}
""")
    lines_02.append("> quit\n")
    run_cse("anim_batch_t202", "\n".join(lines_02))

    # === BATCH B: T2_06 (Wavy) — Anim03-Wavy + Workbench State ===
    cst_02w = (STATES_DIR / "02a_Wavy_Fin_Interactive_PostAndAnim.cst").as_posix()
    lines_06 = [
        f"> load filename={(RES_DIR / 'T2_06.dat.h5').as_posix()}, force_reload=true",
        "> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1",
        f"""
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
END
SURFACE GROUP:WallFilm3D
  Location List = {cht_06}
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
STREAMLINE:ChargeAirStreamlines
  Streamline Type = 3D Streamline
  Location List = inlet
  Variable = Velocity
  Locator Sampling Method = Equally Spaced
  Number of Samples = 42
  Streamline Direction = Forward
  Colour Mode = Variable
  Colour Variable = Temperature
  Range = User Specified
  Min = 314.0 [K]
  Max = 378.2 [K]
  Line Width = 2
  Visibility = On
END
ANIMATION:
  QAnim Object List = /STREAMLINE:ChargeAirStreamlines
  QAnim Frames = 30
  QAnim Looping = Loop
  QAnim Override Symbol = On
  QAnim Symbol Type = Ball
  QAnim Symbol Size = 0.85
  QAnim Symbol Spacing = 0.45
  White Background = On
  Antialiasing = On
END
> show /SURFACE GROUP:WallFilm3D, /STREAMLINE:ChargeAirStreamlines, view=/VIEW:View 1
> update
> savestate filename={cst_02w}
""",
    ]
    for i, (p_deg, y_deg) in enumerate(zip(pitches, yaws)):
        qx, qy, qz, qw = euler_to_quat(p_deg, y_deg, 0.0)
        lines_06.append(f"""
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 23.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {qx:.5f}, {qy:.5f}, {qz:.5f}, {qw:.5f}
  END
END
> update
{hardcopy_cmd(d_a3 / f"wavy_{i:02d}.png", 1400, 480)}
""")
    lines_06.append("> quit\n")
    run_cse("anim_batch_t206", "\n".join(lines_06))

    # === BATCH C: T2_10 (Louvered) — Anim03-Louvered + Workbench State ===
    cst_02l = (STATES_DIR / "02b_Louvered_Fin_Interactive_PostAndAnim.cst").as_posix()
    lines_10 = [
        f"> load filename={(RES_DIR / 'T2_10.dat.h5').as_posix()}, force_reload=true",
        "> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1",
        f"""
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
END
SURFACE GROUP:WallFilm3D
  Location List = {cht_10}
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
STREAMLINE:ChargeAirStreamlines
  Streamline Type = 3D Streamline
  Location List = inlet
  Variable = Velocity
  Locator Sampling Method = Equally Spaced
  Number of Samples = 42
  Streamline Direction = Forward
  Colour Mode = Variable
  Colour Variable = Temperature
  Range = User Specified
  Min = 314.0 [K]
  Max = 378.2 [K]
  Line Width = 2
  Visibility = On
END
ANIMATION:
  QAnim Object List = /STREAMLINE:ChargeAirStreamlines
  QAnim Frames = 30
  QAnim Looping = Loop
  QAnim Override Symbol = On
  QAnim Symbol Type = Ball
  QAnim Symbol Size = 0.85
  QAnim Symbol Spacing = 0.45
  White Background = On
  Antialiasing = On
END
> show /SURFACE GROUP:WallFilm3D, /STREAMLINE:ChargeAirStreamlines, view=/VIEW:View 1
> update
> savestate filename={cst_02l}
""",
    ]
    for i, (p_deg, y_deg) in enumerate(zip(pitches, yaws)):
        qx, qy, qz, qw = euler_to_quat(p_deg, y_deg, 0.0)
        lines_10.append(f"""
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00125
    Scale = 23.0
    Pan = 0.0, 0.0
    Rotation Quaternion = {qx:.5f}, {qy:.5f}, {qz:.5f}, {qw:.5f}
  END
END
> update
{hardcopy_cmd(d_a3 / f"louver_{i:02d}.png", 1400, 480)}
""")
    lines_10.append("> quit\n")
    run_cse("anim_batch_t210", "\n".join(lines_10))

    # === BATCH D: T2_15 (3-Fin-Pitch 488k-cell Assembly) — Anim04 Turntable + Workbench State ===
    d_a4 = FRAMES_DIR / "a4_3fp"
    d_a4.mkdir(parents=True, exist_ok=True)
    cst_03 = (STATES_DIR / "03_ThreePitch_Drainage_Interactive_PostAndAnim.cst").as_posix()
    lines_15 = [
        f"> load filename={(RES_DIR / 'T2_15.dat.h5').as_posix()}, force_reload=true",
        "> hide /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1",
        f"""
VIEW:View 1
  Axis Visibility = Off
  Ruler Visibility = Off
  Camera Mode = User Specified
END
SURFACE GROUP:WallFilm3Fp
  Location List = {cht_15}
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
STREAMLINE:ChargeAirStreamlines
  Streamline Type = 3D Streamline
  Location List = inlet
  Variable = Velocity
  Locator Sampling Method = Equally Spaced
  Number of Samples = 48
  Streamline Direction = Forward
  Colour Mode = Variable
  Colour Variable = Velocity
  Range = User Specified
  Min = 0.0 [m s^-1]
  Max = 12.0 [m s^-1]
  Line Width = 1
  Visibility = Off
END
ANIMATION:
  QAnim Object List = /STREAMLINE:ChargeAirStreamlines
  QAnim Frames = 30
  QAnim Looping = Loop
  QAnim Override Symbol = On
  QAnim Symbol Type = Ball
  QAnim Symbol Size = 0.85
  QAnim Symbol Spacing = 0.45
  White Background = On
  Antialiasing = On
END
> show /SURFACE GROUP:WallFilm3Fp, view=/VIEW:View 1
> update
> savestate filename={cst_03}
""",
    ]
    n_t = 30
    angles_t = np.linspace(0.0, 2.0 * math.pi, n_t, endpoint=False)
    for i, th in enumerate(angles_t):
        # Smooth continuous 3-D orbital inspection around the 3-fin-pitch core
        yaw_deg = 32.0 * math.sin(th)
        pitch_deg = 22.0 + 12.0 * math.cos(th)
        qx, qy, qz, qw = euler_to_quat(pitch_deg, yaw_deg, 0.0)
        lines_15.append(f"""
VIEW:View 1
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.078, 0.0075, 0.00375
    Scale = 22.5
    Pan = 0.0, 0.0
    Rotation Quaternion = {qx:.5f}, {qy:.5f}, {qz:.5f}, {qw:.5f}
  END
END
> update
{hardcopy_cmd(d_a4 / f"turntable_{i:02d}.png", 1400, 520)}
""")
    lines_15.append("> quit\n")
    run_cse("anim_batch_t215", "\n".join(lines_15))

    return z_vals, x_vals


# ---------------------------------------------------------------------------
# 2. Composite Crisp Publication Frames & Encode Animations (.gif + .webp)
# ---------------------------------------------------------------------------
def compose_all_animations(z_vals: np.ndarray, x_vals: np.ndarray):
    cmap = load_ansys_cmap()
    rw = json.loads((REPO / "08_postprocessing/rowwise_condensation_summary.json").read_text(encoding="utf-8"))
    row_shares = [r["cond_share_pct"] for r in rw["T2_02"]["rows"]]

    # --- Anim 01: Spanwise Boundary-Layer Z-Sweep (Velocity + Temperature) ---
    d_a1 = FRAMES_DIR / "a1_zsweep"
    comp1 = FRAMES_DIR / "c1"
    comp1.mkdir(parents=True, exist_ok=True)
    c1_paths = []
    for i, zv in enumerate(z_vals):
        z_mm = zv * 1e3
        fig = plt.figure(figsize=(10.5, 4.7), dpi=130)
        gs = fig.add_gridspec(2, 2, width_ratios=[22, 1], hspace=0.34, wspace=0.05, left=0.03, right=0.92, top=0.84, bottom=0.07)
        fig.suptitle(
            f"ANSYS 2025 R2 Spanwise Boundary-Layer Sweep (4 bar(a), 4.5 m/s)  |  Plane z = {z_mm:.2f} mm  "
            f"({'Channel Core' if z_mm < 0.70 else 'Near Fin Wall'})",
            fontsize=11.0, fontweight="bold", color="#1B365D", y=0.95,
        )

        # Top: Velocity
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(crop_strip(d_a1 / f"vel_{i:02d}.png"), aspect="auto")
        ax1.axis("off")
        ax1.set_title("(a) Velocity Magnitude [m/s] — Gap Acceleration & Wall Boundary Layer", loc="left", fontsize=9.2, fontweight="bold")
        cax1 = fig.add_subplot(gs[0, 1])
        sm1 = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0.0, 12.0))
        cb1 = fig.colorbar(sm1, cax=cax1)
        cb1.set_ticks([0, 3, 6, 9, 12])
        cb1.set_label("Velocity [m/s]", fontsize=8.0)

        # Bottom: Temperature
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.imshow(crop_strip(d_a1 / f"temp_{i:02d}.png"), aspect="auto")
        ax2.axis("off")
        ax2.set_title("(b) Static Temperature [K] — Cooling Below $T_{\\mathrm{dp}} = 328.3$ K Near Fin Surface", loc="left", fontsize=9.2, fontweight="bold")
        cax2 = fig.add_subplot(gs[1, 1])
        sm2 = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(314.0, 378.2))
        cb2 = fig.colorbar(sm2, cax=cax2)
        cb2.set_ticks([315, 330, 345, 360, 375])
        cb2.set_label("Temp. [K]", fontsize=8.0)

        out_f = comp1 / f"f_{i:02d}.png"
        fig.savefig(out_f, facecolor="white")
        plt.close(fig)
        c1_paths.append(out_f)
    encode_animation(c1_paths, ANIM_DIR / "Anim01_Spanwise_BoundaryLayer_Sweep", fps=8)

    # --- Anim 02: Streamwise Row-by-Row Cooling & Condensation Sweep ---
    d_a2 = FRAMES_DIR / "a2_xsweep"
    comp2 = FRAMES_DIR / "c2"
    comp2.mkdir(parents=True, exist_ok=True)
    c2_paths = []
    for i, xv in enumerate(x_vals):
        x_mm = xv * 1e3
        active_row = min(6, max(1, int(x_mm // 26.0) + 1))
        fig = plt.figure(figsize=(10.5, 5.2), dpi=130)
        gs = fig.add_gridspec(2, 2, width_ratios=[22, 1], height_ratios=[1.65, 1.0],
                              hspace=0.32, wspace=0.05, left=0.06, right=0.92, top=0.88, bottom=0.10)
        fig.suptitle(
            f"ANSYS 2025 R2 Streamwise Row-by-Row Cooling & Condensation Sweep  |  Slice x = {x_mm:5.1f} mm (Tube Row {active_row} of 6)",
            fontsize=10.8, fontweight="bold", color="#1B365D", y=0.96,
        )

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(crop_strip(d_a2 / f"xsweep_{i:02d}.png"), aspect="auto")
        ax1.axis("off")
        ax1.set_title("3-D Eulerian Wall Film (0–1.6 µm) with Live Cross-Section Temperature Slice (314–378 K)", loc="left", fontsize=9.0, fontweight="bold")
        cax1 = fig.add_subplot(gs[0, 1])
        sm1 = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(314.0, 378.2))
        cb1 = fig.colorbar(sm1, cax=cax1)
        cb1.set_ticks([315, 330, 345, 360, 375])
        cb1.set_label("Slice T [K]", fontsize=8.0)

        ax2 = fig.add_subplot(gs[1, 0])
        cols = ["#D55E00" if (r + 1) == active_row else ("#0072B2" if (r + 1) < active_row else "#CBD5E1") for r in range(6)]
        bars = ax2.bar(np.arange(1, 7), row_shares, width=0.52, color=cols)
        for b, val in zip(bars, row_shares):
            ax2.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax2.set_xticks(range(1, 7))
        ax2.set_xticklabels([f"Row {r}" for r in range(1, 7)])
        ax2.set_ylim(0, 32)
        ax2.set_ylabel("Row share [%]")
        ax2.set_title("Cumulative Downstream Condensation Localization (Rows 4–6 = 65.9% of Total Condensate)", loc="left", fontsize=8.8, fontweight="bold")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(True, axis="y", alpha=0.3)

        out_f = comp2 / f"f_{i:02d}.png"
        fig.savefig(out_f, facecolor="white")
        plt.close(fig)
        c2_paths.append(out_f)
    encode_animation(c2_paths, ANIM_DIR / "Anim02_Streamwise_RowByRow_Condensation", fps=7)

    # --- Anim 03: 3-D Streamlines + Wall-Film Orbit (Plain -> Wavy -> Louvered) ---
    d_a3 = FRAMES_DIR / "a3_orbit"
    comp3 = FRAMES_DIR / "c3"
    comp3.mkdir(parents=True, exist_ok=True)
    c3_paths = []
    specs3 = [
        ("plain", "Plain Plate Fin (Fp = 2.5 mm)", "Q = 22.8 W | ΔP = 334 Pa | h_max = 1.71 µm"),
        ("wavy", "Herringbone Wavy Fin (Aw = 0.65 mm)", "Q = 23.8 W (+4.3%) | ΔP = 358 Pa (+6.9%) | h_max = 1.85 µm"),
        ("louver", "Louvered Fin (θl = 25°, Lp = 2.2 mm)", "Q = 22.4 W (-1.8%) | ΔP = 460 Pa (+37.5%) | h_max = 1.92 µm"),
    ]
    f_idx = 0
    for tag, title_fin, metrics in specs3:
        for i in range(12):
            fig = plt.figure(figsize=(10.5, 4.4), dpi=130)
            gs = fig.add_gridspec(1, 3, width_ratios=[22, 1, 1], wspace=0.14, left=0.02, right=0.91, top=0.80, bottom=0.10)
            fig.suptitle(
                f"3-D Velocity Streamlines & Eulerian Wall-Film Orbit — {title_fin}",
                fontsize=11.0, fontweight="bold", color="#1B365D", y=0.94,
            )
            fig.text(0.50, 0.855, f"4 bar(a), V_face = 4.5 m/s, t = 0.30 s   |   {metrics}",
                     ha="center", va="center", fontsize=9.0, color="#333333")

            ax = fig.add_subplot(gs[0, 0])
            ax.imshow(crop_strip(d_a3 / f"{tag}_{i:02d}.png"), aspect="auto")
            ax.axis("off")

            cax1 = fig.add_subplot(gs[0, 1])
            sm1 = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(314.0, 378.2))
            cb1 = fig.colorbar(sm1, cax=cax1)
            cb1.set_ticks([315, 330, 345, 360, 375])
            cb1.set_label("Streamline T [K]", fontsize=7.6)
            cb1.ax.tick_params(labelsize=7.2)

            cax2 = fig.add_subplot(gs[0, 2])
            sm2 = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0.0, 1.6))
            cb2 = fig.colorbar(sm2, cax=cax2)
            cb2.set_ticks([0.0, 0.4, 0.8, 1.2, 1.6])
            cb2.set_label("Film h [µm]", fontsize=7.6)
            cb2.ax.tick_params(labelsize=7.2)

            out_f = comp3 / f"f_{f_idx:02d}.png"
            fig.savefig(out_f, facecolor="white")
            plt.close(fig)
            c3_paths.append(out_f)
            f_idx += 1
    encode_animation(c3_paths, ANIM_DIR / "Anim03_3D_Streamlines_WallFilm_Orbit", fps=7)

    # --- Anim 04: 3-Fin-Pitch Spanwise Wall-Film 3-D Turntable ---
    d_a4 = FRAMES_DIR / "a4_3fp"
    comp4 = FRAMES_DIR / "c4"
    comp4.mkdir(parents=True, exist_ok=True)
    c4_paths = []
    for i in range(30):
        fig = plt.figure(figsize=(10.5, 4.4), dpi=130)
        gs = fig.add_gridspec(1, 2, width_ratios=[22, 1], wspace=0.05, left=0.02, right=0.92, top=0.81, bottom=0.08)
        fig.suptitle(
            "Three-Pitch Spanwise Assembly (488k Cells) — 3-D Eulerian Wall-Film Inspection",
            fontsize=11.0, fontweight="bold", color="#1B365D", y=0.94,
        )
        fig.text(0.50, 0.855, "4 bar(a), 4.5 m/s, t = 0.30 s   |   Uniform multi-pitch film periodicity (≤1.5% deviation from single pitch)",
                 ha="center", va="center", fontsize=8.8, color="#333333")

        ax = fig.add_subplot(gs[0, 0])
        ax.imshow(crop_strip(d_a4 / f"turntable_{i:02d}.png"), aspect="auto")
        ax.axis("off")

        cax = fig.add_subplot(gs[0, 1])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0.0, 1.6))
        cb = fig.colorbar(sm, cax=cax)
        cb.set_ticks([0.0, 0.4, 0.8, 1.2, 1.6])
        cb.set_label("Wall film $h_{\\mathrm{film}}$ [µm]", fontsize=8.0)

        out_f = comp4 / f"f_{i:02d}.png"
        fig.savefig(out_f, facecolor="white")
        plt.close(fig)
        c4_paths.append(out_f)
    encode_animation(c4_paths, ANIM_DIR / "Anim04_3Pitch_Spanwise_WallFilm_Turntable", fps=10)


def cleanup_temp():
    for d in (FRAMES_DIR, ANIM_DIR / "_test"):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
    test_py = REPO / "08_postprocessing/test_cfdpost_anim.py"
    if test_py.exists():
        test_py.unlink()


if __name__ == "__main__":
    z_vals, x_vals = render_raw_frames_and_states()
    compose_all_animations(z_vals, x_vals)
    cleanup_temp()
    print("=== ALL 4 CFD-POST ANIMATIONS & INTERACTIVE WORKBENCH STATES COMPLETE ===")
