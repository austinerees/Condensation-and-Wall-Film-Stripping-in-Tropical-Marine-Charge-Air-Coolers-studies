"""
Version 2 Publication Figure Suite — Scilight Press / Thermal Science and Applications (TSA) House Style.

Generates all 13 decluttered, journal-width (7.1 in / 180 mm) figures in:
  - Native editable vector .svg  (svg.fonttype = 'none', Arial typography)
  - 1000 DPI lossless .tiff      (LZW-compressed, explicit 1000x1000 DPI metadata)
  - 1000 DPI lossless .png       (explicit 1000x1000 DPI metadata)
  - Vector .pdf                  (for LaTeX / pdflatex compilation)

Version 1 figures in 10_figures/ are preserved completely untouched.
All internal case/campaign labels (T1_*, T2_*, G01-G09, H1-H3, Tier-1/2, 1-Fp/3-Fp) are absent.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO = Path(__file__).resolve().parents[1]
RAW_PUB = REPO / "10_figures/ansys_pub_panels"
RAW_HQ = REPO / "10_figures/ansys_raw_hq"
RAW_OLD = REPO / "10_figures/ansys_raw"
V2 = REPO / "10_figures/v2_clean"
PANELS_DIR = V2 / "panels"
V2.mkdir(parents=True, exist_ok=True)
PANELS_DIR.mkdir(parents=True, exist_ok=True)

# Scilight Press / TSA House Specifications:
# Clean Arial typography, editable SVG text, 1:1 journal print scale (7.1 in = 180 mm full width)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.linewidth": 1.45,
    "lines.markersize": 4.2,
    "grid.color": "#BDBDBD",
    "grid.linewidth": 0.45,
    "grid.alpha": 0.40,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D0D0D0",
    "legend.framealpha": 0.92,
    "legend.borderpad": 0.35,
    "legend.handlelength": 1.8,
})

# Colorblind-safe Okabe-Ito / publication palette
PAL = {
    "blue": "#0072B2",
    "navy": "#1B365D",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "teal": "#0E7C7B",
    "purple": "#7B3F8C",
    "gray": "#4D4D4D",
}


def load_ansys_cmap() -> mcolors.ListedColormap:
    lut_p = RAW_HQ / "ansys_rainbow_lut.npy"
    if lut_p.exists():
        lut = np.load(lut_p)
    else:
        im = np.asarray(Image.open(RAW_OLD / "ansys_field_velocity.png").convert("RGB"))
        strip = im[55:59, 22:284].mean(axis=0) / 255.0
        xs_old = np.linspace(0.0, 1.0, len(strip))
        xs_new = np.linspace(0.0, 1.0, 256)
        lut = np.clip(np.column_stack([np.interp(xs_new, xs_old, strip[:, c]) for c in range(3)]), 0.0, 1.0)
    return mcolors.ListedColormap(lut, name="ansys_cfdpost_rainbow")


def save_v2(fig: plt.Figure, stem: str):
    """Export native editable .svg, 1000 DPI .png, 1000 DPI LZW .tiff, and vector .pdf."""
    svg_p = V2 / f"{stem}.svg"
    png_p = V2 / f"{stem}.png"
    tif_p = V2 / f"{stem}.tiff"
    pdf_p = V2 / f"{stem}.pdf"

    fig.savefig(svg_p, bbox_inches="tight", facecolor="white", pad_inches=0.05)
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white", pad_inches=0.05)
    fig.savefig(png_p, dpi=1000, bbox_inches="tight", facecolor="white", pad_inches=0.05)
    plt.close(fig)

    # Convert 1000-DPI PNG losslessly to LZW-compressed 1000-DPI TIFF with explicit DPI metadata
    with Image.open(png_p) as im:
        rgb = im.convert("RGB")
        rgb.save(tif_p, format="TIFF", compression="tiff_lzw", dpi=(1000, 1000))
        w_px, h_px = rgb.size
    print(
        f"[V2-1000DPI] {stem}: {w_px}x{h_px} px | "
        f"svg={svg_p.stat().st_size/1e3:.0f} KB, "
        f"png={png_p.stat().st_size/1e6:.2f} MB, "
        f"tiff={tif_p.stat().st_size/1e6:.2f} MB"
    )


def crop_ansys(fname: str, pad: int = 10, strip_corner_logo: bool = True, bbox: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Load high-res ANSYS CFD-Post render from ansys_pub_panels (fallback HQ/OLD) and crop cleanly."""
    if (RAW_PUB / fname).exists():
        p = RAW_PUB / fname
    elif (RAW_HQ / fname).exists():
        p = RAW_HQ / fname
    else:
        p = RAW_OLD / fname
    arr = np.asarray(Image.open(p).convert("RGB")).copy()
    H, W = arr.shape[:2]
    if strip_corner_logo:
        arr[0:int(0.16 * H), int(0.80 * W):W] = 255
    if bbox is not None:
        y0, y1, x0, x1 = bbox
        return arr[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    mask = np.any(arr < 246, axis=2)
    if not mask.any():
        return arr
    ys, xs = np.where(mask)
    return arr[
        max(0, ys.min() - pad):min(H, ys.max() + pad),
        max(0, xs.min() - pad):min(W, xs.max() + pad),
    ]


def save_individual_panel_1000dpi(arr: np.ndarray, panel_name: str, width_in: float = 3.6):
    """Export an individual panel cleanly as lossless 1000-DPI PNG inside 10_figures/v2_clean/panels/."""
    h, w = arr.shape[:2]
    aspect = h / max(w, 1)
    fig, ax = plt.subplots(figsize=(width_in, width_in * aspect))
    ax.imshow(arr)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    out_p = PANELS_DIR / f"{panel_name}.png"
    fig.savefig(out_p, dpi=1000, facecolor="white", pad_inches=0)
    plt.close(fig)


def _quat_proj_2d(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> dict[str, tuple[float, float]]:
    """Exact 2-D screen projection (u, v) of right-handed world axes (+x, +y, +z) for a CFD-Post camera."""
    import math
    rx, ry, rz = map(math.radians, (pitch_deg, yaw_deg, roll_deg))
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    qx = sx * cy * cz - cx * sy * sz
    qy = cx * sy * cz + sx * cy * sz
    qz = cx * cy * sz - sx * sy * cz
    qw = cx * cy * cz + sx * sy * sz
    R = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])
    # CFD-Post rotates camera by R, so world basis vectors project via rows of R.T
    RT = R.T
    return {
        "x": (float(RT[0, 0]), float(RT[0, 1])),
        "y": (float(RT[1, 0]), float(RT[1, 1])),
        "z": (float(RT[2, 0]), float(RT[2, 1])),
    }


def add_rgb_triad_inset(
    fig: plt.Figure,
    fx: float,
    fy: float,
    size_in: float = 0.48,
    euler_deg: tuple[float, float, float] | None = None,
    ortho_xy: bool = False,
):
    """
    Place a physically square (1:1 aspect) right-handed 3-D RGB (x=red, y=green, z=blue)
    axis triad at figure coordinates (fx, fy) [center], properly oriented to the exact 3-D camera.
    """
    fw, fh = fig.get_size_inches()
    w_f = size_in / fw
    h_f = size_in / fh
    tax = fig.add_axes([fx - 0.5 * w_f, fy - 0.5 * h_f, w_f, h_f], zorder=20)
    tax.set_xlim(-1.45, 1.45)
    tax.set_ylim(-1.45, 1.45)
    tax.set_aspect("equal")
    tax.patch.set_alpha(0.0)
    tax.axis("off")

    if ortho_xy:
        # True right-handed orthographic x-y view (+x right, +y up, +z out of page -> standard circle-dot symbol)
        vecs = {"x": (0.95, 0.0), "y": (0.0, 0.95)}
        cols = {"x": "#D62728", "y": "#2CA02C"}
        for k in ("x", "y"):
            u, v = vecs[k]
            tax.annotate(
                "", xy=(u, v), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16", color=cols[k], lw=1.1, shrinkA=0, shrinkB=0),
            )
            tax.text(u * 1.24, v * 1.24, k, color=cols[k], fontsize=6.4, fontweight="bold", ha="center", va="center")
        # Out-of-plane +z symbol (circle with center dot, blue)
        tax.add_patch(patches.Circle((0, 0), 0.19, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=0.95, zorder=5))
        tax.add_patch(patches.Circle((0, 0), 0.055, facecolor="#1F77B4", edgecolor="none", zorder=6))
        tax.text(-0.42, -0.40, "z", color="#1F77B4", fontsize=6.3, fontweight="bold", ha="center", va="center")
    else:
        p_d, y_d, r_d = euler_deg if euler_deg is not None else (42.0, -26.0, 4.0)
        vecs = _quat_proj_2d(p_d, y_d, r_d)
        cols = {"x": "#D62728", "y": "#2CA02C", "z": "#1F77B4"}
        # Draw subtle origin dot
        tax.plot(0, 0, "o", color="#222222", ms=2.0, zorder=4)
        for k in ("z", "y", "x"):
            u, v = vecs[k]
            tax.annotate(
                "", xy=(u, v), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16", color=cols[k], lw=1.1, shrinkA=0, shrinkB=0),
                zorder=5,
            )
            nrm = max((u * u + v * v) ** 0.5, 1e-6)
            lx = u + 0.30 * (u / nrm)
            ly = v + 0.30 * (v / nrm)
            tax.text(lx, ly, k, color=cols[k], fontsize=6.4, fontweight="bold", ha="center", va="center", zorder=6)


def draw_rgb_triad(ax: plt.Axes, x0: float, y0: float, length: float = 0.045, show_z: bool = True):
    """Legacy triad helper kept for Figure 3 compatibility."""
    ax.annotate("", xy=(x0 + length, y0), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18", color="#D62728", lw=1.0), clip_on=False)
    ax.text(x0 + length + 0.008, y0, "x", transform=ax.transAxes, color="#D62728", fontsize=6.4, fontweight="bold", va="center", clip_on=False)
    ax.annotate("", xy=(x0, y0 + length * 2.2), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18", color="#2CA02C", lw=1.0), clip_on=False)
    ax.text(x0, y0 + length * 2.2 + 0.03, "y", transform=ax.transAxes, color="#2CA02C", fontsize=6.4, fontweight="bold", ha="center", va="bottom", clip_on=False)
    if show_z:
        ax.annotate("", xy=(x0 - length * 0.55, y0 - length * 0.95), xytext=(x0, y0), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.16", color="#1F77B4", lw=1.0), clip_on=False)
        ax.text(x0 - length * 0.65, y0 - length * 1.15, "z", transform=ax.transAxes, color="#1F77B4", fontsize=6.4, fontweight="bold", ha="right", va="top", clip_on=False)


def draw_flow_arrow(ax: plt.Axes, x0: float, y0: float, length: float = 0.11, label: str = "Flow (+x)"):
    """Draw a crisp black Flow (+x) arrow in axes-fraction coordinates."""
    ax.annotate("", xy=(x0 + length, y0), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.22", color="#111111", lw=1.15), clip_on=False)
    ax.text(x0 + 0.5 * length, y0 + 0.04, label, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#111111", clip_on=False)


def draw_scale_bar(ax: plt.Axes, x0_frac: float, y0_frac: float, len_frac: float, label: str):
    """Draw a crisp native-vector scale bar in axes-fraction coordinates."""
    ax.plot(
        [x0_frac, x0_frac + len_frac],
        [y0_frac, y0_frac],
        transform=ax.transAxes,
        color="#222222",
        lw=1.6,
        solid_capstyle="butt",
        clip_on=False,
    )
    for xf in (x0_frac, x0_frac + len_frac):
        ax.plot([xf, xf], [y0_frac - 0.025, y0_frac + 0.025], transform=ax.transAxes, color="#222222", lw=1.1, clip_on=False)
    ax.text(
        x0_frac + 0.5 * len_frac,
        y0_frac + 0.04,
        label,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.6,
        color="#222222",
    )


# ---------------------------------------------------------------------------
# Figure 1: End-to-end Simulation Workflow Diagram (decluttered, journal width)
# ---------------------------------------------------------------------------
def fig01_simulation_workflow():
    fig, ax = plt.subplots(figsize=(7.2, 3.65))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def card(x, y, w, h, title, body, fc, ec):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.30,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, lw=1.1, zorder=2
        )
        ax.add_patch(rect)
        hh = 4.2
        hdr = patches.FancyBboxPatch(
            (x, y + h - hh), w, hh, boxstyle="round,pad=0.30,rounding_size=0.9",
            facecolor=ec, edgecolor=ec, lw=0.8, zorder=3
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2 + 0.05, title, ha="center", va="center",
                fontsize=6.55, fontweight="bold", color="#FFFFFF", zorder=4)
        ax.text(x + w / 2, y + (h - hh) / 2 - 0.1, body, ha="center", va="center",
                fontsize=6.15, color="#1A1A1A", linespacing=1.35, zorder=4)

    def arrow(x1, y1, x2, y2, col="#2C3E50"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.26", color=col, lw=1.2),
            zorder=5,
        )

    y_top, h_top, w_box = 31.0, 17.2, 21.8
    y_bot, h_bot = 2.0, 17.2
    xs = [1.4, 26.5, 51.6, 76.7]

    card(xs[0], y_top, w_box, h_top, "1. Climate & Psychrometry",
         "• ERA5 Offshore Bonny\n  (2016–2019, 35,064 h)\n• Real-gas CoolProp & CIPM\n• 4–10 MW load envelope\n  (2–5 bar(a), 30–36 °C)",
         "#EDF6FC", PAL["blue"])

    card(xs[1], y_top, w_box, h_top, "2. Parametric 3-D CAD",
         "• OpenCASCADE / Gmsh\n• Staggered 6-row cores\n  ($D_o$=12, $P_t$=30, $P_l$=26 mm)\n• Plain, wavy & louvered\n  fins ($F_p$=2.0–3.5 mm)",
         "#FFF7EA", PAL["orange"])

    card(xs[2], y_top, w_box, h_top, "3. Conformal CHT Mesh",
         "• ANSYS Fluent Meshing\n• Shared watertight topology\n• Fluid poly-hexcore + solid\n• 4–14 uniform prisms\n  ($y^+_{\\mathrm{avg}}$=0.4–2.6, ortho ≥0.18)",
         "#EAF7F2", PAL["green"])

    card(xs[3], y_top, w_box, h_top, "4. Multiphysics CFD",
         "• ANSYS Fluent 2025 R2\n• SST $k\\text{-}\\omega$ + Energy + Species\n• Conformal CHT (Al 3003)\n• Eulerian Wall Film (EWF)\n  + Lagrangian DPM track",
         "#FDEDE8", PAL["vermilion"])

    card(xs[0], y_bot, w_box, h_bot, "5. Verification & Validation",
         "• 3-grid Celik GCI ($p$=2)\n  (118k / 197k / 370k cells)\n• $\\Delta t$, $\\theta_c$ & $D$ sensitivity\n• 8-case ASME V&V 20\n  dry/wet fin benchmarks",
         "#F5EFF9", PAL["purple"])

    card(xs[1], y_bot, w_box, h_bot, "6. Parametric CFD Matrix",
         "• 45 screening runs across\n  boost, $V_{\\mathrm{face}}$, rows & fins\n• 16 extended transient\n  EWF–DPM runs ($t$=0.30 s)\n• 3-pitch spanwise check",
         "#EEF4FB", PAL["navy"])

    card(xs[2], y_bot, w_box, h_bot, "7. GP Surrogate & Climate",
         "• ARD Matérn-5/2 GP\n  (5-fold CV $R^2$=0.978–0.993)\n• Combined GP + GCI 95% CI\n• Coupled to 35,064 h\n  Offshore Bonny ERA5",
         "#EBF7F7", PAL["teal"])

    card(xs[3], y_bot, w_box, h_bot, "8. Engineering Guidelines",
         "• Workbench + CFD-Post\n  reproducible archives\n• 4–10 MW drain sizing\n  (13–37 L/h wall; ≤546 L/h)\n• Dew-point & fin rules",
         "#FFF9EB", "#9A6700")

    for i in range(3):
        arrow(xs[i] + w_box + 0.55, y_top + h_top / 2, xs[i + 1] - 0.55, y_top + h_top / 2)
        arrow(xs[i] + w_box + 0.55, y_bot + h_bot / 2, xs[i + 1] - 0.55, y_bot + h_bot / 2)

    # Clean orthogonal corridor connectors (generous breathing room between y=19.5 and y=30.7)
    y_main = 23.6
    ax.plot(
        [xs[3] + w_box / 2, xs[3] + w_box / 2, xs[0] + w_box / 2, xs[0] + w_box / 2],
        [y_top - 0.4, y_main, y_main, y_bot + h_bot + 1.0],
        color="#2C3E50", lw=1.2, zorder=4,
    )
    arrow(xs[0] + w_box / 2, y_bot + h_bot + 1.5, xs[0] + w_box / 2, y_bot + h_bot + 0.45)

    y_era5 = 27.0
    x_c1 = xs[0] + w_box * 0.65
    x_c7 = xs[2] + w_box * 0.50
    ax.plot(
        [x_c1, x_c1, x_c7, x_c7],
        [y_top - 0.4, y_era5, y_era5, y_bot + h_bot + 1.0],
        color=PAL["blue"], lw=1.1, ls="--", zorder=3,
    )
    arrow(x_c7, y_bot + h_bot + 1.5, x_c7, y_bot + h_bot + 0.45, col=PAL["blue"])
    ax.text(
        0.5 * (x_c1 + x_c7), y_era5 + 0.55,
        "Hourly ERA5 climate forcing (35,064 h)",
        fontsize=6.4, style="italic", color=PAL["blue"], ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95),
    )

    save_v2(fig, "Fig01_simulation_workflow")


def draw_orthographic_geometry_nomenclature(ax_xy: plt.Axes, ax_xz: plt.Axes):
    """
    Exact two-view orthographic engineering drawing (Top x-y Plane + Side Elevation x-z Plane)
    replicating the visual style of Marine_CAC_Desired_CFD_Figures.docx (last figure) with 100%
    geometric fidelity to our Table 1 / Section 2.2 6-row staggered marine CAC core:
      Do = 12.0 mm (1.0 mm wall), Pl = 26.0 mm, Pt = 30.0 mm (Wy = Pt/2 = 15.0 mm),
      Lc = 6*Pl = 156.0 mm, Fp = 2.5 mm, delta_f = 0.20 mm, Hz = 3*Fp = 7.5 mm (multi-pitch stack).
    """
    Do, Di, Pl, Pt, Lc, Fp, df = 12.0, 10.0, 26.0, 30.0, 156.0, 2.5, 0.20
    Wy = Pt / 2.0

    # --- TOP VIEW (x-y Plane): full Pt = 30 mm span showing 6 staggered rows + dashed modeled half-pitch Wy ---
    ax = ax_xy
    # Brushed bronze fin plate
    ax.add_patch(patches.Rectangle((0, 0), Lc, Pt, facecolor="#C8A986", edgecolor="#3A2D20", lw=0.9, zorder=1))
    # Subtle metallic horizontal shading bands
    for yy in np.linspace(1.5, Pt - 1.5, 10):
        ax.plot([0.5, Lc - 0.5], [yy, yy], color="#DFC6A8", lw=0.35, alpha=0.45, zorder=2)

    # Staggered 6-row tubes: odd rows (R1,R3,R5) centered at y = 7.5 mm; even rows (R2,R4,R6) centered at y = 22.5 mm
    # (distance between rows in y = Pt/2 = 15.0 mm -> modeled half-pitch Wy = 15.0 mm spans y in [7.5, 22.5]!)
    for r in range(6):
        cx = (r + 0.5) * Pl
        cy = 7.5 if (r % 2 == 0) else 22.5
        # Outer bronze/steel collar + bright blue inner coolant wall + white bore
        ax.add_patch(patches.Circle((cx, cy), Do / 2.0, facecolor="#9C7A54", edgecolor="#222222", lw=0.75, zorder=3))
        ax.add_patch(patches.Circle((cx, cy), Di / 2.0 + 0.35, facecolor="#1484E6", edgecolor="#0A4E8A", lw=0.6, zorder=4))
        ax.add_patch(patches.Circle((cx, cy), Di / 2.0 - 0.65, facecolor="#FFFFFF", edgecolor="#0A4E8A", lw=0.5, zorder=5))
        # Subtle crosshair
        ax.plot([cx - 3.0, cx + 3.0], [cy, cy], color="#444444", lw=0.45, ls="-.", zorder=6)
        ax.plot([cx, cx], [cy - 3.0, cy + 3.0], color="#444444", lw=0.45, ls="-.", zorder=6)

    # Highlight exact modeled unit-channel symmetry box (y = 7.5 to 22.5 -> Wy = Pt/2 = 15.0 mm)
    ax.add_patch(patches.Rectangle((0, 7.5), Lc, Wy, facecolor="none", edgecolor="#C0392B", lw=0.9, ls="--", zorder=7))
    ax.text(Lc + 2.5, 15.0, "$W_y = P_t/2$\n$= 15.0$ mm", fontsize=5.8, color="#C0392B", fontweight="bold", va="center", ha="left")

    # Engineering dimension arrows
    def dim_h(ax_, x1, x2, y_d, y_ref, lbl, va="bottom", dy=0.9):
        ax_.plot([x1, x1], [y_ref, y_d], color="#222222", lw=0.55)
        ax_.plot([x2, x2], [y_ref, y_d], color="#222222", lw=0.55)
        ax_.annotate("", xy=(x2, y_d), xytext=(x1, y_d),
                     arrowprops=dict(arrowstyle="<->,head_length=0.28,head_width=0.16", color="#111111", lw=0.7))
        ax_.text(0.5 * (x1 + x2), y_d + dy, lbl, ha="center", va=va, fontsize=6.0, fontweight="bold", color="#111111")

    def dim_v(ax_, y1, y2, x_d, x_ref, lbl, ha="right", dx=-1.8):
        ax_.plot([x_ref, x_d], [y1, y1], color="#222222", lw=0.55)
        ax_.plot([x_ref, x_d], [y2, y2], color="#222222", lw=0.55)
        ax_.annotate("", xy=(x_d, y2), xytext=(x_d, y1),
                     arrowprops=dict(arrowstyle="<->,head_length=0.28,head_width=0.16", color="#111111", lw=0.7))
        ax_.text(x_d + dx, 0.5 * (y1 + y2), lbl, ha=ha, va="center", fontsize=6.0, fontweight="bold", color="#111111")

    # Pl = 26.0 mm (Row 1 to Row 2 longitudinal pitch)
    dim_h(ax, 13.0, 39.0, 35.5, 22.5, "$P_l = 26.0$ mm", va="bottom", dy=0.8)
    # Do = 12.0 mm (Row 5 tube diameter)
    dim_h(ax, 117.0 - 6.0, 117.0 + 6.0, 35.5, 13.5, "$D_o = 12.0$ mm", va="bottom", dy=0.8)
    # Lc = 6*Pl = 156.0 mm
    dim_h(ax, 0.0, Lc, -6.5, 0.0, "$L_c = 6 P_l = 156.0$ mm", va="top", dy=-1.0)
    # Pt = 30.0 mm cleanly to the left of fin plate (x = -8), with Top View + Flow (+x) cleanly separated at x = -50
    dim_v(ax, 0.0, Pt, -7.0, 0.0, "$P_t = 30.0$ mm", ha="right", dx=-1.8)

    # View label cleanly in far-left margin (Flow (+x) arrow removed per user specification)
    ax.text(-56.0, 15.0, "Top View\n(x–y Plane)", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#1B365D")

    ax.set_xlim(-78, 188)
    ax.set_ylim(-13, 42)
    ax.set_aspect("equal")
    ax.axis("off")

    # --- SIDE ELEVATION (x-z Plane): 4 stacked parallel fins (3 pitches = 7.5 mm) + staggered tubes ---
    axz = ax_xz
    # Visually scale z slightly (2.4x) relative to x in engineering elevation so 0.20 mm fin & 2.5 mm pitch are crisp
    z_vis = 2.4
    n_fins = 4  # 3 full fin pitches (Hz = 3*Fp = 7.5 mm)
    H_tot_v = (n_fins - 1) * Fp * z_vis

    # Draw vertical tubes behind/between fins (rows 1..6)
    for r in range(6):
        cx = (r + 0.5) * Pl
        is_front = (r % 2 == 0)
        fc_t = "#A88A68" if is_front else "#8D7254"
        axz.add_patch(patches.Rectangle((cx - Do / 2.0, 0.0), Do, H_tot_v, facecolor=fc_t, edgecolor="#2B2118", lw=0.65, zorder=2 if is_front else 1))
        if is_front:
            # Show blue coolant bore cross-section cut on front staggered row
            axz.add_patch(patches.Rectangle((cx - Di / 2.0, 0.0), Di, H_tot_v, facecolor="#1A8AE8", edgecolor="#0A4E8A", lw=0.45, alpha=0.82, zorder=3))

    # Draw 4 horizontal plate fins along z
    fin_th_v = max(0.85, df * z_vis * 1.8)
    for k in range(n_fins):
        zk = k * Fp * z_vis
        axz.add_patch(patches.Rectangle((0.0, zk - fin_th_v / 2.0), Lc, fin_th_v, facecolor="#D6BA98", edgecolor="#3A2D20", lw=0.65, zorder=4))

    # Dashed single-pitch symmetry planes at mid-gaps (z = 0.5*Fp and z = 1.5*Fp)
    for z_sym in (0.5 * Fp * z_vis, 1.5 * Fp * z_vis):
        axz.plot([-4.0, Lc + 4.0], [z_sym, z_sym], color="#C0392B", lw=0.75, ls="--", zorder=5)

    # Dimension arrows: Fp = 2.5 mm cleanly beside stack (x = -7), Side Elevation label cleanly at x = -47
    dim_v(axz, 1.0 * Fp * z_vis, 2.0 * Fp * z_vis, -7.0, 0.0, "$F_p = 2.5$ mm", ha="right", dx=-1.8)
    dim_v(axz, 0.0, H_tot_v, Lc + 7.5, Lc, "$H_z = 3 F_p$\n$= 7.5$ mm", ha="left", dx=1.8)
    # Fin thickness callout at top-right fin
    axz.annotate("$\\delta_f = 0.20$ mm", xy=(Lc - 6.0, H_tot_v + fin_th_v / 2.0),
                 xytext=(Lc - 18.0, H_tot_v + 6.5),
                 arrowprops=dict(arrowstyle="-|>", color="#111111", lw=0.7),
                 fontsize=6.0, fontweight="bold", ha="center", va="bottom")
    axz.text(-56.0, 0.5 * H_tot_v, "Side Elevation\n(x–z Plane)", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#1B365D")
    axz.text(Lc * 0.5, -4.5, "Dashed red lines: single-pitch spanwise symmetry ($H_z = F_p = 2.5$ mm)",
             ha="center", va="top", fontsize=5.7, style="italic", color="#C0392B")

    axz.set_xlim(-78, 188)
    axz.set_ylim(-8.5, H_tot_v + 11.5)
    axz.set_aspect("equal")
    axz.axis("off")


# ---------------------------------------------------------------------------
# Figure 2: Native ANSYS 2025 R2 3-D Domain (Visible z-Depth), Table 1 Orthographic Nomenclature & 3-D Fin Cores
# ---------------------------------------------------------------------------
def fig02_ansys_geometry_bcs():
    fig = plt.figure(figsize=(7.2, 5.25), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.38, 1.12], hspace=0.14, wspace=0.06)

    # (a) Full 3-D Oblique Domain showing z-axis depth (3-pitch periodic stack + translucent mesh extensions)
    ax0 = fig.add_subplot(gs[0, :])
    img0 = crop_ansys("Fig02a_Domain_3D.png", pad=12, strip_corner_logo=True)
    save_individual_panel_1000dpi(img0, "Fig02a_Domain_3D", width_in=7.2)
    H0, W0 = img0.shape[:2]
    ax0.imshow(img0)
    ax0.set_xlim(-0.04 * W0, 1.04 * W0)
    ax0.set_ylim(1.58 * H0, -0.78 * H0)

    ax0.annotate(
        "Velocity Inlet\n($V_{\\mathrm{face}}, T_{\\mathrm{in}}, Y_{\\mathrm{H_2O}}$)",
        xy=(0.015 * W0, 0.72 * H0), xytext=(0.01 * W0, -0.62 * H0),
        arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=1.1),
        fontsize=6.6, fontweight="bold", color="#C0392B", va="top",
    )
    ax0.annotate(
        "6-Row CHT Fin/Tube Core\n(Al 3003, $k_s = 180$ W/(m·K))",
        xy=(0.36 * W0, 0.35 * H0), xytext=(0.38 * W0, -0.64 * H0),
        arrowprops=dict(arrowstyle="-|>", color="#8A4B08", lw=1.1),
        fontsize=6.6, fontweight="bold", color="#8A4B08", ha="center", va="top",
    )
    ax0.annotate(
        "Pressure Outlet ($p_g = 0$)\n+ DPM Monitor",
        xy=(0.985 * W0, 0.28 * H0), xytext=(0.74 * W0, -0.62 * H0),
        arrowprops=dict(arrowstyle="-|>", color="#0D8078", lw=1.1),
        fontsize=6.6, fontweight="bold", color="#0D8078", va="top",
    )
    ax0.annotate(
        "Counter-Cross-Flow LT Coolant Tube Walls (Row 6 → Row 1, $h_{\\mathrm{cw}} = 8{,}120$ W/(m$^2$·K))",
        xy=(0.42 * W0, 0.65 * H0), xytext=(0.48 * W0, 1.38 * H0),
        arrowprops=dict(arrowstyle="-|>", color="#0052A3", lw=1.1),
        fontsize=6.5, fontweight="bold", color="#0052A3", ha="center", va="bottom",
    )
    # Downward gravity vector g + accurately oriented 3-D RGB triad matching Fig02a camera (Flow (+x) arrow removed)
    ax0.annotate("", xy=(0.955 * W0, 1.48 * H0), xytext=(0.955 * W0, 0.90 * H0),
                 arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.05))
    ax0.text(0.972 * W0, 1.20 * H0, "$\\mathbf{g}$", fontsize=6.8, fontweight="bold", color="#111111", va="center")
    ax0.axis("off")
    ax0.set_title("(a) 3-D Oblique Computational Domain & Boundary Conditions ($-60 \\leq x \\leq 276$ mm, 3-pitch span shown)", loc="left", fontsize=8.0)

    # (b) Exact Orthographic Geometry Nomenclature (Top x-y & Side x-z) matching Table 1 & Desired_CFD_Figures last figure
    gs_n = gs[1, :].subgridspec(2, 1, height_ratios=[1.32, 0.92], hspace=0.04)
    ax_xy = fig.add_subplot(gs_n[0, 0])
    ax_xz = fig.add_subplot(gs_n[1, 0])
    draw_orthographic_geometry_nomenclature(ax_xy, ax_xz)
    ax_xy.set_title("(b) Staggered 6-Row Geometry Nomenclature — Top ($x$–$y$) & Side Elevation ($x$–$z$) Reference (Table 1)", loc="left", fontsize=8.0, pad=2)

    # (c)-(e) Steep 3-D Multi-Pitch Isometric Zoomed Views Showing z-Axis Fin Stacking, Waves & 25-deg Louvers
    for idx, (fname, pname, ttl) in enumerate([
        ("Fig02b_Plain_3D.png", "Fig02b_Plain_3D", "(c) Plain Plate Fin ($F_p=2.5$ mm)"),
        ("Fig02c_Wavy_3D.png", "Fig02c_Wavy_3D", "(d) Herringbone Wavy ($A_w=0.65$ mm)"),
        ("Fig02d_Louvered_3D.png", "Fig02d_Louvered_3D", "(e) Louvered Fin ($\\theta_l=25^\\circ$)"),
    ]):
        ax = fig.add_subplot(gs[2, idx])
        im_z = crop_ansys(fname, pad=6, strip_corner_logo=True)
        save_individual_panel_1000dpi(im_z, pname, width_in=3.4)
        ax.imshow(im_z)
        ax.axis("off")
        ax.set_title(ttl, loc="left", fontsize=7.4, pad=2)

    # Exact camera-aligned 3-D RGB triad placed cleanly in open lower-left space of panel (a)
    add_rgb_triad_inset(fig, fx=0.075, fy=0.710, size_in=0.50, euler_deg=(42.0, -26.0, 4.0))
    save_v2(fig, "Fig02_ansys_geometry_bcs")

    # Also export standalone 1000-DPI Orthographic Geometry Nomenclature (Table 1 Reference)
    fig_nom = plt.figure(figsize=(6.8, 3.6), constrained_layout=True)
    gs_nom = fig_nom.add_gridspec(2, 1, height_ratios=[1.32, 0.92], hspace=0.05)
    a1, a2 = fig_nom.add_subplot(gs_nom[0, 0]), fig_nom.add_subplot(gs_nom[1, 0])
    draw_orthographic_geometry_nomenclature(a1, a2)
    a1.set_title("Staggered 6-Row Marine CAC Geometry & Thickness Nomenclature (Table 1 Reference)", loc="left", fontsize=8.6, fontweight="bold")
    fig_nom.savefig(PANELS_DIR / "Fig_Table1_Geometry_Nomenclature.png", dpi=1000, bbox_inches="tight", facecolor="white")
    fig_nom.savefig(PANELS_DIR / "Fig_Table1_Geometry_Nomenclature.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig_nom)


# ---------------------------------------------------------------------------
# Figure 3: Native ANSYS Fluent Meshing Conformal Poly-Hexcore & 3-D Prism BL Cutaway
# ---------------------------------------------------------------------------
def fig03_ansys_mesh_prism():
    fig = plt.figure(figsize=(7.2, 3.75), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[0.78, 1.15], hspace=0.14, wspace=0.06)

    ax0 = fig.add_subplot(gs[0, :])
    im_m0 = crop_ansys("Fig03a_Mesh_Full_3D.png", pad=8, strip_corner_logo=True)
    save_individual_panel_1000dpi(im_m0, "Fig03a_Mesh_Full_3D", width_in=7.2)
    ax0.imshow(im_m0)
    ax0.axis("off")
    draw_rgb_triad(ax0, 0.92, 0.12, length=0.030, show_z=True)
    ax0.set_title("(a) 3-D Oblique Conformal Poly-Hexcore Fluid & Solid Mesh — 6-Row Core (196,813 cells)", loc="left", fontsize=8.1)

    for idx, (fname, pname, ttl) in enumerate([
        ("Fig03b_Mesh_Prism_3D.png", "Fig03b_Mesh_Prism_3D", "(b) 3-D Row-3 Collar Prism Layers ($y^+ \\approx 1$)"),
        ("Fig03c_Mesh_Wavy_3D.png", "Fig03c_Mesh_Wavy_3D", "(c) 3-D Wavy Fin Mesh (8 prisms)"),
        ("Fig03d_Mesh_Louvered_3D.png", "Fig03d_Mesh_Louvered_3D", "(d) 3-D Louvered Mesh (4 prisms)"),
    ]):
        ax = fig.add_subplot(gs[1, idx])
        if fname == "Fig03b_Mesh_Prism_3D.png":
            raw_b = crop_ansys(fname, pad=2, strip_corner_logo=False)
            img_b = raw_b[int(0.16 * raw_b.shape[0]):, :]
            save_individual_panel_1000dpi(img_b, pname, width_in=3.4)
            ax.imshow(img_b)
        else:
            img_s = crop_ansys(fname, pad=6, strip_corner_logo=True)
            save_individual_panel_1000dpi(img_s, pname, width_in=3.4)
            ax.imshow(img_s)
        ax.axis("off")
        ax.set_title(ttl, loc="left", fontsize=7.3)

    save_v2(fig, "Fig03_ansys_mesh_prism")


# ---------------------------------------------------------------------------
# Figure 4: Offshore Bonny ERA5 Pressurized Dew-Point Climatology
# ---------------------------------------------------------------------------
def fig04_era5_bonny_climate():
    s = json.loads((REPO / "02_case_definition/era5_bonny_summary.json").read_text(encoding="utf-8"))
    mon = pd.read_csv(REPO / "02_case_definition/era5_bonny_monthly.csv")
    df = pd.read_parquet(REPO / "02_case_definition/era5_bonny_hourly.parquet")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), constrained_layout=True)

    # (a) Monthly cycle
    ax = axes[0]
    m_lbls = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    ax.axhspan(45, 50, color="#E0E0E0", alpha=0.55, label="Receiver (45–50 °C)")
    ax.plot(mon["month"], mon["T_dp_4bar_C"], "o-", color=PAL["vermilion"], ms=3.5, label="$T_{\\mathrm{dp}}$ at 4 bar(a)")
    ax.plot(mon["month"], mon["SST_C"] + 4.0, "s--", color=PAL["blue"], ms=3.3, label="$T_{\\mathrm{cw,in}}$ (SST+4 K)")
    ax.plot(mon["month"], mon["T_amb_C"], "^-", color=PAL["green"], ms=3.5, label="Ambient $T_{\\mathrm{amb}}$")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(m_lbls, fontsize=6.8)
    ax.set_ylim(24, 52)
    ax.set_xlabel("Month")
    ax.set_ylabel("Temperature [°C]")
    ax.set_title("(a) Monthly thermal cycle", loc="left")
    ax.legend(fontsize=6.3, loc="center right", bbox_to_anchor=(1.0, 0.56))
    ax.grid(True)

    # (b) Pressurized dew-point PDFs
    ax = axes[1]
    for p_b, col in [(2, PAL["sky"]), (3, PAL["green"]), (4, PAL["orange"]), (5, PAL["vermilion"])]:
        vals = df[f"T_dp_{p_b}bar_C"].dropna()
        ax.hist(vals, bins=40, density=True, alpha=0.52, color=col,
                label=f"{p_b} bar ({np.percentile(vals, 95):.1f} °C)")
    ax.axvline(45.0, color="#222222", ls="--", lw=0.95)
    ax.axvline(50.0, color="#222222", ls=":", lw=1.05)
    ax.text(44.5, 0.435, "45 °C", fontsize=6.2, ha="right", va="top", color="#222222")
    ax.text(50.4, 0.435, "50 °C", fontsize=6.2, ha="left", va="top", color="#222222")
    ax.set_xlim(18, 57)
    ax.set_ylim(0, 0.46)
    ax.set_xlabel("Pressurized $T_{\\mathrm{dp}}$ [°C]")
    ax.set_ylabel("Probability density [°C$^{-1}$]")
    ax.set_title("(b) Hourly $T_{\\mathrm{dp}}$ (P95 shown)", loc="left")
    ax.legend(fontsize=5.8, loc="upper left", title="Boost (P95)", title_fontsize=6.0, handlelength=1.2, borderpad=0.28)
    ax.grid(True)

    # (c) Annual condensation risk hours
    ax = axes[2]
    t_recs = [40, 45, 50, 55]
    x = np.arange(len(t_recs))
    w = 0.20
    for i, (p_b, col) in enumerate([(2, PAL["sky"]), (3, PAL["green"]), (4, PAL["orange"]), (5, PAL["vermilion"])]):
        hrs = [s["condensation_risk_hours_pct"][f"{p_b}bar"][f"T_rec_{tr}C_pct_hours"] for tr in t_recs]
        ax.bar(x + (i - 1.5) * w, hrs, width=w, color=col, label=f"{p_b} bar(a)")
    ax.text(0.02, 0.96, "2 bar: 0% risk", transform=ax.transAxes,
            fontsize=5.9, color=PAL["blue"], va="top",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CCCCCC", alpha=0.95))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t} °C" for t in t_recs])
    ax.set_xlabel("Receiver set-point $T_{\\mathrm{rec}}$")
    ax.set_ylabel("Hours with $T_{\\mathrm{dp}} > T_{\\mathrm{rec}}$ [%]")
    ax.set_ylim(0, 142)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(c) Bulk risk hours", loc="left")
    ax.legend(fontsize=5.9, loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.2, borderpad=0.25)
    ax.grid(True, axis="y")

    save_v2(fig, "Fig04_era5_bonny_climate")


# ---------------------------------------------------------------------------
# Figure 5: Grid Convergence Index (Celik et al., 2008) & Sensitivity
# ---------------------------------------------------------------------------
def fig05_verification_gci():
    g = json.loads((REPO / "06_verification/gci_results.json").read_text(encoding="utf-8"))
    cells = [g["meshes"]["coarse"]["cells"], g["meshes"]["medium"]["cells"], g["meshes"]["fine"]["cells"]]
    h_eff = [(1.0 / n) ** (1.0 / 3.0) for n in cells]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), constrained_layout=True)

    # (a) Grid convergence
    ax = axes[0]
    for key, lbl, col, mk in [
        ("Q_air_total_W", "$Q_{\\mathrm{tot}}$", PAL["blue"], "o-"),
        ("dp_Pa", "$\\Delta P$", PAL["vermilion"], "s-"),
        ("m_cond_film_kg_s", "$\\dot{m}_{\\mathrm{cond}}$", PAL["green"], "^-"),
    ]:
        row = g["gci_table"][key]
        vals = [row["phi_coarse"], row["phi_med"], row["phi_fine"]]
        r21, p_cons = row["r21"], 2.0
        e21 = abs(row["phi_fine"] - row["phi_med"]) / max(abs(row["phi_fine"]), 1e-18)
        gci_p2 = 1.25 * e21 / (r21 ** p_cons - 1.0) * 100.0
        phi_ext = (r21 ** p_cons * row["phi_fine"] - row["phi_med"]) / (r21 ** p_cons - 1.0)
        ref = phi_ext if abs(phi_ext) > 1e-15 else row["phi_fine"]
        ax.plot(h_eff, [v / ref for v in vals], mk, color=col, label=f"{lbl} ({gci_p2:.2f}%)")
    ax.axhline(1.0, color="#333333", ls="--", lw=0.9, label="Richardson")
    ax.set_xlabel("Grid spacing $h \\propto N^{-1/3}$")
    ax.set_ylabel("Normalized QoI ($\\phi / \\phi_{\\mathrm{ext}}$)")
    ax.set_xticks([0.014, 0.016, 0.018, 0.020])
    ax.set_title("(a) Grid convergence (GCI)", loc="left")
    ax.legend(fontsize=6.3, loc="upper left")
    ax.grid(True)

    # (b) Time-step independence
    ax = axes[1]
    dt_tags = list(g["dt_sensitivity"].keys())
    dt_lbls = {"dt_5ms": "5 ms", "dt_2ms": "2 ms", "dt_1ms": "1 ms"}
    m_vals = [g["dt_sensitivity"][k]["m_cond_film_kg_s"] * 1e6 for k in dt_tags]
    bars = ax.bar([dt_lbls.get(k, k) for k in dt_tags], m_vals,
                  color=[PAL["sky"], PAL["blue"], PAL["green"]][:len(dt_tags)], width=0.52)
    for b, v in zip(bars, m_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_ylim(0, max(m_vals) * 1.18)
    ax.set_xlabel("Time step $\\Delta t$")
    ax.set_ylabel("$\\dot{m}_{\\mathrm{cond}}$ [mg/s]")
    ax.set_title("(b) Time-step check", loc="left")
    ax.grid(True, axis="y")

    # (c) Contact-angle & diffusivity sensitivity
    ax = axes[2]
    s_tags = list(g["physics_sensitivity"].keys())
    s_lbls = {
        "baseline_30deg_fuller": "Base\n30°",
        "theta_15deg": "$\\theta_c$\n15°",
        "theta_90deg": "$\\theta_c$\n90°",
        "diff_marrero_mason": "M–M\n$D$",
    }
    s_vals = [g["physics_sensitivity"][k]["m_cond_film_kg_s"] * 1e6 for k in s_tags]
    bars_c = ax.bar(range(len(s_tags)), s_vals, color=PAL["orange"], width=0.55)
    for b, v in zip(bars_c, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_ylim(0, max(s_vals) * 1.18)
    ax.set_xticks(range(len(s_tags)))
    ax.set_xticklabels([s_lbls.get(t, t) for t in s_tags], fontsize=6.8)
    ax.set_xlabel("Model perturbation")
    ax.set_ylabel("$\\dot{m}_{\\mathrm{cond}}$ [mg/s]")
    ax.set_title("(c) Physics sensitivity", loc="left")
    ax.grid(True, axis="y")

    save_v2(fig, "Fig05_verification_gci")


# ---------------------------------------------------------------------------
# Figure 6: Experimental Validation Parity (ASME V&V 20)
# ---------------------------------------------------------------------------
def fig06_validation_parity():
    v = json.loads((REPO / "validation/results/validation_summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), constrained_layout=True)

    re_d = [r["Re_Dc"] for r in v["plain4_dry"]]
    re_pw = [r["Re_Dc"] for r in v.get("plain4_wet", [])]
    re_l = [r["Re_Dc"] for r in v.get("louver3_wet", [])]

    # (a) Colburn j
    ax = axes[0]
    ax.plot(re_d, [r["j"]["S"] for r in v["plain4_dry"]], "o-", color=PAL["blue"], label="CFD Dry Plain (4-row)")
    ax.errorbar(re_d, [r["j"]["D"] for r in v["plain4_dry"]],
                yerr=[0.10 * r["j"]["D"] for r in v["plain4_dry"]],
                fmt="s--", color=PAL["gray"], capsize=2.5, elinewidth=0.9, label="Wang et al. (2000c) ±10%")
    if re_pw:
        ax.plot(re_pw, [r["j_s"] for r in v["plain4_wet"]], "p:", color=PAL["green"], ms=4.8, label="CFD Wet Plain (4-row)")
    if re_l:
        ax.plot(re_l, [r["j_vs_wang2000b"]["S"] for r in v["louver3_wet"]], "^-", color=PAL["vermilion"], label="CFD Wet Louvered (3-row)")
        ax.errorbar(re_l, [r["j_vs_wang2000b"]["D"] for r in v["louver3_wet"]],
                    yerr=[0.123 * r["j_vs_wang2000b"]["D"] for r in v["louver3_wet"]],
                    fmt="D--", color=PAL["orange"], capsize=2.5, elinewidth=0.9, label="Wang et al. (2000b) ±12.3%")
    ax.set_xlabel("$Re_{D_c}$")
    ax.set_ylabel("Colburn factor $j$")
    ax.set_title("(a) Heat-transfer validation ($j$)", loc="left")
    ax.legend(fontsize=6.3, loc="upper right")
    ax.grid(True)

    # (b) Fanning f
    ax = axes[1]
    ax.plot(re_d, [r["f"]["S"] for r in v["plain4_dry"]], "o-", color=PAL["blue"], label="CFD Dry Plain (4-row)")
    ax.errorbar(re_d, [r["f"]["D"] for r in v["plain4_dry"]],
                yerr=[0.10 * r["f"]["D"] for r in v["plain4_dry"]],
                fmt="s--", color=PAL["gray"], capsize=2.5, elinewidth=0.9, label="Wang et al. (2000c) ±10%")
    if re_pw:
        ax.plot(re_pw, [r["f"] for r in v["plain4_wet"]], "p:", color=PAL["green"], ms=4.8, label="CFD Wet Plain (4-row)")
    if re_l:
        ax.plot(re_l, [r["f_vs_ma2007"]["S"] for r in v["louver3_wet"]], "^-", color=PAL["vermilion"], label="CFD Wet Louvered (3-row)")
        ax.errorbar(re_l, [r["f_vs_ma2007"]["D"] for r in v["louver3_wet"]],
                    yerr=[0.104 * r["f_vs_ma2007"]["D"] for r in v["louver3_wet"]],
                    fmt="D--", color=PAL["orange"], capsize=2.5, elinewidth=0.9, label="Ma et al. (2007) ±10.4%")
    ax.set_xlabel("$Re_{D_c}$")
    ax.set_ylabel("Fanning friction factor $f$")
    ax.set_title("(b) Pressure-drop validation ($f$)", loc="left")
    ax.legend(fontsize=6.3, loc="upper right")
    ax.grid(True)

    save_v2(fig, "Fig06_validation_parity")


# ---------------------------------------------------------------------------
# Figure 7: 3-Column (Plain | Herringbone Wavy | Louvered) x 4-Row Thermofluidic Matrix
# ---------------------------------------------------------------------------
def fig07_ansys_thermofluidic_fields():
    cmap = load_ansys_cmap()
    # Compute locked pixel crop box tightly around the 6-row active core + short inlet/outlet buffer
    # using Fig07d_Shear_Plain (which spans exact core x in [0, 156] mm) so all 12 panels share identical x-alignment!
    ref_core = np.asarray(Image.open(RAW_PUB / "Fig07d_Shear_Plain.png").convert("RGB")).copy()
    Hc, Wc = ref_core.shape[:2]
    ref_core[0:int(0.16 * Hc), int(0.80 * Wc):Wc] = 255
    # Active colored core pixels (high saturation) vs light wireframe extensions
    sat = ref_core.max(axis=2) - ref_core.min(axis=2)
    ys_c, xs_c = np.where(sat > 25)
    pad_x = int(0.12 * (xs_c.max() - xs_c.min()))  # show short clean inlet & wake buffer on both sides
    pad_y = 8
    locked_bbox = (
        max(0, int(ys_c.min()) - pad_y),
        min(Hc, int(ys_c.max()) + pad_y),
        max(0, int(xs_c.min()) - pad_x),
        min(Wc, int(xs_c.max()) + pad_x),
    )

    col_specs = [
        ("Plain", "Plain Plate Fin ($F_p=2.5$ mm)"),
        ("Wavy", "Herringbone Wavy Fin ($A_w=0.65$ mm)"),
        ("Louvered", "Louvered Fin ($\\theta_l=25^\\circ$)"),
    ]
    row_specs = [
        ("Fig07a_Vel", "(a) Velocity Magnitude & Surface Streamlines", 0.0, 12.0, [0, 3, 6, 9, 12], "Velocity [m/s]"),
        ("Fig07b_Temp", "(b) Static Temperature", 315.0, 375.0, [315, 330, 345, 360, 375], "Temp. [K]"),
        ("Fig07c_H2O", "(c) Water-Vapor Mass Fraction", 0.021, 0.025, [0.021, 0.022, 0.023, 0.024, 0.025], "$Y_{\\mathrm{H_2O}}$ [kg/kg]"),
        ("Fig07d_Shear", "(d) 3-D CHT Wall Shear Stress", 0.0, 3.5, [0.0, 0.9, 1.8, 2.6, 3.5], "Wall shear [Pa]"),
    ]

    fig = plt.figure(figsize=(7.3, 4.55), constrained_layout=True)
    gs = fig.add_gridspec(4, 4, width_ratios=[10, 10, 10, 1.05], hspace=0.26, wspace=0.04)

    for r_idx, (prefix, r_lbl, vmin, vmax, ticks, clbl) in enumerate(row_specs):
        for c_idx, (g_tag, g_title) in enumerate(col_specs):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            fname = f"{prefix}_{g_tag}_Stream.png" if (r_idx == 0 and (RAW_PUB / f"{prefix}_{g_tag}_Stream.png").exists()) else f"{prefix}_{g_tag}.png"
            img = crop_ansys(fname, strip_corner_logo=True, bbox=locked_bbox)
            save_individual_panel_1000dpi(img, f"{prefix}_{g_tag}", width_in=3.4)
            ax.imshow(img, aspect="auto")
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(g_title, fontsize=7.6, fontweight="bold", pad=11)
            if c_idx == 0:
                ax.text(0.0, 1.04, r_lbl, transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=7.3, fontweight="bold", color="#111111")

        cax = fig.add_subplot(gs[r_idx, 3])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="vertical")
        cb.set_ticks(ticks)
        cb.ax.tick_params(labelsize=6.1, length=2.0, width=0.55)
        cb.set_label(clbl, fontsize=6.4, labelpad=2.5)
        cb.outline.set_linewidth(0.55)

    # Clean orthographic right-handed (x, y, z) triad placed safely in open bottom-left margin (Flow (+x) removed)
    add_rgb_triad_inset(fig, fx=0.045, fy=-0.035, size_in=0.44, ortho_xy=True)
    save_v2(fig, "Fig07_ansys_thermofluidic_fields")


# ---------------------------------------------------------------------------
# Figure 8: Native ANSYS 2025 R2 3-D Oblique Wall-Film Comparison (Visible z-Depth on All 5 Panels!)
# ---------------------------------------------------------------------------
def fig08_ansys_wallfilm_comparison():
    cmap = load_ansys_cmap()
    panels = [
        ("Fig08a_Film_Plain_3D.png", "Fig08a_Film_Plain_3D", "(a) Plain Plate Fin — 4 bar(a), 4.5 m/s ($h_{\\max}=1.71\\,\\mu$m)", 0.0, 1.6, [0.0, 0.4, 0.8, 1.2, 1.6]),
        ("Fig08b_Film_Wavy_3D.png", "Fig08b_Film_Wavy_3D", "(b) Herringbone Wavy Fin — 4 bar(a), 4.5 m/s ($h_{\\max}=1.85\\,\\mu$m)", 0.0, 1.6, [0.0, 0.4, 0.8, 1.2, 1.6]),
        ("Fig08c_Film_Louvered_3D.png", "Fig08c_Film_Louvered_3D", "(c) Louvered Fin — 4 bar(a), 4.5 m/s ($h_{\\max}=1.92\\,\\mu$m)", 0.0, 1.6, [0.0, 0.4, 0.8, 1.2, 1.6]),
        ("Fig08d_Film_Extreme_3D.png", "Fig08d_Film_Extreme_3D", "(d) Extreme Tropical Plain — 5 bar(a), 6.0 m/s ($h_{\\max}=5.07\\,\\mu$m)", 0.0, 4.5, [0.0, 1.5, 3.0, 4.5]),
        ("Fig08e_Film_3Pitch_3D.png", "Fig08e_Film_3Pitch_3D", "(e) Three-Pitch Spanwise Plain — 4 bar(a), 4.5 m/s ($H_z=7.5$ mm, 488,375 cells)", 0.0, 1.6, [0.0, 0.4, 0.8, 1.2, 1.6]),
    ]
    fig = plt.figure(figsize=(7.2, 6.45), constrained_layout=True)
    gs = fig.add_gridspec(5, 2, width_ratios=[22, 1], height_ratios=[1.0, 1.0, 1.0, 1.0, 1.22], hspace=0.28, wspace=0.04)

    for i, (fname, pname, ttl, vmin, vmax, ticks) in enumerate(panels):
        ax = fig.add_subplot(gs[i, 0])
        img = crop_ansys(fname, pad=6, strip_corner_logo=True)
        save_individual_panel_1000dpi(img, pname, width_in=6.8)
        ax.imshow(img, aspect="auto")
        ax.axis("off")
        ax.set_title(ttl, loc="left", fontsize=8.0, pad=3)

        cax = fig.add_subplot(gs[i, 1])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="vertical")
        cb.set_ticks(ticks)
        cb.ax.tick_params(labelsize=6.6, length=2.2, width=0.6)
        cb.set_label("$h_{\\mathrm{film}}$ [$\\mu$m]", fontsize=6.9, labelpad=3)
        cb.outline.set_linewidth(0.6)

    # Exact camera-aligned 3-D RGB triad placed cleanly in open lower-right area of panel (e) (Flow (+x) removed)
    add_rgb_triad_inset(fig, fx=0.84, fy=0.055, size_in=0.50, euler_deg=(44.0, -26.0, 4.0))
    save_v2(fig, "Fig08_ansys_wallfilm_comparison")


# ---------------------------------------------------------------------------
# Figure 9: Matched 3-Geometry Fin-Surface Tw Comparison (from CFD-Post CSVs) + Film + Row Shares
# ---------------------------------------------------------------------------
def _wavy_z_center_mm(x_mm: np.ndarray) -> np.ndarray:
    """Exact CAD herringbone wavy fin centerline z(x) matching 03_geometry/generate_cac_geometry.py lines 55-58."""
    u = np.clip(x_mm, 0.0, 156.0) / 13.0
    idx = np.clip(np.floor(u).astype(int), 0, 11)
    frac = u - idx
    def vdz(s):
        return np.where((s == 0) | (s == 12), 0.0, np.where((s % 2) == 1, 0.325, -0.325))
    return 1.25 + vdz(idx) + frac * (vdz(idx + 1) - vdz(idx))


def _load_single_fin_face_csv(geom_label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CFD-Post exported fin-surface CSV and isolate the clean lower (-z) fin face."""
    df = pd.read_csv(REPO / f"08_postprocessing/fin_surface_Tw_{geom_label}.csv")
    x = df["x_mm"].to_numpy()
    y = df["y_mm"].to_numpy()
    z = df["z_mm"].to_numpy()
    tw = df["Tw_degC"].to_numpy()
    hf = df["h_film_um"].to_numpy()
    if geom_label == "Plain":
        m = np.abs(z - 1.15) < 0.03
    elif geom_label == "Wavy":
        zc = _wavy_z_center_mm(x)
        m = (z < zc - 0.02) & (z > zc - 0.16)
    else:
        # Louvered: lower fin face + lower surface of louver tabs (deduplicate overlapping (x,y) by taking lower-z surface)
        m = (z <= 1.21) & (z >= 0.78)
    xf, yf, twf, hff = x[m], y[m], tw[m], hf[m]
    # Remove any duplicate (x, y) coordinates within 0.02 mm so Triangulation is strictly clean
    keys = np.round(xf * 50).astype(np.int64) * 100000 + np.round(yf * 50).astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    return xf[uniq_idx], yf[uniq_idx], twf[uniq_idx], hff[uniq_idx]


def fig09_fin_isotherm_rowwise():
    rw = json.loads((REPO / "08_postprocessing/rowwise_condensation_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.2, 6.85), constrained_layout=True)
    gs = fig.add_gridspec(5, 2, width_ratios=[22, 1], height_ratios=[1.0, 1.0, 1.0, 1.0, 1.25], hspace=0.28, wspace=0.03)

    def draw_fin_contour(ax, xf, yf, vf, cmap, vmin, vmax, ttl, tdp=None, xlabel=False):
        tri = mtri.Triangulation(xf, yf)
        cx_t, cy_t = xf[tri.triangles].mean(axis=1), yf[tri.triangles].mean(axis=1)
        tm = np.zeros(len(cx_t), dtype=bool)
        for r in range(6):
            tx, ty = (r + 0.5) * 26.0, (0.0 if r % 2 == 0 else 15.0)
            tm |= ((cx_t - tx) ** 2 + (cy_t - ty) ** 2) < (5.95 ** 2)
        tri.set_mask(tm)
        cf = ax.tricontourf(tri, np.clip(vf, vmin, vmax), levels=np.linspace(vmin, vmax, 36), cmap=cmap, extend="both")
        if tdp is not None:
            cs = ax.tricontour(tri, vf, levels=[tdp], colors="#111111", linestyles="--", linewidths=1.25)
            # Clean manual positions safely inside interior (zero edge clipping)
            try:
                ax.clabel(cs, fmt={tdp: f"$T_{{\\mathrm{{dp}}}}={tdp:.1f}$ °C"}, fontsize=6.1,
                          inline=True, manual=[(65.0, 8.2), (124.0, 8.8)])
            except Exception:
                ax.clabel(cs, fmt={tdp: f"$T_{{\\mathrm{{dp}}}}={tdp:.1f}$ °C"}, fontsize=6.1, inline=True)
        for r in range(6):
            cx, cy = (r + 0.5) * 26.0, (0.0 if r % 2 == 0 else 15.0)
            t1, t2 = (0, 180) if cy == 0.0 else (180, 360)
            ax.add_patch(patches.Wedge((cx, cy), 6.0, t1, t2, facecolor="#FFFFFF", edgecolor="#222222", lw=0.75, zorder=5))
            ax.text(cx, 2.3 if cy == 0.0 else 12.7, f"R{r+1}", ha="center", va="center", fontsize=6.3, fontweight="bold", zorder=6)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        ax.set_xlim(0, 156)
        ax.set_ylim(0, 15)
        ax.set_yticks([0, 5, 10, 15])
        ax.set_ylabel("$y$ [mm]", fontsize=7.5)
        if xlabel:
            ax.set_xlabel("Streamwise coordinate $x$ [mm]", fontsize=7.6)
        else:
            ax.set_xticklabels([])
        ax.set_title(ttl, loc="left", fontsize=7.9, pad=3)
        return cf

    # Rows 0-2: Matched 3-geometry fin-surface Tw comparison (42 - 72 C, shared colorbar)
    tw_cf = None
    plain_data = None
    for idx, (g_lbl, ttl) in enumerate([
        ("Plain", "(a1) Plain Plate Fin — Wall Temperature $T_w(x,y)$ with $T_{\\mathrm{dp}} = 55.1$ °C Isotherm"),
        ("Wavy", "(a2) Herringbone Wavy Fin — Wall Temperature $T_w(x,y)$ ($A_w = 0.65$ mm)"),
        ("Louvered", "(a3) Louvered Fin — Wall Temperature $T_w(x,y)$ ($\\theta_l = 25^\\circ, L_p = 2.2$ mm)"),
    ]):
        xf, yf, twf, hff = _load_single_fin_face_csv(g_lbl)
        if g_lbl == "Plain":
            plain_data = (xf, yf, hff)
        ax = fig.add_subplot(gs[idx, 0])
        tw_cf = draw_fin_contour(ax, xf, yf, twf, "coolwarm", 42.0, 72.0, ttl, tdp=55.1, xlabel=False)

    # Shared colorbar spanning all three Tw panels (a1-a3)
    cax_tw = fig.add_subplot(gs[0:3, 1])
    cb_tw = fig.colorbar(tw_cf, cax=cax_tw)
    cb_tw.set_ticks([42, 48, 54, 60, 66, 72])
    cb_tw.set_label("Fin wall temp. $T_w$ [°C]", fontsize=7.5)
    cb_tw.ax.tick_params(labelsize=6.8)
    cb_tw.outline.set_linewidth(0.6)

    # Row 3: Baseline Plain Eulerian wall-film thickness h_film(x,y)
    ax_b = fig.add_subplot(gs[3, 0])
    xf_p, yf_p, hff_p = plain_data
    cf_h = draw_fin_contour(
        ax_b, xf_p, yf_p, hff_p, "YlGnBu", 0.0, 1.5,
        "(b) Baseline Plain Eulerian Wall-Film Thickness $h_{\\mathrm{film}}(x,y)$ at $t = 0.30$ s (Rows 4–6 = 65.9%)",
        tdp=None, xlabel=True,
    )
    cax_h = fig.add_subplot(gs[3, 1])
    cb_h = fig.colorbar(cf_h, cax=cax_h)
    cb_h.set_ticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
    cb_h.set_label("$h_{\\mathrm{film}}$ [$\\mu$m]", fontsize=7.4)
    cb_h.ax.tick_params(labelsize=6.8)
    cb_h.outline.set_linewidth(0.6)

    # Row 4: Multi-regime row-by-row condensation distribution
    ax3 = fig.add_subplot(gs[4, 0])
    row_x = np.arange(1, 7)
    w = 0.20
    for i, (cid, lbl, col) in enumerate([
        ("T2_02", "Nominal (4 bar, 4.5 m/s; R4–6: 65.9%)", PAL["blue"]),
        ("T2_04", "High-velocity (4 bar, 8.0 m/s; R4–6: 68.2%)", PAL["sky"]),
        ("T2_13", "Extreme tropical (5 bar, 6.0 m/s; R4–6: 61.7%)", PAL["vermilion"]),
        ("T2_14", "Tight pitch ($F_p=2.0$ mm, 6.0 m/s; R4–6: 73.6%)", PAL["green"]),
    ]):
        ax3.bar(row_x + (i - 1.5) * w, [r["cond_share_pct"] for r in rw[cid]["rows"]], width=w, color=col, label=lbl)
    ax3.set_xticks(row_x)
    ax3.set_xticklabels([f"Row {r}" for r in row_x])
    ax3.set_ylim(0, 38)
    ax3.set_yticks([0, 10, 20, 30])
    ax3.set_xlabel("Tube row index (Row 1 = air inlet, Row 6 = LT coolant inlet)", fontsize=7.6)
    ax3.set_ylabel("Share of $\\dot{m}_{\\mathrm{cond}}$ [%]", fontsize=7.5)
    ax3.set_title("(c) Row-by-row condensation distribution across operating regimes", loc="left", fontsize=7.9, pad=3)
    ax3.legend(fontsize=6.2, ncol=2, loc="upper left")
    ax3.grid(True, axis="y")

    save_v2(fig, "Fig09_fin_isotherm_rowwise")

    # Also save standalone 3-panel Fig09a matched Tw comparison at 1000 DPI in panels/
    fig_s = plt.figure(figsize=(7.2, 4.1), constrained_layout=True)
    gs_s = fig_s.add_gridspec(3, 2, width_ratios=[22, 1], hspace=0.22, wspace=0.03)
    cf_s = None
    for idx, (g_lbl, ttl) in enumerate([
        ("Plain", "(a) Plain Plate Fin ($F_p=2.5$ mm)"),
        ("Wavy", "(b) Herringbone Wavy Fin ($A_w=0.65$ mm)"),
        ("Louvered", "(c) Louvered Fin ($\\theta_l=25^\\circ, L_p=2.2$ mm)"),
    ]):
        xf, yf, twf, _ = _load_single_fin_face_csv(g_lbl)
        ax_s = fig_s.add_subplot(gs_s[idx, 0])
        cf_s = draw_fin_contour(ax_s, xf, yf, twf, "coolwarm", 42.0, 72.0, ttl, tdp=55.1, xlabel=(idx == 2))
    cax_s = fig_s.add_subplot(gs_s[:, 1])
    cb_s = fig_s.colorbar(cf_s, cax=cax_s)
    cb_s.set_ticks([42, 48, 54, 60, 66, 72])
    cb_s.set_label("Fin wall temp. $T_w$ [°C]", fontsize=7.5)
    fig_s.savefig(PANELS_DIR / "Fig09a_Tw_AllThreeGeometries.png", dpi=1000, bbox_inches="tight", facecolor="white")
    plt.close(fig_s)


# ---------------------------------------------------------------------------
# Figure 10: Row-Wise Thermal Load, Condensation Share & Boost Amplification
# ---------------------------------------------------------------------------
def fig10_rowwise_boost_cond():
    df = pd.read_csv(REPO / "07_doe/doe_tier1_results.csv")
    rw = json.loads((REPO / "08_postprocessing/rowwise_condensation_summary.json").read_text(encoding="utf-8"))
    df["cond_g_per_kg"] = (df["m_cond_film_kg_s"] / df["m_air_in_kg_s"].clip(lower=1e-12)) * 1000.0
    sub_a = df[df["block"] == "A_boost_sweep"].sort_values("p_boost_bar").copy()
    sub_a["xi_film"] = 1.0 + (sub_a["m_cond_film_kg_s"] * 2.40e6) / sub_a["Q_air_sensible_W"].clip(lower=1e-6)

    # Generous wspace so adjacent twin-y labels NEVER collide
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.65), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.05, wspace=0.08)

    rows = np.arange(1, 7)
    for (_, r), col in zip(sub_a.iterrows(), [PAL["sky"], PAL["green"], PAL["orange"], PAL["vermilion"]]):
        axes[0].plot(rows, [r.get(f"Q_row_{i}_W", 0.0) for i in range(1, 7)], "o-", color=col,
                     ms=3.5, label=f"{r['p_boost_bar']:.0f} bar(a)")
    axes[0].set_xticks(rows)
    axes[0].set_ylim(1.0, 6.25)
    axes[0].set_xlabel("Tube row index")
    axes[0].set_ylabel("Row heat load $Q_r$ [W]")
    axes[0].set_title("(a) Row thermal load", loc="left")
    axes[0].legend(fontsize=6.0, loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.4, borderpad=0.25)
    axes[0].grid(True)

    rr = rw["T2_02"]["rows"]
    r_idx = [x["row"] for x in rr]
    b1 = axes[1].bar(r_idx, [x["cond_share_pct"] for x in rr], width=0.55, color=PAL["blue"], alpha=0.88, label="Cond. share")
    ax_m2 = axes[1].twinx()
    ax_m2.spines["top"].set_visible(False)
    ax_m2.spines["right"].set_visible(True)
    l_w, = ax_m2.plot(r_idx, [x["wetted_area_pct"] for x in rr], "s-", color=PAL["teal"], ms=3.8, lw=1.5, label="Wetted area")
    axes[1].set_xticks(r_idx)
    axes[1].set_xlabel("Tube row index")
    axes[1].set_ylabel("Share of $\\dot{m}_{\\mathrm{cond}}$ [%]", color=PAL["blue"])
    ax_m2.set_ylabel("Wetted area [%]", color=PAL["teal"])
    axes[1].tick_params(axis="y", colors=PAL["blue"])
    ax_m2.tick_params(axis="y", colors=PAL["teal"])
    axes[1].set_ylim(0, 34)
    ax_m2.set_ylim(0, 108)
    axes[1].set_title("(b) Row wetting & share", loc="left")
    axes[1].legend(handles=[b1, l_w], loc="upper left", fontsize=6.3)
    axes[1].grid(True, axis="y")

    l1, = axes[2].plot(sub_a["p_boost_bar"], sub_a["cond_g_per_kg"], "o-", color=PAL["vermilion"], ms=3.8, label="Cond. [g/kg]")
    ax_r = axes[2].twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    l2, = ax_r.plot(sub_a["p_boost_bar"], sub_a["xi_film"], "s--", color=PAL["navy"], ms=3.6, label="$\\xi_{\\mathrm{film}}$")
    axes[2].set_xticks([2, 3, 4, 5])
    axes[2].set_xlabel("Boost $p_{\\mathrm{boost}}$ [bar(a)]")
    axes[2].set_ylabel("Specific cond. [g/kg]", color=PAL["vermilion"])
    ax_r.set_ylabel("Moisture factor $\\xi_{\\mathrm{film}}$", color=PAL["navy"])
    axes[2].tick_params(axis="y", colors=PAL["vermilion"])
    ax_r.tick_params(axis="y", colors=PAL["navy"])
    axes[2].set_title("(c) Boost amplification", loc="left")
    axes[2].legend(handles=[l1, l2], loc="lower right", fontsize=6.3)
    axes[2].grid(True)

    save_v2(fig, "Fig10_rowwise_boost_cond")


# ---------------------------------------------------------------------------
# Figure 11: Short-Horizon Fin-Geometry Comparison (Single Shared Legend)
# ---------------------------------------------------------------------------
def fig11_fin_tradeoff_screening():
    df = pd.read_csv(REPO / "07_doe/doe_tier1_results.csv")
    fin_vel = df[(df["p_boost_bar"] == 4.0) & (df["Nr"] == 6) & (df["Fp_mm"] == 2.5) &
                 (df["T_amb_C"] == 32.0) & (df["T_cw_in_C"] == 33.0)]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), constrained_layout=True)
    handles, labels = [], []
    for ft, lbl, col, mk in [
        ("plain", "Plain plate fin", PAL["blue"], "o-"),
        ("wavy", "Herringbone wavy fin", PAL["orange"], "s-"),
        ("louvered", "Louvered fin", PAL["vermilion"], "^-"),
    ]:
        sf = fin_vel[fin_vel["fin_type"] == ft].sort_values("V_face_m_s")
        h, = axes[0].plot(sf["V_face_m_s"], sf["Q_air_total_W"], mk, color=col, label=lbl)
        axes[1].plot(sf["V_face_m_s"], sf["dp_Pa"], mk, color=col)
        axes[2].plot(sf["V_face_m_s"], sf["film_strip_weber_max"] * 1e8, mk, color=col)
        handles.append(h)
        labels.append(lbl)

    axes[0].set_xlabel("$V_{\\mathrm{face}}$ [m/s]")
    axes[0].set_ylabel("Total heat rate $Q_{\\mathrm{tot}}$ [W]")
    axes[0].set_title("(a) Heat transfer", loc="left")
    axes[1].set_xlabel("$V_{\\mathrm{face}}$ [m/s]")
    axes[1].set_ylabel("Core pressure drop $\\Delta P$ [Pa]")
    axes[1].set_title("(b) Pressure drop penalty", loc="left")
    axes[2].set_xlabel("$V_{\\mathrm{face}}$ [m/s]")
    axes[2].set_ylabel("$\\mathrm{We}_{\\mathrm{strip}} \\times 10^8$")
    axes[2].set_title("(c) Stripping propensity", loc="left")
    for a in axes:
        a.set_xticks([2, 4, 6, 8])
        a.grid(True)

    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=7.2, frameon=True)
    save_v2(fig, "Fig11_fin_tradeoff_screening")


# ---------------------------------------------------------------------------
# Figure 12: Extended Transient Wall Film & Stress Cases (t = 0.30 s)
# ---------------------------------------------------------------------------
def fig12_transient_inception():
    df2 = pd.read_csv(REPO / "07_doe/doe_tier2_results.csv")
    df2["h_max_um"] = df2["film_thickness_max_m"] * 1e6

    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.75), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.04, wspace=0.07)

    sub_fv = df2[df2["block"] == "fin_vel_carryover"]
    handles, labels = [], []
    for ft, lbl, col, mk in [
        ("plain", "Plain", PAL["blue"], "o-"),
        ("wavy", "Wavy", PAL["orange"], "s-"),
        ("louvered", "Louvered", PAL["vermilion"], "^-"),
    ]:
        sf = sub_fv[sub_fv["fin_type"] == ft].sort_values("V_face_m_s")
        h, = axes[0].plot(sf["V_face_m_s"], sf["h_max_um"], mk, color=col, label=lbl)
        axes[1].plot(sf["V_face_m_s"], sf["film_strip_weber_max"] * 1e6, mk, color=col)
        handles.append(h)
        labels.append(lbl)

    axes[0].set_xlabel("$V_{\\mathrm{face}}$ [m/s]")
    axes[0].set_ylabel("Peak film $h_{\\max}$ [$\\mu$m]")
    axes[0].set_title("(a) Film thickness ($t=0.30$ s)", loc="left")
    axes[0].legend(handles, labels, fontsize=6.5, loc="upper left")
    axes[0].grid(True)

    axes[1].set_xlabel("$V_{\\mathrm{face}}$ [m/s]")
    axes[1].set_ylabel("$\\mathrm{We}_{\\mathrm{strip}} \\times 10^6$")
    axes[1].set_title("(b) Stripping Weber no.", loc="left")
    axes[1].grid(True)

    stress_ids = ["T2_02", "T2_13", "T2_14", "T2_15", "T2_16"]
    stress_lbls = {
        "T2_02": "Nom.\n4.5",
        "T2_13": "Extr.\n5 bar",
        "T2_14": "Tight\n$F_p$=2",
        "T2_15": "3-Pitch\n4.5",
        "T2_16": "3-Pitch\n7.5",
    }
    sdf = df2[df2["case_id"].isin(stress_ids)].copy()
    sdf["order"] = sdf["case_id"].map({cid: i for i, cid in enumerate(stress_ids)})
    sdf = sdf.sort_values("order")
    x = np.arange(len(sdf))
    w = 0.36
    b1 = axes[2].bar(x - w / 2, sdf["h_max_um"], width=w, color=PAL["blue"], label="$h_{\\max}$ [$\\mu$m]")
    ax_c2 = axes[2].twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(True)
    b2 = ax_c2.bar(x + w / 2, sdf["film_strip_weber_max"] * 1e6, width=w, color=PAL["vermilion"], alpha=0.88,
                   label="$\\mathrm{We}_{\\mathrm{strip}} \\times 10^6$")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([stress_lbls[c] for c in sdf["case_id"]], fontsize=6.3)
    axes[2].set_ylim(0, 9.2)
    ax_c2.set_ylim(0, 8.2)
    axes[2].set_ylabel("$h_{\\max}$ [$\\mu$m]", color=PAL["blue"])
    ax_c2.set_ylabel("$\\mathrm{We}_{\\mathrm{strip}} \\times 10^6$", color=PAL["vermilion"])
    axes[2].tick_params(axis="y", colors=PAL["blue"])
    ax_c2.tick_params(axis="y", colors=PAL["vermilion"])
    axes[2].set_title("(c) Stress & 3-pitch cases", loc="left")
    axes[2].legend(handles=[b1, b2], loc="upper left", fontsize=6.3)
    axes[2].grid(True, axis="y")

    save_v2(fig, "Fig12_transient_inception")


# ---------------------------------------------------------------------------
# Figure 13: Offshore Bonny P95 Risk & Pressure-Corrected Operating Rule
# ---------------------------------------------------------------------------
def fig13_bonny_risk_rule():
    risk = pd.read_csv(REPO / "09_design_rules/era5_bonny_cac_risk_table.csv")
    s = json.loads((REPO / "02_case_definition/era5_bonny_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), constrained_layout=True)

    # (a) P95 condensation with 95% CI
    ax = axes[0]
    loads = sorted(risk["load_pct_MCR"].unique())
    x = np.arange(len(loads))
    w = 0.25
    for i, (ft, lbl, col) in enumerate([
        ("plain", "Plain", PAL["blue"]),
        ("wavy", "Wavy", PAL["orange"]),
        ("louvered", "Louvered", PAL["vermilion"]),
    ]):
        sf = risk[risk["fin_type"] == ft].sort_values("load_pct_MCR")
        y = sf["cond_p95_g_per_kg"].to_numpy()
        yerr_lo = np.maximum(0.0, y - sf["cond_p95_ci_lo"].to_numpy())
        yerr_hi = np.maximum(0.0, sf["cond_p95_ci_hi"].to_numpy() - y)
        ax.bar(x + (i - 1) * w, y, width=w, color=col, yerr=[yerr_lo, yerr_hi],
               capsize=2.5, error_kw={"elinewidth": 0.9}, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}% MCR\n({p} bar)" for l, p in zip(loads, [3, 4, 5])])
    ax.set_ylim(0, 2.50)
    ax.set_ylabel("P95 specific cond. [g/kg air]")
    ax.set_title("(a) Offshore Bonny P95 risk (95% CI)", loc="left")
    ax.legend(fontsize=6.8, loc="upper right")
    ax.grid(True, axis="y")

    # (b) Pressure-corrected dew-point margin rule (direct band annotations -> compact 4-item legend!)
    ax2 = axes[1]
    p_vals = np.array([2.0, 3.0, 4.0, 5.0])
    tdp_p50 = np.array([s["percentiles"][f"T_dp_{int(p)}bar_C"]["p50"] for p in p_vals])
    tdp_p95 = np.array([s["percentiles"][f"T_dp_{int(p)}bar_C"]["p95"] for p in p_vals])
    tdp_max = np.array([s["percentiles"][f"T_dp_{int(p)}bar_C"]["max"] for p in p_vals])
    safe_rule = tdp_p95 + 3.0

    ax2.fill_between(p_vals, 30.0, tdp_p50, color=PAL["vermilion"], alpha=0.14)
    ax2.fill_between(p_vals, tdp_p50, safe_rule, color=PAL["orange"], alpha=0.18)
    ax2.fill_between(p_vals, safe_rule, 63.0, color=PAL["green"], alpha=0.14)

    ax2.plot(p_vals, safe_rule, "-", lw=1.9, color=PAL["green"], label="Rule: $T_{\\mathrm{dp,P95}} + 3$ K")
    ax2.plot(p_vals, tdp_max, "^:", color=PAL["gray"], ms=3.8, label="Bonny Max $T_{\\mathrm{dp}}$")
    ax2.plot(p_vals, tdp_p95, "s-", color=PAL["vermilion"], ms=3.8, label="Bonny P95 $T_{\\mathrm{dp}}$")
    ax2.plot(p_vals, tdp_p50, "o--", color=PAL["blue"], ms=3.8, label="Bonny P50 $T_{\\mathrm{dp}}$")

    ax2.axhline(45.0, color="#222222", ls="--", lw=0.85)
    ax2.text(2.04, 45.6, "45 °C set-point", fontsize=6.2, color="#222222")

    # Clean direct labels inside shaded zones (eliminates 3 cluttered legend rows)
    ax2.text(2.85, 58.2, "Bulk dry-receiver zone\n(cold walls remain wet)", fontsize=6.4,
             style="italic", color="#00664B", ha="center", va="center")
    ax2.text(3.05, 33.8, "Chronic bulk\ncondensation", fontsize=6.4,
             style="italic", color="#9C3800", ha="center", va="center")

    ax2.set_xlim(2.0, 5.0)
    ax2.set_xticks([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    ax2.set_ylim(30, 63)
    ax2.set_xlabel("Boost pressure $p_{\\mathrm{boost}}$ [bar(a)]")
    ax2.set_ylabel("Receiver air temp. $T_{\\mathrm{rec}}$ [°C]")
    ax2.set_title("(b) Dew-point margin operating rule", loc="left")
    ax2.legend(fontsize=6.4, loc="lower right", frameon=True)
    ax2.grid(True)

    save_v2(fig, "Fig13_bonny_risk_rule")


if __name__ == "__main__":
    import sys
    funcs = {
        "1": fig01_simulation_workflow,
        "2": fig02_ansys_geometry_bcs,
        "3": fig03_ansys_mesh_prism,
        "4": fig04_era5_bonny_climate,
        "5": fig05_verification_gci,
        "6": fig06_validation_parity,
        "7": fig07_ansys_thermofluidic_fields,
        "8": fig08_ansys_wallfilm_comparison,
        "9": fig09_fin_isotherm_rowwise,
        "10": fig10_rowwise_boost_cond,
        "11": fig11_fin_tradeoff_screening,
        "12": fig12_transient_inception,
        "13": fig13_bonny_risk_rule,
    }
    selected = sys.argv[1:] if len(sys.argv) > 1 else list(funcs.keys())
    for k in selected:
        funcs[k]()
    print("=== SELECTED V2 HOUSE-STYLE FIGURES (SVG + 1000-DPI TIFF + 1000-DPI PNG + PDF) COMPLETE ===")
