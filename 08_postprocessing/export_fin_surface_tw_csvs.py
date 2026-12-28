"""
Export quantitative fin-surface coordinates (x_mm, y_mm, z_mm) and wall temperature Tw_degC
(plus Eulerian wall-film thickness h_film_um and wall_shear_Pa) to separate CSV files
for Plain Plate (Case 2 / T2_02), Herringbone Wavy (Case 4 / T2_06), and Louvered (Case 5 / T2_10).

Reads directly from 08_postprocessing/field_slices.npz (extracted directly from ANSYS Fluent
.cas.h5 / .dat.h5 archives). Selects the lower (-z) coupled fin-wall surface cleanly (excluding
outer-tube cylinder walls and fin end caps) so each (x, y) contour is strictly single-valued.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "08_postprocessing"


def wavy_z_center_mm(x_mm: np.ndarray, Pl_mm: float = 26.0, Aw_mm: float = 0.65, z_mid: float = 1.25) -> np.ndarray:
    """Exact CAD herringbone wavy fin centerline z(x) matching 03_geometry/generate_cac_geometry.py."""
    # Piecewise linear triangle wave with half-period Pl/2 = 13 mm and peak-to-peak Aw = 0.65 mm (+/- 0.325 mm)
    # Vertices at s = 0, 1, 2, ... (every 13 mm): s%2 == 0 -> dz=0; s%4 == 1 -> +Aw/2; s%4 == 3 -> -Aw/2
    u = np.clip(x_mm, 0.0, 156.0) / (Pl_mm / 2.0)  # 0..12
    idx = np.floor(u).astype(int)
    idx = np.clip(idx, 0, 11)
    frac = u - idx

    def vertex_dz(s: np.ndarray) -> np.ndarray:
        rem = s % 4
        return np.where(rem == 1, 0.5 * Aw_mm, np.where(rem == 3, -0.5 * Aw_mm, 0.0))

    dz0 = vertex_dz(idx)
    dz1 = vertex_dz(idx + 1)
    return z_mid + dz0 + frac * (dz1 - dz0)


def main():
    data = np.load(OUT / "field_slices.npz")
    specs = [
        ("T2_02", "Plain", "fin_surface_Tw_Plain.csv"),
        ("T2_06", "Wavy", "fin_surface_Tw_Wavy.csv"),
        ("T2_10", "Louvered", "fin_surface_Tw_Louvered.csv"),
    ]
    for cid, label, csv_name in specs:
        x = data[f"{cid}_x"] * 1e3
        y = data[f"{cid}_y"] * 1e3
        z = data[f"{cid}_z"] * 1e3
        tw = data[f"{cid}_T_C"]
        hf = data[f"{cid}_h_um"]
        sh = data[f"{cid}_shear"]

        # Exclude outer-tube cylinder wall faces (R_tube = 6.0 mm; use 6.08 mm tolerance)
        in_tube = np.zeros(len(x), dtype=bool)
        for r in range(6):
            tx = (r + 0.5) * 26.0
            ty = 0.0 if (r % 2 == 0) else 15.0
            in_tube |= ((x - tx) ** 2 + (y - ty) ** 2) < (6.08 ** 2)

        in_core = (x >= 0.05) & (x <= 155.95) & (y >= 0.0) & (y <= 15.0) & (~in_tube)

        if label == "Plain":
            # Lower plate-fin face at z = 1.15 mm
            mask = in_core & (np.abs(z - 1.15) < 0.04)
        elif label == "Wavy":
            # Lower wavy fin face at z = z_center(x) - 0.10 mm
            zc = wavy_z_center_mm(x)
            mask = in_core & (z < zc - 0.02) & (z > zc - 0.18)
        else:
            # Louvered: lower fin face (base sheet z ~ 1.15 mm + lower face of rotated louver tabs z < 1.25 mm)
            # Also exclude vertical cut-edge side walls by selecting faces with z <= 1.23 mm
            mask = in_core & (z <= 1.23) & (z >= 0.75)

        df = pd.DataFrame({
            "x_mm": np.round(x[mask], 4),
            "y_mm": np.round(y[mask], 4),
            "z_mm": np.round(z[mask], 4),
            "Tw_degC": np.round(tw[mask], 3),
            "h_film_um": np.round(hf[mask], 5),
            "wall_shear_Pa": np.round(sh[mask], 4),
        })
        out_p = OUT / csv_name
        df.to_csv(out_p, index=False)
        print(
            f"[CSV] {csv_name:30s}: {len(df):6,} faces | "
            f"x=[{df.x_mm.min():.2f},{df.x_mm.max():.2f}] y=[{df.y_mm.min():.2f},{df.y_mm.max():.2f}] "
            f"z=[{df.z_mm.min():.3f},{df.z_mm.max():.3f}] mm | "
            f"Tw=[{df.Tw_degC.min():.2f}, {df.Tw_degC.max():.2f}] C | "
            f"Tw<55.1C: {(df.Tw_degC < 55.1).mean()*100:.1f}%"
        )


if __name__ == "__main__":
    main()
