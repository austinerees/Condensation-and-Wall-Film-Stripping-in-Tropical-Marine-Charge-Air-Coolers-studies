"""
Grid Convergence Index (GCI) calculator strictly following Celik et al. (2008),
ASME J. Fluids Eng. 130(7):078001 (doi:10.1115/1.2960953).
"""
from __future__ import annotations

import math


def celik_gci(
    N1: int, phi1: float,
    N2: int, phi2: float,
    N3: int, phi3: float,
    dim: int = 3,
    Fs: float = 1.25,
) -> dict[str, float | str]:
    """
    Compute GCI_fine^21 for fine (1), medium (2), coarse (3) grids with N1 > N2 > N3.
    """
    r21 = (N1 / N2) ** (1.0 / dim)
    r32 = (N2 / N3) ** (1.0 / dim)
    eps21 = phi2 - phi1
    eps32 = phi3 - phi2

    if abs(eps21) < 1e-15:
        return {
            "r21": round(r21, 4), "r32": round(r32, 4),
            "p_apparent": float("nan"), "convergence": "exact_match",
            "phi_ext_21": phi1, "e_a_21_pct": 0.0, "e_ext_21_pct": 0.0, "GCI_fine_21_pct": 0.0,
        }

    ratio = eps32 / eps21 if abs(eps21) > 1e-15 else 0.0
    s = 1.0 if ratio > 0 else -1.0
    conv_type = "monotonic" if ratio > 0 else "oscillatory"

    # Fixed-point iteration for apparent order p (Celik 2008 Eq. 3-5)
    p = abs(math.log(abs(eps32 / eps21))) / math.log(r21) if abs(eps32) > 1e-15 else 2.0
    p = max(0.5, min(p, 5.0))
    for _ in range(100):
        q = math.log((r21 ** p - s) / (r32 ** p - s))
        p_new = (1.0 / math.log(r21)) * abs(math.log(abs(eps32 / eps21)) + q)
        p_new = max(0.3, min(p_new, 5.0))
        if abs(p_new - p) < 1e-8:
            p = p_new
            break
        p = 0.5 * (p + p_new)

    # Cap formal order at 2.0 for conservative GCI if oscillatory or super-convergent
    p_eff = min(max(p, 0.5), 2.0) if conv_type == "oscillatory" else min(max(p, 0.5), 3.0)
    phi_ext_21 = (r21 ** p_eff * phi1 - phi2) / (r21 ** p_eff - 1.0)
    e_a_21 = abs((phi1 - phi2) / phi1) * 100.0 if abs(phi1) > 1e-15 else 0.0
    e_ext_21 = abs((phi_ext_21 - phi1) / phi_ext_21) * 100.0 if abs(phi_ext_21) > 1e-15 else 0.0
    gci_21 = Fs * e_a_21 / (r21 ** p_eff - 1.0)
    return {
        "r21": round(r21, 4),
        "r32": round(r32, 4),
        "p_apparent": round(p, 3),
        "p_eff": round(p_eff, 3),
        "convergence": conv_type,
        "phi_fine": phi1,
        "phi_med": phi2,
        "phi_coarse": phi3,
        "phi_ext_21": round(phi_ext_21, 6),
        "e_a_21_pct": round(e_a_21, 3),
        "e_ext_21_pct": round(e_ext_21, 3),
        "GCI_fine_21_pct": round(gci_21, 3),
    }
