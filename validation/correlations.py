"""
Verified experimental benchmark correlations & ASME V&V 20 metrics for dry/wet fin-and-tube HX and marine CAC validation.

All equations are sourced directly from peer-reviewed references verified in refs/references_verified.bib
and archived OA texts in validation/data/oa_pdfs/ and refs/pdf/.
"""
from __future__ import annotations

import math


def wang_2000a_dry_plain(
    Re_Dc: float,
    Dc_m: float,
    Fp_m: float,
    Pt_m: float,
    Pl_m: float,
    N_rows: int,
) -> dict[str, float]:
    """
    Wang, Chi & Chang (2000), Int. J. Heat Mass Transfer 43(15):2693-2700 (doi:10.1016/S0017-9310(99)00333-6).
    Dry plain fin-and-tube Colburn j and Fanning f correlation for N >= 2 rows.
    """
    Fp_Dc = Fp_m / Dc_m
    Pl_Dc = Pl_m / Dc_m
    Pt_Pl = Pt_m / Pl_m
    Dh_m = 4.0 * (Pt_m - Dc_m) * (Fp_m - 0.0002) * (N_rows * Pl_m) / (
        2.0 * (N_rows * Pl_m * Pt_m - N_rows * math.pi * (Dc_m ** 2) / 4.0)
        + N_rows * math.pi * Dc_m * (Fp_m - 0.0002)
    )
    Dh_Dc = Dh_m / Dc_m

    # j correlation (N >= 2, Eqs. 15-18 of Wang et al. 2000a)
    P3 = -0.361 - 0.042 * N_rows / math.log(max(Re_Dc, 10.0)) + 0.158 * math.log(N_rows * (Fp_Dc ** 0.41))
    P4 = -1.224 - (0.076 * (Pl_Dc / Dh_Dc) ** 1.42) / math.log(max(Re_Dc, 10.0))
    P5 = -0.083 + 0.058 * N_rows / math.log(max(Re_Dc, 10.0))
    P6 = -5.735 + 1.21 * math.log(max(Re_Dc, 10.0) / N_rows)
    j_dry = 0.086 * (Re_Dc ** P3) * (N_rows ** P4) * (Fp_Dc ** P5) * ((Fp_m / Dh_m) ** P6) * (Fp_Dc ** (-0.93)) * (Pt_Pl ** (-0.1))
    # Use clean standard Wang et al. (2000a) Eq. 15 form (without extra Pt/Pl factor):
    j_dry = 0.086 * (Re_Dc ** P3) * (N_rows ** P4) * (Fp_Dc ** P5) * ((Fp_m / Dh_m) ** P6) * ((Fp_m / Pt_m) ** (-0.93))

    # f correlation (Eqs. 20-23 of Wang et al. 2000a)
    F1 = -0.764 + 0.739 * (Pt_m / Pl_m) + 0.177 * (Fp_m / Dc_m) - 0.00758 / N_rows
    F2 = -15.689 + 64.021 / math.log(max(Re_Dc, 10.0))
    F3 = 1.696 - 15.695 / math.log(max(Re_Dc, 10.0))
    f_dry = 0.0267 * (Re_Dc ** F1) * ((Pt_m / Pl_m) ** F2) * ((Fp_m / Dc_m) ** F3)
    return {"j_dry": j_dry, "f_dry": f_dry, "Dh_m": Dh_m}


def wang_2000b_wet_louver(
    Re_Dc: float,
    Dc_m: float,
    Fp_m: float,
    Pl_m: float,
    Pt_m: float,
    Lp_m: float,
    theta_deg: float,
    N_rows: int,
    mu_w: float = 0.001,
    Gamma: float = 0.005,
) -> dict[str, float]:
    """
    Wang et al. (2000b) wet louvered fin-and-tube j and f correlation
    (reproduced in Kim 2016, J. Thermal Sci. Tech. 11(1), Table 5, doi:10.1299/jtst.2016jtst0005).
    """
    j1 = -0.023634 - 1.2475 * ((Fp_m / Dc_m) ** 0.65) * ((Pl_m / Pt_m) ** 0.2) * (N_rows ** (-0.18))
    j2 = 0.856 * math.exp(math.tan(math.radians(theta_deg)))
    j3 = 0.25 * math.log(max(Re_Dc, 10.0))
    j_wet = 9.717 * (Re_Dc ** j1) * ((Fp_m / Dc_m) ** j2) * ((Pl_m / Pt_m) ** j3) * (math.log(3.0 - Lp_m / Fp_m) ** (-0.07162)) * (N_rows ** (-0.543))

    f1 = -1.223 - 2.857 * ((Fp_m / Dc_m) ** 0.71) * ((Pl_m / Pt_m) ** (-0.05))
    f2 = 0.8079 * math.log(max(Re_Dc, 10.0))
    f3 = 0.8932 * math.log(max(Re_Dc, 10.0))
    f4 = -0.999 * math.log(max(2.0 * Gamma / mu_w, 1.0))
    f_wet = 2.814 * (Re_Dc ** f1) * ((Fp_m / Dc_m) ** f2) * ((Pl_m / Pt_m) ** f3) * ((Lp_m / Fp_m) ** f4)
    return {"j_wet": j_wet, "f_wet": f_wet}


def kim_2016_wet_slit_louver(
    Re_Dc: float,
    Dc_m: float,
    Fp_m: float,
    N_rows: int,
) -> dict[str, float]:
    """
    Kim (2016), J. Thermal Sci. Tech. 11(1), Eqs. (19)-(20), doi:10.1299/jtst.2016jtst0005.
    Experimental wet fin-and-tube benchmark (uncertainties: j +/- 12.3%, f +/- 10.4%).
    """
    j_wet = 0.302 * (Re_Dc ** (-0.435)) * ((Fp_m / Dc_m) ** 0.371) * (N_rows ** (-0.238))
    f_wet = 1.251 * (Re_Dc ** (-0.460)) * ((Fp_m / Dc_m) ** 0.516) * (N_rows ** (-0.0362))
    return {"j_wet": j_wet, "f_wet": f_wet, "u_D_j_pct": 12.3, "u_D_f_pct": 10.4}


def ma_2007_wet_enhanced(
    Re_Dc: float,
    Dc_m: float,
    Fp_m: float,
    Pt_m: float,
    Pl_m: float,
    RH_frac: float,
    N_rows: int,
) -> dict[str, float]:
    """
    Ma et al. (2007) wet slit/louver fin correlation (Kim 2016, Table 5, RMSE j=0.06, f=0.17 on louver data).
    """
    j_wet = 0.0605 * (Re_Dc ** (-0.4218)) * (RH_frac ** (-0.0073)) * (N_rows ** (-0.2895)) * ((Fp_m / Dc_m) ** 0.7543) * ((Pt_m / Pl_m) ** 1.951)
    f_wet = 5.5335 * (Re_Dc ** (-0.5581)) * (RH_frac ** 0.0045) * (N_rows ** (-0.1844)) * ((Fp_m / Dc_m) ** 0.313) * ((Pt_m / Pl_m) ** (-0.3379))
    return {"j_wet": j_wet, "f_wet": f_wet}


# Gogorenko & Nemchenko (2026), Ship Machinery & Installations 2(23):55-66, Table 1 bench verification
GOGORENKO_2026_BENCH = [
    {"mode": 1, "T_air_out_exp_C": 21.7, "T_air_out_1d_C": 20.7, "dp_exp_kPa": 2.67, "dp_1d_kPa": 2.80, "T_cw_out_exp_C": 20.9, "T_cw_out_1d_C": 21.7},
    {"mode": 2, "T_air_out_exp_C": 21.2, "T_air_out_1d_C": 20.3, "dp_exp_kPa": 1.99, "dp_1d_kPa": 1.99, "T_cw_out_exp_C": 20.9, "T_cw_out_1d_C": 21.3},
    {"mode": 3, "T_air_out_exp_C": 22.7, "T_air_out_1d_C": 21.6, "dp_exp_kPa": 1.38, "dp_1d_kPa": 1.327, "T_cw_out_exp_C": 22.1, "T_cw_out_1d_C": 22.4},
    {"mode": 4, "T_air_out_exp_C": 27.6, "T_air_out_1d_C": 26.3, "dp_exp_kPa": 0.91, "dp_1d_kPa": 0.87, "T_cw_out_exp_C": 25.6, "T_cw_out_1d_C": 26.7},
    {"mode": 5, "T_air_out_exp_C": 28.8, "T_air_out_1d_C": 27.4, "dp_exp_kPa": 0.67, "dp_1d_kPa": 0.64, "T_cw_out_exp_C": 26.2, "T_cw_out_1d_C": 27.5},
]


def asme_vv20_metric(S: float, D: float, u_num_pct: float, u_input_pct: float, u_D_pct: float) -> dict[str, float | bool]:
    """
    ASME V&V 20-2009 comparison error E = S - D and validation uncertainty u_val = sqrt(u_num^2 + u_input^2 + u_D^2).
    """
    E_pct = (S - D) / D * 100.0 if abs(D) > 1e-12 else float("nan")
    u_val_pct = math.sqrt(u_num_pct ** 2 + u_input_pct ** 2 + u_D_pct ** 2)
    return {
        "S": S,
        "D": D,
        "E_pct": round(E_pct, 2),
        "abs_E_pct": round(abs(E_pct), 2),
        "u_val_pct": round(u_val_pct, 2),
        "within_u_val": abs(E_pct) <= u_val_pct,
    }
