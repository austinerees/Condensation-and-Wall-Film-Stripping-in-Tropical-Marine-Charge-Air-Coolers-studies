"""Pressurised humid-air psychrometrics (CoolProp HAPropsSI + Hyland-Wexler / CIPM-2007)."""
import math
import numpy as np
from scipy.optimize import brentq
import CoolProp.CoolProp as CP

R_RATIO_MW = 0.621945  # M_water / M_dry_air

def saturation_vapor_pressure_hw(T_K: float) -> float:
    """Pure-water saturation vapour pressure [Pa] (Hyland & Wexler 1983, valid 273.15-473.15 K)."""
    c8 = -5800.2206
    c9 = 1.3914993
    c10 = -0.048640239
    c11 = 4.1764768e-5
    c12 = -1.4452093e-8
    c13 = 6.5459673
    return math.exp(c8 / T_K + c9 + c10 * T_K + c11 * T_K**2 + c12 * T_K**3 + c13 * math.log(T_K))

def enhancement_factor_cipm(p_Pa: float, T_C: float) -> float:
    """Moist-air enhancement factor f(p, T) per CIPM-2007 (Picard et al., 2008, Metrologia 45)."""
    return 1.00062 + 3.14e-8 * p_Pa + 5.6e-7 * (T_C ** 2)

def humidity_ratio_sat_hw(T_C: float, p_Pa: float) -> float:
    """Saturation humidity ratio [kg_v / kg_da] using Hyland-Wexler + CIPM-2007."""
    p_ws = saturation_vapor_pressure_hw(T_C + 273.15)
    f = enhancement_factor_cipm(p_Pa, T_C)
    p_v = f * p_ws
    if p_v >= p_Pa:
        raise ValueError(f"Saturation vapour pressure ({p_v:.1f} Pa) >= total pressure ({p_Pa:.1f} Pa)")
    return R_RATIO_MW * p_v / (p_Pa - p_v)

def humidity_ratio_from_RH_hw(T_C: float, RH_frac: float, p_Pa: float) -> float:
    """Humidity ratio [kg_v / kg_da] at given T [C], RH [0..1], and total pressure p [Pa]."""
    p_ws = saturation_vapor_pressure_hw(T_C + 273.15)
    f = enhancement_factor_cipm(p_Pa, T_C)
    p_v = RH_frac * f * p_ws
    return R_RATIO_MW * p_v / (p_Pa - p_v)

def dew_point_hw(W: float, p_Pa: float, T_min_C: float = 0.01, T_max_C: float = 180.0) -> float:
    """Dew-point temperature [C] at humidity ratio W [kg/kg] and pressure p [Pa] via HW+CIPM."""
    if W <= 0.0:
        return -273.15
    p_v_target = (W / (R_RATIO_MW + W)) * p_Pa
    return brentq(
        lambda T: enhancement_factor_cipm(p_Pa, T) * saturation_vapor_pressure_hw(T + 273.15) - p_v_target,
        T_min_C, T_max_C, xtol=1e-6
    )

def humidity_ratio_coolprop(T_C: float, RH_frac: float, p_Pa: float) -> float:
    """Humidity ratio [kg_v / kg_da] via CoolProp real-gas HAPropsSI."""
    return float(CP.HAPropsSI("W", "T", T_C + 273.15, "P", p_Pa, "R", RH_frac))

def dew_point_coolprop(W: float, p_Pa: float, T_ref_C: float = 80.0) -> float:
    """Dew-point temperature [C] via CoolProp HAPropsSI."""
    return float(CP.HAPropsSI("Tdp", "W", W, "P", p_Pa, "T", max(T_ref_C, 20.0) + 273.15) - 273.15)

def mass_fraction_from_W(W: float) -> float:
    """Water-vapour mass fraction Y_v = W / (1 + W) for Fluent species boundary conditions."""
    return W / (1.0 + W)

def max_condensable_water(T_amb_C: float, RH_amb: float, p_amb_Pa: float, p_boost_Pa: float, T_out_C: float) -> dict:
    """Compute conserved humidity ratio, pressurised dew point, and max condensable water [kg/kg_da]."""
    W_in = humidity_ratio_coolprop(T_amb_C, RH_amb, p_amb_Pa)
    T_dp_boost = dew_point_coolprop(W_in, p_boost_Pa, T_ref_C=max(T_out_C + 30.0, 90.0))
    W_sat_out = humidity_ratio_coolprop(T_out_C, 1.0, p_boost_Pa)
    dW_max = max(0.0, W_in - W_sat_out)
    return {
        "W_in_g_per_kg": W_in * 1000.0,
        "Y_v_in": mass_fraction_from_W(W_in),
        "T_dp_boost_C": T_dp_boost,
        "W_sat_out_g_per_kg": W_sat_out * 1000.0,
        "dW_max_g_per_kg": dW_max * 1000.0,
    }
