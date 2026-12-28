"""Thermophysical property models and verification checks for humid charge air and liquid film."""
import math
import CoolProp.CoolProp as CP

def D_h2o_air_fuller(T_K: float, p_Pa: float) -> float:
    """Binary diffusion coefficient H2O-air [m2/s] via Fuller, Schettler & Giddings (1966)."""
    M_air, M_h2o = 28.9647, 18.01528
    v_air, v_h2o = 20.1, 12.7
    p_atm = p_Pa / 101325.0
    D_cm2_s = 1.0e-3 * (T_K ** 1.75) * math.sqrt(1.0 / M_air + 1.0 / M_h2o) / (p_atm * (v_air**(1/3) + v_h2o**(1/3))**2)
    return D_cm2_s * 1e-4

def D_h2o_air_marrero_mason(T_K: float, p_Pa: float) -> float:
    """Binary diffusion coefficient H2O-air [m2/s] via Marrero & Mason (1972) correlation (280-450 K)."""
    p_atm = p_Pa / 101325.0
    return 1.87e-10 * (T_K ** 2.072) / p_atm

def mixture_ideal_properties(T_K: float, p_Pa: float, Y_v: float) -> dict:
    """Mass/Wilke-weighted ideal-gas mixture properties vs CoolProp humid-air reference."""
    rho_a = CP.PropsSI("D", "T", T_K, "P", p_Pa, "Air")
    cp_a = CP.PropsSI("C", "T", T_K, "P", p_Pa, "Air")
    mu_a = CP.PropsSI("V", "T", T_K, "P", p_Pa, "Air")
    k_a = CP.PropsSI("L", "T", T_K, "P", p_Pa, "Air")
    # Low-partial-pressure vapour properties evaluated at saturation or T_K (gas phase)
    p_v = max(100.0, Y_v * p_Pa * 28.9647 / (18.01528 + Y_v * (28.9647 - 18.01528)))
    p_v_sat = min(p_v, CP.PropsSI("P", "T", min(T_K, 640.0), "Q", 0, "Water") * 0.99)
    cp_v = CP.PropsSI("C", "T", T_K, "P", p_v_sat, "Water")
    mu_v = CP.PropsSI("V", "T", T_K, "P", p_v_sat, "Water")
    k_v = CP.PropsSI("L", "T", T_K, "P", p_v_sat, "Water")
    cp_mix = (1.0 - Y_v) * cp_a + Y_v * cp_v
    mu_mix = (1.0 - Y_v) * mu_a + Y_v * mu_v
    k_mix = (1.0 - Y_v) * k_a + Y_v * k_v
    M_mix = 1.0 / ((1.0 - Y_v) / 28.9647 + Y_v / 18.01528)
    rho_mix = p_Pa * (M_mix * 1e-3) / (8.314462618 * T_K)
    Pr_mix = cp_mix * mu_mix / k_mix
    return {"rho": rho_mix, "cp": cp_mix, "mu": mu_mix, "k": k_mix, "Pr": Pr_mix}

def liquid_water_properties(T_K: float, p_Pa: float = 4e5) -> dict:
    """Liquid water properties for Eulerian Wall Film."""
    return {
        "rho": CP.PropsSI("D", "T", T_K, "P", p_Pa, "Water"),
        "cp": CP.PropsSI("C", "T", T_K, "P", p_Pa, "Water"),
        "mu": CP.PropsSI("V", "T", T_K, "P", p_Pa, "Water"),
        "k": CP.PropsSI("L", "T", T_K, "P", p_Pa, "Water"),
        "sigma": CP.PropsSI("I", "T", T_K, "Q", 0, "Water"),
        "h_fg": CP.PropsSI("H", "T", T_K, "Q", 1, "Water") - CP.PropsSI("H", "T", T_K, "Q", 0, "Water"),
    }
