"""Data reduction module for dry and dehumidifying/condensing fin-and-tube CAC performance."""
import math
import CoolProp.CoolProp as CP

def hydraulic_diameter_kays_london(A_min: float, L_flow: float, A_total: float) -> float:
    """Hydraulic diameter D_h = 4 * A_min * L_flow / A_total (Kays & London 1984 / Wang et al. 1997)."""
    return 4.0 * A_min * L_flow / A_total

def fanning_friction_factor(dp_Pa: float, rho_m: float, u_max: float, A_min: float, A_total: float,
                            rho_in: float = None, rho_out: float = None, sigma: float = None,
                            Kc: float = 0.4, Ke: float = 0.2) -> float:
    """
    Core Fanning friction factor f per Kays & London (1984) / Wang et al. (1997, doi:10.1115/1.2824075).
    If rho_in/rho_out/sigma are omitted, reduces to pure core frictional drop f = (A_min/A_total)*(2*dp/(rho_m*u_max^2)).
    """
    G_c = rho_m * u_max
    if rho_in is not None and rho_out is not None and sigma is not None:
        v_1 = 1.0 / rho_in
        v_2 = 1.0 / rho_out
        v_m = 1.0 / rho_m
        bracket = (2.0 * dp_Pa * rho_in / (G_c ** 2)) - (1.0 + sigma**2) * (rho_in / rho_out - 1.0)
        return (A_min / A_total) * (rho_m / rho_in) * bracket
    return (A_min / A_total) * (2.0 * dp_Pa / (rho_m * u_max**2))

def heat_transfer_rates(m_da: float, T_in_C: float, T_out_C: float, W_in: float, W_out: float,
                        p_Pa: float = 101325.0) -> dict:
    """
    Compute sensible, latent, and total heat rates [W] and moisture condensation rate [kg/s].
    Uses CoolProp HAPropsSI moist-air enthalpy.
    """
    h_in = CP.HAPropsSI("H", "T", T_in_C + 273.15, "P", p_Pa, "W", W_in)     # J / kg_da
    h_out = CP.HAPropsSI("H", "T", T_out_C + 273.15, "P", p_Pa, "W", W_out)
    Q_total = m_da * (h_in - h_out)
    cp_moist_avg = 1006.0 + 1860.0 * 0.5 * (W_in + W_out)
    Q_sens = m_da * cp_moist_avg * (T_in_C - T_out_C)
    m_cond = max(0.0, m_da * (W_in - W_out))
    h_fg = CP.PropsSI("H", "T", 0.5 * (T_in_C + T_out_C) + 273.15, "Q", 1, "Water") - \
           CP.PropsSI("H", "T", 0.5 * (T_in_C + T_out_C) + 273.15, "Q", 0, "Water")
    Q_lat = m_cond * h_fg
    xi = Q_total / Q_sens if abs(Q_sens) > 1e-12 else 1.0
    return {
        "Q_total_W": Q_total,
        "Q_sensible_W": Q_sens,
        "Q_latent_W": Q_lat,
        "m_cond_kg_s": m_cond,
        "xi_moisture_factor": xi,
    }

def wet_fin_efficiency_threlkeld(h_o: float, b_slope: float, cp_a: float, k_f: float, delta_f: float,
                                 r_i: float, r_eq: float) -> float:
    """
    Threlkeld-type (enthalpy-potential) wet circular-fin efficiency (Wang et al. 1997 / Pirompugd et al. 2005):
    m_w = sqrt(2 * h_o * b_slope / (cp_a * k_f * delta_f)),
    using Schmidt's equivalent radius r_eq and Bessel/tanh approximation (Wang et al. 1997, eq. A.3).
    """
    if h_o <= 0.0:
        return 1.0
    m_w = math.sqrt(2.0 * h_o * b_slope / (cp_a * k_f * delta_f))
    phi = (r_eq / r_i - 1.0) * (1.0 + 0.35 * math.log(r_eq / r_i))
    m_r_phi = m_w * r_i * phi
    if m_r_phi < 1e-8:
        return 1.0
    return math.tanh(m_r_phi) / m_r_phi

def colburn_j_sensible(h_s: float, rho_m: float, u_max: float, cp_m: float, Pr: float) -> float:
    """Sensible Colburn factor j_s = (h_s / (rho_m * u_max * cp_m)) * Pr^(2/3)."""
    return (h_s / (rho_m * u_max * cp_m)) * (Pr ** (2.0 / 3.0))

def colburn_j_mass(h_m: float, rho_m: float, u_max: float, Sc: float) -> float:
    """Mass-transfer Colburn factor j_m = (h_m / (rho_m * u_max)) * Sc^(2/3) (Pirompugd et al. 2005)."""
    return (h_m / (rho_m * u_max)) * (Sc ** (2.0 / 3.0))

def lewis_factor(h_s: float, h_m: float, cp_m: float) -> float:
    """Lewis factor Le = h_s / (h_m * cp_m) where h_m has units [kg/(m2 s)]."""
    return h_s / (h_m * cp_m)

def carryover_metrics(m_cond: float, m_drained: float, m_dpm_outlet: float, m_film_outflow_exit: float, m_air_in: float) -> dict:
    """
    Compute carry-over ratio = liquid water leaving core toward receiver / total water condensed,
    plus receiver liquid mass loading [g_liquid / kg_charge_air].
    """
    m_carry = max(0.0, m_dpm_outlet + m_film_outflow_exit)
    ratio = m_carry / m_cond if m_cond > 1e-12 else 0.0
    g_per_kg_air = (m_carry / m_air_in) * 1000.0 if m_air_in > 0 else 0.0
    return {
        "m_cond_kg_s": m_cond,
        "m_drained_kg_s": m_drained,
        "m_carryover_kg_s": m_carry,
        "carryover_ratio": min(1.0, max(0.0, ratio)),
        "receiver_liquid_g_per_kg": g_per_kg_air,
    }
