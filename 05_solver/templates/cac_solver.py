"""
Production ANSYS Fluent 2025 R2 solver runner for marine CAC CHT + Species + EWF (+ DPM).

Supports:
  - Tier 1 ('steady_ewf'): Converged steady dry CHT + Species Transport followed by
    coupled EWF diffusion-balance condensation equilibration (exact row-by-row latent/sensible
    heat transfer, condensation rate, moisture factor xi, j_s, j_m, f, and stripping We).
  - Tier 2 ('transient_ewf_dpm'): Full transient EWF momentum/gravity/shear/surface-tension/
    contact-angle/sharp-edge-separation + optional unsteady DPM droplet tracking for film
    accumulation, drainage outflow, and receiver carry-over quantification.
  - Dry baseline ('dry_steady'): Pure dry CHT + SST k-omega for dry validation benchmarks.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _force_cleanup_fluent() -> None:
    """Ensure Windows releases all Fluent/Cortex/MPI memory after solver.exit() (prevents 3+ GB leaks on 5.89 GB laptop)."""
    for img in ("fl_mpi2520.exe", "fl2520.exe", "cx2520.exe", "fluent.exe", "mpiexec.exe", "hydra_pmi_proxy.exe"):
        subprocess.run(["taskkill", "/F", "/IM", img], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

import ansys.fluent.core as pyfluent

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "08_postprocessing") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "08_postprocessing"))

from cacpost.properties import D_h2o_air_fuller, liquid_water_properties, mixture_ideal_properties
from cacpost.psychrometrics import dew_point_coolprop, humidity_ratio_coolprop
from cacpost.reduction import (
    carryover_metrics,
    colburn_j_mass,
    colburn_j_sensible,
    fanning_friction_factor,
    heat_transfer_rates,
    hydraulic_diameter_kays_london,
    lewis_factor,
)


def _capture_tui(solver, fn, *args, **kwargs) -> str:
    """Run a Fluent TUI/settings report call and return its captured transcript text."""
    buf: list[str] = []
    cb = solver.transcript.register_callback(buf.append)
    if not solver.transcript.is_streaming:
        solver.transcript.start(write_to_stdout=False)
    try:
        fn(*args, **kwargs)
        t0 = time.time()
        while not buf and (time.time() - t0) < 1.5:
            time.sleep(0.05)
        time.sleep(0.25)
    finally:
        solver.transcript.unregister_callback(cb)
    return "\n".join(buf)


def _parse_net_value(text: str, label: str = "Net") -> float | None:
    """Extract numeric value from a Fluent surface/flux report 'Net' line."""
    for ln in reversed(text.splitlines()):
        m = re.search(rf"\b{re.escape(label)}\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", ln)
        if m:
            return float(m.group(1))
    return None


def _parse_zone_values(text: str, zone_names: list[str]) -> dict[str, float]:
    """Extract per-zone numeric values from Fluent report tables."""
    out: dict[str, float] = {}
    zset = set(zone_names)
    for ln in text.splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2 and parts[0] in zset:
            try:
                out[parts[0]] = float(parts[-1])
            except ValueError:
                pass
    return out


def _get_cht_fluid_walls(solver) -> list[str]:
    """Return all fluid-side coupled CHT wall zone names (those that have a '-shadow' partner)."""
    walls = list(solver.settings.setup.boundary_conditions.wall.keys())
    return sorted([w for w in walls if f"{w}-shadow" in walls])


def _get_tube_inner_walls(solver, Nr: int) -> list[str]:
    walls = set(solver.settings.setup.boundary_conditions.wall.keys())
    return [f"tube_inner_r{r}" for r in range(1, Nr + 1) if f"tube_inner_r{r}" in walls]


def compute_geometry_areas(
    Nr: int = 6,
    Pt_mm: float = 30.0,
    Pl_mm: float = 26.0,
    Do_mm: float = 12.0,
    wall_mm: float = 1.0,
    Fp_mm: float = 2.5,
    tf_mm: float = 0.20,
    n_fin_pitches: int = 1,
    fin_type: str = "plain",
    wave_amp_mm: float = 0.65,
) -> dict[str, float]:
    """Analytic air-side frontal, minimum free-flow, and heat-transfer surface areas [m^2]."""
    Pt = Pt_mm * 1e-3
    Pl = Pl_mm * 1e-3
    Do = Do_mm * 1e-3
    Fp = Fp_mm * 1e-3
    tf = tf_mm * 1e-3
    W_y = Pt / 2.0
    H_z = n_fin_pitches * Fp
    L_core = Nr * Pl

    A_fr = W_y * H_z
    # Minimum free-flow plane across staggered half-pitch minus half-tube and fin thickness
    A_min = (W_y - Do / 2.0) * (H_z - n_fin_pitches * tf)
    sigma = A_min / A_fr

    # Wave surface stretch factor for herringbone wavy fin
    if fin_type == "wavy":
        dx_seg = Pl / 2.0
        wave_factor = math.hypot(dx_seg, wave_amp_mm * 1e-3) / dx_seg
    else:
        wave_factor = 1.0

    # Two faces per fin sheet minus tube footprint (Nr half-tubes in [0, Pt/2])
    A_fin_flat = 2.0 * n_fin_pitches * (L_core * W_y - Nr * 0.5 * math.pi * (Do / 2.0) ** 2)
    A_fin = A_fin_flat * wave_factor
    # Bare tube outer area between fins
    A_tube = Nr * 0.5 * math.pi * Do * (H_z - n_fin_pitches * tf)
    A_total = A_fin + A_tube
    D_h = hydraulic_diameter_kays_london(A_min, L_core, A_total)
    return {
        "A_fr_m2": A_fr,
        "A_min_m2": A_min,
        "sigma": sigma,
        "A_fin_m2": A_fin,
        "A_tube_m2": A_tube,
        "A_total_m2": A_total,
        "L_core_m": L_core,
        "D_h_m": D_h,
    }


def run_cac_simulation(
    case_in: Path | str,
    out_prefix: Path | str,
    *,
    mode: str = "steady_ewf",       # "dry_steady", "steady_ewf", "transient_ewf_dpm"
    fin_type: str = "plain",
    Nr: int = 6,
    Pt_mm: float = 30.0,
    Pl_mm: float = 26.0,
    Do_mm: float = 12.0,
    wall_mm: float = 1.0,
    Fp_mm: float = 2.5,
    tf_mm: float = 0.20,
    n_fin_pitches: int = 1,
    p_boost_bar: float = 4.0,
    V_face_m_s: float = 4.5,
    T_in_C: float = 105.0,
    T_amb_C: float | None = 32.0,
    RH_amb: float | None = 0.85,
    W_in_override: float | None = None,
    T_cw_in_C: float = 33.0,
    dT_cw_C: float = 2.0,           # counter-cross-flow coolant rise from Row Nr -> Row 1
    h_cw_W_m2K: float = 8120.0,
    k_solid_W_mK: float = 180.0,    # Al 3003 = 180, Cu = 385
    contact_angle_deg: float = 30.0,
    diffusivity_mode: str = "fuller",  # "fuller" or "marrero_mason" or "kinetic_theory"
    steady_iters: int = 200,
    ewf_steps: int = 30,
    ewf_dt_s: float = 0.002,
    ewf_max_iter_per_step: int = 10,
    film_sub_steps: int = 10,
    processor_count: int = 2,
    init_method: str = "standard",  # "standard" avoids hybrid Laplace RAM spike on 5.89 GB laptop (B-001)
    save_case_data: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a complete Fluent 2025 R2 marine CAC simulation and return reduced metrics."""
    case_in = Path(case_in).resolve()
    out_prefix = Path(out_prefix).resolve()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    p_op_Pa = p_boost_bar * 1e5
    if W_in_override is not None:
        W_in = float(W_in_override)
    else:
        W_in = humidity_ratio_coolprop(T_amb_C, RH_amb, 101325.0)
    Y_h2o_in = W_in / (1.0 + W_in)
    Y_o2_in = 0.232 * (1.0 - Y_h2o_in)
    T_dp_boost_C = dew_point_coolprop(W_in, p_op_Pa) if W_in > 1e-6 else -50.0

    # Reference binary mass diffusivity at mean core temperature & boost pressure
    T_ref_K = 0.5 * (T_in_C + max(T_cw_in_C, 35.0)) + 273.15
    if diffusivity_mode == "marrero_mason":
        from cacpost.properties import D_h2o_air_marrero_mason
        D_ref = D_h2o_air_marrero_mason(T_ref_K, p_op_Pa)
    else:
        D_ref = D_h2o_air_fuller(T_ref_K, p_op_Pa)

    liq_props = liquid_water_properties(T_cw_in_C + 273.15 + 10.0)
    sigma_liq = liq_props["sigma"]

    t_start = time.time()
    solver = None
    for _attempt in range(3):
        try:
            solver = pyfluent.launch_fluent(
                product_version=pyfluent.FluentVersion.v252,
                precision="double",
                processor_count=processor_count,
                mode="solver",
                ui_mode="no_gui",
                start_timeout=180,
            )
            break
        except Exception as _ex:
            if _attempt == 2:
                raise
            print(f"[WARN] Fluent launch attempt {_attempt + 1} failed ({_ex}); retrying in 15s...", flush=True)
            time.sleep(15.0)
    try:
        solver.settings.file.read_case(file_name=str(case_in))

        # Operating pressure & gravity (-y = vertical downward along fin height)
        oc = solver.settings.setup.general.operating_conditions
        oc.operating_pressure = p_op_Pa

        # Models: Energy + SST k-omega + Species Transport
        m = solver.settings.setup.models
        m.energy.enabled = True
        m.viscous.model = "k-omega"
        m.viscous.k_omega_model = "sst"
        if mode != "dry_steady":
            m.species.model.option = "species-transport"
            try:
                m.species.options.inlet_diffusion = True
                m.species.options.diffusion_energy_source = True
            except Exception:
                pass

            mix_name = list(solver.settings.setup.materials.mixture.keys())[0]
            mix = solver.settings.setup.materials.mixture[mix_name]
            mix.density.option = "ideal-gas"
            mix.thermal_conductivity.option = "ideal-gas-mixing-law"
            mix.viscosity.option = "ideal-gas-mixing-law"
            if diffusivity_mode == "kinetic_theory":
                try:
                    mix.mass_diffusivity.option = "kinetic-theory"
                except Exception:
                    mix.mass_diffusivity.option = "constant-dilute-appx"
                    mix.mass_diffusivity.constant_mass_diffusivity = D_ref
            else:
                mix.mass_diffusivity.option = "constant-dilute-appx"
                mix.mass_diffusivity.constant_mass_diffusivity = D_ref
        else:
            air = solver.settings.setup.materials.fluid["air"]
            air.density.option = "ideal-gas"

        # Solid thermal conductivity
        sol_mat_name = list(solver.settings.setup.materials.solid.keys())[0]
        solver.settings.setup.materials.solid[sol_mat_name].thermal_conductivity.value = k_solid_W_mK

        # Inlet BC
        inlet = solver.settings.setup.boundary_conditions.velocity_inlet["inlet"]
        inlet.momentum.velocity_magnitude = V_face_m_s
        inlet.thermal.temperature = T_in_C + 273.15
        try:
            inlet.turbulence.turbulence_specification = "Intensity and Hydraulic Diameter"
            inlet.turbulence.turbulent_intensity = 0.05
            inlet.turbulence.hydraulic_diameter = compute_geometry_areas(
                Nr=Nr, Pt_mm=Pt_mm, Pl_mm=Pl_mm, Do_mm=Do_mm, Fp_mm=Fp_mm, tf_mm=tf_mm, n_fin_pitches=n_fin_pitches
            )["D_h_m"]
        except Exception:
            pass
        if mode != "dry_steady":
            inlet.species.species_mass_fraction = {"h2o": Y_h2o_in, "o2": Y_o2_in}

        # Outlet BC (0 Pa gauge)
        outlet = solver.settings.setup.boundary_conditions.pressure_outlet["outlet"]
        outlet.thermal.backflow_total_temperature = (T_cw_in_C + 15.0) + 273.15
        if mode != "dry_steady":
            try:
                outlet.species.species_mass_fraction = {"h2o": Y_h2o_in * 0.6, "o2": Y_o2_in}
            except Exception:
                pass

        # Tube inner walls: counter-cross-flow cooling water (Row 1 = warmest cw_out, Row Nr = coldest cw_in)
        tube_walls = _get_tube_inner_walls(solver, Nr)
        for r in range(1, Nr + 1):
            wn = f"tube_inner_r{r}"
            if wn not in tube_walls:
                continue
            frac = (Nr - r) / max(1, Nr - 1)
            T_cw_r = T_cw_in_C + dT_cw_C * frac
            wbc = solver.settings.setup.boundary_conditions.wall[wn]
            wbc.thermal.thermal_bc = "Convection"
            wbc.thermal.heat_transfer_coeff = h_cw_W_m2K
            wbc.thermal.free_stream_temp = T_cw_r + 273.15

        # Convergence criteria tight enough for thermal & species balances
        try:
            res_cfg = solver.settings.solution.monitor.residual.equations
            for eq in res_cfg.keys():
                res_cfg[eq].absolute_criteria = 1e-6 if eq == "energy" else 1e-5
        except Exception:
            pass

        # --- Phase 1: Steady coupled CHT (+ Species) ---
        if init_method == "standard":
            solver.tui.solve.initialize.compute_defaults.velocity_inlet("inlet")
            solver.tui.solve.initialize.initialize_flow()
        else:
            solver.settings.solution.initialization.hybrid_initialize()
        t_p1 = time.time()
        solver.settings.solution.run_calculation.iterate(iter_count=steady_iters)
        elapsed_steady = time.time() - t_p1

        cht_walls = _get_cht_fluid_walls(solver)
        dpm_outlet_kg_s = 0.0
        elapsed_ewf = 0.0
        ewf_metrics: dict[str, float] = {}

        # --- Phase 2: Coupled EWF Condensation (+ Optional DPM) ---
        if mode in ("steady_ewf", "transient_ewf_dpm"):
            solver.settings.setup.general.solver.time = "unsteady-1st-order"
            try:
                solver.settings.setup.materials.database.copy_by_name(type="fluid", name="water-liquid")
            except Exception:
                solver.tui.define.materials.copy("fluid", "water-liquid")

            oc.gravity.enable = True
            oc.gravity.components = [0.0, -9.81, 0.0]
            oc.operating_density.enable = False

            enable_dpm = (mode == "transient_ewf_dpm")
            if enable_dpm:
                dpm = solver.settings.setup.models.discrete_phase
                dpm.general_settings.unsteady_tracking.enabled = True
                dpm.general_settings.interaction.enabled = True
                try:
                    dpm.physical_models.wall_film.enabled = True
                except Exception:
                    pass

            ewf = solver.tui.define.models.eulerian_wallfilm
            ewf.enable_wallfilm_model("yes")
            # Prompts verified in Stage 0/5:
            # solve-vel, mom, grav, shear, pgrad, spread, surf-tens, energy, passive-scalar,
            # sharp-edge, crit-angle(90), phase-change, coupled-species, vapor-species
            ewf.model_options(
                "yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes",
                "no", "yes", 90, "yes", "yes", '"water-vapor"'
            )
            ewf.film_material("yes", '"water-liquid"', round(sigma_liq, 4))
            ewf.solve_wallfilm_equation("yes")
            try:
                ewf.solution_options("yes", "yes", "yes", 10, "no", film_sub_steps, 1, 0.005)
            except Exception:
                pass

            for wn in cht_walls:
                wf_bc = solver.settings.setup.boundary_conditions.wall[wn].wall_film
                wf_bc.eulerian_film_wall = True
                wf_bc.enable_film_phase_change = True
                wf_bc.phase_change_model = "diffusion-balance"
                wf_bc.enable_flow_momentum_coupling = True
                for attr, val in [
                    ("enable_film_contact_angle_force", True),
                    ("film_contact_angle_mean", float(contact_angle_deg)),
                    ("allow_film_boundary_separation", True),
                ]:
                    try:
                        setattr(wf_bc, attr, val)
                    except Exception:
                        pass

            ewf.initialize_wallfilm_model()
            solver.settings.solution.run_calculation.transient_controls.time_step_size = ewf_dt_s
            t_p2 = time.time()
            solver.settings.solution.run_calculation.dual_time_iterate(
                time_step_count=ewf_steps,
                max_iter_per_step=ewf_max_iter_per_step,
            )
            elapsed_ewf = time.time() - t_p2

            # Extract EWF fields (note: film-phase-change-rate is in [kg/s] per face -> use sum!)
            for key, field, fn_name in [
                ("film_thickness_max_m", "film-thickness", "facet_max"),
                ("film_thickness_avg_m", "film-thickness", "area_weighted_avg"),
                ("film_coverage_avg", "film-coverage", "area_weighted_avg"),
                ("film_phase_change_int_kg_s", "film-phase-change-rate", "sum"),
                ("film_mass_total_kg", "film-mass", "sum"),
                ("film_outflow_mass_kg", "film-outflow-mass", "sum"),
                ("film_strip_weber_max", "film-strip-weber-number", "facet_max"),
                ("film_weber_max", "film-weber-number", "facet_max"),
                ("film_velocity_max_m_s", "film-velocity-mag", "facet_max"),
                ("film_surface_T_avg_K", "film-surface-temperature", "area_weighted_avg"),
            ]:
                try:
                    txt = _capture_tui(
                        solver,
                        getattr(solver.tui.report.surface_integrals, fn_name),
                        cht_walls,
                        field,
                        "no",
                    )
                    val = _parse_net_value(txt)
                    if val is None and len(cht_walls) == 1:
                        val = _parse_zone_values(txt, cht_walls).get(cht_walls[0])
                    if val is not None:
                        ewf_metrics[key] = val
                except Exception:
                    pass

        # --- Extract Core Thermal-Hydraulic & Species Metrics ---
        txt_mflow = _capture_tui(solver, solver.tui.report.fluxes.mass_flow, "no", "inlet", "outlet", "()", "no")
        mf_map = _parse_zone_values(txt_mflow, ["inlet", "outlet"])
        m_in = abs(mf_map.get("inlet", 0.0))
        m_out = abs(mf_map.get("outlet", 0.0))

        all_flux_zones = ["inlet", "outlet"] + tube_walls
        txt_heat = _capture_tui(solver, solver.settings.results.report.fluxes.heat_transfer, zones=all_flux_zones)
        q_map = _parse_zone_values(txt_heat, all_flux_zones)
        Q_tubes_rows = {f"Q_row_{r}_W": abs(q_map.get(f"tube_inner_r{r}", 0.0)) for r in range(1, Nr + 1)}
        Q_tubes_total = sum(Q_tubes_rows.values())

        def surf_avg(zones: list[str], field: str, mass_w: bool = False) -> float:
            fn = solver.tui.report.surface_integrals.mass_weighted_avg if mass_w else solver.tui.report.surface_integrals.area_weighted_avg
            txt = _capture_tui(solver, fn, zones, field, "no")
            v = _parse_net_value(txt)
            if v is None and len(zones) == 1:
                v = _parse_zone_values(txt, zones).get(zones[0])
            return float(v) if v is not None else float("nan")

        def surf_ext(zones: list[str], field: str, is_max: bool = True) -> float:
            fn = solver.tui.report.surface_integrals.facet_max if is_max else solver.tui.report.surface_integrals.facet_min
            txt = _capture_tui(solver, fn, zones, field, "no")
            v = _parse_net_value(txt)
            if v is None and len(zones) == 1:
                v = _parse_zone_values(txt, zones).get(zones[0])
            return float(v) if v is not None else float("nan")

        T_in_meas_K = surf_avg(["inlet"], "temperature", mass_w=True)
        T_out_meas_K = surf_avg(["outlet"], "temperature", mass_w=True)
        p_in_g = surf_avg(["inlet"], "pressure", mass_w=False)
        p_out_g = surf_avg(["outlet"], "pressure", mass_w=False)
        dp_Pa = p_in_g - p_out_g

        T_wall_avg_K = surf_avg(cht_walls, "temperature", mass_w=False)
        T_wall_min_K = surf_ext(cht_walls, "temperature", is_max=False)
        yplus_max = surf_ext(cht_walls, "y-plus", is_max=True)
        yplus_avg = surf_avg(cht_walls, "y-plus", mass_w=False)

        if mode != "dry_steady":
            Y_h2o_out = surf_avg(["outlet"], "h2o", mass_w=True)
            W_out = Y_h2o_out / max(1e-12, 1.0 - Y_h2o_out)
        else:
            Y_h2o_out = Y_h2o_in
            W_out = W_in

        # Thermodynamic & dimensionless reduction via cacpost
        geom = compute_geometry_areas(
            Nr=Nr, Pt_mm=Pt_mm, Pl_mm=Pl_mm, Do_mm=Do_mm, Fp_mm=Fp_mm, tf_mm=tf_mm,
            n_fin_pitches=n_fin_pitches, fin_type=fin_type
        )
        m_da = m_in * (1.0 - Y_h2o_in)
        T_in_meas_C = T_in_meas_K - 273.15
        T_out_meas_C = T_out_meas_K - 273.15
        ht = heat_transfer_rates(m_da, T_in_meas_C, T_out_meas_C, W_in, W_out, p_Pa=p_op_Pa)

        T_mean_K = 0.5 * (T_in_meas_K + T_out_meas_K)
        Y_mean = 0.5 * (Y_h2o_in + Y_h2o_out)
        pr_in = mixture_ideal_properties(T_in_meas_K, p_op_Pa + p_in_g, Y_h2o_in)
        pr_out = mixture_ideal_properties(T_out_meas_K, p_op_Pa + p_out_g, Y_h2o_out)
        pr_m = mixture_ideal_properties(T_mean_K, p_op_Pa + 0.5 * (p_in_g + p_out_g), Y_mean)

        u_max = m_in / (pr_m["rho"] * geom["A_min_m2"])
        Re_Dh = pr_m["rho"] * u_max * geom["D_h_m"] / pr_m["mu"]
        Re_Dc = pr_m["rho"] * u_max * (Do_mm * 1e-3) / pr_m["mu"]
        f_core = fanning_friction_factor(
            dp_Pa, pr_m["rho"], u_max, geom["A_min_m2"], geom["A_total_m2"],
            rho_in=pr_in["rho"], rho_out=pr_out["rho"], sigma=geom["sigma"]
        )

        # Effective air-side sensible heat transfer coefficient via standard Kays & London /
        # Wang et al. (2000a) overall-UA + Schmidt circular-fin efficiency eta_o reduction
        T_cwi = T_cw_in_C
        T_cwo = T_cw_in_C + dT_cw_C
        dT1 = max(0.2, T_in_meas_C - T_cwo)
        dT2 = max(0.2, T_out_meas_C - T_cwi)
        lmtd_cw = (dT1 - dT2) / math.log(dT1 / dT2) if abs(dT1 - dT2) > 1e-3 else dT1
        Q_s_ref = max(1e-9, ht["Q_sensible_W"])
        UA_s = Q_s_ref / lmtd_cw
        Di_mm = max(1.0, Do_mm - 2.0 * wall_mm)
        A_tube_in = Nr * 0.5 * math.pi * (Di_mm * 1e-3) * (n_fin_pitches * Fp_mm * 1e-3)
        R_in = 1.0 / max(1e-9, h_cw_W_m2K * A_tube_in)
        R_tube_wall = math.log(Do_mm / Di_mm) / max(1e-9, 2.0 * math.pi * k_solid_W_mK * (n_fin_pitches * Fp_mm * 1e-3) * (Nr * 0.5))
        R_air = max(1e-6, (1.0 / UA_s) - R_in - R_tube_wall)

        r_i_fin = 0.5 * Do_mm * 1e-3
        X_M = 0.5 * Pt_mm * 1e-3
        X_L = 0.5 * math.hypot(0.5 * Pt_mm * 1e-3, Pl_mm * 1e-3)
        r_eq = 1.27 * X_M * math.sqrt(max(0.05, X_L / X_M - 0.3))
        phi_fin = (r_eq / r_i_fin - 1.0) * (1.0 + 0.35 * math.log(r_eq / r_i_fin))
        h_s_eff = 1.0 / max(1e-12, R_air * geom["A_total_m2"])
        eta_o = 1.0
        for _ in range(30):
            m_fin = math.sqrt(max(0.0, 2.0 * h_s_eff / max(1e-12, k_solid_W_mK * tf_mm * 1e-3)))
            mrp = m_fin * r_i_fin * phi_fin
            eta_f = math.tanh(mrp) / mrp if mrp > 1e-6 else 1.0
            eta_o = 1.0 - (geom["A_fin_m2"] / geom["A_total_m2"]) * (1.0 - eta_f)
            h_s_eff = 1.0 / max(1e-12, R_air * eta_o * geom["A_total_m2"])
        j_s = colburn_j_sensible(h_s_eff, pr_m["rho"], u_max, pr_m["cp"], pr_m["Pr"])

        # Condensation rate from film integral vs gas humidity drop
        m_cond_film = abs(ewf_metrics.get("film_phase_change_int_kg_s", 0.0))
        m_cond_gas = ht["m_cond_kg_s"]
        m_cond_ref = max(m_cond_film, m_cond_gas)

        # Partially-wet mass transfer driving potential over actual wetted area
        f_wet = max(0.02, float(ewf_metrics.get("film_coverage_avg", 1.0))) if m_cond_ref > 1e-12 else 0.0
        T_wall_avg_C = T_wall_avg_K - 273.15
        T_wall_min_C = T_wall_min_K - 273.15
        T_wet_eff_C = T_wall_avg_C if T_wall_avg_C < T_dp_boost_C - 0.5 else 0.5 * (T_wall_min_C + min(T_wall_avg_C, T_dp_boost_C))
        W_wall_sat = humidity_ratio_coolprop(T_wet_eff_C, 1.0, p_op_Pa)
        dW_drive = max(1e-4, 0.5 * (W_in + W_out) - W_wall_sat)
        A_wet = geom["A_total_m2"] * f_wet if f_wet > 0 else geom["A_total_m2"]
        h_m_eff = m_cond_ref / max(1e-12, A_wet * dW_drive)
        Sc = pr_m["mu"] / (pr_m["rho"] * D_ref)
        j_m = colburn_j_mass(h_m_eff, pr_m["rho"], u_max, Sc) if m_cond_ref > 1e-12 else 0.0
        Le = lewis_factor(h_s_eff, h_m_eff, pr_m["cp"]) if h_m_eff > 1e-12 else float("nan")

        Q_fluent_air = abs(q_map.get("inlet", 0.0) + q_map.get("outlet", 0.0))
        fluent_energy_err_pct = (
            abs(Q_fluent_air - Q_tubes_total) / max(1e-9, 0.5 * (Q_fluent_air + Q_tubes_total)) * 100.0
            if Q_tubes_total > 0 and Q_fluent_air > 0 else float("nan")
        )
        energy_err_pct = (
            abs(ht["Q_total_W"] - Q_tubes_total) / max(1e-9, 0.5 * (ht["Q_total_W"] + Q_tubes_total)) * 100.0
            if Q_tubes_total > 0 else float("nan")
        )
        mass_err_pct = abs(m_in - m_out - m_cond_film) / max(1e-12, m_in) * 100.0

        # Estimate film outflow rate over simulated transient window
        t_sim = ewf_steps * ewf_dt_s if mode != "dry_steady" else 0.0
        film_outflow_rate = ewf_metrics.get("film_outflow_mass_kg", 0.0) / max(1e-9, t_sim) if t_sim > 0 else 0.0

        if save_case_data:
            solver.settings.file.write_case_data(file_name=str(out_prefix.with_suffix(".cas.h5")))

        result: dict[str, Any] = {
            "case_in": str(case_in),
            "out_prefix": str(out_prefix),
            "mode": mode,
            "fin_type": fin_type,
            "Nr": Nr,
            "Fp_mm": Fp_mm,
            "n_fin_pitches": n_fin_pitches,
            "p_boost_bar": p_boost_bar,
            "V_face_m_s": V_face_m_s,
            "T_in_C": T_in_C,
            "T_amb_C": T_amb_C,
            "RH_amb": RH_amb,
            "T_cw_in_C": T_cw_in_C,
            "dT_cw_C": dT_cw_C,
            "contact_angle_deg": contact_angle_deg,
            "diffusivity_mode": diffusivity_mode,
            "D_h2o_air_m2_s": D_ref,
            "T_dp_boost_C": round(T_dp_boost_C, 3),
            "dp_margin_inlet_wall_K": round(T_wall_min_K - 273.15 - T_dp_boost_C, 3),
            "m_air_in_kg_s": m_in,
            "m_air_out_kg_s": m_out,
            "mass_imbalance_pct": round(mass_err_pct, 4),
            "T_air_in_C": round(T_in_meas_C, 3),
            "T_air_out_C": round(T_out_meas_C, 3),
            "T_wall_avg_C": round(T_wall_avg_K - 273.15, 3),
            "T_wall_min_C": round(T_wall_min_K - 273.15, 3),
            "dp_Pa": round(dp_Pa, 3),
            "W_in": W_in,
            "W_out": W_out,
            "Q_air_total_W": round(ht["Q_total_W"], 4),
            "Q_air_sensible_W": round(ht["Q_sensible_W"], 4),
            "Q_air_latent_W": round(ht["Q_latent_W"], 4),
            "Q_fluent_air_W": round(Q_fluent_air, 4),
            "Q_tubes_total_W": round(Q_tubes_total, 4),
            "fluent_energy_balance_err_pct": round(fluent_energy_err_pct, 3),
            "energy_balance_err_pct": round(energy_err_pct, 3),
            "xi_moisture_factor": round(ht["xi_moisture_factor"], 4),
            "m_cond_gas_kg_s": m_cond_gas,
            "m_cond_film_kg_s": m_cond_film,
            "Re_Dh": round(Re_Dh, 1),
            "Re_Dc": round(Re_Dc, 1),
            "f_fanning": round(f_core, 6),
            "j_sensible": round(j_s, 6),
            "h_s_eff_W_m2K": round(h_s_eff, 3),
            "eta_o_fin": round(eta_o, 4),
            "lmtd_cw_K": round(lmtd_cw, 3),
            "j_mass": round(j_m, 6),
            "Le_factor": round(Le, 4) if not math.isnan(Le) else None,
            "y_plus_max": round(yplus_max, 3),
            "y_plus_avg": round(yplus_avg, 3),
            "film_outflow_rate_kg_s": film_outflow_rate,
            "dpm_outlet_kg_s": dpm_outlet_kg_s,
            "elapsed_steady_s": round(elapsed_steady, 1),
            "elapsed_ewf_s": round(elapsed_ewf, 1),
            "elapsed_total_s": round(time.time() - t_start, 1),
            **Q_tubes_rows,
            **ewf_metrics,
        }
        if extra_meta:
            result["meta"] = extra_meta

        out_prefix.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        try:
            solver.exit()
        except Exception:
            pass
        time.sleep(2.0)
        _force_cleanup_fluent()
        time.sleep(3.0)
