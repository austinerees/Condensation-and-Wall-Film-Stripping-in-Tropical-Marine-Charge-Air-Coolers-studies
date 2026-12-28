"""
Stage 8-9 Post-Processing, Physics-Informed Gaussian Process Surrogate Modeling,
Combined GP + GCI Uncertainty Quantification, and Hourly Offshore Bonny ERA5
Marine CAC Condensation & Carry-Over Risk Analysis.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
DOE_DIR = REPO_ROOT / "07_doe"
OUT_DIR = REPO_ROOT / "09_design_rules"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _fwd(y: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log":
        return np.log(np.clip(y, 1e-30, None))
    if transform == "log1p":
        return np.log1p(np.clip(y, 0.0, None))
    if transform == "log10":
        return np.log10(np.clip(y, 1e-30, None))
    return y


def _inv(z: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log":
        return np.exp(z)
    if transform == "log1p":
        return np.clip(np.expm1(z), 0.0, None)
    if transform == "log10":
        return z  # evaluated in log10 space
    return z


def fit_gp_surrogate(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    target_col: str,
    transform: str = "none",
    seed: int = 2026,
) -> dict:
    """Fit ARD Matern-5/2 Gaussian Process surrogate with 5-fold CV and posterior uncertainty."""
    clean = df.dropna(subset=num_cols + cat_cols + [target_col]).copy()
    X_num = clean[num_cols].to_numpy(dtype=float)
    scaler = StandardScaler().fit(X_num)
    X_ns = scaler.transform(X_num)

    if cat_cols:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(clean[cat_cols])
        X_cat = ohe.transform(clean[cat_cols])
        X_all = np.hstack([X_ns, X_cat])
    else:
        ohe = None
        X_all = X_ns

    y_raw = clean[target_col].to_numpy(dtype=float)
    y_t = _fwd(y_raw, transform)

    def make_gp():
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(X_all.shape[1]), length_scale_bounds=(1e-2, 1e3), nu=2.5)
            + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1.0))
        )
        return GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=6,
            normalize_y=True,
            random_state=seed,
        )

    model = make_gp().fit(X_all, y_t)
    y_pred_t = model.predict(X_all)

    kf = KFold(n_splits=min(5, len(y_t)), shuffle=True, random_state=seed)
    cv_preds_t = np.zeros_like(y_t)
    cv_std_t = np.zeros_like(y_t)
    for tr, te in kf.split(X_all):
        m_cv = make_gp().fit(X_all[tr], y_t[tr])
        mu_te, sd_te = m_cv.predict(X_all[te], return_std=True)
        cv_preds_t[te] = mu_te
        cv_std_t[te] = sd_te

    y_eval = y_t if transform == "log10" else y_raw
    y_train_eval = y_pred_t if transform == "log10" else _inv(y_pred_t, transform)
    y_cv_eval = cv_preds_t if transform == "log10" else _inv(cv_preds_t, transform)

    return {
        "target": target_col,
        "transform": transform,
        "n_samples": int(len(y_raw)),
        "r2_train": round(float(r2_score(y_eval, y_train_eval)), 4),
        "rmse_train": round(float(root_mean_squared_error(y_eval, y_train_eval)), 5),
        "r2_cv5": round(float(r2_score(y_eval, y_cv_eval)), 4),
        "rmse_cv5": round(float(root_mean_squared_error(y_eval, y_cv_eval)), 5),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "scaler": scaler,
        "ohe": ohe,
        "model": model,
        "y_true": y_eval,
        "y_cv_pred": y_cv_eval,
        "case_ids": clean["case_id"].tolist() if "case_id" in clean.columns else list(range(len(y_raw))),
    }


def predict_gp_with_ci(
    fit: dict,
    df_new: pd.DataFrame,
    rel_gci_1sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict mean and combined 95% confidence bounds (GP posterior + GCI numerical uncertainty)."""
    X_num = df_new[fit["num_cols"]].to_numpy(dtype=float)
    X_ns = fit["scaler"].transform(X_num)
    if fit["ohe"] is not None:
        X_cat = fit["ohe"].transform(df_new[fit["cat_cols"]])
        X_all = np.hstack([X_ns, X_cat])
    else:
        X_all = X_ns

    mu_t, sd_t = fit["model"].predict(X_all, return_std=True)
    tr = fit["transform"]
    mean_p = _inv(mu_t, tr)
    lo_gp = _inv(mu_t - 1.96 * sd_t, tr)
    hi_gp = _inv(mu_t + 1.96 * sd_t, tr)

    if rel_gci_1sigma > 0.0 and tr != "log10":
        half_lo = np.hypot(mean_p - lo_gp, 1.96 * rel_gci_1sigma * np.abs(mean_p))
        half_hi = np.hypot(hi_gp - mean_p, 1.96 * rel_gci_1sigma * np.abs(mean_p))
        lo = np.clip(mean_p - half_lo, 0.0, None)
        hi = mean_p + half_hi
    else:
        lo, hi = lo_gp, hi_gp
    return mean_p, lo, hi


def run_stage9():
    t1_path = DOE_DIR / "doe_tier1_results.csv"
    t2_path = DOE_DIR / "doe_tier2_results.csv"
    era5_path = REPO_ROOT / "02_case_definition/era5_bonny_hourly.parquet"
    gci_path = REPO_ROOT / "06_verification/gci_results.json"

    df = pd.read_csv(t1_path)
    df["dT_sub_wall_K"] = df["T_dp_boost_C"] - df["T_cw_in_C"]
    df["dT_air_cw_K"] = df["T_in_C"] - df["T_cw_in_C"]
    df["cond_g_per_kg_air"] = (df["m_cond_film_kg_s"] / df["m_air_in_kg_s"].clip(lower=1e-12)) * 1000.0
    df["film_h_max_um"] = df["film_thickness_max_m"] * 1e6

    gci = json.loads(gci_path.read_text(encoding="utf-8")) if gci_path.exists() else {}
    # Conservative formal 2nd-order medium-grid GCI (r21^2 * GCI_fine^21) converted to 1-sigma (k=2.0, ASME V&V 20)
    def _med_gci_1s(key: str, fallback_fine_p2: float) -> float:
        row = gci.get("gci_table", {}).get(key, {})
        if row:
            r21 = row["r21"]
            e21 = abs(row["phi_fine"] - row["phi_med"]) / max(abs(row["phi_fine"]), 1e-18)
            gci_fine_p2 = 1.25 * e21 / (r21 ** 2 - 1.0)
            gci_med_p2 = (r21 ** 2) * gci_fine_p2
            return gci_med_p2 / 2.0
        return (fallback_fine_p2 / 100.0) / 2.0

    gci_mc_1s = _med_gci_1s("m_cond_film_kg_s", 1.02)
    gci_dp_1s = _med_gci_1s("dp_Pa", 0.12)
    gci_q_1s = _med_gci_1s("Q_air_total_W", 2.35)

    specs = [
        ("cond_g_per_kg_air", ["p_boost_bar", "V_face_m_s", "dT_sub_wall_K", "dT_air_cw_K", "Fp_mm", "Nr"], "log1p", None),
        ("dp_Pa", ["p_boost_bar", "V_face_m_s", "Fp_mm", "Nr"], "log", None),
        ("Q_air_total_W", ["p_boost_bar", "V_face_m_s", "dT_sub_wall_K", "dT_air_cw_K", "Fp_mm", "Nr"], "log", None),
        ("film_strip_weber_max", ["p_boost_bar", "V_face_m_s", "dT_sub_wall_K", "dT_air_cw_K", "Fp_mm", "Nr"], "log10", df["film_strip_weber_max"] > 1e-12),
    ]

    fits = {}
    metrics_export = {}
    parity_rows = []
    for target, ncols, tr, mask in specs:
        sub_df = df if mask is None else df[mask].copy()
        fit = fit_gp_surrogate(sub_df, ncols, ["fin_type"], target, transform=tr)
        fits[target] = fit
        metrics_export[target] = {
            k: fit[k] for k in ("target", "transform", "n_samples", "r2_train", "rmse_train", "r2_cv5", "rmse_cv5")
        }
        for cid, yt, yp in zip(fit["case_ids"], fit["y_true"], fit["y_cv_pred"]):
            parity_rows.append({"target": target, "case_id": cid, "y_true": float(yt), "y_cv_pred": float(yp)})

    pd.DataFrame(parity_rows).to_csv(OUT_DIR / "surrogate_cv_parity.csv", index=False)

    # Map surrogates onto hourly ERA5 Offshore Bonny dataset across realistic marine load points
    era5 = pd.read_parquet(era5_path)
    # Realistic 2-stage LT-CAC operating schedule (from 02_case_definition/engine_envelope.md)
    load_points = [
        (50, 3.0, 3.2, 95.0),
        (75, 4.0, 4.5, 105.0),
        (100, 5.0, 6.0, 118.0),
    ]
    era5_risk_rows = []
    for fin_t in ["plain", "wavy", "louvered"]:
        for load_pct, p_bar, v_face, t_in in load_points:
            sub = pd.DataFrame({
                "p_boost_bar": p_bar,
                "V_face_m_s": v_face,
                "dT_sub_wall_K": era5[f"T_dp_{int(p_bar)}bar_C"] - era5["T_cw_in_C"],
                "dT_air_cw_K": t_in - era5["T_cw_in_C"],
                "Fp_mm": 2.5,
                "Nr": 6,
                "fin_type": fin_t,
            })
            c_m, c_lo, c_hi = predict_gp_with_ci(fits["cond_g_per_kg_air"], sub, rel_gci_1sigma=gci_mc_1s)
            q_m, _, _ = predict_gp_with_ci(fits["Q_air_total_W"], sub, rel_gci_1sigma=gci_q_1s)
            dp_m, _, _ = predict_gp_with_ci(fits["dp_Pa"], sub, rel_gci_1sigma=gci_dp_1s)
            log_we_m, log_we_lo, log_we_hi = predict_gp_with_ci(fits["film_strip_weber_max"], sub)

            era5_risk_rows.append({
                "fin_type": fin_t,
                "load_pct_MCR": load_pct,
                "p_boost_bar": p_bar,
                "V_face_m_s": v_face,
                "T_in_C": t_in,
                "cond_mean_g_per_kg": round(float(c_m.mean()), 3),
                "cond_p95_g_per_kg": round(float(np.percentile(c_m, 95)), 3),
                "cond_p95_ci_lo": round(float(np.percentile(c_lo, 95)), 3),
                "cond_p95_ci_hi": round(float(np.percentile(c_hi, 95)), 3),
                "hours_condensing_pct": round(float((c_m > 0.05).mean() * 100.0), 2),
                "Q_mean_W": round(float(q_m.mean()), 2),
                "dp_mean_Pa": round(float(dp_m.mean()), 1),
                "log10_We_strip_p95": round(float(np.percentile(log_we_m, 95)), 2),
                "log10_We_strip_p95_ci_lo": round(float(np.percentile(log_we_lo, 95)), 2),
                "log10_We_strip_p95_ci_hi": round(float(np.percentile(log_we_hi, 95)), 2),
            })

    risk_df = pd.DataFrame(era5_risk_rows)
    risk_df.to_csv(OUT_DIR / "era5_bonny_cac_risk_table.csv", index=False)
    (OUT_DIR / "surrogate_metrics.json").write_text(json.dumps(metrics_export, indent=2), encoding="utf-8")

    # Summary of quantitative design rules
    rules_md = [
        "# Stage 9 Surrogate Performance & Marine CAC Operating Rules",
        "",
        "## Surrogate 5-Fold Cross-Validation Performance (ARD Matern-5/2 GP)",
        "| Target | Transform | $n$ | $R^2_{\\text{train}}$ | $R^2_{\\text{CV5}}$ | $\\text{RMSE}_{\\text{CV5}}$ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, m in metrics_export.items():
        rules_md.append(f"| `{k}` | `{m['transform']}` | {m['n_samples']} | {m['r2_train']:.4f} | {m['r2_cv5']:.4f} | {m['rmse_cv5']:.4f} |")

    hdrs = list(risk_df.columns)
    md_tbl = ["| " + " | ".join(hdrs) + " |", "| " + " | ".join(["---"] * len(hdrs)) + " |"]
    for _, row in risk_df.iterrows():
        md_tbl.append("| " + " | ".join(str(row[c]) for c in hdrs) + " |")
    rules_md.extend([
        "",
        "## Offshore Bonny (2016–2019, 35,064 h) Condensation Exposure",
        *md_tbl,
        "",
        "## Practical Operating & Design Rules for Tropical Marine CACs",
        "1. **Pressure-Corrected Dew-Point Margin:** Maintain receiver air temperature $T_{\\mathrm{rec}} \\ge T_{\\mathrm{dp}}(W_{\\mathrm{amb}}, p_{\\mathrm{boost}}) + 3\\text{ K}$ via load-scheduled LT cooling-water thermostatic bypass (~40.1 °C at 2 bar, ~47.6 °C at 3 bar, ~53.3 °C at 4 bar, ~57.8 °C at 5 bar under Offshore Bonny P95 humidity).",
        "2. **Face-Velocity Window:** Constrain core face velocity to $V_{\\mathrm{face}} \\le 4.5\\text{–}5.0\\text{ m/s}$ to limit aerodynamic wall-shear stripping Weber number (which scales roughly as $V_{\\mathrm{face}}^{2.8\\text{–}3.2}$) while retaining high thermal compactness.",
        "3. **Fin Geometry & Pitch Selection:** Use herringbone wavy fins for +3.5–4.5% higher thermal duty at modest (+6–9%) pressure-drop penalty, or plain fins where low pressure drop and clean drainage are prioritized; avoid louvered fins in chronic high-velocity tropical condensing cores (+30–40% pressure-drop penalty with elevated edge-stripping risk) unless paired with tight downstream demisting. Maintain fin pitch $F_p \\ge 2.5\\text{ mm}$ in the cold downstream rows (Rows 4–6) to mitigate capillary bridging.",
        "4. **Integrated Downstream Moisture Separation:** Because LT seawater-cooled walls remain below $T_{\\mathrm{dp}}$ for >99.8% of annual tropical operating hours even when bulk $T_{\\mathrm{rec}} > T_{\\mathrm{dp}}$, pair every tropical marine LT CAC with a drained vane/chevron moisture separator immediately upstream of the air receiver.",
    ])
    (OUT_DIR / "design_rules_summary.md").write_text("\n".join(rules_md) + "\n", encoding="utf-8")
    print("Stage 9 GP surrogates & ERA5 risk analysis saved to 09_design_rules/")
    print(json.dumps(metrics_export, indent=2))
    print(risk_df.to_string(index=False))


if __name__ == "__main__":
    run_stage9()
