"""
Direct HDF5 (netCDF4) 3-D Wall-Film & Row-by-Row Condensation Extractor for ANSYS Fluent .cas.h5/.dat.h5.

Extracts exact face centroids, wall temperatures, Eulerian film thickness, condensation mass source,
and wall shear across all CHT film zones directly from saved Tier-2 showcase cases (T2_02, T2_06, T2_10, T2_13),
proving Hypothesis H1 quantitatively and exporting spatial fin-surface datasets for Fig. 5 and Fig. 9.
"""
from __future__ import annotations

import json
from pathlib import Path

import netCDF4
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "07_doe/results"
OUT_DIR = REPO_ROOT / "08_postprocessing"


def extract_case_film_faces(cas_path: Path, dat_path: Path, Pl_m: float = 0.026, Nr: int = 6) -> dict:
    dc = netCDF4.Dataset(str(cas_path), "r")
    dd = netCDF4.Dataset(str(dat_path), "r")
    try:
        m1 = dc["meshes"]["1"]
        coord_key = list(m1["nodes"]["coords"].variables.keys())[0]
        coords = np.asarray(m1["nodes"]["coords"][coord_key][:], dtype=float)

        fn_grp = m1["faces"]["nodes"]["1"]
        nnodes = np.asarray(fn_grp["nnodes"][:], dtype=np.int64)
        nodes_var = fn_grp["nodes"]
        offsets = np.zeros(len(nnodes) + 1, dtype=np.int64)
        np.cumsum(nnodes, out=offsets[1:])

        def section_centroids_areas(fmin: int, fmax: int) -> tuple[np.ndarray, np.ndarray]:
            n_f = fmax - fmin + 1
            i0 = fmin - 1
            o0 = int(offsets[i0])
            o1 = int(offsets[i0 + n_f])
            # Read in chunks <= 500k to avoid netCDF4 large-read buffer limits
            chunks = []
            pos = o0
            while pos < o1:
                nxt = min(pos + 500_000, o1)
                chunks.append(np.asarray(nodes_var[pos:nxt], dtype=np.int64) - 1)
                pos = nxt
            nd_slice = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
            cents = np.empty((n_f, 3), dtype=float)
            areas = np.empty(n_f, dtype=float)
            for k in range(n_f):
                fid = i0 + k
                s0 = int(offsets[fid] - o0)
                s1 = int(offsets[fid + 1] - o0)
                p = coords[nd_slice[s0:s1]]
                c = p.mean(axis=0)
                cents[k] = c
                p_next = np.roll(p, -1, axis=0)
                areas[k] = 0.5 * np.linalg.norm(np.cross(p - c, p_next - c).sum(axis=0))
            return cents, areas

        p1f = dd["results"]["1"]["phase-1"]["faces"]

        def load_field_by_span(field_name: str) -> dict[tuple[int, int], np.ndarray]:
            out = {}
            if field_name not in p1f.groups:
                return out
            grp = p1f[field_name]
            for vk in grp.variables.keys():
                v = grp[vk]
                span = (int(v.getncattr("minId")), int(v.getncattr("maxId")))
                out[span] = np.asarray(v[:], dtype=float)
            return out

        f_h = load_field_by_span("SV_EFILM_HEIGHT")
        f_m = load_field_by_span("SV_EFILM_VAPOR_MASS_SRC")
        f_t = load_field_by_span("SV_EFILM_T")
        f_tw = load_field_by_span("SV_WALL_T_INNER")
        f_sh = load_field_by_span("SV_WALL_SHEAR")

        all_x, all_y, all_z, all_a = [], [], [], []
        all_h, all_m, all_t, all_sh = [], [], [], []
        for span, h_arr in sorted(f_h.items()):
            fmin, fmax = span
            cents, areas = section_centroids_areas(fmin, fmax)
            all_x.append(cents[:, 0])
            all_y.append(cents[:, 1])
            all_z.append(cents[:, 2])
            all_a.append(areas)
            all_h.append(h_arr)
            all_m.append(f_m.get(span, np.zeros_like(h_arr)))
            t_arr = f_tw.get(span, f_t.get(span, np.full_like(h_arr, np.nan)))
            all_t.append(t_arr)
            sh_arr = f_sh.get(span, np.zeros_like(h_arr))
            if sh_arr.ndim == 2:
                sh_arr = np.linalg.norm(sh_arr, axis=1)
            all_sh.append(sh_arr)

        x = np.concatenate(all_x)
        y = np.concatenate(all_y)
        z = np.concatenate(all_z)
        area = np.concatenate(all_a)
        h = np.concatenate(all_h)
        m_src = np.concatenate(all_m)
        t_k = np.concatenate(all_t)
        shear = np.concatenate(all_sh)

        jmeta = json.loads(cas_path.with_suffix("").with_suffix(".json").read_text(encoding="utf-8"))
        m_ref = jmeta["m_cond_film_kg_s"]
        s_raw = abs(m_src.sum())
        s_area = abs((m_src * area).sum())
        if abs(s_raw - m_ref) <= abs(s_area - m_ref):
            m_face = np.clip(-m_src, 0.0, None) if m_src.sum() < 0 else np.clip(m_src, 0.0, None)
            src_mode = "per_face_kg_s"
        else:
            m_face = np.clip(-m_src * area, 0.0, None) if (m_src * area).sum() < 0 else np.clip(m_src * area, 0.0, None)
            src_mode = "flux_kg_m2_s"

        t_dp_C = jmeta["T_dp_boost_C"]
        tot_m_cond = float(m_face.sum())
        rows_summary = []
        for r in range(1, Nr + 1):
            x0, x1 = (r - 1) * Pl_m, r * Pl_m
            if r == 1:
                mask = (x >= -1e-4) & (x < x1)
            elif r == Nr:
                mask = (x >= x0) & (x <= Nr * Pl_m + 1e-4)
            else:
                mask = (x >= x0) & (x < x1)
            a_r = area[mask]
            a_tot_r = float(a_r.sum())
            tw_c = t_k[mask] - 273.15
            m_r = float(m_face[mask].sum())
            h_r = h[mask]
            wet_frac = float(a_r[h_r > 1e-9].sum() / max(a_tot_r, 1e-15) * 100.0)
            sub_dp_frac = float(a_r[tw_c < t_dp_C].sum() / max(a_tot_r, 1e-15) * 100.0)
            rows_summary.append({
                "row": r,
                "T_wall_avg_C": round(float(np.average(tw_c, weights=a_r)), 2) if a_tot_r > 0 else None,
                "T_wall_min_C": round(float(tw_c.min()), 2) if len(tw_c) else None,
                "T_wall_below_Tdp_area_pct": round(sub_dp_frac, 1),
                "wetted_area_pct": round(wet_frac, 1),
                "m_cond_mg_s": round(m_r * 1e6, 4),
                "cond_share_pct": round(m_r / max(tot_m_cond, 1e-18) * 100.0, 2),
                "h_film_avg_um": round(float(np.average(h_r, weights=a_r)) * 1e6, 4) if a_tot_r > 0 else 0.0,
                "h_film_max_um": round(float(h_r.max()) * 1e6, 3) if len(h_r) else 0.0,
                "wall_shear_avg_Pa": round(float(np.average(shear[mask], weights=a_r)), 2) if a_tot_r > 0 else 0.0,
            })

        return {
            "case_id": jmeta["case_id"],
            "fin_type": jmeta["fin_type"],
            "p_boost_bar": jmeta["p_boost_bar"],
            "V_face_m_s": jmeta["V_face_m_s"],
            "T_dp_boost_C": round(t_dp_C, 2),
            "m_cond_ref_mg_s": round(m_ref * 1e6, 4),
            "m_cond_extracted_mg_s": round(tot_m_cond * 1e6, 4),
            "src_mode": src_mode,
            "n_film_faces": int(len(x)),
            "rows": rows_summary,
            "arrays": {
                "x": x, "y": y, "z": z, "area": area,
                "h_um": h * 1e6, "T_C": t_k - 273.15, "m_face": m_face, "shear": shear,
            },
        }
    finally:
        dc.close()
        dd.close()


def main():
    cases = ["T2_02", "T2_06", "T2_10", "T2_13"]
    summary = {}
    npz_data = {}
    for cid in cases:
        cas = RES_DIR / f"{cid}.cas.h5"
        dat = RES_DIR / f"{cid}.dat.h5"
        if not (cas.exists() and dat.exists()):
            continue
        res = extract_case_film_faces(cas, dat)
        arrs = res.pop("arrays")
        summary[cid] = res
        for k, v in arrs.items():
            npz_data[f"{cid}_{k}"] = v
        print(f"\n=== {cid} ({res['fin_type']}, p={res['p_boost_bar']} bar, V={res['V_face_m_s']} m/s, Tdp={res['T_dp_boost_C']} C) ===")
        print(f"  m_cond extracted={res['m_cond_extracted_mg_s']} vs ref={res['m_cond_ref_mg_s']} mg/s ({res['src_mode']}, n_faces={res['n_film_faces']})")
        for r in res["rows"]:
            print(f"  Row {r['row']}: Tw_avg={r['T_wall_avg_C']:5.2f} C (min={r['T_wall_min_C']:5.2f}), "
                  f"A<Tdp={r['T_wall_below_Tdp_area_pct']:5.1f}%, wet={r['wetted_area_pct']:5.1f}%, "
                  f"m_cond={r['m_cond_mg_s']:.4f} mg/s ({r['cond_share_pct']:5.1f}%), h_max={r['h_film_max_um']:.2f} um")

    (OUT_DIR / "rowwise_condensation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "field_slices.npz", **npz_data)
    print("\nSaved 08_postprocessing/rowwise_condensation_summary.json and field_slices.npz")


if __name__ == "__main__":
    main()
