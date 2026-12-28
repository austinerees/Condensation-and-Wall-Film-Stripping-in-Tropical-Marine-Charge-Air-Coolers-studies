import math, random
from pathlib import Path
import gmsh

def build_cac_geometry(
    out_dir: Path,
    fin_type: str = "plain",      # "plain", "wavy", "louvered"
    Do_mm: float = 12.0,
    wall_mm: float = 1.0,
    Pt_mm: float = 30.0,
    Pl_mm: float = 26.0,
    Fp_mm: float = 2.5,
    tf_mm: float = 0.20,
    Nr: int = 6,
    n_fin_pitches: int = 1,       # 1 for unit channel, 3 for drainage study
    wave_amp_mm: float = 0.65,
    louver_angle_deg: float = 25.0,
    louver_pitch_mm: float = 2.2,
    louver_len_mm: float = 1.6,
) -> dict:
    """
    Parametric staggered fin-and-tube CAC LT-stage CAD generator (mm units for Fluent Meshing).
    Orientation: x = horizontal air flow, y = vertical fin height (gravity = -y), z = tube axis / fin pitch.
    Exports separate fluid.step and solid.step + combined assembly.step, plus analytic volume check.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Ro = Do_mm / 2.0
    Ri = Ro - wall_mm
    W_y = Pt_mm / 2.0             # staggered half-transverse pitch [0, Pt/2]
    L_core = Nr * Pl_mm
    x_in = -5.0 * Do_mm
    x_out = L_core + 10.0 * Do_mm
    H_z = n_fin_pitches * Fp_mm   # total z-height across n_fin_pitches (flat mid-gap planes at z=0 and z=H_z)

    # Staggered tube centers (half-tubes on y=0 for even rows 0,2,4... and on y=Pt/2 for odd rows 1,3,5...)
    tube_centers = []
    for r in range(Nr):
        cx = (r + 0.5) * Pl_mm
        cy = 0.0 if (r % 2 == 0) else W_y
        tube_centers.append((cx, cy))

    def make_fin_sheet_solid(z_mid: float):
        """Build 1 fin sheet centered at z_mid with analytic volume."""
        if fin_type == "plain":
            tag = gmsh.model.occ.addBox(0.0, 0.0, z_mid - tf_mm / 2.0, L_core, W_y, tf_mm)
            vol_pre_holes = L_core * W_y * tf_mm
            return [(3, tag)], vol_pre_holes

        elif fin_type == "wavy":
            # Herringbone triangular wave along x (2 half-waves per Pl_mm), constant vertical thickness tf_mm
            n_seg = 2 * Nr
            dx = L_core / n_seg
            pts_bot, pts_top = [], []
            for s in range(n_seg + 1):
                xs = s * dx
                dz = wave_amp_mm * (1.0 if (s % 2 == 1) else -1.0) * 0.5
                # Keep ends at x=0 and x=L_core centered at z_mid
                if s == 0 or s == n_seg:
                    dz = 0.0
                pts_bot.append(gmsh.model.occ.addPoint(xs, 0.0, z_mid + dz - tf_mm / 2.0))
                pts_top.append(gmsh.model.occ.addPoint(xs, 0.0, z_mid + dz + tf_mm / 2.0))
            lines = []
            for s in range(n_seg):
                lines.append(gmsh.model.occ.addLine(pts_bot[s], pts_bot[s + 1]))
            lines.append(gmsh.model.occ.addLine(pts_bot[-1], pts_top[-1]))
            for s in range(n_seg, 0, -1):
                lines.append(gmsh.model.occ.addLine(pts_top[s], pts_top[s - 1]))
            lines.append(gmsh.model.occ.addLine(pts_top[0], pts_bot[0]))
            cl = gmsh.model.occ.addCurveLoop(lines)
            surf = gmsh.model.occ.addPlaneSurface([cl])
            ext = gmsh.model.occ.extrude([(2, surf)], 0.0, W_y, 0.0)
            vols = [e for e in ext if e[0] == 3]
            # Exact volume: shear of rectangle of height tf_mm in z over length L_core * width W_y = L_core * W_y * tf_mm!
            return vols, L_core * W_y * tf_mm

        elif fin_type == "louvered":
            # Base fin sheet with louver strips between adjacent staggered rows (x between tube ODs)
            base = gmsh.model.occ.addBox(0.0, 0.0, z_mid - tf_mm / 2.0, L_core, W_y, tf_mm)
            base_vols = [(3, base)]
            vol_acc = L_core * W_y * tf_mm
            # Place 2 louver slots in each inter-row gap where y in [Ro+1.5, W_y-Ro-1.5]?
            # Wait: W_y=15, Ro=6 => middle lane around x = r*Pl_mm has y in [0, W_y] clear of tubes at r*Pl_mm!
            # Actually at x = (r+1)*Pl_mm (midway between row r and r+1), distance to tube centers is sqrt((Pl/2)^2 + 0) = 13 mm > Ro=6 mm!
            y_pad = 1.5
            w_louver_y = W_y - 2.0 * y_pad
            rad = math.radians(louver_angle_deg)
            tabs = []
            slots = []
            for r in range(Nr - 1):
                x_mid = (r + 1.0) * Pl_mm
                for off in [-louver_pitch_mm, 0.0, louver_pitch_mm]:
                    xc = x_mid + off
                    # Slot cut in base fin
                    sl = gmsh.model.occ.addBox(xc - louver_len_mm / 2.0, y_pad, z_mid - tf_mm / 2.0 - 0.05,
                                               louver_len_mm, w_louver_y, tf_mm + 0.10)
                    slots.append((3, sl))
                    # Tilted louver tab of same volume (louver_len_mm * w_louver_y * tf_mm)
                    tb = gmsh.model.occ.addBox(xc - louver_len_mm / 2.0, y_pad, z_mid - tf_mm / 2.0,
                                               louver_len_mm, w_louver_y, tf_mm)
                    gmsh.model.occ.rotate([(3, tb)], xc, y_pad + w_louver_y / 2.0, z_mid, 0, 1, 0, rad)
                    tabs.append((3, tb))
            cut_res, _ = gmsh.model.occ.cut(base_vols, slots, removeObject=True, removeTool=True)
            fused_res, _ = gmsh.model.occ.fuse(cut_res, tabs, removeObject=True, removeTool=True)
            return fused_res, vol_acc
        else:
            raise ValueError(f"Unknown fin_type: {fin_type}")

    # --- Build SOLID (all fin sheets + tube walls) ---
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    gmsh.model.add(f"cac_{fin_type}")

    fin_solids = []
    analytic_fin_vol = 0.0
    for fp_idx in range(n_fin_pitches):
        z_mid = (fp_idx + 0.5) * Fp_mm
        f_vols, f_v0 = make_fin_sheet_solid(z_mid)
        fin_solids.extend(f_vols)
        analytic_fin_vol += f_v0

    # Cut inner bores Ri from fins & fuse with tube walls (annulus Ri..Ro over z in [0, H_z])
    inner_bores = []
    tube_walls = []
    for cx, cy in tube_centers:
        bore = gmsh.model.occ.addCylinder(cx, cy, -1.0, 0, 0, H_z + 2.0, Ri)
        inner_bores.append((3, bore))
        t_out = gmsh.model.occ.addCylinder(cx, cy, 0.0, 0, 0, H_z, Ro)
        t_in = gmsh.model.occ.addCylinder(cx, cy, -0.5, 0, 0, H_z + 1.0, Ri)
        tw, _ = gmsh.model.occ.cut([(3, t_out)], [(3, t_in)], removeObject=True, removeTool=True)
        tube_walls.extend(tw)

    # Trim everything cleanly to bounding domain [0, L_core] x [0, W_y] x [0, H_z]
    dom_sol_clip = gmsh.model.occ.addBox(0.0, 0.0, 0.0, L_core, W_y, H_z)
    fin_holed, _ = gmsh.model.occ.cut(fin_solids, inner_bores, removeObject=True, removeTool=True)
    solid_raw, _ = gmsh.model.occ.fuse(fin_holed, tube_walls, removeObject=True, removeTool=True)
    solid_final, _ = gmsh.model.occ.intersect(solid_raw, [(3, dom_sol_clip)], removeObject=True, removeTool=True)

    # Build FLUID separately as box [x_in, x_out] x [0, W_y] x [0, H_z] minus solid_final and inner bores/outer tubes
    # First measure solid volume accurately
    gmsh.model.occ.synchronize()
    v_solid = sum(gmsh.model.occ.getMass(d, t) for d, t in solid_final)

    # Export solid.step (keep only solid_final temporarily, or build fluid in clean model)
    solid_step = out_dir / "solid.step"
    gmsh.write(str(solid_step))
    gmsh.finalize()

    # Analytic solid volume:
    # Each staggered row has 1 half-cylinder in [0, W_y]: area = 0.5 * pi * (Ro^2 - Ri^2), fin hole = 0.5 * pi * Ro^2 (inside Ro) or Ri^2!
    # Specifically, fin occupies Ro..L_core*W_y (each half-tube replaces fin thickness tf_mm inside Ro with tube wall):
    # V_solid_analytic = n_fin_pitches * tf_mm * (L_core * W_y - Nr * 0.5 * pi * Ro^2) + Nr * 0.5 * pi * (Ro^2 - Ri^2) * H_z
    n_half_tubes = Nr
    v_tube_wall_analytic = n_half_tubes * 0.5 * math.pi * (Ro**2 - Ri**2) * H_z
    v_fin_analytic = n_fin_pitches * tf_mm * (L_core * W_y - n_half_tubes * 0.5 * math.pi * Ro**2)
    v_solid_analytic = v_tube_wall_analytic + v_fin_analytic

    # --- Build FLUID in clean model by importing solid.step and subtracting solid + tube inner cores ---
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    gmsh.model.add(f"fluid_{fin_type}")

    fl_box = gmsh.model.occ.addBox(x_in, 0.0, 0.0, x_out - x_in, W_y, H_z)
    imported_sol = gmsh.model.occ.importShapes(str(solid_step))
    sol_vols = [e for e in imported_sol if e[0] == 3]
    cut_tools = list(sol_vols)
    for cx, cy in tube_centers:
        c_in = gmsh.model.occ.addCylinder(cx, cy, -1.0, 0, 0, H_z + 2.0, Ri)
        cut_tools.append((3, c_in))
    fluid_final, _ = gmsh.model.occ.cut([(3, fl_box)], cut_tools, removeObject=True, removeTool=True)
    gmsh.model.occ.synchronize()
    v_fluid = sum(gmsh.model.occ.getMass(d, t) for d, t in fluid_final)

    fluid_step = out_dir / "fluid.step"
    gmsh.write(str(fluid_step))
    gmsh.finalize()

    v_box_total = (x_out - x_in) * W_y * H_z
    v_bores_analytic = n_half_tubes * 0.5 * math.pi * (Ri**2) * H_z
    v_fluid_analytic = v_box_total - v_solid_analytic - v_bores_analytic

    err_solid_pct = abs(v_solid - v_solid_analytic) / v_solid_analytic * 100.0
    err_fluid_pct = abs(v_fluid - v_fluid_analytic) / v_fluid_analytic * 100.0
    return {
        "fin_type": fin_type, "Nr": Nr, "Fp_mm": Fp_mm, "n_fin_pitches": n_fin_pitches,
        "v_solid_cad": v_solid, "v_solid_analytic": v_solid_analytic, "err_solid_pct": err_solid_pct,
        "v_fluid_cad": v_fluid, "v_fluid_analytic": v_fluid_analytic, "err_fluid_pct": err_fluid_pct,
        "fluid_step": str(fluid_step), "solid_step": str(solid_step),
    }

if __name__ == "__main__":
    # Gate 3 verification: 5 random DOE geometries + 1 multi-fin-pitch drainage geometry
    rng = random.Random(2026)
    tests = [
        ("gate3_01_plain",    dict(fin_type="plain",    Fp_mm=2.5, Nr=6, n_fin_pitches=1)),
        ("gate3_02_wavy",     dict(fin_type="wavy",     Fp_mm=round(rng.uniform(2.0, 3.5), 2), Nr=rng.choice([4, 6, 8]), n_fin_pitches=1)),
        ("gate3_03_louvered", dict(fin_type="louvered", Fp_mm=round(rng.uniform(2.2, 3.5), 2), Nr=rng.choice([4, 6, 8]), n_fin_pitches=1)),
        ("gate3_04_plain_r",  dict(fin_type="plain",    Fp_mm=round(rng.uniform(2.0, 3.5), 2), Nr=rng.choice([4, 6, 10]), n_fin_pitches=1)),
        ("gate3_05_wavy_r",   dict(fin_type="wavy",     Fp_mm=round(rng.uniform(2.0, 3.5), 2), Nr=rng.choice([5, 7, 9]), n_fin_pitches=1)),
        ("gate3_06_drain3fp", dict(fin_type="plain",    Fp_mm=2.5, Nr=6, n_fin_pitches=3)),
    ]

    print("=== GATE 3 PARAMETRIC CAD VOLUME VERIFICATION ===")
    all_pass = True
    for name, kw in tests:
        res = build_cac_geometry(Path("03_geometry/gate3_tests") / name, **kw)
        ok = (res["err_solid_pct"] < 0.5) and (res["err_fluid_pct"] < 0.5)
        all_pass = all_pass and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name:18s} | type={res['fin_type']:8s} Nr={res['Nr']:2d} Fp={res['Fp_mm']:.2f} nFp={res['n_fin_pitches']} | "
              f"solid_err={res['err_solid_pct']:.4f}% | fluid_err={res['err_fluid_pct']:.4f}%")

    print("GATE 3 OVERALL:", "PASS" if all_pass else "FAIL")
