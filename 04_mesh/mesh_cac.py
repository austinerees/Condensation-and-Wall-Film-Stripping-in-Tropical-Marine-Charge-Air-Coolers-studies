import json, re, subprocess, time
from pathlib import Path
import gmsh
import ansys.fluent.core as pyfluent


def _force_cleanup_fluent() -> None:
    for img in ("fl_mpi2520.exe", "fl2520.exe", "cx2520.exe", "fluent.exe", "mpiexec.exe", "hydra_pmi_proxy.exe"):
        subprocess.run(["taskkill", "/F", "/IM", img], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

def make_unfrag_assembly(cad_dir: Path) -> Path:
    cad_dir = Path(cad_dir).resolve()
    asm_step = cad_dir / "assembly_unfrag.step"
    if asm_step.exists():
        return asm_step
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    gmsh.model.add("asm_unfrag")
    gmsh.model.occ.importShapes(str(cad_dir / "fluid.step"))
    gmsh.model.occ.importShapes(str(cad_dir / "solid.step"))
    gmsh.model.occ.synchronize()
    gmsh.write(str(asm_step))
    gmsh.finalize()
    return asm_step

def get_zone_bboxes(meshing, zone_ids):
    buf = []
    cb_id = meshing.transcript.register_callback(buf.append)
    if not meshing.transcript.is_streaming:
        meshing.transcript.start(write_to_stdout=False)
    bboxes = {}
    try:
        for fid in zone_ids:
            start_idx = len(buf)
            meshing.tui.boundary.compute_bounding_box(fid)
            chunk = ""
            for _ in range(30):
                chunk = "\n".join(buf[start_idx:])
                if "bounding box dimensions" in chunk:
                    break
                time.sleep(0.05)
            m_bb = re.search(r"bounding box dimensions\s+\(\(([^)]+)\)\s+\(([^)]+)\)\)", chunk)
            if m_bb:
                p1 = [float(v) for v in m_bb.group(1).split()]
                p2 = [float(v) for v in m_bb.group(2).split()]
                bboxes[fid] = (p1[0], p1[1], p1[2], p2[0], p2[1], p2[2])
    finally:
        meshing.transcript.unregister_callback(cb_id)
    return bboxes

def mesh_cac_case(
    cad_dir: Path,
    out_cas: Path,
    Nr: int = 6, Pl: float = 26.0, Pt: float = 30.0, Do: float = 12.0, Di: float = 10.0, Fp: float = 2.5, n_fin_pitches: int = 1,
    min_size: float = 0.065, max_size: float = 1.2, face_size: float = 0.45, growth_rate: float = 1.2, cells_per_gap: float = 3.0, curvature_angle: float = 18.0, size_functions: str = "Curvature & Proximity",
    n_prism: int = 12, first_height: float = 0.015, prism_rate: float = 1.2,
    up_mult: float = 5.0, down_mult: float = 10.0,
) -> dict:
    asm_step = make_unfrag_assembly(cad_dir)
    out_cas = Path(out_cas).resolve()
    out_cas.parent.mkdir(parents=True, exist_ok=True)
    Ri = Di / 2.0
    x_in, x_out = -up_mult * Do, Nr * Pl + down_mult * Do
    W_y, H_z = Pt / 2.0, n_fin_pitches * Fp
    tube_centers = [((r + 0.5) * Pl, 0.0 if (r % 2 == 0) else W_y) for r in range(Nr)]

    t0 = time.time()
    meshing = None
    for _attempt in range(3):
        try:
            meshing = pyfluent.launch_fluent(
                product_version=pyfluent.FluentVersion.v252,
                precision="double",
                processor_count=2,
                mode="meshing",
                ui_mode="no_gui",
                start_timeout=180,
            )
            break
        except Exception as _ex:
            if _attempt == 2:
                raise
            print(f"[WARN] Fluent Meshing launch attempt {_attempt + 1} failed ({_ex}); retrying in 15s...", flush=True)
            time.sleep(15.0)
    try:
        wf = meshing.watertight()
        imp = wf.import_geometry
        imp.import_type.set_state("Single File")
        imp.file_name.set_state(str(asm_step))
        imp.length_unit.set_state("mm")
        imp()

        sm = wf.create_surface_mesh
        sm.separation_required.set_state("Yes")
        sm.separation_angle.set_state(40.0)
        sm.cfd_surface_mesh_controls.min_size.set_state(min_size)
        sm.cfd_surface_mesh_controls.max_size.set_state(max_size)
        sm.cfd_surface_mesh_controls.cells_per_gap.set_state(cells_per_gap)
        sm.cfd_surface_mesh_controls.growth_rate.set_state(growth_rate)
        sm.cfd_surface_mesh_controls.curvature_normal_angle.set_state(curvature_angle)
        sm.cfd_surface_mesh_controls.auto_create_scoped_sizing.set_state(False)
        if size_functions in sm.cfd_surface_mesh_controls.size_functions.allowed_values():
            sm.cfd_surface_mesh_controls.size_functions.set_state(size_functions)
        sm()

        dg = wf.describe_geometry
        dg.setup_type.set_state("The geometry consists of both fluid and solid regions and/or voids")
        dg.capping_required.set_state("No")
        dg.invoke_share_topology.set_state("Yes")
        dg()
        st = wf.apply_share_topology
        st.surface_mesh_preferences.set_volume_mesh_max_size.set_state("yes")
        st.surface_mesh_preferences.volume_mesh_max_size.set_state(max_size)
        st()

        mu = meshing.meshing_utilities
        obj = [o for o in mu.get_all_objects() if not o.startswith("origin-")][-1]
        fids = mu.get_face_zones_of_object(object_name=obj)
        bbs = get_zone_bboxes(meshing, fids)

        tol = 0.08
        sym_idx, fin_end_idx, cht_idx = 0, 0, 0
        ub_names, ub_types = [], []
        for fid, bb in sorted(bbs.items()):
            xmin, ymin, zmin, xmax, ymax, zmax = bb
            cx_bb = 0.5 * (xmin + xmax)
            if abs(xmin - x_in) < tol and abs(xmax - x_in) < tol:
                new_n, btype = "inlet", "velocity-inlet"
            elif abs(xmin - x_out) < tol and abs(xmax - x_out) < tol:
                new_n, btype = "outlet", "pressure-outlet"
            elif (abs(ymin) < tol and abs(ymax) < tol) or (abs(ymin - W_y) < tol and abs(ymax - W_y) < tol) or \
                 (abs(zmin) < tol and abs(zmax) < tol) or (abs(zmin - H_z) < tol and abs(zmax - H_z) < tol):
                sym_idx += 1
                new_n, btype = f"sym_{sym_idx:02d}", "symmetry"
            else:
                matched_row = None
                for r_i, (tx, ty) in enumerate(tube_centers, 1):
                    if abs(cx_bb - tx) < 0.5 and abs(xmax - xmin - 2.0 * Ri) < 0.5 and abs(zmax - zmin - H_z) < 0.5:
                        matched_row = r_i
                        break
                if matched_row is not None:
                    new_n, btype = f"tube_inner_r{matched_row}", "wall"
                elif (abs(xmin) < tol and abs(xmax) < tol) or (abs(xmin - Nr * Pl) < tol and abs(xmax - Nr * Pl) < tol):
                    fin_end_idx += 1
                    new_n, btype = f"fin_end_{fin_end_idx:02d}", "wall"
                else:
                    cht_idx += 1
                    new_n, btype = f"wall_cht_{cht_idx:02d}", "wall"
            mu.rename_face_zone(zone_id=fid, new_name=new_n)
            meshing.tui.boundary.manage.type([new_n], btype)
            ub_names.append(new_n)
            ub_types.append(btype)

        ub = wf.update_boundaries
        ub.selection_type.set_state("zone")
        ub.boundary_zone_list.set_state(ub_names)
        ub.boundary_zone_type_list.set_state(ub_types)
        ub()

        ur = wf.update_regions
        regs = mu.get_regions(object_name=obj)
        reg_vols = {r: (mu.get_region_volume(object_name=obj, region_name=r)[0] if isinstance(mu.get_region_volume(object_name=obj, region_name=r), list) else mu.get_region_volume(object_name=obj, region_name=r)) for r in regs}
        r_sorted = sorted(regs, key=lambda r: -reg_vols[r])
        ur.region_name_list.set_state(r_sorted)
        ur.region_type_list.set_state(["fluid", "solid"] + ["dead"] * max(0, len(r_sorted) - 2))
        ur()

        bl = wf.add_boundary_layer
        bl.offset_method_type.set_state("uniform")
        bl.number_of_layers.set_state(n_prism)
        bl.first_height.set_state(first_height)
        bl.rate.set_state(prism_rate)
        bl.local_prism_preferences.ignore_boundary_layers.set_state("no")
        bl.add_child_and_update()

        vm = wf.create_volume_mesh
        vm.volume_fill.set_state("poly-hexcore")
        vm.mesh_solid_regions.set_state(True)
        vm.volume_mesh_preferences.poly_in_solids.set_state("no")
        vm.prism_layers.set_state(True)
        vm.offset_method_type.set_state("uniform")
        vm.number_of_layers.set_state(n_prism)
        vm.first_height.set_state(first_height)
        vm.rate.set_state(prism_rate)
        vm.prism_preferences.ignore_inflation.set_state("no")
        vm.volume_fill_controls.hex_max_cell_length.set_state(max_size)
        vm()

        q_lim = mu.get_cell_quality_limits()
        try:
            # Smooth any low-ortho cells (e.g. acute louver root corners) before switching to solver
            meshing.tui.mesh.auto_node_move("*", "*", "0.15", "50", "0", "yes", "3")
        except Exception:
            pass
        solver = meshing.switch_to_solver()

        # Clean up OpenCASCADE STEP translator zone names for readable Fluent & Workbench GUI inspection
        try:
            # Rename cell zones (fluid_air, solid_hx)
            fl_zones = list(solver.settings.setup.cell_zone_conditions.fluid.keys())
            if len(fl_zones) == 1 and fl_zones[0] != "fluid_air":
                solver.tui.define.boundary_conditions.zone_name(fl_zones[0], "fluid_air")
            sol_zones = list(solver.settings.setup.cell_zone_conditions.solid.keys())
            if len(sol_zones) == 1 and sol_zones[0] != "solid_hx":
                solver.tui.define.boundary_conditions.zone_name(sol_zones[0], "solid_hx")

            # Rename coupled CHT wall/shadow pairs cleanly to wall_cht_01..NN
            all_walls = list(solver.settings.setup.boundary_conditions.wall.keys())
            cht_fluid_walls = sorted([w for w in all_walls if f"{w}-shadow" in all_walls])
            for idx, wname in enumerate(cht_fluid_walls, 1):
                if not wname.startswith("wall_cht_"):
                    new_w = f"wall_cht_{idx:02d}"
                    solver.tui.define.boundary_conditions.zone_name(wname, new_w)
                    solver.tui.define.boundary_conditions.zone_name(f"{wname}-shadow", f"{new_w}-shadow")
        except Exception as ex:
            print(f"[WARN] Zone rename skipped/partial: {ex}")

        # Capture mesh check, quality, and cell count from transcript
        sbuf = []
        scb = solver.transcript.register_callback(sbuf.append)
        try:
            solver.transcript.start(write_to_stdout=False)
        except Exception:
            pass
        try:
            solver.tui.mesh.check()
            solver.tui.mesh.quality()
            solver.tui.mesh.size_info()
            t_wait = time.time()
            while (time.time() - t_wait) < 3.0:
                if "cell zones" in "\n".join(sbuf):
                    break
                time.sleep(0.1)
            time.sleep(0.3)
        finally:
            solver.transcript.unregister_callback(scb)
        stxt = "\n".join(sbuf)
        m_cells = re.search(r"Level\s+Cells\s+Faces\s+Nodes.*?\n\s*0\s+(\d+)", stxt, re.S)
        if not m_cells:
            m_cells = re.search(r"^\s*0\s+(\d+)\s+\d+\s+\d+\s+\d+", stxt, re.M)
        m_ortho = re.search(r"Minimum Orthogonal Quality\s*=\s*([0-9.eE+-]+)", stxt)
        n_cells = int(m_cells.group(1)) if m_cells else -1
        min_ortho = float(m_ortho.group(1)) if m_ortho else -1.0

        solver.settings.file.write_case(file_name=str(out_cas))
        solver.exit()
        return {
            "case": str(out_cas),
            "cells": n_cells,
            "min_ortho": round(min_ortho, 5),
            "quality_limits": str(q_lim),
            "elapsed_s": round(time.time() - t0, 1),
        }
    finally:
        try:
            meshing.exit()
        except Exception:
            pass
        time.sleep(2.0)
        _force_cleanup_fluent()
        time.sleep(3.0)

if __name__ == "__main__":
    cad = Path("03_geometry/gate3_tests/gate3_01_plain")
    configs = [
        ("gci_coarse", dict(min_size=0.20, max_size=2.5, cells_per_gap=1.0, curvature_angle=28.0, size_functions="Curvature", n_prism=6, first_height=0.030, prism_rate=1.25)),
        ("gci_fine",   dict(min_size=0.045, max_size=0.55, cells_per_gap=5.0, curvature_angle=14.0, size_functions="Curvature & Proximity", n_prism=14, first_height=0.012, prism_rate=1.18)),
    ]
    results = [{"case": "06_verification/gci_medium.cas.h5", "cells": 196813, "min_ortho": 0.2012}]
    for name, kw in configs:
        out = Path(f"06_verification/{name}.cas.h5")
        print(f"\n=== Building {name} -> {out} ===")
        res = mesh_cac_case(cad, out, **kw)
        print("RESULT:", res)
        results.append(res)
    Path("06_verification/gci_meshes.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
