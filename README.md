# Pressurized Moisture Condensation and Wall-Film Stripping in Tropical Marine Charge-Air Coolers

**ANSYS Fluent 2025 R2 Case Files, Workbench/CFD-Post States & Python Reproduction Code**  
**Study Climate Site:** Offshore Bonny / Niger Delta, Gulf of Guinea (**4.25° N, 7.00° E**; ECMWF ERA5 hourly reanalysis, 2016–2019, 35,064 hours)

---

## Repository Contents
This repository contains **only** the production **ANSYS Fluent 2025 R2 case files (`.cas.h5`)**, **ANSYS Workbench journals (`.wbjn`) & persistent CFD-Post states (`.cst`)**, and the **Python source code** required to reproduce the entire study end-to-end (no MATLAB scripts were used; all psychrometrics, CAD generation, PyFluent automation, verification, surrogate modeling, and post-processing are implemented in Python 3.11).

### 1. ANSYS Fluent 2025 R2 Case Files (`.cas.h5`)
All case files include the conformal poly-hexcore fluid + tetrahedral solid CHT meshes, boundary conditions, SST $k\text{–}\omega$ turbulence, moist-air species transport, Al 3003 conjugate conduction, Eulerian Wall Film (EWF), and Lagrangian DPM settings:

| Path | Description |
|---|---|
| `06_verification/gci_coarse.cas.h5` | Grid-convergence coarse mesh (117,910 cells) |
| `06_verification/gci_medium.cas.h5` | Grid-convergence medium / baseline production mesh (196,813 cells) |
| `06_verification/gci_fine.cas.h5` | Grid-convergence fine mesh (369,783 cells) |
| `validation/results/val_plain4_dry_u2p0.cas.h5` | ASME V&V 20 atmospheric dry 4-row plain benchmark (Wang et al., 2000c) |
| `validation/results/val_plain4_wet_u2p0.cas.h5` | Atmospheric wet 4-row plain benchmark |
| `validation/results/val_louver3_wet_u2p0.cas.h5` | Atmospheric wet 3-row louvered benchmark (Wang et al., 2000b; Ma et al., 2007) |
| `07_doe/results/T2_02.cas.h5` | **Case 2 — Plain Plate Fin** ($F_p = 2.5$ mm, 4 bar(a), 4.5 m/s, transient EWF–DPM) |
| `07_doe/results/T2_06.cas.h5` | **Case 4 — Herringbone Wavy Fin** ($A_w = 0.65$ mm, 4 bar(a), 4.5 m/s) |
| `07_doe/results/T2_10.cas.h5` | **Case 5 — Louvered Fin** ($\theta_l = 25^\circ, L_p = 2.2$ mm, 4 bar(a), 4.5 m/s) |
| `07_doe/results/T2_13.cas.h5` | **Case 6 — Extreme Tropical Plain** (5 bar(a), 6.0 m/s, 34 °C / 92% RH) |
| `07_doe/results/T2_14.cas.h5` | **Case 7 — Tight-Pitch Plain** ($F_p = 2.0$ mm, 4 bar(a), 6.0 m/s) |
| `07_doe/results/T2_15.cas.h5` | **Case 8 — Three-Pitch Spanwise Plain** ($H_z = 7.5$ mm, 488,375 cells, 4 bar(a), 4.5 m/s) |

### 2. ANSYS Workbench & CFD-Post Automation (`05_solver/workbench/`)
- `01_CAC_Baseline_Plain_6Row.wbjn` – `04_CAC_Validation_Benchmarks.wbjn`: Workbench 2025 R2 journals to rebuild the `.wbpj` / `.wbpz` projects with linked CAD, Fluent, and CFD-Post cells.
- `Generate_All_Figures_and_Visualizations.wbjn`: One-click Workbench journal (`File -> Scripting -> Run Script File...`) to re-extract all publication figures, 3-D views, animations, and verification logs.
- `postprocessing_states/*.cst`: Pre-configured CFD-Post states (`AllGeometries_PublicationFigures.cst`, per-case publication states, and interactive streamline/sweep animation states).

### 3. Python Codebase
| Module | Scripts & Purpose |
|---|---|
| `02_case_definition/` | `download_era5_10yr.py`, `analyze_era5_bonny.py` — Download & process ECMWF ERA5 hourly climate data at Offshore Bonny (**4.25° N, 7.00° E**) and compute CoolProp/CIPM-2007 pressurized dew points |
| `03_geometry/` | `generate_cac_geometry.py` — Parametric OpenCASCADE / Gmsh 3-D CAD generator for plain, wavy, louvered, and three-pitch cores |
| `04_mesh/` | `mesh_cac.py` — ANSYS Fluent Meshing 2025 R2 watertight conformal poly-hexcore & prism boundary-layer generator |
| `05_solver/templates/` | `cac_solver.py` — PyFluent SST $k\text{–}\omega$ + Species + CHT + Eulerian Wall Film (EWF) + DPM solver runner |
| `06_verification/` | `run_gci_study.py`, `gci_calc.py` — 3-grid Celik et al. (2008) GCI, $\Delta t$, $\theta_c$, and binary diffusivity sensitivity studies |
| `validation/` | `correlations.py`, `run_validation_suite.py` — 8-case ASME V&V 20-2009 experimental validation benchmarks |
| `07_doe/` | `design_matrix.py`, `run_doe_campaign.py` — 45-case short-horizon screening and 16-case extended transient ($t = 0.30$ s) DOE campaign |
| `08_postprocessing/` | `cacpost/` (`psychrometrics.py`, `properties.py`, `reduction.py`), unit tests, HDF5/CFD-Post extractors (`extract_3d_field_and_rowwise.py`, `export_fin_surface_tw_csvs.py`), `build_cfdpost_animations.py`, `build_verification_log.py` |
| `09_design_rules/` | `build_surrogates_and_rules.py` — 5-fold CV ARD Matérn-5/2 GP surrogates, Offshore Bonny (**4.25° N, 7.00° E**) annual risk exposure (95% CIs), and 4–10 MW drain-sizing rules |
| `10_figures/` | `automate_cfdpost_publication_suite.py`, `render_3d_depth_ansys.py`, `build_v2_clean_figures.py` — Automated CFD-Post panel extraction and 1000-DPI figure composer (`.svg`, `.tiff`, `.png`, `.pdf`) |

---

## Step-by-Step Reproduction Guide

### Prerequisites
- **ANSYS 2025 R2** (v252: Fluent Meshing, Fluent `3ddp`, Workbench, CFD-Post)
- **Python 3.11+** with packages from `requirements.txt`
- Free **Copernicus CDS API** key (`~/.cdsapirc`) if re-downloading raw ECMWF ERA5 NetCDF files

### Step 1: Install Python Environment & Run Unit Tests
```bash
pip install -r requirements.txt
python 08_postprocessing/tests/test_psych_and_reduction.py
```

### Step 2: Inspect or Re-Run Any ANSYS Fluent Case Directly
1. Launch **ANSYS Fluent 2025 R2** (`3ddp`, double precision, 4 cores) and open any `.cas.h5` file above (`File -> Read -> Case...`).
2. Inspect the conformal poly-hexcore/prism mesh, boundary conditions, SST $k\text{–}\omega$ + Species + EWF + DPM setup, initialize, and solve—or run programmatically via PyFluent:
```bash
python 05_solver/templates/cac_solver.py
```

### Step 3: Reproduce the Full Pipeline From Scratch
```bash
# 1. Climate & Psychrometrics (Offshore Bonny: 4.25 N, 7.00 E)
python 02_case_definition/download_era5_10yr.py
python 02_case_definition/analyze_era5_bonny.py

# 2. Parametric 3-D CAD & Conformal CHT Meshing
python 03_geometry/generate_cac_geometry.py
python 04_mesh/mesh_cac.py

# 3. Verification (3-Grid GCI & Sensitivity) & ASME V&V 20 Validation
python 06_verification/run_gci_study.py
python validation/run_validation_suite.py

# 4. 61-Case Parametric CFD Campaign (Screening + Extended Transient EWF-DPM)
python 07_doe/run_doe_campaign.py

# 5. Post-Processing, GP Surrogates & Design Rules
python 08_postprocessing/extract_3d_field_and_rowwise.py
python 09_design_rules/build_surrogates_and_rules.py

# 6. Automated ANSYS CFD-Post Figures, 3-D Renders, Animations & Workbench Projects
python 10_figures/automate_cfdpost_publication_suite.py
python 10_figures/render_3d_depth_ansys.py
python 10_figures/build_v2_clean_figures.py
python 08_postprocessing/build_cfdpost_animations.py
python 05_solver/workbench/package_all_showcase_wb.py
```

### Step 4: Load Persistent 3-D Views & Animations in ANSYS CFD-Post
1. Open **ANSYS CFD-Post 2025 R2** (or double-click **Results** inside Workbench).
2. Load any `.dat.h5` solution, then click **File -> Load State...** and select a state from `05_solver/workbench/postprocessing_states/` (e.g., `AllGeometries_PublicationFigures.cst` or `01_Plain_Baseline_Interactive_PostAndAnim.cst`).

---

## License & Attribution
- **Source Code:** MIT License (`LICENSE.txt`)
- **ANSYS Case Files & States:** CC BY 4.0 (`LICENSE.txt`)
- **ERA5 Attribution:** Copernicus Climate Change Service (C3S) ECMWF ERA5 global reanalysis (Hersbach et al., 2020, `https://doi.org/10.1002/qj.3803`), extracted at Offshore Bonny (**4.25° N, 7.00° E**).
