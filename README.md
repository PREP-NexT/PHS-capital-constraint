# PHS-capital-constraint

## Introduction

Code and data to reproduce the analysis in **Financing pumped hydro storage for cost-effective power systems in developing countries** (Li et al., to submit).

The study asks what happens to a power system when the public capital needed to build pumped hydro storage (PHS) is limited. It covers five countries in mainland Southeast Asia: Thailand, Vietnam, Myanmar, Cambodia, and Laos. We extend the open-source energy system model ([PREP-SHOT](https://prep-next.github.io/PREP-SHOT)) with a financing module that sets country-level limits on public capital and country-specific costs of capital. A plant-level siting model then selects PHS sites and computes their levelized cost of storage (LCOS).

<p align="center">
  <img src="assets/framework.png" alt="Overview of the finance-aware energy planning framework" />
</p>

<p align="center">
  <strong>Overview of the finance-aware energy planning framework.</strong>
</p>

[**PREP-SHOT**](https://prep-next.github.io/PREP-SHOT/): Pathways for Renewable Energy Planning coupling Short-term Hydropower OperaTion. <br />
**PHS**: Pumped Hydro Storage. <br />
**BESS**: Battery Energy Storage System. <br />
**LCOS**: Levelized Cost of Storage.

---

## Repository Structure

| Path | Description |
|---|---|
| `inputs/input_v3_20261223/` | Model inputs for all **46 scenarios** (baseline `CONSTRAINED` in `input/`, plus 45 sensitivity and financing scenarios in `scenarios/`). See [`inputs/input_v3_20261223/README.md`](inputs/input_v3_20261223/README.md). |
| `figures/` | Analysis, plant-level PHS siting MILP, LCOS calculation, plotting scripts, and supporting data for all main and supplementary figures. See [`figures/README.md`](figures/README.md). |
| `assets/` | Framework overview diagram displayed above. |
| `setup_data.py` | One-command script to unpack compressed `.gz` data files, link shared base CSVs across scenarios and figure folders, and verify `SHA256SUMS.txt`. |
| `run_scenarios.py` | Entry-point script to run a single scenario, the 6 core scenarios, or all 46 scenarios (sequentially or in parallel) using the installed `prepshot` package. |

The energy capacity expansion model itself is maintained in the upstream [**PREP-NexT/PREP-SHOT**](https://github.com/PREP-NexT/PREP-SHOT) repository (all financing extensions—country-specific WACC, upfront public-debt caps, and optional `base_year`—are integrated upstream).

---

## Requirements

### Core Environment
- **Python 3.10 or 3.11** (Recommended via [Miniconda](https://docs.conda.io/en/latest/miniconda.html))
- **LP/MILP Solver**: [Gurobi Optimizer](https://www.gurobi.com/) (academic/commercial license, recommended for full 8,760-hour runs) or open-source **HiGHS** (`highsbox` / `highspy`)

### Installation

#### Option 1: Conda (Recommended)

```bash
conda create -n phs-finance python=3.11
conda activate phs-finance

# Install the exact PREP-SHOT revision used to reproduce the manuscript results
# (v1.28.0 + numerical scaling and sparse CO2 reduction tree, commit 8fdb755)
pip install "prepshot @ git+https://github.com/PREP-NexT/PREP-SHOT.git@8fdb755"

# Optional: install Gurobi Python interface (if using Gurobi)
conda install -c gurobi gurobi

# Install packages needed for siting, LCOS, and figure generation
pip install -r figures/requirements.txt
```

#### Option 2: Pip Only

```bash
pip install "prepshot @ git+https://github.com/PREP-NexT/PREP-SHOT.git@8fdb755"
pip install -r figures/requirements.txt
```

> **Version note:** The latest release of PREP-SHOT is also available directly from PyPI (`pip install prepshot`) and [GitHub](https://github.com/PREP-NexT/PREP-SHOT). To reproduce the exact `v3` numbers reported in the manuscript, install commit [`8fdb755`](https://github.com/PREP-NexT/PREP-SHOT/commit/8fdb755) shown above (later releases starting from `v1.29.0` pin zero-price hydropower withdrawals to zero).

---

## Data Setup

To stay well within GitHub file-size limits, large CSV files (`reservoir_inflow.csv`, `tech_max_gen_profile.csv`, `reservoir_storage_{min,max}.csv`) and `footprints.gpkg` are stored gzip-compressed, and unchanged CSVs shared across scenarios are deduplicated.

Run `setup_data.py` **once** after cloning (uses Python standard library only; takes ~10 seconds):

```bash
python setup_data.py
```

This script automatically:
1. Decompresses all `.gz` files in `inputs/` and `figures/`;
2. Populates all 45 scenario `input/` folders and 5 figure `model_inputs/` folders via hardlinks (falling back to copies if needed);
3. Verifies all 53 checksums in `inputs/input_v3_20261223/SHA256SUMS.txt`.

Use `python setup_data.py --check` to verify integrity at any time, or `python setup_data.py --clean` to remove unpacked files.

---

## Usage: Running the Energy Model

### Scenario Suite (46 Scenarios)

| Group | Count | Scenarios |
|---|---|---|
| Baseline & Unconstrained | 2 | `CONSTRAINED`, `UNCONSTRAINED` |
| Financing strategies | 4 | `PPP`, `PPP_derisk`, `PPP_RDF`, `MITIGATION` |
| Public-capital constraint size | 4 | `CONSTRAINED_avg2015-2024_share{10,50,150,200}` |
| Battery × VRE cost combinations | 16 | `{CONSTRAINED,UNCONSTRAINED}_battery-{advanced,moderate,conservative}_VRE-{advanced,moderate,conservative}` (excluding moderate–moderate base pairs) |
| Weather-year sensitivity | 20 | `CONSTRAINED_weather{2004..2023}` (paired with 2024 base weather year) |

List all scenario names:

```bash
python run_scenarios.py --list
```

### Single-Scenario Execution

```bash
# Run the baseline CONSTRAINED scenario
python run_scenarios.py CONSTRAINED

# Or invoke PREP-SHOT directly inside a scenario directory
cd inputs/input_v3_20261223 && python -m prepshot
```

You can override the solver configured in `config.json` without modifying tracked files:

```bash
python run_scenarios.py CONSTRAINED --solver highs_matrix
```

### Batch / Parallel Execution

```bash
# Run the 6 core scenarios (2 concurrent workers) and copy .nc outputs to figures/data_v3_20261223/
python run_scenarios.py --core --jobs 2 --copy-to-figures

# Run all 46 scenarios in parallel
python run_scenarios.py --all --jobs 4 --copy-to-figures
```

> **Note on model outputs and cost discounting:** Full NetCDF outputs (`MSEA_<scenario>_v3.nc`, ~145 MB each; ~6.4 GB total across 46 runs) are not stored in GitHub. Summary metrics for all 46 solved scenarios are provided in [`figures/data_v3_20261223/summary_46_scenarios_v3.csv`](figures/data_v3_20261223/summary_46_scenarios_v3.csv). Because the `v3` configs omit `base_year`, PREP-SHOT discounts costs internally to 2030; [`figures/data_v3_20261223/v3_results.py`](figures/data_v3_20261223/v3_results.py) divides all cost variables by `(1 + 0.04563786378)^5 ≈ 1.2500` so every reported cost is in **2025 present value** (real 2025 USD).

---

## Reproducing Figures, Plant-Level Siting, and LCOS

All analysis scripts and supporting processed/raw data reside in [`figures/`](figures/README.md).

- **To draw figures directly from processed data** (no model re-run required): run `generate_*.py` inside each figure folder's `01_script/` directory. Outputs are written to `02_runs/<timestamp>/` and mirrored to `03_uptodate/`.
- **To regenerate intermediate tables from scratch**: place the 46 solved `MSEA_<scenario>_v3.nc` files in `figures/data_v3_20261223/` (or run `run_scenarios.py --copy-to-figures`), then execute each folder's `prepare_*.py` before `generate_*.py`.
- **Plant-level PHS siting MILP & LCOS (`Fig. 5`, `figures/Fig6_PHS_Siting/`)**: run `existing_phs.py` → `prepare_candidates.py` → `run_siting.py` → `run_lcos.py` → `run_unconstrained_case.py` → `generate_fig6.py` in order.

| Manuscript / SI Figure | Folder | Main Script(s) |
|---|---|---|
| **Fig. 1** (PHS potential & deployment) | `figures/Fig2_Finance_in_MSEA/` | `prepare_fig2_v3_data.py`, `generate_fig2.py` |
| **Fig. 2** (Generation & cost impacts) | `figures/Fig3_Impact/` | `prepare_fig3_data.py`, `generate_fig3_impact.py` |
| **Fig. 3** (Seasonal flexibility & hourly dispatch) | `figures/Fig4_Mechanism/` | `generate_fig4.py` |
| **Fig. 4** (Financing strategies mitigation) | `figures/Fig5_Mitigation/` | `prepare_fig5_data.py`, `generate_fig5.py` |
| **Fig. 5** (Optimized PHS sites & LCOS) | `figures/Fig6_PHS_Siting/` | `run_siting.py`, `run_lcos.py`, `generate_fig6.py` |
| **Supplementary Figs. 1–2** (Global capacity & LCOS) | `figures/Fig1_Paradox/` | `prepare_fig1_data.py`, `generate_fig1.py` |
| **Supplementary Fig. 3** (Framework) | `assets/framework.png` | Overview schematic |
| **Supplementary Fig. 4** (Candidate site distributions) | `figures/FigS2_PHS_Potential/` | `generate_figS1_abc_SI.py` |
| **Supplementary Figs. 5–18** (Sensitivities, country & plant breakdowns) | `figures/FigS3_Uncertainty/` … `FigS16_Weather_Years/` | See full table in [`figures/README.md`](figures/README.md) |

---

## License & Data Terms

- **Code (`figures/`, `setup_data.py`, `run_scenarios.py`):** Released under the [GNU General Public License v3.0 (GPLv3)](LICENSE), matching [PREP-SHOT](https://github.com/PREP-NexT/PREP-SHOT).
- **Third-party datasets:** Retain their original licenses and citation terms (e.g., NREL ATB, IRENA, IEA, Global Energy Monitor, ANU Global Greenfield PHS Atlas, Hunt et al. seasonal PHS database, UNEP-WCMC WDPA, Natural Earth, OpenStreetMap).

---

## Contact

For questions regarding the model, data, or code, please contact:
- **Zhouyan Li** (`zhouyan@nus.edu.sg`)
- **Zhanwei Liu** (`liuzhanwei@u.nus.edu`)
- **Xiaogang He** (`hexg@nus.edu.sg`, [PREP-NexT Lab](https://github.com/PREP-NexT))
