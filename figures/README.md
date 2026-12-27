# Figures, Plant-Level Siting, and Analysis Scripts

This directory contains the analysis scripts, plant-level PHS siting MILP, LCOS calculation, and supporting datasets used to reproduce all main and supplementary figures of the study from the `v3` PREP-SHOT model runs (`../inputs/input_v3_20261223`).

## Layout

- `01_script/` inside each figure folder: `prepare_*.py` builds processed tables from model outputs and raw inputs; `generate_*.py` draws the figure and writes `*.png`, `*.pdf`, and `*_data.xlsx` into `02_runs/<timestamp>/` and `03_uptodate/` (both git-ignored).
- `00_data/raw/` and `00_data/processed/`: supporting input and intermediate datasets. Run `python setup_data.py` from the repository root once after cloning to unpack `footprints.gpkg.gz` and link shared model-input CSVs.
- `FigSI_lib/`: shared plotting helpers imported by supplementary figure scripts.
- `data_v3_20261223/`: shared result access layer (`v3_results.py`, which rescales model costs from 2030 to 2025 present value) and summary metrics (`summary_46_scenarios_v3.csv`).

Keep folder names unchanged because scripts import helpers from sibling directories.

## Running the Scripts

1. Install dependencies: `pip install -r figures/requirements.txt` (Gurobi is also required for `Fig6_PHS_Siting/01_script/run_siting.py`).
2. To re-draw figures directly from included processed data, run `generate_*.py` inside any figure folder's `01_script/` directory.
3. To rebuild intermediate tables from scratch, first solve the 46 PREP-SHOT scenarios with `python run_scenarios.py --all --copy-to-figures` so the `MSEA_<scenario>_v3.nc` files are placed in `figures/data_v3_20261223/`, then run each folder's `prepare_*.py` followed by `generate_*.py`.
4. For Fig. 5 (`Fig6_PHS_Siting/`), run `existing_phs.py` → `prepare_candidates.py` → `run_siting.py` → `run_lcos.py` → `run_unconstrained_case.py` → `generate_fig6.py` in order (`prepare_grid_layer.py` additionally requires an OpenStreetMap transmission GeoJSON via `OSM_TRANSMISSION_GEOJSON`).

## Figure Mapping

| Manuscript / SI Figure | Folder | Main Script(s) | Requires `.nc` Results for Rebuild |
|---|---|---|---|
| **Fig. 1** | `Fig2_Finance_in_MSEA/` | `prepare_fig2_v3_data.py`, `generate_fig2.py` | Yes |
| **Fig. 2** | `Fig3_Impact/` | `prepare_fig3_data.py`, `generate_fig3_impact.py` | Yes |
| **Fig. 3** | `Fig4_Mechanism/` | `generate_fig4.py` | No (uses `Fig3_Impact` processed tables) |
| **Fig. 4** | `Fig5_Mitigation/` | `prepare_fig5_data.py`, `generate_fig5.py` | Yes |
| **Fig. 5** | `Fig6_PHS_Siting/` | `existing_phs.py` … `generate_fig6.py` | Yes |
| **Supplementary Fig. 1** | `Fig1_Paradox/` | `prepare_fig1_data.py`, `generate_fig1.py` | No |
| **Supplementary Fig. 2** | `Fig1_Paradox/` | `prepare_fig1_data.py`, `generate_fig1.py` | No |
| **Supplementary Fig. 3** | `../assets/framework.png` | Overview schematic | No |
| **Supplementary Fig. 4** | `FigS2_PHS_Potential/` | `generate_figS1_abc_SI.py` | No |
| **Supplementary Fig. 5** | `FigS3_Uncertainty/` | `generate_figSI_uncertainty.py` | Yes |
| **Supplementary Fig. 6** | `FigS4_Country_Capacity/` | `generate_figSI_country_capacity.py` | Yes |
| **Supplementary Fig. 7** | `FigS5_Storage_Utilization/` | `prepare_figSI_capacity_utilization_data.py`, `generate_figSI_storage_utilization.py` | Yes |
| **Supplementary Fig. 8** | `FigS6_VRE_Gas_Utilization/` | `generate_figSI_vre_gas_utilization.py` | No |
| **Supplementary Fig. 9** | `FigS7_Country_Generation/` | `generate_figSI_country_generation.py` | Yes |
| **Supplementary Fig. 10** | `FigS8_Cost_Breakdown/` | `generate_figSI_cost_breakdown.py` | No |
| **Supplementary Fig. 11** | `FigS9_Country_Cost/` | `generate_figSI_country_cost.py` | Yes |
| **Supplementary Fig. 12** | `FigS16_Weather_Years/` | `generate_figSI_weather_years.py` | Yes |
| **Supplementary Fig. 13** | `FigS10_Storage_Operation/` | `generate_figSI_storage_operation.py` | Yes |
| **Supplementary Fig. 14** | `FigS11_Daily_Dispatch/` | `generate_figSI_daily_dispatch.py` | Yes |
| **Supplementary Fig. 15** | `FigS12_Public_Capital_Flow/` | `generate_figSI_public_capital_flow.py` | Yes |
| **Supplementary Fig. 16** | `FigS13_Country_Mitigation/` | `generate_figSI_country_mitigation.py` | Yes |
| **Supplementary Fig. 17** | `FigS14_Plant_LCOS/` | `generate_figSI_plant_lcos.py` | No |
| **Supplementary Fig. 18** | `FigS15_Country_LCOS/` | `generate_figSI_country_lcos.py` | No |
