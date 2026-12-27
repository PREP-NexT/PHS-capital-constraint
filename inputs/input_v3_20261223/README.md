# MSEA Model Inputs (`input_v3_20261223`)

Complete PREP-SHOT input package for mainland Southeast Asia (MSEA), covering **46 scenarios** (1 baseline `CONSTRAINED` configuration and 45 sensitivity and financing configurations).

## Scope & Key Settings

| Attribute | Value |
|---|---|
| **Model** | [PREP-SHOT](https://github.com/PREP-NexT/PREP-SHOT) (`_schema_version` 2 long-format CSVs; exact manuscript revision: commit `8fdb755`) |
| **Zones (5 countries)** | `Thailand`, `Vietnam`, `Myanmar`, `Cambodia`, `Laos` |
| **Modeled Years** | `2030`, `2040`, `2050` (representing periods 2026–2030, 2031–2040, 2041–2050) |
| **Temporal Resolution** | 8,760 hourly time steps per modeled year (UTC+7; base weather year 2024) |
| **Currency & Rates** | Real 2025 USD; all cost-of-capital and discount rates are real rates (`discount_factor = 0.045638`, corresponding to 7% nominal at 2.33% expected US inflation) |
| **Hydropower Representation** | Plant-level reservoir module enabled for 95 major hydropower stations plus aggregate small hydro |
| **Solver Defaults** | Gurobi LP (`config.json`); overridable via `python run_scenarios.py <SCENARIO> --solver highs_matrix` |

## Directory Layout

- `config.json`, `params.json`: Configuration and parameter-file map for the baseline `CONSTRAINED` scenario.
- `input/`: 51 parameter CSVs for `CONSTRAINED` (the four largest time-series CSVs—`reservoir_inflow.csv`, `reservoir_storage_max.csv`, `reservoir_storage_min.csv`, and `tech_max_gen_profile.csv`—are stored gzip-compressed in Git and unpacked by `setup_data.py`).
- `scenarios/<NAME>/`: 45 additional scenarios. Only scenario-specific overrides are tracked in Git; `setup_data.py` links all unchanged CSVs from `input/` (respecting `_absent_files.txt` where a constraint file is intentionally omitted, such as `UNCONSTRAINED` or system-wide `MITIGATION` / `PPP_RDF`).
- `SHA256SUMS.txt`: Checksums covering all 53 unpacked baseline input files (`input/*.csv`, `config.json`, `params.json`).

## Scenario Suite (46 Scenarios)

| Group | Count | Description |
|---|---|---|
| `CONSTRAINED`, `UNCONSTRAINED` | 2 | Baseline with country-level public capital limits vs. no public capital limit |
| `PPP`, `PPP_derisk`, `PPP_RDF`, `MITIGATION` | 4 | Financing mitigation strategies: 70% private co-financing (`PPP`), concessional de-risking (`PPP_derisk`), regional public-capital pooling (`PPP_RDF`), and all three combined (`MITIGATION`) |
| `CONSTRAINED_avg2015-2024_share{10,50,150,200}` | 4 | Public capital budget scaled to 10%, 50%, 150%, and 200% of the 2015–2024 IRENA historical mean |
| `{CONSTRAINED,UNCONSTRAINED}_battery-{advanced,moderate,conservative}_VRE-{advanced,moderate,conservative}` | 16 | Battery × solar/wind cost sensitivity combinations (excluding moderate–moderate base pairs) |
| `CONSTRAINED_weather{2004..2023}` | 20 | Historical weather-year solar and wind availability profiles (2004–2023, complementing base weather year 2024) |

## Parameter File Groups (`input/`)

- **Demand & Policy:** `demand.csv`, `economic_discount_factor.csv`, `policy_carbon_emission_limit.csv`, `policy_carbon_tax.csv`
- **Technologies & Storage:** `tech_registry.csv`, `tech_candidates.csv`, `tech_existing.csv`, `tech_capacity_max.csv`, `tech_investment_cost.csv`, `tech_fixed_OM_cost.csv`, `tech_variable_OM_cost.csv`, `tech_fuel_price.csv`, `tech_emission_factor.csv`, `tech_lifetime.csv`, `tech_max_gen_profile.csv`, `tech_ramp_{up,down}.csv`, `storage_{charge,discharge}_efficiency.csv`, `storage_energy_to_power_ratio.csv`, `storage_initial_level.csv`
- **Hydropower Reservoirs:** `reservoir_{zone,head,coefficient,water_delay_time}.csv`, `reservoir_capacity_{min,max}.csv`, `reservoir_outflow_{min,max}.csv`, `reservoir_generation_flow_max.csv`, `reservoir_storage_{min,max}.csv`, `reservoir_{initial,final}_storage_level.csv`, `reservoir_inflow.csv`, `reservoir_forebay_level_volume_function.csv`, `reservoir_tailrace_level_discharge_function.csv`
- **Transmission:** `transmission_{candidates,existing,distance,efficiency,lifetime}.csv`, `transmission_{investment,fixed_OM,variable_OM}_cost.csv`
- **Financing:** `finance_cost_of_{public_debt,private_debt,private_equity}.csv`, `finance_{public,private}_debt_ratio.csv`, `finance_public_debt_max_zone.csv` (and `finance_public_debt_max_system.csv` in `PPP_RDF` / `MITIGATION`)

## Setup & Execution

From the repository root:

```bash
# Unpack compressed CSVs, link shared scenario inputs, and verify SHA256SUMS.txt
python setup_data.py

# Run baseline CONSTRAINED scenario
python run_scenarios.py CONSTRAINED

# Or run directly with the installed prepshot package
cd inputs/input_v3_20261223 && python -m prepshot
```

> **Discounting convention:** Because `config.json` omits `base_year`, PREP-SHOT discounts objective costs to the first modeled year (2030). All downstream analysis scripts in `figures/data_v3_20261223/v3_results.py` divide cost variables by `(1 + 0.04563786378)^5 ≈ 1.2500` to report 2025 present values in real 2025 USD.
