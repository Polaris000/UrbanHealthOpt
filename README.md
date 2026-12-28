# UrbanHealthOpt

[![Report](https://img.shields.io/badge/Project%20Report-blue.svg)](docs/UrbanHealthOpt_report.pdf)
[![Slides](https://img.shields.io/badge/Slides-red.svg)](docs/UrbanHealthOpt_presentation.pdf)
[![Video](https://img.shields.io/badge/Presentation-informational.svg)](docs/UrbanHealthOpt.mp4)

Spatial optimization framework for evaluating and recommending healthcare facility placements across New York City. Integrates census-block demographics, clinical outcomes, and historical hospital openings to score underserved neighborhoods and backtest placement policies against real-world hospital builds.

![Hospital density across NYC](assets/densityofhospitals.png)

## Data Sources

- **US Census TIGER/Line Shapefiles** — NYC census-block geometries and coordinates.
- **American Community Survey (ACS)** — Block-level population density, age, and household income.
- **NYS Health Facility General Information** — Historical facility locations and open dates.
- **NYC Health Indicators** — Block-level COVID-19 hospitalization rates and cardiovascular case rates.

## Scoring Objective

Each candidate census block is scored by combining population reach, demographic and clinical demand, and a proximity penalty that discourages clustering near existing facilities:

```math
\begin{aligned}
\mathcal{M}(\text{block\_id}) &= l_1 \cdot \frac{1}{\min(x^2, r^2)}
  + l_2 \cdot g(\overline{\text{age}})
  + l_3 \cdot g(\overline{\text{income}}) \\
&\quad + l_4 \cdot g(\overline{\text{hosp\_rate}})
  + l_5 \cdot g(\overline{\text{cardio\_cases}})
  - \lambda \left( \#\text{hospitals within } \min(x^2, r^2) \right)
\end{aligned}
```

Where:
- `l1`–`l5` weight population density, age, income, hospitalization rate, and cardiovascular burden.
- `g(·)` maps each raw indicator onto a nonlinear demand curve (quadratic/power-transformed).
- `λ` penalizes candidate blocks that already have hospitals within the effective coverage radius.

## Evaluation Loss Functions

Simulated hospital placements are backtested against actual facility openings using three spatial-temporal loss formulations:

- **Time-Windowed Decay Loss** — weights proximity to hospitals opened within a window `[t_i - Δt, t_i + Δt]`:

```math
\mathcal{L}_{\text{decay}}(y_{\text{true}}, y_{\text{pred}}, \Delta t) = \frac{1}{N} \sum_{i=1}^{N} \min_{\substack{j=1 \\ t_j \in [t_i - \Delta t, t_i + \Delta t]}}^{M} d(\text{block}_i, \text{hospital}_j)
```

- **Time-Invariant Loss** — evaluates minimum haversine distance to any hospital regardless of open date:

```math
\mathcal{L}_{\text{no\_time}}(y_{\text{true}}, y_{\text{pred}}) = \frac{1}{N} \sum_{i=1}^{N} \min_{j=1}^{M} d(\text{block}_i, \text{hospital}_j)
```

- **Corresponding Loss** — measures direct distance between each predicted site and its matched ground-truth opening:

```math
\mathcal{L}_{\text{corresponding}}(y_{\text{true}}, y_{\text{pred}}, \Delta t) = \frac{1}{N} \sum_{i=1}^{N} d(\text{block}_i, \text{hospital}_{\pi(i)})
```

## Parameter Sensitivity Simulations

In the plots below:
- **Blue dots** — hospitals existing prior to the simulation window.
- **Green dots** — ground-truth hospitals opened during the simulation window.
- **Other colors** — predicted placements under each parameter setting.

### Distance Threshold (`distance_threshold`)
Controls the spatial influence radius around each candidate block; larger thresholds produce a wider geographic spread of predicted sites.

![Increasing distance thresholds](assets/distance_threshold_variations.png)

### Population Threshold (`population_threshold`)
Controls how population density scales the effective service radius; higher thresholds broaden coverage and disperse placements.

![Increasing population thresholds](assets/population_threshold_variations.png)

### Proximity Penalty (`penalty`)
Quantifies the disincentive for placing new sites near existing hospitals; stronger penalties suppress clustering in favor of more uniform coverage.

![Varying penalty values](assets/penalty_variation.png)

## Quickstart

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running the Simulation Grid

Preprocessed block-level simulation inputs are included in `data/simulation_blocks.pkl`. The simulation grid entrypoint is [`scripts/simulation.py`](scripts/simulation.py):

```python
import pandas as pd
from scripts.simulation import (
    process_blocks_data,
    process_hospital_data,
    run_simulation_grid,
    loss_function_decay,
    loss_function_no_time_constraint,
    loss_function_corresponding,
    age_function,
    income_function,
    cardio_function,
    covid_hosprate_function,
)

# 1. Load and merge block-level datasets
covid = pd.read_excel("data/COVID_hosprate_by_year_inner.xlsx")
cardio = pd.read_excel("data/HeartAttacks_hosprate_by_year_inner.xlsx")
demo = pd.read_excel("data/final_merged_9_dec.xlsx")
df = pd.read_csv("data/Health_Facility_General_Information_20231025.csv")

health_data = pd.concat([cardio, covid.iloc[:, 8:]], axis="columns")
blocks = pd.merge(demo, health_data, on="GEOID20", how="inner")

blocks_updated = process_blocks_data(blocks)
df = process_hospital_data(df)

# 2. Configure backtest window and parameter grid
START_YEAR = pd.to_datetime("2019-01-01")
CURRENT_YEAR = pd.to_datetime("2020-01-01")
END_YEAR = pd.to_datetime("2022-01-01")

DATA_SET_START = df["Facility Open Date"].min()
inter_build_time = pd.Timedelta(days=(START_YEAR - DATA_SET_START).days / len(df))
PROXIMITY_TIME_DELTA = pd.Timedelta(days=365 * 2 / 12)

results = run_simulation_grid(
    blocks_updated,
    distance_thresholds=[1, 2, 5],
    population_thresholds=[300, 800, 1500],
    pop_coeff=[0.1, 0.33, 0.5],
    age_coeff=[0.4, 0.34, 0.25],
    income_coeff=[0.2, 0.33, 0.25],
    cardio_coeff=[0.3, 0.33, 0.25],
    covid_hosprate_coeff=[0.1, 0.33, 0.25],
    penalties=[-0.8, -0.9, -1.0],
    loss_functions=[
        loss_function_decay,
        loss_function_no_time_constraint,
        loss_function_corresponding,
    ],
    age_function=age_function,
    income_function=income_function,
    cardio_function=cardio_function,
    covid_hosprate_function=covid_hosprate_function,
    START_YEAR=START_YEAR,
    CURRENT_YEAR=CURRENT_YEAR,
    END_YEAR=END_YEAR,
    inter_build_time=inter_build_time,
    PROXIMITY_TIME_DELTA=PROXIMITY_TIME_DELTA,
)
```

## Repository Structure

```text
.
├── assets/          # Spatial maps, sensitivity plots, and project poster
├── data/            # Merged NYC demographic/health datasets, simulation_blocks.pkl, and saved grid runs
├── docs/            # Full technical report, slide deck, and walkthrough video
├── notebooks/
│   ├── eda/         # Facility density, inter-event time, age curve, and result analysis
│   ├── modeling/    # Scoring model formulation and simulation experiments
│   └── processing/  # Data cleaning and block-level dataset joins
├── scripts/
│   ├── processing/  # Standalone ETL scripts for ACS and health indicators
│   └── simulation.py
└── requirements.txt
```

## License

[MIT](LICENSE)