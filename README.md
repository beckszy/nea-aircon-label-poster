*How air-cons are built to just pass the 5-tick line*

# Designing to the Line: Where Should a High Energy Efficiency Mark Sit for Singapore's Air-Conditioners?

Code, data and figures for an NUS Statistics Poster Competition entry.

**Main question:** How do manufacturers respond to NEA's 5-tick line, and where would a High Energy Efficiency Mark separate multi-split models?

## Key findings

- **26 vs 3.** 26 unique single-split specs sit at weighted COP 5.50–5.59, against 3 at 5.40–5.49 (exact binomial test, one-sided p < 0.0001).
- **Newer multi-splits sit nearer the floor.** 49% of multi-split specs registered since 2024 are within 0.2 of the 5.50 floor, against 14% of older ones (Fisher's exact test, p = 0.0007).
- **Exploratory brand breakdown.** Of 28 newer near-floor specs, 16 come from 8 brands with no pre-2024 model still registered and 9 from Midea. Other established brands show no evidence of drift (3 of 20 vs 5 of 34; difference 95% CI −18 to +23 points).
- **High Energy Efficiency Mark.** The top quarter (P75) of registered multi-split specs starts at COP 5.935 (95% CI 5.85–6.01). A 6 kW unit at that level uses about 175 kWh less a year than one at 5.50: S$47 and 71 kg CO₂.

COP (coefficient of performance) is cooling delivered per unit of electricity. Weighted COP = 0.4 × full-load COP + 0.6 × part-load COP.

## Repository contents

```
code/aircon_poster_analysis.py       full analysis: tests, bootstraps, figures, results workbook
data/nea_aircon_raw_2026-11-24.xlsx  raw NEA snapshot (sheet "Raw Data") + source notes
results/aircon_poster_results.xlsx   every table behind the poster (summary, tests, robustness)
figures/                             the poster figures (300 dpi PNG), named by poster figure number
requirements.txt                     Python packages needed
```

## Data

- **Source:** NEA Energy Labelling Scheme product search, air-conditioners (Single Split and Multi Split): https://wrms2.nea.gov.sg/els/process/WRMS/GHG_ProductSearch
- **Snapshot:** currently valid registrations on 24 November 2026.
- **Sample:** 270 records (127 multi-split, 143 single-split). 48 duplicate specs (identical type, capacity, COPs and kWh) were removed, leaving **222 unique specs** (92 multi-split, 130 single-split) from 22 brands. All headline results use the 222; all 270 are reported as a sensitivity check.
- **Fields:** COR number, brand, model, type, green ticks, cooling capacity (kW), full-load COP, part-load COP, weighted COP, NEA annual energy (kWh) and cost (S$), expiry date.
- **Registration year** is read from the two digits after "AC" in the COR number (to be confirmed with NEA).

## How to reproduce

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
python code/aircon_poster_analysis.py data/nea_aircon_raw_2026-11-24.xlsx
```

It runs in about 90 seconds, prints a summary and writes the figures and results workbook to `code/poster_outputs/`. Every bootstrap uses 5,000 resamples with seed 42, so the numbers match the poster exactly.

| Poster figure | File |
| --- | --- |
| Figure 1: weighted COP by group | `figure1_cop_by_group.png` |
| Figure 2a: single-split bunching at 5.50 (H1) | `figure2a_bunching.png` |
| Figure 2b: near-floor share by brand group and period (H2) | `figure2b_who_registers_near_floor.png` |
| Figure 3a: High Energy Efficiency Mark cut-off and savings | `figure3a_high_energy_efficiency_mark.png` |
| Figure 3b: residuals of the bunching fit | `figure3b_bunching_residuals.png` |
| Figure 4: specification curve | `figure4_specification_curve.png` |

## Methods

| Question | Method |
| --- | --- |
| H1: single-split bunching above 5.50 | Exact binomial test on counts either side of 5.50, Wilson CI (Wilson, 1927); excess mass from a degree-4 polynomial counterfactual fitted outside [5.25, 5.70) (Kleven, 2016) |
| H2: newer multi-splits nearer the floor | Fisher's exact test; odds ratio |
| Brand breakdown (exploratory) | Fisher's exact test and Newcombe CI for the difference (Newcombe, 1998); groups chosen after seeing the data |
| High Energy Efficiency Mark cut-off | 75th percentile with row and brand-cluster bootstrap CIs (Efron, 1979) |
| Capacity check | 75th-percentile quantile regression (Koenker & Bassett, 1978) |
| Robustness | Specification curve, 96 fits (Simonsohn et al., 2020); leave-one-brand-out; all 270 records |

Holm correction (Holm, 1979) is applied across the two confirmatory tests, H1 and H2. Savings use NEA's label basis (8 h/day, S$0.27/kWh) and EMA's 2025 grid emission factor (0.4044 kg CO₂/kWh, Singapore Energy Statistics, Table T2.3).

## Known limitations

One-day snapshot of live registrations (older models are survivors); registered models, not sales; small groups in the brand breakdown; NEA's published 5-tick criteria do not fully match the portal data (likely standby power, which the portal does not show). See the poster for details.

## Licence

Code: MIT (see `LICENSE`). The data are NEA's; check NEA's terms of use before reusing them.
