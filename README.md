# Lending Club Survival Analysis: Dynamic Credit Risk

## Executive summary

This project treats credit risk as a **time-to-event** problem rather than a simple default/not-default label. Using Lending Club loan-level data, it estimates survival and cumulative hazard, monitors performance by issue month, and explains changing risk drivers with dynamic SHAP summaries.

The repository is designed as a model-risk and portfolio-analysis case study: it reports both discrimination (C-index) and calibration/accuracy (integrated Brier score), while making the time window and right-censoring structure explicit.

## Research question

> How does the borrower and loan mix change over time, and how stable are survival-model predictions across vintage months?

The workflow compares a nonparametric Nelson–Aalen baseline with an XGBoost accelerated-failure-time (AFT) model and records monthly diagnostics. This is useful for credit underwriting, vintage monitoring, and portfolio surveillance.

## Methods

- **Outcome:** observed loan duration (`T`) with an event indicator (`E`) for the target credit event.
- **Feature engineering:** numeric conversion, missingness indicators, categorical handling, and feature-list generation.
- **Models:** XGBoost AFT survival model plus Nelson–Aalen cumulative-hazard baseline.
- **Monitoring:** monthly C-index, monthly IBS, cumulative hazard, hazard deltas, and month-by-month SHAP importance.
- **Interpretation:** the saved outputs show that discrimination varies around the random-ranking region in some vintages; therefore the project avoids presenting the model as production-ready.

## Repository map

```text
data/
├── raw/                         # local source data; intentionally not committed
├── interim/                     # local survival table; intentionally not committed
└── processed/                   # local feature matrices; intentionally not committed
notebooks/
├── 01_EDA.ipynb                 # exploratory analysis
├── 02_survival_modeling.ipynb   # curated training entry point
└── 03_evaluation_visualization.ipynb # monthly diagnostics
src/data/                        # dataset construction and feature engineering
src/models/train_.py             # survival training and monthly evaluation
src/models/visual.py             # diagnostic and hazard visualizations
reports/
├── monthly_cindex.csv
├── monthly_ibs.csv
├── monthly_aft_cumulative_hazard.csv
├── monthly_na_delta.csv
├── monthly_shap_dynamic.csv
├── monthly_shap_dynamic_std.csv
├── monthly_top10_shap_longform.csv
└── figures/                     # selected visual outputs
```

## Reproduce

1. Obtain the Lending Club source data and place it in `data/raw/`.
2. Run the data-preparation scripts under `src/data/`.
3. Run `src/models/train_.py` to generate monthly evaluation reports.
4. Open notebooks `01` through `03` from the repository root to inspect the workflow and reports.
5. Run `src/models/visual.py` to render the saved diagnostics.

Install the environment with `pip install -r requirements.txt`.

The raw/intermediate files are excluded from GitHub because they are large loan-level datasets. The small report CSVs are committed so a reviewer can inspect the results without downloading the full data.

## Limitations and next steps

- Vintage-level metrics are volatile, so confidence intervals and bootstrap uncertainty should be added before making a lending decision.
- The next iteration should include temporal holdout evaluation, competing-risks treatment, and explicit calibration plots.
- Reproducibility would improve with a pinned lockfile and a single end-to-end command.

## Portfolio signal

This project demonstrates survival analysis, censoring-aware evaluation, model monitoring by vintage, and explainability—skills that transfer directly to credit-risk and business-analytics roles.
