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
- **Interpretation:** the first five next-vintage folds have C-index `0.592–0.628`,
  above the 0.5 tie baseline, but mean IBS is slightly worse than a
  Kaplan–Meier baseline. The project therefore presents ranking signal as a
  diagnostic, not as a calibrated production model.

## Repository map

`MODEL_CARD.md` records the label/censoring contract, the bounded out-of-time
results, and the claims that remain out of scope.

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
├── monthly_cindex.csv         # historical in-sample diagnostic
├── monthly_ibs.csv             # historical in-sample diagnostic
├── monthly_cindex_oot.csv       # next-vintage C-index
├── monthly_ibs_oot.csv          # next-vintage IBS
├── monthly_aft_cumulative_hazard.csv
├── monthly_na_delta.csv
├── monthly_shap_dynamic.csv
├── monthly_shap_dynamic_std.csv
├── monthly_top10_shap_longform.csv
├── validation_run_2026-08-10.md
└── figures/                     # selected visual outputs
```

## Reproduce

1. Obtain the Lending Club source data and place it in `data/raw/`.
2. Run the data-preparation scripts under `src/data/`.
3. Run `src/models/evaluate_out_of_time.py` to generate the portfolio-facing
   out-of-time reports. `src/models/train_.py` is retained for historical
   figures; its C-index/IBS files are explicitly labeled as
   `in_sample_diagnostic` and should not be used as generalisation claims.
4. Open notebooks `01` through `03` from the repository root to inspect the workflow and reports.
5. Run `src/models/visual.py` to render the saved diagnostics.

Install the environment with `pip install -r requirements.txt`.

The raw/intermediate files are excluded from GitHub because they are large loan-level datasets. The small report CSVs are committed so a reviewer can inspect the results without downloading the full data. The historical monthly files are explicitly marked `in_sample_diagnostic`; the OOT files include their train/test vintage and evaluation scope. If the OOT files are absent, no generalisation metric should be quoted.

## Limitations and next steps

- Vintage-level metrics are volatile, so confidence intervals and bootstrap uncertainty should be added before making a lending decision.
- The next iteration should include temporal holdout evaluation, competing-risks treatment, and explicit calibration plots.
- `evaluate_out_of_time.py` now provides the temporal holdout and Kaplan–Meier
  IBS baseline; a pinned lockfile, full-period run, confidence intervals, and
  calibration plots remain follow-up work.

## Portfolio signal

This project demonstrates survival analysis, censoring-aware evaluation, model monitoring by vintage, and explainability—skills that transfer directly to credit-risk and business-analytics roles.
