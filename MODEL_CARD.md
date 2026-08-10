# Lending Club survival model — local validation card

Status: corrected and partially validated locally. Only the out-of-time rows
listed below are shareable as diagnostic evidence; historical in-sample files
remain exploratory.

## Label and censoring

- Data: `663,946` loans, origination months `2019-01` through `2020-09`.
- Event: the repository's `E=1` charged-off/default label (`12,745` events).
- Duration: `T` in months.
- XGBoost AFT labels: event `[T, T]`; right-censored loan `[T, +inf]`.
- Survival probabilities use the configured AFT distribution (`extreme`) and
  its scale, rather than a normal CDF approximation.

## Out-of-time recheck

Command:

```text
python src/models/evaluate_out_of_time.py \
  --max-months 6 --num-boost-rounds 100
```

This trained five expanding-window models and scored the immediately following
origination month. Training windows used all available rows (largest window
`204,798`), with test vintages of `35,881` to `45,451` rows.

| Metric | min | max | mean |
|---|---:|---:|---:|
| C-index | 0.5922 | 0.6285 | 0.6091 |
| IBS | 0.0211 | 0.0343 | 0.0286 |
| Kaplan–Meier baseline IBS | 0.0209 | 0.0337 | 0.0282 |

These are first-five-vintage diagnostics, not a full-period generalisation
claim. The model has useful ranking signal (C-index above the 0.5 tie
baseline), but its IBS is slightly worse than the Kaplan–Meier baseline in
this run, so it is not yet a calibrated survival model. The report files are
`reports/monthly_cindex_oot.csv` and `reports/monthly_ibs_oot.csv`.

## Remaining guardrails

1. Run all eligible vintages and add bootstrap confidence intervals.
2. Audit feature availability at origination and censoring assumptions.
3. Add a simple baseline (Kaplan–Meier or constant-risk model) and compare
   IBS against it.
4. Keep `src/models/train_.py` metrics labeled `in_sample_diagnostic`; the
   committed historical CSVs now carry that field. Do not quote them as
   validation performance.
