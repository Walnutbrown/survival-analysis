"""Out-of-time monthly evaluation for the Lending Club AFT model.

This is the portfolio-facing evaluation entry point.  Each month's model is
trained only on earlier origination vintages and scored on the next vintage.
The older ``train_.py`` script is retained for historical figures, but its
in-sample diagnostics are labeled accordingly and should not be quoted as
generalisation performance.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
from sksurv.metrics import integrated_brier_score
from sksurv.util import Surv

# scikit-survival >= 0.28 calls NumPy's newer spelling.  Keep this workflow
# runnable in the pinned NumPy 1.x environment used by the project.
if not hasattr(np, "trapezoid"):  # pragma: no cover - version compatibility
    np.trapezoid = np.trapz

try:  # supports both ``python src/models/...`` and module execution
    from .survival_utils import aft_survival_probability, make_aft_bounds
except ImportError:  # pragma: no cover - exercised by the script entry point
    from survival_utils import aft_survival_probability, make_aft_bounds


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_DIR / "data" / "processed" / "lendingclub_features_for_rf.parquet"
FEATURE_PATH = PROJECT_DIR / "data" / "processed" / "features_final_list_rf.csv"
REPORT_DIR = PROJECT_DIR / "reports"

PARAMS = {
    "objective": "survival:aft",
    "aft_loss_distribution": "extreme",
    "aft_loss_distribution_scale": 1.0,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bynode": 0.8,
    "seed": 42,
    "nthread": -1,
    "verbosity": 0,
}


def _fit(
    train: pd.DataFrame,
    features: list[str],
    num_boost_rounds: int = 100,
) -> xgb.Booster:
    lower, upper = make_aft_bounds(train["T"], train["E"])
    matrix = xgb.DMatrix(train[features])
    matrix.set_float_info("label_lower_bound", lower)
    matrix.set_float_info("label_upper_bound", upper)
    return xgb.train(PARAMS, matrix, num_boost_round=num_boost_rounds)


def evaluate(
    max_train_rows: int | None = None,
    max_months: int | None = None,
    num_boost_rounds: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(DATA_PATH)
    df["issue_d"] = pd.to_datetime(df["issue_d"], errors="coerce")
    df = df.dropna(subset=["issue_d", "T", "E"]).copy()
    df = df[df["T"] >= 0].copy()
    df["issue_month"] = df["issue_d"].dt.to_period("M")

    requested = pd.read_csv(FEATURE_PATH)["feature"].dropna().tolist()
    features = [
        f
        for f in requested
        if f in df.columns and f not in {"T", "E"}
        and pd.api.types.is_numeric_dtype(df[f])
    ]
    if not features:
        raise ValueError("No numeric features available for out-of-time evaluation")

    months = sorted(df["issue_month"].unique())
    if max_months is not None:
        if max_months < 2:
            raise ValueError("max_months must be at least 2")
        months = months[:max_months]
    cindex_records: list[dict] = []
    ibs_records: list[dict] = []
    for train_month, test_month in zip(months, months[1:]):
        train = df[df["issue_month"] <= train_month]
        test = df[df["issue_month"] == test_month]
        if len(train) < 300 or len(test) < 100:
            continue
        if max_train_rows is not None and len(train) > max_train_rows:
            train = train.sample(n=max_train_rows, random_state=42).sort_index()

        model = _fit(train, features, num_boost_rounds=num_boost_rounds)
        pred = model.predict(xgb.DMatrix(test[features]))
        cindex_records.append(
            {
                "train_through": str(train_month),
                "test_month": str(test_month),
                "n_train": len(train),
                "n_test": len(test),
                "c_index": concordance_index(test["T"], pred, test["E"]),
                "c_index_baseline": 0.5,
                "evaluation_scope": "out_of_time_next_vintage",
            }
        )

        # scikit-survival requires evaluation times to lie inside the training
        # support.  Restrict only the IBS scoring sample and report its size.
        max_train_time = float(train["T"].max())
        ibs_test = test[test["T"] <= max_train_time].copy()
        if len(ibs_test) < 50:
            continue
        t_min = max(1e-6, float(train.loc[train["T"] > 0, "T"].min()))
        t_max = min(max_train_time, float(ibs_test["T"].max()))
        if not np.isfinite(t_min) or t_max <= t_min:
            continue
        times = np.linspace(t_min, t_max * 0.999, 50)
        ibs_pred = model.predict(xgb.DMatrix(ibs_test[features]))
        estimate = aft_survival_probability(
            ibs_pred,
            times,
            scale=PARAMS["aft_loss_distribution_scale"],
            distribution=PARAMS["aft_loss_distribution"],
        )
        kmf = KaplanMeierFitter().fit(train["T"], event_observed=train["E"].astype(bool))
        baseline_survival = kmf.survival_function_at_times(times).to_numpy(dtype=float)
        baseline_estimate = np.broadcast_to(
            baseline_survival[None, :], (len(ibs_test), len(times))
        ).copy()
        try:
            ibs = integrated_brier_score(
                Surv.from_arrays(train["E"].astype(bool), train["T"]),
                Surv.from_arrays(ibs_test["E"].astype(bool), ibs_test["T"]),
                estimate,
                times,
            )
            ibs_baseline = integrated_brier_score(
                Surv.from_arrays(train["E"].astype(bool), train["T"]),
                Surv.from_arrays(ibs_test["E"].astype(bool), ibs_test["T"]),
                baseline_estimate,
                times,
            )
        except ValueError:
            # A vintage can still have no overlap after the support check; skip
            # it rather than silently returning an invalid score.
            continue
        ibs_records.append(
            {
                "train_through": str(train_month),
                "test_month": str(test_month),
                "n_train": len(train),
                "n_test_for_ibs": len(ibs_test),
                "ibs": ibs,
                "ibs_baseline_km": ibs_baseline,
                "evaluation_scope": "out_of_time_next_vintage",
            }
        )

    cindex = pd.DataFrame(cindex_records)
    ibs = pd.DataFrame(ibs_records)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cindex.to_csv(REPORT_DIR / "monthly_cindex_oot.csv", index=False)
    ibs.to_csv(REPORT_DIR / "monthly_ibs_oot.csv", index=False)
    return cindex, ibs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional deterministic cap for each expanding training window (smoke runs).",
    )
    parser.add_argument(
        "--max-months",
        type=int,
        default=None,
        help="Evaluate only the first N origination months (must be >= 2).",
    )
    parser.add_argument(
        "--num-boost-rounds",
        type=int,
        default=100,
        help="XGBoost boosting rounds; lower for a bounded smoke run.",
    )
    args = parser.parse_args()
    cindex_df, ibs_df = evaluate(
        max_train_rows=args.max_train_rows,
        max_months=args.max_months,
        num_boost_rounds=args.num_boost_rounds,
    )
    print(f"saved {len(cindex_df)} out-of-time C-index rows and {len(ibs_df)} IBS rows")
