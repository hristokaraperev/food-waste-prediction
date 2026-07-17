"""Diebold-Mariano tests: is XGBoost's error significantly lower than each classical baseline's?

Complements the classical-baseline comparison (models/classical_baselines.py), which reports
MAE/R2/Zero-Accuracy differences without a significance test backing an "X beats Y" claim.

Per-good DM test (Diebold & Mariano, 1995), not a single pooled test: each of the 134 goods has
its own 405-day test-period forecast-error series, which is very likely autocorrelated (shared
seasonal/trend structure within a good) and heteroskedastic across goods (some goods waste far
more than others) -- pooling all 54,270 rows into one test would treat them as iid, which they are
not. Per-good testing respects the panel structure; aggregate results are then a count of how many
of the 134 per-good tests reject the null of equal predictive accuracy, in which direction.

Statistical caveats for anyone quoting the counts: (a) the 134 tests are NOT mutually
independent -- goods in the same market share calendar days, weather, and demand shocks, so
their error series are cross-correlated; the counts are a descriptive summary, not 134 iid
trials. (b) No multiple-testing correction is applied here -- at p<0.05, ~7 of 134 tests would
reject by chance alone; a Benjamini-Hochberg pass over the saved per-good p-values (in
dm_test_xgboost_vs_*.csv) is a cheap follow-up if stricter control is wanted.

Loss function: absolute error (matches the paper's headline metric, MAE). Variance estimator:
Newey-West (Bartlett kernel, lag = floor(4*(T/100)^(2/9)) per Newey & West 1994), which is the
standard robust choice for DM tests since squared/absolute loss differentials are typically
autocorrelated even for a well-specified 1-step-ahead forecast.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "analysis"
CLASSICAL_DIR = ROOT / "results" / "classical_baselines"  # written by models/classical_baselines.py
ML_PRED_DIR = ROOT / "results" / "h1_pruned_20"           # written by models/train.py

XGB_PRED = ML_PRED_DIR / "predictions_xgboost.csv"
CLASSICAL_PREDS = {
    "ARIMA": CLASSICAL_DIR / "predictions_arima_per-good_1-step.csv",
    "SARIMA": CLASSICAL_DIR / "predictions_sarima_per-good_1-step.csv",
    "ETS": CLASSICAL_DIR / "predictions_ets_per-good_1-step.csv",
    "Croston": CLASSICAL_DIR / "predictions_croston_per-good_1-step.csv",
    "SBA": CLASSICAL_DIR / "predictions_sba_per-good_1-step.csv",
}


def newey_west_mean_variance(d: np.ndarray) -> float:
    """Newey-West HAC variance of the SAMPLE MEAN of d (not of d itself)."""
    T = len(d)
    max_lag = int(np.floor(4 * (T / 100) ** (2 / 9)))
    d_c = d - d.mean()
    gamma0 = np.sum(d_c * d_c) / T
    var = gamma0
    for lag in range(1, max_lag + 1):
        w = 1 - lag / (max_lag + 1)  # Bartlett kernel
        gamma = np.sum(d_c[lag:] * d_c[:-lag]) / T
        var += 2 * w * gamma
    return max(var / T, 1e-12)  # variance of the mean, floored to avoid div-by-zero


def dm_test(e1: np.ndarray, e2: np.ndarray) -> tuple[float, float]:
    """DM statistic and two-sided p-value for H0: E[|e1|] = E[|e2|] (equal absolute-error loss).

    Negative DM statistic => model 1 (e1) has lower average loss than model 2 (e2).
    h=1 (one-step-ahead), so the Harvey-Leybourne-Newbold small-sample correction
    factor sqrt((T-1)/T) is ~0.9988 at T=405 and is omitted.
    """
    d = np.abs(e1) - np.abs(e2)
    dbar = d.mean()
    var_mean = newey_west_mean_variance(d)
    dm_stat = dbar / np.sqrt(var_mean)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return dm_stat, p_value


def load_errors(path: Path) -> pd.DataFrame:
    """Load a predictions CSV as (GoodID, date, y_true, y_pred) sorted per good."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df[["GoodID", "date", "y_true", "y_pred"]].sort_values(["GoodID", "date"])


def main():
    """Run per-good DM tests of XGBoost-20 vs each classical baseline; save per-good + summary CSVs."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    xgb = load_errors(XGB_PRED)
    xgb_err = (xgb["y_true"] - xgb["y_pred"]).values
    xgb_keyed = xgb.assign(error=xgb_err).set_index(["GoodID", "date"])["error"]

    good_ids = sorted(xgb["GoodID"].unique())
    print(f"Loaded XGBoost predictions: {len(xgb)} rows, {len(good_ids)} goods")

    all_results = []
    for name, path in CLASSICAL_PREDS.items():
        if not path.exists():
            print(f"  [skip] {name}: {path} not found")
            continue
        classical = load_errors(path)
        classical_err = (classical["y_true"] - classical["y_pred"]).values
        classical_keyed = classical.assign(error=classical_err).set_index(["GoodID", "date"])["error"]

        n_xgb_better, n_classical_better, n_no_diff = 0, 0, 0
        per_good_rows = []
        for gid in good_ids:
            e1 = xgb_keyed.loc[gid].values  # XGBoost errors for this good
            e2 = classical_keyed.loc[gid].values  # classical model errors for this good
            if len(e1) != len(e2):
                continue
            dm_stat, p_value = dm_test(e1, e2)
            sig = p_value < 0.05
            if sig and dm_stat < 0:
                n_xgb_better += 1
            elif sig and dm_stat > 0:
                n_classical_better += 1
            else:
                n_no_diff += 1
            per_good_rows.append({
                "GoodID": gid, "comparison": name, "dm_stat": dm_stat, "p_value": p_value,
                "significant_xgb_better": sig and dm_stat < 0,
                "significant_classical_better": sig and dm_stat > 0,
            })

        per_good_df = pd.DataFrame(per_good_rows)
        per_good_df.to_csv(RESULTS_DIR / f"dm_test_xgboost_vs_{name.lower()}.csv", index=False)

        n_total = len(per_good_df)
        summary = {
            "comparison": f"XGBoost vs {name}",
            "n_goods": n_total,
            "pct_xgb_significantly_better": 100 * n_xgb_better / n_total,
            "pct_classical_significantly_better": 100 * n_classical_better / n_total,
            "pct_no_significant_difference": 100 * n_no_diff / n_total,
        }
        all_results.append(summary)
        print(
            f"  XGBoost vs {name}: significant XGBoost-better in {n_xgb_better}/{n_total} goods "
            f"({100*n_xgb_better/n_total:.1f}%), significant {name}-better in "
            f"{n_classical_better}/{n_total} ({100*n_classical_better/n_total:.1f}%), "
            f"no significant difference in {n_no_diff}/{n_total} "
            f"({100*n_no_diff/n_total:.1f}%)"
        )

    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv(RESULTS_DIR / "dm_test_summary.csv", index=False)
    print(f"\nSaved per-good DM test results and summary to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
