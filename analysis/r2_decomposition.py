"""Why is the best R-squared only 0.130, and how modest are the MAE gains really?

Read-only over saved predictions -- no retraining. Produces three strands of checkable
arithmetic on the paper's own test set (54,270 rows, gated against the Table-2 baseline
row before anything else):

  1. THE MAE FLOOR OF A USELESS FORECAST. The target is 88.8% zeros, and MAE is minimized
     by the conditional median, which is zero for most good-days. Consequently the trivial
     all-zeros forecast attains MAE = mean(y) = 2.239 -- lower than every model in Table 2 --
     while missing every spike in full (Spike MAE = mean positive waste ~= 20) and having
     zero operational value (it never warns). Aggregate MAE alone therefore cannot rank
     forecasts on this target; the paper's joint use of MAE + Zero-Accuracy + Spike-MAE is a
     necessity, not a preference, and "modest" MAE gaps understate the difference between
     useful and useless forecasts. (The h0 run's "Spoilage Threshold" baseline row is in fact
     this degenerate all-zeros forecast -- without stock-age features the rule never fires.)

  2. WHERE THE SQUARED ERROR LIVES. R^2 is dominated by the rare extreme rows: the n=208
     rows with y > 100 (0.38% of the test set) carry a large share of the centered total sum
     of squares, and of every model's remaining squared error. This script quantifies both
     shares for all four loaded prediction sets (7-day baseline, XGBoost-20, XGBoost-48,
     RF-48).

  3. WHAT R^2 WOULD LOOK LIKE IF EVERYTHING EXCEPT THE SPIKES WERE SOLVED. A hypothetical
     forecast that is exactly right on every row with y <= 100 and equals XGBoost-48's
     prediction on the 208 spike rows is pure arithmetic on saved numbers (no model implied);
     its R^2 is the ceiling imposed by the unsolved tail alone. Also reports each model's
     R^2 restricted to the y <= 100 sub-panel (descriptive, same predictions).

Output: results/analysis/{mae_floor.csv, sse_concentration.csv, r2_ceiling.csv}
+ printed summary.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OUT = REPO / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

RESULTS = REPO / "results"  # run folders written by models/train.py (see README protocol)
PREDS = {
    "7-day baseline": RESULTS / "h1_pruned_20" / "predictions_baseline_7d_avg.csv",
    "XGBoost-20": RESULTS / "h1_pruned_20" / "predictions_xgboost.csv",
    "XGBoost-48": RESULTS / "h1_full_48" / "predictions_xgboost.csv",
    "Random Forest-48": RESULTS / "h1_full_48" / "predictions_random_forest.csv",
}
SPIKE_CUT = 100.0  # the paper's own extreme-tail bucket (y > 100, n = 208)


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    """Coefficient of determination (same formula as sklearn's r2_score)."""
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def main() -> None:
    """Run the three decomposition analyses over saved predictions (gated first)."""
    dfs = {k: pd.read_csv(p) for k, p in PREDS.items()}

    # regression gate: paper's baseline row
    b = dfs["7-day baseline"]
    y = b["y_true"].values
    gate = {
        "MAE": round(np.abs(y - b["y_pred"]).mean(), 3),
        "R2": round(r2(y, b["y_pred"].values), 3),
    }
    assert gate == {"MAE": 3.379, "R2": -0.084}, f"REGRESSION GATE FAILED: {gate}"
    print(f"[gate] baseline row reproduced: {gate}")
    # spot-gate the model files against paper Table 2 MAE values
    for name, mae in [("XGBoost-20", 2.585), ("XGBoost-48", 2.574), ("Random Forest-48", 3.113)]:
        got = round(np.abs(dfs[name]["y_true"] - dfs[name]["y_pred"]).mean(), 3)
        assert got == mae, f"gate failed: {name} MAE {got} != paper {mae}"

    n = len(y)
    zero_share = np.mean(y == 0)
    spikes = y > SPIKE_CUT
    print(f"\nn={n}, zero share {zero_share*100:.1f}%, rows with y>{SPIKE_CUT:g}: {spikes.sum()} "
          f"({spikes.mean()*100:.2f}% of test set)")

    # --- 1. MAE floor of the all-zeros forecast -------------------------------------
    zero_fc = {
        "forecast": "all-zeros (conditional-median-style degenerate)",
        "MAE": np.abs(y).mean(),
        "R2": r2(y, np.zeros(n)),
        "ZeroAcc_pct": 100.0,
        "SpikeMAE_nonzero_rows": np.abs(y[y > 0]).mean(),
    }
    pd.DataFrame([zero_fc]).round(4).to_csv(OUT / "mae_floor.csv", index=False)
    print(f"\n[1] all-zeros forecast: MAE {zero_fc['MAE']:.3f} (< best model 2.574), "
          f"R2 {zero_fc['R2']:.4f}, Spike MAE {zero_fc['SpikeMAE_nonzero_rows']:.2f} (misses every spike in full)")

    # --- 2. squared-error concentration in the extreme tail --------------------------
    ss_tot = np.sum((y - y.mean()) ** 2)
    ss_tot_spike_share = np.sum((y[spikes] - y.mean()) ** 2) / ss_tot
    rows = [{
        "quantity": f"share of centered total sum of squares from y>{SPIKE_CUT:g} rows",
        "value_pct": 100 * ss_tot_spike_share,
    }]
    for name, df in dfs.items():
        e2 = (df["y_true"] - df["y_pred"]) ** 2
        rows.append({
            "quantity": f"share of {name} squared error from y>{SPIKE_CUT:g} rows",
            "value_pct": 100 * e2[df["y_true"] > SPIKE_CUT].sum() / e2.sum(),
        })
    conc = pd.DataFrame(rows).round(2)
    conc.to_csv(OUT / "sse_concentration.csv", index=False)
    print(f"\n[2] {conc.to_string(index=False)}")

    # --- 3. R2 ceiling imposed by the unsolved tail ----------------------------------
    ceil_rows = []
    for name, df in dfs.items():
        assert np.allclose(df["y_true"], y)
        hybrid = np.where(spikes, df["y_pred"].values, y)  # perfect off-tail, model on tail
        ceil_rows.append({
            "quantity": f"R2 of hypothetical forecast: exact on all y<=100 rows, {name} on the 208 spike rows",
            "value": r2(y, hybrid),
        })
    for name, df in dfs.items():
        sub = df[df["y_true"] <= SPIKE_CUT]
        ceil_rows.append({
            "quantity": f"R2 of {name} restricted to y<=100 rows (same predictions, descriptive)",
            "value": r2(sub["y_true"].values, sub["y_pred"].values),
        })
    ceil = pd.DataFrame(ceil_rows).round(4)
    ceil.to_csv(OUT / "r2_ceiling.csv", index=False)
    print(f"\n[3] {ceil.to_string(index=False)}")


if __name__ == "__main__":
    main()
