"""Statistical significance and confidence intervals for the paper's MAIN comparisons.

analysis/diebold_mariano.py covers XGBoost-20 vs the five classical baselines. This
script extends the same per-good Diebold-Mariano machinery (imported, not reimplemented)
to the paper's headline comparisons, and adds cluster-bootstrap confidence intervals:

  A. each model (pruned 20-feature regime) vs the 7-day moving-average baseline
     -- the "all learned models improve on the baseline" claim;
  B. same model, 20-feature vs 7-feature regime -- the 17.3--19.3% MAE-drop claim
     (Causal TCN excluded, see REGIME7_TCN_NOTE below);
  C. same model, 48-feature vs 20-feature regime -- the "plateau" claim;
  D. KM vs no-KM ablation pairs (XGBoost/LightGBM/Ensemble, both regimes)
     -- the paper's Table 3 deltas.

Statistical protocol (same as analysis/diebold_mariano.py, caveats included verbatim):
per-good DM tests on each good's 405-day absolute-error series with Newey-West HAC
variance; the 134 tests are NOT mutually independent (goods share market-wide shocks),
so counts are a descriptive summary. Additionally, a Benjamini-Hochberg FDR (5%) pass
runs over the per-good p-values of each comparison.

Confidence intervals: cluster bootstrap over GOODS (resample the 134 goods with
replacement, keeping each good's full 405-day error series intact -- respects
within-good temporal autocorrelation; cross-good correlation remains unmodeled, so the
CIs are approximate in the same sense the DM counts are descriptive). B=2000, seed=42,
percentile CIs. Paired deltas are computed on the same resampled goods, so the delta
CI accounts for the strong positive correlation between the two models' errors.

Regression gates:
  1. the 7-day baseline row of paper Table 2 must be reproduced exactly from
     predictions_baseline_7d_avg.csv before anything else is trusted;
  2. every loaded predictions file must reproduce the MAE recorded in its own run
     folder's results_summary.csv to 1e-6 (catches wrong-folder / stale-run mistakes);
  3. the DM pathway here must reproduce analysis/diebold_mariano.py's XGBoost-20 vs
     ETS counts from results/analysis/dm_test_summary.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
RESULTS_OUT = REPO / "results" / "analysis"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from diebold_mariano import dm_test  # noqa: E402  (reuse, don't reimplement)

# --- prediction sources ------------------------------------------------------------
# Regime -> run folder, as produced by models/train.py under the README's reproduction
# protocol. The "noKM" runs are the KM-ablation counterparts: the same protocol re-run
# on feature panels without the four km_* columns (see ablation/make_ablation_set.py),
# with results written to results/no_km/.
REGIME_DIRS = {
    "7": REPO / "results" / "h0_baseline_7",
    "20": REPO / "results" / "h1_pruned_20",
    "48": REPO / "results" / "h1_full_48",
    "20noKM": REPO / "results" / "no_km" / "h1_pruned_20",
    "48noKM": REPO / "results" / "no_km" / "h1_full_48",
}
REGIME7_TCN_NOTE = (
    "Causal TCN excluded from 20-vs-7 tests: TCN training is not reproducible across "
    "runs (as the paper notes), so saved 7-feature TCN predictions need not match the "
    "paper's Table 2 TCN-7 row."
)

# model key -> (predictions filename stem, Model-name prefix in results_summary.csv)
MODELS = {
    "xgboost": ("predictions_xgboost.csv", "XGBoost"),
    "lightgbm": ("predictions_lightgbm.csv", "LightGBM"),
    "ensemble_hurdle": ("predictions_ensemble_hurdle.csv", "Ensemble"),
    "random_forest": ("predictions_random_forest.csv", "Random Forest"),
    "lstm": ("predictions_lstm.csv", "LSTM"),
    "tabnet": ("predictions_tabnet.csv", "TabNet"),
    "causal_tcn": ("predictions_causal_tcn.csv", "Causal TCN"),
}
BASELINE_FILE = REGIME_DIRS["20"] / "predictions_baseline_7d_avg.csv"
ETS_FILE = REPO / "results" / "classical_baselines" / "predictions_ets_per-good_1-step.csv"
CLASSICAL_DM_SUMMARY = RESULTS_OUT / "dm_test_summary.csv"  # written by analysis/diebold_mariano.py

N_BOOT = 2000
SEED = 42
ALPHA = 0.05


# --- loading and gates --------------------------------------------------------------
def load_preds(path: Path) -> pd.DataFrame:
    """Load a predictions CSV as (GoodID, date, y_true, y_pred) sorted per good."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df[["GoodID", "date", "y_true", "y_pred"]].sort_values(["GoodID", "date"]).reset_index(drop=True)


def paper_metrics(df: pd.DataFrame) -> dict:
    """Reimplements models/evaluation.py::ResultsCollector.evaluate() core metrics."""
    y, yhat = df["y_true"].values, df["y_pred"].values
    err = y - yhat
    ss_res = np.sum(err**2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    zero_mask = y == 0
    return {
        "MAE": np.abs(err).mean(),
        "R2": 1 - ss_res / ss_tot,
        "RMSE": np.sqrt((err**2).mean()),
        "ZeroAcc_pct": 100 * (yhat[zero_mask] < 0.5).mean(),
        "SpikeMAE": np.abs(err[~zero_mask]).mean(),
    }


def gate_baseline() -> None:
    """Gate 1: abort unless the saved 7-day baseline reproduces the paper's Table-2 row."""
    m = paper_metrics(load_preds(BASELINE_FILE))
    expected = {"MAE": 3.379, "R2": -0.084, "RMSE": 28.99, "ZeroAcc_pct": 81.40, "SpikeMAE": 18.76}
    for k, v in expected.items():
        got = round(m[k], 2 if k in ("RMSE", "ZeroAcc_pct", "SpikeMAE") else 3)
        assert got == v, f"REGRESSION GATE FAILED: baseline {k} = {got}, paper says {v}"
    print("[gate 1] 7-day baseline row reproduced exactly:", {k: round(v, 3) for k, v in m.items()})


def gate_against_summary(df: pd.DataFrame, regime: str, model_key: str) -> None:
    """Gate 2: a loaded predictions file must reproduce its own run's recorded MAE."""
    summary = pd.read_csv(REGIME_DIRS[regime] / "results_summary.csv")
    prefix = MODELS[model_key][1]
    row = summary[summary["Model"].str.startswith(prefix)]
    assert len(row) == 1, f"gate: {prefix} not found once in {regime} results_summary.csv"
    expected_mae = row["MAE"].iloc[0]
    got = np.abs(df["y_true"] - df["y_pred"]).mean()
    assert abs(got - expected_mae) < 1e-6, (
        f"REGRESSION GATE FAILED: {model_key}@{regime} MAE {got} != summary {expected_mae}"
    )


_cache: dict[tuple[str, str], pd.DataFrame] = {}


def get(regime: str, model_key: str) -> pd.DataFrame:
    """Load (and cache) one model's predictions for one regime, gated against its summary."""
    key = (regime, model_key)
    if key not in _cache:
        df = load_preds(REGIME_DIRS[regime] / MODELS[model_key][0])
        gate_against_summary(df, regime, model_key)
        _cache[key] = df
    return _cache[key]


def align(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Inner-join two prediction panels on (GoodID, date).

    The sequence models (LSTM, Causal TCN) only predict 398 of the 405 test days per
    good -- their 7-day look-back consumes the first test week, so their files have
    53,332 rows starting 2025-03-10 (and their paper Table 2 metrics are computed on
    that subset; results_summary_aligned.csv in each run folder holds the
    common-subset metrics for all models). Comparisons involving a sequence model are
    therefore run on the 53,332-row intersection; all others on the full 54,270 rows.
    The row count is recorded per comparison in the output summary.
    """
    m = a.merge(b, on=["GoodID", "date"], suffixes=("_a", "_b"))
    assert {len(a), len(b)} <= {54270, 53332}, f"unexpected panel sizes: {len(a)}, {len(b)}"
    assert len(m) == min(len(a), len(b)), f"alignment lost rows: {len(m)}"
    assert np.allclose(m["y_true_a"], m["y_true_b"]), "y_true mismatch between prediction files"
    m["e_a"] = m["y_true_a"] - m["y_pred_a"]
    m["e_b"] = m["y_true_b"] - m["y_pred_b"]
    return m


# --- DM tests -----------------------------------------------------------------------
def bh_reject(pvals: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg step-up; returns boolean rejection mask."""
    n = len(pvals)
    order = np.argsort(pvals)
    thresh = q * (np.arange(1, n + 1)) / n
    passed = pvals[order] <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def dm_comparison(name: str, merged: pd.DataFrame, slug: str) -> dict:
    """Per-good DM tests of model a vs model b (negative DM stat => a better)."""
    rows = []
    for gid, g in merged.groupby("GoodID"):
        stat, p = dm_test(g["e_a"].values, g["e_b"].values)
        rows.append({"GoodID": gid, "dm_stat": stat, "p_value": p})
    per_good = pd.DataFrame(rows)
    per_good["sig_raw"] = per_good["p_value"] < ALPHA
    per_good["sig_bh"] = bh_reject(per_good["p_value"].values, ALPHA)
    per_good.to_csv(RESULTS_OUT / f"dm_pergood_{slug}.csv", index=False)

    n = len(per_good)
    neg = per_good["dm_stat"] < 0
    out = {
        "comparison": name,
        "n_goods": n,
        "a_better_raw": int((per_good["sig_raw"] & neg).sum()),
        "b_better_raw": int((per_good["sig_raw"] & ~neg).sum()),
        "no_diff_raw": int((~per_good["sig_raw"]).sum()),
        "a_better_bh": int((per_good["sig_bh"] & neg).sum()),
        "b_better_bh": int((per_good["sig_bh"] & ~neg).sum()),
        "no_diff_bh": int((~per_good["sig_bh"]).sum()),
    }
    print(
        f"  DM {name}: a-better {out['a_better_raw']}/{n} raw ({out['a_better_bh']} BH), "
        f"b-better {out['b_better_raw']} raw ({out['b_better_bh']} BH), "
        f"no-diff {out['no_diff_raw']} raw"
    )
    return out


# --- cluster bootstrap ---------------------------------------------------------------
def bootstrap_delta(merged: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Cluster bootstrap over goods: CI on MAE_a, MAE_b, delta, and relative delta."""
    per_good = merged.groupby("GoodID").agg(
        sa=("e_a", lambda e: np.abs(e).sum()),
        sb=("e_b", lambda e: np.abs(e).sum()),
        n=("e_a", "size"),
    )
    sa, sb, n = per_good["sa"].values, per_good["sb"].values, per_good["n"].values
    G = len(per_good)
    idx = rng.integers(0, G, size=(N_BOOT, G))
    tot_n = n[idx].sum(axis=1)
    mae_a = sa[idx].sum(axis=1) / tot_n
    mae_b = sb[idx].sum(axis=1) / tot_n
    delta = mae_a - mae_b
    rel = delta / mae_b
    point_a, point_b = sa.sum() / n.sum(), sb.sum() / n.sum()
    ci = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))  # noqa: E731
    return {
        "mae_a": point_a, "mae_a_lo": ci(mae_a)[0], "mae_a_hi": ci(mae_a)[1],
        "mae_b": point_b, "mae_b_lo": ci(mae_b)[0], "mae_b_hi": ci(mae_b)[1],
        "delta": point_a - point_b, "delta_lo": ci(delta)[0], "delta_hi": ci(delta)[1],
        "rel_pct": 100 * (point_a - point_b) / point_b,
        "rel_pct_lo": 100 * ci(rel)[0], "rel_pct_hi": 100 * ci(rel)[1],
    }


# --- main ----------------------------------------------------------------------------
def main() -> None:
    """Run the gates, then the four comparison families (DM tests + bootstrap CIs)."""
    gate_baseline()

    baseline = load_preds(BASELINE_FILE)

    # gate 3: reproduce analysis/diebold_mariano.py's XGBoost-20 vs ETS counts through this pathway
    ets = load_preds(ETS_FILE)
    merged = align(get("20", "xgboost"), ets)
    sanity = dm_comparison("SANITY XGB-20 vs ETS", merged, "sanity_xgb20_vs_ets")
    classical_dm = pd.read_csv(CLASSICAL_DM_SUMMARY)
    ref = classical_dm[classical_dm["comparison"] == "XGBoost vs ETS"].iloc[0]
    got_pct = 100 * sanity["a_better_raw"] / sanity["n_goods"]
    assert abs(got_pct - ref["pct_xgb_significantly_better"]) < 1e-9, (
        f"GATE 3 FAILED: {got_pct} vs diebold_mariano.py's {ref['pct_xgb_significantly_better']}"
    )
    print(f"[gate 3] diebold_mariano.py's XGB-20 vs ETS counts reproduced ({got_pct:.1f}% XGB-better)\n")

    rng = np.random.default_rng(SEED)
    dm_rows, boot_rows = [], []

    def run(name: str, slug: str, a: pd.DataFrame, b: pd.DataFrame, family: str) -> None:
        """Align two prediction panels, run the DM tests and the bootstrap, record both."""
        m = align(a, b)
        row = dm_comparison(name, m, slug)
        row["family"] = family
        row["n_rows"] = len(m)
        dm_rows.append(row)
        boot = bootstrap_delta(m, rng)
        boot.update({"comparison": name, "family": family})
        boot_rows.append(boot)

    # A. model-20 vs 7-day baseline (all seven models; within one saved run each)
    for key in MODELS:
        run(f"{MODELS[key][1]}-20 vs 7-day baseline", f"{key}20_vs_baseline", get("20", key), baseline, "A_vs_baseline")

    # B. 20-feature vs 7-feature regime (TCN excluded, see REGIME7_TCN_NOTE)
    for key in [k for k in MODELS if k != "causal_tcn"]:
        run(f"{MODELS[key][1]}-20 vs {MODELS[key][1]}-7", f"{key}20_vs_{key}7", get("20", key), get("7", key), "B_regime_7to20")

    # C. 48-feature vs 20-feature regime (all models valid)
    for key in MODELS:
        run(f"{MODELS[key][1]}-48 vs {MODELS[key][1]}-20", f"{key}48_vs_{key}20", get("48", key), get("20", key), "C_regime_20to48")

    # D. KM ablation: with-KM vs without-KM (negative delta => KM helps)
    for key in ["xgboost", "lightgbm", "ensemble_hurdle"]:
        run(f"{MODELS[key][1]}-20 KM vs no-KM", f"{key}20_km_vs_nokm", get("20", key), get("20noKM", key), "D_km_ablation_pruned")
        run(f"{MODELS[key][1]}-48 KM vs no-KM", f"{key}48_km_vs_nokm", get("48", key), get("48noKM", key), "D_km_ablation_full")

    dm_df = pd.DataFrame(dm_rows)
    dm_df.to_csv(RESULTS_OUT / "dm_main_comparisons_summary.csv", index=False)
    boot_df = pd.DataFrame(boot_rows)[
        ["family", "comparison", "mae_a", "mae_a_lo", "mae_a_hi", "mae_b", "mae_b_lo", "mae_b_hi",
         "delta", "delta_lo", "delta_hi", "rel_pct", "rel_pct_lo", "rel_pct_hi"]
    ]
    boot_df.to_csv(RESULTS_OUT / "bootstrap_delta_ci.csv", index=False)

    # bootstrap CI sanity: every point estimate must lie inside its own CI
    ok = ((boot_df["delta_lo"] <= boot_df["delta"]) & (boot_df["delta"] <= boot_df["delta_hi"])).all()
    assert ok, "bootstrap sanity failed: point estimate outside its own CI"
    print(f"\nSaved {len(dm_df)} DM comparisons and bootstrap CIs to {RESULTS_OUT}")
    print(REGIME7_TCN_NOTE)


if __name__ == "__main__":
    main()
