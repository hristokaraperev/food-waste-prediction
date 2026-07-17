"""Classical time-series baselines (ARIMA, SARIMA, ETS, Croston/SBA) on the exact Table-2 test rows.

Classical-baseline results reported in the literature (e.g. Wang [3], Opara et al. [5])
come from other, private datasets and are not comparable to this paper's Table 2. This
script implements the same model families directly on our 54,270-row test set so the
comparison is apples-to-apples.

Protocol (must match models/train.py so results are comparable to Table 2):
  - Per good (134 daily series), fit on the 1,904 train days.
  - One-step-ahead forecasts over the 405 test days using REALIZED test-period history
    (frozen parameters via `apply()` + Kalman filter for ARIMA/SARIMA/ETS; sequential state
    updates for Croston/SBA) -- the same information protocol as the paper's 7-day moving-average
    baseline, which uses shift(1).rolling(7) on the concatenated train+test timeline.
  - SARIMA extends the AIC-best non-seasonal (p,q) with a weekly seasonal (P,D,Q)_7 grid,
    falling back to the plain ARIMA forecast per-good if no seasonal candidate improves AIC,
    so weekly seasonality gets a genuine chance rather than being assumed absent.
  - Metrics computed with the same formulas as models/evaluation.py::ResultsCollector
    (via models/metrics.py), identical to Table 2.

Usage:
    python models/classical_baselines.py --n-jobs 12 --models arima,sarima,ets,croston,sba
    python models/classical_baselines.py --resume   # skip goods already checkpointed
"""
from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
logging.getLogger("statsmodels").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

# models/evaluation.py transitively requires torch; metrics.py reimplements its
# formulas verbatim so the classical baselines run without the deep-learning stack.
from metrics import ResultsCollector, save_predictions  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

TARGET = "waste_qty_target"
TRAIN_PATH = ROOT / "artifacts" / "train" / "train_features_final.csv"
TEST_PATH = ROOT / "artifacts" / "test" / "test_features_final.csv"
OUT_DIR = ROOT / "results" / "classical_baselines"
CKPT_DIR = OUT_DIR / "checkpoints"

# 7-day baseline row from Table 2, used as a regression gate.
EXPECTED_BASELINE = {"MAE": 3.379, "R2": -0.084, "RMSE": 28.99}
BASELINE_TOL = 0.02  # 2% relative tolerance


def load_series() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the per-good daily waste series (GoodID, date, target) for train and test."""
    train_df = pd.read_csv(TRAIN_PATH, usecols=["GoodID", "date", TARGET])
    test_df = pd.read_csv(TEST_PATH, usecols=["GoodID", "date", TARGET])
    train_df["date"] = pd.to_datetime(train_df["date"])
    test_df["date"] = pd.to_datetime(test_df["date"])
    train_df = train_df.sort_values(["GoodID", "date"]).reset_index(drop=True)
    test_df = test_df.sort_values(["GoodID", "date"]).reset_index(drop=True)
    return train_df, test_df


def regression_gate(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Reproduce the paper's 7-day baseline on this data before trusting anything else."""
    combined = pd.concat([train_df, test_df], ignore_index=True)
    combined = combined.sort_values(["GoodID", "date"]).reset_index(drop=True)
    combined["_b7"] = (
        combined.groupby("GoodID")[TARGET]
        .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
        .fillna(0)
    )
    test_min_date = test_df["date"].min()
    baseline_test = combined[combined["date"] >= test_min_date].copy()
    baseline_test = baseline_test.sort_values(["date", "GoodID"]).reset_index(drop=True)
    test_sorted = test_df.sort_values(["date", "GoodID"]).reset_index(drop=True)

    assert len(baseline_test) == len(test_sorted) == 54_270, (
        f"Expected 54270 rows, got baseline={len(baseline_test)} test={len(test_sorted)}"
    )

    collector = ResultsCollector()
    row = collector.evaluate(
        test_sorted[TARGET].values, baseline_test["_b7"].values, "7-day Baseline (gate)",
    )
    for key, expected in EXPECTED_BASELINE.items():
        got = row[key]
        rel_err = abs(got - expected) / max(abs(expected), 1e-6)
        assert rel_err < BASELINE_TOL, (
            f"Regression gate FAILED on {key}: expected {expected}, got {got:.3f} "
            f"(rel err {rel_err:.1%}). Do not trust downstream results."
        )
    logger.info("Regression gate PASSED: 7-day baseline reproduces Table 2 within tolerance.")


# ---------------------------------------------------------------------------
# Per-good model fitting
# ---------------------------------------------------------------------------

def fit_arima_ets(y_train: np.ndarray, y_test: np.ndarray) -> dict:
    """Fit ARIMA (AIC grid) and ETS (SES vs. damped Holt, AIC-selected), one-step-ahead over test via apply()."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing

    full = np.concatenate([y_train, y_test])
    n_train = len(y_train)
    out = {}

    # --- ARIMA: AIC grid over (p,0,q) ---
    best_aic, best_order, best_res = np.inf, None, None
    for p in range(3):
        for q in range(3):
            if p == 0 and q == 0:
                continue
            try:
                mod = SARIMAX(
                    y_train, order=(p, 0, q), trend="c",
                    enforce_stationarity=False, enforce_invertibility=False,
                )
                res = mod.fit(disp=False)
                if res.aic < best_aic:
                    best_aic, best_order, best_res = res.aic, (p, 0, q), res
            except Exception:
                continue

    if best_res is not None:
        try:
            applied = best_res.apply(full, refit=False)
            pred = applied.get_prediction(start=n_train, end=len(full) - 1, dynamic=False)
            arima_fc = np.asarray(pred.predicted_mean)
            out["arima"] = {"forecast": arima_fc, "order": best_order, "aic": best_aic, "fallback": False}
        except Exception:
            out["arima"] = None
    else:
        out["arima"] = None

    # --- SARIMA: weekly-seasonal extension of the AIC-best non-seasonal (p,q), mirroring
    # Wang [3]'s use of SARIMA. Grid over (P,D,Q)_7 built on top of the base order rather than a
    # full joint search, to keep runtime bounded across 134 goods while still giving the
    # seasonal component a genuine chance to improve on plain ARIMA.
    if best_order is not None:
        base_p, _, base_q = best_order
        best_sarima_aic, best_sarima_order, best_sarima_res = np.inf, None, None
        for P, D, Q in [(1, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 0), (0, 1, 1), (1, 1, 1)]:
            try:
                mod = SARIMAX(
                    y_train, order=(base_p, 0, base_q), seasonal_order=(P, D, Q, 7),
                    trend="c" if D == 0 else None,
                    enforce_stationarity=False, enforce_invertibility=False,
                )
                res = mod.fit(disp=False)
                if res.aic < best_sarima_aic:
                    best_sarima_aic = res.aic
                    best_sarima_order = (base_p, 0, base_q, P, D, Q, 7)
                    best_sarima_res = res
            except Exception:
                continue

        if best_sarima_res is not None and best_sarima_aic < best_aic:
            try:
                applied = best_sarima_res.apply(full, refit=False)
                pred = applied.get_prediction(start=n_train, end=len(full) - 1, dynamic=False)
                sarima_fc = np.asarray(pred.predicted_mean)
                out["sarima"] = {
                    "forecast": sarima_fc, "order": best_sarima_order,
                    "aic": best_sarima_aic, "fallback": False,
                }
            except Exception:
                out["sarima"] = None
        elif best_res is not None:
            # Seasonal terms did not improve AIC over plain ARIMA for this good -- fall back
            # to reusing the plain ARIMA forecast rather than forcing a worse seasonal fit.
            out["sarima"] = dict(out["arima"]) if out.get("arima") else None
            if out["sarima"] is not None:
                out["sarima"]["order"] = best_order + (0, 0, 0, 7)
                out["sarima"]["fallback"] = "no_seasonal_gain"
        else:
            out["sarima"] = None
    else:
        out["sarima"] = None

    # --- ETS: SES vs. damped additive Holt, AIC-selected ---
    # The statespace ExponentialSmoothing class is required for the frozen-parameter
    # one-step-ahead protocol (`apply()` + Kalman filter), but unlike the holtwinters
    # class it has no `seasonal_periods` argument, so no seasonal ETS candidate is
    # part of this grid; weekly seasonality is covered by the SARIMA row instead.
    # Multiplicative variants are undefined on zero-heavy data.
    ets_configs = [
        {"trend": None, "seasonal": None},                      # SES
        {"trend": "add", "damped_trend": True, "seasonal": None},  # damped Holt
    ]
    best_ets_aic, best_ets_cfg, best_ets_res = np.inf, None, None
    for cfg in ets_configs:
        try:
            mod = ExponentialSmoothing(y_train, **cfg)
            res = mod.fit(disp=False)
            if res.aic < best_ets_aic:
                best_ets_aic, best_ets_cfg, best_ets_res = res.aic, cfg, res
        except Exception:
            continue

    if best_ets_res is not None:
        try:
            applied = best_ets_res.apply(full, refit=False)
            pred = applied.get_prediction(start=n_train, end=len(full) - 1)
            ets_fc = np.asarray(pred.predicted_mean)
            out["ets"] = {"forecast": ets_fc, "config": best_ets_cfg, "aic": best_ets_aic, "fallback": False}
        except Exception:
            out["ets"] = None
    else:
        out["ets"] = None

    return out


def croston_sba(
    y_train: np.ndarray, y_test: np.ndarray, variant: str = "croston",
) -> tuple[np.ndarray, float]:
    """Hand-rolled Croston (1972) / Syntetos-Boylan Approximation for intermittent demand.

    Decomposes the series into non-zero demand sizes and inter-demand intervals, applies SES
    to each, and forecasts demand-rate = size_estimate / interval_estimate (SBA multiplies by
    (1 - alpha/2) to correct Croston's known positive bias). State is updated sequentially
    through the test window using realized values (same one-step-ahead protocol as the other
    baselines) rather than held frozen for the full 405-day horizon.

    Returns:
        (one-step-ahead forecasts for the test window, selected alpha)
    """
    full = np.concatenate([y_train, y_test])
    n_train = len(y_train)

    # Select alpha on the last 10% of train by MAE (analogous to the paper's validation split).
    val_frac = 0.1
    val_size = max(1, int(n_train * val_frac))
    fit_size = n_train - val_size

    def _run(alpha: float, series: np.ndarray, horizon: int) -> np.ndarray:
        """Run Croston/SBA online over `series`, returning one-step-ahead forecasts for the
        last `horizon` points (using only information strictly before each point)."""
        z = None  # demand-size estimate
        p = None  # interval estimate
        q = 0     # periods since last non-zero demand
        forecasts = np.zeros(len(series))
        first_demand_seen = False

        for t in range(len(series)):
            # Forecast for time t uses state built from series[:t] only.
            if z is None or p is None:
                forecasts[t] = 0.0
            else:
                rate = z / p
                forecasts[t] = rate * (1 - alpha / 2) if variant == "sba" else rate

            q += 1
            if series[t] > 0:
                if not first_demand_seen:
                    z, p = series[t], q
                    first_demand_seen = True
                else:
                    z = z + alpha * (series[t] - z)
                    p = p + alpha * (q - p)
                q = 0

        return forecasts[-horizon:] if horizon > 0 else forecasts[0:0]

    alpha_grid = [0.05, 0.1, 0.2, 0.3]
    best_alpha, best_mae = 0.1, np.inf
    for alpha in alpha_grid:
        val_fc = _run(alpha, full[:n_train], val_size)
        val_true = full[fit_size:n_train]
        mae = float(np.mean(np.abs(val_true - val_fc))) if len(val_true) else np.inf
        if mae < best_mae:
            best_mae, best_alpha = mae, alpha

    test_fc = _run(best_alpha, full, len(y_test))
    return test_fc, best_alpha


# ---------------------------------------------------------------------------
# Per-good driver (checkpointed)
# ---------------------------------------------------------------------------

def process_good(good_id, train_df: pd.DataFrame, test_df: pd.DataFrame, models: list[str], resume: bool) -> dict:
    """Fit the requested model families for one good and checkpoint its forecasts.

    Writes good_<id>.csv (per-day forecasts per model) and fitlog_<id>.csv
    (selected orders/alphas, AICs, fallback flags) so interrupted runs can
    resume. Models that fail fall back to the train mean (ARIMA family) or
    zeros (Croston/SBA), flagged in the fit log.
    """
    ckpt_path = CKPT_DIR / f"good_{good_id}.csv"
    if resume and ckpt_path.exists():
        return {"good_id": good_id, "status": "cached"}

    y_train = train_df.loc[train_df["GoodID"] == good_id, TARGET].values.astype(float)
    y_test = test_df.loc[test_df["GoodID"] == good_id, TARGET].values.astype(float)
    dates_test = test_df.loc[test_df["GoodID"] == good_id, "date"].values

    result = {"date": dates_test, "GoodID": good_id, "y_true": y_test}
    fit_log = {"GoodID": good_id}

    # ARIMA + SARIMA + ETS
    if "arima" in models or "sarima" in models or "ets" in models:
        try:
            ae = fit_arima_ets(y_train, y_test)
        except Exception as e:
            ae = {"arima": None, "sarima": None, "ets": None}
            fit_log["arima_ets_error"] = str(e)

        for key in ("arima", "sarima", "ets"):
            if key in models:
                info = ae.get(key)
                if info is not None:
                    result[f"{key}_pred"] = np.maximum(info["forecast"], 0)
                    fit_log[f"{key}_order"] = str(info.get("order", info.get("config")))
                    fit_log[f"{key}_aic"] = info["aic"]
                    fit_log[f"{key}_fallback"] = info.get("fallback", False)
                else:
                    # Fallback: train mean (constant), flagged for the fit log.
                    fallback_val = float(np.mean(y_train)) if len(y_train) else 0.0
                    result[f"{key}_pred"] = np.full(len(y_test), max(fallback_val, 0.0))
                    fit_log[f"{key}_fallback"] = True

    if "croston" in models:
        try:
            fc, alpha = croston_sba(y_train, y_test, variant="croston")
            result["croston_pred"] = np.maximum(fc, 0)
            fit_log["croston_alpha"] = alpha
        except Exception as e:
            result["croston_pred"] = np.zeros(len(y_test))
            fit_log["croston_fallback"] = True
            fit_log["croston_error"] = str(e)

    if "sba" in models:
        try:
            fc, alpha = croston_sba(y_train, y_test, variant="sba")
            result["sba_pred"] = np.maximum(fc, 0)
            fit_log["sba_alpha"] = alpha
        except Exception as e:
            result["sba_pred"] = np.zeros(len(y_test))
            fit_log["sba_fallback"] = True
            fit_log["sba_error"] = str(e)

    df = pd.DataFrame(result)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ckpt_path, index=False)
    pd.DataFrame([fit_log]).to_csv(CKPT_DIR / f"fitlog_{good_id}.csv", index=False)
    return {"good_id": good_id, "status": "done"}


def main():
    """CLI driver: regression gate, parallel per-good fits, assembly, scoring, saving."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--models", type=str, default="arima,sarima,ets,croston,sba")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    models = args.models.split(",")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading train/test series...")
    train_df, test_df = load_series()

    logger.info("Running regression gate (7-day baseline must reproduce Table 2)...")
    regression_gate(train_df, test_df)

    good_ids = sorted(train_df["GoodID"].unique())
    logger.info("Fitting %d goods x models=%s (n_jobs=%d)...", len(good_ids), models, args.n_jobs)

    Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(process_good)(gid, train_df, test_df, models, args.resume) for gid in good_ids
    )

    logger.info("Assembling checkpointed results...")
    all_dfs = [pd.read_csv(CKPT_DIR / f"good_{gid}.csv") for gid in good_ids]
    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df["date"] = pd.to_datetime(full_df["date"])
    full_df = full_df.sort_values(["date", "GoodID"]).reset_index(drop=True)

    fit_logs = pd.concat(
        [pd.read_csv(CKPT_DIR / f"fitlog_{gid}.csv") for gid in good_ids], ignore_index=True,
    )
    fit_logs.to_csv(OUT_DIR / "fit_log.csv", index=False)

    assert len(full_df) == 54_270, f"Expected 54270 assembled rows, got {len(full_df)}"

    test_sorted = test_df.sort_values(["date", "GoodID"]).reset_index(drop=True)
    y_true = test_sorted[TARGET].values
    assert np.allclose(full_df["y_true"].values, y_true), "y_true mismatch after assembly/sort"

    collector = ResultsCollector()
    # No commas in labels: metrics.py's save_predictions() derives filenames from the label via
    # simple char-stripping that does not remove commas.
    model_labels = {
        "arima_pred": "ARIMA (per-good 1-step)",
        "sarima_pred": "SARIMA (per-good 1-step)",
        "ets_pred": "ETS (per-good 1-step)",
        "croston_pred": "Croston (per-good 1-step)",
        "sba_pred": "SBA (per-good 1-step)",
    }
    for col, label in model_labels.items():
        if col not in full_df.columns:
            continue
        y_pred = full_df[col].values
        collector.evaluate(y_true, y_pred, label)
        save_predictions(y_true, y_pred, label, OUT_DIR, test_sorted)

    collector.save(OUT_DIR / "results_summary_classical.csv")

    # Merge with the ML-model runs (produced by models/train.py, see the README's
    # reproduction protocol) for a combined Table-2-style view.
    for regime in ("h1_pruned_20", "h1_full_48"):
        table2_path = ROOT / "results" / regime / "results_summary.csv"
        if table2_path.exists():
            table2 = pd.read_csv(table2_path)
            merged = pd.concat([table2, collector.to_dataframe()], ignore_index=True)
            out_path = OUT_DIR / f"table2_combined_{regime}.csv"
            merged.to_csv(out_path, index=False)
            logger.info("Combined Table-2 (%s) + classical results -> %s", regime, out_path)

    fallback_rate = {
        col: fit_logs[col].mean() if col in fit_logs.columns else None
        for col in ("arima_fallback", "ets_fallback", "croston_fallback", "sba_fallback")
    }
    logger.info("Fallback rates: %s", fallback_rate)
    logger.info("Done. Results in %s", OUT_DIR)


if __name__ == "__main__":
    main()
