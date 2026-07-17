"""
Evaluation helpers, result persistence, and SHAP analysis for waste prediction.

Exports:
    ResultsCollector          — accumulates metrics across models and saves to CSV
    save_predictions          — per-row predictions CSV
    save_feature_importance   — sorted feature importance CSV
    save_run_metadata         — JSON run metadata for reproducibility
    run_tree_shap_analysis    — orchestrates SHAP for all tree-based models
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, d2_tweedie_score

# Import shared constants from sibling module (models/ on sys.path).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from definitions import SEED, TWEEDIE_P, LOOKBACK, NN_EPOCHS, device

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

logger = logging.getLogger(__name__)

# Column roles — must match train.py
TARGET_REGRESSION = "waste_qty_target"
ID_COLS = ["GoodID", "date"]

# ---------------------------------------------------------------------------
# SHAP configuration
# ---------------------------------------------------------------------------

SHAP_MAX_EXPLAIN_ROWS = 5_000
SHAP_BACKGROUND_SIZE = 100
SHAP_FEATURE_PERTURBATION = "interventional"
SHAP_MAX_DISPLAY = 20
SHAP_PLOT_DPI = 150
SHAP_MIN_VERSION = "0.45.1"


# =========================================================================
# Results collection
# =========================================================================

class ResultsCollector:
    """Collects evaluation metrics across models and saves to disk."""

    def __init__(self):
        """Start with an empty list of metric rows."""
        self._rows: list[dict] = []

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        p: float = 1.5,
    ) -> dict:
        """Compute and store metrics for a single model.

        Metrics:
            R²  — coefficient of determination
            D²  — Tweedie deviance score
            MAE / RMSE — overall error magnitude
            NMAE_pct — normalised MAE as % of mean target
            Zero_Accuracy_pct — % of true-zero rows predicted < 0.5
            Spike_MAE — MAE on non-zero-waste days only
        """
        y_pred = np.maximum(y_pred, 0)

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)

        try:
            floor = max(float(np.mean(y_true)) * 1e-3, 1e-3)
            y_pred_clipped = np.maximum(y_pred, floor)
            d2 = d2_tweedie_score(y_true, y_pred_clipped, power=p)
        except Exception:
            d2 = np.nan

        mean_y = np.mean(y_true)
        nmae = (mae / mean_y) * 100 if mean_y > 0 else 0.0

        zero_mask = y_true == 0
        pred_zero_mask = y_pred < 0.5
        zero_accuracy = (
            np.mean(pred_zero_mask[zero_mask]) * 100
            if np.sum(zero_mask) > 0
            else 0.0
        )

        non_zero_mask = y_true > 0
        spike_mae = (
            mean_absolute_error(y_true[non_zero_mask], y_pred[non_zero_mask])
            if np.sum(non_zero_mask) > 0
            else 0.0
        )

        row = {
            "Model": model_name,
            "R2": r2,
            "D2": d2,
            "MAE": mae,
            "NMAE_pct": nmae,
            "RMSE": rmse,
            "Zero_Accuracy_pct": zero_accuracy,
            "Spike_MAE": spike_mae,
        }
        self._rows.append(row)

        logger.info("--- %s ---", model_name)
        logger.info(
            "  R²=%.4f  D²=%.4f  MAE=%.2f  RMSE=%.2f  NMAE=%.1f%%  ZeroAcc=%.1f%%  SpkMAE=%.2f",
            r2, d2, mae, rmse, nmae, zero_accuracy, spike_mae,
        )

        return row

    def to_dataframe(self) -> pd.DataFrame:
        """Return the collected rows as a DataFrame (one row per evaluated model)."""
        return pd.DataFrame(self._rows)

    def save(self, path: Path) -> None:
        """Write the collected metrics table to CSV."""
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        logger.info("Results summary saved to %s", path)


# =========================================================================
# Persistence helpers
# =========================================================================

def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: Path,
    index_df: pd.DataFrame | None = None,
) -> None:
    """Save per-row predictions alongside actuals to CSV."""
    y_pred_clamped = np.maximum(y_pred, 0)
    pred_df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred_clamped,
        "error": y_true - y_pred_clamped,
        "abs_error": np.abs(y_true - y_pred_clamped),
    })

    if index_df is not None:
        offset = len(index_df) - len(y_true)
        aligned = index_df.iloc[offset:].reset_index(drop=True)
        for col in ID_COLS:
            if col in aligned.columns:
                pred_df[col] = aligned[col].values

    safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    path = output_dir / f"predictions_{safe_name}.csv"
    pred_df.to_csv(path, index=False)
    logger.info("Predictions saved to %s", path)


def save_feature_importance(
    importances: np.ndarray,
    feature_names: list[str],
    model_name: str,
    output_dir: Path,
) -> None:
    """Save feature importances sorted by magnitude."""
    fi_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    path = output_dir / f"feature_importance_{safe_name}.csv"
    fi_df.to_csv(path, index=False)
    logger.info("Feature importance saved to %s", path)


def save_run_metadata(
    feature_names: list[str],
    data_info: dict,
    output_dir: Path,
    train_path: Path,
    test_path: Path,
) -> None:
    """Save run metadata as JSON for reproducibility."""
    metadata = {
        "run_timestamp": datetime.now().isoformat(),
        "target": TARGET_REGRESSION,
        "n_features": len(feature_names),
        "features": feature_names,
        "train_file": str(train_path),
        "test_file": str(test_path),
        "train_rows": int(len(data_info["y_train"])),
        "test_rows": int(len(data_info["y_test"])),
        "train_date_range": [
            str(data_info["train_df"]["date"].iloc[0]),
            str(data_info["train_df"]["date"].iloc[-1]),
        ],
        "test_date_range": [
            str(data_info["test_df"]["date"].iloc[0]),
            str(data_info["test_df"]["date"].iloc[-1]),
        ],
        "lookback": LOOKBACK,
        "nn_epochs": NN_EPOCHS,
        "tweedie_p": TWEEDIE_P,
        "seed": SEED,
        "device": str(device),
    }
    path = output_dir / "run_metadata.json"
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Run metadata saved to %s", path)


# =========================================================================
# SHAP analysis
# =========================================================================

def _check_shap_version() -> bool:
    """Verify that the installed SHAP version is safe for Tweedie objectives.

    SHAP < 0.45.1 has a bug where the base_score attribute is broken for
    Tweedie/Poisson/Gamma losses, causing SHAP values to fail additivity.
    """
    from packaging.version import Version

    installed = Version(shap.__version__)
    required = Version(SHAP_MIN_VERSION)
    if installed < required:
        logger.warning(
            "SHAP %s is installed but >= %s is required for correct "
            "Tweedie base_score handling.  SHAP analysis will be skipped. "
            "Upgrade with: pip install 'shap>=%s'",
            shap.__version__, SHAP_MIN_VERSION, SHAP_MIN_VERSION,
        )
        return False
    logger.debug("SHAP version %s OK (>= %s).", shap.__version__, SHAP_MIN_VERSION)
    return True


def compute_tree_shap(
    model,
    X_train: np.ndarray,
    X_explain: np.ndarray,
    feature_names: list[str],
    model_label: str,
    max_explain: int = SHAP_MAX_EXPLAIN_ROWS,
    background_size: int = SHAP_BACKGROUND_SIZE,
) -> shap.Explanation | None:
    """Compute SHAP values for a single tree-based model.

    Uses TreeExplainer in interventional mode with a training-data background.
    For Tweedie models, SHAP values are on the log-link scale.

    Leakage note:
        ``X_explain`` should be a hold-out set that the model was NOT trained
        on. When SHAP is being used for downstream feature selection, this
        MUST be the validation split, never the test set — otherwise the
        feature ranking is contaminated by test-set information and the
        SHAP-pruned regime cannot be evaluated as a clean held-out result.

    Args:
        model: Fitted sklearn, XGBoost, or LightGBM model.
        X_train: Training feature matrix — used only for the SHAP background
            sample. Must be data the model has actually seen during fitting.
        X_explain: Feature matrix whose rows are explained. For
            feature-selection use, this must be the validation split.
        feature_names: List of feature column names.
        model_label: Human-readable label for logging.
        max_explain: Maximum rows to explain.
        background_size: Training rows for the background sample.

    Returns:
        shap.Explanation object, or None if computation fails.
    """
    logger.info("Computing SHAP values for %s ...", model_label)
    t0 = time.perf_counter()

    try:
        bg_size = min(background_size, len(X_train))
        rng = np.random.RandomState(SEED)
        bg_idx = rng.choice(len(X_train), size=bg_size, replace=False)
        background = X_train[bg_idx]

        explain_size = min(max_explain, len(X_explain))
        if explain_size < len(X_explain):
            explain_idx = rng.choice(len(X_explain), size=explain_size, replace=False)
            X_explain_sample = X_explain[explain_idx]
            logger.info(
                "  Subsampled %d / %d explain rows for SHAP.",
                explain_size, len(X_explain),
            )
        else:
            X_explain_sample = X_explain
            logger.info("  Explaining all %d rows.", explain_size)

        X_explain_df = pd.DataFrame(X_explain_sample, columns=feature_names)
        background_df = pd.DataFrame(background, columns=feature_names)

        explainer = shap.TreeExplainer(
            model,
            data=background_df,
            feature_perturbation=SHAP_FEATURE_PERTURBATION,
        )

        explanation = explainer(X_explain_df, check_additivity=False)

        elapsed = time.perf_counter() - t0
        logger.info(
            "  SHAP for %s: %d rows explained in %.1fs. "
            "Values shape: %s, base_value (mean): %.4f",
            model_label, explain_size, elapsed,
            explanation.values.shape,
            float(np.mean(explanation.base_values)),
        )

        _verify_shap_additivity(model, explanation, X_explain_df, model_label)

        return explanation

    except Exception:
        logger.error(
            "SHAP computation failed for %s:\n%s", model_label, traceback.format_exc(),
        )
        return None

    finally:
        gc.collect()


def _verify_shap_additivity(
    model,
    explanation: shap.Explanation,
    X_sample: pd.DataFrame,
    model_label: str,
    n_check: int = 10,
    atol: float = 1e-2,
) -> None:
    """Spot-check that SHAP values + base_value ≈ model output."""
    import xgboost as xgb

    n_check = min(n_check, len(X_sample))
    shap_sum = explanation.values[:n_check].sum(axis=1) + explanation.base_values[:n_check]
    X_check = X_sample.iloc[:n_check]

    if hasattr(model, "get_booster"):
        dmat = xgb.DMatrix(X_check, feature_names=list(X_check.columns))
        raw_preds = model.get_booster().predict(dmat, output_margin=True)
    elif hasattr(model, "predict") and hasattr(model, "booster_"):
        raw_preds = model.predict(X_check, raw_score=True)
    else:
        raw_preds = model.predict(X_check)

    max_diff = float(np.max(np.abs(shap_sum - raw_preds)))
    if max_diff > atol:
        logger.warning(
            "  SHAP additivity check for %s: max |diff| = %.4f (tolerance = %.4f). "
            "Expected with interventional mode; SHAP values are still usable for ranking.",
            model_label, max_diff, atol,
        )
    else:
        logger.info(
            "  SHAP additivity check for %s: PASSED (max |diff| = %.6f).",
            model_label, max_diff,
        )


def save_shap_results(
    explanation: shap.Explanation,
    model_label: str,
    short_name: str,
    output_dir: Path,
    is_tweedie: bool = False,
) -> pd.DataFrame:
    """Save SHAP values, importance ranking, and diagnostic plots.

    Produces:
        shap_values_{short_name}.npy       — raw SHAP values array
        shap_importance_{short_name}.csv   — ranked mean |SHAP| per feature
        beeswarm_{short_name}.png          — feature effect direction + magnitude
        bar_{short_name}.png               — mean |SHAP| bar chart
    """
    logger.info("Saving SHAP results for %s ...", model_label)

    npy_path = output_dir / f"shap_values_{short_name}.npy"
    np.save(npy_path, explanation.values)
    logger.info("  Raw SHAP values → %s", npy_path)

    mean_abs = np.abs(explanation.values).mean(axis=0)
    std_vals = explanation.values.std(axis=0)
    mean_signed = explanation.values.mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": explanation.feature_names,
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_signed,
        "std_shap": std_vals,
        "rank": 0,
    })

    if is_tweedie:
        importance_df["pct_impact"] = (np.exp(mean_abs) - 1.0) * 100.0

    importance_df = importance_df.sort_values("mean_abs_shap", ascending=False)
    importance_df["rank"] = range(1, len(importance_df) + 1)
    importance_df = importance_df.reset_index(drop=True)

    csv_path = output_dir / f"shap_importance_{short_name}.csv"
    importance_df.to_csv(csv_path, index=False)
    logger.info("  Importance ranking → %s", csv_path)

    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.plots.beeswarm(explanation, max_display=SHAP_MAX_DISPLAY, show=False)
        beeswarm_path = output_dir / f"beeswarm_{short_name}.png"
        plt.title(f"SHAP Beeswarm — {model_label}", fontsize=12)
        plt.tight_layout()
        plt.savefig(beeswarm_path, dpi=SHAP_PLOT_DPI, bbox_inches="tight")
        plt.close("all")
        logger.info("  Beeswarm plot → %s", beeswarm_path)
    except Exception:
        logger.warning("  Beeswarm plot failed for %s:\n%s", model_label, traceback.format_exc())

    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.plots.bar(explanation, max_display=SHAP_MAX_DISPLAY, show=False)
        bar_path = output_dir / f"bar_{short_name}.png"
        plt.title(f"Mean |SHAP| — {model_label}", fontsize=12)
        plt.tight_layout()
        plt.savefig(bar_path, dpi=SHAP_PLOT_DPI, bbox_inches="tight")
        plt.close("all")
        logger.info("  Bar plot → %s", bar_path)
    except Exception:
        logger.warning("  Bar plot failed for %s:\n%s", model_label, traceback.format_exc())

    gc.collect()
    return importance_df


def compare_shap_across_models(
    importance_dfs: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Compare SHAP-based feature rankings across tree model architectures.

    Produces:
        shap_cross_model_ranking.csv   — side-by-side ranks and mean |SHAP|
        spearman_rank_correlation.csv  — pairwise Spearman ρ matrix
    """
    if len(importance_dfs) < 2:
        logger.info("Need >= 2 models for cross-model SHAP comparison; skipping.")
        return

    logger.info("Comparing SHAP rankings across %d models ...", len(importance_dfs))

    first_key = next(iter(importance_dfs))
    merged = importance_dfs[first_key][["feature"]].copy()

    for name, df in importance_dfs.items():
        rank_col = f"rank_{name}"
        shap_col = f"mean_abs_shap_{name}"
        subset = df[["feature", "rank", "mean_abs_shap"]].rename(
            columns={"rank": rank_col, "mean_abs_shap": shap_col},
        )
        merged = merged.merge(subset, on="feature", how="outer")

    rank_cols = [c for c in merged.columns if c.startswith("rank_")]
    merged["avg_rank"] = merged[rank_cols].mean(axis=1)
    merged = merged.sort_values("avg_rank").reset_index(drop=True)

    ranking_path = output_dir / "shap_cross_model_ranking.csv"
    merged.to_csv(ranking_path, index=False)
    logger.info("  Cross-model ranking → %s", ranking_path)

    model_names = list(importance_dfs.keys())
    n = len(model_names)
    corr_matrix = np.ones((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            df_i = importance_dfs[model_names[i]].set_index("feature")["rank"]
            df_j = importance_dfs[model_names[j]].set_index("feature")["rank"]
            common = df_i.index.intersection(df_j.index)

            if len(common) < 3:
                logger.warning(
                    "  Fewer than 3 common features between %s and %s; skipping.",
                    model_names[i], model_names[j],
                )
                corr_matrix[i, j] = corr_matrix[j, i] = np.nan
                continue

            rho, pval = spearmanr(df_i.loc[common], df_j.loc[common])
            corr_matrix[i, j] = corr_matrix[j, i] = rho
            logger.info(
                "  Spearman ρ(%s, %s) = %.4f  (p = %.2e, n_features = %d)",
                model_names[i], model_names[j], rho, pval, len(common),
            )

    corr_df = pd.DataFrame(corr_matrix, index=model_names, columns=model_names)
    corr_path = output_dir / "spearman_rank_correlation.csv"
    corr_df.to_csv(corr_path)
    logger.info("  Spearman matrix → %s", corr_path)


def run_tree_shap_analysis(
    models: dict[str, tuple],
    X_train: np.ndarray,
    X_explain: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
) -> None:
    """Orchestrate SHAP analysis for all tree-based models.

    Leakage note:
        ``X_explain`` is the set of rows whose predictions are explained, and
        whose mean |SHAP| determines the saved cross-model ranking used for
        downstream feature selection. To avoid contaminating the SHAP-pruned
        regime with test-set information, callers MUST pass the validation
        split, not the test split, when the ranking will drive feature
        selection. Passing the test split is acceptable only for figures
        intended as post-hoc interpretation and never used to choose features.

    Args:
        models: Mapping of short_name → (fitted_model, label, is_tweedie).
        X_train: Training feature matrix (for the SHAP background sample).
            Should be data the listed models actually saw during fitting.
        X_explain: Feature matrix whose rows are explained. Must be a
            hold-out from the listed models' training data when the resulting
            ranking is used for feature selection.
        feature_names: Ordered list of feature names.
        output_dir: Parent results directory; a shap/ subdirectory is created.
    """
    if not SHAP_AVAILABLE:
        logger.warning(
            "SHAP library is not installed — skipping SHAP analysis. "
            "Install with: pip install shap",
        )
        return

    if not _check_shap_version():
        return

    shap_dir = output_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 60)
    logger.info("  SHAP ANALYSIS FOR TREE MODELS")
    logger.info("=" * 60)

    importance_dfs: dict[str, pd.DataFrame] = {}

    for short_name, (model, label, is_tweedie) in models.items():
        explanation = compute_tree_shap(model, X_train, X_explain, feature_names, label)
        if explanation is None:
            logger.warning("Skipping SHAP output for %s (computation failed).", label)
            continue

        imp_df = save_shap_results(explanation, label, short_name, shap_dir, is_tweedie=is_tweedie)
        importance_dfs[short_name] = imp_df

        del explanation
        gc.collect()

    if importance_dfs:
        compare_shap_across_models(importance_dfs, shap_dir)

        src = shap_dir / "shap_cross_model_ranking.csv"
        dst = Path(__file__).resolve().parents[1] / "artifacts" / "shap_cross_model_ranking.csv"
        if src.exists():
            import shutil
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            logger.info("  Ranking CSV copied to %s (for feature-selection re-runs).", dst)

    logger.info("SHAP analysis complete. Results → %s/", shap_dir)
