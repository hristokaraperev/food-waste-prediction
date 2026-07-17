"""Within-dataset robustness slicing.

The results come from a single dataset, and no public wholesale-waste dataset exists to
replicate on. This script therefore checks whether the paper's central finding -- learned
models beat the 7-day baseline, mainly via better zero-day prediction -- holds up across
slices WITHIN the existing dataset: product category, test sub-period, and per-good
waste-volatility tercile. No retraining: reuses the per-row predictions already saved by
the pruned-regime run of models/train.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "h1_pruned_20"  # written by models/train.py (see README protocol)
TEST_PANEL = ROOT / "artifacts" / "test" / "test_features_final.csv"
TRAIN_PANEL = ROOT / "artifacts" / "train" / "train_features_final.csv"
OUT_DIR = ROOT / "results" / "analysis"

MODELS = {
    "baseline_7d_avg": "7-day Baseline",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "ensemble_hurdle": "Ensemble+Hurdle",
}

CATEGORY_EN = {
    "Зеленчуци": "Vegetables",
    "Плодове": "Fruits",
    "Подправки и билки": "Herbs & Spices",
    "Гъби": "Mushrooms",
    "Ядки и семена": "Nuts & Seeds",
}


def mae(y_true, y_pred):
    """Mean absolute error with predictions floored at zero (matches evaluation.py)."""
    return float(np.mean(np.abs(y_true - np.maximum(y_pred, 0))))


def zero_acc(y_true, y_pred):
    """Share (%) of true-zero rows predicted below 0.5; NaN when a slice has no zero rows."""
    zero_mask = y_true == 0
    if zero_mask.sum() == 0:
        return np.nan
    return float(np.mean(np.maximum(y_pred, 0)[zero_mask] < 0.5) * 100)


def spike_mae(y_true, y_pred):
    """MAE restricted to non-zero-waste rows; NaN when a slice has none."""
    nz = y_true > 0
    if nz.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(y_true[nz] - np.maximum(y_pred, 0)[nz])))


def load_predictions() -> pd.DataFrame:
    """Load all model predictions, merged into one long dataframe keyed by (GoodID, date)."""
    frames = []
    for fname, label in MODELS.items():
        path = PRED_DIR / f"predictions_{fname}.csv"
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df["date"])
        df["Model"] = label
        frames.append(df[["GoodID", "date", "y_true", "y_pred", "Model"]])
    return pd.concat(frames, ignore_index=True)


def attach_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Join each prediction row's product Category (with an English label) from the test panel."""
    meta = pd.read_csv(TEST_PANEL, usecols=["GoodID", "date", "Category"])
    meta["date"] = pd.to_datetime(meta["date"])
    meta["Category_EN"] = meta["Category"].map(CATEGORY_EN).fillna(meta["Category"])
    merged = df.merge(meta, on=["GoodID", "date"], how="left")
    assert merged["Category"].isna().sum() == 0, "Unmatched rows after metadata merge"
    return merged


def add_volatility_tercile(df: pd.DataFrame) -> pd.DataFrame:
    """Per-good waste volatility from TRAIN data (no test leakage), split into terciles."""
    train = pd.read_csv(TRAIN_PANEL, usecols=["GoodID", "waste_qty_target"])
    vol = train.groupby("GoodID")["waste_qty_target"].std().rename("train_waste_std")
    tercile = pd.qcut(vol, 3, labels=["low_volatility", "mid_volatility", "high_volatility"])
    tercile_df = tercile.rename("volatility_tercile").reset_index()
    return df.merge(tercile_df, on="GoodID", how="left")


def add_subperiod(df: pd.DataFrame) -> pd.DataFrame:
    """Split the 405-day test window into 3 ~equal consecutive sub-periods."""
    dates = sorted(df["date"].unique())
    n = len(dates)
    cut1, cut2 = dates[n // 3], dates[2 * n // 3]
    conditions = [df["date"] < cut1, (df["date"] >= cut1) & (df["date"] < cut2), df["date"] >= cut2]
    labels = [f"period_1 (start-{cut1.date()})", f"period_2 ({cut1.date()}-{cut2.date()})",
              f"period_3 ({cut2.date()}-end)"]
    df["subperiod"] = np.select(conditions, labels, default="unknown")
    return df


def summarize(df: pd.DataFrame, slice_col: str) -> pd.DataFrame:
    """Compute MAE / zero-accuracy / spike-MAE per (slice value, model) pair."""
    rows = []
    for (slice_val, model), g in df.groupby([slice_col, "Model"]):
        rows.append({
            slice_col: slice_val,
            "Model": model,
            "n_rows": len(g),
            "MAE": mae(g["y_true"].values, g["y_pred"].values),
            "Zero_Acc_pct": zero_acc(g["y_true"].values, g["y_pred"].values),
            "Spike_MAE": spike_mae(g["y_true"].values, g["y_pred"].values),
        })
    out = pd.DataFrame(rows).sort_values([slice_col, "Model"]).reset_index(drop=True)
    return out


def main():
    """Slice saved predictions by category, sub-period, and volatility tercile; save summaries."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading predictions...")
    df = load_predictions()
    df = attach_metadata(df)
    df = add_volatility_tercile(df)
    df = add_subperiod(df)

    assert len(df) == 54_270 * len(MODELS), (
        f"Expected {54_270 * len(MODELS)} rows, got {len(df)}"
    )

    print("Slicing by category...")
    cat_summary = summarize(df, "Category_EN")
    cat_summary.to_csv(OUT_DIR / "slice_by_category.csv", index=False)

    print("Slicing by test sub-period...")
    period_summary = summarize(df, "subperiod")
    period_summary.to_csv(OUT_DIR / "slice_by_subperiod.csv", index=False)

    print("Slicing by per-good waste-volatility tercile...")
    vol_summary = summarize(df, "volatility_tercile")
    vol_summary.to_csv(OUT_DIR / "slice_by_volatility.csv", index=False)

    # Convenience: MAE improvement of each model over the 7-day baseline, per slice.
    def pct_improvement(summary_df, slice_col):
        """MAE improvement (%) of each model over the 7-day baseline, per slice value."""
        pivot = summary_df.pivot(index=slice_col, columns="Model", values="MAE")
        out = pd.DataFrame(index=pivot.index)
        baseline_mae = pivot["7-day Baseline"]
        # Guard near-zero baseline MAE (e.g. a category with no waste in the test window at
        # all -- both baseline and model MAE are ~0, so a % improvement is not meaningful).
        degenerate = baseline_mae < 1e-6
        for model in MODELS.values():
            if model == "7-day Baseline":
                continue
            pct = (baseline_mae - pivot[model]) / baseline_mae.replace(0, np.nan) * 100
            out[f"{model}_vs_baseline_pct"] = pct.where(~degenerate, np.nan)
        return out.reset_index()

    cat_imp = pct_improvement(cat_summary, "Category_EN")
    period_imp = pct_improvement(period_summary, "subperiod")
    vol_imp = pct_improvement(vol_summary, "volatility_tercile")

    cat_imp.to_csv(OUT_DIR / "improvement_by_category.csv", index=False)
    period_imp.to_csv(OUT_DIR / "improvement_by_subperiod.csv", index=False)
    vol_imp.to_csv(OUT_DIR / "improvement_by_volatility.csv", index=False)

    print("\n=== MAE improvement over 7-day baseline (%) by category ===")
    print(cat_imp.to_string(index=False))
    print("\n=== MAE improvement over 7-day baseline (%) by test sub-period ===")
    print(period_imp.to_string(index=False))
    print("\n=== MAE improvement over 7-day baseline (%) by volatility tercile ===")
    print(vol_imp.to_string(index=False))

    print(f"\nAll slice CSVs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
