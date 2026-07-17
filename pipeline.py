"""
Single entry point for the waste prediction feature engineering pipeline.

Builds the feature set from raw ERP operations CSVs, then optionally trains
all models. Two modes:

  baseline  — H0: raw ERP features only (flows, prices, lagged state)
  full      — H1: baseline + weather + calendar/holiday + supplier reliability
                   + Kaplan-Meier survival features

Usage:
    # Build H0 baseline feature set only
    python pipeline.py --mode baseline

    # Build H1 full feature set (fetches weather if not cached)
    python pipeline.py --mode full

    # Build H1 and skip weather fetch (reuse cached artifacts/weather_raw.csv)
    python pipeline.py --mode full --skip-weather

    # Build H1 and then train all models
    python pipeline.py --mode full --train

    # Override the train/test split date
    python pipeline.py --mode full --split-date 2025-03-03

Outputs (all under artifacts/):
    artifacts/
    ├── train/
    │   ├── train_features_baseline.csv   (baseline mode: 7-feature H0 panel)
    │   ├── train_features.csv            (full mode: pre-survival intermediate)
    │   └── train_features_final.csv      (full mode: post-survival, ready for training)
    ├── test/
    │   ├── test_features_baseline.csv    (baseline mode: 7-feature H0 panel)
    │   ├── test_features.csv             (full mode: pre-survival intermediate)
    │   └── test_features_final.csv       (full mode: post-survival, ready for training)
    ├── weather_raw.csv                   (raw Open-Meteo data)
    ├── weather_features.csv              (engineered weather features)
    ├── holidays.csv                      (calendar/holiday features)
    ├── combined_ops.csv                  (combined train+test raw operations)
    ├── combined_raw_baseline.csv         (combined train+test raw baseline)
    ├── combined_features.csv             (combined H1 feature panel)
    ├── km_model.json                     (fitted Kaplan-Meier model)
    └── km_model.summary.csv              (per-curve KM diagnostics)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from config import TRAIN_START, TEST_END, SPLIT_DATE

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------

ARTIFACTS = _ROOT / "artifacts"
DATA_TRAIN = _ROOT / "data" / "train" / "operations_for_high_waste_goods.csv"
DATA_TEST = _ROOT / "data" / "test" / "operations_for_high_waste_goods.csv"


# =========================================================================
# Baseline mode (H0)
# =========================================================================

def run_baseline(args: argparse.Namespace) -> None:
    """Build the H0 baseline feature set for train and test splits.

    Steps:
        1. Load raw operations CSV for each split.
        2. Call build_raw_baseline() to produce the lagged feature panel.
        3. Save to artifacts/train/ and artifacts/test/.
    """
    from features.build_raw_baseline import build_raw_baseline

    logger.info("=" * 60)
    logger.info("  PIPELINE — MODE: BASELINE (H0)")
    logger.info("=" * 60)

    split_date = args.split_date

    # ----- Load and filter operations -----
    logger.info("Loading operations data...")
    train_ops = _load_ops(DATA_TRAIN, end_date=split_date, exclusive=True)
    test_ops = _load_ops(DATA_TEST, start_date=split_date)

    # ----- Build baseline features -----
    logger.info("Building raw baseline features for train split...")
    train_features = build_raw_baseline(train_ops)

    logger.info("Building raw baseline features for test split...")
    test_features = build_raw_baseline(test_ops)

    # ----- Save -----
    # Distinct names from full mode's pre-survival intermediates, so running
    # both modes in sequence cannot overwrite the 7-feature panels.
    train_out = ARTIFACTS / "train" / "train_features_baseline.csv"
    test_out = ARTIFACTS / "test" / "test_features_baseline.csv"
    train_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)

    train_features.to_csv(train_out, index=False, encoding="utf-8-sig")
    test_features.to_csv(test_out, index=False, encoding="utf-8-sig")
    logger.info("Baseline train features → %s (%d rows)", train_out, len(train_features))
    logger.info("Baseline test features  → %s (%d rows)", test_out, len(test_features))
    logger.info("Baseline mode complete.")


# =========================================================================
# Full mode (H1)
# =========================================================================

def run_full(args: argparse.Namespace) -> None:
    """Build the H1 full feature set for train and test splits.

    Steps:
        1. Load combined raw operations (train + test together for raw baseline).
        2. Build raw baseline panel (all dates combined, then split).
        3. Fetch weather data (skipped if --skip-weather and cache exists).
        4. Build weather features.
        5. Build holiday/calendar features.
        6. Build full feature panel (joins weather + holiday + supplier reliability).
        7. Split into train and test by split_date.
        8. Fit Kaplan-Meier survival model on train, apply to both splits.
        9. Save final CSVs.
    """
    from features.build_raw_baseline import build_raw_baseline
    from features.fetch_weather import fetch_weather
    from features.build_weather import main as build_weather_features
    from features.build_holidays import build_features as build_holiday_features, save_features as save_holiday_features
    from features.build_full_features import build_features as build_full_features
    from features.build_survival import fit_and_save, load_and_transform

    logger.info("=" * 60)
    logger.info("  PIPELINE — MODE: FULL (H1)")
    logger.info("=" * 60)

    split_date = args.split_date
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # ----- Step 1: Load raw operations (combined for baseline) -----
    logger.info("[1/9] Loading raw operations...")
    train_ops = _load_ops(DATA_TRAIN, end_date=split_date, exclusive=True)
    test_ops = _load_ops(DATA_TEST, start_date=split_date)
    all_ops = pd.concat([train_ops, test_ops], ignore_index=True)
    logger.info(
        "Loaded %d train ops + %d test ops = %d total rows",
        len(train_ops), len(test_ops), len(all_ops),
    )

    # ----- Step 2: Build raw baseline (combined) -----
    logger.info("[2/9] Building raw baseline features (combined)...")
    combined_raw_baseline_path = ARTIFACTS / "combined_raw_baseline.csv"
    combined_raw_baseline = build_raw_baseline(all_ops)
    combined_raw_baseline.to_csv(combined_raw_baseline_path, index=False, encoding="utf-8-sig")
    logger.info("Combined raw baseline → %s (%d rows)", combined_raw_baseline_path, len(combined_raw_baseline))

    # ----- Step 3: Weather fetch -----
    weather_raw_path = ARTIFACTS / "weather_raw.csv"
    if args.skip_weather and weather_raw_path.exists():
        logger.info("[3/9] Skipping weather fetch (using cached %s)", weather_raw_path)
    else:
        logger.info("[3/9] Fetching weather data (%s → %s)...", TRAIN_START, TEST_END)
        weather_raw_df = fetch_weather(TRAIN_START, TEST_END)
        weather_raw_df.to_csv(weather_raw_path, index=False, encoding="utf-8-sig")
        logger.info("Weather raw → %s (%d rows)", weather_raw_path, len(weather_raw_df))

    # ----- Step 4: Build weather features -----
    logger.info("[4/9] Building weather features...")
    weather_features_path = ARTIFACTS / "weather_features.csv"
    build_weather_features(weather_raw_path, weather_features_path)

    # ----- Step 5: Build holiday/calendar features -----
    logger.info("[5/9] Building holiday/calendar features...")
    holidays_path = ARTIFACTS / "holidays.csv"
    holiday_df = build_holiday_features(TRAIN_START, TEST_END)
    save_holiday_features(holiday_df, holidays_path)

    # ----- Step 6: Build full feature panel (stock + supplier + weather + holiday) -----
    logger.info("[6/9] Building full feature panel (stock, supplier, weather, holiday)...")
    combined_ops_path = ARTIFACTS / "combined_ops.csv"
    all_ops.to_csv(combined_ops_path, index=False, encoding="utf-8-sig")

    combined_features_path = ARTIFACTS / "combined_features.csv"
    build_full_features(
        combined_raw_baseline_path,
        combined_ops_path,
        weather_features_path,
        holidays_path,
        combined_features_path,
    )
    combined_features = pd.read_csv(combined_features_path)
    logger.info("Combined features panel: %d rows × %d cols", *combined_features.shape)

    # ----- Step 7: Split into train / test by split_date -----
    logger.info("[7/9] Splitting into train/test at %s...", split_date)
    combined_features["date"] = pd.to_datetime(combined_features["date"])
    train_features = combined_features[combined_features["date"] < split_date].reset_index(drop=True)
    test_features = combined_features[combined_features["date"] >= split_date].reset_index(drop=True)
    logger.info("  Train: %d rows (%s → %s)", len(train_features),
                train_features["date"].min().date(), train_features["date"].max().date())
    logger.info("  Test:  %d rows (%s → %s)", len(test_features),
                test_features["date"].min().date(), test_features["date"].max().date())

    train_pre_path = ARTIFACTS / "train" / "train_features.csv"
    test_pre_path = ARTIFACTS / "test" / "test_features.csv"
    train_pre_path.parent.mkdir(parents=True, exist_ok=True)
    test_pre_path.parent.mkdir(parents=True, exist_ok=True)
    train_features.to_csv(train_pre_path, index=False, encoding="utf-8-sig")
    test_features.to_csv(test_pre_path, index=False, encoding="utf-8-sig")

    # ----- Step 8: Kaplan-Meier survival features -----
    logger.info("[8/9] Fitting Kaplan-Meier survival model on train split...")
    km_model_path = ARTIFACTS / "km_model.json"
    fit_and_save(train_features, km_model_path)

    logger.info("[8/9] Applying survival features to train and test splits...")
    train_final = load_and_transform(train_features, km_model_path)
    test_final = load_and_transform(test_features, km_model_path)

    # ----- Step 9: Save final feature CSVs -----
    train_final_path = ARTIFACTS / "train" / "train_features_final.csv"
    test_final_path = ARTIFACTS / "test" / "test_features_final.csv"
    train_final.to_csv(train_final_path, index=False, encoding="utf-8-sig")
    test_final.to_csv(test_final_path, index=False, encoding="utf-8-sig")
    logger.info(
        "[9/9] Final features saved:\n"
        "  Train → %s (%d rows × %d cols)\n"
        "  Test  → %s (%d rows × %d cols)",
        train_final_path, *train_final.shape,
        test_final_path, *test_final.shape,
    )

    logger.info("Full mode complete.")

    if args.train:
        logger.info("")
        _run_models(train_final_path, test_final_path, args)


# =========================================================================
# Helpers
# =========================================================================

def _load_ops(path: Path, start_date: str | None = None, end_date: str | None = None,
              exclusive: bool = False) -> pd.DataFrame:
    """Load an operations CSV and optionally filter by date range.

    The raw ERP export uses a 'Time' column (datetime). This function
    normalises it to a date-only 'date' column for downstream processing.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Operations CSV not found: {path}\n"
            f"Place the raw operations data in data/train/ and data/test/ "
            f"before running the pipeline."
        )
    df = pd.read_csv(path, encoding="utf-8-sig")

    # Normalise the timestamp column to a date column
    if "date" not in df.columns:
        if "Time" in df.columns:
            df["date"] = pd.to_datetime(df["Time"]).dt.normalize()
        else:
            raise ValueError(f"Operations CSV has neither 'date' nor 'Time' column: {path}")
    else:
        df["date"] = pd.to_datetime(df["date"])

    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        if exclusive:
            df = df[df["date"] < pd.to_datetime(end_date)]
        else:
            df = df[df["date"] <= pd.to_datetime(end_date)]

    return df.reset_index(drop=True)


def _run_models(train_path: Path, test_path: Path, args: argparse.Namespace) -> None:
    """Run the full model training pipeline after features are built.

    Trains on all features (no SHAP pruning) — the SHAP-pruned runs need a
    ranking from a prior full run and go through models/train.py directly;
    see the README's reproduction protocol.
    """
    from models.train import main as train_models

    results_dir = _ROOT / "results" / args.mode
    logger.info("=" * 60)
    logger.info("  STARTING MODEL TRAINING")
    logger.info("  Train: %s", train_path)
    logger.info("  Test:  %s", test_path)
    logger.info("  Results dir: %s", results_dir)
    logger.info("=" * 60)
    train_models(train_path, test_path, results_dir, top_features=None)


# =========================================================================
# CLI
# =========================================================================

def parse_args() -> argparse.Namespace:
    """Define and parse the CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Single entry point for the waste prediction pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode", choices=["baseline", "full"], required=True,
        help="baseline = H0 raw features only; full = H1 all feature groups.",
    )
    parser.add_argument(
        "--skip-weather", action="store_true",
        help="Reuse cached artifacts/weather_raw.csv instead of fetching.",
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Also train all models after building the feature set.",
    )
    parser.add_argument(
        "--split-date", default=SPLIT_DATE,
        help=f"Train/test split date (default: {SPLIT_DATE}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "baseline":
        run_baseline(args)
    else:
        run_full(args)
