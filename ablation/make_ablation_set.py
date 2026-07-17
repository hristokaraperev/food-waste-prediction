"""
Produce ablation train/test CSVs by stripping specific feature groups.

For each variant, the listed feature groups are REMOVED from the full
feature CSV, leaving only the groups that belong to that variant.

Usage:
    python ablation/make_ablation_set.py --variant baseline_only
    python ablation/make_ablation_set.py --variant baseline_plus_weather
    python ablation/make_ablation_set.py --variant baseline_plus_holiday
    python ablation/make_ablation_set.py --variant baseline_plus_supplier
    python ablation/make_ablation_set.py --variant baseline_plus_survival
    python ablation/make_ablation_set.py --variant no_km

Optional overrides:
    --train-in   path to train_features_final.csv
    --test-in    path to test_features_final.csv
    --train-out  output path for train ablation CSV
    --test-out   output path for test ablation CSV
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WEATHER_COLS, HOLIDAY_COLS, SUPPLIER_RELIABILITY_COLS, SURVIVAL_COLS

# ---------------------------------------------------------------------------
# Ablation variants: maps variant name -> list of column groups to DROP
# ---------------------------------------------------------------------------

VARIANTS: dict[str, list[str]] = {
    "baseline_only": (
        WEATHER_COLS + HOLIDAY_COLS + SUPPLIER_RELIABILITY_COLS + SURVIVAL_COLS
    ),
    "baseline_plus_weather": (
        HOLIDAY_COLS + SUPPLIER_RELIABILITY_COLS + SURVIVAL_COLS
    ),
    "baseline_plus_holiday": (
        WEATHER_COLS + SUPPLIER_RELIABILITY_COLS + SURVIVAL_COLS
    ),
    "baseline_plus_supplier": (
        WEATHER_COLS + HOLIDAY_COLS + SURVIVAL_COLS
    ),
    "baseline_plus_survival": (
        WEATHER_COLS + HOLIDAY_COLS + SUPPLIER_RELIABILITY_COLS
    ),
    # Full feature set minus the four Kaplan-Meier features: the "without KM"
    # side of the paper's Table 3 ablation (44 base features in the full regime).
    "no_km": SURVIVAL_COLS,
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def strip_ablation_features(src: Path, dst: Path, drop_cols: list[str]) -> None:
    """Read src CSV, drop specified columns, write to dst."""
    logger.info("Reading %s", src)
    df = pd.read_csv(src, encoding="utf-8-sig")
    logger.info("  rows=%d, cols=%d", len(df), df.shape[1])

    present = [c for c in drop_cols if c in df.columns]
    missing = [c for c in drop_cols if c not in df.columns]
    if missing:
        logger.warning("  %d ablation columns not found in input (already absent): %s",
                       len(missing), missing)

    df_out = df.drop(columns=present)
    n_weather  = sum(c in present for c in WEATHER_COLS)
    n_holiday  = sum(c in present for c in HOLIDAY_COLS)
    n_supplier = sum(c in present for c in SUPPLIER_RELIABILITY_COLS)
    n_survival = sum(c in present for c in SURVIVAL_COLS)
    logger.info(
        "  dropped %d cols (W:%d H:%d SR:%d KM:%d) -> %d cols remaining",
        len(present), n_weather, n_holiday, n_supplier, n_survival, df_out.shape[1],
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(dst, index=False, encoding="utf-8-sig")
    logger.info("Wrote %s", dst)


def main() -> None:
    """CLI: strip one variant's feature groups from the train and test CSVs."""
    default_root = Path(__file__).resolve().parent.parent
    default_artifacts = default_root / "artifacts"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", required=True, choices=list(VARIANTS.keys()),
        help="Which ablation variant to produce.",
    )
    parser.add_argument(
        "--train-in", type=Path,
        default=default_artifacts / "train" / "train_features_final.csv",
        help="Input train features CSV.",
    )
    parser.add_argument(
        "--test-in", type=Path,
        default=default_artifacts / "test" / "test_features_final.csv",
        help="Input test features CSV.",
    )
    parser.add_argument(
        "--train-out", type=Path, default=None,
        help="Output train CSV (default: train_features_{variant}.csv alongside input).",
    )
    parser.add_argument(
        "--test-out", type=Path, default=None,
        help="Output test CSV (default: test_features_{variant}.csv alongside input).",
    )
    args = parser.parse_args()

    drop_cols = VARIANTS[args.variant]

    train_out = args.train_out or args.train_in.parent / f"train_features_{args.variant}.csv"
    test_out = args.test_out or args.test_in.parent / f"test_features_{args.variant}.csv"

    logger.info("Ablation variant: %s (%d columns to drop)", args.variant, len(drop_cols))
    strip_ablation_features(args.train_in, train_out, drop_cols)
    strip_ablation_features(args.test_in, test_out, drop_cols)
    logger.info("Done. Train -> %s | Test -> %s", train_out, test_out)


if __name__ == "__main__":
    main()
