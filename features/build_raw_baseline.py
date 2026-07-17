"""
Build the RAW baseline daily panel — no engineered features.

By design, the baseline must use ONLY columns present in the raw ERP export
(operations_for_high_waste_goods.csv). No rolling windows, no cumulative
stock, no ratios, no calendar encoding, no recency features.

For day T, features are lagged by 1 day (shifted end-of-day T-1) so that
same-day operations cannot leak into the target. Targets (waste_event,
waste_qty_target) are for day T.

Raw columns used: OperType, Quantity, PriceIn, PriceOut, Discount, Time,
plus static passthrough Country/Category/Subcategory.

Output schema: GoodID, date, Name, Country, Category, Subcategory,
    delivery_qty, sale_qty, delivery_count, sale_count,
    avg_price_in, avg_price_out, discount_sum,
    waste_event, waste_qty_target

Usage (standalone):
    python features/build_raw_baseline.py --input artifacts/combined_ops.csv --output artifacts/combined_raw_baseline.csv

Callable from pipeline.py:
    from features.build_raw_baseline import build_raw_baseline
    panel = build_raw_baseline(ops_df)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OPER_DELIVERY, OPER_SALE, OPER_WASTE

FEATURE_COLS = [
    "delivery_qty", "sale_qty",
    "delivery_count", "sale_count",
    "avg_price_in", "avg_price_out",
    "discount_sum",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_operations(csv_path: Path) -> pd.DataFrame:
    """Load an operations CSV and derive a date-only column from the timestamps."""
    # Quantity is positive for the tracked operation types; direction is
    # carried by the Sign column. The Time -> date normalization matches
    # pipeline.py::_load_ops.
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df["Time"])
    df["date"] = df["Time"].dt.normalize()
    return df


def build_daily_panel(ops: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw rows into a (GoodID, date) daily panel."""
    metadata = (
        ops.groupby("GoodID")[["Name", "Country", "Category", "Subcategory"]]
        .first()
        .reset_index()
    )

    def day_agg(group: pd.DataFrame) -> pd.Series:
        """Collapse one (GoodID, date) group into the seven raw flow columns plus targets."""
        deliv = group[group["OperType"] == OPER_DELIVERY]
        sale = group[group["OperType"] == OPER_SALE]
        waste = group[group["OperType"] == OPER_WASTE]
        return pd.Series({
            "delivery_qty": deliv["Quantity"].sum(),
            "sale_qty": sale["Quantity"].sum(),
            "delivery_count": len(deliv),
            "sale_count": len(sale),
            "avg_price_in": deliv["PriceIn"].mean() if len(deliv) else 0.0,
            "avg_price_out": sale["PriceOut"].mean() if len(sale) else 0.0,
            "discount_sum": group["Discount"].sum(),
            "waste_event": int(len(waste) > 0),
            "waste_qty_target": waste["Quantity"].sum(),
        })

    logger.info("Aggregating %d raw rows to daily panel...", len(ops))
    daily = ops.groupby(["GoodID", "date"]).apply(day_agg).reset_index()

    date_min = daily["date"].min()
    date_max = daily["date"].max()
    full_dates = pd.date_range(date_min, date_max, freq="D")
    goods = daily["GoodID"].unique()
    logger.info(
        "Expanding to full grid: %d goods × %d days = %d rows",
        len(goods), len(full_dates), len(goods) * len(full_dates),
    )
    grid = pd.MultiIndex.from_product(
        [goods, full_dates], names=["GoodID", "date"]
    ).to_frame(index=False)

    panel = grid.merge(daily, on=["GoodID", "date"], how="left")
    numeric_cols = FEATURE_COLS + ["waste_event", "waste_qty_target"]
    panel[numeric_cols] = panel[numeric_cols].fillna(0.0)
    panel["waste_event"] = panel["waste_event"].astype(int)

    panel = panel.merge(metadata, on="GoodID", how="left")
    panel = panel.sort_values(["GoodID", "date"]).reset_index(drop=True)
    return panel


def lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Shift only the raw feature columns by 1 day per GoodID.

    Features on day T reflect state at end-of-day T-1. Targets stay on day T.
    """
    lagged = panel.copy()
    lagged[FEATURE_COLS] = (
        lagged.groupby("GoodID")[FEATURE_COLS].shift(1).fillna(0.0)
    )
    return lagged


def build_raw_baseline(ops_df: pd.DataFrame) -> pd.DataFrame:
    """Build and return the raw baseline panel from an already-loaded operations DataFrame."""
    panel = build_daily_panel(ops_df)
    panel = lag_features(panel)
    output_cols = (
        ["GoodID", "date", "Name", "Country", "Category", "Subcategory"]
        + FEATURE_COLS
        + ["waste_event", "waste_qty_target"]
    )
    return panel[output_cols]


def main() -> None:
    """CLI: build the raw baseline panel from an operations CSV and save it."""
    parser = argparse.ArgumentParser(
        description="Build the raw-data baseline daily panel (no feature engineering).",
    )
    parser.add_argument("--input", required=True, type=Path, help="operations_for_high_waste_goods.csv")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV path")
    args = parser.parse_args()

    if not args.input.exists():
        logger.error("Input not found: %s", args.input)
        sys.exit(1)

    ops = load_operations(args.input)
    logger.info("Loaded %d operations from %s", len(ops), args.input)

    panel = build_raw_baseline(ops)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.output, index=False, encoding="utf-8-sig")
    logger.info("Wrote %d rows to %s", len(panel), args.output)
    logger.info("Feature columns (%d): %s", len(FEATURE_COLS), FEATURE_COLS)


if __name__ == "__main__":
    main()
