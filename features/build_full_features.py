"""
Layer H1 feature groups onto the raw baseline panel.

Reads the already-lagged raw baseline panel produced by the baseline pipeline
(flows + targets + metadata, no inventory dynamics) and joins on:
  - Stock state (stock_level, weighted_stock_age) -- survival prerequisites,
    computed from raw operations and lagged by 1 day.
  - Supplier reliability features (11 columns, incl. days_since_last_delivery) --
    computed from operations and lagged by 1 day.
  - Weather features (11 columns) -- merged on date, NOT lagged (ambient day-T signals).
  - Holiday/calendar features (13 columns incl. day_of_week_sin/cos) -- merged on date,
    NOT lagged (describe day T).

Final output schema: raw flows + stock state + supplier + weather + holidays + targets.
Survival features (km_*) are added afterwards by pipeline.py via build_survival.py.

Usage (standalone):
    python features/build_full_features.py \
        --raw-baseline artifacts/combined_raw_baseline.csv \
        --input artifacts/combined_ops.csv \
        --weather artifacts/weather_features.csv \
        --holidays artifacts/holidays.csv \
        --output artifacts/combined_features.csv

Callable from pipeline.py:
    from features.build_full_features import build_features
    panel = build_features(raw_baseline_path, ops_path, weather_path, holiday_path, output_path)
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    OPER_DELIVERY, OPER_SALE, OPER_WASTE, OPER_STOCKTAKING,
    OPER_TRANSFER_IN, OPER_TRANSFER_OUT, OPER_WRITEOFF, OPER_CONSIGNMENT,
    CLAMP_STOCK_LEVEL, CLAMP_DAYS_SINCE, CLAMP_STOCK_AGE,
    SAFE_DENOMINATOR_MIN, LAPLACE_ALPHA,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRACKED_OPER_TYPES = {OPER_DELIVERY, OPER_SALE, OPER_WASTE}
ALL_VALID_OPER_TYPES = {
    OPER_DELIVERY, OPER_SALE, OPER_WASTE, OPER_STOCKTAKING,
    OPER_TRANSFER_IN, OPER_TRANSFER_OUT, OPER_WRITEOFF, OPER_CONSIGNMENT,
}

GROUP_COL = "GoodID"
METADATA_COLS = ["Name", "Country", "Category", "Subcategory"]

RAW_BASELINE_FEATURE_COLS = [
    "delivery_qty", "sale_qty",
    "delivery_count", "sale_count",
    "avg_price_in", "avg_price_out",
    "discount_sum",
]

STOCK_STATE_COLS = ["stock_level", "weighted_stock_age"]

WEATHER_FEATURE_COLS = [
    "thermal_stress_index",
    "dew_point_spread",
    "temp_diurnal_range",
    "cooling_degree_days",
    "wet_bulb_temp_mean",
    "wind_speed_max",
    "is_rainy",
    "is_extreme_precip",
    "temp_volatility_7d",
    "water_balance_7d",
    "consecutive_days_above_25c",
]

HOLIDAY_FEATURE_COLS = [
    "is_national_holiday",
    "days_to_orthodox_easter",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "is_bridge_day",
    "wholesale_holiday_buildup",
    "is_major_name_day",
    "is_payday_window",
    "days_since_major_holiday",
    "post_holiday_hangover_3d",
    "school_transition_week",
    "day_of_week_sin",
    "day_of_week_cos",
]

SUPPLIER_RELIABILITY_COLS = [
    "days_since_last_delivery",
    "delivery_schedule_vol_90d",
    "delivery_qty_cv_90d",
    "price_in_vol_30d",
    "procurement_shock_30d",
    "discount_momentum_3d",
    "historical_fragility_90d",
    "days_out_of_stock",
    "country_del_vol_14d",
    "country_del_vol_90d",
    "country_macro_drop_ratio",
]

TARGET_COLS = ["waste_event", "waste_qty_target"]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ===========================================================================
# Operations loading & daily aggregation
# ===========================================================================

def load_operations(path: Path) -> pd.DataFrame:
    """Load the raw operations CSV and prepare it for aggregation.

    Validates required columns, parses Time into a date column (dropping
    unparseable rows), filters to the known operation types, and adds
    effective_qty = Quantity * Sign (the signed stock movement of each row).
    """
    if not path.exists():
        raise FileNotFoundError(f"Operations CSV not found: {path}")

    logger.info("Loading operations from %s", path)
    df = pd.read_csv(path, encoding="utf-8-sig")

    required_cols = [
        "GoodID", "OperType", "Sign", "Quantity",
        "PriceIn", "PriceOut", "Discount", "Time",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"])
    df["date"] = df["Time"].dt.normalize()

    df = df[df["OperType"].isin(ALL_VALID_OPER_TYPES)].copy()
    df["effective_qty"] = df["Quantity"] * df["Sign"]

    logger.info(
        "Loaded %d operations spanning %s to %s for %d unique goods.",
        len(df),
        df["date"].min().date(),
        df["date"].max().date(),
        df[GROUP_COL].nunique(),
    )
    return df


def extract_goods_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row of static metadata (Name/Country/Category/Subcategory) per GoodID."""
    available_meta = [c for c in METADATA_COLS if c in df.columns]
    if not available_meta:
        return pd.DataFrame()

    meta = (
        df[[GROUP_COL] + available_meta]
        .drop_duplicates(subset=GROUP_COL, keep="first")
        .set_index(GROUP_COL)
    )
    logger.info("Extracted metadata for %d goods.", len(meta))
    return meta


def build_daily_skeleton(df: pd.DataFrame) -> pd.DataFrame:
    """Build the dense (GoodID x calendar day) grid spanning the data's full date range."""
    good_ids = df[GROUP_COL].unique()
    all_dates = pd.date_range(
        start=df["date"].min(), end=df["date"].max(), freq="D"
    )
    skeleton = pd.MultiIndex.from_product(
        [good_ids, all_dates], names=[GROUP_COL, "date"]
    ).to_frame(index=False)
    logger.info(
        "Skeleton: %d goods x %d days = %d rows.",
        len(good_ids), len(all_dates), len(skeleton),
    )
    return skeleton


def aggregate_tracked_flows(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate deliveries, sales, and waste into per-(GoodID, date) flow columns.

    Produces delivery_qty/delivery_count with a quantity-weighted purchase
    price (delivery_avg_price_in), sales_qty/sales_count with the mean sales
    discount, and waste_qty/waste_count — one row per good-day that had at
    least one tracked operation.
    """
    logger.info("Aggregating daily tracked flows (intermediate panel)...")

    tracked = df[df["OperType"].isin(TRACKED_OPER_TYPES)].copy()
    frames = []

    deliveries = tracked[tracked["OperType"] == OPER_DELIVERY].copy()
    if not deliveries.empty:
        deliveries["_price_x_qty"] = deliveries["PriceIn"] * deliveries["Quantity"]
        agg = (
            deliveries.groupby([GROUP_COL, "date"])
            .agg(
                delivery_qty=("effective_qty", "sum"),
                delivery_count=("effective_qty", "size"),
                _pxq=("_price_x_qty", "sum"),
                _tq=("Quantity", "sum"),
            )
        )
        agg["delivery_avg_price_in"] = np.where(
            agg["_tq"].abs() > SAFE_DENOMINATOR_MIN,
            agg["_pxq"] / agg["_tq"],
            0.0,
        )
        frames.append(agg.drop(columns=["_pxq", "_tq"]))

    sales = tracked[tracked["OperType"] == OPER_SALE].copy()
    if not sales.empty:
        agg = (
            sales.groupby([GROUP_COL, "date"])
            .agg(
                sales_qty=("effective_qty", "sum"),
                sales_count=("effective_qty", "size"),
                sales_discount_avg=("Discount", "mean"),
            )
        )
        agg["sales_qty"] = agg["sales_qty"].abs()
        frames.append(agg)

    waste = tracked[tracked["OperType"] == OPER_WASTE].copy()
    if not waste.empty:
        agg = (
            waste.groupby([GROUP_COL, "date"])
            .agg(
                waste_qty=("effective_qty", "sum"),
                waste_count=("effective_qty", "size"),
            )
        )
        frames.append(agg)

    if not frames:
        return pd.DataFrame()

    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, how="outer")
    logger.info("Flows: %d group-day rows.", len(out))
    return out


def compute_daily_stock_change(df: pd.DataFrame) -> pd.DataFrame:
    """Sum the signed quantities of ALL valid operation types into net_stock_change per good-day."""
    return (
        df.groupby([GROUP_COL, "date"])
        .agg(net_stock_change=("effective_qty", "sum"))
    )


def assemble_intermediate_panel(
    skeleton: pd.DataFrame,
    flows: pd.DataFrame,
    stock_change: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Join flows, stock changes, and metadata onto the dense skeleton, zero-filling quiet days."""
    panel = skeleton.set_index([GROUP_COL, "date"])
    if not flows.empty:
        panel = panel.join(flows, how="left")
    if not stock_change.empty:
        panel = panel.join(stock_change, how="left")

    fill_zero = [
        "delivery_qty", "delivery_count", "delivery_avg_price_in",
        "sales_qty", "sales_count", "sales_discount_avg",
        "waste_qty", "waste_count",
        "net_stock_change",
    ]
    for col in fill_zero:
        if col in panel.columns:
            panel[col] = panel[col].fillna(0.0)

    panel = panel.reset_index()
    if not metadata.empty:
        panel = panel.merge(
            metadata, how="left", left_on=GROUP_COL, right_index=True
        )
    return panel


def _clamp_and_count(df: pd.DataFrame, col: str, lower: float, upper: float) -> int:
    """Clip df[col] to [lower, upper] in place and return how many values changed."""
    before = df[col].copy()
    df[col] = df[col].clip(lower=lower, upper=upper)
    return int((before != df[col]).sum())


# ===========================================================================
# Stock state (survival prerequisites)
# ===========================================================================

def compute_cumulative_stock(panel: pd.DataFrame) -> pd.DataFrame:
    """Derive stock_level as the running sum of net_stock_change per good, floored at 0."""
    logger.info("Computing cumulative stock levels...")
    panel = panel.sort_values([GROUP_COL, "date"]).copy()
    panel["stock_level"] = (
        panel.groupby(GROUP_COL)["net_stock_change"].cumsum()
    )
    panel["stock_level"] = panel["stock_level"].clip(lower=CLAMP_STOCK_LEVEL[0])
    return panel


def compute_weighted_stock_age(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute the quantity-weighted average age (in days) of the current stock.

    Per good, an age numerator gains one day per unit of yesterday's stock
    (everything on hand ages by a day); when stock shrinks, the numerator is
    scaled down proportionally (outflows are assumed to consume stock of all
    ages pro rata); deliveries add age-zero units and so dilute the average.
    weighted_stock_age = numerator / stock_level (0 when out of stock),
    clamped to CLAMP_STOCK_AGE. This is the age signal the Kaplan-Meier
    features are derived from (paper section 3.4).
    """
    logger.info("Computing weighted average stock age...")
    panel = panel.sort_values([GROUP_COL, "date"]).copy()
    age_values = np.zeros(len(panel), dtype=np.float64)

    for _, group_idx in panel.groupby(GROUP_COL).groups.items():
        group_idx_sorted = group_idx.sort_values()
        stock = panel.loc[group_idx_sorted, "stock_level"].values

        age_numerator = 0.0
        for i, idx in enumerate(group_idx_sorted):
            if i == 0:
                age_numerator = 0.0
            else:
                prev_stock = stock[i - 1]
                age_numerator += prev_stock
                current_stock = stock[i]
                if current_stock < prev_stock and prev_stock > 0:
                    age_numerator *= current_stock / prev_stock

            age_values[idx] = (
                age_numerator / stock[i] if stock[i] > 0 else 0.0
            )

    panel["weighted_stock_age"] = age_values
    _clamp_and_count(panel, "weighted_stock_age", *CLAMP_STOCK_AGE)
    return panel


def compute_recency_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add days_since_last_delivery per good.

    Days elapsed since the most recent day with a delivery, clamped to
    CLAMP_DAYS_SINCE; rows before a good's first delivery get the clamp
    maximum (365).
    """
    logger.info("Computing days_since_last_delivery...")
    panel = panel.sort_values([GROUP_COL, "date"]).copy()

    event_flag = panel["delivery_count"] > 0
    last_event_date = panel["date"].where(event_flag)
    last_event_date = (
        panel.assign(_led=last_event_date)
        .groupby(GROUP_COL)["_led"]
        .ffill()
    )
    panel["days_since_last_delivery"] = (panel["date"] - last_event_date).dt.days
    panel["days_since_last_delivery"] = panel["days_since_last_delivery"].fillna(
        CLAMP_DAYS_SINCE[1]
    )
    _clamp_and_count(panel, "days_since_last_delivery", *CLAMP_DAYS_SINCE)
    return panel


# ===========================================================================
# Supplier reliability features
# ===========================================================================

def compute_supplier_reliability_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add the supplier-timing and reliability features (paper Table 1).

    Per good, rolling windows over the daily panel:
        delivery_schedule_vol_90d   90d std of days_since_last_delivery
        delivery_qty_cv_90d         90d coefficient of variation of delivery_qty
        price_in_vol_30d            30d std of the delivery purchase price
        procurement_shock_30d       today's delivery volume vs its 30d mean
        discount_momentum_3d        3d vs 30d mean sales discount
        historical_fragility_90d    90d waste total relative to 90d deliveries
        days_out_of_stock           length of the current zero-stock streak

    Per country of origin (delivery volume summed across goods):
        country_del_vol_14d/90d     rolling country-level delivery volume
        country_macro_drop_ratio    14d vs 90d daily-average volume ratio
    """
    logger.info("Computing supplier reliability features (10 cols)...")
    panel = panel.sort_values([GROUP_COL, "date"]).copy()

    panel["delivery_schedule_vol_90d"] = (
        panel.groupby(GROUP_COL)["days_since_last_delivery"]
        .transform(lambda s: s.rolling(90, min_periods=1).std().fillna(0.0))
    )

    roll_90_mean = panel.groupby(GROUP_COL)["delivery_qty"].transform(
        lambda s: s.rolling(90, min_periods=1).mean()
    )
    roll_90_std = panel.groupby(GROUP_COL)["delivery_qty"].transform(
        lambda s: s.rolling(90, min_periods=1).std().fillna(0.0)
    )
    panel["delivery_qty_cv_90d"] = roll_90_std / (roll_90_mean + LAPLACE_ALPHA)

    panel["price_in_vol_30d"] = (
        panel.groupby(GROUP_COL)["delivery_avg_price_in"]
        .transform(lambda s: s.rolling(30, min_periods=1).std().fillna(0.0))
    )

    roll_30_mean_qty = panel.groupby(GROUP_COL)["delivery_qty"].transform(
        lambda s: s.rolling(30, min_periods=1).mean()
    )
    panel["procurement_shock_30d"] = (
        panel["delivery_qty"] / (roll_30_mean_qty + LAPLACE_ALPHA)
    )

    roll_3_disc = panel.groupby(GROUP_COL)["sales_discount_avg"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    roll_30_disc = panel.groupby(GROUP_COL)["sales_discount_avg"].transform(
        lambda s: s.rolling(30, min_periods=1).mean()
    )
    panel["discount_momentum_3d"] = roll_3_disc / (roll_30_disc + 0.001)

    waste_90d = panel.groupby(GROUP_COL)["waste_qty"].transform(
        lambda s: s.rolling(90, min_periods=1).sum().abs()
    )
    del_90d = panel.groupby(GROUP_COL)["delivery_qty"].transform(
        lambda s: s.rolling(90, min_periods=1).sum()
    )
    panel["historical_fragility_90d"] = waste_90d / (del_90d + LAPLACE_ALPHA)

    is_oos = (panel["stock_level"] == 0).astype(int)
    is_oos_blocks = (is_oos != is_oos.shift(1)).cumsum()
    panel["days_out_of_stock"] = is_oos.groupby(
        [panel[GROUP_COL], is_oos_blocks]
    ).cumsum()

    if "Country" in panel.columns:
        country_daily = (
            panel.groupby(["Country", "date"])["delivery_qty"]
            .sum()
            .reset_index()
            .sort_values(["Country", "date"])
        )
        country_daily["country_del_vol_14d"] = (
            country_daily.groupby("Country")["delivery_qty"]
            .transform(lambda s: s.rolling(14, min_periods=1).sum())
        )
        country_daily["country_del_vol_90d"] = (
            country_daily.groupby("Country")["delivery_qty"]
            .transform(lambda s: s.rolling(90, min_periods=1).sum())
        )
        avg_14 = country_daily["country_del_vol_14d"] / 14.0
        avg_90 = country_daily["country_del_vol_90d"] / 90.0
        country_daily["country_macro_drop_ratio"] = avg_14 / (avg_90 + LAPLACE_ALPHA)
        panel = panel.merge(
            country_daily[[
                "Country", "date",
                "country_del_vol_14d", "country_del_vol_90d", "country_macro_drop_ratio",
            ]],
            on=["Country", "date"],
            how="left",
        )

    return panel


# ===========================================================================
# Merge weather and holiday features
# ===========================================================================

def merge_weather_features(panel: pd.DataFrame, weather_path: Path) -> pd.DataFrame:
    """Left-join the date-level weather features; rows without weather get column medians."""
    if not weather_path.exists():
        raise FileNotFoundError(f"Weather features CSV not found: {weather_path}")

    logger.info("Merging weather features from %s", weather_path)
    weather = pd.read_csv(weather_path, encoding="utf-8-sig")
    weather["date"] = pd.to_datetime(weather["date"])

    available = [c for c in WEATHER_FEATURE_COLS if c in weather.columns]
    missing = [c for c in WEATHER_FEATURE_COLS if c not in weather.columns]
    if missing:
        logger.warning("Missing weather columns: %s", missing)
    if not available:
        return panel

    panel = panel.merge(weather[["date"] + available], how="left", on="date")

    n_unmatched = panel[available[0]].isna().sum()
    if n_unmatched > 0:
        logger.warning("%d rows lack weather data -- filling with column medians.", n_unmatched)
        for col in available:
            panel[col] = panel[col].fillna(panel[col].median())

    logger.info("Weather merge complete (%d cols).", len(available))
    return panel


def merge_holiday_features(panel: pd.DataFrame, holiday_path: Path) -> pd.DataFrame:
    """Left-join the date-level holiday/calendar features; rows without a match get 0."""
    if not holiday_path.exists():
        raise FileNotFoundError(f"Holiday features CSV not found: {holiday_path}")

    logger.info("Merging holiday features from %s", holiday_path)
    holidays = pd.read_csv(holiday_path, encoding="utf-8-sig")
    holidays["date"] = pd.to_datetime(holidays["date"])

    available = [c for c in HOLIDAY_FEATURE_COLS if c in holidays.columns]
    missing = [c for c in HOLIDAY_FEATURE_COLS if c not in holidays.columns]
    if missing:
        logger.warning("Missing holiday columns: %s", missing)
    if not available:
        return panel

    panel = panel.merge(holidays[["date"] + available], how="left", on="date")

    n_unmatched = panel[available[0]].isna().sum()
    if n_unmatched > 0:
        logger.warning("%d rows lack holiday data -- filling with 0.", n_unmatched)
        for col in available:
            panel[col] = panel[col].fillna(0)

    logger.info("Holiday merge complete (%d cols).", len(available))
    return panel


# ===========================================================================
# Pipeline
# ===========================================================================

def build_lagged_injection(ops_path: Path) -> pd.DataFrame:
    """Build the stock-state and supplier features from operations, lagged by one day.

    Runs the operations sub-pipeline (skeleton, flows, cumulative stock,
    stock age, recency, supplier reliability), then shifts every feature
    column one day forward per good, so the panel row for day T carries
    end-of-day T-1 state and no same-day information can leak into the
    target.
    """
    ops = load_operations(ops_path)
    metadata = extract_goods_metadata(ops)
    skeleton = build_daily_skeleton(ops)
    flows = aggregate_tracked_flows(ops)
    stock_change = compute_daily_stock_change(ops)

    panel = assemble_intermediate_panel(skeleton, flows, stock_change, metadata)
    panel = compute_cumulative_stock(panel)
    panel = compute_weighted_stock_age(panel)
    panel = compute_recency_features(panel)
    panel = compute_supplier_reliability_features(panel)

    inject_cols = STOCK_STATE_COLS + SUPPLIER_RELIABILITY_COLS
    present = [c for c in inject_cols if c in panel.columns]

    injection = panel[[GROUP_COL, "date"] + present].copy()
    injection = injection.sort_values([GROUP_COL, "date"])
    injection[present] = injection.groupby(GROUP_COL)[present].shift(1)

    logger.info("Lagged injection frame: %d rows x %d feature cols.",
                len(injection), len(present))
    return injection


def load_raw_baseline(path: Path) -> pd.DataFrame:
    """Load the already-lagged raw baseline panel produced by build_raw_baseline.py."""
    if not path.exists():
        raise FileNotFoundError(f"Raw baseline CSV not found: {path}")
    logger.info("Loading raw baseline panel from %s", path)
    panel = pd.read_csv(path, encoding="utf-8-sig")
    panel["date"] = pd.to_datetime(panel["date"])
    return panel


def finalize_column_order(panel: pd.DataFrame) -> pd.DataFrame:
    """Order columns by group: ids/metadata, raw flows, stock, supplier, weather, holidays, targets."""
    id_cols = [GROUP_COL, "date"] + [c for c in METADATA_COLS if c in panel.columns]
    flow_cols = [c for c in RAW_BASELINE_FEATURE_COLS if c in panel.columns]
    stock_cols = [c for c in STOCK_STATE_COLS if c in panel.columns]
    supplier_cols = [c for c in SUPPLIER_RELIABILITY_COLS if c in panel.columns]
    weather_cols = [c for c in WEATHER_FEATURE_COLS if c in panel.columns]
    holiday_cols = [c for c in HOLIDAY_FEATURE_COLS if c in panel.columns]
    target_cols = [c for c in TARGET_COLS if c in panel.columns]

    ordered = []
    for group in [id_cols, flow_cols, stock_cols, supplier_cols,
                  weather_cols, holiday_cols, target_cols]:
        for c in group:
            if c in panel.columns and c not in ordered:
                ordered.append(c)

    remaining = [c for c in panel.columns if c not in ordered]
    if remaining:
        logger.warning("Unordered columns appended: %s", remaining)
        ordered.extend(remaining)

    return panel[ordered]


def save_panel(panel: pd.DataFrame, path: Path) -> None:
    """Write the panel to CSV (utf-8-sig for Cyrillic metadata) and log its size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("Saved panel to %s (%d rows, %.1f MB).",
                path, len(panel), path.stat().st_size / 1e6)


def log_summary_stats(panel: pd.DataFrame) -> None:
    """Log waste-event rate, waste-quantity distribution, and any remaining NaN columns."""
    logger.info("=" * 60)
    logger.info("PANEL SUMMARY (%d rows, %d columns)", len(panel), len(panel.columns))
    logger.info("=" * 60)

    if "waste_event" in panel.columns:
        logger.info("Waste event rate: %.2f%%", panel["waste_event"].mean() * 100)
    if "waste_qty_target" in panel.columns:
        wq = panel.loc[panel["waste_qty_target"] > 0, "waste_qty_target"]
        if not wq.empty:
            logger.info("Waste qty (>0): mean=%.2f median=%.2f max=%.2f",
                        wq.mean(), wq.median(), wq.max())

    nan_cols = panel.isna().sum()
    nan_cols = nan_cols[nan_cols > 0]
    if not nan_cols.empty:
        logger.warning("Columns with NaNs:")
        for col, count in nan_cols.items():
            logger.warning("  %s: %d (%.2f%%)", col, count, 100.0 * count / len(panel))
    else:
        logger.info("No NaN values remaining.")


def build_features(
    raw_baseline_path: Path,
    ops_path: Path,
    weather_path: Path,
    holiday_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Layer H1 features onto the raw baseline panel.

    Args:
        raw_baseline_path: Combined (train+test) raw baseline CSV.
        ops_path: Combined (train+test) operations CSV.
        weather_path: Weather features CSV.
        holiday_path: Holiday/calendar features CSV.
        output_path: Output path for the combined panel.

    Returns:
        Combined panel DataFrame with all H1 features.
    """
    logger.info("=" * 60)
    logger.info("FULL FEATURE SET PIPELINE (raw baseline + H1 layers)")
    logger.info("=" * 60)

    panel = load_raw_baseline(raw_baseline_path)
    injection = build_lagged_injection(ops_path)

    before_cols = len(panel.columns)
    panel = panel.merge(injection, on=[GROUP_COL, "date"], how="left")
    logger.info("Stock+supplier merge: %d -> %d cols.", before_cols, len(panel.columns))

    before = len(panel)
    panel = panel.dropna(subset=["stock_level", "weighted_stock_age"]).copy()
    logger.info("Dropped %d rows missing stock state (first day per product).",
                before - len(panel))

    panel = merge_weather_features(panel, weather_path)
    panel = merge_holiday_features(panel, holiday_path)

    panel = finalize_column_order(panel)
    save_panel(panel, output_path)
    log_summary_stats(panel)
    return panel


def parse_args() -> argparse.Namespace:
    """Define and parse the standalone CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Layer H1 features onto the raw baseline panel."
    )
    parser.add_argument("--raw-baseline", type=Path, required=True,
                        help="Path to combined_raw_baseline.csv (combined train+test).")
    parser.add_argument("--input", "-i", type=Path, required=True,
                        help="Path to operations CSV (source for stock and supplier features).")
    parser.add_argument("--weather", "-w", type=Path, required=True,
                        help="Path to weather features CSV.")
    parser.add_argument("--holidays", type=Path, required=True,
                        help="Path to holiday/calendar features CSV.")
    parser.add_argument("--output", "-o", type=Path, required=True,
                        help="Output CSV path for the combined panel.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    build_features(
        raw_baseline_path=args.raw_baseline,
        ops_path=args.input,
        weather_path=args.weather,
        holiday_path=args.holidays,
        output_path=args.output,
    )
