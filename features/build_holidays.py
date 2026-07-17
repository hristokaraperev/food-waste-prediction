"""
Build calendar and holiday features for Bulgarian wholesale operations.

Transforms a date range into a set of engineered calendar features tailored
for the perishable produce wholesale supply chain. Output is a date-indexed CSV
that can be merged with the baseline panel (GoodID x date) via a left
join on the 'date' column.

Feature categories:
    1. Base Holidays: National holidays, Day Before, Day After.
    2. Supply Chain: Wholesale holiday buildup (10-day lookahead).
    3. Cultural: Orthodox Easter offset, Major Name Days.
    4. Economic: Payday windows (10th and 25th).
    5. Behavioral: Bridge days (long weekends).

Orthodox Easter is computed with Meeus' Julian-calendar algorithm (the
Meeus/Jones/Butcher family) plus the 13-day Julian-to-Gregorian offset.

IMPORTANT: Calendar features describe the ambient conditions of the day being
predicted (Day T). If the baseline pipeline shifts features so that features[T]
reflect the state at T-1, this calendar CSV must be merged AFTER that lag
step is complete to align correctly with the prediction day.

Usage (standalone):
    python features/build_holidays.py --start 2019-12-16 --end 2025-03-02 --output artifacts/holidays.csv

Callable from pipeline.py:
    from features.build_holidays import build_features, save_features
    df = build_features(start_date, end_date)
    save_features(df, output_path)
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "artifacts" / "holidays.csv"

# Fixed-date Bulgarian national holidays as (month, day).
FIXED_HOLIDAYS = {
    (1, 1),    # New Year's Day
    (3, 3),    # Liberation Day
    (5, 1),    # Labour Day
    (5, 6),    # St George's Day / Bulgarian Army Day
    (5, 24),   # Culture and Slavonic Literacy Day
    (9, 6),    # Unification Day
    (9, 22),   # Independence Day
    (12, 24),  # Christmas Eve
    (12, 25),  # Christmas Day
    (12, 26),  # Second day of Christmas
}

# High-traffic Bulgarian name days as (month, day) — widely celebrated,
# drive gift/feast demand comparable to holidays.
MAJOR_NAME_DAYS = {
    (1, 7),    # Ivanovden (St John)
    (5, 6),    # Gergyovden (St George)
    (12, 6),   # Nikulden (St Nicholas)
}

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
# Step 1: Base Grid Generation
# ===========================================================================

def generate_date_grid(start_date: str, end_date: str) -> pd.DataFrame:
    """Return a one-column DataFrame with every calendar day in [start_date, end_date]."""
    logger.info("Generating date grid from %s to %s", start_date, end_date)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    return pd.DataFrame({"date": dates})


def orthodox_easter(year: int) -> pd.Timestamp:
    """Orthodox Easter Sunday (Gregorian calendar) for a given year.

    Meeus' algorithm for Julian-calendar Easter, shifted by the 13-day
    Julian-to-Gregorian offset valid for 1900-2099.
    """
    a = year % 4
    b = year % 7
    c = year % 19
    d = (19 * c + 15) % 30
    e = (2 * a + 4 * b - d + 34) % 7
    month = (d + e + 114) // 31
    day = ((d + e + 114) % 31) + 1
    return pd.Timestamp(year, month, day) + pd.Timedelta(days=13)


# ===========================================================================
# Step 2: National Holidays & Easter
# ===========================================================================

def build_holiday_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Flag national holidays and compute the Easter countdown.

    is_national_holiday combines the fixed-date holidays with the Orthodox
    Easter window (Good Friday through Easter Monday, i.e.
    days_to_orthodox_easter in {2, 1, 0, -1}). days_to_orthodox_easter counts
    down to each year's own Easter Sunday (negative after it).
    """
    logger.info("Computing national holidays and Orthodox Easter...")

    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["year"] = df["date"].dt.year
    df["day_of_week"] = df["date"].dt.dayofweek

    df["is_fixed_holiday"] = df.apply(
        lambda row: 1 if (row["month"], row["day"]) in FIXED_HOLIDAYS else 0, axis=1
    )

    df["easter_sunday"] = df["year"].map(orthodox_easter)
    df["easter_sunday"] = pd.to_datetime(df["easter_sunday"])
    df["days_to_orthodox_easter"] = (df["easter_sunday"] - df["date"]).dt.days
    df["is_easter_holiday"] = df["days_to_orthodox_easter"].isin([2, 1, 0, -1]).astype(int)

    df["is_national_holiday"] = (df["is_fixed_holiday"] | df["is_easter_holiday"]).astype(int)
    df = df.drop(columns=["month", "day", "year", "is_fixed_holiday", "is_easter_holiday"])

    return df


# ===========================================================================
# Step 3: Multi-Day Windows & Bridge Days
# ===========================================================================

def build_window_and_bridge_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Flag the day before/after each holiday and bridge days.

    A bridge day is a Monday before a Tuesday holiday or a Friday after a
    Thursday holiday (a likely long weekend). Holidays themselves are never
    flagged as before/after/bridge days.
    """
    logger.info("Computing multi-day windows and bridge days...")

    df = df.sort_values("date").reset_index(drop=True)

    df["is_day_before_holiday"] = df["is_national_holiday"].shift(-1, fill_value=0)
    df["is_day_after_holiday"] = df["is_national_holiday"].shift(1, fill_value=0)
    df.loc[df["is_national_holiday"] == 1, ["is_day_before_holiday", "is_day_after_holiday"]] = 0

    bridge_monday = (df["day_of_week"] == 0) & (df["is_national_holiday"].shift(-1) == 1)
    bridge_friday = (df["day_of_week"] == 4) & (df["is_national_holiday"].shift(1) == 1)
    df["is_bridge_day"] = (bridge_monday | bridge_friday).astype(int)
    df.loc[df["is_national_holiday"] == 1, "is_bridge_day"] = 0

    return df


# ===========================================================================
# Step 4: Wholesale Anticipatory Buildup
# ===========================================================================

def build_wholesale_buildup(df: pd.DataFrame) -> pd.DataFrame:
    """Countdown feature (10..1) over the 10 days before Easter and Christmas, else 0.

    Wholesalers stock up ahead of the two biggest feast periods; the countdown
    encodes both proximity and direction of that anticipatory demand.
    """
    logger.info("Computing wholesale holiday buildup...")

    df["wholesale_holiday_buildup"] = 0

    easter_mask = (df["days_to_orthodox_easter"] >= 1) & (df["days_to_orthodox_easter"] <= 10)
    df.loc[easter_mask, "wholesale_holiday_buildup"] = df.loc[easter_mask, "days_to_orthodox_easter"]

    christmas_dates = pd.to_datetime([f"{year}-12-25" for year in df["date"].dt.year.unique()])

    for x_date in christmas_dates:
        days_until = (x_date - df["date"]).dt.days
        xmas_mask = (days_until >= 1) & (days_until <= 10)
        df.loc[xmas_mask, "wholesale_holiday_buildup"] = days_until[xmas_mask]

    return df


# ===========================================================================
# Step 5: Name Days and Paydays
# ===========================================================================

def build_cultural_and_economic_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Name-day flags, payday windows, and cyclical day-of-week encoding.

    Payday windows are the 10th and 25th of each month, plus the preceding
    Friday when the payday falls on a weekend. day_of_week_sin/cos encode the
    weekday on the unit circle so Monday and Sunday are adjacent.
    """
    logger.info("Computing Name Days and Paydays...")

    day = df["date"].dt.day
    dow = df["day_of_week"]

    df["is_major_name_day"] = df.apply(
        lambda row: 1 if (row["date"].month, row["date"].day) in MAJOR_NAME_DAYS else 0, axis=1
    )

    is_10th = (day == 10)
    is_25th = (day == 25)
    is_friday_9th_before_sat_10th = (day == 9) & (dow == 4)
    is_friday_8th_before_sun_10th = (day == 8) & (dow == 4)
    is_friday_24th_before_sat_25th = (day == 24) & (dow == 4)
    is_friday_23rd_before_sun_25th = (day == 23) & (dow == 4)

    payday_mask = (
        is_10th | is_25th |
        is_friday_9th_before_sat_10th | is_friday_8th_before_sun_10th |
        is_friday_24th_before_sat_25th | is_friday_23rd_before_sun_25th
    )

    df["is_payday_window"] = payday_mask.astype(int)
    df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df = df.drop(columns=["day_of_week"])

    return df


# ===========================================================================
# Main Pipeline execution
# ===========================================================================

def build_features(start_date: str, end_date: str) -> pd.DataFrame:
    """Orchestrate the calendar feature engineering.

    Args:
        start_date: ISO format start date.
        end_date: ISO format end date.

    Returns:
        DataFrame with all calendar features for the given date range.
    """
    df = generate_date_grid(start_date, end_date)
    df = build_holiday_flags(df)
    df = build_window_and_bridge_flags(df)
    df = build_wholesale_buildup(df)
    df = build_cultural_and_economic_flags(df)

    holiday_groups = df["is_national_holiday"].cumsum()
    df["days_since_major_holiday"] = df.groupby(holiday_groups).cumcount()
    df["post_holiday_hangover_3d"] = (
        (df["days_since_major_holiday"] > 0) &
        (df["days_since_major_holiday"] <= 3) &
        (holiday_groups > 0)
    ).astype(int)

    df["school_transition_week"] = (
        (df["date"].dt.month == 9) &
        (df["date"].dt.day >= 12) &
        (df["date"].dt.day <= 18)
    ).astype(int)

    df = df.drop(columns=["easter_sunday"])

    return df


def save_features(features: pd.DataFrame, path: Path) -> None:
    """Save features and print statistical summary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(path, index=False, encoding="utf-8-sig")

    logger.info("=" * 50)
    logger.info("CALENDAR FEATURE SUMMARY")
    logger.info("=" * 50)

    for col in features.columns:
        if col != "date":
            if col in ["days_to_orthodox_easter", "wholesale_holiday_buildup"]:
                logger.info("  %-25s min=%4.0f, max=%4.0f", col, features[col].min(), features[col].max())
            else:
                pct = features[col].mean() * 100
                logger.info("  %-25s %.2f%% active days", col, pct)

    logger.info("=" * 50)
    logger.info("Saved %d rows to %s", len(features), path)


def parse_args() -> argparse.Namespace:
    """Define and parse the standalone CLI arguments."""
    parser = argparse.ArgumentParser(description="Build calendar features for wholesale waste model.")
    parser.add_argument("--start", type=str, required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logger.info("Starting calendar feature generation...")
    final_features = build_features(args.start, args.end)
    save_features(final_features, args.output)
