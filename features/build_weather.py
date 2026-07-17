"""
Build weather features from raw Open-Meteo daily data.

Transforms raw daily weather variables into engineered features for the
perishable produce waste prediction model. Output is a date-indexed CSV
that can be merged with the baseline panel (GoodID x date) via a left
join on the 'date' column.

Since all goods share a single warehouse location, weather features are
date-level only -- they broadcast to all GoodIDs at merge time.

Feature categories:
    1. Primary environmental stressors (thermal, moisture, wind)
    2. Composite indices (dew point spread, cooling degree days)
    3. Rolling aggregates (7d volatility, 7d water balance)
    4. Binary flags (rain, extreme precipitation)

IMPORTANT: Features are NOT lagged here. Weather features describe the ambient
conditions on a given date, which is appropriate since weather on day T is
observable before the waste outcome on day T.

Input:
    artifacts/weather_raw.csv -- output of fetch_weather.py

Output:
    artifacts/weather_features.csv -- date-indexed weather features ready for panel merge

Usage (standalone):
    python features/build_weather.py --input artifacts/weather_raw.csv --output artifacts/weather_features.csv

Callable from pipeline.py:
    from features.build_weather import main as build_weather_pipeline
    features = build_weather_pipeline(input_path, output_path)
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

THERMAL_STRESS_THRESHOLD = 25.0   # °C; daily max above this counts as heat stress
CDD_BASE_TEMP = 18.0              # °C; base temperature for cooling degree days
EXTREME_PRECIP_PERCENTILE = 90    # extreme-rain threshold: p90 of wet days
ROLLING_WINDOW_SHORT = 7          # days, for the rolling features

# Sanity clamps (°C or mm) guarding against sensor outliers.
CLAMP_THERMAL_STRESS = (0.0, 25.0)
CLAMP_DEW_POINT_SPREAD = (-5.0, 30.0)
CLAMP_TEMP_DIURNAL_RANGE = (0.0, 30.0)
CLAMP_CDD = (0.0, 25.0)
CLAMP_WATER_BALANCE = (-50.0, 50.0)

DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "artifacts" / "weather_raw.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "artifacts" / "weather_features.csv"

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
# Step 1: Load and validate raw weather
# ===========================================================================

def load_raw_weather(path: Path) -> pd.DataFrame:
    """Load the raw Open-Meteo CSV, validate required columns, and report NaNs."""
    if not path.exists():
        raise FileNotFoundError(f"Raw weather CSV not found: {path}")

    logger.info("Loading raw weather data from %s", path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])

    required = [
        "date",
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "apparent_temperature_mean",
        "dew_point_2m_mean",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_max",
        "wind_speed_10m_mean",
        "et0_fao_evapotranspiration",
        "wet_bulb_temperature_2m_mean",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in weather data: {missing}")

    df = df.sort_values("date").reset_index(drop=True)

    nan_counts = df.isna().sum()
    nan_cols = nan_counts[nan_counts > 0]
    if not nan_cols.empty:
        logger.warning("NaN values in raw weather data (BEFORE imputation):")
        for col, count in nan_cols.items():
            pct = 100.0 * count / len(df)
            logger.warning("  %s: %d NaNs (%.2f%%)", col, count, pct)

    logger.info(
        "Loaded %d days of weather: %s -> %s",
        len(df), df["date"].min().date(), df["date"].max().date(),
    )
    return df


# ===========================================================================
# Step 2: Impute missing weather values
# ===========================================================================

def impute_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps in the raw series.

    Continuous variables (temperatures, humidity, wind) are linearly
    interpolated; precipitation-like sums are zero-filled (a missing rain
    reading most plausibly means no rain).
    """
    logger.info("Imputing missing weather values...")

    interp_cols = [
        "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
        "apparent_temperature_mean", "dew_point_2m_mean",
        "relative_humidity_2m_mean",
        "wind_speed_10m_max", "wind_speed_10m_mean",
        "wind_gusts_10m_max",
        "wet_bulb_temperature_2m_mean",
        "sunshine_duration",
    ]

    zero_fill_cols = [
        "precipitation_sum", "rain_sum", "snowfall_sum",
        "et0_fao_evapotranspiration",
    ]

    for col in interp_cols:
        if col in df.columns:
            n_before = df[col].isna().sum()
            if n_before > 0:
                df[col] = df[col].interpolate(method="linear", limit_direction="both")
                n_after = df[col].isna().sum()
                logger.info("  %s: interpolated %d -> %d NaNs", col, n_before, n_after)

    for col in zero_fill_cols:
        if col in df.columns:
            n_before = df[col].isna().sum()
            if n_before > 0:
                df[col] = df[col].fillna(0.0)
                logger.info("  %s: zero-filled %d NaNs", col, n_before)

    remaining_nans = df.isna().sum().sum()
    if remaining_nans > 0:
        logger.warning("  %d NaN values remain after imputation!", remaining_nans)
    else:
        logger.info("  All NaNs resolved.")

    return df


# ===========================================================================
# Step 3: Primary environmental stressors
# ===========================================================================

def compute_thermal_stress_index(df: pd.DataFrame) -> pd.Series:
    """Degrees (°C) of the daily maximum above THERMAL_STRESS_THRESHOLD; 0 on cooler days."""
    result = (df["temperature_2m_max"] - THERMAL_STRESS_THRESHOLD).clip(lower=0.0)
    result = result.clip(*CLAMP_THERMAL_STRESS)

    n_nonzero = (result > 0).sum()
    logger.info(
        "thermal_stress_index: %d days with stress (%.1f%%), max=%.1f°C",
        n_nonzero, 100.0 * n_nonzero / len(df), result.max(),
    )
    return result


def compute_dew_point_spread(df: pd.DataFrame) -> pd.Series:
    """Mean temperature minus dew point (°C); small spreads mean humid, condensation-prone air."""
    result = df["temperature_2m_mean"] - df["dew_point_2m_mean"]
    result = result.clip(*CLAMP_DEW_POINT_SPREAD)

    pct_high_risk = 100.0 * (result < 2.0).sum() / len(df)
    logger.info(
        "dew_point_spread: mean=%.1f°C, %.1f%% of days below 2°C (high mold risk)",
        result.mean(), pct_high_risk,
    )
    return result


def compute_temp_diurnal_range(df: pd.DataFrame) -> pd.Series:
    """Daily maximum minus minimum temperature (°C)."""
    result = df["temperature_2m_max"] - df["temperature_2m_min"]
    result = result.clip(*CLAMP_TEMP_DIURNAL_RANGE)

    logger.info(
        "temp_diurnal_range: mean=%.1f°C, max=%.1f°C",
        result.mean(), result.max(),
    )
    return result


def compute_cooling_degree_days(df: pd.DataFrame) -> pd.Series:
    """Degrees (°C) of the daily mean above CDD_BASE_TEMP — a proxy for cooling load."""
    result = (df["temperature_2m_mean"] - CDD_BASE_TEMP).clip(lower=0.0)
    result = result.clip(*CLAMP_CDD)

    n_nonzero = (result > 0).sum()
    logger.info(
        "cooling_degree_days: %d days with CDD > 0 (%.1f%%), mean=%.2f",
        n_nonzero, 100.0 * n_nonzero / len(df), result.mean(),
    )
    return result


# ===========================================================================
# Step 4: Composite and pass-through features
# ===========================================================================

def compute_precipitation_features(df: pd.DataFrame) -> pd.DataFrame:
    """Binary rain flag plus an extreme-rain flag (above the p90 of wet days)."""
    precip = df["precipitation_sum"]
    is_rainy = (precip > 0.0).astype(int)

    wet_days = precip[precip > 0.0]
    if not wet_days.empty:
        threshold = wet_days.quantile(EXTREME_PRECIP_PERCENTILE / 100.0)
    else:
        threshold = 0.0
        logger.warning("No wet days found -- extreme_precip threshold set to 0.")

    is_extreme = (precip > threshold).astype(int)

    logger.info(
        "Precipitation: %.1f%% rainy days, extreme threshold=%.1f mm (p%d of wet days), "
        "%.1f%% extreme days",
        100.0 * is_rainy.mean(),
        threshold,
        EXTREME_PRECIP_PERCENTILE,
        100.0 * is_extreme.mean(),
    )

    return pd.DataFrame({
        "is_rainy": is_rainy,
        "is_extreme_precip": is_extreme,
    }, index=df.index)


# ===========================================================================
# Step 5: Rolling / window features
# ===========================================================================

def compute_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """7-day rolling std of mean temperature and 7-day water balance (precipitation - ET0)."""
    logger.info("Computing rolling weather features (window=%dd)...", ROLLING_WINDOW_SHORT)

    result = pd.DataFrame(index=df.index)

    result["temp_volatility_7d"] = (
        df["temperature_2m_mean"]
        .rolling(window=ROLLING_WINDOW_SHORT, min_periods=1)
        .std()
        .fillna(0.0)
    )

    daily_balance = df["precipitation_sum"] - df["et0_fao_evapotranspiration"]
    result["water_balance_7d"] = (
        daily_balance
        .rolling(window=ROLLING_WINDOW_SHORT, min_periods=1)
        .sum()
    )
    result["water_balance_7d"] = result["water_balance_7d"].clip(*CLAMP_WATER_BALANCE)

    logger.info(
        "  temp_volatility_7d: mean=%.2f, max=%.2f",
        result["temp_volatility_7d"].mean(), result["temp_volatility_7d"].max(),
    )
    logger.info(
        "  water_balance_7d: mean=%.1f mm, min=%.1f, max=%.1f",
        result["water_balance_7d"].mean(),
        result["water_balance_7d"].min(),
        result["water_balance_7d"].max(),
    )

    return result


# ===========================================================================
# Step 6: Assemble all features
# ===========================================================================

def build_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Orchestrate all weather feature computations.

    Args:
        df: Raw weather DataFrame (after imputation).

    Returns:
        DataFrame indexed by date with all engineered weather features.
    """
    logger.info("=" * 50)
    logger.info("ENGINEERING WEATHER FEATURES")
    logger.info("=" * 50)

    features = pd.DataFrame({"date": df["date"]})

    features["thermal_stress_index"] = compute_thermal_stress_index(df).values
    features["dew_point_spread"] = compute_dew_point_spread(df).values
    features["temp_diurnal_range"] = compute_temp_diurnal_range(df).values
    features["cooling_degree_days"] = compute_cooling_degree_days(df).values

    features["wet_bulb_temp_mean"] = df["wet_bulb_temperature_2m_mean"].values
    features["wind_speed_max"] = df["wind_speed_10m_max"].values

    precip_features = compute_precipitation_features(df)
    features["is_rainy"] = precip_features["is_rainy"].values
    features["is_extreme_precip"] = precip_features["is_extreme_precip"].values

    rolling = compute_rolling_features(df)
    features["temp_volatility_7d"] = rolling["temp_volatility_7d"].values
    features["water_balance_7d"] = rolling["water_balance_7d"].values

    # Consecutive days above thermal stress threshold
    df = df.copy()
    df["is_hot"] = (df["temperature_2m_max"] > THERMAL_STRESS_THRESHOLD).astype(int)
    stress_blocks = (df["is_hot"] != df["is_hot"].shift(1)).cumsum()
    features["consecutive_days_above_25c"] = df.groupby(stress_blocks)["is_hot"].cumsum()

    logger.info("Assembled %d weather features for %d days.", len(features.columns) - 1, len(features))

    return features


# ===========================================================================
# Step 7: Summary and validation
# ===========================================================================

def log_feature_summary(features: pd.DataFrame) -> None:
    """Log min/mean/max and NaN count for every engineered feature."""
    logger.info("=" * 50)
    logger.info("WEATHER FEATURE SUMMARY")
    logger.info("=" * 50)

    feature_cols = [c for c in features.columns if c != "date"]
    for col in feature_cols:
        s = features[col]
        n_nan = s.isna().sum()
        logger.info(
            "  %-25s  min=%8.2f  mean=%8.2f  max=%8.2f  NaN=%d",
            col, s.min(), s.mean(), s.max(), n_nan,
        )

    total_nans = features[feature_cols].isna().sum().sum()
    if total_nans > 0:
        logger.warning("Total NaN values across all features: %d", total_nans)
    else:
        logger.info("No NaN values in output features.")

    logger.info("=" * 50)


# ===========================================================================
# Step 8: Save
# ===========================================================================

def save_features(features: pd.DataFrame, path: Path) -> None:
    """Write the weather features CSV and log its size."""
    features.to_csv(path, index=False, encoding="utf-8-sig")
    size_mb = path.stat().st_size / 1e6
    logger.info("Saved weather features to %s (%d rows, %.2f MB).", path, len(features), size_mb)


# ===========================================================================
# Main pipeline
# ===========================================================================

def main(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Run the full weather feature engineering pipeline.

    Args:
        input_path: Path to the raw weather CSV.
        output_path: Path for the output features CSV.

    Returns:
        Weather features DataFrame.
    """
    logger.info("=" * 60)
    logger.info("WEATHER FEATURE ENGINEERING PIPELINE")
    logger.info("=" * 60)

    df = load_raw_weather(input_path)
    df = impute_weather(df)
    features = build_weather_features(df)
    log_feature_summary(features)
    save_features(features, output_path)

    logger.info("Done.")
    return features


def parse_args() -> argparse.Namespace:
    """Define and parse the standalone CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Build weather features from raw Open-Meteo daily data."
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Path to raw weather CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path for output features CSV (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    main(args.input, args.output)
