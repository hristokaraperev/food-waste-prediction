"""
Fetch historical daily weather data from the Open-Meteo Archive API.

Downloads daily weather variables for the supplier's warehouse location and
saves them to a CSV file. Pass an earlier --start if downstream rolling
features need warm-up days before the panel start.

The coordinates below are an anonymized placeholder (Sofia, Bulgaria) — the
paper's results used the supplier's actual warehouse location, which is
withheld for anonymity. Set WAREHOUSE_LAT / WAREHOUSE_LON to your own
location before fetching.

Open-Meteo API docs: https://open-meteo.com/en/docs/historical-weather-api

Output:
    artifacts/weather_raw.csv — daily weather data for the configured location

Usage:
    python features/fetch_weather.py --start 2019-11-16 --end 2025-03-02 --output artifacts/weather_raw.csv

Callable from pipeline.py:
    from features.fetch_weather import fetch_weather, save_weather
    df = fetch_weather(start_date, end_date)
    save_weather(df, output_path)
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Anonymized placeholder (Sofia, Bulgaria) — set to your warehouse location.
# The paper's weather inputs used the supplier's actual warehouse coordinates.
WAREHOUSE_LAT = 42.6977
WAREHOUSE_LON = 23.3219

API_BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_mean",
    "dew_point_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "wind_gusts_10m_max",
    "et0_fao_evapotranspiration",
    "wet_bulb_temperature_2m_mean",
    "sunshine_duration",
]

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "artifacts" / "weather_raw.csv"

REQUEST_TIMEOUT = 60          # seconds per HTTP request
MAX_RETRIES = 3               # attempts per chunk before giving up
RETRY_DELAY = 5               # seconds between attempts
MAX_DAYS_PER_REQUEST = 3650   # fetch in <= 10-year chunks to stay under API limits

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
# API interaction
# ===========================================================================

def build_api_url(
    start_date: str,
    end_date: str,
    latitude: float = WAREHOUSE_LAT,
    longitude: float = WAREHOUSE_LON,
) -> str:
    """Compose the Open-Meteo archive request URL for all daily variables."""
    daily_str = ",".join(DAILY_VARIABLES)
    url = (
        f"{API_BASE_URL}"
        f"?latitude={latitude}"
        f"&longitude={longitude}"
        f"&start_date={start_date}"
        f"&end_date={end_date}"
        f"&daily={daily_str}"
        f"&timezone=Europe%2FSofia"
    )
    return url


def fetch_chunk(start_date: str, end_date: str) -> dict:
    """GET one date-range chunk with retries; return the parsed JSON payload."""
    url = build_api_url(start_date, end_date)
    logger.debug("Request URL: %s", url)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(
                "Fetching weather data %s → %s (attempt %d/%d)...",
                start_date, end_date, attempt, MAX_RETRIES,
            )
            response = requests.get(url, timeout=REQUEST_TIMEOUT)

            if response.status_code != 200:
                try:
                    err_body = response.json()
                    logger.error(
                        "  API error %d: %s",
                        response.status_code,
                        err_body.get("reason", response.text[:500]),
                    )
                except Exception:
                    logger.error("  API error %d: %s", response.status_code, response.text[:500])

            response.raise_for_status()
            data = response.json()

            if "daily" not in data:
                raise ValueError(
                    f"API response missing 'daily' key. Keys: {list(data.keys())}. "
                    f"Possible error: {data.get('reason', 'unknown')}"
                )

            n_days = len(data["daily"].get("time", []))
            logger.info("  Received %d days of data.", n_days)
            return data

        except requests.RequestException as exc:
            logger.warning("  Request failed: %s", exc)
            if attempt < MAX_RETRIES:
                logger.info("  Retrying in %d seconds...", RETRY_DELAY)
                time.sleep(RETRY_DELAY)
            else:
                logger.error("All %d attempts failed.", MAX_RETRIES)
                raise


def fetch_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch daily weather data for the configured warehouse location.

    Args:
        start_date: ISO format start date (YYYY-MM-DD).
        end_date: ISO format end date (YYYY-MM-DD).

    Returns:
        DataFrame with 'date' column and all requested daily variables.
    """
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    total_days = (end - start).days

    if total_days <= 0:
        raise ValueError(f"Invalid date range: {start_date} → {end_date}")

    logger.info(
        "Fetching weather for warehouse location (%.4f, %.4f): %s → %s (%d days)",
        WAREHOUSE_LAT, WAREHOUSE_LON, start_date, end_date, total_days,
    )

    chunks = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + pd.Timedelta(days=MAX_DAYS_PER_REQUEST - 1), end)
        data = fetch_chunk(
            chunk_start.strftime("%Y-%m-%d"),
            chunk_end.strftime("%Y-%m-%d"),
        )

        daily = data["daily"]
        chunk_df = pd.DataFrame(daily)
        chunks.append(chunk_df)

        chunk_start = chunk_end + pd.Timedelta(days=1)

    df = pd.concat(chunks, ignore_index=True)
    df = df.rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)

    logger.info("Total weather data: %d rows, %d columns.", len(df), len(df.columns))
    return df


# ===========================================================================
# Validation
# ===========================================================================

def validate_weather(df: pd.DataFrame) -> None:
    """Log NaN counts, calendar gaps, and a temperature sanity summary."""
    logger.info("=" * 50)
    logger.info("WEATHER DATA QUALITY CHECK")
    logger.info("=" * 50)

    nan_counts = df.isna().sum()
    nan_cols = nan_counts[nan_counts > 0]
    if not nan_cols.empty:
        logger.warning("Columns with NaN values:")
        for col, count in nan_cols.items():
            pct = 100.0 * count / len(df)
            logger.warning("  %s: %d NaNs (%.2f%%)", col, count, pct)
    else:
        logger.info("No NaN values in any column.")

    date_diffs = df["date"].diff().dropna()
    gaps = date_diffs[date_diffs > pd.Timedelta(days=1)]
    if not gaps.empty:
        logger.warning("Date gaps found: %d gaps", len(gaps))
        for idx in gaps.index[:5]:
            logger.warning(
                "  Gap after %s: %s",
                df.loc[idx - 1, "date"].date(),
                gaps.loc[idx],
            )
    else:
        logger.info("No date gaps — continuous daily coverage.")

    if "temperature_2m_mean" in df.columns:
        t = df["temperature_2m_mean"]
        logger.info(
            "Temperature mean: min=%.1f°C, max=%.1f°C, mean=%.1f°C",
            t.min(), t.max(), t.mean(),
        )

    logger.info("=" * 50)


# ===========================================================================
# Save
# ===========================================================================

def save_weather(df: pd.DataFrame, path: Path) -> None:
    """Write the raw weather CSV and log its size."""
    df.to_csv(path, index=False, encoding="utf-8-sig")
    size_mb = path.stat().st_size / 1e6
    logger.info("Saved weather data to %s (%d rows, %.2f MB).", path, len(df), size_mb)


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    """Define and parse the standalone CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Fetch historical daily weather from Open-Meteo for the configured warehouse location."
    )
    parser.add_argument(
        "--start", "-s",
        type=str,
        required=True,
        help="Start date YYYY-MM-DD (include warm-up days before panel start if needed)",
    )
    parser.add_argument(
        "--end", "-e",
        type=str,
        required=True,
        help="End date YYYY-MM-DD",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    return parser.parse_args()


def main() -> None:
    """CLI: fetch, validate, and save the raw daily weather data."""
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    logger.info("=" * 60)
    logger.info("FETCH WEATHER DATA — OPEN-METEO ARCHIVE")
    logger.info("=" * 60)

    df = fetch_weather(args.start, args.end)
    validate_weather(df)
    save_weather(df, args.output)

    logger.info("Done.")


if __name__ == "__main__":
    main()
