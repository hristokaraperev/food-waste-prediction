"""
Project-wide constants for the waste-prediction pipeline.

Import from here instead of copy-pasting into each script:
    from config import SPLIT_DATE, WEATHER_COLS, OPER_DELIVERY, ...

Scripts are typically run from the project root, so plain `from config import ...`
works. If running from a subdirectory, add the root to sys.path first:
    import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
"""

# ---------------------------------------------------------------------------
# Train / test date ranges
# ---------------------------------------------------------------------------
TRAIN_START = "2019-12-16"
TRAIN_END   = "2025-03-02"
TEST_START  = "2025-03-03"
TEST_END    = "2026-04-11"
SPLIT_DATE  = TEST_START          # first day of the test period

# ---------------------------------------------------------------------------
# Operation type codes as used in the supplier's ERP export
# ---------------------------------------------------------------------------
OPER_DELIVERY     = 1
OPER_SALE         = 2
OPER_WASTE        = 3
OPER_STOCKTAKING  = 4
OPER_TRANSFER_IN  = 7
OPER_TRANSFER_OUT = 8
OPER_WRITEOFF     = 11
OPER_CONSIGNMENT  = 15

# ---------------------------------------------------------------------------
# Feature clamping bounds and numerical-stability constants
# ---------------------------------------------------------------------------
CLAMP_STOCK_LEVEL    = (0.0, None)
CLAMP_DAYS_SINCE     = (0.0, 365.0)
CLAMP_STOCK_AGE      = (0.0, 90.0)
SAFE_DENOMINATOR_MIN = 1e-6
LAPLACE_ALPHA        = 1.0

# ---------------------------------------------------------------------------
# Feature column groups — canonical definitions used by ablation scripts
#
# Note on the paper's Table 1 counts: the paper's supplier-timing group (11)
# is SUPPLIER_RELIABILITY_COLS plus days_since_last_delivery, and its
# calendar group (13) is HOLIDAY_COLS plus day_of_week_sin/cos. Those extras
# deliberately live outside these lists so ablation variants that drop a
# group keep them.
# ---------------------------------------------------------------------------
WEATHER_COLS = [
    "temp_volatility_7d",
    "water_balance_7d",
    "thermal_stress_index",
    "dew_point_spread",
    "temp_diurnal_range",
    "cooling_degree_days",
    "wet_bulb_temp_mean",
    "wind_speed_max",
    "is_rainy",
    "is_extreme_precip",
    "consecutive_days_above_25c",
]

HOLIDAY_COLS = [
    "days_since_major_holiday",
    "is_national_holiday",
    "days_to_orthodox_easter",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "is_bridge_day",
    "wholesale_holiday_buildup",
    "is_major_name_day",
    "is_payday_window",
    "post_holiday_hangover_3d",
    "school_transition_week",
]

SUPPLIER_RELIABILITY_COLS = [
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

SURVIVAL_COLS = [
    "km_survival_prob",
    "km_hazard_rate",
    "km_high_risk_flag",
    "km_risk_tier",
]
