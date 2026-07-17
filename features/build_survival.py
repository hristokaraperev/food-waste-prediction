"""
Kaplan-Meier survival features for perishable produce waste prediction.

Implements a fit/transform pattern:
  1. fit_and_save(train_df, model_path) -- fit KM on training data, save to JSON
  2. load_and_transform(df, model_path) -- load saved model, add km_* features

KM features produced:
  km_survival_prob  -- S(t): probability stock of this age hasn't been wasted
  km_hazard_rate    -- h(t): discrete instantaneous hazard
  km_high_risk_flag -- 1 when S(t) is at or below HIGH_RISK_THRESHOLD
  km_risk_tier      -- 0=Safe, 1=Warning, 2=Critical based on S(t)

IMPORTANT -- Leakage prevention:
  The model MUST be fit on training data only.
  Call fit_and_save() on the training panel.
  Call load_and_transform() on both train and test panels.

Usage (standalone):
    python features/build_survival.py \
        --train-panel artifacts/train/train_features.csv \
        --test-panel  artifacts/test/test_features.csv \
        --model-out   artifacts/km_model.json

Callable from pipeline.py:
    from features.build_survival import fit_and_save, load_and_transform
    fit_and_save(train_df, model_path)
    train_df = load_and_transform(train_df, model_path)
    test_df  = load_and_transform(test_df, model_path)

Requirements:
    pandas, numpy (no external survival analysis libraries needed)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_EVENTS_FOR_FIT = 20   # waste events needed to fit a subcategory/category curve
MAX_KM_AGE = 90           # stock ages are clipped to 0..90 days (paper's T_max)

# S(t) cutoffs: tier 0 (safe) above 0.7, tier 2 (critical) at or below 0.3;
# the high-risk flag fires at the critical threshold.
TIER_SAFE_THRESHOLD = 0.7
TIER_CRITICAL_THRESHOLD = 0.3
HIGH_RISK_THRESHOLD = 0.3

COL_SURVIVAL_PROB = "km_survival_prob"
COL_HAZARD_RATE = "km_hazard_rate"
COL_HIGH_RISK_FLAG = "km_high_risk_flag"
COL_RISK_TIER = "km_risk_tier"

SURVIVAL_FEATURE_COLS = [COL_SURVIVAL_PROB, COL_HAZARD_RATE, COL_HIGH_RISK_FLAG, COL_RISK_TIER]

REQUIRED_COLS_FIT = ["weighted_stock_age", "waste_event", "stock_level", "Subcategory"]
REQUIRED_COLS_TRANSFORM = ["weighted_stock_age", "Subcategory"]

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
# KM Estimator (pure numpy)
# ===========================================================================

def _fit_km_curve(ages, events, max_age=MAX_KM_AGE):
    """Fit one discrete-time Kaplan-Meier-style curve.

    Args:
        ages: Integer stock ages of the observed good-days.
        events: Waste-event indicator (0/1) per observation.
        max_age: Curves cover ages 0..max_age; older ages are clipped.

    Returns:
        (survival, hazard) dicts keyed by age t, where hazard[t] is the
        waste-event frequency among observations at age t and survival[t] is
        the running product of (1 - hazard) up to t. With no observations at
        all, returns the flat S(t)=1 / h(t)=0 curves.
    """
    if len(ages) == 0:
        flat_surv = {t: 1.0 for t in range(max_age + 1)}
        flat_haz = {t: 0.0 for t in range(max_age + 1)}
        return flat_surv, flat_haz

    # In a daily panel every stock-positive good-day at age t counts once
    # toward the at-risk set, so the bincount IS the at-risk count n(t).
    n_at_risk = np.bincount(np.clip(ages, 0, max_age), minlength=max_age + 1)

    event_at_age = np.bincount(
        np.clip(ages[events == 1], 0, max_age), minlength=max_age + 1
    )

    survival = {}
    hazard = {}
    s_t = 1.0

    for t in range(max_age + 1):
        if n_at_risk[t] > 0:
            h_t = event_at_age[t] / n_at_risk[t]
            s_t *= (1.0 - h_t)
        else:
            h_t = 0.0
        survival[t] = s_t
        hazard[t] = h_t

    return survival, hazard


# ===========================================================================
# SubcategorySurvivalModel
# ===========================================================================

class SubcategorySurvivalModel:
    """Fits Kaplan-Meier survival curves per Subcategory with hierarchical fallback.

    Fallback hierarchy: Subcategory -> Category -> Global.
    """

    def __init__(
        self,
        min_events=MIN_EVENTS_FOR_FIT,
        max_age=MAX_KM_AGE,
        high_risk_threshold=HIGH_RISK_THRESHOLD,
        tier_safe=TIER_SAFE_THRESHOLD,
        tier_critical=TIER_CRITICAL_THRESHOLD,
    ):
        """Store fitting thresholds; module constants provide the paper's defaults."""
        self.min_events = min_events
        self.max_age = max_age
        self.high_risk_threshold = high_risk_threshold
        self.tier_safe = tier_safe
        self.tier_critical = tier_critical

        self.curves_: dict = {}
        self.hazards_: dict = {}
        self.fallback_map_: dict = {}
        self.is_fitted_ = False

    def fit(self, panel: pd.DataFrame) -> "SubcategorySurvivalModel":
        """Fit curves on the stock-positive rows of a (train) panel.

        Fits a global curve first, then per-category and per-subcategory
        curves for groups with at least min_events waste events. Subcategories
        below the threshold fall back to their category's curve, and to the
        global curve when the category has no curve either.
        """
        missing = [c for c in REQUIRED_COLS_FIT if c not in panel.columns]
        if missing:
            raise KeyError(f"Missing required columns for fit: {missing}")

        has_category = "Category" in panel.columns
        mask = panel["stock_level"] > 0
        df = panel.loc[mask].copy()

        total_events = df["waste_event"].sum()
        if len(df) == 0 or total_events == 0:
            raise ValueError(
                f"Cannot fit survival model: {len(df)} rows with stock, "
                f"{total_events} waste events."
            )

        logger.info(
            "Fitting KM survival model: %d observations, %d waste events, %d subcategories.",
            len(df), int(total_events), df["Subcategory"].nunique(),
        )

        df["_age_int"] = np.floor(df["weighted_stock_age"]).astype(int).clip(0, self.max_age)
        ages_all = df["_age_int"].values
        events_all = df["waste_event"].values

        surv, haz = _fit_km_curve(ages_all, events_all, self.max_age)
        self.curves_["global"] = surv
        self.hazards_["global"] = haz
        logger.info("  Global KM: S(%d)=%.3f", self.max_age, surv[self.max_age])

        if has_category:
            for cat, cat_df in df.groupby("Category"):
                cat_events = cat_df["waste_event"].sum()
                if cat_events >= self.min_events:
                    key = f"category::{cat}"
                    surv, haz = _fit_km_curve(
                        cat_df["_age_int"].values, cat_df["waste_event"].values, self.max_age
                    )
                    self.curves_[key] = surv
                    self.hazards_[key] = haz

        n_subcat_fitted = n_fallback_cat = n_fallback_global = 0

        for subcat, sub_df in df.groupby("Subcategory"):
            sub_events = sub_df["waste_event"].sum()
            subcat_key = f"subcategory::{subcat}"

            if sub_events >= self.min_events:
                surv, haz = _fit_km_curve(
                    sub_df["_age_int"].values, sub_df["waste_event"].values, self.max_age
                )
                self.curves_[subcat_key] = surv
                self.hazards_[subcat_key] = haz
                self.fallback_map_[subcat] = subcat_key
                n_subcat_fitted += 1
            else:
                if has_category:
                    cat = sub_df["Category"].iloc[0]
                    cat_key = f"category::{cat}"
                    if cat_key in self.curves_:
                        self.fallback_map_[subcat] = cat_key
                        n_fallback_cat += 1
                        continue
                self.fallback_map_[subcat] = "global"
                n_fallback_global += 1

        self.is_fitted_ = True
        logger.info(
            "KM fitted: %d subcat curves, %d -> category, %d -> global. Total curves: %d.",
            n_subcat_fitted, n_fallback_cat, n_fallback_global, len(self.curves_),
        )
        return self

    def transform(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of the panel with the four km_* columns added.

        Each row's subcategory is mapped to its fitted (or fallback) curve and
        the clipped integer stock age selects km_survival_prob and
        km_hazard_rate; km_high_risk_flag and km_risk_tier are then thresholds
        on the survival value. Subcategories never seen in fit() use the
        global curve.
        """
        if not self.is_fitted_:
            raise RuntimeError("Model not fitted. Call fit() or load() first.")

        missing = [c for c in REQUIRED_COLS_TRANSFORM if c not in panel.columns]
        if missing:
            raise KeyError(f"Missing required columns for transform: {missing}")

        logger.info("Transforming %d rows with KM survival features...", len(panel))

        panel = panel.copy()
        age_int = np.floor(panel["weighted_stock_age"].values).astype(int)
        age_int = np.clip(age_int, 0, self.max_age)

        subcat_series = panel["Subcategory"]
        curve_keys = subcat_series.map(self.fallback_map_).fillna("global")

        n_unknown = int((~subcat_series.isin(self.fallback_map_)).sum())

        curve_arrays = {}
        hazard_arrays = {}
        for key, curve in self.curves_.items():
            arr = np.ones(self.max_age + 1, dtype=np.float64)
            for t in range(self.max_age + 1):
                arr[t] = curve.get(t, arr[t - 1] if t > 0 else 1.0)
            curve_arrays[key] = arr

            haz_dict = self.hazards_.get(key, {})
            h_arr = np.zeros(self.max_age + 1, dtype=np.float64)
            for t in range(self.max_age + 1):
                h_arr[t] = haz_dict.get(t, 0.0)
            hazard_arrays[key] = h_arr

        survival_probs = np.ones(len(panel), dtype=np.float64)
        hazard_rates = np.zeros(len(panel), dtype=np.float64)

        for key, group_mask in curve_keys.groupby(curve_keys).groups.items():
            s_arr = curve_arrays.get(key)
            h_arr = hazard_arrays.get(key)
            if s_arr is None:
                continue
            idx = age_int[group_mask]
            survival_probs[group_mask] = s_arr[idx]
            hazard_rates[group_mask] = h_arr[idx]

        if n_unknown > 0:
            logger.warning("%d rows have unseen subcategories -- using global KM.", n_unknown)

        panel[COL_SURVIVAL_PROB] = survival_probs
        panel[COL_HAZARD_RATE] = hazard_rates
        panel[COL_HIGH_RISK_FLAG] = (survival_probs <= self.high_risk_threshold).astype(int)

        risk_tier = np.ones(len(panel), dtype=int)
        risk_tier[survival_probs > self.tier_safe] = 0
        risk_tier[survival_probs <= self.tier_critical] = 2
        panel[COL_RISK_TIER] = risk_tier

        logger.info(
            "Survival features: S(t) mean=%.3f | h(t) mean=%.4f | "
            "high-risk=%d (%.1f%%)",
            np.mean(survival_probs), np.mean(hazard_rates),
            panel[COL_HIGH_RISK_FLAG].sum(),
            100.0 * panel[COL_HIGH_RISK_FLAG].sum() / len(panel),
        )
        return panel

    def save(self, path) -> None:
        """Serialize the fitted curves, fallback map, and config to a JSON file."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot save unfitted model.")
        path = Path(path)

        curves_json = {k: {str(a): p for a, p in v.items()} for k, v in self.curves_.items()}
        hazards_json = {k: {str(a): r for a, r in v.items()} for k, v in self.hazards_.items()}
        data = {
            "curves": curves_json,
            "hazards": hazards_json,
            "fallback_map": self.fallback_map_,
            "config": {
                "min_events": self.min_events,
                "max_age": self.max_age,
                "high_risk_threshold": self.high_risk_threshold,
                "tier_safe": self.tier_safe,
                "tier_critical": self.tier_critical,
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("Saved KM model to %s (%d curves).", path, len(self.curves_))

    @classmethod
    def load(cls, path) -> "SubcategorySurvivalModel":
        """Load a fitted model from JSON (curve ages are re-keyed from str to int)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"KM model file not found: {path}")
        logger.info("Loading KM survival model from %s", path)

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for required_key in ("curves", "fallback_map", "config"):
            if required_key not in data:
                raise ValueError(f"Invalid KM model file: missing '{required_key}' key.")

        config = data["config"]
        model = cls(
            min_events=config.get("min_events", MIN_EVENTS_FOR_FIT),
            max_age=config.get("max_age", MAX_KM_AGE),
            high_risk_threshold=config.get("high_risk_threshold", HIGH_RISK_THRESHOLD),
            tier_safe=config.get("tier_safe", TIER_SAFE_THRESHOLD),
            tier_critical=config.get("tier_critical", TIER_CRITICAL_THRESHOLD),
        )
        for key, curve_str in data["curves"].items():
            model.curves_[key] = {int(a): p for a, p in curve_str.items()}
        if "hazards" in data:
            for key, haz_str in data["hazards"].items():
                model.hazards_[key] = {int(a): r for a, r in haz_str.items()}
        else:
            logger.warning("No hazard data in model file -- km_hazard_rate will be 0.")

        model.fallback_map_ = data["fallback_map"]
        model.is_fitted_ = True

        logger.info("Loaded KM model: %d curves, %d fallback mappings.",
                    len(model.curves_), len(model.fallback_map_))
        return model

    def summarize_curves(self) -> pd.DataFrame:
        """One diagnostic row per fitted curve.

        Reports survival at milestone ages, the median survival age (first age
        with S(t) <= 0.5), the peak hazard and its age, and how many
        subcategories resolve to the curve through the fallback map.
        """
        if not self.is_fitted_:
            raise RuntimeError("Model not fitted.")

        milestones = [1, 3, 7, 14, 30, 60, 90]
        usage_counts = {}
        for key in self.fallback_map_.values():
            usage_counts[key] = usage_counts.get(key, 0) + 1

        rows = []
        for key, curve in self.curves_.items():
            level, name = (key.split("::", 1) if "::" in key else (key, ""))
            row = {"curve_key": key, "level": level, "name": name}
            for m in milestones:
                m_clamped = min(m, self.max_age)
                row[f"S({m})"] = curve.get(m_clamped, 1.0)

            median_age = None
            for t in range(self.max_age + 1):
                if curve.get(t, 1.0) <= 0.5:
                    median_age = t
                    break
            row["median_survival_age"] = median_age

            haz_dict = self.hazards_.get(key, {})
            if haz_dict:
                peak_age = max(haz_dict, key=haz_dict.get)
                row["peak_hazard_rate"] = haz_dict[peak_age]
                row["peak_hazard_age"] = peak_age
            else:
                row["peak_hazard_rate"] = None
                row["peak_hazard_age"] = None

            row["n_subcategories_using"] = usage_counts.get(key, 0)
            rows.append(row)

        return pd.DataFrame(rows).sort_values(["level", "name"]).reset_index(drop=True)


# ===========================================================================
# High-level pipeline functions (called by pipeline.py)
# ===========================================================================

def fit_and_save(train_df: pd.DataFrame, model_path: Path, min_events: int = MIN_EVENTS_FOR_FIT) -> SubcategorySurvivalModel:
    """Fit KM survival model on training panel and save to disk.

    Args:
        train_df: Training panel with required columns.
        model_path: Path to save the fitted model JSON.
        min_events: Minimum waste events per subcategory to fit a curve.

    Returns:
        Fitted SubcategorySurvivalModel.
    """
    logger.info("Fitting KM survival model on training panel (%d rows)...", len(train_df))
    model = SubcategorySurvivalModel(min_events=min_events)
    model.fit(train_df)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    summary = model.summarize_curves()
    summary_path = Path(model_path).with_suffix(".summary.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    logger.info("Saved curve summary to %s", summary_path)

    return model


def load_and_transform(df: pd.DataFrame, model_path: Path) -> pd.DataFrame:
    """Load a fitted KM model and add survival features to a panel.

    Args:
        df: Panel DataFrame (train or test).
        model_path: Path to the fitted KM model JSON.

    Returns:
        Panel with km_* columns added.
    """
    model = SubcategorySurvivalModel.load(model_path)
    return model.transform(df)


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    """Define and parse the standalone CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Fit KM survival model on training panel, apply to both splits."
    )
    parser.add_argument("--train-panel", type=Path, required=True,
                        help="Path to train features CSV (with stock_level, weighted_stock_age).")
    parser.add_argument("--test-panel", type=Path, required=True,
                        help="Path to test features CSV.")
    parser.add_argument("--train-out", type=Path, default=None,
                        help="Output path for enriched train CSV (default: overwrite input).")
    parser.add_argument("--test-out", type=Path, default=None,
                        help="Output path for enriched test CSV (default: overwrite input).")
    parser.add_argument("--model-out", type=Path, default=Path("km_model.json"),
                        help="Path to save the fitted KM model JSON (default: km_model.json).")
    parser.add_argument("--min-events", type=int, default=MIN_EVENTS_FOR_FIT,
                        help=f"Minimum waste events per subcategory (default: {MIN_EVENTS_FOR_FIT}).")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> None:
    """CLI: fit on the train panel, then enrich both panels with km_* columns."""
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    logger.info("Loading train panel from %s", args.train_panel)
    train_df = pd.read_csv(args.train_panel, encoding="utf-8-sig")
    train_df["date"] = pd.to_datetime(train_df["date"])
    logger.info("Train: %d rows x %d cols", len(train_df), len(train_df.columns))

    logger.info("Loading test panel from %s", args.test_panel)
    test_df = pd.read_csv(args.test_panel, encoding="utf-8-sig")
    test_df["date"] = pd.to_datetime(test_df["date"])
    logger.info("Test: %d rows x %d cols", len(test_df), len(test_df.columns))

    model = fit_and_save(train_df, args.model_out, min_events=args.min_events)

    train_out = args.train_out or args.train_panel
    test_out = args.test_out or args.test_panel

    logger.info("Transforming train panel...")
    train_enriched = model.transform(train_df)
    train_enriched.to_csv(train_out, index=False, encoding="utf-8-sig")
    logger.info("Saved enriched train panel to %s (%d rows, %d cols)",
                train_out, len(train_enriched), len(train_enriched.columns))

    logger.info("Transforming test panel...")
    test_enriched = load_and_transform(test_df, args.model_out)
    test_enriched.to_csv(test_out, index=False, encoding="utf-8-sig")
    logger.info("Saved enriched test panel to %s (%d rows, %d cols)",
                test_out, len(test_enriched), len(test_enriched.columns))

    logger.info("Done.")


if __name__ == "__main__":
    main()
