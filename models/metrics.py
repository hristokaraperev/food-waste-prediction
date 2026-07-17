"""Standalone reimplementation of models/evaluation.py's metrics.

models/evaluation.py transitively imports models/definitions.py, which
requires torch. The formulas below are copied verbatim from
ResultsCollector.evaluate() and save_predictions() in models/evaluation.py so
that the classical baselines and analysis scripts can run without the
deep-learning stack while staying numerically identical to Table 2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, d2_tweedie_score

ID_COLS = ["GoodID", "date"]


class ResultsCollector:
    """Accumulates one metrics row per model; formulas identical to models/evaluation.py."""

    def __init__(self):
        """Start with an empty list of metric rows."""
        self._rows: list[dict] = []

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str, p: float = 1.5) -> dict:
        """Compute and store R², D² (Tweedie), MAE, NMAE%, RMSE, zero-accuracy%, and spike MAE."""
        y_pred = np.maximum(y_pred, 0)

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)

        try:
            floor = max(float(np.mean(y_true)) * 1e-3, 1e-3)
            y_pred_clipped = np.maximum(y_pred, floor)
            d2 = d2_tweedie_score(y_true, y_pred_clipped, power=p)
        except Exception:
            d2 = np.nan

        mean_y = np.mean(y_true)
        nmae = (mae / mean_y) * 100 if mean_y > 0 else 0.0

        zero_mask = y_true == 0
        pred_zero_mask = y_pred < 0.5
        zero_accuracy = (
            np.mean(pred_zero_mask[zero_mask]) * 100 if np.sum(zero_mask) > 0 else 0.0
        )

        non_zero_mask = y_true > 0
        spike_mae = (
            mean_absolute_error(y_true[non_zero_mask], y_pred[non_zero_mask])
            if np.sum(non_zero_mask) > 0 else 0.0
        )

        row = {
            "Model": model_name, "R2": r2, "D2": d2, "MAE": mae, "NMAE_pct": nmae,
            "RMSE": rmse, "Zero_Accuracy_pct": zero_accuracy, "Spike_MAE": spike_mae,
        }
        self._rows.append(row)
        return row

    def to_dataframe(self) -> pd.DataFrame:
        """Return the collected rows as a DataFrame (one row per evaluated model)."""
        return pd.DataFrame(self._rows)

    def save(self, path: Path) -> None:
        """Write the collected metrics table to CSV."""
        self.to_dataframe().to_csv(path, index=False)


def save_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str, output_dir: Path,
    index_df: pd.DataFrame | None = None,
) -> None:
    """Save per-row predictions to predictions_<model>.csv, mirroring evaluation.py.

    When index_df is given, its trailing rows (aligned to y_true's length)
    contribute the GoodID/date identifier columns.
    """
    y_pred_clamped = np.maximum(y_pred, 0)
    pred_df = pd.DataFrame({
        "y_true": y_true, "y_pred": y_pred_clamped,
        "error": y_true - y_pred_clamped, "abs_error": np.abs(y_true - y_pred_clamped),
    })
    if index_df is not None:
        offset = len(index_df) - len(y_true)
        aligned = index_df.iloc[offset:].reset_index(drop=True)
        for col in ID_COLS:
            if col in aligned.columns:
                pred_df[col] = aligned[col].values

    safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    path = output_dir / f"predictions_{safe_name}.csv"
    pred_df.to_csv(path, index=False)
