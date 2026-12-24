"""Runtime monitoring: the surrogate also predicts the well pressure; the field measures it. A large
relative residual means the model is outside what it learned (e.g. rock unlike its training data), so the
prediction is flagged and the slow physics simulator should be run instead."""
from __future__ import annotations
import numpy as np

def pressure_residual(pred_p: np.ndarray, measured_p: np.ndarray) -> np.ndarray:
    return np.abs(pred_p - measured_p) / np.maximum(np.abs(measured_p), 1e-6)

def calibrate_threshold(residuals_val: np.ndarray, q: float = 0.95) -> float:
    """Alert threshold = 95th percentile of residuals on in-distribution validation data."""
    return float(np.quantile(residuals_val, q))
