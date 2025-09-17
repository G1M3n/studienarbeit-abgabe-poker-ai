"""Regressionsmetriken ausgelagert."""
from __future__ import annotations
import numpy as np
from typing import Dict, List
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics import r2_score as _r2


def evaluate_regression(y_true, y_pred, metrics: List[str]) -> Dict[str, float]:
    results: Dict[str, float] = {}
    if y_true is None or y_pred is None:
        return results

    if 'mse' in metrics:
        results['mse'] = mean_squared_error(y_true, y_pred)
    if 'mae' in metrics:
        results['mae'] = mean_absolute_error(y_true, y_pred)
    if 'r2' in metrics:
        results['r2'] = _r2(y_true, y_pred)
    if 'rmse' in metrics:
        results['rmse'] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return results

__all__ = ['evaluate_regression']
