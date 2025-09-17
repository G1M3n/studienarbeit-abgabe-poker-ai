"""Zentraler Dispatcher für Modellevaluation (ersetzt monolithische evaluate_model)."""
from __future__ import annotations
import logging
import numpy as np
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set
import pandas as pd
from .classification import evaluate_classification
from .regression import evaluate_regression
from .base import enforce_no_leakage, align_features
from ..metrics_logger import log_model_metrics, log_error, log_debug_metrics

logger = logging.getLogger(__name__)

DEFAULT_METRICS = ['accuracy', 'precision', 'recall', 'f1_score', 'mse']


def evaluate_model(model: Any,
                   scaler: Optional[Any] = None,
                   X_test: Optional[np.ndarray] = None,
                   y_test: Optional[Sequence] = None,
                   metrics: Optional[List[str]] = None,
                   model_name: str = 'Model',
                   dataset_info: Optional[Dict[str, Any]] = None,
                   model_feature_names: Optional[List[str]] = None,
                   provided_feature_names: Optional[List[str]] = None,
                   leak_policy: str = 'strict',
                   leak_columns: Optional[Set[str]] = None) -> Dict[str, Any]:
    """Bewertet ein Modell und erzwingt optional Leakage-Policy.

    leak_columns: bereits upstream erkannte verbotene Feature-Spalten (Strings). Wird nur geprüft,
    wenn model_feature_names vorhanden (Mapping möglich). Upstream-Erkennung erlaubt flexible DF-Analyse.
    """
    if metrics is None:
        metrics = DEFAULT_METRICS
    if dataset_info is None:
        dataset_info = {}
    if leak_columns is None:
        leak_columns = set()

    results: Dict[str, Any] = {}

    try:
        if X_test is None or y_test is None:
            raise ValueError('X_test und y_test erforderlich')

        dataset_info.update({
            'n_samples': X_test.shape[0],
            'n_features': X_test.shape[1],
            'eval_time': datetime.now().isoformat(),
            'leak_policy': leak_policy,
            'leak_columns_count': len(leak_columns)
        })

        # Feature Alignment + Leakage Enforcement
        if model_feature_names is not None:
            if provided_feature_names is None:
                provided_feature_names = model_feature_names
            X_test, _ = align_features(X_test, provided_feature_names, model_feature_names)
            if leak_policy == 'strict' and leak_columns:
                enforce_no_leakage(model_feature_names, leak_columns, model_name)

        if scaler is not None:
            try:
                X_scaled = scaler.transform(X_test)
            except Exception:
                logger.debug('Scaler Transform fehlgeschlagen – verwende unskalierte Daten')
                X_scaled = X_test
        else:
            X_scaled = X_test

        if not hasattr(model, 'predict'):
            raise ValueError('Modell hat keine predict-Methode')

        y_pred = model.predict(X_scaled)
        unique_y = np.unique(y_test)
        is_classification = (y_test is not None and (
            getattr(y_test, 'dtype', None) is not None and (
                getattr(y_test, 'dtype').kind in {'U', 'S', 'O'} or (len(unique_y) <= 10 and np.all(np.equal(np.mod(unique_y, 1), 0)))
            )
        ))

        if is_classification:
            results.update(evaluate_classification(np.array(y_test), np.array(y_pred), metrics, model, X_scaled))
            model_type = 'classification'
        else:
            results.update(evaluate_regression(np.array(y_test), np.array(y_pred), metrics))
            model_type = 'regression'

        log_model_metrics(
            model_name=model_name,
            metrics=results,
            dataset_info=dataset_info,
            tags={'model_type': model_type}
        )
        log_debug_metrics(model_name=model_name, phase='evaluation', iteration='final', metrics={'results': results})
        logger.info(f"Bewertung {model_name} abgeschlossen: {results}")
        return results
    except Exception as e:  # pragma: no cover
        logger.error(f"Fehler in evaluate_model: {e}")
        log_error('evaluation_error', {'model': model_name}, e)
        return {'error': str(e)}


def compare_models(model_dict: Dict[str, Any], X_test: np.ndarray, y_test, metrics: Optional[List[str]] = None) -> pd.DataFrame:
    if metrics is None:
        metrics = DEFAULT_METRICS
    out: Dict[str, Dict[str, Any]] = {}
    for name, model in model_dict.items():
        out[name] = evaluate_model(model, None, X_test, y_test, metrics, name)
    return pd.DataFrame.from_dict(out, orient='index')

__all__ = ['evaluate_model', 'compare_models']
