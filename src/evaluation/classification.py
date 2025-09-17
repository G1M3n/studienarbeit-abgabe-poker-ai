"""Klassifikationsmetriken ausgelagert."""
from __future__ import annotations
import logging
import numpy as np
from typing import Any, Dict, List, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error
)
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


def evaluate_classification(y_true, y_pred, metrics: List[str], model: Any = None, X: Optional[np.ndarray] = None) -> Dict[str, float]:
    results: Dict[str, float] = {}
    if y_true is None or y_pred is None:
        return results

    unique_vals = np.unique(y_true)
    is_binary = len(unique_vals) == 2
    # String / object -> LabelEncoding
    label_encoded = False
    if y_true.dtype.kind in {'U', 'S', 'O'}:
        le = LabelEncoder()
        all_labels = np.unique(np.concatenate([y_true, y_pred]))
        le.fit(all_labels)
        y_true_enc = le.transform(y_true)
        y_pred_enc = le.transform(y_pred)
        label_encoded = True
    else:
        y_true_enc = y_true
        y_pred_enc = y_pred

    # Accuracy
    if 'accuracy' in metrics:
        results['accuracy'] = accuracy_score(y_true_enc, y_pred_enc)

    # Precision
    if any(m.startswith('precision') for m in metrics):
        if is_binary:
            results['precision'] = precision_score(y_true_enc, y_pred_enc, zero_division=0)
        else:
            results['precision_macro'] = precision_score(y_true_enc, y_pred_enc, average='macro', zero_division=0)
            results['precision_weighted'] = precision_score(y_true_enc, y_pred_enc, average='weighted', zero_division=0)

    # Recall
    if any(m.startswith('recall') for m in metrics):
        if is_binary:
            results['recall'] = recall_score(y_true_enc, y_pred_enc, zero_division=0)
        else:
            results['recall_macro'] = recall_score(y_true_enc, y_pred_enc, average='macro', zero_division=0)
            results['recall_weighted'] = recall_score(y_true_enc, y_pred_enc, average='weighted', zero_division=0)

    # F1
    if any(m.startswith('f1') for m in metrics):
        if is_binary:
            results['f1_score'] = f1_score(y_true_enc, y_pred_enc, zero_division=0)
        else:
            results['f1_macro'] = f1_score(y_true_enc, y_pred_enc, average='macro', zero_division=0)
            results['f1_weighted'] = f1_score(y_true_enc, y_pred_enc, average='weighted', zero_division=0)

    # ROC AUC
    if 'roc_auc' in metrics and is_binary and model is not None and X is not None and hasattr(model, 'predict_proba'):
        try:
            proba = model.predict_proba(X)[:, 1]
            results['roc_auc'] = roc_auc_score(y_true_enc, proba)
        except Exception as e:  # pragma: no cover
            logger.debug(f"ROC AUC nicht berechenbar: {e}")

    # Optionale MSE (nur falls numerisch und sinnvoll)
    if 'mse' in metrics and not label_encoded:
        try:
            results['mse'] = mean_squared_error(y_true, y_pred)
        except Exception:
            pass

    return results

__all__ = ['evaluate_classification']
