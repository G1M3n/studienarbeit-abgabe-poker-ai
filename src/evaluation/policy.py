"""Policy- & Strategie-Evaluierung (extrahiert aus monolithischer evaluation.py).

Funktionen:
- evaluate_policy_vs_data: Bewertet eine Policy (Dict / Modell) gegen Referenzdaten
- compare_models_with_policies: Gemeinsamer Vergleich ML-Modelle und Strategien

Ziele der Migration:
- Entkopplung von Modell-Dispatch
- Nutzung der bestehenden Klassifikations-Metriken
- Vorbereitung für zukünftige Policy-Typen (CFR, Heuristiken, RL)
"""
from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
from .classification import evaluate_classification
from .model_dispatch import evaluate_model  # Wiederverwendung der zentralen Evaluation

logger = logging.getLogger(__name__)

DEFAULT_POLICY_METRICS = ['accuracy', 'precision', 'recall', 'f1_score']


def evaluate_policy_vs_data(
    policy: Any,
    test_data: pd.DataFrame,
    feature_cols: List[str],
    action_col: str = 'action',
    metrics: Optional[List[str]] = None
) -> Dict[str, float]:
    """Bewertet eine Policy (Strategie-Dict oder Modell) gegen gelabelte Testdaten.

    Args:
        policy: Policy-Objekt, Strategie-Dict oder Modell mit predict()
        test_data: Referenzdaten (müssen action_col enthalten)
        feature_cols: Feature-Spaltennamen (Reihenfolge beibehalten)
        action_col: Zielspaltenname
        metrics: gewünschte Klassifikationsmetriken

    Returns:
        Dict mit Metriken oder Fehlermeldung
    """
    if metrics is None:
        metrics = DEFAULT_POLICY_METRICS

    try:
        if test_data is None or test_data.empty:
            raise ValueError("Leerer Testdatensatz für Policy-Evaluation")
        missing = [c for c in feature_cols if c not in test_data.columns]
        if missing:
            raise ValueError(f"Fehlende Feature-Spalten: {missing}")
        if action_col not in test_data.columns:
            raise ValueError(f"Zielspalte '{action_col}' fehlt")

        X = test_data[feature_cols].values
        y_true = test_data[action_col].values

        # Vorhersagen je nach Policy-Typ
        if isinstance(policy, dict):
            preds = [_predict_from_strategy_dict(policy, row) for _idx, row in test_data.iterrows()]
            y_pred = np.array(preds)
            policy_type = 'strategy_dict'
        elif hasattr(policy, 'predict'):
            y_pred = policy.predict(X)
            policy_type = 'model_like'
        else:
            preds = [_simple_heuristic_action(row) for _idx, row in test_data.iterrows()]
            y_pred = np.array(preds)
            policy_type = 'heuristic_fallback'

        metrics_out = evaluate_classification(np.array(y_true), np.array(y_pred), metrics, getattr(policy, 'model', None), X)
        metrics_out['policy_type'] = policy_type
        logger.info(f"Policy-Evaluation abgeschlossen ({policy_type}): {metrics_out}")
        return metrics_out
    except Exception as e:  # pragma: no cover
        logger.error(f"Fehler evaluate_policy_vs_data: {e}")
        return {'error': str(e)}


def compare_models_with_policies(
    models: Dict[str, Any],
    strategies: Dict[str, Any],
    test_data: pd.DataFrame,
    feature_cols: List[str],
    action_col: str = 'action',
    model_metrics: Optional[List[str]] = None,
    policy_metrics: Optional[List[str]] = None
) -> pd.DataFrame:
    """Vergleicht ML-Modelle (über evaluate_model) und Strategien (Policy-Funktionen).

    Args:
        models: Name -> Modell
        strategies: Name -> Strategie (dict / Objekt)
        test_data: Referenzdaten
        feature_cols: Feature-Spalten
        action_col: Zielspalte
        model_metrics: Metriken für ML-Modelle
        policy_metrics: Metriken für Strategien

    Returns:
        DataFrame mit kombinierter Übersicht.
    """
    if model_metrics is None:
        model_metrics = DEFAULT_POLICY_METRICS
    if policy_metrics is None:
        policy_metrics = DEFAULT_POLICY_METRICS

    results: Dict[str, Dict[str, Any]] = {}
    try:
        # Modelle
        X = test_data[feature_cols].values
        y = test_data[action_col].values
        for name, model in models.items():
            try:
                res = evaluate_model(model, None, X, y, model_metrics, model_name=name)
                res['type'] = 'model'
                results[name] = res
            except Exception as me:  # pragma: no cover
                logger.error(f"Model {name} Fehler: {me}")
                results[name] = {'error': str(me), 'type': 'model'}

        # Strategien
        for name, strat in strategies.items():
            try:
                res = evaluate_policy_vs_data(strat, test_data, feature_cols, action_col, policy_metrics)
                res['type'] = 'strategy'
                results[name] = res
            except Exception as se:  # pragma: no cover
                logger.error(f"Strategie {name} Fehler: {se}")
                results[name] = {'error': str(se), 'type': 'strategy'}

        df = pd.DataFrame.from_dict(results, orient='index')
        logger.info("Vergleich Modelle & Strategien abgeschlossen")
        return df
    except Exception as e:  # pragma: no cover
        logger.error(f"compare_models_with_policies Fehler: {e}")
        return pd.DataFrame()


# --- Hilfsfunktionen ---

def _predict_from_strategy_dict(strategy: Dict, row: pd.Series) -> str:
    """Placeholder für Strategy-Dict-Basierte Aktionsvorhersage.
    
    Derzeit unbekannte Struktur der Strategy-Dicts, daher Standard-Aktion.
    """
    return 'call'


def _simple_heuristic_action(row: pd.Series) -> str:
    if 'hand_strength' in row and isinstance(row['hand_strength'], (int, float)) and row['hand_strength'] > 0.7:
        return 'raise'
    if 'pot_after' in row and row['pot_after'] < 10:
        return 'raise'
    return 'check'

__all__ = [
    'evaluate_policy_vs_data', 'compare_models_with_policies'
]
