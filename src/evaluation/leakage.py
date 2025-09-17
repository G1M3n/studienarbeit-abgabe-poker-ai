"""Zentraler Leakage-Wrapper für Trainings-/Evaluationspipelines.

Funktionen:
- detect_and_log_leaks(df, target, policy='strict'): liefert Set verdächtiger Spalten & loggt.
- filter_leak_columns(df, leak_cols): entfernt erkannte Leaks (nur Kopie, nicht in-place)
- prepare_evaluation_data(df, feature_cols, target, leak_policy): orchestriert Erkennung & Bereinigung.
"""
from __future__ import annotations
import logging
from typing import List, Tuple, Set
import pandas as pd
from .base import detect_leak_features

logger = logging.getLogger(__name__)


def detect_and_log_leaks(df: pd.DataFrame, target: str, policy: str = 'strict') -> Set[str]:
    leaks = detect_leak_features(df, target, policy=policy)
    if leaks:
        logger.warning(f"Leakage-Kandidaten erkannt ({len(leaks)}): {sorted(leaks)}")
    else:
        logger.info("Keine offensichtlichen Leakage-Features erkannt.")
    return leaks


def filter_leak_columns(df: pd.DataFrame, leak_cols: Set[str]) -> pd.DataFrame:
    if not leak_cols:
        return df
    cols_to_keep = [c for c in df.columns if c not in leak_cols]
    return df[cols_to_keep].copy()


def prepare_evaluation_data(df: pd.DataFrame,
                            feature_cols: List[str],
                            target: str,
                            leak_policy: str = 'strict') -> Tuple[pd.DataFrame, List[str], Set[str]]:
    leaks = set()
    if leak_policy != 'off':
        leaks = detect_and_log_leaks(df[feature_cols + [target]], target, policy=leak_policy)
    cleaned_features = [c for c in feature_cols if c not in leaks]
    if len(cleaned_features) < len(feature_cols):
        logger.info(f"Reduziere Features von {len(feature_cols)} auf {len(cleaned_features)} nach Leakage-Filter")
    return df, cleaned_features, leaks

__all__ = ['detect_and_log_leaks', 'filter_leak_columns', 'prepare_evaluation_data']
