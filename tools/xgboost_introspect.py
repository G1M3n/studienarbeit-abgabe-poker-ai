"""Gemeinsame Introspektions-Hilfen für XGBoost-Modelle.

Konsolidiert Logik aus ehemaligen Debug-/Visualisierungsskripten:
- Feature-Namensanalyse
- Dimensions- und Überschneidungsvergleich
- Generierung eines Markdown-Reports

Verwendung:
    from tools.xgboost_introspect import (
        summarize_model, extract_feature_context,
        compare_model_and_current, generate_feature_report
    )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def summarize_model(model_dict: Dict) -> Dict[str, Optional[int]]:
    """Extrahiert Modell-Metadaten (robust gegenüber fehlenden Keys)."""
    if not isinstance(model_dict, dict):
        return {"valid": False}
    model = model_dict.get('model')
    feature_names = model_dict.get('feature_names')
    return {
        'valid': True,
        'has_feature_names': isinstance(feature_names, (list, tuple)),
        'num_feature_names': len(feature_names) if isinstance(feature_names, (list, tuple)) else None,
        'estimator_type': type(model).__name__ if model is not None else None,
        'n_features_in_': getattr(model, 'n_features_in_', None) if model is not None else None,
    }


def extract_feature_context(df: pd.DataFrame, target: str = 'action') -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Reproduziert konsistente Feature-Selektion ohne offensichtliche Leaks."""
    leak_patterns = [
        'total_raises', 'total_calls', 'total_folds', 'total_invested',
        'bet_to_pot', 'amount', 'is_fold', 'is_call', 'is_raise', 'is_check',
        'is_all_in', 'action_aggressiveness', 'is_aggressive', 'is_passive', 'action_',
    ]
    exclude = {
        'game_id', 'action_id', 'player_id', 'hole_card_1', 'hole_card_2',
        'flop_1', 'flop_2', 'flop_3', 'turn', 'river', 'position', 'action',
        'round', 'strategy', 'hand_strength_category', target, 'action_numeric'
    }
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [c for c in numeric_cols if c not in exclude and not any(p in c.lower() for p in leak_patterns)]
    X = df[feature_cols].values
    y = df[target].values if target in df.columns else np.zeros(len(df))
    X = np.nan_to_num(X, nan=0.0)
    return X, y, feature_cols


def compare_model_and_current(model_dict: Dict, current_feature_names: List[str]) -> Dict[str, any]:
    model_feature_names = model_dict.get('feature_names') or []
    set_model = set(model_feature_names)
    set_current = set(current_feature_names)
    missing = sorted(set_model - set_current)
    extra = sorted(set_current - set_model)
    overlap = sorted(set_model & set_current)
    return {
        'model_feature_count': len(model_feature_names),
        'current_feature_count': len(current_feature_names),
        'overlap': overlap[:25],
        'num_overlap': len(overlap),
        'missing': missing[:25],
        'num_missing': len(missing),
        'extra': extra[:25],
        'num_extra': len(extra),
    }


def generate_feature_report(model_dict: Dict, feature_names: List[str], X_shape: tuple, output_dir: str) -> str:
    summary = summarize_model(model_dict)
    cmp = compare_model_and_current(model_dict, feature_names)
    lines = [
        '# XGBoost Feature Introspektions-Report',
        f'Erstellt: {datetime.utcnow().isoformat()}Z',
        '',
        '## Modell',
        f"- Estimator: {summary['estimator_type']}",
        f"- n_features_in_: {summary['n_features_in_']}",
        f"- feature_names im Modell: {summary['num_feature_names']}",
        '## Extraktion',
        f"- Aktuelle Feature-Matrix: {X_shape}",
        f"- Extrahierte Feature-Namen: {len(feature_names)}",
        '## Vergleich',
        f"- Overlap: {cmp['num_overlap']}",
        f"- Missing: {cmp['num_missing']} (Sample: {cmp['missing']})",
        f"- Extra: {cmp['num_extra']} (Sample: {cmp['extra']})",
    ]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"xgboost_feature_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.md"
    out_file.write_text('\n'.join(lines), encoding='utf-8')
    logger.info("Feature-Report gespeichert: %s", out_file)
    return str(out_file)


__all__ = [
    'summarize_model',
    'extract_feature_context',
    'compare_model_and_current',
    'generate_feature_report'
]
