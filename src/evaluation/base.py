"""Basiskomponenten für Evaluation: Leakage-Policy & Feature-Alignment."""
from __future__ import annotations
import logging
from typing import List, Sequence, Set, Tuple
import numpy as np
try:
    from src.utils.feature_sync import synchronize_features  # type: ignore
except Exception:  # pragma: no cover
    synchronize_features = None  # Fallback

from ..metrics_logger import log_critical_issue

logger = logging.getLogger(__name__)

# Heuristische Muster für Leaks (ergänzbar über Konfiguration, ENV, etc.)
LEAK_PATTERNS = [
    'is_fold', 'is_call', 'is_raise', 'is_check', 'is_all_in', 'action_',
    'total_raises', 'total_calls', 'total_folds', 'total_invested',
    'bet_to_pot_ratio', 'amount', 'action_aggressiveness'
]
IDENTIFIER_COLUMNS = {
    'game_id', 'action_id', 'player_id', 'hole_card_1', 'hole_card_2',
    'flop_1', 'flop_2', 'flop_3', 'turn', 'river', 'position', 'strategy',
    'round', 'hand_strength_category', 'action_numeric'
}


def detect_leak_features(df, target: str, policy: str = 'strict') -> Set[str]:
    """Erkennt potentielle Leakage-Features im DataFrame.
    policy: 'strict' markiert alles was die Aktion direkt/indirekt verraten könnte.
    Rückgabe: Set mit Spaltennamen.
    """
    suspicious = set()
    if df is None:
        return suspicious
    cols = set(df.columns)
    for col in cols:
        cl = col.lower()
        if col == target:
            continue
        if col in IDENTIFIER_COLUMNS:
            suspicious.add(col)
            continue
        if any(p in cl for p in LEAK_PATTERNS):
            suspicious.add(col)
    if policy == 'strict':
        # Entferne obvious non-leaks falls fälschlich markiert (Whitelist Beispiel)
        whitelist = {'hand_strength', 'pot_after'}
        suspicious = {c for c in suspicious if c not in whitelist}
    return suspicious


def enforce_no_leakage(feature_names: Sequence[str], leak_columns: Set[str], model_name: str):
    forbidden = set(feature_names) & leak_columns
    if forbidden:
        msg = f"Leakage-Verstoß bei Modell {model_name}: verbotene Features: {sorted(forbidden)}"
        logger.error(msg)
        log_critical_issue(
            issue_name="leakage_violation",
            details={"model": model_name, "forbidden_features": sorted(forbidden)}
        )
        raise ValueError(msg)


def align_features(X, provided_feature_names: List[str], model_feature_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Stellt sicher, dass X die gleiche Reihenfolge/Anzahl wie model_feature_names hat.
    Nutzt zentrale synchronize_features falls vorhanden, sonst einfacher Fallback.
    """
    if synchronize_features is not None:
        return synchronize_features(X, provided_feature_names, model_feature_names)
    # Fallback: trimmen oder auffüllen
    import numpy as np
    target_dim = len(model_feature_names)
    if X.shape[1] == target_dim:
        return X, model_feature_names
    aligned = np.zeros((X.shape[0], target_dim))
    cols_copy = min(X.shape[1], target_dim)
    aligned[:, :cols_copy] = X[:, :cols_copy]
    return aligned, model_feature_names

__all__ = [
    'detect_leak_features', 'enforce_no_leakage', 'align_features'
]
