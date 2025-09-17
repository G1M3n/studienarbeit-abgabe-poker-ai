"""DEPRECATED: Dieses Modul ist archiviert.

Bitte auf das neue Paket `src.evaluation` migrieren.
Beispiel:
    from src.evaluation import evaluate_model, evaluate_policy_vs_data

Die frühere monolithische Implementierung wurde nach `src/evaluation/` modularisiert.
Siehe `archive/legacy_evaluation/README.md` für Details.
"""
from __future__ import annotations
import warnings as _warnings

_warnings.warn(
    "Das Modul 'src.evaluation' (Datei evaluation.py) ist veraltet. Verwende das Paket 'src.evaluation'.",
    DeprecationWarning,
    stacklevel=2
)

# Re-Exports für Rückwärtskompatibilität
from .evaluation import (  # type: ignore  # noqa: F401
    evaluate_model,
    compare_models,
    evaluate_policy_vs_data,
    compare_models_with_policies,
    evaluate_deep_cfr,
    calculate_exploitability,
    evaluate_sessions,
    create_detailed_report,
    print_evaluation_summary,
)
