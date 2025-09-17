"""Zentrales Evaluation-Paket.

Re-export kompatibler API aus dem früheren monolithischen Modul.
"""
from .model_dispatch import evaluate_model, compare_models
from .reporting import create_detailed_report, print_evaluation_summary
from .cfr import evaluate_deep_cfr, calculate_exploitability
from .policy import evaluate_policy_vs_data, compare_models_with_policies  # neu

__all__ = [
    'evaluate_model', 'compare_models', 'create_detailed_report',
    'print_evaluation_summary', 'evaluate_deep_cfr', 'calculate_exploitability',
    'evaluate_policy_vs_data', 'compare_models_with_policies'
]
