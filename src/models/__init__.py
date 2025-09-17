"""
Modellpaket für Pokeralgorithmen.

Dieses Paket enthält verschiedene Modellimplementierungen für Poker:
- CFR (Counterfactual Regret Minimization)
- Deep CFR (Deep Counterfactual Regret Minimization)
- Logistische Regression
- XGBoost
"""

from .cfr import (
    CFRTrainer,
    create_simple_cfr_strategy,
    evaluate_cfr_on_game_data,
    load_cfr_model,
    save_cfr_model,
    train_cfr_from_data,
    run_cfr_diagnostic,
    run_cfr_evaluation_pipeline,
    benchmark_cfr_modes,
    benchmark_cfr_constrained,  # neu
)
try:
    from .logistic_regression import (
        evaluate_logistic,
        predict_logistic,
        train_logistic_model,
    )  # type: ignore
except Exception:  # pragma: no cover
    evaluate_logistic = predict_logistic = train_logistic_model = None  # type: ignore

try:
    from .xgboost_model import (
        evaluate_xgboost,
        predict_xgboost,
        train_xgboost_model,
    )  # type: ignore
except Exception:  # pragma: no cover
    evaluate_xgboost = predict_xgboost = train_xgboost_model = None  # type: ignore

# Exportiere die Public API
__all__ = [
    "train_cfr_from_data",
    "evaluate_cfr_on_game_data",
    "save_cfr_model",
    "load_cfr_model",
    "create_simple_cfr_strategy",
    "CFRTrainer",
    "train_logistic_model",
    "predict_logistic",
    "evaluate_logistic",
    "train_xgboost_model",
    "predict_xgboost",
    "evaluate_xgboost",
    "run_cfr_diagnostic",
    "run_cfr_evaluation_pipeline",
    "benchmark_cfr_modes",
    "benchmark_cfr_constrained",
]
