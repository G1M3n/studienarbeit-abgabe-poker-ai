import numpy as np
import pandas as pd
from src.evaluation.policy import evaluate_policy_vs_data, compare_models_with_policies

class SimplePolicyModel:
    def __init__(self):
        self.called = False
    def predict(self, X):
        self.called = True
        return np.array([0] * len(X))


def test_evaluate_policy_vs_data_strategy_dict():
    policy = {'any': 'call'}  # aktuell placeholder -> sollte 'call' zurückgeben
    df = pd.DataFrame({
        'f1': [0.1, 0.2, 0.3],
        'f2': [1, 2, 3],
        'action': ['call', 'call', 'call']
    })
    res = evaluate_policy_vs_data(policy, df, ['f1','f2'], action_col='action')
    assert 'accuracy' in res
    assert res['policy_type'] == 'strategy_dict'


def test_evaluate_policy_vs_data_model_like():
    model = SimplePolicyModel()
    df = pd.DataFrame({
        'f1': [0.1, 0.2, 0.3],
        'f2': [1, 2, 3],
        'action': [0, 1, 0]
    })
    res = evaluate_policy_vs_data(model, df, ['f1','f2'], action_col='action')
    assert 'accuracy' in res
    assert res['policy_type'] == 'model_like'
    assert model.called


def test_compare_models_with_policies():
    model = SimplePolicyModel()
    strategies = {'strat': {'any': 'call'}}
    df = pd.DataFrame({
        'f1': [0.1, 0.2, 0.3],
        'f2': [1, 2, 3],
        'action': [0, 0, 0]
    })
    models = {'m1': model}
    comparison = compare_models_with_policies(models, strategies, df, ['f1','f2'], action_col='action')
    assert 'm1' in comparison.index
    assert 'strat' in comparison.index
