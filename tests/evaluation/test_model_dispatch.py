import numpy as np
import pytest

from src.evaluation.model_dispatch import evaluate_model


class DummyClassifier:
    def __init__(self):
        self.called = False
    def predict(self, X):
        self.called = True
        return np.array([0] * len(X))

class DummyRegressor:
    def __init__(self):
        self.called = False
    def predict(self, X):
        self.called = True
        return np.zeros(len(X))


def test_evaluate_model_classification_basic():
    model = DummyClassifier()
    X = np.random.randn(10, 5)
    y = np.random.randint(0, 2, size=10)
    res = evaluate_model(model, None, X, y, metrics=['accuracy'], model_name='dummy_clf')
    assert 'accuracy' in res
    assert model.called


def test_evaluate_model_regression_basic():
    model = DummyRegressor()
    X = np.random.randn(12, 4)
    # Regression Ziel erzeugen
    y = np.random.randn(12)
    res = evaluate_model(model, None, X, y, metrics=['mse'], model_name='dummy_reg')
    assert 'mse' in res
    assert model.called


def test_evaluate_model_with_feature_alignment():
    model = DummyClassifier()
    X = np.random.randn(8, 3)
    y = np.random.randint(0, 2, size=8)
    model_feature_names = ['f1','f2','f3']
    provided_names = ['f2','f1','f3']  # absichtlich vertauscht
    res = evaluate_model(model, None, X, y, metrics=['accuracy'], model_name='aligned',
                         model_feature_names=model_feature_names, provided_feature_names=provided_names)
    assert 'accuracy' in res


def test_evaluate_model_leakage_enforced():
    """Bei Leakage-Verstoß liefert evaluate_model ein Ergebnis mit 'error'-Key (keine Exception)."""
    model = DummyClassifier()
    X = np.random.randn(6, 2)
    y = np.random.randint(0, 2, size=6)
    model_feature_names = ['is_raise', 'f2']
    res = evaluate_model(model, None, X, y, metrics=['accuracy'], model_name='leak',
                         model_feature_names=model_feature_names, provided_feature_names=model_feature_names,
                         leak_policy='strict', leak_columns={'is_raise'})
    assert 'error' in res and 'Leakage' in res['error']


def test_evaluate_model_leakage_off():
    model = DummyClassifier()
    X = np.random.randn(6, 2)
    y = np.random.randint(0, 2, size=6)
    model_feature_names = ['is_raise', 'f2']
    res = evaluate_model(model, None, X, y, metrics=['accuracy'], model_name='leak_off',
                         model_feature_names=model_feature_names, provided_feature_names=model_feature_names,
                         leak_policy='off', leak_columns={'is_raise'})
    assert 'accuracy' in res
