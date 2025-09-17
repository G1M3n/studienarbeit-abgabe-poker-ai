import numpy as np
from src.utils.feature_sync import synchronize_features

def test_synchronize_features_add_missing():
    X = np.random.randn(5, 2)
    test_names = ['a', 'b']
    train_names = ['a', 'b', 'c']
    X_sync, names = synchronize_features(X, test_names, train_names)
    assert X_sync.shape[1] == 3
    assert names == train_names


def test_synchronize_features_drop_extra():
    X = np.random.randn(4, 4)
    test_names = ['a', 'b', 'c', 'd']
    train_names = ['a', 'c']
    X_sync, names = synchronize_features(X, test_names, train_names)
    assert X_sync.shape[1] == 2
    assert names == train_names


def test_synchronize_features_duplicate_handling():
    X = np.random.randn(3, 3)
    test_names = ['a', 'a', 'b']  # Duplicate
    train_names = ['a', 'b', 'a']  # Duplicate ordering
    X_sync, names = synchronize_features(X, test_names, train_names)
    assert X_sync.shape[1] == 3
    assert names == train_names


def test_synchronize_features_strict_mode_error():
    X = np.random.randn(2, 2)
    test_names = ['a', 'b']
    train_names = ['a', 'b', 'c']
    try:
        synchronize_features(X, test_names, train_names, strict_mode=True)
    except ValueError:
        # Strict Mode bei fehlendem Feature wirft Fehler
        return
    # Falls kein Fehler: fail
    assert False, "strict_mode sollte Fehler werfen bei fehlenden Features"
