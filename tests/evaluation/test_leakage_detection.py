import pandas as pd
from src.evaluation.leakage import detect_and_log_leaks, prepare_evaluation_data


def test_detect_and_log_leaks_basic():
    df = pd.DataFrame({
        'hand_strength': [0.2, 0.8, 0.5],
        'is_raise': [0, 1, 0],
        'action': [0, 1, 0]
    })
    leaks = detect_and_log_leaks(df, 'action', policy='strict')
    # 'is_raise' sollte als Leak erkannt werden, 'hand_strength' whitelisted
    assert 'is_raise' in leaks
    assert 'hand_strength' not in leaks


def test_prepare_evaluation_data_filters():
    df = pd.DataFrame({
        'f1': [1,2,3],
        'is_call': [0,1,0],
        'action': [0,1,0]
    })
    feature_cols = ['f1', 'is_call']
    _, cleaned, leaks = prepare_evaluation_data(df, feature_cols, 'action', leak_policy='strict')
    assert 'is_call' in leaks
    assert 'is_call' not in cleaned
    assert 'f1' in cleaned


def test_prepare_evaluation_data_policy_off():
    df = pd.DataFrame({
        'f1': [1,2,3],
        'is_call': [0,1,0],
        'action': [0,1,0]
    })
    feature_cols = ['f1', 'is_call']
    _, cleaned, leaks = prepare_evaluation_data(df, feature_cols, 'action', leak_policy='off')
    # Keine Erkennung
    assert len(leaks) == 0
    assert 'is_call' in cleaned
