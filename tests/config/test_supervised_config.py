import pytest

from src.config_supervised import (
    build_supervised_context,
    sample_player_styles,
    has_new_supervised_schema,
)


def test_supervised_schema_present():
    ctx = build_supervised_context()
    assert has_new_supervised_schema(ctx['raw_config'])
    assert len(ctx['datasets']) >= 1
    assert 'advanced_v1' in ctx['feature_sets']


def test_feature_set_inheritance():
    ctx = build_supervised_context()
    base = ctx['feature_sets']['base_v1']
    adv = ctx['feature_sets']['advanced_v1']
    # advanced erbt base features (minus drop) plus extras
    assert 'pot_size' in base.features
    assert 'equity_vs_random' in adv.features
    assert 'previous_aggression' not in adv.features  # gedroppt
    # Encoding Override
    assert 'equity_bucket' in adv.encodings


def test_player_style_sampling_count():
    from src.config_supervised import load_poker_supervised_config
    raw = load_poker_supervised_config()
    samples = sample_player_styles(raw, n_players=6)
    assert len(samples) == 6
    # Mindestens ein Parameter vorhanden
    assert len(samples[0].parameters) > 0


def test_dataset_mapping_games_players():
    ctx = build_supervised_context()
    # Wähle ein Dataset und prüfe Basis-Felder
    ds = ctx['datasets'][0]
    assert ds.games > 0
    assert ds.players > 0
    assert isinstance(ds.rounds, list)

