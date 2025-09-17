"""Supervised Training Konfigurations-Parser.

Funktionen zum Auflösen der neuen Sektionen in `poker_config.yaml`:
- feature_sets (Vererbung, Overrides)
- player_styles (Sampling von Stilparametern)
- supervised_training_datasets (Ausgabe vereinheitlichter Spezifikationen)
- training (Mapping welche Datasets für welche Modelle aktiv sind)

Bietet sanften Fallback auf deprecated `sessions` und `strategy` falls neue Sektionen fehlen.

Dieses Modul kapselt Logik, damit andere Teile (Simulation / Training) nicht direkt YAML-Struktur kennen müssen.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import random
import math

try:
    from .utils import load_config
except ImportError:  # Skriptausführung vom Projektwurzelverzeichnis
    from src.utils import load_config  # type: ignore

@dataclass
class FeatureSetSpec:
    name: str
    features: List[str]
    encodings: Dict[str, str]
    numeric_scale: str

@dataclass
class PlayerStyleSample:
    parameters: Dict[str, float]

@dataclass
class DatasetSpec:
    name: str
    target: str
    games: int
    players: int
    rounds: List[str]
    feature_set: FeatureSetSpec
    balance: Dict[str, Any]
    split: Dict[str, Any]
    description: Optional[str] = None

@dataclass
class TrainingPlan:
    logistic_regression: Dict[str, Any]
    xgboost: Dict[str, Any]

# ----------------------- Feature Set Auflösung -----------------------

def _resolve_feature_sets(cfg: Dict[str, Any]) -> Dict[str, FeatureSetSpec]:
    raw_sets = cfg.get("feature_sets", {})
    resolved: Dict[str, FeatureSetSpec] = {}

    # Mehrfache Passes bis keine Änderungen mehr (einfache Vererbung)
    changed = True
    safety = 0
    while changed and safety < 20:
        changed = False
        safety += 1
        for name, spec in raw_sets.items():
            if name in resolved:
                continue
            inherit = spec.get("inherit")
            if inherit and inherit not in resolved:
                continue  # warten bis Parent verfügbar
            base_features: List[str] = []
            base_enc: Dict[str, str] = {}
            base_scale = spec.get("numeric_scale")
            if inherit:
                parent = resolved[inherit]
                base_features = list(parent.features)
                base_enc = dict(parent.encodings)
                base_scale = parent.numeric_scale
            include = spec.get("include", [])
            include_extra = spec.get("include_extra", [])
            drop = set(spec.get("drop", []))
            features = [f for f in base_features if f not in drop]
            for f in include:
                if f not in features:
                    features.append(f)
            for f in include_extra:
                if f not in features:
                    features.append(f)
            enc = base_enc
            for k, v in spec.get("encode", {}).items():
                enc[k] = v
            for k, v in spec.get("encode_overrides", {}).items():
                enc[k] = v
            scale = spec.get("numeric_scale", base_scale or "standard")
            resolved[name] = FeatureSetSpec(name=name, features=features, encodings=enc, numeric_scale=scale)
            changed = True
    return resolved

# ----------------------- Player Styles Sampling -----------------------

def _sample_distribution(p: Dict[str, Any]) -> float:
    dist = p.get("distribution", "uniform")
    if dist == "uniform":
        val = random.uniform(p.get("min", 0.0), p.get("max", 1.0))
    elif dist == "normal":
        mean = p.get("mean", 0.0)
        std = p.get("std", 1.0)
        val = random.gauss(mean, std)
    elif dist == "beta":
        import numpy as np  # lokal
        a = p.get("alpha", 2)
        b = p.get("beta", 2)
        val = float(np.random.beta(a, b))
    else:
        raise ValueError(f"Unbekannte Verteilung: {dist}")
    clamp = p.get("clamp")
    if clamp:
        lo, hi = clamp
        val = max(lo, min(hi, val))
    return val

def sample_player_styles(cfg: Dict[str, Any], n_players: int) -> List[PlayerStyleSample]:
    styles_cfg = cfg.get("player_styles", {})
    params = styles_cfg.get("parameters", {})
    base_samples: List[PlayerStyleSample] = []
    for _ in range(n_players):
        sample = {name: _sample_distribution(spec) for name, spec in params.items()}
        base_samples.append(PlayerStyleSample(parameters=sample))
    jitter_sigma = styles_cfg.get("sampling", {}).get("per_hand_jitter_sigma", 0.0)
    if jitter_sigma:
        # Jitter wird außerhalb (pro Hand) erneut angewandt; hier nur Baseline.
        pass
    return base_samples

# ----------------------- Datasets -----------------------

def build_dataset_specs(cfg: Dict[str, Any]) -> List[DatasetSpec]:
    feature_sets = _resolve_feature_sets(cfg)
    ds_list = []
    for ds in cfg.get("supervised_training_datasets", []):
        fs_name = ds.get("feature_set")
        if fs_name not in feature_sets:
            raise ValueError(f"Feature-Set '{fs_name}' nicht auflösbar")
        spec = DatasetSpec(
            name=ds["name"],
            target=ds["target"],
            games=int(ds.get("games", cfg.get("game_settings", {}).get("num_games", 1000))),
            players=int(ds.get("players", cfg.get("game_settings", {}).get("player_count", 6))),
            rounds=ds.get("generate_rounds", []),
            feature_set=feature_sets[fs_name],
            balance=ds.get("balance", {"method": "none"}),
            split=ds.get("split", {"test_size": 0.2, "random_state": 42}),
            description=ds.get("description"),
        )
        ds_list.append(spec)
    return ds_list

# ----------------------- Training Plan -----------------------

def build_training_plan(cfg: Dict[str, Any]) -> TrainingPlan:
    t = cfg.get("training", {})
    return TrainingPlan(
        logistic_regression=t.get("logistic_regression", {}),
        xgboost=t.get("xgboost", {}),
    )

# ----------------------- Deprecated Fallback -----------------------

def has_new_supervised_schema(cfg: Dict[str, Any]) -> bool:
    return any(k in cfg for k in ("player_styles", "supervised_training_datasets", "feature_sets", "training"))

# ----------------------- Public API -----------------------

def load_poker_supervised_config() -> Dict[str, Any]:
    cfg = load_config("poker_config")
    return cfg

def build_supervised_context() -> Dict[str, Any]:
    cfg = load_poker_supervised_config()
    feature_sets = _resolve_feature_sets(cfg)
    datasets = build_dataset_specs(cfg)
    training_plan = build_training_plan(cfg)
    return {
        "raw_config": cfg,
        "feature_sets": feature_sets,
        "datasets": datasets,
        "training_plan": training_plan,
    }

__all__ = [
    "FeatureSetSpec",
    "PlayerStyleSample",
    "DatasetSpec",
    "TrainingPlan",
    "sample_player_styles",
    "build_dataset_specs",
    "build_training_plan",
    "build_supervised_context",
    "has_new_supervised_schema",
]
