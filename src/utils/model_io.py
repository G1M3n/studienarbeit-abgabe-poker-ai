"""Zentrale Hilfsfunktionen für Modell-Lade- und Discovery-Operationen.

Konsolidiert vorher mehrfach duplizierte Funktionen (get_latest_model, load_model)
aus diversen Tool-Skripten (xgboost_eval, xgboost_retrain, xgboost_visualize,
xgboost_features_debug, model_evaluation, test_feature_sync, usw.).

Ziele:
- Einheitliche Pfadauflösung
- Robuste Fehler- und Metadaten-Logs
- Optionale Validierung / leichte Erweiterbarkeit (z.B. Signaturen prüfen)

Funktionen:
- get_latest_model(model_type='xgboost', models_dir='experiments/models') -> Optional[str]
- list_models(model_type='xgboost', models_dir=...) -> List[str]
- load_model(path) -> Optional[dict]

Usage Beispiel:
    from src.utils.model_io import get_latest_model, load_model
    model_path = get_latest_model('xgboost')
    model_dict = load_model(model_path)

Hinweis: Bewusst leichtgewichtig gehalten um keine Trainingsabhängigkeiten
zu importieren.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import List, Optional
import traceback

logger = logging.getLogger(__name__)


def _resolve_models_dir(models_dir: str | os.PathLike) -> Path:
    """Ermittelt den absoluten Pfad zum Modellverzeichnis.

    Versucht relative Pfade gegen das Projektwurzelverzeichnis (Eltern von src/)
    aufzulösen. Fällt zurück auf aktuellen Arbeitsordner falls nötig.
    """
    p = Path(models_dir)
    if p.is_absolute():
        return p
    # Projektwurzel heuristisch: dieses File liegt unter src/utils/
    root = Path(__file__).resolve().parents[2]  # .../poker-algorithms
    candidate = root / p
    return candidate


def list_models(model_type: str = "xgboost", models_dir: str = "experiments/models") -> List[str]:
    """Listet alle Modelle eines Typs (Dateinamen) sortiert nach Erstellungszeit.

    Returns leere Liste falls Verzeichnis oder keine Dateien vorhanden.
    """
    models_path = _resolve_models_dir(models_dir)
    if not models_path.exists():
        logger.warning("Modellverzeichnis fehlt: %s", models_path)
        return []
    model_files = [f for f in models_path.iterdir() if f.is_file() and f.name.startswith(model_type) and f.suffix == ".pkl"]
    model_files.sort(key=lambda f: f.stat().st_ctime)
    return [str(f) for f in model_files]


def get_latest_model(model_type: str = "xgboost", models_dir: str = "experiments/models") -> Optional[str]:
    """Gibt den Pfad zum neuesten Modell (nach ctime) zurück oder None.
    """
    files = list_models(model_type=model_type, models_dir=models_dir)
    if not files:
        logger.error("Keine %s Modelle gefunden (Verzeichnis: %s)", model_type, models_dir)
        return None
    latest = files[-1]
    logger.info("Neuestes %s Modell: %s", model_type, os.path.basename(latest))
    return latest


def load_model(model_path: str | os.PathLike) -> Optional[dict]:
    """Lädt ein Pickle-Modell-Dictionary.

    Erwartete Keys (optional):
      - 'model': Schätzermodell (z.B. XGBoost / sklearn)
      - 'feature_names': Liste der Feature-Namen
      - weitere Metadaten
    """
    if model_path is None:
        logger.error("load_model aufgerufen mit None")
        return None
    path = Path(model_path)
    if not path.exists():
        logger.error("Modellpfad existiert nicht: %s", model_path)
        return None
    try:
        with open(path, "rb") as f:
            model_dict = pickle.load(f)
        logger.info("Modell geladen: %s", path.name)
        if isinstance(model_dict, dict):
            if 'feature_names' in model_dict:
                fnames = model_dict['feature_names']
                try:
                    length = len(fnames)  # robust gegen nicht-list
                except Exception:  # pragma: no cover - defensive
                    length = 'n/a'
                logger.info("Feature-Namen vorhanden: %s", length)
            model_obj = model_dict.get('model')
            if model_obj is not None:
                n_features = getattr(model_obj, 'n_features_in_', None)
                if n_features is not None:
                    logger.info("Estimator erwartet %d Features", n_features)
        else:
            logger.warning("Geladenes Objekt ist kein dict (%s)", type(model_dict))
        return model_dict
    except Exception as e:  # pragma: no cover - Fehlerpfad
        logger.error("Fehler beim Laden des Modells: %s", e)
        logger.debug(traceback.format_exc())
        return None


__all__ = [
    'get_latest_model',
    'load_model',
    'list_models'
]
