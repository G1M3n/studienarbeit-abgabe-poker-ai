"""
Utility-Module für das Poker-ML-Projekt.
"""

# Import der feature_sync Funktionalität
from .feature_sync import synchronize_features

# Direkte Definition der benötigten Funktionen
import os
import logging
import logging.config
from pathlib import Path
from typing import Any, Dict
import yaml

def load_config(config_name: str) -> Dict[str, Any]:
    """Lädt eine YAML-Konfigurationsdatei."""
    config_path = os.path.join("configs", f"{config_name}.yaml")
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except Exception as e:
        raise ValueError(f"Fehler beim Laden der Konfiguration {config_path}: {e}")

def setup_logging(override_levels: Dict[str, str] = None) -> None:
    """Initialisiert das Logging basierend auf der Logging-Konfiguration."""
    try:
        config = load_config("logging_config")
        
        # Log-Verzeichnisse erstellen
        for handler_name, handler_config in config.get("handlers", {}).items():
            if "filename" in handler_config:
                log_file = handler_config["filename"]
                os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        logging.config.dictConfig(config)
        
        # Override levels if provided
        if override_levels:
            for logger_name, level in override_levels.items():
                logger = logging.getLogger(logger_name)
                logger.setLevel(getattr(logging, level.upper()))
                
    except Exception as e:
        logging.basicConfig(level=logging.INFO)
        logging.warning(f"Konnte Logging-Konfiguration nicht laden: {e}")

def ensure_directories(config: Dict[str, Any]) -> None:
    """Stellt sicher, dass alle benötigten Verzeichnisse existieren."""
    directories = [
        "data/raw",
        "data/processed", 
        "data/features",
        "experiments/logs",
        "experiments/models",
        "experiments/visualizations",
        "experiments/metrics"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        
def get_data_path(config_or_filename, subfolder_or_filename=None, filename=None) -> str:
    """Gibt den vollständigen Pfad zu einer Datendatei zurück.
    
    Unterstützt sowohl:
    - get_data_path(filename, subfolder) - Original-Signatur
    - get_data_path(config, subfolder, filename) - Neue Signatur aus main.py
    """
    if filename is not None:
        # Neues Format: get_data_path(config, subfolder, filename)
        return os.path.join("data", subfolder_or_filename, filename)
    elif subfolder_or_filename is not None:
        # Original Format: get_data_path(filename, subfolder)
        return os.path.join("data", subfolder_or_filename, config_or_filename)
    else:
        # Nur filename, default subfolder
        return os.path.join("data", "processed", config_or_filename)

def validate_data_path(filepath: str) -> bool:
    """Validiert, ob ein Datenpfad existiert."""
    return os.path.exists(filepath)

def setup_directories() -> None:
    """Erstellt alle notwendigen Projektverzeichnisse."""
    ensure_directories({})

def get_experiment_path(filename: str) -> str:
    """Gibt den vollständigen Pfad zu einer Experiment-Datei zurück."""
    return os.path.join("experiments", filename)

__all__ = [
    'synchronize_features',
    'load_config',
    'setup_logging', 
    'ensure_directories',
    'get_data_path',
    'get_experiment_path',
    'validate_data_path',
    'setup_directories'
]
