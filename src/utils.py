"""
Dienstprogramme und Hilfsfunktionen für das Poker-Algorithmen-Projekt.

Dieses Modul enthält wiederverwendbare Funktionen für Konfiguration,
Logging, Pfadmanagement und andere grundlegende Dienstprogramme.
"""

import logging
import logging.config
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_name: str) -> Dict[str, Any]:
    """
    Lädt eine YAML-Konfigurationsdatei.

    Args:
        config_name: Name der Konfigurationsdatei (ohne .yaml)

    Returns:
        Dictionary mit Konfigurationsdaten

    Raises:
        ValueError: Wenn die Konfigurationsdatei nicht geladen werden kann
    """
    config_path = os.path.join("configs", f"{config_name}.yaml")
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except Exception as e:
        raise ValueError(
            f"Fehler beim Laden der Konfiguration {config_path}: {e}"
        )


def setup_logging(override_levels: Dict[str, str] = None) -> None:
    """
    Initialisiert das Logging basierend auf der Logging-Konfiguration.
    Erstellt automatisch benötigte Verzeichnisse.

    Verfügbare Log-Levels (von niedrigster bis höchster Priorität):
    - DEBUG: Detaillierte Informationen für Debugging und Entwicklung
    - INFO: Allgemeine Informationen zum Programmablauf
    - WARNING: Hinweise auf potenzielle Probleme, die nicht kritisch sind
    - ERROR: Fehler, die eine Teilfunktion beeinträchtigen
    - CRITICAL/FATAL: Schwerwiegende Fehler, die zum Programmabbruch führen können

    Args:
        override_levels: Optional dictionary mit Log-Level-Überschreibungen
                        z.B. {'console': 'DEBUG', 'file': 'INFO', 'metrics': 'WARNING', 'error_file': 'ERROR'}

    Returns:
        None

    Raises:
        ValueError: Wenn die Logging-Konfiguration nicht geladen werden kann
    """
    try:
        config = load_config("logging_config")

        # Stelle sicher, dass Log-Verzeichnisse existieren
        for handler in config.get("handlers", {}).values():
            if "filename" in handler:
                log_path = Path(handler["filename"])
                log_path.parent.mkdir(parents=True, exist_ok=True)

        # Wende konfigurierte Log-Levels an
        log_levels = config.get("log_levels", {})

        # Überschreibe mit benutzerdefinierten Levels falls angegeben
        if override_levels:
            log_levels.update(override_levels)

        # Validiere Log-Levels
        valid_levels = {
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
            "FATAL",
        }
        temp_logger = logging.getLogger(__name__)
        for handler, level in log_levels.items():
            if level not in valid_levels:
                temp_logger.warning(
                    f"Warnung: Ungültiges Log-Level '{level}' für '{handler}'. "
                    f"Gültige Levels sind: {', '.join(valid_levels)}"
                )
                log_levels[handler] = "INFO"  # Default auf INFO setzen

        # Setze konfigurierte Level für Handler
        for handler_name, level in log_levels.items():
            if handler_name in config["handlers"]:
                config["handlers"][handler_name]["level"] = level

        logging.config.dictConfig(config)

        # Logge die aktiven Log-Levels
        logger = logging.getLogger("poker_ml")
        logger.info(f"Logging initialisiert mit Levels: {log_levels}")

        # Log eine Nachricht auf jedem Level zur Demonstration
        logger.debug(
            "DEBUG-Level aktiviert - Detaillierte Debug-Informationen werden protokolliert"
        )
        logger.info(
            "INFO-Level aktiviert - Allgemeine Informationen werden protokolliert"
        )
        logger.warning(
            "WARNING-Level aktiviert - Warnungen werden protokolliert"
        )
        logger.error("ERROR-Level aktiviert - Fehler werden protokolliert")

    except Exception as e:
        # Erstelle Logger für die Fehlerbehandlung
        temp_logger = logging.getLogger(__name__)
        temp_logger.warning(f"Fehler beim Initialisieren des Loggings: {e}")
        # Basic Logging einrichten für den Notfall
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )


def ensure_directories(config: Dict[str, Any]) -> None:
    """
    Stellt sicher, dass alle benötigten Verzeichnisse existieren.

    Args:
        config: Konfigurationsdictionary mit Pfadinformationen

    Returns:
        None
    """
    paths = config.get("paths", {})
    for category in paths.values():
        if isinstance(category, dict):
            for path in category.values():
                Path(path).mkdir(parents=True, exist_ok=True)
        else:
            Path(category).mkdir(parents=True, exist_ok=True)


def get_data_path(
    config: Dict[str, Any], data_type: str, filename: str
) -> str:
    """
    Erstellt einen vollständigen Dateipfad basierend auf Konfiguration.

    Args:
        config: Konfigurationsdictionary
        data_type: Art der Daten ('raw', 'processed', 'features')
        filename: Name der Datei

    Returns:
        Vollständiger Dateipfad
    """
    base_path = config["paths"]["data"][data_type]
    return os.path.join(base_path, filename)


def get_experiment_path(
    config: Dict[str, Any], exp_type: str, filename: str
) -> str:
    """
    Erstellt einen vollständigen Dateipfad für Experimentdaten.

    Args:
        config: Konfigurationsdictionary
        exp_type: Art der Experimentdaten ('logs', 'metrics', 'models')
        filename: Name der Datei

    Returns:
        Vollständiger Dateipfad
    """
    base_path = config["paths"]["experiments"][exp_type]
    return os.path.join(base_path, filename)


def log_metrics(
    metrics: Dict[str, float], model_name: str, phase: str = "evaluation"
) -> None:
    """
    Loggt Metriken in die Metrik-Datei.

    Args:
        metrics: Dictionary mit Metrikwerten
        model_name: Name des Modells
        phase: Trainingsphase ("training", "evaluation", "validation")

    Returns:
        None
    """
    logger = logging.getLogger("metrics")
    logger.info(f"Model: {model_name}, Phase: {phase}")
    for metric, value in metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
