"""
Metrik-Logger für die Poker ML Pipeline.
Dieses Modul stellt Funktionen bereit, um Modell-Metriken zu protokollieren
und unterstützt alle Log-Levels (DEBUG, INFO, WARNING, ERROR, CRITICAL).

Log-Level-Verwendung:
- DEBUG: Detaillierte Debugging-Informationen (Hyperparameter, Details zu jedem Trainingsschritt)
- INFO: Allgemeine Informationen zu Metriken und Trainingsereignissen (Standard)
- WARNING: Ungewöhnliche aber nicht fehlerhafte Metriken (z.B. ungewöhnlich hoher Loss)
- ERROR: Fehler während des Trainings oder der Evaluation
- CRITICAL: Schwerwiegende Fehler, die zum Abbruch führen könnten
"""

import json
import logging
import traceback
from datetime import datetime
from typing import Any, Dict, Optional, Union

# Metrik-Logger konfigurieren
metrics_logger = logging.getLogger("metrics")


def log_model_metrics(
    model_name: str,
    metrics: Dict[str, Any],
    dataset_info: Optional[Dict[str, Any]] = None,
    tags: Optional[Dict[str, Any]] = None,
    level: str = "INFO",
) -> None:
    """
    Protokolliert Modell-Metriken in die metrics.log Datei.

    Args:
        model_name: Name des Modells
        metrics: Dictionary mit Metrikwerten
        dataset_info: Zusätzliche Informationen zum Dataset
        tags: Optionale Tags/Kategorien für die Metriken
        level: Log-Level ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

    Returns:
        None
    """
    if dataset_info is None:
        dataset_info = {}

    if tags is None:
        tags = {}

    # Zusammenstellung des Log-Eintrags
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "model": model_name,
        "metrics": metrics,
        "dataset": dataset_info,
        "tags": tags,
        "level": level,
    }

    # Als JSON mit entsprechendem Log-Level protokollieren
    _log_with_level(json.dumps(log_entry), level)


def log_training_event(
    event_name: str, details: Dict[str, Any], level: str = "INFO"
) -> None:
    """
    Protokolliert ein Trainingsereignis.

    Args:
        event_name: Name des Ereignisses
        details: Details zum Ereignis
        level: Log-Level ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

    Returns:
        None
    """
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "event": event_name,
        "details": details,
        "level": level,
    }

    _log_with_level(json.dumps(log_entry), level)


def log_error(
    error_name: str,
    details: Dict[str, Any],
    exception: Optional[Exception] = None,
    level: str = "ERROR",
) -> None:
    """
    Protokolliert einen Fehler.

    Args:
        error_name: Name des Fehlers
        details: Details zum Fehler
        exception: Optionale Exception-Instanz
        level: Log-Level ("WARNING", "ERROR", "CRITICAL")

    Returns:
        None
    """
    if exception:
        details["exception"] = str(exception)
        details["traceback"] = traceback.format_exc()

    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "error": error_name,
        "details": details,
        "level": level,
    }

    # Fehler sollten mindestens als ERROR geloggt werden
    if level.upper() not in ["WARNING", "ERROR", "CRITICAL"]:
        level = "ERROR"

    _log_with_level(json.dumps(log_entry), level)


def log_debug_metrics(
    model_name: str,
    phase: str,
    iteration: Union[int, str],
    metrics: Dict[str, Any],
) -> None:
    """
    Protokolliert detaillierte Debug-Informationen für ein Modell.

    Args:
        model_name: Name des Modells
        phase: Trainingsphase (z.B. 'train', 'validation')
        iteration: Iteration oder Epoch
        metrics: Detaillierte Metriken

    Returns:
        None
    """
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "model": model_name,
        "phase": phase,
        "iteration": iteration,
        "metrics": metrics,
    }

    metrics_logger.debug(json.dumps(log_entry))


def log_critical_issue(
    issue_name: str,
    details: Dict[str, Any],
    exception: Optional[Exception] = None,
) -> None:
    """
    Protokolliert ein kritisches Problem, das zum Programmabbruch führen könnte.

    Args:
        issue_name: Name des Problems
        details: Details zum Problem
        exception: Optionale Exception-Instanz

    Returns:
        None
    """
    log_error(issue_name, details, exception, level="CRITICAL")


def _log_with_level(message: str, level: str) -> None:
    """
    Hilfsfunktion zum Protokollieren mit dem angegebenen Level.

    Args:
        message: Zu protokollierende Nachricht
        level: Log-Level

    Returns:
        None
    """
    level = level.upper()

    if level == "DEBUG":
        metrics_logger.debug(message)
    elif level == "INFO":
        metrics_logger.info(message)
    elif level == "WARNING":
        metrics_logger.warning(message)
    elif level == "ERROR":
        metrics_logger.error(message)
    elif level in ["CRITICAL", "FATAL"]:
        metrics_logger.critical(message)
    else:
        # Default ist INFO
        metrics_logger.info(message)
