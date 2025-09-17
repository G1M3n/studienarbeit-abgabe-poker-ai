"""Hilfsfunktionen für erweitertes CFR Trainings-Logging.

Dieses Modul kapselt leichtgewichtige Utilities um während des CFR Trainings
per Iteration (oder Intervall) Metriken in eine JSONL Datei zu schreiben.

Getrennt vom Kerntrainer gehalten, damit die Hauptdatei cfr.py nicht weiter
anwächst. Kann optional importiert werden. Alle Funktionen sind fail-safe.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, Any, Optional

@dataclass
class CFRIterationLog:
    iteration: int
    timestamp: str
    avg_positive_regret: float
    max_strategy_delta: float
    info_sets: int
    total_nodes: int
    nodes_per_iteration: float
    exploration: float
    memo_hit_rate: float
    prune_rate: float
    forced_terminal_rate: float

    @staticmethod
    def from_metrics(iteration: int, metrics: Dict[str, Any]) -> 'CFRIterationLog':
        return CFRIterationLog(
            iteration=iteration,
            timestamp=datetime.utcnow().isoformat(),
            avg_positive_regret=float(metrics.get('avg_positive_regret', 0.0)),
            max_strategy_delta=float(metrics.get('max_strategy_delta', 0.0)),
            info_sets=int(metrics.get('info_sets', 0)),
            total_nodes=int(metrics.get('total_nodes_processed', 0)),
            nodes_per_iteration=float(metrics.get('nodes_per_iteration', 0.0)),
            exploration=float(metrics.get('exploration', 0.0)),
            memo_hit_rate=float(metrics.get('memo_hit_rate', 0.0)),
            prune_rate=float(metrics.get('prune_rate', 0.0)),
            forced_terminal_rate=float(metrics.get('forced_terminal_rate', 0.0)),
        )


class CFRJSONLLogger:
    """Schreibt pro Iteration strukturierte Logs in eine JSONL Datei."""
    def __init__(self, log_dir: str, filename: str = "cfr_iteration_metrics.jsonl"):
        self.log_dir = log_dir
        self.filepath = os.path.join(log_dir, filename)
        try:
            os.makedirs(log_dir, exist_ok=True)
        except Exception:
            pass
        self._header_written = os.path.exists(self.filepath)

    def append(self, log: CFRIterationLog) -> None:
        try:
            with open(self.filepath, 'a', encoding='utf-8') as f:
                f.write(json.dumps(asdict(log), ensure_ascii=False) + "\n")
        except Exception:
            pass

    def append_from_metrics(self, iteration: int, metrics: Dict[str, Any]) -> None:
        try:
            self.append(CFRIterationLog.from_metrics(iteration, metrics))
        except Exception:
            pass

def get_default_logger(diagnostics_dir: str) -> Optional[CFRJSONLLogger]:
    try:
        return CFRJSONLLogger(diagnostics_dir)
    except Exception:
        return None
