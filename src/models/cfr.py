"""
Implementierung von Counterfactual Regret Minimization (CFR) für Poker.

Dieses Modul enthält Klassen und Funktionen für das Training von CFR-Agenten
zur Entscheidungsfindung in Pokerspielen. Es umfasst die Darstellung von Spielzuständen,
den CFR-Trainingsalgorithmus, einen einfachen Agenten und Hilfsfunktionen.

Das Modul implementiert:
- GameState: Repräsentation eines Poker-Spielzustands
- CFRTrainer: Algorithmus für Counterfactual Regret Minimization
- SimplifiedCFRAgent: Agent für die Entscheidungsfindung
- HandEvaluator: Vereinfachte Bewertung von Pokerhänden
- Hilfsfunktionen für Training, Evaluation und Persistenz

Typische Verwendung:
```python
# Trainieren eines CFR-Modells
game_state = create_sample_game_state()
trainer = CFRTrainer()
result = trainer.train_cfr(game_state, num_iterations=1000)

# Speichern und Laden
save_cfr_model(result)
model = load_cfr_model("cfr_model_20250802_142643.pkl")

# Verwenden eines Agenten
agent = SimplifiedCFRAgent(model['average_strategy'])
action = agent.get_action(game_state)
```
"""

# Standardbibliothek-Imports
import logging
import os
import pickle
import random
import sys
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple, Union, Callable

# Drittanbieter-Imports
import numpy as np
import pandas as pd

# Logger für dieses Modul konfigurieren
logger = logging.getLogger(__name__)


@dataclass
class GameState:
    """
    Repräsentiert einen Poker-Spielzustand für CFR.

    Diese Klasse kapselt alle für das CFR-Training relevanten Informationen eines Pokerspiels
    wie Spielerkarten, Gemeinschaftskarten, Einsätze und Aktionshistorie.

    Attributes:
        player_cards (List[Tuple[str, str]]): Liste von Tupeln mit Lochkarten jedes Spielers
        community_cards (List[str]): Liste von Gemeinschaftskarten
        pot (float): Aktueller Pot-Wert
        bets (List[float]): Liste mit aktuellen Einsätzen pro Spieler
        active_players (List[bool]): Liste mit Boolean-Werten, ob Spieler noch aktiv sind
        current_player (int): Index des aktuellen Spielers
        round_name (str): Runde ('preflop', 'flop', 'turn', 'river', 'showdown')
        action_history (List[str]): Historie der bisherigen Aktionen
        n_players (int): Anzahl der Spieler (wird automatisch berechnet)
        info_set (str): Information Set String (wird automatisch generiert)
    """

    player_cards: List[Tuple[str, str]]
    community_cards: List[str]
    pot: float
    bets: List[float]
    active_players: List[bool]
    current_player: int
    round_name: str
    action_history: List[str]

    def __post_init__(self) -> None:
        """
        Initialisiert abgeleitete Attribute nach Objekterstellung.

        Berechnet die Anzahl der Spieler und generiert das Information-Set.
        """
        self.n_players: int = len(self.player_cards)
        self.info_set: str = self._get_info_set()

    def _get_info_set(self) -> str:
        """
        Erstellt einen Information-Set-String für den aktuellen Spieler.

        Der Information-Set umfasst die für den Spieler sichtbaren Informationen:
        eigene Karten, Gemeinschaftskarten, aktuelle Runde und Aktionshistorie.

        Returns:
            str: Information-Set als String im Format 'cards|community|round|history'

        Raises:
            IndexError: Wird abgefangen, wenn auf ungültige Spieler zugegriffen wird
            TypeError: Wird abgefangen, wenn Karten nicht korrekt typisiert sind
        """
        try:
            # Hole Cards des aktuellen Spielers als String


            if (
                0 <= self.current_player < len(self.player_cards)
                and len(self.player_cards[self.current_player]) == 2
            ):
                player_cards_str = (
                    f"{self.player_cards[self.current_player][0]}"
                    f"{self.player_cards[self.current_player][1]}"
                )
            else:
                player_cards_str = "unknown"

            # Gemeinschaftskarten als String
            community_str = "".join(self.community_cards)

            # Aktionshistorie (begrenzt auf die letzten 10 Aktionen)
            history_str = "".join(self.action_history[-10:])

            # Information-Set zusammenbauen
            return f"{player_cards_str}|{community_str}|{self.round_name}|{history_str}"
        except (IndexError, TypeError) as e:
            # Fallback bei Problemen mit den Karten
            logger.warning(f"Fehler beim Erstellen des Info-Sets: {e}")
            return f"unknown|{self.round_name}|{len(self.action_history)}"

    def get_legal_actions(self) -> List[str]:
        """
        Ermittelt die erlaubten Aktionen für den aktuellen Spieler.

        Die erlaubten Aktionen hängen von der Spielsituation ab:
        - 'check': Wenn kein Einsatz zu callen ist
        - 'call': Wenn ein Einsatz zu callen ist
        - 'fold': Immer möglich
        - 'raise': Immer möglich

        Returns:
            List[str]: Liste mit erlaubten Aktionen ('check', 'call', 'fold', 'raise')
        """
        actions: List[str] = []

        # Prüfen ob Spieler checken kann (kein Einsatz zu callen)
        try:
            current_bet = max(self.bets) if self.bets else 0.0
            player_bet = (
                self.bets[self.current_player]
                if 0 <= self.current_player < len(self.bets)
                else 0.0
            )
            to_call = current_bet - player_bet

            if to_call <= 0.0:  # Kleine Toleranz für Rundungsfehler
                actions.append("check")
            else:
                actions.append("call")
        except (IndexError, ValueError):
            # Fallback bei Problemen mit den Einsätzen
            logger.debug(
                "Probleme bei der Bestimmung der Check/Call-Aktionen, füge beide hinzu"
            )
            actions.extend(["check", "call"])

        # Fold und Raise sind immer möglich
        actions.append("fold")
        actions.append("raise")

        return actions

    def is_terminal(self) -> bool:
        """
        Prüft, ob der Spielzustand terminal ist (Spielende).

        Ein Spielzustand ist terminal, wenn:
        1. Nur noch ein Spieler aktiv ist (alle anderen haben gefoldet)
        2. Die Runde 'showdown' erreicht wurde

        Returns:
            bool: True wenn das Spiel beendet ist, sonst False
        """
        active_count = sum(self.active_players)
        return active_count <= 1 or self.round_name == "showdown"

    def get_payoffs(self) -> List[float]:
        """
        Berechnet Auszahlungen für alle Spieler im terminalen Zustand.

        Für nicht-terminale Zustände werden Nullwerte zurückgegeben.
        Bei terminalen Zuständen:
        1. Wenn nur ein Spieler übrig ist, erhält dieser den Pot
        2. Bei mehreren Spielern wird der Showdown ausgewertet

        Returns:
            List[float]: Liste mit Auszahlungen für jeden Spieler
        """
        # Nicht-terminale Zustände haben keine Auszahlungen
        if not self.is_terminal():
            return [0.0] * self.n_players

        active_count = sum(self.active_players)
        if active_count == 1:
            # Nur ein Spieler übrig - dieser gewinnt den Pot
            try:
                # Konvertiere NumPy-Array zu Liste, falls nötig
                active_list = (
                    list(self.active_players)
                    if hasattr(self.active_players, "tolist")
                    else self.active_players
                )
                winner = active_list.index(True)
                payoffs = [-bet for bet in self.bets]
                payoffs[winner] += self.pot
                return payoffs
            except (ValueError, TypeError) as e:
                # Fallback, wenn kein aktiver Spieler gefunden wird oder bei Typ-Fehlern
                logger.warning(
                    f"Fehler beim Ermitteln des Gewinners: {e} (active_count=1)"
                )
                return [0.0] * self.n_players

        # Mehrere Spieler - Hände auswerten (vereinfacht)
        return self._evaluate_showdown()

    def _evaluate_showdown(self) -> List[float]:
        """
    Deterministische (vereinfachte) Showdown-Auswertung für CFR.

    Anstatt einen zufälligen Gewinner zu wählen, wird nun für jeden aktiven
    Spieler eine Heuristik-Handstärke berechnet (über HandEvaluator) und der/die
    Gewinner erhalten den Pot (Split bei Gleichstand). Dies reduziert Rauschen
    im Regret-Signal und sollte die Konvergenz/Accuracy verbessern.

        Returns:
            List[float]: Liste mit finalen Auszahlungen für jeden Spieler
        """
        try:
            # Alle Spieler verlieren ihre Einsätze (werden später angepasst)
            payoffs = [-float(bet) for bet in self.bets]
            active_indices = [i for i, a in enumerate(self.active_players) if a]
            if not active_indices:
                logger.warning("Showdown ohne aktive Spieler")
                return payoffs

            # Lazy Import/Instanzierung des Evaluators (Vermeidung zyklischer Kosten)
            evaluator = HandEvaluator()
            strengths: Dict[int, float] = {}
            for idx in active_indices:
                try:
                    hole = self.player_cards[idx] if idx < len(self.player_cards) else ("X","X")
                    strengths[idx] = evaluator.evaluate_hand_strength(hole, self.community_cards)
                except Exception:
                    strengths[idx] = 0.0
            if not strengths:
                return payoffs
            max_strength = max(strengths.values())
            winners = [i for i,s in strengths.items() if s == max_strength]
            share = self.pot / len(winners) if winners else 0.0
            for w in winners:
                payoffs[w] += share
            logger.debug(f"Showdown deterministisch: Gewinner {winners} (Stärke={max_strength:.3f}) Pot={self.pot}")
            return payoffs
        except Exception as e:
            logger.debug(f"Fallback auf zufälligen Showdown wegen Fehler: {e}")
            payoffs = [-float(bet) for bet in self.bets]
            active_indices = [i for i, active in enumerate(self.active_players) if active]
            if active_indices:
                payoffs[random.choice(active_indices)] += self.pot
            return payoffs


# Typdefinition für verschachtelte Dictionaries mit Strategien und Regrets
StrategyDict = Dict[str, Dict[str, float]]
CacheKey = Tuple[str, int, Tuple[Tuple[int, float], ...]]


def get_abstract_info_set(state: GameState) -> str:
    """Erstellt ein abstrahiertes Information-Set für bessere Generalisierung.

    Komponenten (konkatenierter String):
      - Handklasse (z.B. pair, suited, offsuit_high, low)
      - Board-Typ (preflop, dry, wet, paired, monotone)
      - Runde
      - Aktive Spieleranzahl Bucket (2,3,4+)
    """
    try:
        # Hole Cards des aktuellen Spielers
        if 0 <= state.current_player < len(state.player_cards):
            c1, c2 = state.player_cards[state.current_player]
        else:
            return f"unknown|{state.round_name}|{sum(state.active_players)}"

        def norm(c: str) -> Tuple[str, str]:
            if not c or len(c) < 2:
                return ("?", "?")
            return (c[:-1], c[-1])

        r1, s1 = norm(c1)
        r2, s2 = norm(c2)

        # Rank Normalisierung (10 -> T)
        r1 = 'T' if r1 == '10' else r1
        r2 = 'T' if r2 == '10' else r2

        ranks_order = {'2':2,'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,'9':9,'T':10,'J':11,'Q':12,'K':13,'A':14}
        v1 = ranks_order.get(r1.upper(), 0)
        v2 = ranks_order.get(r2.upper(), 0)

        # Handklasse bestimmen
        if r1 == r2 and v1 > 0:
            hand_class = 'pair_high' if v1 >= 11 else 'pair_mid' if v1 >= 7 else 'pair_low'
        else:
            suited = s1 == s2
            highcards = sum(1 for v in (v1, v2) if v >= 11)
            gap = abs(v1 - v2)
            if suited and gap <= 1 and max(v1, v2) >= 11:
                hand_class = 'suited_broadway'
            elif suited and gap <= 1:
                hand_class = 'suited_conn'
            elif highcards == 2:
                hand_class = 'offsuit_broadway'
            elif highcards == 1:
                hand_class = 'one_high'
            else:
                hand_class = 'low'

        # Board-Typ bestimmen
        board_type = 'preflop'
        cc = state.community_cards
        if cc:
            ranks = []
            suits = []
            for card in cc:
                if card and len(card) >= 2:
                    ranks.append(card[:-1])
                    suits.append(card[-1])
            unique_suits = set(suits)
            distinct_ranks = len(set(ranks))
            if len(unique_suits) == 1 and len(cc) >= 3:
                board_type = 'monotone'
            elif len(cc) >= 3 and distinct_ranks < len(cc):
                board_type = 'paired'
            else:
                # Einfache Textur Heuristik (Lücken zwischen sortierten Rängen)
                order_vals = sorted(ranks_order.get(r.upper(), 0) for r in ranks if r.upper() in ranks_order)
                avg_gap = 0
                if len(order_vals) >= 2:
                    gaps = [b - a for a, b in zip(order_vals, order_vals[1:])]
                    avg_gap = sum(gaps)/len(gaps)
                board_type = 'wet' if avg_gap <= 2 else 'dry'

        # Aktive Spieler Bucket
        active_cnt = sum(1 for a in state.active_players if a)
        if active_cnt <= 2:
            act_bucket = '2'
        elif active_cnt == 3:
            act_bucket = '3'
        else:
            act_bucket = '4p'

        return f"{hand_class}|{board_type}|{state.round_name}|{act_bucket}"
    except Exception:
        return f"fallback|{state.round_name}|{sum(state.active_players)}"


class CFRTrainer:
    """
    Trainer für Counterfactual Regret Minimization (CFR) im Poker.

    Diese Klasse implementiert den CFR-Algorithmus zum Erlernen von nahezu
    optimalen Strategien in Nullsummenspielen mit unvollständiger Information.
    CFR minimiert das kontrafaktische Bedauern für nicht gewählte Aktionen und
    konvergiert gegen eine Nash-Gleichgewichtsstrategie.
    """

    def __init__(self,
                 max_recursion_depth: int = 100,
                 exploration: float = 0.0,
                 info_set_transform: Optional[Callable[[GameState], str]] = None,
                 use_abstract_info: bool = True,
                 max_history_length: int = 40,
                 max_total_raises: int = 4,
                 max_nodes_per_iteration: Optional[int] = None,
                 max_actions_per_node: Optional[int] = 4,
                 use_node_budget: bool = True,
                 exploration_decay: Optional[float] = None,
                 min_exploration: float = 0.0,
                 enable_pruning: bool = False,
                 prune_threshold: float = 0.01,
                 prune_warmup: int = 50,
                 iterate_all_players: bool = True,
                 # Regret Verstärkung / Discounting
                 enable_small_regret_boost: bool = True,
                 regret_scaling_iterations: int = 200,
                 small_regret_threshold: float = 1e-3,
                 small_regret_scale: float = 20.0,
                 enable_regret_discount: bool = True,
                 regret_discount_interval: int = 50,
                 regret_discount_gamma: float = 0.98,
                 enable_rm_plus: bool = True,
                 adapt_node_budget: bool = True,
                 adapt_pruning: bool = True,
                 save_diagnostics: bool = True,
                 diagnostics_dir: Optional[str] = None,
                 diagnostic_mode: bool = False) -> None:
        """Initialisiert den CFR-Trainer mit optionalen Laufzeit-, Limit- und Pruning-Parametern."""
        # -------------------- Validierungen --------------------
        if max_recursion_depth <= 0:
            logger.warning("max_recursion_depth <= 0, setze auf 50")
            max_recursion_depth = 50
        if exploration < 0:
            exploration = 0.0
        if exploration > 0.5:
            exploration = 0.5

        # -------------------- Kernstrukturen --------------------
        self.regret_sum = defaultdict(lambda: defaultdict(float))  # type: ignore
        self.strategy_sum = defaultdict(lambda: defaultdict(float))  # type: ignore
        self.strategy = defaultdict(lambda: defaultdict(float))  # type: ignore
        self.iterations = 0
        self.max_recursion_depth = max_recursion_depth
        self.memoized_results: Dict[str, float] = {}

        # -------------------- Exploration --------------------
        self.exploration = exploration
        self._initial_exploration = exploration
        self._exploration_decay = exploration_decay if exploration_decay and exploration_decay > 0 else None
        self._min_exploration = max(0.0, min_exploration)

        # -------------------- Besuchs-Metriken --------------------
        self._info_set_visit_count = defaultdict(int)
        self._abstract_visit_count = defaultdict(int)

        # -------------------- Abstraktion --------------------
        self.info_set_transform = info_set_transform
        self.use_abstract_info = bool(use_abstract_info)

        # -------------------- Laufzeitlimits & Aktionen --------------------
        self.max_history_length = max_history_length if max_history_length > 0 else 40
        self.max_total_raises = max_total_raises if max_total_raises >= 0 else 4
        self.max_nodes_per_iteration = max_nodes_per_iteration
        self.max_actions_per_node = max_actions_per_node if (max_actions_per_node is None or max_actions_per_node > 0) else None
        self.use_node_budget = use_node_budget
        self._nodes_this_iteration = 0

        # -------------------- Evaluator --------------------
        self._hand_evaluator = HandEvaluator()

        # -------------------- Pruning & Iterationssteuerung --------------------
        self.enable_pruning = enable_pruning
        self.prune_threshold = float(prune_threshold)
        self.prune_warmup = int(prune_warmup)
        self.iterate_all_players = iterate_all_players

        # -------------------- Regret Scaling / Boost --------------------
        self.enable_small_regret_boost = enable_small_regret_boost
        self.regret_scaling_iterations = regret_scaling_iterations
        self.small_regret_threshold = small_regret_threshold
        self.small_regret_scale = small_regret_scale

        # -------------------- Regret Discounting --------------------
        self.enable_regret_discount = enable_regret_discount
        self.regret_discount_interval = max(1, regret_discount_interval)
        self.regret_discount_gamma = float(regret_discount_gamma)

        # -------------------- Regret Matching Plus (RM+) --------------------
        self.enable_rm_plus = enable_rm_plus

        # -------------------- Diagnostic Mode --------------------
        self.diagnostic_mode = diagnostic_mode
        if self.diagnostic_mode:
            self._orig_enable_pruning = self.enable_pruning
            self._orig_use_node_budget = self.use_node_budget
            self._orig_enable_regret_discount = self.enable_regret_discount
            self._orig_enable_small_regret_boost = self.enable_small_regret_boost
            self.enable_pruning = False
            self.use_node_budget = False
            self.enable_regret_discount = False
            self.enable_small_regret_boost = False
            logger.info("CFR Trainer im diagnostic_mode: Pruning, Node-Budget, Discounting & Boost deaktiviert.")

        # -------------------- Zähler --------------------
        self.node_budget_hits = 0
        self.node_budget_iteration_hits = 0
        self.depth_cutoffs = 0
        self.hard_depth_cutoffs = 0
        self.history_forced_terminals = 0
        self.raise_limit_enforcements = 0
        self.memo_hits = 0
        self.approx_payoff_calls = 0
        self.prune_skips = 0
        self.total_nodes_processed = 0

        # -------------------- Verlauf & Adaptive Steuerung --------------------
        self.exploration_history: List[float] = []
        self.adapt_node_budget = adapt_node_budget
        self.adapt_pruning = adapt_pruning
        self.save_diagnostics = save_diagnostics
        self._diagnostics_dir = diagnostics_dir or os.path.join(os.getcwd(), 'diagnostics')
        self._initial_max_nodes = self.max_nodes_per_iteration
        self._last_budget_adjust_iter = 0
        self._last_prune_adjust_iter = 0
        self._recent_budget_hit_flags: List[int] = []
        self._recent_prune_fractions: List[float] = []
        self._max_budget_factor = 4.0
        self._min_budget_factor = 0.25
        if self._initial_max_nodes is None and self.max_nodes_per_iteration is not None:
            self._initial_max_nodes = self.max_nodes_per_iteration

        # -------------------- Frühe Budget-Ramp Parameter --------------------
        self._early_budget_ramp_iterations = 20
        self._early_budget_ramp_factor = 0.10
        self._early_budget_ramp_min_increment = 50
        self._early_budget_ramp_max_factor = 3.0

        if self.save_diagnostics:
            try:
                os.makedirs(self._diagnostics_dir, exist_ok=True)
            except Exception as e:
                logger.debug(f"Konnte diagnostics Verzeichnis nicht erstellen: {e}")

        # -------------------- Interner Flag pro Spieler-Durchlauf --------------------
        self._budget_hit_flag_iteration = False

        # -------------------- Optionaler JSONL Iterationslogger --------------------
        self._iteration_logger = None
        try:
            from .cfr_logging import get_default_logger  # type: ignore
            if self.save_diagnostics:
                self._iteration_logger = get_default_logger(self._diagnostics_dir)
        except Exception:
            pass

    @staticmethod
    def _entropy(dist: Dict[str, float]) -> float:
        """Berechne Shannon-Entropie einer Aktionsverteilung (Basis e)."""
        import math
        return -sum(p * math.log(p) for p in dist.values() if p > 0)

    def _collect_training_metrics(self, avg_strategy: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """Aggregiert einfache Qualitätsmetriken der gelernten Strategie."""
        if not avg_strategy:
            return {
                "info_sets": 0,
                "avg_entropy": 0.0,
                "avg_actions": 0.0,
                "exploration": self.exploration,
                "node_budget_hits": self.node_budget_hits,
                "node_budget_iteration_hits": self.node_budget_iteration_hits,
                "depth_cutoffs": self.depth_cutoffs,
                "hard_depth_cutoffs": self.hard_depth_cutoffs,
                "history_forced_terminals": self.history_forced_terminals,
                "raise_limit_enforcements": self.raise_limit_enforcements,
                "memo_hits": self.memo_hits,
                "approx_payoff_calls": self.approx_payoff_calls,
                "prune_skips": self.prune_skips,
                "total_nodes_processed": self.total_nodes_processed,
                "memo_hit_rate": 0.0,
                "prune_rate": 0.0,
                "forced_terminal_rate": 0.0,
                "nodes_per_iteration": (self.total_nodes_processed / self.iterations) if self.iterations else 0.0,
                "branch_factor_est": (self.total_nodes_processed / self.iterations) if self.iterations else 0.0,
                "avg_positive_regret": 0.0,
                "max_strategy_delta": 0.0,
                "info_set_visits": 0.0,
            }
        entropies = []
        action_counts = []
        positive_regrets = []
        for iset, dist in avg_strategy.items():
            entropies.append(self._entropy(dist))
            action_counts.append(len(dist))
            # positive regrets mitteln
            if iset in self.regret_sum:
                pos_vals = [max(0.0, r) for r in self.regret_sum[iset].values()]
                if pos_vals:
                    positive_regrets.append(sum(pos_vals) / len(pos_vals))
        denom = max(1, self.total_nodes_processed)
        # Strategie-Delta seit letztem Checkpoint (falls verfügbar)
        max_strategy_delta = 0.0
        try:
            last_ckpt = None
            if hasattr(self, '_strategy_checkpoints') and self._strategy_checkpoints:
                last_ckpt = self._strategy_checkpoints[-1]['avg_strategy']  # type: ignore
            if last_ckpt:
                for iset, dist in avg_strategy.items():
                    prev = last_ckpt.get(iset, {})  # type: ignore
                    # L1-Distanz
                    actions = set(dist.keys()) | set(prev.keys())
                    delta = 0.0
                    for a in actions:
                        delta += abs(dist.get(a, 0.0) - prev.get(a, 0.0))
                    if delta > max_strategy_delta:
                        max_strategy_delta = delta
        except Exception:
            pass
        # Normalisierte Entropie (gegen max log n Aktionen mitteln) optional später
        metrics = {
            "info_sets": len(avg_strategy),
            "avg_entropy": float(sum(entropies) / len(entropies)) if entropies else 0.0,
            "avg_actions": float(sum(action_counts) / len(action_counts)) if action_counts else 0.0,
            "exploration": self.exploration,
            "total_iterations": self.iterations,
            "node_budget_hits": self.node_budget_hits,
            "node_budget_iteration_hits": self.node_budget_iteration_hits,
            "depth_cutoffs": self.depth_cutoffs,
            "hard_depth_cutoffs": self.hard_depth_cutoffs,
            "history_forced_terminals": self.history_forced_terminals,
            "raise_limit_enforcements": self.raise_limit_enforcements,
            "memo_hits": self.memo_hits,
            "approx_payoff_calls": self.approx_payoff_calls,
            "prune_skips": self.prune_skips,
            "total_nodes_processed": self.total_nodes_processed,
            "memo_hit_rate": self.memo_hits / denom,
            "prune_rate": self.prune_skips / denom,
            "forced_terminal_rate": self.history_forced_terminals / denom,
            "avg_positive_regret": (sum(positive_regrets) / len(positive_regrets)) if positive_regrets else 0.0,
            "max_strategy_delta": max_strategy_delta,
            "info_set_visits": sum(self._info_set_visit_count.values()) if hasattr(self, '_info_set_visit_count') else 0.0,
        }
        metrics["nodes_per_iteration"] = (self.total_nodes_processed / self.iterations) if self.iterations else 0.0
        metrics["branch_factor_est"] = metrics["nodes_per_iteration"]
        return metrics

    def _log_runtime_health(self, metrics: Dict[str, float]) -> None:
        """Loggt Warnungen bei auffälligen Laufzeit-/Sicherheitsindikatoren."""
        try:
            iters = max(1, self.iterations)
            nb_rate = metrics.get("node_budget_hits", 0) / iters
            depth_rate = metrics.get("depth_cutoffs", 0) / iters
            forced_rate = metrics.get("forced_terminal_rate", 0.0)
            if nb_rate > 0.3:
                logger.warning(f"Hohe Node-Budget Trefferquote: {nb_rate:.2%} – evtl. Budget erhöhen oder Abstraktion verfeinern.")
            if depth_rate > 0.2:
                logger.warning(f"Viele Tiefen-Cutoffs: {depth_rate:.2%} – max_recursion_depth evtl. erhöhen.")
            if forced_rate > 0.05:
                logger.warning(f"Viele erzwungene Terminalzustände ({forced_rate:.2%}) – history-Limit prüfen.")
        except Exception as e:
            logger.debug(f"Runtime Health Logging übersprungen: {e}")

    # --- Adaptive / Diagnostics Hilfsmethoden ---
    def _maybe_adapt(self, global_iteration: int) -> None:
        """Passt Budget / Pruning Schwellen adaptiv an basierend auf jüngsten Raten."""
        try:
            # Frühe feste Budget-Ramp (Iteration < threshold) vor eigentlicher adaptiver Logik
            if (self.adapt_node_budget and self.use_node_budget and self.max_nodes_per_iteration is not None
                and self._initial_max_nodes and global_iteration <= self._early_budget_ramp_iterations):
                target_cap = int(self._initial_max_nodes * self._early_budget_ramp_max_factor)
                if self.max_nodes_per_iteration < target_cap:
                    inc = max(int(self.max_nodes_per_iteration * self._early_budget_ramp_factor), self._early_budget_ramp_min_increment)
                    old = self.max_nodes_per_iteration
                    self.max_nodes_per_iteration = min(target_cap, self.max_nodes_per_iteration + inc)
                    logger.debug(f"EarlyRamp: Budget {old} -> {self.max_nodes_per_iteration} (iter {global_iteration})")
            # Adaptive Node Budget
            if (self.adapt_node_budget and self.use_node_budget and
                self.max_nodes_per_iteration is not None and self._initial_max_nodes):
                if len(self._recent_budget_hit_flags) >= 10:  # genügend Daten
                    avg_hit = sum(self._recent_budget_hit_flags[-30:]) / max(1, len(self._recent_budget_hit_flags[-30:]))
                    # Erhöhen falls sehr hoch ausgelastet
                    if avg_hit > 0.5 and (global_iteration - self._last_budget_adjust_iter) > 5:
                        cap = int(self._initial_max_nodes * self._max_budget_factor) if self._initial_max_nodes else None
                        if cap is None or self.max_nodes_per_iteration < cap:
                            old = self.max_nodes_per_iteration
                            # Erhöhe moderat (50% oder +50 Knoten)
                            inc = int(max(self.max_nodes_per_iteration * 0.5, 50)) if self.max_nodes_per_iteration else 50
                            self.max_nodes_per_iteration = (self.max_nodes_per_iteration or 0) + inc
                            self._last_budget_adjust_iter = global_iteration
                            logger.info(f"Adaptive: Erhöhe max_nodes_per_iteration {old} -> {self.max_nodes_per_iteration} (avg hit {avg_hit:.2f})")
                    # Senken falls sehr wenig genutzt
                    elif avg_hit < 0.05 and (global_iteration - self._last_budget_adjust_iter) > 20 and self._initial_max_nodes:
                        min_cap = int(self._initial_max_nodes * self._min_budget_factor)
                        if self.max_nodes_per_iteration > self._initial_max_nodes and self.max_nodes_per_iteration > min_cap:
                            old = self.max_nodes_per_iteration
                            dec = int(max(self.max_nodes_per_iteration * 0.2, 25))
                            self.max_nodes_per_iteration = max(min_cap, self.max_nodes_per_iteration - dec)
                            self._last_budget_adjust_iter = global_iteration
                            logger.info(f"Adaptive: Senke max_nodes_per_iteration {old} -> {self.max_nodes_per_iteration} (avg hit {avg_hit:.2f})")

            # Adaptive Pruning Schwelle
            if (self.adapt_pruning and self.enable_pruning and self.iterations >= self.prune_warmup):
                if len(self._recent_prune_fractions) >= 10:
                    avg_prune = sum(self._recent_prune_fractions[-30:]) / max(1, len(self._recent_prune_fractions[-30:]))
                    # Wenn fast nichts gepruned wird -> Threshold erhöhen (mehr Pruning)
                    if avg_prune < 0.01 and (global_iteration - self._last_prune_adjust_iter) > 15:
                        if self.prune_threshold < 0.1:
                            old = self.prune_threshold
                            self.prune_threshold = min(0.1, self.prune_threshold * 1.5 + 1e-4)
                            self._last_prune_adjust_iter = global_iteration
                            logger.info(f"Adaptive: Erhöhe prune_threshold {old:.5f} -> {self.prune_threshold:.5f} (avg prune {avg_prune:.3f})")
                    # Wenn sehr viel gepruned wird (>30%) -> Threshold senken (weniger Pruning)
                    elif avg_prune > 0.30 and (global_iteration - self._last_prune_adjust_iter) > 15:
                        if self.prune_threshold > 1e-4:
                            old = self.prune_threshold
                            self.prune_threshold = max(1e-4, self.prune_threshold * 0.7)
                            self._last_prune_adjust_iter = global_iteration
                            logger.info(f"Adaptive: Senke prune_threshold {old:.5f} -> {self.prune_threshold:.5f} (avg prune {avg_prune:.3f})")
        except Exception as e:
            logger.debug(f"Adaptive Anpassung übersprungen: {e}")

    def _apply_regret_discount(self) -> None:
        """Wendet globales Discounting auf alle Regret Summen an."""
        try:
            gamma = self.regret_discount_gamma
            for iset in self.regret_sum:
                for a in self.regret_sum[iset]:
                    self.regret_sum[iset][a] *= gamma
        except Exception as e:
            logger.debug(f"Regret Discounting Fehler: {e}")

    def _maybe_save_diagnostics(self, global_iteration: int, force: bool = False) -> None:
        """Persistiert leichte Diagnosedaten in JSON Dateien (alle ~25 Iterationen oder force)."""
        if not self.save_diagnostics:
            return
        try:
            if (global_iteration % 25 != 0) and not force:
                return
            # Leichte Kennzahlen (kein vollständiges Rebuild der avg_strategy bei jedem Save)
            recent_budget_rate = (sum(self._recent_budget_hit_flags[-30:]) / max(1, len(self._recent_budget_hit_flags[-30:]))) if self._recent_budget_hit_flags else 0.0
            recent_prune_rate = (sum(self._recent_prune_fractions[-30:]) / max(1, len(self._recent_prune_fractions[-30:]))) if self._recent_prune_fractions else 0.0
            data = {
                'timestamp': datetime.utcnow().isoformat(),
                'iteration': global_iteration,
                'exploration': self.exploration,
                'max_nodes_per_iteration': self.max_nodes_per_iteration,
                'prune_threshold': self.prune_threshold,
                'recent_budget_hit_rate': recent_budget_rate,
                'recent_prune_fraction': recent_prune_rate,
                'counters': {
                    'node_budget_hits': self.node_budget_hits,
                    'depth_cutoffs': self.depth_cutoffs,
                    'history_forced_terminals': self.history_forced_terminals,
                    'raise_limit_enforcements': self.raise_limit_enforcements,
                    'memo_hits': self.memo_hits,
                    'approx_payoff_calls': self.approx_payoff_calls,
                    'prune_skips': self.prune_skips,
                    'total_nodes_processed': self.total_nodes_processed,
                },
            }
            fname = os.path.join(self._diagnostics_dir, f"cfr_diag_iter_{global_iteration:06d}.json")
            with open(fname, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.debug(f"Diagnostics Speichern übersprungen: {e}")

    def train_cfr(
        self, game_state: GameState, num_iterations: int
    ) -> Dict[str, Any]:
        """
        Führt den CFR-Algorithmus aus, um eine Near-Nash-Gleichgewichtsstrategie zu erlernen.

        Der CFR-Algorithmus berechnet in jeder Iteration den Nutzen von Aktionen und
        aktualisiert die Regret-Summen. Die durchschnittliche Strategie konvergiert
        gegen eine Nash-Gleichgewichtsstrategie.

        Args:
            game_state (GameState): Anfangszustand des Spiels
            num_iterations (int): Anzahl der CFR-Iterationen

        Returns:
            Dict[str, Any]: Dictionary mit gelernter Strategie und Metadaten:
                - average_strategy: Die durchschnittliche Strategie über alle Iterationen
                - regret_sum: Die kumulierten Regrets
                - strategy_sum: Die kumulierte Strategie
                - iterations: Die Gesamtzahl der Iterationen
                - final_utility: Der erwartete Nutzen der finalen Iteration
                - utility_history: Liste aller Nutzenwerte pro Iteration

        Raises:
            RecursionError: Wird abgefangen, wenn die maximale Rekursionstiefe überschritten wird
        """
        logger.info(f"Training CFR mit {num_iterations} Iterationen...")

        # Utilities für Tracking initialisieren
        utilities: List[float] = []

        # Rekursionstiefe erhöhen und überwachen
        original_recursion_limit = sys.getrecursionlimit()
        try:
            # Höheres Limit für Rekursion (aber nicht zu hoch für Systemstabilität)
            new_limit = max(10000, original_recursion_limit * 2)
            sys.setrecursionlimit(new_limit)
            logger.debug(
                f"Rekursionslimit auf {sys.getrecursionlimit()} erhöht"
            )

            for iteration in range(num_iterations):
                per_player_utils: Dict[int, float] = {}
                player_ids = range(game_state.n_players) if self.iterate_all_players else [0]
                # Optionaler Checkpoint bei Start jeder Iteration (Delta-Basis)
                if (self.iterations + iteration) == 0:
                    self._last_checkpoint_strategy_sum = {k: v.copy() for k, v in self.strategy_sum.items()}
                for p in player_ids:
                    # Reset Budget-Hit Flag pro Spieler-Durchlauf
                    self._budget_hit_flag_iteration = False
                    self._nodes_this_iteration = 0
                    self.memoized_results = {}
                    start_node_budget_hits = self.node_budget_hits
                    start_prune_skips = self.prune_skips
                    start_total_nodes = self.total_nodes_processed
                    probabilities = {i: 1.0 for i in range(game_state.n_players)}
                    util = self.cfr_iteration(game_state, p, probabilities, 0)
                    per_player_utils[p] = util
                    # Statistik pro Spieler-Durchlauf
                    budget_hit_flag = 1 if (self.node_budget_hits - start_node_budget_hits) > 0 else 0
                    self._recent_budget_hit_flags.append(budget_hit_flag)
                    if budget_hit_flag == 1:
                        self.node_budget_iteration_hits += 1
                    if len(self._recent_budget_hit_flags) > 50:
                        self._recent_budget_hit_flags.pop(0)
                    if self.enable_pruning:
                        prune_delta = self.prune_skips - start_prune_skips
                        node_delta = max(1, self.total_nodes_processed - start_total_nodes)
                        self._recent_prune_fractions.append(prune_delta / node_delta)
                        if len(self._recent_prune_fractions) > 50:
                            self._recent_prune_fractions.pop(0)
                # Aggregierter Iterationsnutzen
                if per_player_utils:
                    utilities.append(sum(per_player_utils.values()) / len(per_player_utils))
                else:
                    utilities.append(0.0)
                self.update_strategy_from_regrets()
                # Regret Discounting (nach Iteration)
                if (self.enable_regret_discount and (self.iterations + iteration + 1) % self.regret_discount_interval == 0):
                    self._apply_regret_discount()
                self._maybe_adapt(global_iteration=self.iterations + iteration + 1)
                self._maybe_save_diagnostics(global_iteration=self.iterations + iteration + 1)
                # Iterationslogger (alle 10 oder letzte Iteration)
                if getattr(self, '_iteration_logger', None) and (((iteration + 1) % 10) == 0 or (iteration + 1 == num_iterations)):
                    try:
                        lite_metrics = self._collect_training_metrics(self.get_average_strategy())
                        self._iteration_logger.append_from_metrics(self.iterations + iteration + 1, lite_metrics)
                    except Exception:
                        pass

                # Iterationsmetriken alle 10 Iterationen oder am Ende anhängen (leichter Snapshot)
                if self._iteration_logger and (((iteration + 1) % 10) == 0 or (iteration + 1 == num_iterations)):
                    try:
                        lite_metrics = self._collect_training_metrics(self.get_average_strategy())
                        self._iteration_logger.append_from_metrics(self.iterations + iteration + 1, lite_metrics)
                    except Exception:
                        pass

                # Exploration Verlauf + Decay
                if hasattr(self, 'exploration_history'):
                    self.exploration_history.append(self.exploration)
                if self._exploration_decay is not None and self.exploration > self._min_exploration:
                    self.exploration = max(self._min_exploration, self.exploration - self._exploration_decay)

                # Fortschritt loggen (in sinnvollen Intervallen)
                log_interval = max(1, num_iterations // 10)
                if (iteration + 1) % log_interval == 0:
                    completion = 100 * (iteration + 1) / num_iterations
                    logger.info(
                        f"Iteration {iteration + 1}/{num_iterations} abgeschlossen ({completion:.1f}%)"
                    )
                    if utilities:
                        logger.debug(f"Aktueller Nutzen: {utilities[-1]:.4f}")

                # Checkpoint speichern alle 5000 Iterationen (oder am Ende)
                if ((iteration + 1) % 5000 == 0) or (iteration + 1 == num_iterations):
                    try:
                        avg_strat_snapshot = self.get_average_strategy()
                        if not hasattr(self, '_strategy_checkpoints'):
                            self._strategy_checkpoints = []  # type: ignore
                        self._strategy_checkpoints.append({
                            'iteration': self.iterations + iteration + 1,
                            'avg_strategy': avg_strat_snapshot,
                        })  # type: ignore
                        if self.save_diagnostics:
                            ckpt_path = os.path.join(self._diagnostics_dir, f"avg_strategy_ckpt_{self.iterations + iteration + 1:06d}.json")
                            with open(ckpt_path, 'w', encoding='utf-8') as f:
                                json.dump({
                                    'iteration': self.iterations + iteration + 1,
                                    'avg_strategy': avg_strat_snapshot
                                }, f)
                    except Exception as e:
                        logger.debug(f"Checkpoint speichern übersprungen: {e}")

        except RecursionError as e:
            logger.warning(
                f"Rekursionstiefe überschritten - Trainingsabbruch nach {len(utilities)} Iterationen: {e}"
            )
            logger.info(
                "Verwende aktuellen Trainingsstand als Näherungslösung."
            )
            # Wir brechen das Training ab, verwenden aber die bisher gelernte Strategie

        except Exception as e:
            logger.error(f"Unerwarteter Fehler während des CFR-Trainings: {e}")
            logger.info("Verwende den aktuellen Trainingsstand als Fallback.")

        finally:
            # Ursprüngliches Rekursionslimit immer wiederherstellen
            sys.setrecursionlimit(original_recursion_limit)
            logger.debug(
                f"Rekursionslimit auf {sys.getrecursionlimit()} zurückgesetzt"
            )

        # Anzahl der tatsächlich durchgeführten Iterationen aktualisieren
        completed_iterations = len(utilities)
        self.iterations += completed_iterations

        # Durchschnittsstrategie berechnen
        avg_strategy = self.get_average_strategy()

        # Trainingsergebnisse zusammenfassen
        logger.info("CFR-Training abgeschlossen!")
        logger.info(f"Gesamt Iterationen: {self.iterations}")
        logger.info(f"Erlernte Information-Sets: {len(avg_strategy)}")

        metrics = self._collect_training_metrics(avg_strategy)
        self._log_runtime_health(metrics)

        return {
            "average_strategy": avg_strategy,
            "regret_sum": dict(self.regret_sum),
            "strategy_sum": dict(self.strategy_sum),
            "iterations": self.iterations,
            "final_utility": utilities[-1] if utilities else 0.0,
            "utility_history": utilities,
            "training_metrics": metrics,
            "exploration_history": getattr(self, 'exploration_history', []),
            "counters": {k: metrics[k] for k in (
                'node_budget_hits','depth_cutoffs','hard_depth_cutoffs','history_forced_terminals',
                'raise_limit_enforcements','memo_hits','approx_payoff_calls','prune_skips','total_nodes_processed'
            )}
        }

    def train_cfr_multi(self, start_states: List[GameState], num_iterations: int) -> Dict[str, Any]:
        """Trainiert CFR über mehrere mögliche Startzustände (State-Sampling pro Iteration).

        Erhöht die Zustandsabdeckung und reduziert Overfitting auf einen einzelnen Root-State.

        Args:
            start_states: Liste von GameState-Objekten (mindestens 1)
            num_iterations: Anzahl der Iterationen

        Returns:
            Ergebnis-Dictionary analog zu train_cfr.
        """
        if not start_states:
            raise ValueError("start_states darf nicht leer sein")

        logger.info(
            f"Multi-State CFR: {len(start_states)} Startzustände, {num_iterations} Iterationen"
        )
        utilities: List[float] = []
        original_recursion_limit = sys.getrecursionlimit()
        try:
            sys.setrecursionlimit(max(10000, original_recursion_limit * 2))
            log_interval = max(1, num_iterations // 10)
            for it in range(num_iterations):
                root = random.choice(start_states)
                per_player_utils: Dict[int, float] = {}
                player_ids = range(root.n_players) if self.iterate_all_players else [0]
                for p in player_ids:
                    self._budget_hit_flag_iteration = False
                    self._nodes_this_iteration = 0
                    self.memoized_results = {}
                    start_node_budget_hits = self.node_budget_hits
                    start_prune_skips = self.prune_skips
                    start_total_nodes = self.total_nodes_processed
                    probs = {i: 1.0 for i in range(root.n_players)}
                    util = self.cfr_iteration(root, p, probs, 0)
                    per_player_utils[p] = util
                    budget_hit_flag = 1 if (self.node_budget_hits - start_node_budget_hits) > 0 else 0
                    self._recent_budget_hit_flags.append(budget_hit_flag)
                    if budget_hit_flag == 1:
                        self.node_budget_iteration_hits += 1
                    if len(self._recent_budget_hit_flags) > 50:
                        self._recent_budget_hit_flags.pop(0)
                    if self.enable_pruning:
                        prune_delta = self.prune_skips - start_prune_skips
                        node_delta = max(1, self.total_nodes_processed - start_total_nodes)
                        self._recent_prune_fractions.append(prune_delta / node_delta)
                        if len(self._recent_prune_fractions) > 50:
                            self._recent_prune_fractions.pop(0)
                if per_player_utils:
                    utilities.append(sum(per_player_utils.values()) / len(per_player_utils))
                else:
                    utilities.append(0.0)
                self.update_strategy_from_regrets()
                if (self.enable_regret_discount and (self.iterations + it + 1) % self.regret_discount_interval == 0):
                    self._apply_regret_discount()
                self._maybe_adapt(global_iteration=self.iterations + it + 1)
                self._maybe_save_diagnostics(global_iteration=self.iterations + it + 1)
                if getattr(self, '_iteration_logger', None) and (((it + 1) % 10) == 0 or (it + 1 == num_iterations)):
                    try:
                        lite_metrics = self._collect_training_metrics(self.get_average_strategy())
                        self._iteration_logger.append_from_metrics(self.iterations + it + 1, lite_metrics)
                    except Exception:
                        pass
                if hasattr(self, 'exploration_history'):
                    self.exploration_history.append(self.exploration)
                if self._exploration_decay is not None and self.exploration > self._min_exploration:
                    self.exploration = max(self._min_exploration, self.exploration - self._exploration_decay)
                if (it + 1) % log_interval == 0:
                    logger.info(
                        f"Multi-State Iteration {it+1}/{num_iterations} ({100*(it+1)/num_iterations:.1f}%)"
                    )
        except Exception as e:
            logger.warning(f"Multi-State CFR abgebrochen: {e}")
        finally:
            sys.setrecursionlimit(original_recursion_limit)

        self.iterations += len(utilities)
        avg_strategy = self.get_average_strategy()
        metrics = self._collect_training_metrics(avg_strategy)
        metrics["multi_state"] = True
        metrics["unique_start_states"] = len(start_states)
        self._log_runtime_health(metrics)
        return {
            "average_strategy": avg_strategy,
            "regret_sum": dict(self.regret_sum),
            "strategy_sum": dict(self.strategy_sum),
            "iterations": self.iterations,
            "final_utility": utilities[-1] if utilities else 0.0,
            "utility_history": utilities,
            "training_metrics": metrics,
            "exploration_history": getattr(self, 'exploration_history', []),
            "counters": {k: metrics[k] for k in (
                'node_budget_hits','depth_cutoffs','hard_depth_cutoffs','history_forced_terminals',
                'raise_limit_enforcements','memo_hits','approx_payoff_calls','prune_skips','total_nodes_processed'
            )}
        }

    def cfr_iteration(
        self,
        node: GameState,
        player: int,
        probabilities: Dict[int, float],
        depth: int,
    ) -> float:
        """
        Führt einen einzelnen CFR-Durchlauf rekursiv durch mit Tiefenkontrolle.

        Diese Methode traversiert rekursiv den Spielbaum und berechnet die erwarteten
        Nutzenwerte sowie kontrafaktischen Bedauern (Regret) für jeden Spieler und jede Aktion.
        Die Methode verwendet Memoization, um redundante Berechnungen zu vermeiden.

        Args:
            node (GameState): Aktueller Spielzustand
            player (int): Spieler, für den der Erwartungswert berechnet wird
            probabilities (Dict[int, float]): Erreichbarkeitswahrscheinlichkeiten für jeden Spieler
            depth (int): Aktuelle Rekursionstiefe für Abbruchkriterium

        Returns:
            float: Erwartete Auszahlung für den Spieler im aktuellen Zustand
        """
        # Node Budget Kontrolle (globales Abbruchkriterium pro Iteration)
        if self.use_node_budget and self.max_nodes_per_iteration is not None:
            if self._nodes_this_iteration >= self.max_nodes_per_iteration:
                # Inkrementiere Treffer nur einmal pro Spieler-Durchlauf
                if not self._budget_hit_flag_iteration:
                    self.node_budget_hits += 1
                    self._budget_hit_flag_iteration = True
                return 0.0
            self._nodes_this_iteration += 1
        # Node zählt als verarbeitet (nach Budget-Check)
        self.total_nodes_processed += 1

        # Rekursionstiefe begrenzen - Sicherheitsabbruch + Notbremse
        if depth >= self.max_recursion_depth:
            self.depth_cutoffs += 1
            return 0.0
        # Absolute harte Obergrenze als zusätzliche Sicherung
        if depth > self.max_recursion_depth * 2:
            self.hard_depth_cutoffs += 1
            logger.warning("Abbruch wegen überschrittener harter Tiefengrenze")
            return 0.0

        # Terminaler Knoten - direkte Auszahlung zurückgeben
        if node.is_terminal():
            payoffs = node.get_payoffs()
            return payoffs[player] if 0 <= player < len(payoffs) else 0.0

        # Forcierter Terminalzustand bei zu langer Historie
        if len(node.action_history) >= self.max_history_length:
            self.history_forced_terminals += 1
            return self._approximate_payoff(node, player)

        # Cache-Schlüssel erstellen - normalisierte Form für Dict-Schlüssel
        # Wähle ggf. abstraktes Info-Set
        if self.use_abstract_info:
            info_set = get_abstract_info_set(node) if self.info_set_transform is None else self.info_set_transform(node)
            self._abstract_visit_count[info_set] += 1
        else:
            info_set = node.info_set
        # Sortieren für konsistenten Hash-Wert
        sorted_probs = tuple(sorted(probabilities.items()))
        cache_key = (info_set, player, sorted_probs)

        # Prüfen, ob bereits berechnet (Memoization)
        if cache_key in self.memoized_results:
            self.memo_hits += 1
            return self.memoized_results[cache_key]

        # Aktuellen Spieler und Informations-Set ermitteln
        current_player = node.current_player
        legal_actions = node.get_legal_actions()

        # Raise-Limit anwenden (globale Anzahl an Raises im bisherigen Spiel)
        if self.max_total_raises >= 0:
            total_raises = sum(1 for a in node.action_history if a == 'raise')
            if total_raises >= self.max_total_raises and 'raise' in legal_actions:
                self.raise_limit_enforcements += 1
                legal_actions = [a for a in legal_actions if a != 'raise'] or ['check','call','fold']

        # Wenn keine legalen Aktionen verfügbar sind, ungewöhnlicher Zustand
        if not legal_actions:
            logger.warning(
                f"Keine legalen Aktionen im Zustand {info_set}, gehe zum nächsten Spieler"
            )
            # Erstelle einen neuen Zustand mit dem nächsten Spieler und führe rekursiv weiter
            new_node = GameState(
                player_cards=node.player_cards,
                community_cards=node.community_cards,
                pot=node.pot,
                bets=node.bets,
                active_players=node.active_players,
                current_player=(node.current_player + 1) % node.n_players,
                round_name=node.round_name,
                action_history=node.action_history + ["skip"],
            )
            return self.cfr_iteration(
                new_node, player, probabilities, depth + 1
            )

        # Regret-Pruning nach Warmup (einfach)
        if self.enable_pruning and self.iterations >= self.prune_warmup and info_set in self.regret_sum:
            pruned = []
            for a in list(legal_actions):
                cum_reg = self.regret_sum[info_set].get(a, 0.0)
                if cum_reg <= 0 and abs(cum_reg) < self.prune_threshold:
                    pruned.append(a)
            if pruned and len(pruned) < len(legal_actions):
                legal_actions = [a for a in legal_actions if a not in pruned]
                self.prune_skips += len(pruned)
        if not legal_actions:
            legal_actions = node.get_legal_actions() or ['check']
        current_strategy = self.get_strategy(info_set, legal_actions)

        # Nutzenwerte für Aktionen initialisieren
        action_utilities: Dict[str, float] = {}
        node_utility: float = 0.0

        # Nutzen für jede Aktion berechnen (hart kappen auf 4 Aktionen)
        if self.max_actions_per_node is not None and len(legal_actions) > self.max_actions_per_node:
            legal_actions = legal_actions[: self.max_actions_per_node]
        for action in legal_actions:
            try:
                # Neuen Spielzustand nach Ausführung dieser Aktion erstellen
                new_state = self.apply_action(node, action)

                # Wahrscheinlichkeit für das Erreichen dieses Zustands berechnen
                action_prob = current_strategy.get(action, 0.0)

                # Wahrscheinlichkeiten aktualisieren
                new_probabilities = probabilities.copy()
                if (
                    current_player in new_probabilities
                ):  # Sicherstellen, dass der Spieler existiert
                    new_probabilities[current_player] *= action_prob

                # Rekursiver Aufruf mit erhöhter Tiefe
                action_utilities[action] = self.cfr_iteration(
                    new_state, player, new_probabilities, depth + 1
                )

                # Zum Knotennutzen addieren (gewichtet mit Strategie-Wahrscheinlichkeit)
                node_utility += (
                    current_strategy.get(action, 0.0)
                    * action_utilities[action]
                )

            except Exception as e:
                logger.warning(
                    f"Fehler bei Aktion {action} in {info_set}: {e}"
                )
                # Fallback für diese Aktion
                action_utilities[action] = 0.0

        # Regrets aktualisieren, wenn dies der Entscheidungsknoten des Spielers ist
        if current_player == player:
            try:
                # Kontrafaktische Erreichbarkeitswahrscheinlichkeit berechnen
                # (Wahrscheinlichkeit, dass alle anderen Spieler zu diesem Knoten führen)
                cf_reach_prob = 1.0
                for p, prob in probabilities.items():
                    if p != player:
                        cf_reach_prob *= prob

                # Regrets aktualisieren für jede Aktion
                for action in legal_actions:
                    # Regret ist der zusätzliche Nutzen, den der Spieler gehabt hätte,
                    # wenn er diese Aktion statt der durchschnittlichen Strategie gewählt hätte
                    regret = action_utilities.get(action, 0.0) - node_utility
                    self.regret_sum[info_set][action] += cf_reach_prob * regret
                    if self.enable_rm_plus and self.regret_sum[info_set][action] < 0:
                        # RM+ Kappung
                        self.regret_sum[info_set][action] = 0.0
                    # Optionaler Small-Regret Boost (früh, nur sehr kleine Werte)
                    if (self.enable_small_regret_boost and self.iterations < self.regret_scaling_iterations):
                        v = self.regret_sum[info_set][action]
                        if 0 < abs(v) < self.small_regret_threshold:
                            self.regret_sum[info_set][action] = v * self.small_regret_scale

                # Strategiesumme aktualisieren für durchschnittliche Strategie
                reach_prob = probabilities.get(player, 0.0)
                for action in legal_actions:
                    self.strategy_sum[info_set][
                        action
                    ] += reach_prob * current_strategy.get(action, 0.0)
            except Exception as e:
                logger.warning(f"Fehler bei der Regret-Aktualisierung: {e}")

        # Ergebnis im Cache speichern für Memoization
        self.memoized_results[cache_key] = node_utility
        return node_utility

    def _approximate_payoff(self, node: GameState, player: int) -> float:
        """Berechnet eine approximative Auszahlung bei erzwungenem Terminalzustand.

        Heuristik:
          - Handstärke jedes aktiven Spielers via HandEvaluator
          - Höchste Stärke gewinnt gesamten Pot abzüglich Einsätze
          - Bei Gleichstand Pot gleichmäßig teilen
        """
        try:
            strengths = []
            for idx, active in enumerate(node.active_players):
                if not active:
                    strengths.append(-1.0)
                    continue
                hole = node.player_cards[idx] if idx < len(node.player_cards) else ("X","X")
                strength = self._hand_evaluator.evaluate_hand_strength(hole, node.community_cards)
                strengths.append(strength)
            max_strength = max(strengths)
            if max_strength < 0:
                return 0.0
            winners = [i for i,s in enumerate(strengths) if s == max_strength]
            payoffs = [-bet for bet in node.bets]
            share = node.pot / len(winners) if winners else 0.0
            for w in winners:
                payoffs[w] += share
            res = payoffs[player] if 0 <= player < len(payoffs) else 0.0
            self.approx_payoff_calls += 1
            return res
        except Exception as e:
            logger.debug(f"Approximate payoff Fehler: {e}")
            return 0.0

    def apply_action(self, state: GameState, action: str) -> GameState:
        """
        Wendet eine Aktion auf den Spielzustand an und erstellt einen neuen Zustand.

        Diese Methode erstellt eine Kopie des aktuellen Spielzustands und wendet
        die angegebene Aktion darauf an. Die Aktion kann 'fold', 'call', 'check' oder
        'raise' sein, wobei jede Aktion unterschiedliche Änderungen am Spielzustand bewirkt.

        Args:
            state (GameState): Aktueller Spielzustand
            action (str): Auszuführende Aktion ('fold', 'call', 'check', 'raise')

        Returns:
            GameState: Neuer Spielzustand nach Ausführung der Aktion

        Raises:
            Exception: Verschiedene Ausnahmen können auftreten und werden abgefangen
        """
        # Defensive Prüfung der Eingabe
        if not isinstance(state, GameState) or not isinstance(action, str):
            logger.error(
                f"Ungültige Eingabe: state={type(state)}, action={type(action)}"
            )
            # Fallback mit Kopie des ursprünglichen Zustands
            return GameState(
                player_cards=state.player_cards.copy(),
                community_cards=state.community_cards.copy(),
                pot=state.pot,
                bets=state.bets.copy(),
                active_players=state.active_players.copy(),
                current_player=state.current_player,
                round_name=state.round_name,
                action_history=state.action_history.copy()
                + ["invalid_action"],
            )

        # Tiefe Kopie des aktuellen Zustands erstellen
        new_state = GameState(
            player_cards=state.player_cards.copy(),
            community_cards=state.community_cards.copy(),
            pot=state.pot,
            bets=state.bets.copy(),
            active_players=state.active_players.copy(),
            current_player=state.current_player,
            round_name=state.round_name,
            action_history=state.action_history.copy(),
        )

        # Aktion anwenden
        try:
            if action == "fold":
                # Spieler gibt auf - nicht mehr aktiv
                if 0 <= state.current_player < len(new_state.active_players):
                    new_state.active_players[state.current_player] = False
                    logger.debug(f"Spieler {state.current_player} foldet")

            elif action == "call":
                # Spieler callt den höchsten Einsatz
                if 0 <= state.current_player < len(new_state.bets):
                    current_bet = (
                        max(new_state.bets) if new_state.bets else 0.0
                    )
                    player_bet = new_state.bets[state.current_player]
                    call_amount = current_bet - player_bet

                    if (
                        call_amount > 0
                    ):  # Nur anpassen, wenn wirklich etwas zu callen ist
                        new_state.bets[state.current_player] = current_bet
                        new_state.pot += call_amount
                        logger.debug(
                            f"Spieler {state.current_player} callt {call_amount:.2f}"
                        )

            elif action == "raise":
                # Spieler erhöht den Einsatz
                if 0 <= state.current_player < len(new_state.bets):
                    current_bet = (
                        max(new_state.bets) if new_state.bets else 0.0
                    )
                    # Vereinfachte Raise-Größe: doppelter aktueller Einsatz oder Mindesteinsatz
                    raise_amount = max(current_bet * 2, 1.0)
                    prev_bet = new_state.bets[state.current_player]

                    new_state.bets[state.current_player] = raise_amount
                    additional_amount = raise_amount - prev_bet
                    new_state.pot += additional_amount
                    logger.debug(
                        f"Spieler {state.current_player} erhöht auf {raise_amount:.2f}"
                    )

            # 'check' erfordert keine Änderungen der Einsätze
            elif action == "check":
                logger.debug(f"Spieler {state.current_player} checkt")

            # Unbekannte Aktion
            else:
                logger.warning(
                    f"Unbekannte Aktion '{action}', wird als check behandelt"
                )

            # Aktion zur Historie hinzufügen
            new_state.action_history.append(action)

            # Zum nächsten Spieler wechseln
            new_state.current_player = self._get_next_player(new_state)

            # Prüfen, ob eine neue Spielrunde beginnt (alle haben gecallt oder gefoldet)
            self._check_for_round_advancement(new_state)

        except Exception as e:
            logger.error(f"Fehler beim Anwenden der Aktion {action}: {e}")
            # Fallback: Zustand minimal ändern, aber Fehler zur Historie hinzufügen
            new_state.action_history.append(f"{action}_failed")
            # Trotzdem zum nächsten Spieler wechseln
            new_state.current_player = (
                new_state.current_player + 1
            ) % new_state.n_players

        return new_state

    def _check_for_round_advancement(self, state: GameState) -> None:
        """
        Prüft, ob eine neue Spielrunde beginnt und aktualisiert den Zustand entsprechend.

        Dies ist eine vereinfachte Implementierung - in einer vollständigen Version würde
        hier auch die Verteilung neuer Community Cards behandelt werden.

        Args:
            state (GameState): Der zu prüfende und ggf. zu aktualisierende Spielzustand
        """
        # Prüfen, ob alle aktiven Spieler den gleichen Einsatz haben oder gefoldet haben
        active_bets = [
            bet
            for player, bet in enumerate(state.bets)
            if state.active_players[player]
        ]

        if active_bets and all(bet == active_bets[0] for bet in active_bets):
            # Alle aktiven Spieler haben den gleichen Einsatz - Runde kann voranschreiten
            current_round = state.round_name

            # Übergang zur nächsten Runde
            if current_round == "preflop":
                state.round_name = "flop"
            elif current_round == "flop":
                state.round_name = "turn"
            elif current_round == "turn":
                state.round_name = "river"
            elif current_round == "river":
                state.round_name = "showdown"

            logger.debug(
                f"Runde wechselt von {current_round} zu {state.round_name}"
            )

    def _get_next_player(self, state: GameState) -> int:
        """
        Ermittelt den nächsten aktiven Spieler.

        Diese Methode bestimmt den nächsten Spieler, der am Zug ist, unter Berücksichtigung
        von Spielern, die bereits gefoldet haben (nicht mehr aktiv sind).

        Args:
            state (GameState): Aktueller Spielzustand

        Returns:
            int: Index des nächsten aktiven Spielers

        Notes:
            Wenn nur noch ein Spieler aktiv ist, wird dieser zurückgegeben.
            Wenn keine Spieler aktiv sind (ungewöhnlicher Fall), wird der nächste Index zurückgegeben.
        """
        # Sicherheitsprüfung für leere Spielerlisten
        if not state.active_players or state.n_players <= 0:
            return 0

        # Nächsten Spieler im Uhrzeigersinn bestimmen
        next_player = (state.current_player + 1) % state.n_players

        # Wenn nur noch ein oder kein Spieler aktiv ist, keine Schleife notwendig
        active_count = sum(state.active_players)
        if active_count <= 1:
            # Finde den einzigen aktiven Spieler oder gib einfach den nächsten zurück
            if active_count == 0:
                return next_player
            else:
                # Konvertiere zu Liste, falls es sich um ein NumPy-Array handelt
                active_list = (
                    list(state.active_players)
                    if hasattr(state.active_players, "tolist")
                    else state.active_players
                )
                try:
                    return active_list.index(True)
                except (ValueError, TypeError):
                    # Fallback bei Fehler
                    logger.warning("Fehler beim Finden des aktiven Spielers")
                    return next_player

        # Überspringe nicht-aktive Spieler (gefoldete Spieler)
        original_next = next_player
        max_iterations = state.n_players  # Verhindert Endlosschleife
        iteration_count = 0

        while (
            not state.active_players[next_player]
            and iteration_count < max_iterations
        ):
            next_player = (next_player + 1) % state.n_players
            iteration_count += 1

        # Fallback bei Problemen
        if iteration_count >= max_iterations:
            logger.warning(
                f"Konnte keinen aktiven Spieler nach {max_iterations} Iterationen finden"
            )
            return original_next

        return next_player

    def get_strategy(
        self, info_set: str, legal_actions: List[str]
    ) -> Dict[str, float]:
        """
        Ermittelt die aktuelle Strategie für ein Informations-Set mittels Regret Matching.

        Regret Matching ist eine Technik, bei der Aktionen proportional zu ihren
        positiven Bedauernswerten (Regrets) gewählt werden. Dies ist ein zentraler
        Bestandteil des CFR-Algorithmus.

        Args:
            info_set (str): Informations-Set-String, der den Spielzustand für den Spieler beschreibt
            legal_actions (List[str]): Liste der erlaubten Aktionen in diesem Zustand

        Returns:
            Dict[str, float]: Dictionary mit Wahrscheinlichkeiten für jede Aktion
        """
        # Sicherheitsprüfung für leere Aktionslisten
        if not legal_actions:
            logger.warning(f"Keine legalen Aktionen für {info_set}")
            return {}

        # Besuchszähler erhöhen (für spätere Auswertungen möglich)
        self._info_set_visit_count[info_set] += 1

        regrets = self.regret_sum[info_set]

        # Positive Regrets berechnen (nur Bedauern > 0 wird berücksichtigt)
        positive_regrets: Dict[str, float] = {}
        regret_sum: float = 0.0

        for action in legal_actions:
            # Wir maximieren mit 0, um nur positive Regrets zu berücksichtigen
            positive_regrets[action] = max(regrets.get(action, 0.0), 0.0)
            regret_sum += positive_regrets[action]

        # Strategie erstellen
        strategy: Dict[str, float] = {}

        if regret_sum > 0.0:
            # Regret Matching: Wahrscheinlichkeit proportional zum positiven Regret
            for action in legal_actions:
                strategy[action] = positive_regrets[action] / regret_sum
        else:
            # Gleichverteilte Zufallsstrategie, wenn alle Regrets ≤ 0 sind
            uniform_prob = 1.0 / len(legal_actions)
            for action in legal_actions:
                strategy[action] = uniform_prob

        # Exploration einmischen (ε-Mischung mit Uniformverteilung)
        if self.exploration > 0.0:
            uniform_prob = 1.0 / len(legal_actions)
            for a in legal_actions:
                strategy[a] = (1 - self.exploration) * strategy[a] + self.exploration * uniform_prob

        # Aktuelle Strategie für dieses Informations-Set speichern
        for action in legal_actions:
            self.strategy[info_set][action] = strategy[action]

        return strategy

    def update_strategy_from_regrets(self) -> None:
        """
        Aktualisiert die aktuelle Strategie basierend auf kumulierten Regrets.

        Diese Methode existiert für die Kompatibilität mit der Interface-Definition.
        Die eigentliche Aktualisierung erfolgt in der get_strategy-Methode, die bei
        jedem Zugriff auf die Strategie eines Informations-Sets aufgerufen wird.

        In einer komplexeren Implementierung könnte hier eine Batch-Aktualisierung
        aller Strategien erfolgen.
        """
        # Die Strategieaktualisierung erfolgt bedarfsgesteuert in get_strategy
        # Diese Methode ist ein Platzhalter für erweiterte Implementierungen

    def get_average_strategy(self) -> Dict[str, Dict[str, float]]:
        """
        Berechnet die durchschnittliche Strategie über alle CFR-Iterationen.

        Die durchschnittliche Strategie konvergiert gegen eine Nash-Gleichgewichtsstrategie
        und wird für die finale Entscheidungsfindung verwendet. Sie wird berechnet,
        indem die kumulierte Strategiesumme für jedes Informations-Set normalisiert wird.

        Returns:
            Dict[str, Dict[str, float]]: Dictionary mit durchschnittlicher Strategie für
                                        jedes Informations-Set
        """
        avg_strategy: Dict[str, Dict[str, float]] = {}

        # Für jedes Informations-Set, das während des Trainings besucht wurde
        for info_set in self.strategy_sum:
            strategy_sum = self.strategy_sum[info_set]

            # Normalisierungsfaktor berechnen
            total_sum = sum(strategy_sum.values())

            if total_sum > 0.0:
                # Normalisierte durchschnittliche Strategie berechnen
                avg_strategy[info_set] = {
                    action: prob / total_sum
                    for action, prob in strategy_sum.items()
                }

                # Sicherstellen, dass die Wahrscheinlichkeiten zu 1 summieren
                # (kann bei Rundungsfehlern abweichen)
                actions = list(avg_strategy[info_set].keys())
                probabilities = list(avg_strategy[info_set].values())
                prob_sum = sum(probabilities)

                if abs(prob_sum - 1.0) > 0.001:  # Toleranz für Rundungsfehler
                    logger.debug(
                        f"Renormalisiere Strategie für {info_set}, Sum war {prob_sum:.6f}"
                    )
                    # Renormalisieren
                    for action in actions:
                        avg_strategy[info_set][action] /= prob_sum
            else:
                # Gleichverteilte Strategie falls keine Daten
                actions = list(strategy_sum.keys())
                if actions:
                    uniform_prob = 1.0 / len(actions)
                    avg_strategy[info_set] = {
                        action: uniform_prob for action in actions
                    }
                    logger.debug(
                        f"Gleichverteilte Strategie für {info_set} mit {len(actions)} Aktionen"
                    )

        logger.info(
            f"Durchschnittliche Strategie für {len(avg_strategy)} Informations-Sets berechnet"
        )
        return avg_strategy


def run_long_diagnostic_training(
    iterations: int = 50000,
    checkpoint_interval: int = 5000,
    seed: Optional[int] = None,
    **trainer_kwargs: Any
) -> Dict[str, Any]:
    """Führt ein längeres CFR-Training im diagnostic_mode durch und speichert Checkpoints.

    Args:
        iterations: Gesamtanzahl Iterationen (Standard 50k)
        checkpoint_interval: Intervall für Strategie-Checkpoints
        seed: Optionaler Zufallssamen
        **trainer_kwargs: Zusätzliche Parameter für CFRTrainer

    Returns:
        Ergebnis-Dictionary des Trainings (siehe CFRTrainer.train_cfr)
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    # Minimalen Startzustand anlegen (vereinfachte Annahme: Funktion create_initial_state existiert)
    try:
        from .game import create_initial_state  # type: ignore
        state = create_initial_state()
    except Exception:
        # Fallback: Minimaler GameState – GameState.__init__ akzeptiert kein n_players/history direkt
        state = GameState(  # type: ignore
            player_cards=[("AH", "KD"), ("QS", "JC")],
            community_cards=[],
            pot=0.0,
            bets=[0.0, 0.0],
            active_players=[True, True],
            current_player=0,
            round_name="preflop",
            action_history=[],
        )
    trainer = CFRTrainer(
        diagnostic_mode=True,
        enable_pruning=False,
        use_node_budget=False,
        enable_regret_discount=False,
        enable_small_regret_boost=False,
        **trainer_kwargs,
    )
    result = trainer.train_cfr(state, num_iterations=iterations)
    # Zusätzliche Checkpoint-Dateien sind bereits geschrieben; hier optional Zusammenfassung
    logger.info(
        f"Long Diagnostic Training abgeschlossen: {iterations} Iterationen, {len(result['average_strategy'])} Info-Sets"
    )
    return result


class SimplifiedCFRAgent:
    """
    Vereinfachter CFR-Agent für die Entscheidungsfindung beim Poker.

    Diese Klasse implementiert einen Agenten, der auf Basis der gelernten CFR-Strategie
    Entscheidungen trifft oder auf eine heuristische Strategie zurückgreift, wenn keine
    gelernte Strategie für die aktuelle Situation verfügbar ist.

    Der Agent unterstützt:
    1. Entscheidungsfindung basierend auf der CFR-Strategie
    2. Fallback auf eine heuristische Strategie bei unbekannten Situationen
    3. Bewertung von Pokerhänden für heuristische Entscheidungen
    """

    def __init__(
        self,
        strategy: Optional[Dict[str, Dict[str, float]]] = None,
        use_abstract_info: bool = True,
        info_set_transform: Optional[Callable[[GameState], str]] = None,
    ) -> None:
        """
        Initialisiert den CFR-Agenten.

        Args:
            strategy (Optional[Dict[str, Dict[str, float]]]): Dictionary mit der gelernten
                                                             Strategie für verschiedene
                                                             Informations-Sets
        """
        # Strategie initialisieren (leeres Dictionary, wenn None übergeben wurde)
        self.strategy: Dict[str, Dict[str, float]] = strategy or {}
        self.use_abstract_info: bool = use_abstract_info
        self.info_set_transform = info_set_transform

        # Hand-Evaluator für die heuristische Strategie initialisieren
        self.hand_evaluator = HandEvaluator()

        # Anzahl der bekannten Informations-Sets loggen
        info_set_count = len(self.strategy)
        logger.info(
            f"CFR-Agent mit {info_set_count} Informations-Sets initialisiert"
        )

        # Statistik für die Strategieauswahl initialisieren
        self._stats = {
            "cfr_decisions": 0,
            "heuristic_decisions": 0,
            "total_decisions": 0,
        }

    def get_action(self, game_state: GameState) -> str:
        """
        Ermittelt die beste Aktion für den aktuellen Spielzustand.

        Verwendet die gelernte CFR-Strategie oder fällt auf eine Heuristik zurück,
        wenn keine gelernte Strategie für das aktuelle Informations-Set existiert.

        Args:
            game_state (GameState): Aktueller Spielzustand mit allen relevanten Informationen

        Returns:
            str: Gewählte Aktion als String ('fold', 'check', 'call', 'raise')

        Raises:
            Exception: Alle Ausnahmen werden abgefangen und führen zur Verwendung einer Fallback-Aktion
        """
        try:
            # Statistik aktualisieren
            self._stats["total_decisions"] += 1

            # Informations-Set und erlaubte Aktionen ermitteln
            # Wähle Schlüssel (roh vs. abstrakt) passend zur Trainingsstrategie
            if self.use_abstract_info:
                try:
                    info_set = (
                        self.info_set_transform(game_state)
                        if self.info_set_transform is not None
                        else get_abstract_info_set(game_state)
                    )
                except Exception:
                    info_set = game_state.info_set
            else:
                info_set = game_state.info_set
            legal_actions = game_state.get_legal_actions()

            if not legal_actions:
                logger.warning(
                    f"Keine legalen Aktionen für {info_set}, verwende 'check' als Fallback"
                )
                return "check"

            # Strategie Lookup (exakt -> 3er-Prefix -> Handklasse+Runde -> nur Runde)
            action_probs = None
            direct_hit = False
            prefix_hit = False
            tier2_hit = False
            tier3_hit = False
            if info_set in self.strategy:
                action_probs = self.strategy[info_set]
                direct_hit = True
            else:
                parts = info_set.split("|")
                # 1) 3er-Prefix: hand_class|board_type|round
                if len(parts) >= 3:
                    prefix3 = "|".join(parts[:3])
                    candidates = [k for k in self.strategy.keys() if k.startswith(prefix3)]
                    if candidates:
                        best = max(candidates, key=lambda k: sum(self.strategy[k].values()))
                        action_probs = self.strategy[best]
                        info_set = best
                        prefix_hit = True
                # 2) Handklasse + Runde (ignoriert Board- und Spieleranzahl-Buckets)
                if action_probs is None and len(parts) >= 3:
                    hand_cls, round_name = parts[0], parts[2]
                    cand2 = []
                    for k in self.strategy.keys():
                        kp = k.split("|")
                        if len(kp) >= 3 and kp[0] == hand_cls and kp[2] == round_name:
                            cand2.append(k)
                    if cand2:
                        best = max(cand2, key=lambda k: sum(self.strategy[k].values()))
                        action_probs = self.strategy[best]
                        info_set = best
                        tier2_hit = True
                # 3) Nur Runde matchen (grober Fallback)
                if action_probs is None and len(parts) >= 3:
                    round_name = parts[2]
                    cand3 = []
                    for k in self.strategy.keys():
                        kp = k.split("|")
                        if len(kp) >= 3 and kp[2] == round_name:
                            cand3.append(k)
                    if cand3:
                        best = max(cand3, key=lambda k: sum(self.strategy[k].values()))
                        action_probs = self.strategy[best]
                        info_set = best
                        tier3_hit = True
            if action_probs is not None:
                # Nur Aktionen berücksichtigen, die sowohl in der Strategie als auch legal sind
                valid_actions = [a for a in action_probs if a in legal_actions]

                if valid_actions:
                    # Wahrscheinlichkeiten für die gültigen Aktionen extrahieren
                    valid_probs = [action_probs[a] for a in valid_actions]

                    # Wahrscheinlichkeiten normalisieren
                    total_prob = sum(valid_probs)
                    if total_prob > 0:
                        valid_probs = [p / total_prob for p in valid_probs]

                        # Aktion basierend auf den Wahrscheinlichkeiten auswählen
                        chosen_action = random.choices(
                            valid_actions, weights=valid_probs, k=1
                        )[0]

                        # Statistik aktualisieren und Aktion zurückgeben
                        if direct_hit:
                            self._stats["cfr_decisions"] += 1
                        elif prefix_hit or tier2_hit or tier3_hit:
                            self._stats.setdefault("prefix_fallback_decisions", 0)
                            self._stats["prefix_fallback_decisions"] += 1
                        logger.debug(
                            f"CFR-Strategie für {info_set}: {chosen_action} "
                            + f"({action_probs.get(chosen_action, 0):.2f})"
                        )
                        return chosen_action

            # Fallback zur Heuristik
            self._stats["heuristic_decisions"] += 1
            logger.debug(f"Keine passende CFR-Strategie für {info_set}, verwende Heuristik")
            return self._get_heuristic_action(game_state)

        except Exception as e:
            # Robustes Fehlerhandling - immer eine gültige Aktion zurückgeben
            logger.error(f"Fehler bei der Aktionsauswahl: {e}")

            # Sicherer Fallback: Check oder Fold
            if "check" in game_state.get_legal_actions():
                return "check"
            elif "fold" in game_state.get_legal_actions():
                return "fold"
            else:
                # Letzte Chance: erste verfügbare Aktion
                available_actions = game_state.get_legal_actions()
                return available_actions[0] if available_actions else "check"

    def _get_heuristic_action(self, game_state: GameState) -> str:
        """
        Wählt eine Aktion basierend auf einer einfachen Heuristik.

        Die Heuristik berücksichtigt die Handstärke des Spielers und die aktuelle Spielrunde:
        - Starke Hand (>0.8): Aggressives Spiel (raise/call)
        - Mittlere Hand (>0.5): Vorsichtiges Spiel (call/check)
        - Schwache Hand (<0.5): Defensives Spiel (check/fold)

        Zusätzlich werden die Spielrunde und der Pot für die Entscheidung berücksichtigt.

        Args:
            game_state (GameState): Aktueller Spielzustand mit allen Informationen

        Returns:
            str: Heuristisch gewählte Aktion ('fold', 'check', 'call', oder 'raise')

        Raises:
            Exception: Alle Ausnahmen werden abgefangen und führen zu einer sicheren Fallback-Aktion
        """
        legal_actions = game_state.get_legal_actions()

        # Sicherstellen, dass legale Aktionen verfügbar sind
        if not legal_actions:
            logger.warning(
                "Keine legalen Aktionen verfügbar für heuristische Strategie"
            )
            return "check"  # Fallback

        try:
            # Spielkontext extrahieren
            current_player_idx = game_state.current_player

            # Sicherstellen, dass der Spielerindex gültig ist
            if not (0 <= current_player_idx < len(game_state.player_cards)):
                logger.warning(
                    f"Ungültiger Spielerindex {current_player_idx}, verwende defensiven Spielstil"
                )
                return "check" if "check" in legal_actions else "fold"

            # Handstärke evaluieren
            hole_cards = game_state.player_cards[current_player_idx]
            community_cards = game_state.community_cards
            hand_strength = self.hand_evaluator.evaluate_hand_strength(
                hole_cards, community_cards
            )

            # Spielrunde und Pot-Größe berücksichtigen
            round_name = game_state.round_name
            pot_size = game_state.pot

            # Potentiell zu callender Betrag berechnen
            current_bet = max(game_state.bets) if game_state.bets else 0.0
            player_bet = (
                game_state.bets[current_player_idx]
                if current_player_idx < len(game_state.bets)
                else 0.0
            )
            to_call = max(0.0, current_bet - player_bet)

            # Pot-Odds berechnen (vereinfacht)
            pot_odds = (
                to_call / (pot_size + to_call)
                if (pot_size + to_call) > 0
                else 0.0
            )

            logger.debug(
                f"Heuristische Bewertung: Handstärke={hand_strength:.2f}, "
                + f"Runde={round_name}, Pot={pot_size}, PotOdds={pot_odds:.2f}"
            )

            # Entscheidungslogik basierend auf Hand, Runde und Pot

            # Sehr starke Hand - Aggressiv spielen
            if hand_strength > 0.8:
                if round_name in [
                    "river",
                    "turn",
                ]:  # Später im Spiel noch aggressiver
                    if "raise" in legal_actions:
                        return "raise"
                    elif "call" in legal_actions:
                        return "call"
                    else:
                        return "check"
                else:  # Früher im Spiel etwas vorsichtiger
                    if (
                        "raise" in legal_actions and random.random() > 0.3
                    ):  # 70% Raise
                        return "raise"
                    elif "call" in legal_actions:
                        return "call"
                    else:
                        return "check"

            # Gute Hand - Semi-aggressiv spielen
            elif hand_strength > 0.65:
                if pot_odds < hand_strength:  # Positive erwartete Rendite
                    if "call" in legal_actions:
                        return "call"
                    elif "check" in legal_actions:
                        return "check"
                    elif "raise" in legal_actions:
                        return "raise"
                    else:
                        return "fold"
                else:
                    if "check" in legal_actions:
                        return "check"
                    else:
                        return "fold"

            # Mittlere Hand - Vorsichtiges Spiel
            elif hand_strength > 0.5:
                if round_name == "preflop":  # Preflop etwas aggressiver
                    if "call" in legal_actions:
                        return "call"
                    else:
                        return "check"
                else:
                    if pot_odds < hand_strength and "call" in legal_actions:
                        return "call"
                    elif "check" in legal_actions:
                        return "check"
                    else:
                        return "fold"

            # Schwache Hand - Defensives Spiel
            else:
                if "check" in legal_actions:
                    return "check"
                elif (
                    pot_odds < hand_strength * 0.8 and "call" in legal_actions
                ):
                    # Gelegentlich auch mit schwacher Hand callen, wenn die Pot Odds gut sind
                    return "call"
                else:
                    return (
                        "fold" if "fold" in legal_actions else legal_actions[0]
                    )

        except Exception as e:
            logger.error(f"Fehler bei der heuristischen Aktionsauswahl: {e}")

            # Sicherer Fallback bei Fehlern - vorsichtiges Spielen
            if "check" in legal_actions:
                return "check"
            elif "fold" in legal_actions:
                return "fold"
            else:
                # Letzte Option: erste verfügbare Aktion
                return legal_actions[0]


class HandEvaluator:
    """
    Vereinfachter Hand-Evaluator für CFR.

    Diese Klasse bewertet die Stärke von Pokerhänden auf einer Skala von 0 bis 1.
    Die Bewertung berücksichtigt grundlegende Faktoren wie Paare, Drillinge, Vierlinge,
    Flushs, Straßen und hohe Karten, ist aber vereinfacht im Vergleich zu einer
    vollständigen Poker-Hand-Evaluierung.

    Attributes:
        rank_map (Dict[str, int]): Mapping von Bildkarten zu numerischen Werten
    """

    def __init__(self) -> None:
        """
        Initialisiert den Hand-Evaluator mit dem Ranking-Mapping.
        """
        # Mapping von Kartenwerten zu numerischen Rängen
        self.rank_map: Dict[str, int] = {
            "T": 10,
            "J": 11,
            "Q": 12,
            "K": 13,
            "A": 14,
        }

    def evaluate_hand_strength(
        self, hole_cards: Tuple[str, str], community_cards: List[str]
    ) -> float:
        """
        Bewertet die Handstärke auf einer Skala von 0 bis 1.

        Die Bewertung erfolgt basierend auf verschiedenen Poker-Hand-Kombinationen:
        - 0.0-0.2: Schwache Hand (hohe Karten)
        - 0.2-0.4: Ein Paar
        - 0.4-0.6: Zwei Paare oder Drilling
        - 0.6-0.8: Straight, Flush, Full House
        - 0.8-1.0: Vierling, Straight Flush, Royal Flush

        Args:
            hole_cards (Tuple[str, str]): Tuple mit den beiden Hole-Karten des Spielers
            community_cards (List[str]): Liste der Gemeinschaftskarten

        Returns:
            float: Handstärke als Wert zwischen 0 und 1
        """
        # Defensive Prüfung der Eingaben
        if not hole_cards or len(hole_cards) != 2:
            logger.warning(f"Ungültige Hole Cards: {hole_cards}")
            return 0.5  # Neutraler Wert bei ungültigen Daten

        # Karten zusammenfassen
        all_cards = list(hole_cards) + community_cards

        # Mindestanzahl an Karten prüfen
        if len(all_cards) < 2:
            return 0.5  # Neutral bei unzureichenden Daten

        # Karten in Ränge und Farben aufteilen
        ranks: List[int] = []
        suits: List[str] = []

        for card in all_cards:
            # Ungültige Karten überspringen
            if not card or not isinstance(card, str) or len(card) < 2:
                continue

            try:
                # Karte in Rang und Farbe aufteilen
                if (
                    card[-1] in "HDCS"
                ):  # Gültige Farben: Herz, Karo, Kreuz, Pik
                    suit = card[-1]
                    rank_str = card[:-1]

                    # Umwandlung des Rangs in numerischen Wert
                    if rank_str.isdigit():
                        rank = int(rank_str)
                        # Nur gültige Kartenränge 2-10 zulassen
                        if 2 <= rank <= 10:
                            ranks.append(rank)
                            suits.append(suit)
                    else:
                        # Bildkarten und Ass
                        rank = self.rank_map.get(rank_str.upper(), 0)
                        if rank > 0:
                            ranks.append(rank)
                            suits.append(suit)
                else:
                    logger.debug(
                        f"Karte mit ungültiger Farbe ignoriert: {card}"
                    )

            except (ValueError, IndexError) as e:
                logger.warning(
                    f"Fehler beim Verarbeiten der Karte {card}: {e}"
                )

        # Bei zu wenigen gültigen Karten neutral bewerten
        if len(ranks) < 2:
            return 0.5

        # Zähle Paare, Drillinge, etc.
        rank_counts: Dict[int, int] = {}
        for rank in ranks:
            rank_counts[rank] = rank_counts.get(rank, 0) + 1

        # Bestimme die höchste Anzahl gleicher Karten und die höchste Karte
        max_count = max(rank_counts.values()) if rank_counts else 1
        high_card = max(ranks) if ranks else 0

        # Bestimme die Anzahl von Paaren (ohne Drillinge/Vierlinge)
        pairs_count = sum(1 for count in rank_counts.values() if count == 2)

        # Prüfung auf Straight (5 aufeinanderfolgende Karten)
        has_straight = self._check_straight(ranks)

        # Prüfung auf Flush (5+ Karten derselben Farbe)
        suit_counts: Dict[str, int] = {}
        for suit in suits:
            suit_counts[suit] = suit_counts.get(suit, 0) + 1

        has_flush = any(count >= 5 for count in suit_counts.values())
        flush_draw = not has_flush and any(
            count >= 4 for count in suit_counts.values()
        )

        # Handstärke berechnen - Basiswert
        strength: float = 0.0

        # Kombinationen bewerten

        # Royal oder Straight Flush
        if has_straight and has_flush:
            if high_card == 14:  # Mit Ass
                strength = 1.0  # Royal Flush
            else:
                strength = 0.9  # Straight Flush

        # Vierling
        elif max_count >= 4:
            strength = 0.85

        # Full House (Drilling + Paar)
        elif max_count == 3 and pairs_count >= 1:
            strength = 0.75

        # Flush
        elif has_flush:
            strength = 0.7

        # Straight
        elif has_straight:
            strength = 0.65

        # Drilling
        elif max_count == 3:
            strength = 0.5

        # Zwei Paare
        elif pairs_count >= 2:
            strength = 0.4

        # Ein Paar
        elif pairs_count == 1:
            strength = 0.3 + (high_card - 2) / 48.0  # Bonus für hohes Paar

        # Nur hohe Karten
        else:
            strength = 0.1 + (high_card - 2) / 24.0  # Bonus für hohe Karte

        # Zusätzliche Anpassungen

        # Bonus für Draw-Hände
        if flush_draw:
            strength += 0.05

        # Bonus für hohe Karten (v.a. in frühen Runden wichtig)
        if high_card >= 13:  # K oder A
            strength += 0.05

        # Endwert auf gültigen Bereich beschränken
        return max(0.0, min(strength, 1.0))

    def _check_straight(self, ranks: List[int]) -> bool:
        """
        Prüft, ob die gegebenen Kartenränge eine Straße bilden.

        Eine Straße besteht aus 5 aufeinanderfolgenden Kartenrängen.

        Args:
            ranks (List[int]): Liste von Kartenrängen

        Returns:
            bool: True wenn eine Straße vorhanden ist, sonst False
        """
        if not ranks or len(ranks) < 5:
            return False

        # Duplikate entfernen und sortieren
        unique_ranks = sorted(set(ranks))

        # Spezialfall A-5 Straight (A kann niedrig sein)
        if set([2, 3, 4, 5, 14]).issubset(set(unique_ranks)):
            return True

        # Normale Straights prüfen
        for i in range(len(unique_ranks) - 4):
            if unique_ranks[i : i + 5] == list(
                range(unique_ranks[i], unique_ranks[i] + 5)
            ):
                return True

        return False


def create_sample_game_state(num_players: int = 2) -> GameState:
    """
    Erstellt einen Beispiel-Spielzustand für Tests und Demonstrationen.

    Generiert einen zufälligen aber konsistenten Spielzustand mit der angegebenen
    Anzahl von Spielern, zufälligen Hole Cards und einem Flop. Der Seed wird
    festgelegt, um reproduzierbare Ergebnisse zu erhalten.

    Args:
        num_players (int): Anzahl der Spieler (Standard: 2, Wertebereich: 2-10)

    Returns:
        GameState: Ein GameState-Objekt mit simulierten Daten

    Raises:
        ValueError: Wird abgefangen, wenn die Anzahl der Spieler ungültig ist
    """
    # Eingabevalidierung
    if num_players < 2:
        logger.warning(
            f"Zu wenige Spieler angegeben: {num_players}. Verwende 2."
        )
        num_players = 2
    elif num_players > 10:
        logger.warning(
            f"Zu viele Spieler angegeben: {num_players}. Verwende 10."
        )
        num_players = 10

    # Verfügbare Karten im Standard-Deck
    cards = [
        "2H",
        "3H",
        "4H",
        "5H",
        "6H",
        "7H",
        "8H",
        "9H",
        "TH",
        "JH",
        "QH",
        "KH",
        "AH",
        "2D",
        "3D",
        "4D",
        "5D",
        "6D",
        "7D",
        "8D",
        "9D",
        "TD",
        "JD",
        "QD",
        "KD",
        "AD",
        "2C",
        "3C",
        "4C",
        "5C",
        "6C",
        "7C",
        "8C",
        "9C",
        "TC",
        "JC",
        "QC",
        "KC",
        "AC",
        "2S",
        "3S",
        "4S",
        "5S",
        "6S",
        "7S",
        "8S",
        "9S",
        "TS",
        "JS",
        "QS",
        "KS",
        "AS",
    ]

    # Seed für Reproduzierbarkeit setzen
    random.seed(42)

    player_cards: List[Tuple[str, str]] = []
    used_cards: Set[str] = set()

    try:
        # Hole Cards für jeden Spieler generieren
        for i in range(num_players):
            hole_cards = []
            for j in range(2):
                available_cards = [c for c in cards if c not in used_cards]
                if not available_cards:
                    logger.error(
                        "Nicht genügend Karten für alle Spieler verfügbar"
                    )
                    # Fallback: Verwende bereits genutzte Karten
                    card = random.choice(cards)
                else:
                    card = random.choice(available_cards)

                hole_cards.append(card)
                used_cards.add(card)

            player_cards.append(tuple(hole_cards))

        # Flop (3 Gemeinschaftskarten) generieren
        community_cards = []
        for i in range(3):
            available_cards = [c for c in cards if c not in used_cards]
            if not available_cards:
                logger.error("Nicht genügend Karten für den Flop verfügbar")
                break

            card = random.choice(available_cards)
            community_cards.append(card)
            used_cards.add(card)

        # Realistische Einsätze generieren
        pot = 30.0

        # In einem echten Spiel haben alle Spieler unterschiedliche Einsätze
        if num_players == 2:
            bets = [10.0, 20.0]  # Small Blind, Big Blind
        else:
            # Für mehr als 2 Spieler ein realistischeres Szenario erstellen
            bets = [0.0] * num_players
            bets[0] = 5.0  # Small Blind
            bets[1] = 10.0  # Big Blind

            # Einige Spieler haben gecallt, erhöht etc.
            for i in range(2, num_players):
                if random.random() > 0.3:  # 70% Call-Wahrscheinlichkeit
                    bets[i] = 10.0  # Call
                else:
                    bets[i] = 0.0  # Noch nicht agiert oder gefoldet

        # Aktive Spieler definieren (manche haben möglicherweise bereits gefoldet)
        active_players = [True] * num_players

        # GameState erstellen
        game_state = GameState(
            player_cards=player_cards,
            community_cards=community_cards,
            pot=pot,
            bets=bets,
            active_players=active_players,
            current_player=0,
            round_name="flop",
            action_history=[
                "sb",
                "bb",
                "call",
                "call",
            ],  # Realistische Aktionshistorie
        )

        logger.debug(
            f"Beispiel-Spielzustand erstellt mit {num_players} Spielern und {len(community_cards)} Community Cards"
        )
        return game_state

    except Exception as e:
        logger.error(f"Fehler beim Erstellen des Spielzustands: {e}")
        # Minimaler Fallback-Zustand bei Fehlern
        return GameState(
            player_cards=[("AH", "KH"), ("QS", "JS")],
            community_cards=["TD", "9D", "8D"],
            pot=20.0,
            bets=[10.0, 10.0],
            active_players=[True, True],
            current_player=0,
            round_name="flop",
            action_history=["check", "check"],
        )
def create_diversified_start_states(
    num_players: int = 2,
    n_states: int = 12,
    include_late_rounds: bool = True,
    seed: Optional[int] = 42,
) -> List[GameState]:
    """Erzeugt diversifizierte Startzustände für Multi-State-CFR.

    Dimensionen:
      - Runde: preflop/flop/turn/(optional river)
      - Potgröße: klein/mittel/groß
      - Boardtextur: trocken / draw-lastig / paired
      - Spieleraktivität: alle aktiv oder 1 gefoldet (wenn >2 Spieler)
    """
    if seed is not None:
        random.seed(seed)

    rounds = ["preflop", "flop", "turn"] + (["river"] if include_late_rounds else [])
    pot_sizes = [10.0, 40.0, 120.0]
    board_textures = [
        ("dry", ["AH", "7C", "2D"]),
        ("draw", ["9H", "TH", "2H"]),
        ("paired", ["8S", "8D", "3C"]),
    ]
    full_deck = [r + s for r in "23456789TJQKA" for s in "HDCS"]

    def sample_holes(deck_local: List[str]) -> List[Tuple[str, str]]:
        random.shuffle(deck_local)
        res: List[Tuple[str, str]] = []
        for _ in range(num_players):
            if len(deck_local) < 2:
                break
            c1 = deck_local.pop()
            c2 = deck_local.pop()
            res.append((c1, c2))
        return res

    states: List[GameState] = []
    attempts = 0
    while len(states) < n_states and attempts < n_states * 5:
        attempts += 1
        round_name = random.choice(rounds)
        pot = random.choice(pot_sizes)
        texture_name, board_cards = random.choice(board_textures)

        if round_name == "preflop":
            community = []
        elif round_name == "flop":
            community = board_cards[:3]
        elif round_name == "turn":
            extras = [c for c in full_deck if c not in board_cards]
            community = board_cards[:3] + random.sample(extras, 1)
        else:  # river
            extras = [c for c in full_deck if c not in board_cards]
            community = board_cards[:3] + random.sample(extras, 2)

        deck_local = [c for c in full_deck if c not in community]
        holes = sample_holes(deck_local)
        if len(holes) < num_players:
            continue

        base_bet = pot / max(1, num_players)
        bets = [base_bet * random.choice([0.0, 0.25, 0.5, 1.0]) for _ in range(num_players)]
        active_players = [True] * num_players
        if num_players > 2 and random.random() < 0.3:
            active_players[random.randrange(num_players)] = False

        st = GameState(
            player_cards=holes,
            community_cards=community,
            pot=pot,
            bets=bets,
            active_players=active_players,
            current_player=random.randrange(num_players),
            round_name=round_name,
            action_history=["init", f"tx:{texture_name}"],
        )
        try:
            st.__post_init__()
        except Exception:
            pass
        states.append(st)

    return states


def train_cfr_from_data(
    poker_data: pd.DataFrame,
    num_iterations: int = 100,
    exploration: float = 0.0,
    multi_state: bool = True,
    min_states_for_multi: int = 3,
) -> Dict[str, Any]:
    """
    Trainiert CFR mit Poker-Simulationsdaten.

    Diese Funktion extrahiert Spielzustände aus den bereitgestellten Poker-Daten
    und trainiert einen CFR-Agenten darauf. Sie unterstützt verschiedene Datenformate
    und kann mit fehlenden oder inkonsistenten Daten umgehen.

    Args:
        poker_data (pd.DataFrame): DataFrame mit Poker-Spieldaten (muss mindestens
                                  'game_id', 'player_id', Kartenspalten enthalten)
        num_iterations (int): Anzahl der CFR-Iterationen (wird ggf. reduziert für bessere Performance)

    Returns:
        Dict[str, Any]: Dictionary mit trainierter CFR-Strategie und Metadaten
    """
    logger.info(
        f"Training CFR anhand von Poker-Daten mit {num_iterations} Iterationen..."
    )

    # Daten-Überprüfung und Zusammenfassung für Debugging
    if poker_data.empty:
        logger.error("Leerer DataFrame, keine Daten zum Training verfügbar")
        return create_simple_cfr_strategy()

    # Datenübersicht für Debugging
    logger.info("Datenüberblick:")
    logger.info(f"  - Spalten: {', '.join(poker_data.columns)}")

    # Identifiziere wichtige Spaltentypen
    card_cols = [
        col
        for col in poker_data.columns
        if any(
            kw in col.lower()
            for kw in ["card", "hole", "flop", "turn", "river"]
        )
    ]
    player_cols = [
        col
        for col in poker_data.columns
        if any(kw in col.lower() for kw in ["player", "id", "player_id"])
    ]
    game_cols = [
        col
        for col in poker_data.columns
        if any(kw in col.lower() for kw in ["game", "hand", "round", "pot"])
    ]

    if not card_cols:
        logger.error(
            "Keine Kartenspalten in den Daten gefunden - CFR benötigt Karteninformationen"
        )
        return create_simple_cfr_strategy()

    # Zeige ein Beispiel für jede Spaltenart
    if card_cols:
        sample_card_values = {
            col: poker_data[col].iloc[0] if not poker_data[col].empty else None
            for col in card_cols[:3]
        }
        logger.info(f"  - Beispiel Kartenspalten: {sample_card_values}")

    if player_cols:
        sample_player_values = {
            col: poker_data[col].iloc[0] if not poker_data[col].empty else None
            for col in player_cols[:2]
        }
        logger.info(f"  - Beispiel Spielerspalten: {sample_player_values}")

    # Einzigartige Spiele zählen
    if "game_id" in poker_data.columns:
        unique_games = poker_data["game_id"].nunique()
        logger.info(f"  - Einzigartige Spiele: {unique_games}")

    # Eingabevalidierung
    if poker_data is None or poker_data.empty:
        logger.error("Keine Poker-Daten übergeben")
        return create_simple_cfr_strategy()

    # Datendump für Debugging
    logger.debug(
        f"Datenformat: {poker_data.shape}, Spalten: {poker_data.columns.tolist()}"
    )

    # Konfigurationsbrücke: Versuche globale model_config zu laden (falls Umgebung vorhanden)
    actual_iterations = num_iterations
    diagnostic_mode = False
    cfr_conf = {}
    try:
        from src.utils import load_config as _lc  # type: ignore
        _mc = _lc('model_config')
        cfr_conf = _mc.get('cfr', {}) or {}
        # Überschreibe Standardwerte falls vorhanden
        diagnostic_mode = bool(cfr_conf.get('diagnostic_mode', False))
        max_rec_depth_conf = cfr_conf.get('max_recursion_depth')
        if isinstance(max_rec_depth_conf, int):
            max_recursion_depth = max_rec_depth_conf
        else:
            max_recursion_depth = 200
        if 'exploration' in cfr_conf:
            exploration = cfr_conf.get('exploration', exploration)
        if 'exploration_decay' in cfr_conf:
            exploration_decay = cfr_conf.get('exploration_decay')
        else:
            exploration_decay = None
        if 'min_exploration' in cfr_conf:
            min_exploration = cfr_conf.get('min_exploration', 0.0)
        else:
            min_exploration = 0.0
        if 'enable_rm_plus' in cfr_conf:
            enable_rm_plus = cfr_conf.get('enable_rm_plus', True)
        else:
            enable_rm_plus = True
        if 'max_actions_per_node' in cfr_conf:
            max_actions_per_node = cfr_conf.get('max_actions_per_node', 4)
        else:
            max_actions_per_node = 4
        if diagnostic_mode:
            # Lange Läufe kommen aus main via run_long_diagnostic_training; hier nur falls direkt aufgerufen
            long_iter = cfr_conf.get('long_iterations')
            if isinstance(long_iter, int) and long_iter > actual_iterations:
                actual_iterations = long_iter
        logger.info(f"CFR-Konfiguration übernommen: diagnostic_mode={diagnostic_mode} iterations={actual_iterations} rm+={enable_rm_plus}")
    except Exception:
        # Fallback Defaults
        max_recursion_depth = 200
        exploration_decay = None
        min_exploration = 0.0
        enable_rm_plus = True
        max_actions_per_node = 4

    trainer = CFRTrainer(
        max_recursion_depth=max_recursion_depth,
        exploration=exploration,
        exploration_decay=exploration_decay,
        min_exploration=min_exploration,
        enable_rm_plus=enable_rm_plus,
        diagnostic_mode=diagnostic_mode,
        enable_pruning=bool(cfr_conf.get('enable_pruning', False)),
        use_node_budget=bool(cfr_conf.get('use_node_budget', False)),
        max_nodes_per_iteration=cfr_conf.get('max_nodes_per_iteration'),
        max_actions_per_node=max_actions_per_node,
        enable_regret_discount=bool(cfr_conf.get('enable_regret_discount', False)),
        enable_small_regret_boost=bool(cfr_conf.get('enable_small_regret_boost', False)),
        adapt_node_budget=bool(cfr_conf.get('adapt_node_budget', False)),
        adapt_pruning=bool(cfr_conf.get('adapt_pruning', False)),
        save_diagnostics=bool(cfr_conf.get('save_diagnostics', True)),
        use_abstract_info=True,
    )

    # Spielzustände aus Daten erstellen
    game_states: List[GameState] = []

    # Statistik-Counter für Datenqualität
    total_games = 0
    games_with_invalid_cards = 0
    invalid_card_entries = 0
    duplicate_card_conflicts = 0
    states_rejected = 0
    duplicate_repairs = 0
    identical_pair_repairs = 0
    games_insufficient_players = 0

    # Hilfsfunktionen für Kartenvalidierung & Normalisierung
    rank_map = {"1": "A"}  # Einzelnes '1' als Ass interpretieren
    valid_ranks = set(list("23456789TJQKA"))
    valid_suits = set(list("HDCS"))
    card_regex = re.compile(r"^([2-9TJQKA])([HDCS])$")

    def normalize_card_str(raw: str) -> Optional[str]:
        if not raw or str(raw).lower() in ["nan", "none"]:
            return None
        s = str(raw).strip().upper()
        # Unicode-Symbole auf Buchstaben abbilden
        suit_replace = {
            "♥": "H", "♡": "H", "HEARTS": "H",
            "♦": "D", "♢": "D", "DIAMONDS": "D",
            "♣": "C", "♧": "C", "CLUBS": "C",
            "♠": "S", "♤": "S", "SPADES": "S",
        }
        # Falls ausgeschriebenes Format wie 'A OF HEARTS'
        if " OF " in s:
            parts = s.split(" OF ")
            if len(parts) == 2:
                r, su = parts[0], parts[1]
                for k, v in suit_replace.items():
                    if k in su:
                        su = v
                        break
                r = r.replace("10", "T")
                if r in rank_map:
                    r = rank_map[r]
                candidate = f"{r}{su}"
                if card_regex.match(candidate):
                    return candidate
        # Normale Kurzform
        # 10 -> T
        s = s.replace("10", "T")
        # Einzelnes '1' gefolgt von nichts außer evtl. Suit -> A (aber '10' bereits ersetzt)
        if s and s[0] in rank_map and (len(s) == 2):
            s = rank_map[s[0]] + s[1:]
        # Suits ersetzen
        for k, v in suit_replace.items():
            if k in s:
                s = s.replace(k, v)
        # Entferne Nicht-Alpha-Zeichen außer erlaubte
        s = ''.join(ch for ch in s if ch.isalnum())
        if len(s) >= 2:
            r, su = s[0], s[1]
            if r in valid_ranks and su in valid_suits:
                cand = f"{r}{su}"
                if card_regex.match(cand):
                    return cand
        return None

    def validate_unique_cards(hole_cards: List[Tuple[str, str]], community: List[str]) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        seen: Set[str] = set()
        # Hole cards
        for idx, (c1, c2) in enumerate(hole_cards):
            for c in (c1, c2):
                if c in seen:
                    reasons.append(f"Duplicate card {c} zwischen Spielern")
                else:
                    seen.add(c)
        # Community
        for c in community:
            if c in seen:
                reasons.append(f"Duplicate card {c} mit Hole Cards")
            else:
                seen.add(c)
        return (len(reasons) == 0, reasons)

    # Erweiterte Konfigurationsparameter für Datenreparatur & Augmentation
    allow_duplicate_repair = bool(cfr_conf.get('allow_duplicate_repair', True)) if cfr_conf else True
    min_target_states = int(cfr_conf.get('min_target_states', 0) or 0) if cfr_conf else 0
    max_synth_runouts_per_preflop = int(cfr_conf.get('max_synthetic_runouts_per_preflop', 5) or 5) if cfr_conf else 5

    try:
        # Erforderliche Spalten prüfen - erweiterte Validierung
        required_columns = ["game_id"]
        if not all(col in poker_data.columns for col in required_columns):
            missing_cols = [
                col
                for col in required_columns
                if col not in poker_data.columns
            ]
            logger.error(
                f"Erforderliche Spalten fehlen in den Daten: {missing_cols}"
            )
            return create_simple_cfr_strategy()

        # Optionale Sampling-Parameter aus globaler CFR-Konfiguration
        max_rows_cfg = cfr_conf.get('max_training_rows') if 'cfr_conf' in locals() else None
        max_games_cfg = cfr_conf.get('max_games') if 'cfr_conf' in locals() else None
        original_rows = len(poker_data)
        if max_rows_cfg is not None:
            try:
                mr = int(max_rows_cfg)
                if mr > 0 and len(poker_data) > mr:
                    logger.info(f"Reduziere Trainingsdaten: rows {len(poker_data)} -> {mr} (max_training_rows)")
                    poker_data = poker_data.sample(mr, random_state=42)
            except Exception:
                pass

        # Datenvorverarbeitung: Sicherstellen, dass game_id ein gültiger Gruppenindex ist
        poker_data = poker_data.copy()  # Vermeidet Warnungen zur Modifikation
        poker_data["game_id"] = poker_data["game_id"].astype(str)

        # Spiele nach game_id gruppieren
        games = poker_data.groupby("game_id")
        logger.info(f"Anzahl eindeutiger Spiele: {len(games)}")

        # Spaltendetails für Debugging ausgeben
        card_cols = [
            col
            for col in poker_data.columns
            if any(
                kw in col.lower()
                for kw in ["card", "hole", "flop", "turn", "river"]
            )
        ]
        player_cols = [
            col
            for col in poker_data.columns
            if any(kw in col.lower() for kw in ["player", "id", "player_id"])
        ]
        game_cols = [
            col
            for col in poker_data.columns
            if any(
                kw in col.lower() for kw in ["game", "hand", "round", "pot"]
            )
        ]

        logger.debug(f"Gefundene Kartenspalten: {card_cols}")
        logger.debug(f"Gefundene Spielerspalten: {player_cols}")
        logger.debug(f"Gefundene Spielspalten: {game_cols}")
        logger.info(
            f"Beispielzeile: {poker_data.iloc[0][card_cols].to_dict() if card_cols else 'Keine Kartenspalten'}"
        )

        # Spielerzuordnung: Ein Wörterbuch für Spieler-ID zu Lochkarten
        player_card_mapping = {}

        # Für jedes Spiel einen Spielzustand erstellen
        generate_multi_round = bool(cfr_conf.get('generate_multi_round_states', False)) if 'cfr_conf' in locals() else False
        max_round_states_per_game = int(cfr_conf.get('max_round_states_per_game', 4)) if 'cfr_conf' in locals() else 4
        game_counter = 0
        for game_id, game_data in games:
            total_games += 1
            if max_games_cfg is not None:
                try:
                    mg = int(max_games_cfg)
                    if mg > 0 and game_counter >= mg:
                        logger.info(f"Erreiche max_games Limit ({mg}), breche Spiel-Parsing ab")
                        break
                except Exception:
                    pass
            game_counter += 1
            try:
                logger.debug(
                    f"Verarbeite Spiel {game_id} mit {len(game_data)} Aktionen"
                )

                # 1. Spieleranzahl bestimmen
                player_id_columns = [
                    "player_id",
                    "player",
                    "id",
                    "user_id",
                    "userid",
                ]
                player_id_col = None

                # Finde die passende Spieler-ID-Spalte
                for col in player_id_columns:
                    if col in game_data.columns:
                        player_id_col = col
                        logger.debug(f"Verwende Spieler-ID-Spalte: {col}")
                        break

                if player_id_col:
                    # Eindeutige, gültige Spieler-IDs zählen
                    # Konvertiere zu String, um verschiedene Datentypen zu behandeln
                    game_data[player_id_col] = game_data[player_id_col].astype(
                        str
                    )
                    players = game_data[player_id_col].dropna().unique()
                    # Filtere ungültige Werte
                    players = [
                        p
                        for p in players
                        if p and p.lower() not in ["nan", "none", ""]
                    ]
                    num_players = len(players)
                    logger.info(
                        f"Spieleranzahl aus {player_id_col}: {num_players}, IDs: {players}"
                    )
                elif "num_players" in game_data.columns:
                    num_players = int(game_data["num_players"].iloc[0])
                    # Generiere künstliche Spieler-IDs
                    players = [str(i) for i in range(1, num_players + 1)]
                    logger.debug(
                        f"Spieleranzahl aus num_players: {num_players}, generierte IDs: {players}"
                    )
                else:
                    # Fallback: Versuche Spieler aus anderen Spalten zu identifizieren
                    # Hole card Spaltenpaare können auch auf Spieler hindeuten
                    num_players = 2  # Standardwert
                    players = [str(i) for i in range(1, num_players + 1)]
                    logger.debug(
                        f"Keine expliziten Spielerinformationen gefunden, verwende {num_players} Spieler mit IDs: {players}"
                    )

                # 2. Spieler-IDs und Karten extrahieren
                player_cards: List[Tuple[str, str]] = []
                player_card_mapping.clear()  # Zurücksetzen für jedes Spiel

                # Sammle alle Lochkarten für jeden Spieler
                if player_id_col:  # Nutze die gefundene Spieler-ID-Spalte
                    for player_id in players:
                        player_rows = game_data[
                            game_data[player_id_col] == player_id
                        ]

                        if player_rows.empty:
                            logger.debug(
                                f"Keine Daten für Spieler {player_id}"
                            )
                            continue

                        # Versuch 1: Erste Zeile für den Spieler verwenden
                        row = player_rows.iloc[0]

                        # Versuche Lochkarten zu extrahieren
                        hole_cards = _extract_hole_cards_from_row(row)

                        # Versuch 2: Wenn keine Karten gefunden, alle Zeilen des Spielers durchsuchen
                        if not hole_cards:
                            for _, row in player_rows.iterrows():
                                hole_cards = _extract_hole_cards_from_row(row)
                                if hole_cards:
                                    break

                        if hole_cards:
                            # Speichern für diesen Spieler (Rohform vor Normalisierung)
                            player_card_mapping[player_id] = hole_cards
                            logger.info(
                                f"Spieler {player_id}: Rohkarten {hole_cards} gefunden"
                            )
                        else:
                            logger.debug(
                                f"Spieler {player_id}: Keine gültigen Karten gefunden in {len(player_rows)} Zeilen"
                            )

                    # Wenn keine Karten gefunden wurden, versuchen wir, Karten global zu finden
                    if not player_card_mapping and len(players) > 0:
                        logger.info(
                            "Keine Karten nach Spieler-ID gefunden, versuche globale Kartensuche"
                        )

                        # Versuch 3: Sammle alle möglichen Karten im Spiel
                        all_cards = []
                        for _, row in game_data.iterrows():
                            cards = _extract_hole_cards_from_row(row)
                            if cards and cards not in all_cards:
                                all_cards.append(cards)

                        logger.debug(f"Global gefundene Karten: {all_cards}")

                        # Weise die Karten den Spielern zu
                        for i, p_id in enumerate(players):
                            if i < len(all_cards):
                                player_card_mapping[p_id] = all_cards[i]
                                logger.info(
                                    f"Spieler {p_id}: Karten {all_cards[i]} zugewiesen (global)"
                                )
                            else:
                                break

                # Kartenzuweisung validieren und in Liste umwandeln
                if player_card_mapping:
                    # Normalisieren & Validieren der extrahierten Karten
                    normalized_cards: List[Tuple[str, str]] = []
                    normalization_changes = 0
                    identical_pairs_skipped = 0
                    raw_pairs_logged = 0
                    full_deck = [r + s for r in "23456789TJQKA" for s in "HDCS"]
                    used_cards: Set[str] = set()
                    for pc in player_card_mapping.values():
                        raw1 = pc[0] if pc and len(pc) > 0 else None
                        raw2 = pc[1] if pc and len(pc) > 1 else None
                        n1 = normalize_card_str(raw1) if raw1 else None
                        n2 = normalize_card_str(raw2) if raw2 else None
                        if not n1 or not n2:
                            invalid_card_entries += 1
                            logger.debug(f"Verwerfe ungültiges Kartenpaar {pc}")
                            continue
                        if (raw1 != n1) or (raw2 != n2):
                            normalization_changes += 1
                        if n1 == n2:
                            if allow_duplicate_repair:
                                # Repariere identisches Paar indem zweite Karte ersetzt wird
                                candidates = [c for c in full_deck if c != n1 and c not in used_cards]
                                if candidates:
                                    replacement = random.choice(candidates)
                                    logger.debug(f"Repariere identisches Paar {n1}-{n2} -> {n1}-{replacement}")
                                    n2 = replacement
                                    identical_pair_repairs += 1
                                else:
                                    identical_pairs_skipped += 1
                                    invalid_card_entries += 1
                                    continue
                            else:
                                identical_pairs_skipped += 1
                                logger.debug(f"Verwerfe Paar mit identischen Karten {n1}-{n2} (Roh: {pc})")
                                invalid_card_entries += 1
                                continue
                        # Repariere Duplikate zwischen Spielern
                        if n1 in used_cards or n2 in used_cards:
                            if allow_duplicate_repair:
                                for idx_fix, cv in enumerate([n1, n2]):
                                    if cv in used_cards:
                                        candidates = [c for c in full_deck if c not in used_cards]
                                        if not candidates:
                                            break
                                        new_card = random.choice(candidates)
                                        logger.debug(f"Repariere Duplikat {cv} -> {new_card}")
                                        if idx_fix == 0:
                                            n1 = new_card
                                        else:
                                            n2 = new_card
                                        duplicate_repairs += 1
                            if n1 in used_cards or n2 in used_cards:
                                duplicate_card_conflicts += 1
                                invalid_card_entries += 1
                                logger.debug(f"Verwerfe Paar wegen nicht behebbaren Duplikaten {n1}-{n2}")
                                continue
                        used_cards.update([n1, n2])
                        if ('1' in raw1 or '1' in raw2) and ('1' not in n1 and '1' not in n2):
                            raw_pairs_logged += 1
                        normalized_cards.append((n1, n2))
                    player_cards = normalized_cards
                    logger.debug(
                        f"Extrahierte (normalisierte) Karten für {len(player_cards)} Spieler: {player_cards} | Normalisierte Paare: {normalization_changes} | Verworfen (identisch): {identical_pairs_skipped} | Raw-1->A-Konvertierungen: {raw_pairs_logged}"
                    )
                else:
                    # Keine Karten gefunden - Versuche detaillierte Analyse
                    logger.warning(
                        f"Keine gültigen Karten in Spiel {game_id} gefunden"
                    )

                    # Zeige Kartenspaltennamen und Beispielwerte für Debugging
                    card_cols = [
                        col
                        for col in game_data.columns
                        if any(
                            kw in col.lower()
                            for kw in ["card", "hole", "flop", "turn", "river"]
                        )
                    ]

                    if card_cols:
                        logger.debug("Kartenspaltenwerte (erste Zeile):")
                        first_row = game_data.iloc[0]
                        for col in card_cols:
                            logger.debug(f"  {col}: {first_row.get(col)}")

                    # Generiere Beispielkarten als Fallback nur wenn es wirklich Spieler gibt
                    if num_players >= 2:
                        logger.info(
                            f"Generiere Beispielkarten für {num_players} Spieler als Fallback"
                        )
                        # Generiere verschiedene Kartenpaare für jeden Spieler
                        suits = ["H", "S", "C", "D"]
                        ranks = [
                            "A",
                            "K",
                            "Q",
                            "J",
                            "T",
                            "9",
                            "8",
                            "7",
                            "6",
                            "5",
                        ]

                        # Erzeuge deterministisch ein Deck und ziehe eindeutige Karten
                        deck = [r + s for r in ranks for s in suits]
                        deck_iter = iter(deck)
                        for _ in range(num_players):
                            try:
                                c1 = next(deck_iter)
                                c2 = next(deck_iter)
                            except StopIteration:
                                break
                            player_cards.append((c1, c2))

                        logger.debug(
                            f"Generierte Beispielkarten für {num_players} Spieler: {player_cards}"
                        )
                    else:
                        logger.warning(
                            f"Zu wenige Spieler ({num_players}) in Spiel {game_id}, überspringe"
                        )
                        continue

                # Prüfe auf ausreichende Spieleranzahl
                if len(player_cards) < 2:
                    logger.warning(
                        f"Spiel {game_id}: Zu wenige Spieler mit gültigen Karten ({len(player_cards)})"
                    )
                    games_insufficient_players += 1
                    continue

                logger.info(
                    f"Spiel {game_id}: {len(player_cards)} Spieler mit Karten gefunden"
                )

                # 3. Gemeinschaftskarten extrahieren
                community_cards = _extract_community_cards_from_data(game_data)
                # Normalisieren & filtrieren
                norm_comm: List[str] = []
                for c in community_cards:
                    nc = normalize_card_str(c)
                    if not nc:
                        invalid_card_entries += 1
                        continue
                    norm_comm.append(nc)
                community_cards = norm_comm
                logger.debug(f"Extrahierte Gemeinschaftskarten (normalisiert): {community_cards}")

                # 4. Pot-Größe und Rundeninformationen ermitteln
                pot, current_round = _extract_game_context(game_data)
                logger.debug(
                    f"Extrahierter Kontext - Pot: {pot}, Runde: {current_round}"
                )

                def _add_state(rnd: str, comm_cards: List[str]):
                    try:
                        st = GameState(
                            player_cards=player_cards,
                            community_cards=comm_cards,
                            pot=pot,
                            bets=[0.0] * len(player_cards),
                            active_players=[True] * len(player_cards),
                            current_player=0,
                            round_name=rnd,
                            action_history=[],
                        )
                        info = st._get_info_set()
                        game_states.append(st)
                        logger.debug(f"State hinzugefügt: game={game_id} round={rnd} info={info}")
                    except Exception as se:
                        logger.debug(f"State-Erzeugung fehlgeschlagen ({rnd}): {se}")

                # Validierung auf Duplikate & Kartenkonsistenz vor State-Erzeugung
                ok_unique, reasons = validate_unique_cards(player_cards, community_cards)
                if not ok_unique:
                    if allow_duplicate_repair:
                        before = list(community_cards)
                        # Entferne kollidierende Community-Karten als einfache Reparaturstrategie
                        for reason in reasons:
                            if 'Duplicate card' in reason:
                                parts = reason.split()
                                if len(parts) >= 3:
                                    card_tok = parts[2]
                                    if card_tok in community_cards:
                                        community_cards = [c for c in community_cards if c != card_tok]
                        ok_unique, reasons2 = validate_unique_cards(player_cards, community_cards)
                        if ok_unique:
                            duplicate_repairs += 1
                        else:
                            duplicate_card_conflicts += 1
                            games_with_invalid_cards += 1
                            logger.debug(f"Spiel {game_id} verworfen (Duplikate nach Reparatur fehlgeschlagen): {reasons2}")
                            continue
                    else:
                        duplicate_card_conflicts += 1
                        games_with_invalid_cards += 1
                        logger.debug(f"Spiel {game_id} verworfen (Duplikate): {reasons}")
                        continue

                if not generate_multi_round:
                    _add_state(current_round, community_cards)
                else:
                    # Preflop
                    added = 0
                    _add_state('preflop', [])
                    added += 1
                    # Flop (falls >=3 Karten vorhanden)
                    if len(community_cards) >= 3 and added < max_round_states_per_game:
                        _add_state('flop', community_cards[:3]); added += 1
                    # Turn
                    if len(community_cards) >= 4 and added < max_round_states_per_game:
                        _add_state('turn', community_cards[:4]); added += 1
                    # River
                    if len(community_cards) >= 5 and added < max_round_states_per_game:
                        _add_state('river', community_cards[:5]); added += 1

            except Exception as e:
                logger.error(
                    f"Fehler beim Verarbeiten von Spiel {game_id}: {e}",
                    exc_info=True,
                )
                continue

        # Zusammenfassung der erstellten Spielzustände
        logger.info(f"{len(game_states)} gültige Spielzustände aus Daten erstellt (vor Augmentation)")

        # Synthetische Augmentation: zusätzliche Runouts aus Preflop States erzeugen
        if min_target_states > 0 and len(game_states) < min_target_states:
            logger.info(f"Starte synthetische Augmentation: current={len(game_states)} target={min_target_states}")
            rng = random.Random(42)
            preflop_states = [st for st in game_states if st.round_name == 'preflop']
            deck_all = [r + s for r in "23456789TJQKA" for s in "HDCS"]
            added_aug = 0
            existing_info: Set[str] = set(st._get_info_set() for st in game_states)
            for st in preflop_states:
                if len(game_states) >= min_target_states:
                    break
                used = {c for pair in st.player_cards for c in pair}
                for _ in range(max_synth_runouts_per_preflop):
                    if len(game_states) >= min_target_states:
                        break
                    remaining = [c for c in deck_all if c not in used]
                    if len(remaining) < 5:
                        break
                    rng.shuffle(remaining)
                    flop = remaining[:3]
                    turn = flop + [remaining[3]]
                    river = turn + [remaining[4]]
                    for rnd, comm in [('flop', flop), ('turn', turn), ('river', river)]:
                        if len(game_states) >= min_target_states:
                            break
                        new_state = GameState(
                            player_cards=st.player_cards,
                            community_cards=comm,
                            pot=st.pot,
                            bets=[0.0]*st.n_players,
                            active_players=[True]*st.n_players,
                            current_player=0,
                            round_name=rnd,
                            action_history=[],
                        )
                        info = new_state._get_info_set()
                        if info in existing_info:
                            continue
                        existing_info.add(info)
                        game_states.append(new_state)
                        added_aug += 1
                        if added_aug % 50 == 0:
                            logger.debug(f"Augmentation Fortschritt: +{added_aug} -> {len(game_states)} states")
            logger.info(f"Augmentation abgeschlossen: +{added_aug} synthetische States, total={len(game_states)}")

        # Keine gültigen Spielzustände gefunden
        if not game_states:
            logger.warning(
                "Keine gültigen Spielzustände gefunden. Verwende einfache Fallback-Strategie."
            )
            return create_simple_cfr_strategy()

        # Ausgabe der ersten 3 erstellten Spielzustände für Debugging
        for i, state in enumerate(game_states[:3]):
            logger.debug(
                f"Spielzustand {i+1}: {len(state.player_cards)} Spieler, "
                f"{len(state.community_cards)} Gemeinschaftskarten, Runde: {state.round_name}"
            )

        # Auswahl Training: Multi-State oder Single-State
        try:
            if multi_state and len(game_states) >= min_states_for_multi:
                logger.info(
                    f"Starte Multi-State CFR über {len(game_states)} Zustände (min={min_states_for_multi})"
                )
                result = trainer.train_cfr_multi(game_states, actual_iterations)
            else:
                training_state = _select_optimal_training_state(game_states)
                logger.info(
                    f"Starte Single-State CFR (Zustand: Spieler={len(training_state.player_cards)}, Runde={training_state.round_name})"
                )
                result = trainer.train_cfr(training_state, actual_iterations)
            return result
        except Exception as e:
            logger.error(f"CFR-Training fehlgeschlagen: {e}", exc_info=True)
            logger.info("Verwende Fallback-Strategie.")
            return create_simple_cfr_strategy()

    except Exception as e:
        logger.error(
            f"Fehler beim Aufbereiten der Trainingsdaten: {str(e)}",
            exc_info=True,
        )
        return create_simple_cfr_strategy()

    # Zusammenfassende Qualitätsstatistik
    try:
        logger.info(
            f"Karten-Qualitätsbericht: games_total={total_games} games_with_invalid={games_with_invalid_cards} duplicate_conflicts={duplicate_card_conflicts} "
            f"duplicate_repairs={duplicate_repairs} ident_pair_repairs={identical_pair_repairs} insufficient_player_games={games_insufficient_players} "
            f"invalid_card_entries={invalid_card_entries} states_final={len(game_states)} aug_target={min_target_states}"
        )
    except Exception:
        pass


def _extract_hole_cards_from_row(row: pd.Series) -> Optional[Tuple[str, str]]:
    """
    Extrahiert Lochkarten aus einer DataFrame-Zeile.

    Args:
        row (pd.Series): Zeile mit Spielerdaten

    Returns:
        Optional[Tuple[str, str]]: Tuple mit zwei Lochkarten oder None wenn keine gültigen gefunden wurden
    """
    # Logging für Debug-Zwecke
    logger.debug(
        f"Versuche Lochkarten aus Zeile zu extrahieren. Verfügbare Spalten: {row.keys()}"
    )

    # Mögliche Spaltennamen für Lochkarten (umfassendere Liste)
    card_col_pairs = [
        ("hole_card_1", "hole_card_2"),
        ("card_1", "card_2"),
        ("hole1", "hole2"),
        ("player_card_1", "player_card_2"),
        ("card1", "card2"),
        ("holecard1", "holecard2"),
        ("player_hole1", "player_hole2"),
        ("hole_1", "hole_2"),
        ("first_card", "second_card"),
        ("hand_card1", "hand_card2"),
    ]

    # Versuche auch dynamisch Spalten zu finden, die auf Karten hindeuten könnten
    card_keywords = ["card", "hole", "hand"]
    potential_card_cols = [
        col
        for col in row.index
        if any(kw in str(col).lower() for kw in card_keywords)
    ]

    # Wenn wir genau 2 potenzielle Kartenspalten haben
    if len(potential_card_cols) == 2:
        if (
            potential_card_cols[0],
            potential_card_cols[1],
        ) not in card_col_pairs:
            card_col_pairs.append(
                (potential_card_cols[0], potential_card_cols[1])
            )
            logger.debug(
                f"Zusätzliches Kartenpaar identifiziert: {potential_card_cols}"
            )

    # Versuche einzeln Karten zu finden
    found_cards = []
    for col in row.index:
        if any(kw in str(col).lower() for kw in card_keywords):
            value = row.get(col, "")
            if pd.notna(value) and value and str(value) != "nan":
                card_str = str(value).strip()
                if len(card_str) >= 2 and card_str not in found_cards:
                    found_cards.append(card_str)

    # Wenn genau zwei Karten gefunden wurden, verwende diese
    if len(found_cards) == 2:
        logger.debug(f"Gefundene einzelne Karten: {found_cards}")
        return (found_cards[0], found_cards[1])

    # Suche nach Kartenpaaren in den möglichen Spalten
    for col1, col2 in card_col_pairs:
        if col1 in row.index and col2 in row.index:
            card1 = row.get(col1, "")
            card2 = row.get(col2, "")

            # Zu String konvertieren und auf gültige Werte prüfen
            card1 = str(card1) if pd.notna(card1) else ""
            card2 = str(card2) if pd.notna(card2) else ""

            # Logging aller Kartenwerte für tieferes Debugging
            logger.debug(f"Spalten {col1}: {card1}, {col2}: {card2}")

            if (
                card1
                and card2
                and card1.lower() not in ["nan", "none", ""]
                and card2.lower() not in ["nan", "none", ""]
                and card1.strip()
                and card2.strip()
            ):

                # Normalisiere die Kartennotation (z.B. "A♥" zu "AH", "10S" zu "TS")
                def normalize_card(card_str):
                    # Entferne Leerzeichen
                    clean = card_str.strip().upper()

                    # Ersetze Unicode-Symbole durch Buchstaben
                    symbol_map = {
                        "♥": "H",
                        "♡": "H",
                        "H": "H",
                        "HEARTS": "H",
                        "♦": "D",
                        "♢": "D",
                        "D": "D",
                        "DIAMONDS": "D",
                        "♣": "C",
                        "♧": "C",
                        "C": "C",
                        "CLUBS": "C",
                        "♠": "S",
                        "♤": "S",
                        "S": "S",
                        "SPADES": "S",
                    }

                    # Wenn Format mit Rang und Farbe getrennt ist (z.B. "A of Hearts")
                    if " OF " in clean:
                        parts = clean.split(" OF ")
                        rank, suit = parts[0], parts[1]
                        for symbol, letter in symbol_map.items():
                            if symbol in suit:
                                suit = letter
                                break
                    else:
                        # Finde den Rang (2-10, J, Q, K, A)
                        rank = None
                        suit = None

                        # Sonderfälle für 10
                        if clean.startswith("10"):
                            rank = "T"  # 10 wird als T dargestellt
                            remaining = clean[2:]
                        else:
                            # Normaler Fall (2-9, JQKA)
                            rank = clean[0]
                            if (
                                rank == "1"
                                and len(clean) > 1
                                and clean[1] == "0"
                            ):
                                rank = "T"
                                remaining = clean[2:]
                            elif rank == "1":
                                # Einzelnes '1' als Ass interpretieren
                                rank = "A"
                                remaining = clean[1:]
                            else:
                                remaining = clean[1:]

                        # Extrahiere Farbe aus dem Rest
                        for symbol, letter in symbol_map.items():
                            if symbol in remaining:
                                suit = letter
                                break

                        # Wenn keine Farbe gefunden, nehme ersten Buchstaben nach Rang
                        if not suit and remaining:
                            suit = remaining[0]

                    # Stelle sicher, dass wir ein gültiges Format haben
                    if rank and suit:
                        return f"{rank}{suit}"
                    return clean

                card1_norm = normalize_card(card1)
                card2_norm = normalize_card(card2)

                # Stelle sicher, dass die Kartenwerte mindestens 2 Zeichen lang sind (z.B. "AH", "2C")
                if len(card1_norm) >= 2 and len(card2_norm) >= 2:
                    logger.debug(
                        f"Gefundene Lochkarten: {card1_norm}, {card2_norm}"
                    )
                    return (card1_norm, card2_norm)

    # Suche auch nach einzelnen Spalten, die beide Karten enthalten könnten
    hole_columns = ["hole_cards", "cards", "player_cards", "holecards"]
    for col in hole_columns:
        if col in row.index:
            card_str = str(row.get(col, ""))
            if (
                pd.notna(card_str)
                and card_str.lower() not in ["nan", "none", ""]
                and "," in card_str
            ):
                # Annahme: Karten sind durch Komma getrennt
                cards = card_str.split(",")
                if len(cards) >= 2:
                    card1_str = cards[0].strip()
                    card2_str = cards[1].strip()
                    if len(card1_str) >= 2 and len(card2_str) >= 2:
                        logger.debug(
                            f"Gefundene Lochkarten aus kombinierter Spalte: {card1_str}, {card2_str}"
                        )
                        return (card1_str, card2_str)

    # Wenn keine gültigen Karten gefunden wurden, gebe None zurück (kein Fallback mehr)
    logger.debug("Keine gültigen Lochkarten gefunden")
    return None


def _extract_community_cards_from_data(game_data: pd.DataFrame) -> List[str]:
    """
    Extrahiert Gemeinschaftskarten aus Spieldaten.

    Args:
        game_data (pd.DataFrame): Daten eines Spiels

    Returns:
        List[str]: Liste mit Gemeinschaftskarten
    """
    community_cards: List[str] = []

    try:
        # Detailliertes Debugging
        logger.debug(
            f"Extrahiere Gemeinschaftskarten aus Daten mit {len(game_data)} Zeilen"
        )
        logger.debug(f"Verfügbare Spalten: {list(game_data.columns)}")

        # Umfassendere Liste von möglichen Spaltennamen für Community Cards
        card_columns = [
            "flop_1",
            "flop_2",
            "flop_3",
            "turn",
            "river",
            "flop1",
            "flop2",
            "flop3",
            "community_card_1",
            "community_card_2",
            "community_card_3",
            "community_card_4",
            "community_card_5",
        ]

        for col in card_columns:
            if col in game_data.columns:
                # Ersten gültigen, nicht-NaN-Wert für diese Spalte finden
                values = game_data[col].dropna()
                if not values.empty:
                    card_value = values.iloc[0]
                    # Stelle sicher, dass es ein gültiger Kartenwert ist
                    card_str = str(card_value) if pd.notna(card_value) else ""
                    if (
                        card_str
                        and card_str != "nan"
                        and card_str.strip()
                        and len(card_str.strip()) >= 2
                    ):
                        community_cards.append(card_str.strip())
                        logger.debug(
                            f"Gemeinschaftskarte gefunden in Spalte {col}: {card_str.strip()}"
                        )

        # Prüfe die Rundenkonsistenz - füge keine Standardkarten mehr hinzu
        if "round" in game_data.columns:
            rounds = game_data["round"].dropna().unique()
            logger.debug(
                f"Gefundene Runden: {rounds}, Gemeinschaftskarten: {len(community_cards)}"
            )

            # Validiere die Anzahl der Karten für die gefundenen Runden
            if (
                any(r == "preflop" for r in rounds)
                and len(community_cards) > 0
            ):
                logger.debug(
                    "Preflop-Runde hat Gemeinschaftskarten - möglicherweise inkonsistente Daten"
                )
            elif any(r == "flop" for r in rounds) and len(community_cards) < 3:
                logger.debug(
                    "Flop-Runde mit weniger als 3 Gemeinschaftskarten"
                )
            elif any(r == "turn" for r in rounds) and len(community_cards) < 4:
                logger.debug(
                    "Turn-Runde mit weniger als 4 Gemeinschaftskarten"
                )
            elif (
                any(r == "river" for r in rounds) and len(community_cards) < 5
            ):
                logger.debug(
                    "River-Runde mit weniger als 5 Gemeinschaftskarten"
                )

    except Exception as e:
        logger.warning(f"Fehler beim Extrahieren der Gemeinschaftskarten: {e}")

    return community_cards


def _extract_game_context(game_data: pd.DataFrame) -> Tuple[float, str]:
    """
    Extrahiert Pot-Größe und aktuelle Spielrunde aus Spieldaten.

    Args:
        game_data (pd.DataFrame): Daten eines Spiels

    Returns:
        Tuple[float, str]: (Pot-Größe, aktuelle Spielrunde)
    """
    # Pot-Größe ermitteln (Standardwert: 100.0)
    pot = 100.0

    try:
        # Detailliertes Debugging
        logger.debug(
            f"Extrahiere Spielkontext aus Daten mit {len(game_data)} Zeilen"
        )

        # Versuche zuerst pot_after, das ist der zuverlässigste Indikator
        if "pot_after" in game_data.columns:
            pot_values = game_data["pot_after"].dropna()
            if not pot_values.empty:
                try:
                    # Verwende den größten Wert, um den finalen Pot zu bekommen
                    pot = float(pot_values.max())
                    logger.debug(f"Pot aus 'pot_after': {pot}")
                except (ValueError, TypeError) as e:
                    logger.debug(
                        f"Fehler bei Konvertierung von 'pot_after': {e}"
                    )

        # Erweiterte Suche nach pot-bezogenen Spalten
        pot_columns = [
            "pot",
            "total_pot",
            "pot_size",
            "amount_after",
            "total_pot_after",
            "total_amount",
            "bet_amount",
        ]

        for col in pot_columns:
            if col in game_data.columns:
                pot_values = game_data[col].dropna()
                if not pot_values.empty:
                    try:
                        pot_value = float(pot_values.max())
                        if (
                            pot_value > pot
                        ):  # Nehme den größten gefundenen Wert
                            pot = pot_value
                            logger.debug(f"Pot aus '{col}': {pot}")
                    except (ValueError, TypeError) as e:
                        logger.debug(
                            f"Fehler bei Konvertierung von '{col}': {e}"
                        )

        # Wenn Pot immer noch der Standardwert ist, berechne aus Einsätzen
        if pot == 100.0 and "amount" in game_data.columns:
            try:
                total_bets = game_data["amount"].dropna().sum()
                if total_bets > 0:
                    pot = total_bets
                    logger.debug(f"Pot aus Summe der Einsätze: {pot}")
            except Exception as e:
                logger.debug(
                    f"Fehler bei Berechnung des Pots aus Einsätzen: {e}"
                )

    except Exception as e:
        logger.debug(f"Fehler bei Pot-Extraktion: {e}")

    # Aktuelle Spielrunde ermitteln
    round_name = "preflop"  # Standard-Rundenwert

    try:
        # Versuche zuerst die Rundeninformation direkt aus den Daten zu extrahieren
        if "round" in game_data.columns:
            valid_rounds = {"preflop", "flop", "turn", "river", "showdown"}

            # Konvertiere alle Rundenwerte zu Strings
            round_values = game_data["round"].astype(str).str.lower()

            # Normalisiere Rundennamen
            round_mapping = {
                "pre-flop": "preflop",
                "pre_flop": "preflop",
                "preflop": "preflop",
                "flop": "flop",
                "turn": "turn",
                "river": "river",
                "showdown": "showdown",
            }

            for original, normalized in round_mapping.items():
                round_values = round_values.replace(original, normalized)

            # Zähle, wie oft jede normalisierte Runde vorkommt
            round_counts = round_values.value_counts()
            logger.debug(f"Gefundene Runden und Anzahl: {dict(round_counts)}")

            # Finde die späteste Runde mit mindestens einer Aktion
            for r in ["showdown", "river", "turn", "flop", "preflop"]:
                if (
                    r in round_counts
                    and round_counts[r] > 0
                    and r in valid_rounds
                ):
                    round_name = r
                    logger.debug(f"Verwende Runde: {round_name}")
                    break

        # Wenn keine explizite Runde gefunden wurde, aus Gemeinschaftskarten ableiten
        else:
            # Erweiterte Liste von möglichen Spaltennamen für Community Cards
            community_columns = [
                "flop_1",
                "flop_2",
                "flop_3",
                "turn",
                "river",
                "flop1",
                "flop2",
                "flop3",
                "community_card_1",
                "community_card_2",
                "community_card_3",
                "community_card_4",
                "community_card_5",
            ]

            # Zähle die Gemeinschaftskarten basierend auf den vorhandenen Spalten
            cc_count = 0
            for col in community_columns:
                if col in game_data.columns and game_data[col].notna().any():
                    cc_count += 1

            logger.debug(f"Anzahl gefundener Gemeinschaftskarten: {cc_count}")

            # Runde basierend auf Anzahl der Gemeinschaftskarten bestimmen
            if cc_count == 0:
                round_name = "preflop"
            elif cc_count <= 3:
                round_name = "flop"
            elif cc_count == 4:
                round_name = "turn"
            else:
                round_name = "river"
    except Exception:
        pass

    return pot, round_name


def _select_optimal_training_state(game_states: List[GameState]) -> GameState:
    """
    Wählt einen optimalen Spielzustand für das CFR-Training aus.

    Bevorzugt einfachere Zustände für bessere Performance und Zustände
    mit mehr Informationen (Gemeinschaftskarten, vollständige Spielerzustände).

    Args:
        game_states (List[GameState]): Liste verfügbarer Spielzustände

    Returns:
        GameState: Ausgewählter Spielzustand für Training
    """
    logger.info(
        f"Wähle optimalen Trainingszustand aus {len(game_states)} Zuständen"
    )

    if not game_states:
        logger.warning(
            "Keine Spielzustände verfügbar, erstelle Beispielzustand"
        )
        return create_sample_game_state(2)

    # Zustände für spezifische Rundentypen gruppieren
    preflop_states = [s for s in game_states if s.round_name == "preflop"]
    flop_states = [s for s in game_states if s.round_name == "flop"]
    turn_states = [s for s in game_states if s.round_name == "turn"]
    river_states = [s for s in game_states if s.round_name == "river"]

    logger.debug(
        f"Verteilung der Runden: preflop={len(preflop_states)}, flop={len(flop_states)}, "
        + f"turn={len(turn_states)}, river={len(river_states)}"
    )

    # Bevorzuge zunächst Zustände mit angemessener Spielerzahl (2-3 Spieler)
    optimal_player_count = [
        s for s in game_states if 2 <= len(s.player_cards) <= 3
    ]
    logger.debug(
        f"Zustände mit optimaler Spielerzahl (2-3): {len(optimal_player_count)}"
    )

    # Bevorzuge Zustände mit Gemeinschaftskarten (mehr Informationen)
    states_with_cc = [s for s in game_states if len(s.community_cards) > 0]
    logger.debug(f"Zustände mit Gemeinschaftskarten: {len(states_with_cc)}")

    # Auswahl nach folgenden Kriterien (in absteigender Priorität):
    # 1. Flop/Turn Runde mit 2-3 Spielern und Gemeinschaftskarten
    # 2. Jede Runde mit 2-3 Spielern
    # 3. Jede Runde mit Gemeinschaftskarten

    # Ausführliche Logging der Auswahlkriterien
    logger.debug("Detaillierte Spielerzahl-Verteilung:")
    player_count = {}
    for s in game_states:
        n_players = len(s.player_cards)
        player_count[n_players] = player_count.get(n_players, 0) + 1

    for n_players, count in sorted(player_count.items()):
        logger.debug(f"  {n_players} Spieler: {count} Zustände")

    # Logge auch die Community-Card-Verteilung
    cc_count = {}
    for s in game_states:
        n_cc = len(s.community_cards)
        cc_count[n_cc] = cc_count.get(n_cc, 0) + 1

    for n_cc, count in sorted(cc_count.items()):
        logger.debug(f"  {n_cc} Gemeinschaftskarten: {count} Zustände")
    # 4. Jeder andere Zustand

    # Optimaler Fall: Flop/Turn mit idealer Spielerzahl und Community Cards
    optimal_states = [
        s
        for s in optimal_player_count
        if s.round_name in ["flop", "turn"] and len(s.community_cards) >= 3
    ]

    if optimal_states:
        # Sortiere nach Anzahl der Gemeinschaftskarten (mehr ist besser für Training)
        optimal_states.sort(key=lambda s: len(s.community_cards), reverse=True)
        selected = optimal_states[0]
        logger.info(
            f"Verwende optimalen Zustand: {len(selected.player_cards)} Spieler, "
            f"{len(selected.community_cards)} Gemeinschaftskarten, Runde: {selected.round_name}"
        )
        return selected

    # Fall 2: Bevorzuge Zustände mit idealer Spielerzahl
    if optimal_player_count:
        # Sortiere nach Rundenfortschritt (turn > flop > preflop) und Gemeinschaftskarten
        round_values = {"preflop": 1, "flop": 2, "turn": 3, "river": 4}
        optimal_player_count.sort(
            key=lambda s: (
                round_values.get(s.round_name, 0),
                len(s.community_cards),
            ),
            reverse=True,
        )
        selected = optimal_player_count[0]
        logger.info(
            f"Verwende Zustand mit optimaler Spielerzahl: {len(selected.player_cards)} Spieler, "
            f"{len(selected.community_cards)} Gemeinschaftskarten, Runde: {selected.round_name}"
        )
        return selected

    # Fall 3: Bevorzuge Zustände mit Gemeinschaftskarten
    if states_with_cc:
        # Sortiere nach Anzahl der Spieler (am nächsten zu 2-3 Spielern)
        def player_distance(state):
            # Optimale Spielerzahl ist 2-3, berechne Abstand dazu
            players = len(state.player_cards)
            if 2 <= players <= 3:
                return 0  # Kein Abstand, optimal
            else:
                return min(abs(players - 2), abs(players - 3))

        states_with_cc.sort(
            key=lambda s: (
                player_distance(s),
                -len(s.community_cards),
            )  # Niedrigster Abstand, meiste Karten
        )
        selected = states_with_cc[0]
        logger.info(
            f"Verwende Zustand mit Gemeinschaftskarten: {len(selected.player_cards)} Spieler, "
            f"{len(selected.community_cards)} Gemeinschaftskarten, Runde: {selected.round_name}"
        )
        return selected

    # Fall 4: Wähle den besten verfügbaren Zustand
    # Sortiere nach Spieleranzahl (bevorzuge näher an 2-3 Spielern)
    def optimal_player_score(state):
        players = len(state.player_cards)
        if 2 <= players <= 3:
            return 0  # Optimal
        elif players > 3:
            return players - 3  # Zu viele Spieler
        else:
            return 2 - players  # Zu wenige Spieler

    game_states.sort(key=optimal_player_score)
    selected_state = game_states[0]

    # Versuche den Zustand zu verbessern
    logger.debug(
        f"Versuche Zustand zu verbessern: {selected_state.round_name}, "
        f"{len(selected_state.player_cards)} Spieler"
    )

    # Zu viele Spieler? Vereinfache den Zustand
    if len(selected_state.player_cards) > 3:
        logger.debug("Vereinfache komplexen Spielzustand (zu viele Spieler)")
        return GameState(
            player_cards=selected_state.player_cards[
                :2
            ],  # Beschränkung auf 2 Spieler
            community_cards=selected_state.community_cards[:3],  # Nur Flop
            pot=selected_state.pot,
            bets=[0.0, 0.0],
            active_players=[True, True],
            current_player=0,
            round_name="flop",
            action_history=[],
        )

    # Keine Gemeinschaftskarten? Füge welche hinzu
    if len(selected_state.community_cards) == 0:
        logger.debug(
            "Füge Gemeinschaftskarten für bessere Trainingsqualität hinzu"
        )
        community_cards = ["2H", "7D", "JC"]  # Standardflop
        return GameState(
            player_cards=selected_state.player_cards,
            community_cards=community_cards,
            pot=selected_state.pot,
            bets=[0.0] * len(selected_state.player_cards),
            active_players=[True] * len(selected_state.player_cards),
            current_player=0,
            round_name="flop",  # Ändere Runde zu 'flop'
            action_history=[],
        )

    # Kein Verbesserungsbedarf, gib den ausgewählten Zustand zurück
    logger.debug(
        f"Verwende unmodifizierten Zustand: {selected_state.round_name}, "
        f"{len(selected_state.player_cards)} Spieler"
    )
    return selected_state


def evaluate_cfr_on_game_data(
    strategy: Dict[str, Dict[str, float]],
    test_data: Union[pd.DataFrame, np.ndarray, Any],
    use_abstract_info: bool = True,
    info_set_transform: Optional[Callable[[GameState], str]] = None,
) -> Dict[str, float]:
    """
    Evaluate CFR strategy on game data by simulating decisions.

    Diese Funktion wertet eine CFR-Strategie aus, indem sie für jede Entscheidungssituation
    in den Testdaten die Aktion des Agenten simuliert und mit der tatsächlichen Aktion vergleicht.

    Args:
        strategy: Trained CFR strategy dictionary
        test_data: Test poker data with game situations (DataFrame, numpy array, or convertible)

    Returns:
        Evaluation metrics including accuracy and counts
    """
    logger.info("CFR-Strategie wird evaluiert...")

    # Erkenne Legacy-Strategie-Format: board_type ist konstant 'preflop' (auch postflop), Bucket fast immer '2'
    compat_transform_applied = False
    auto_transform: Optional[Callable[[GameState], str]] = None
    if use_abstract_info and info_set_transform is None and strategy:
        parts = [k.split("|") for k in strategy.keys()]
        second_vals = {p[1] for p in parts if len(p) >= 4}
        buckets = {p[3] for p in parts if len(p) >= 4}
        # Falls alle Schlüssel den gleichen board_type 'preflop' haben und Bucket überwiegend '2'
        if second_vals == {"preflop"}:
            def _compat_transform(state: GameState) -> str:
                skey = get_abstract_info_set(state)
                ps = skey.split("|")
                # Erzwinge board_type='preflop' zur Anpassung an Legacy-Training
                if len(ps) >= 2:
                    ps[1] = "preflop"
                # Erzwinge Spieler-Bucket '2' wenn Legacy-Strategie primär 2 Spieler hat
                if len(ps) >= 4 and (not buckets or buckets == {"2"}):
                    ps[3] = "2"
                return "|".join(ps)
            auto_transform = _compat_transform
            compat_transform_applied = True

    agent = SimplifiedCFRAgent(
        strategy=strategy,
        use_abstract_info=use_abstract_info,
        info_set_transform=info_set_transform or auto_transform,
    )

    # Metriken
    correct_predictions = 0
    total_predictions = 0
    action_confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    actual_action_counts: Dict[str, int] = defaultdict(int)
    predicted_action_counts: Dict[str, int] = defaultdict(int)
    raw_hits = 0
    abstract_hits = 0
    no_strategy_hits = 0
    prefix_hits = 0            # Matches via Handklasse+Runde (Board-Texture ignoriert)
    round_only_hits = 0        # Matches via Runde-only

    # Precompute parsed strategy keys for cheap prefix/round-only lookups
    strat_keys = list(strategy.keys())
    parsed_keys = [k.split("|") for k in strat_keys]

    # Hilfsfunktionen
    def _normalize_action(raw: str, to_call: float, legal: List[str]) -> str:
        if not raw:
            return ""
        r = raw.strip().lower()
        if r in ("bet", "raise", "r"):
            return "raise" if "raise" in legal else ("call" if "call" in legal else legal[0])
        if r in ("check/call", "call", "c"):
            if to_call > 0 and "call" in legal:
                return "call"
            return "check" if "check" in legal else ("call" if "call" in legal else legal[0])
        if r in ("check", "x"):
            return "check" if "check" in legal else ("call" if "call" in legal else legal[0])
        if r in ("fold", "f"):
            return "fold" if "fold" in legal else legal[0]
        # Default Mapping
        for cand in ["fold", "check", "call", "raise"]:
            if cand in legal:
                return cand
        return legal[0]

    try:
        # DataFrame sicherstellen
        if not isinstance(test_data, pd.DataFrame):
            if isinstance(test_data, np.ndarray):
                test_data = pd.DataFrame(test_data)
            else:
                return {"accuracy": 0.0, "correct_predictions": 0, "total_predictions": 0, "error": "Unsupported input type"}

        if test_data.empty:
            return {"accuracy": 0.0, "correct_predictions": 0, "total_predictions": 0, "error": "Empty test data"}

        test_data = test_data.copy()

        essential_cols = ["game_id", "player_id", "action"]
        missing = [c for c in essential_cols if c not in test_data.columns]
        if missing:
            return {"accuracy": 0.0, "correct_predictions": 0, "total_predictions": 0, "error": f"Missing columns: {missing}"}

        # Normalisieren
        test_data["game_id"] = test_data["game_id"].astype(str)
        # Player IDs als Strings für stabile Zuordnung
        test_data["player_id"] = test_data["player_id"].astype(str)

    # Gruppierung nach Spiel
        games = test_data.groupby("game_id")
        max_evaluations = 800  # leicht erhöht für robustere Schätzung
        eval_count = 0

        for game_id, gdf in games:
            if eval_count >= max_evaluations:
                break
            try:
                # Spieler und konsistente Reihenfolge
                player_ids = [p for p in gdf["player_id"].dropna().unique() if p.lower() not in ("nan", "-1", "none", "")] 
                if len(player_ids) < 2:
                    # Single-Player Situationen überspringen (lieferten vorher verzerrte Metrik)
                    continue
                player_ids.sort()

                # Hole Cards pro Spieler extrahieren (erste gültige Beobachtung)
                player_hole: Dict[str, Tuple[str, str]] = {}
                for p in player_ids:
                    rows_p = gdf[gdf["player_id"] == p]
                    # Suche Spalten
                    card1 = None; card2 = None
                    for candidate1, candidate2 in [("hole_card_1", "hole_card_2"), ("card_1", "card_2"), ("hole1", "hole2")]:
                        if candidate1 in rows_p.columns and candidate2 in rows_p.columns:
                            v1 = rows_p[candidate1].dropna().astype(str)
                            v2 = rows_p[candidate2].dropna().astype(str)
                            if not v1.empty and not v2.empty:
                                c1 = v1.iloc[0]; c2 = v2.iloc[0]
                                if len(c1) >= 2 and len(c2) >= 2:
                                    card1, card2 = c1, c2
                                    break
                    if card1 and card2:
                        player_hole[p] = (card1, card2)
                # Fallback: falls jemand fehlt, generische Karten generieren
                if len(player_hole) < len(player_ids):
                    suits = ["H", "D", "C", "S"]; ranks = ["A","K","Q","J","T","9","8","7","6","5","4","3","2"]
                    ri = 0
                    for p in player_ids:
                        if p not in player_hole:
                            player_hole[p] = (f"{ranks[ri%len(ranks)]}{suits[ri%4]}", f"{ranks[(ri+5)%len(ranks)]}{suits[(ri+1)%4]}")
                            ri += 1

                # Community Cards dynamisch je Runde zusammensetzen
                def _cc_from_row(r: pd.Series) -> List[str]:
                    out: List[str] = []
                    f1 = r.get("flop_1", None)
                    f2 = r.get("flop_2", None)
                    f3 = r.get("flop_3", None)
                    t = r.get("turn", None)
                    rv = r.get("river", None)
                    for v in (f1, f2, f3, t, rv):
                        if pd.notna(v):
                            sval = str(v).strip()
                            if len(sval) >= 2 and sval.lower() != "nan":
                                out.append(sval)
                    return out

                # Sequenz der Entscheidungen: sortiere nach einem plausiblen Zeitindikator
                order_cols = [c for c in ["action_index","decision_index","step","timestamp"] if c in gdf.columns]
                if order_cols:
                    gdf_sorted = gdf.sort_values(by=order_cols)
                else:
                    gdf_sorted = gdf

                # Initialisiere Bets & Active Flags
                bets = [0.0]*len(player_ids)
                active = [True]*len(player_ids)
                pot = 0.0

                # Iterate rows (Entscheidungen)
                for ridx, row in gdf_sorted.iterrows():
                    if eval_count >= max_evaluations:
                        break
                    try:
                        raw_action = str(row.get("action", "")).strip()
                        if not raw_action:
                            continue
                        pid = str(row.get("player_id", ""))
                        if pid not in player_ids:
                            continue
                        current_player_index = player_ids.index(pid)

                        # Runde bestimmen
                        round_name = str(row.get("round", "preflop")).lower()
                        if round_name not in ("preflop","flop","turn","river","showdown"):
                            round_name = "preflop"

                        # Minimale Einsatzlogik vereinfachen
                        current_max = max(bets) if bets else 0.0
                        player_bet = bets[current_player_index]
                        to_call = max(0.0, current_max - player_bet)

                        # Community Cards passend zur Runde wählen
                        current_cc = []
                        if round_name == "preflop":
                            current_cc = []
                        elif round_name == "flop":
                            tmp = _cc_from_row(row)
                            current_cc = tmp[:3]
                        elif round_name == "turn":
                            tmp = _cc_from_row(row)
                            current_cc = tmp[:4]
                        else:  # river/showdown
                            tmp = _cc_from_row(row)
                            current_cc = tmp[:5]

                        # GameState erzeugen
                        game_state = GameState(
                            player_cards=[player_hole[p] for p in player_ids],
                            community_cards=current_cc,
                            pot=pot,
                            bets=bets.copy(),
                            active_players=active.copy(),
                            current_player=current_player_index,
                            round_name=round_name,
                            action_history=[a for a in (list(gdf_sorted.loc[:ridx, "action"]) if "action" in gdf_sorted.columns else []) if isinstance(a, str)][:20],
                        )

                        legal_actions = game_state.get_legal_actions()
                        actual_norm = _normalize_action(raw_action, to_call, legal_actions)

                        # Strategy Coverage vor Entscheidung messen
                        raw_key = game_state.info_set
                        abstract_key = None
                        if use_abstract_info:
                            try:
                                transform_fn = info_set_transform or auto_transform or get_abstract_info_set
                                abstract_key = transform_fn(game_state)
                            except Exception:
                                abstract_key = None

                        # Exact key coverage
                        exact_match = False
                        if raw_key in strategy:
                            raw_hits += 1
                            exact_match = True
                        elif abstract_key and abstract_key in strategy:
                            abstract_hits += 1
                            exact_match = True

                        # If no exact match, try loose matching similar to Agent-Fallbacks
                        if not exact_match and abstract_key:
                            parts = abstract_key.split("|")
                            if len(parts) >= 3:
                                hand_cls, round_name = parts[0], parts[2]
                                # tier2: Handklasse + Runde
                                tier2_any = False
                                for kp in parsed_keys:
                                    if len(kp) >= 3 and kp[0] == hand_cls and kp[2] == round_name:
                                        tier2_any = True
                                        break
                                if tier2_any:
                                    prefix_hits += 1
                                    exact_match = True  # für "loose" Coverage zählt dies als abgedeckt
                                else:
                                    # tier3: Runde-only
                                    tier3_any = any((len(kp) >= 3 and kp[2] == round_name) for kp in parsed_keys)
                                    if tier3_any:
                                        round_only_hits += 1
                                        exact_match = True

                        if not exact_match:
                            no_strategy_hits += 1

                        predicted_action = agent.get_action(game_state)

                        # Metriken sammeln
                        actual_action_counts[actual_norm] += 1
                        predicted_action_counts[predicted_action] += 1
                        action_confusion[actual_norm][predicted_action] += 1
                        if predicted_action == actual_norm:
                            correct_predictions += 1
                        total_predictions += 1
                        eval_count += 1

                        # Update einfacher Zustandsübergang (für nachfolgende to_call Berechnung)
                        if actual_norm == "fold":
                            active[current_player_index] = False
                        elif actual_norm == "call":
                            if to_call > 0:
                                bets[current_player_index] += to_call
                                pot += to_call
                        elif actual_norm == "raise":
                            raise_amount = max(current_max * 2, current_max + 1.0, 1.0)
                            increment = raise_amount - player_bet
                            bets[current_player_index] = raise_amount
                            pot += max(0.0, increment)
                        # check keine Änderung

                    except Exception as row_err:
                        logger.debug(f"Überspringe fehlerhafte Zeile in Spiel {game_id}: {row_err}")
                        continue
            except Exception as game_err:
                logger.debug(f"Überspringe Spiel {game_id} wegen Fehler: {game_err}")
                continue

        accuracy = (correct_predictions / total_predictions) if total_predictions else 0.0

        # Majority Baseline
        if actual_action_counts:
            majority_class = max(actual_action_counts.items(), key=lambda x: x[1])[0]
            majority_accuracy = actual_action_counts[majority_class] / max(1, total_predictions)
        else:
            majority_class = None
            majority_accuracy = 0.0

        # Uniform Baseline (über beobachtete unterschiedliche Aktionen)
        distinct_actions = len(actual_action_counts)
        uniform_random_expected_accuracy = (1.0 / distinct_actions) if distinct_actions > 0 else 0.0

        # Ableitung zusätzlicher Kennzahlen
        heuristic_share = None
        if hasattr(agent, "_stats") and agent._stats.get("total_decisions", 0):
            heuristic_share = agent._stats.get("heuristic_decisions", 0) / max(1, agent._stats.get("total_decisions", 1))

        # Konfusionsmatrix serialisieren
        confusion_serialized = {a: dict(preds) for a, preds in action_confusion.items()}

        coverage_exact = (raw_hits + abstract_hits) / total_predictions if total_predictions else 0.0
        coverage_loose = (raw_hits + abstract_hits + prefix_hits + round_only_hits) / total_predictions if total_predictions else 0.0
        result = {
            "accuracy": float(accuracy),
            "correct_predictions": int(correct_predictions),
            "total_predictions": int(total_predictions),
            "actions_actual": dict(actual_action_counts),
            "actions_predicted": dict(predicted_action_counts),
            "confusion": confusion_serialized,
            "heuristic_decision_share": heuristic_share,
            "evaluated_games": int(len(games)),
            "raw_hits": int(raw_hits),
            "abstract_hits": int(abstract_hits),
            "no_strategy_hits": int(no_strategy_hits),
            "prefix_hits": int(prefix_hits),
            "round_only_hits": int(round_only_hits),
            "strategy_coverage_exact": float(coverage_exact),
            "strategy_coverage_any": float(coverage_loose),
            "strategy_coverage": float(coverage_exact),  # Backwards-Compat Alias
            "prefix_fallback_decisions": agent._stats.get("prefix_fallback_decisions", 0) if hasattr(agent, "_stats") else None,
            "cfr_decisions": agent._stats.get("cfr_decisions", 0) if hasattr(agent, "_stats") else None,
            "heuristic_decisions": agent._stats.get("heuristic_decisions", 0) if hasattr(agent, "_stats") else None,
            "majority_class": majority_class,
            "majority_class_accuracy": float(majority_accuracy),
            "uniform_random_expected_accuracy": float(uniform_random_expected_accuracy),
            "compat_transform": compat_transform_applied,
        }
        try:
            logger.info(
                f"CFR Eval: acc={accuracy:.3f} | maj={majority_accuracy:.3f} | uni≈{uniform_random_expected_accuracy:.3f} | cov_exact={coverage_exact:.3f} cov_any={coverage_loose:.3f} | heur_share={heuristic_share if heuristic_share is not None else 'n/a'}"
            )
            logger.info(
                f"HitStats raw={raw_hits} abstract={abstract_hits} prefix={prefix_hits} round={round_only_hits} no_strategy={no_strategy_hits} cfr_decisions={result.get('cfr_decisions')} heuristic_decisions={result.get('heuristic_decisions')}"
            )
        except Exception:
            pass
        return result
    except Exception as e:
        logger.error(f"Fehler bei der CFR-Strategie-Evaluation: {e}")
        return {"accuracy": 0.0, "correct_predictions": 0, "total_predictions": 0, "error": str(e)}


def save_cfr_model(cfr_result: Dict[str, Any], filename: str = None) -> str:
    """
    Speichert das CFR-Ergebnis.

    Args:
        cfr_result: CFR-Trainingsergebnis Dictionary
        filename: Optionaler Dateiname

    Returns:
        Pfad zur gespeicherten Modelldatei
    """
    # Modellverzeichnis erstellen
    models_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "experiments",
        "models",
    )
    os.makedirs(models_dir, exist_ok=True)

    # Dateinamen generieren
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cfr_model_{timestamp}.pkl"

    filepath = os.path.join(models_dir, filename)

    try:
        # Basisfelder (immer vorhanden)
        saveable_result: Dict[str, Any] = {
            "average_strategy": cfr_result.get("average_strategy", {}),
            "iterations": cfr_result.get("iterations", 0),
            "final_utility": cfr_result.get("final_utility", 0.0),
            "is_fallback": cfr_result.get("is_fallback", False),
        }

        # Wichtige Diagnosefelder – nur hinzufügen, wenn vorhanden, damit alte Artefakte kompatibel bleiben
        optional_keys = [
            "training_metrics",            # aggregierte Abschlussmetriken
            "utility_history",            # Verlauf der Iterationsnutzen
            "exploration_history",        # Exploration pro Iteration (falls genutzt)
            "strategy_checkpoints",       # gespeicherte Strategie-Snapshots
            "regret_sum",                 # vollständige Regret-Struktur (Analyse / Fortsetzung)
            "strategy_sum",               # akkumulierte Strategie-Summen
            "model_type",
            "training_method",
            "created_at",
            "notes",
        ]
        for k in optional_keys:
            if k in cfr_result and cfr_result.get(k) is not None:
                saveable_result[k] = cfr_result[k]

        # Meta: Kennzeichnen als "full_diagnostics" falls mehr als nur die Basis gespeichert wurde
        saveable_result["contains_diagnostics"] = any(
            k in saveable_result for k in ("training_metrics", "utility_history", "strategy_checkpoints")
        )

        with open(filepath, "wb") as f:
            pickle.dump(saveable_result, f)
        logger.info(
            "CFR Modell gespeichert unter %s (keys=%s)",
            filepath,
            ",".join(sorted(saveable_result.keys())),
        )
        if not saveable_result.get("training_metrics"):
            logger.warning("Hinweis: training_metrics fehlen im gespeicherten Artefakt – prüfen, ob Training korrekt lief.")
        return filepath
    except Exception as e:
        logger.error(f"Fehler beim Speichern des CFR Modells: {e}")
        return None


def load_cfr_model(filename: str) -> Dict[str, Any]:
    """
    Lädt ein gespeichertes CFR-Modell.

    Args:
        filename: Name der Modelldatei

    Returns:
        Geladenes CFR-Ergebnis Dictionary
    """
    models_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "experiments",
        "models",
    )
    filepath = os.path.join(models_dir, filename)

    try:
        with open(filepath, "rb") as f:
            cfr_result = pickle.load(f)
        logger.info(f"CFR Modell geladen von {filepath}")
        return cfr_result
    except Exception as e:
        logger.error(f"Fehler beim Laden des CFR Modells: {e}")
        return create_simple_cfr_strategy()  # Fallback zur einfachen Strategie


def create_simple_cfr_strategy() -> Dict[str, Any]:
    """
    Erstellt eine einfache Fallback-CFR-Strategie für den Fall,
    dass das Training fehlschlägt oder keine geeigneten Daten vorhanden sind.

    Diese einfache Strategie enthält rudimentäre Wahrscheinlichkeitsverteilungen
    für verschiedene Spielsituationen, basierend auf Poker-Grundprinzipien.

    Returns:
        Dict[str, Any]: Einfache CFR-Strategie mit Metadaten
    """
    logger.warning(
        "Konnte keine validen Spielzustände für das CFR-Training extrahieren!"
    )
    logger.warning(
        "Erstelle erweiterte CFR-Fallback-Strategie (vereinfachte Heuristik)"
    )
    logger.info(
        "Hinweis: Diese Fallback-Strategie verwendet keine echten Trainingsdaten"
    )

    # Einfache heuristische Strategie als Dictionary
    # Schlüssel sind vereinfachte Informationssets der Form "Handtyp|Runde|History"
    simple_strategy = {}

    # Preflop-Strategien für verschiedene Handtypen
    premium_hands = ["AA", "KK", "QQ", "AK", "JJ"]
    strong_hands = ["TT", "99", "AQ", "AJ", "KQ"]
    medium_hands = ["88", "77", "AT", "KJ", "QJ"]
    weak_hands = ["66", "55", "KT", "QT", "JT"]

    # Premium-Hände
    for hand_type in premium_hands:
        simple_strategy[f"{hand_type}||preflop|"] = {
            "fold": 0.0,
            "check": 0.1,
            "call": 0.3,
            "raise": 0.6,
        }
        simple_strategy[f"{hand_type}||preflop|r"] = {
            "fold": 0.0,
            "check": 0.0,
            "call": 0.3,
            "raise": 0.7,
        }
        simple_strategy[f"{hand_type}||flop|"] = {
            "fold": 0.0,
            "check": 0.3,
            "call": 0.3,
            "raise": 0.4,
        }
        simple_strategy[f"{hand_type}||turn|"] = {
            "fold": 0.1,
            "check": 0.3,
            "call": 0.4,
            "raise": 0.2,
        }
        simple_strategy[f"{hand_type}||river|"] = {
            "fold": 0.1,
            "check": 0.4,
            "call": 0.4,
            "raise": 0.1,
        }

    # Starke Hände
    for hand_type in strong_hands:
        simple_strategy[f"{hand_type}||preflop|"] = {
            "fold": 0.1,
            "check": 0.2,
            "call": 0.6,
            "raise": 0.1,
        }
        simple_strategy[f"{hand_type}||preflop|r"] = {
            "fold": 0.1,
            "check": 0.0,
            "call": 0.7,
            "raise": 0.2,
        }
        simple_strategy[f"{hand_type}||flop|"] = {
            "fold": 0.1,
            "check": 0.4,
            "call": 0.4,
            "raise": 0.1,
        }
        simple_strategy[f"{hand_type}||turn|"] = {
            "fold": 0.2,
            "check": 0.4,
            "call": 0.3,
            "raise": 0.1,
        }
        simple_strategy[f"{hand_type}||river|"] = {
            "fold": 0.3,
            "check": 0.5,
            "call": 0.2,
            "raise": 0.0,
        }

    # Mittlere Hände
    for hand_type in medium_hands:
        simple_strategy[f"{hand_type}||preflop|"] = {
            "fold": 0.2,
            "check": 0.2,
            "call": 0.6,
            "raise": 0.0,
        }
        simple_strategy[f"{hand_type}||preflop|r"] = {
            "fold": 0.3,
            "check": 0.0,
            "call": 0.7,
            "raise": 0.0,
        }
        simple_strategy[f"{hand_type}||flop|"] = {
            "fold": 0.3,
            "check": 0.5,
            "call": 0.2,
            "raise": 0.0,
        }
        simple_strategy[f"{hand_type}||turn|"] = {
            "fold": 0.4,
            "check": 0.5,
            "call": 0.1,
            "raise": 0.0,
        }
        simple_strategy[f"{hand_type}||river|"] = {
            "fold": 0.5,
            "check": 0.4,
            "call": 0.1,
            "raise": 0.0,
        }

    # Schwache Hände
    for hand_type in weak_hands:
        simple_strategy[f"{hand_type}||preflop|"] = {
            "fold": 0.4,
            "check": 0.3,
            "call": 0.3,
            "raise": 0.0,
        }
        simple_strategy[f"{hand_type}||preflop|r"] = {
            "fold": 0.6,
            "check": 0.0,
            "call": 0.4,
            "raise": 0.0,
        }
        simple_strategy[f"{hand_type}||flop|"] = {
            "fold": 0.5,
            "check": 0.4,
            "call": 0.1,
            "raise": 0.0,
        }
        simple_strategy[f"{hand_type}||turn|"] = {
            "fold": 0.6,
            "check": 0.3,
            "call": 0.1,
            "raise": 0.0,
        }
        simple_strategy[f"{hand_type}||river|"] = {
            "fold": 0.7,
            "check": 0.2,
            "call": 0.1,
            "raise": 0.0,
        }

    # Default-Strategien für jede Runde
    simple_strategy["default|preflop"] = {
        "fold": 0.4,
        "check": 0.3,
        "call": 0.2,
        "raise": 0.1,
    }
    simple_strategy["default|flop"] = {
        "fold": 0.4,
        "check": 0.5,
        "call": 0.1,
        "raise": 0.0,
    }
    simple_strategy["default|turn"] = {
        "fold": 0.5,
        "check": 0.4,
        "call": 0.1,
        "raise": 0.0,
    }
    simple_strategy["default|river"] = {
        "fold": 0.6,
        "check": 0.3,
        "call": 0.1,
        "raise": 0.0,
    }

    # Strategien für verschiedene Community-Card-Typen (vereinfacht)
    simple_strategy["pair|flop"] = {
        "fold": 0.2,
        "check": 0.5,
        "call": 0.2,
        "raise": 0.1,
    }
    simple_strategy["suited|flop"] = {
        "fold": 0.3,
        "check": 0.4,
        "call": 0.2,
        "raise": 0.1,
    }
    simple_strategy["high_card|flop"] = {
        "fold": 0.5,
        "check": 0.3,
        "call": 0.1,
        "raise": 0.1,
    }

    # Allgemeine Strategien für Aktionshistorien
    simple_strategy["any|preflop|r"] = {
        "fold": 0.4,
        "check": 0.0,
        "call": 0.5,
        "raise": 0.1,
    }
    simple_strategy["any|preflop|rr"] = {
        "fold": 0.6,
        "check": 0.0,
        "call": 0.4,
        "raise": 0.0,
    }
    simple_strategy["any|flop|c"] = {
        "fold": 0.3,
        "check": 0.5,
        "call": 0.1,
        "raise": 0.1,
    }
    simple_strategy["any|flop|r"] = {
        "fold": 0.5,
        "check": 0.0,
        "call": 0.4,
        "raise": 0.1,
    }
    simple_strategy["any|turn|c"] = {
        "fold": 0.4,
        "check": 0.4,
        "call": 0.1,
        "raise": 0.1,
    }
    simple_strategy["any|river|c"] = {
        "fold": 0.5,
        "check": 0.4,
        "call": 0.1,
        "raise": 0.0,
    }

    # Konvertiere zu richtigem Format für den CFR-Agenten
    avg_strategy = {}
    for key, value in simple_strategy.items():
        avg_strategy[key] = value

    return {
        "average_strategy": avg_strategy,
        "regret_sum": {},
        "strategy_sum": avg_strategy.copy(),  # Kopiere für konsistente Struktur
        "iterations": 0,
        "final_utility": 0.0,
        "utility_history": [],
        "is_fallback": True,
        "model_type": "cfr",
        "training_method": "fallback_heuristic",
        "created_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "notes": (
            "Diese Strategie wurde automatisch als Fallback generiert, da keine "
            "gültigen Spielzustände aus den Trainingsdaten extrahiert werden konnten."
        ),
    }


def run_cfr_diagnostic(num_players: int = 2,
                       iterations: int = 500,
                       diversified_states: int = 12) -> Dict[str, Any]:
    """Führt einen CFR Diagnose-Lauf mit deaktivierten Limitern aus.

    Liefert Kernkennzahlen zur Strategieabdeckung ohne Pruning/Budget-Einflüsse.
    """
    states = create_diversified_start_states(num_players=num_players, n_states=diversified_states)
    trainer = CFRTrainer(
        max_recursion_depth=250,
        exploration=0.05,
        iterate_all_players=True,
        enable_pruning=False,
        use_node_budget=False,
        enable_regret_discount=False,
        enable_small_regret_boost=False,
        diagnostic_mode=True,
    )
    result = trainer.train_cfr_multi(states, iterations)
    avg = result['average_strategy']
    coverage = len(avg)
    logger.info(
        f"Diagnostic Lauf abgeschlossen: info_sets={coverage} iterations={result['iterations']} nodes={trainer.total_nodes_processed} memo_hits={trainer.memo_hits}"
    )
    return {
        'cfr_result': result,
        'info_set_count': coverage,
        'nodes_processed': trainer.total_nodes_processed,
        'memo_hits': trainer.memo_hits,
        'node_budget_hits': trainer.node_budget_hits,
        'prune_skips': trainer.prune_skips,
        'training_metrics': result.get('training_metrics', {}),
    }


def run_cfr_evaluation_pipeline(data: Optional[pd.DataFrame] = None,
                                num_players: int = 2,
                                iterations: int = 600,
                                diversified_states: int = 16,
                                diagnostic_mode: bool = False,
                                evaluate: bool = True,
                                max_nodes_per_iteration: Optional[int] = None,
                                enable_pruning: bool = False,
                                prune_threshold: float = 0.01,
                                prune_warmup: int = 50) -> Dict[str, Any]:
    """Trainiert (Multi-State) CFR und evaluiert optional auf bereitgestellten Daten.

    Args:
        data: Optionaler DataFrame mit Spalten ['game_id','player_id','action', ...] für Evaluation.
        num_players: Anzahl Spieler zur Generierung künstlicher Root-States falls nötig.
        iterations: CFR Iterationen.
        diversified_states: Anzahl diversifizierter Startzustände.
        diagnostic_mode: Aktiviert heuristikfreie Analyse (kein Pruning/Budget/Discounting).
        evaluate: Ob evaluate_cfr_on_game_data ausgeführt werden soll (falls Daten vorhanden).

    Returns:
        Dict mit Trainingsergebnis, (optional) Evaluation und Metriken.
    """
    states = create_diversified_start_states(num_players=num_players, n_states=diversified_states)
    trainer = CFRTrainer(
        max_recursion_depth=250,
        exploration=0.05,
        iterate_all_players=True,
        enable_pruning=(enable_pruning and not diagnostic_mode),
        prune_threshold=prune_threshold,
        prune_warmup=prune_warmup,
        use_node_budget=(max_nodes_per_iteration is not None and not diagnostic_mode),
        max_nodes_per_iteration=max_nodes_per_iteration,
        enable_regret_discount=not diagnostic_mode,
        enable_small_regret_boost=not diagnostic_mode,
        diagnostic_mode=diagnostic_mode,
    )
    train_result = trainer.train_cfr_multi(states, iterations)
    eval_result: Optional[Dict[str, Any]] = None
    if evaluate and data is not None:
        try:
            eval_result = evaluate_cfr_on_game_data(
                strategy=train_result['average_strategy'],
                test_data=data,
                use_abstract_info=True,
                info_set_transform=None,
            )
        except Exception as e:
            eval_result = {"error": f"evaluation_failed: {e}"}
    return {
        'training': train_result,
        'evaluation': eval_result,
        'diagnostic_mode': diagnostic_mode,
        'info_sets': len(train_result.get('average_strategy', {})),
        'nodes_processed': trainer.total_nodes_processed,
        'metrics': train_result.get('training_metrics', {}),
    }


def benchmark_cfr_modes(iterations: int = 300,
                        diversified_states: int = 12,
                        num_players: int = 2) -> Dict[str, Any]:
    """Vergleicht Kernmetriken zwischen diagnostic_mode=True und False.

    Returns Dict mit Metrikvergleichen (info_sets, nodes, nodes_per_iteration, branch_factor_est).
    """
    diag = run_cfr_evaluation_pipeline(data=None,
                                       num_players=num_players,
                                       iterations=iterations,
                                       diversified_states=diversified_states,
                                       diagnostic_mode=True,
                                       evaluate=False)
    normal = run_cfr_evaluation_pipeline(data=None,
                                         num_players=num_players,
                                         iterations=iterations,
                                         diversified_states=diversified_states,
                                         diagnostic_mode=False,
                                         evaluate=False)
    def extract(d: Dict[str, Any]) -> Dict[str, float]:
        m = d.get('metrics', {})
        return {
            'info_sets': float(m.get('info_sets', d.get('info_sets', 0))),
            'nodes_processed': float(d.get('nodes_processed', 0)),
            'nodes_per_iteration': float(m.get('nodes_per_iteration', 0.0)),
            'branch_factor_est': float(m.get('branch_factor_est', 0.0)),
        }
    diag_m = extract(diag)
    normal_m = extract(normal)
    ratio = {
        k: (diag_m[k] / normal_m[k] if normal_m.get(k) not in (0, None) else None)
        for k in diag_m.keys()
    }
    summary = {
        'diagnostic': diag_m,
        'normal': normal_m,
        'ratio_diag_over_normal': ratio,
        'iterations': iterations,
        'diversified_states': diversified_states,
        'num_players': num_players,
    }
    logger.info(
        "Benchmark diagnostic vs normal: "
        + ", ".join(
            f"{k} diag={diag_m[k]:.1f} norm={normal_m[k]:.1f} ratio={ratio[k]:.2f}" if ratio[k] is not None else f"{k} diag={diag_m[k]:.1f} norm={normal_m[k]:.1f}"
            for k in diag_m
        )
    )
    return summary


def benchmark_cfr_constrained(iterations: int = 400,
                              diversified_states: int = 16,
                              num_players: int = 2,
                              max_nodes_per_iteration: int = 500,
                              prune_threshold: float = 0.01,
                              prune_warmup: int = 30) -> Dict[str, Any]:
    """Benchmark: Diagnostic (unbegrenzt) vs. Constrained (Node-Budget + Pruning).

    Ziel: Sichtbar machen, wie stark Budget & Pruning die Abdeckung (info_sets) und Knotenzahl reduzieren.
    """
    diag = run_cfr_evaluation_pipeline(
        data=None,
        num_players=num_players,
        iterations=iterations,
        diversified_states=diversified_states,
        diagnostic_mode=True,
        evaluate=False,
    )
    constrained = run_cfr_evaluation_pipeline(
        data=None,
        num_players=num_players,
        iterations=iterations,
        diversified_states=diversified_states,
        diagnostic_mode=False,
        evaluate=False,
        max_nodes_per_iteration=max_nodes_per_iteration,
        enable_pruning=True,
        prune_threshold=prune_threshold,
        prune_warmup=prune_warmup,
    )
    def pick(d: Dict[str, Any]) -> Dict[str, float]:
        m = d.get('metrics', {})
        return {
            'info_sets': float(m.get('info_sets', d.get('info_sets', 0))),
            'nodes_processed': float(d.get('nodes_processed', 0)),
            'nodes_per_iteration': float(m.get('nodes_per_iteration', 0.0)),
            'branch_factor_est': float(m.get('branch_factor_est', 0.0)),
        }
    d_m = pick(diag); c_m = pick(constrained)
    ratios = {k: (c_m[k] / d_m[k] if d_m[k] not in (0, None) else None) for k in d_m}
    logger.info(
        "Constrained Benchmark: " + ", ".join(
            f"{k} diag={d_m[k]:.1f} constr={c_m[k]:.1f} ratio={ratios[k]:.2f}" if ratios[k] is not None else f"{k} diag={d_m[k]:.1f} constr={c_m[k]:.1f}"
            for k in d_m
        ) + f" | budget={max_nodes_per_iteration} pruning(th={prune_threshold}, warmup={prune_warmup})"
    )
    return {
        'diagnostic': d_m,
        'constrained': c_m,
        'ratio_constrained_over_diagnostic': ratios,
        'iterations': iterations,
        'diversified_states': diversified_states,
        'num_players': num_players,
        'max_nodes_per_iteration': max_nodes_per_iteration,
        'prune_threshold': prune_threshold,
        'prune_warmup': prune_warmup,
    }
