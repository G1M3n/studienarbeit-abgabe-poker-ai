"""
Texas Hold'em Poker-Simulator.

Dieses Modul enthält Klassen und Funktionen zur Simulation von Texas Hold'em Poker-Spielen.
Es bietet Datenstrukturen für Spielzustände, Karten und Spielerstrategien und
implementiert die Spiellogik und Handwertberechnung.
"""

import itertools
import logging
import os
import random
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Logger konfigurieren
logger = logging.getLogger(__name__)


# Lade Konfigurationswerte aus der YAML-Datei
try:
    # Versuche zuerst relativen Import (wenn als Modul importiert)
    from .utils import load_config
except ImportError:
    # Wenn das nicht funktioniert, versuche absoluten Import (wenn direkt ausgeführt)
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from src.utils import load_config
    except ImportError:
        load_config = None
        logger.warning(
            "Konnte utils.load_config nicht importieren. Verwende Standardwerte."
        )

# Laden der Poker-Konfiguration mit Fallback-Werten
try:
    if load_config:
        poker_config = load_config("poker_config")
        # Spieleinstellungen aus Konfiguration laden
        PLAYER_COUNT = int(
            poker_config["game_settings"].get("player_count", 6)
        )
        NUM_GAMES = int(poker_config["game_settings"].get("num_games", 1000))
        SMALL_BLIND = int(poker_config["game_settings"].get("small_blind", 50))
        BIG_BLIND = int(poker_config["game_settings"].get("big_blind", 100))
        START_CHIPS = int(
            poker_config["game_settings"].get("start_chips", 2000)
        )
        RANDOM_SEED = int(poker_config["game_settings"].get("random_seed", 42))

        # Erweiterte Einstellungen
        MAX_RAISES_PER_ROUND = int(
            poker_config["game_settings"].get("max_raises_per_round", 3)
        )
        PREFLOP_MIN_RAISE = int(
            poker_config["rounds"].get("preflop_min_raise", 2)
        )
        POSTFLOP_MIN_RAISE = int(
            poker_config["rounds"].get("postflop_min_raise", 1)
        )

        # Sessions Konfiguration laden, falls vorhanden
        SESSIONS = poker_config.get("sessions", None)

        logger.info(
            f"Poker-Konfiguration aus YAML geladen: {NUM_GAMES} Spiele, {PLAYER_COUNT} Spieler, BB={BIG_BLIND}"
        )
        if SESSIONS:
            logger.info(
                f"Sessions konfiguriert: {len(SESSIONS)} Sessions gefunden"
            )
        # Neues Logging-Intervall für Invarianten
        logging_cfg = poker_config.get('logging', {}) if isinstance(poker_config, dict) else {}
        INVARIANTS_INTERVAL = int(logging_cfg.get('invariants_interval', 50))
        AUTO_CORRECT_CHIP_SUM = bool(logging_cfg.get('auto_correct_chip_sum', True))
    else:
        raise ImportError("load_config nicht verfügbar")
except Exception as e:
    # Fallback auf Standardwerte, wenn Konfiguration nicht geladen werden kann
    logger.warning(f"Konnte Poker-Konfiguration nicht laden: {e}")
    logger.warning("Verwende Standardwerte für Poker-Simulation")
    PLAYER_COUNT = int(os.environ.get("PLAYER_COUNT", 6))
    NUM_GAMES = int(os.environ.get("NUM_GAMES", 200))
    SMALL_BLIND = int(os.environ.get("SMALL_BLIND", 50))
    BIG_BLIND = int(os.environ.get("BIG_BLIND", 100))
    START_CHIPS = int(os.environ.get("START_CHIPS", 2000))
    RANDOM_SEED = int(os.environ.get("RANDOM_SEED", 42))
    MAX_RAISES_PER_ROUND = 3
    PREFLOP_MIN_RAISE = 2
    POSTFLOP_MIN_RAISE = 1
    SESSIONS = None


class Stage(Enum):
    """Poker Spielphasen"""

    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3


class Suit(Enum):
    HEARTS = "H"
    DIAMONDS = "D"
    CLUBS = "C"
    SPADES = "S"


class Rank(Enum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14


class Action(Enum):
    FOLD = "fold"
    CALL = "call"
    RAISE = "raise"
    CHECK = "check"
    ALL_IN = "all_in"


class HandRank(Enum):
    HIGH_CARD = 1
    PAIR = 2
    TWO_PAIR = 3
    THREE_OF_A_KIND = 4
    STRAIGHT = 5
    FLUSH = 6
    FULL_HOUSE = 7
    FOUR_OF_A_KIND = 8
    STRAIGHT_FLUSH = 9
    ROYAL_FLUSH = 10


@dataclass
class Card:
    rank: Rank
    suit: Suit

    def __str__(self):
        return f"{self.rank.value}{self.suit.value}"

    def __repr__(self):
        return self.__str__()


@dataclass
class Player:
    id: int
    chips: int
    hole_cards: List[Card]
    is_active: bool = True
    current_bet: int = 0
    total_invested: int = 0
    is_all_in: bool = False
    initial_chips_block: int = None  # NEU: Für Mixed-Block-Kontrolle
    folded: bool = False  # Zeigt an, ob der Spieler gefoldet hat

    def __init__(self, id, chips, hole_cards=None):
        self.id = id
        self.chips = chips
        self.hole_cards = hole_cards if hole_cards is not None else []
        self.folded = False
        self.is_active = True
        self.current_bet = 0
        self.total_invested = 0
        self.is_all_in = False
        self.initial_chips_block = None
        self.final_chips = chips

    def clone(self):
        """Erstellt eine vollständige Kopie des Players für CFR."""
        player_copy = Player(
            id=self.id,
            chips=self.chips,
            hole_cards=(
                self.hole_cards.copy()
                if hasattr(self, "hole_cards") and self.hole_cards
                else []
            ),
        )

        # Explizite Initialisierung aller Attribute mit Standardwerten
        player_copy.folded = False
        player_copy.is_active = True
        player_copy.current_bet = 0
        player_copy.total_invested = 0
        player_copy.is_all_in = False
        player_copy.initial_chips_block = None
        player_copy.final_chips = self.chips

        # Dann sichere Kopie der Attribute vom Original, falls vorhanden
        for attr in [
            "is_active",
            "current_bet",
            "total_invested",
            "is_all_in",
            "initial_chips_block",
            "folded",
            "final_chips",
        ]:
            try:
                if hasattr(self, attr):
                    value = getattr(self, attr)
                    setattr(player_copy, attr, value)
            except Exception as e:
                import logging

                logger = logging.getLogger("poker_ml")
                logger.warning(f"Fehler beim Kopieren von {attr}: {e}")

        return player_copy

    @property
    def stack(self):
        """Alias für chips, für Kompatibilität mit Deep CFR."""
        return self.chips


class PokerHand:
    """
    Repräsentiert eine Pokerhand und berechnet deren Wertigkeit.

    Diese Klasse bewertet eine 5-Karten-Pokerhand und bestimmt deren Rang
    (Royal Flush, Straight Flush, Four of a Kind, etc.) sowie Kicker-Karten
    für den Fall von Gleichständen.
    """

    def __init__(self, cards: List[Card]):
        """
        Initialisiert eine Pokerhand und bewertet sie.

        Args:
            cards: Liste von 5 Karten, die die Pokerhand bilden
        """
        self.cards = sorted(cards, key=lambda x: x.rank.value, reverse=True)
        self.rank, self.kickers = self._evaluate_hand()

    def _evaluate_hand(self) -> Tuple[HandRank, List[int]]:
        """
        Bewertet die Pokerhand und bestimmt den Rang und Kicker-Karten.

        Returns:
            Tuple aus HandRank (Typ der Hand) und einer Liste von Kicker-Werten
            für die Auflösung von Gleichständen
        """
        ranks = [card.rank.value for card in self.cards]
        suits = [card.suit for card in self.cards]
        rank_counts = {rank: ranks.count(rank) for rank in set(ranks)}

        is_flush = len(set(suits)) == 1
        is_straight = self._is_straight(ranks)

        # Royal Flush
        if is_flush and is_straight and min(ranks) == 10:
            return HandRank.ROYAL_FLUSH, [14]

        # Straight Flush
        if is_flush and is_straight:
            return HandRank.STRAIGHT_FLUSH, [max(ranks)]

        # Four of a Kind
        if 4 in rank_counts.values():
            quad_rank = [
                rank for rank, count in rank_counts.items() if count == 4
            ][0]
            kicker = [
                rank for rank, count in rank_counts.items() if count == 1
            ][0]
            return HandRank.FOUR_OF_A_KIND, [quad_rank, kicker]

        # Full House
        if 3 in rank_counts.values() and 2 in rank_counts.values():
            trips = [
                rank for rank, count in rank_counts.items() if count == 3
            ][0]
            pair = [rank for rank, count in rank_counts.items() if count == 2][
                0
            ]
            return HandRank.FULL_HOUSE, [trips, pair]

        # Flush
        if is_flush:
            return HandRank.FLUSH, sorted(ranks, reverse=True)

        # Straight
        if is_straight:
            return HandRank.STRAIGHT, [max(ranks)]

        # Three of a Kind
        if 3 in rank_counts.values():
            trips = [
                rank for rank, count in rank_counts.items() if count == 3
            ][0]
            kickers = sorted(
                [rank for rank, count in rank_counts.items() if count == 1],
                reverse=True,
            )
            return HandRank.THREE_OF_A_KIND, [trips] + kickers

        # Two Pair
        pairs = [rank for rank, count in rank_counts.items() if count == 2]
        if len(pairs) == 2:
            kicker = [
                rank for rank, count in rank_counts.items() if count == 1
            ][0]
            return HandRank.TWO_PAIR, sorted(pairs, reverse=True) + [kicker]

        # One Pair
        if len(pairs) == 1:
            kickers = sorted(
                [rank for rank, count in rank_counts.items() if count == 1],
                reverse=True,
            )
            return HandRank.PAIR, [pairs[0]] + kickers

        # High Card
        return HandRank.HIGH_CARD, sorted(ranks, reverse=True)

    def _is_straight(self, ranks: List[int]) -> bool:
        """
        Überprüft, ob die gegebenen Kartenwerte einen Straight bilden.

        Args:
            ranks: Liste von Kartenwerten

        Returns:
            True, wenn die Karten einen Straight bilden, sonst False
        """
        unique_ranks = sorted(set(ranks))
        if len(unique_ranks) < 5:
            return False

        # Check for regular straight
        for i in range(len(unique_ranks) - 4):
            if unique_ranks[i + 4] - unique_ranks[i] == 4:
                return True

        # Check for A-2-3-4-5 straight (wheel)
        if set(unique_ranks) >= {14, 2, 3, 4, 5}:
            return True

        return False

    def __gt__(self, other):
        if self.rank.value != other.rank.value:
            return self.rank.value > other.rank.value

        for my_kicker, other_kicker in zip(self.kickers, other.kickers):
            if my_kicker != other_kicker:
                return my_kicker > other_kicker

        return False

    def __eq__(self, other):
        return self.rank == other.rank and self.kickers == other.kickers


class PokerSimulator:
    """
    Simuliert Texas Hold'em Poker-Spiele mit verschiedenen Spielerstrategien.

    Diese Klasse verwaltet den Spielzustand, die Kartenzuteilung, die Spiellogik
    und die Spielerinteraktionen für eine vollständige Texas Hold'em-Simulation.
    """

    def __init__(self):
        """Initialisiert einen neuen Poker-Simulator mit Standardeinstellungen."""
        self.deck = self._create_deck()
        self.strategies = {}
        self.small_blind = SMALL_BLIND
        self.big_blind = BIG_BLIND
        self.start_chips = START_CHIPS
        self._setup_default_strategies()
        # Konfigurierbares Intervall für Chip-Summen-Invariant (Fallback 50)
        self.invariants_interval = globals().get('INVARIANTS_INTERVAL', 50)
        self._last_community_cards = []  # Für Sidepot-Logik
        self.total_chips_initial = None  # Für Chip-Summen-Check
        # Flag für automatische Chip-Summen-Korrektur (per Konfiguration deaktivierbar)
        self.auto_correct_chip_sum = globals().get('AUTO_CORRECT_CHIP_SUM', True)

    def _create_deck(self) -> List[Card]:
        """
        Erstellt ein komplettes Kartenspiel mit 52 Karten.

        Returns:
            Liste mit allen 52 Karten eines Standard-Decks
        """
        return [Card(rank, suit) for rank in Rank for suit in Suit]

    def _setup_default_strategies(self):
        self.strategies["random"] = self._random_strategy
        self.strategies["aggressive"] = self._aggressive_strategy
        self.strategies["tight"] = self._tight_strategy
        self.strategies["CFR_policy"] = self._cfr_strategy

    def _random_strategy(
        self,
        player: Player,
        pot: int,
        to_call: int,
        community_cards: List[Card],
        betting_round: str,
        stack_to_pot_ratio: Optional[float] = None,
    ) -> Tuple[Action, int]:
        """
        Zufällige Entscheidungsstrategie mit Handstärke-Bewertung.

        Berücksichtigt Handstärke, Rundenlogik, SPR (Stack-to-Pot-Ratio)
        und enthält einen Bluff-Faktor.

        Args:
            player: Spieler, der die Entscheidung trifft
            pot: Aktueller Pot
            to_call: Betrag, der zum Callen benötigt wird
            community_cards: Gemeinschaftskarten
            betting_round: Aktuelle Setzrunde (preflop, flop, turn, river)
            stack_to_pot_ratio: Verhältnis von Stack zu Pot (optional)

        Returns:
            Tuple aus gewählter Aktion und Einsatzbetrag
        """
        if to_call > player.chips:
            return Action.FOLD, 0
        hand_features = self._evaluate_hand_strength(
            player.hole_cards, community_cards
        )
        hand_strength = hand_features["hand_strength"]
        # Bluff-Faktor: 10% Chance auf Raise, wenn noch Chips vorhanden und nicht zu hoher to_call
        if (
            player.chips > 0
            and to_call < player.chips // 2
            and random.random() < 0.1
        ):
            return Action.RAISE, min(to_call * 2, player.chips)
        # SPR-Logik
        if stack_to_pot_ratio is not None:
            if stack_to_pot_ratio > 6:
                if hand_strength > 0.7:
                    return Action.RAISE, min(pot // 2, player.chips)
                elif hand_strength > 0.4:
                    return Action.CALL, to_call
                else:
                    return Action.FOLD, 0
            elif stack_to_pot_ratio < 2:
                if hand_strength > 0.7:
                    return Action.RAISE, player.chips  # All-In
                else:
                    return Action.FOLD, 0
            else:
                if hand_strength > 0.6:
                    return Action.RAISE, min(to_call * 2, player.chips)
                elif hand_strength > 0.4:
                    return Action.CALL, to_call
                else:
                    return Action.FOLD, 0
        # Fallback: bisherige Logik
        if betting_round == "preflop":
            strong = 0.7  # Schwelle gesenkt
            medium = 0.4
        elif betting_round == "flop":
            strong = 0.6
            medium = 0.3
        elif betting_round == "turn":
            strong = 0.65
            medium = 0.35
        elif betting_round == "river":
            strong = 0.8
            medium = 0.5
        else:
            strong = 0.6
            medium = 0.3
        if hand_strength > strong:
            if to_call == 0:
                return Action.RAISE, min(pot // 2, player.chips)
            else:
                return Action.RAISE, min(to_call * 2, player.chips)
        elif hand_strength > medium:
            if to_call == 0:
                return Action.CHECK, 0
            elif to_call <= pot // 3:
                return Action.CALL, to_call
            else:
                return Action.FOLD, 0
        else:
            if to_call == 0:
                return Action.CHECK, 0
            else:
                return Action.FOLD, 0

    def _aggressive_strategy(
        self,
        player: Player,
        pot: int,
        to_call: int,
        community_cards: List[Card],
        betting_round: str,
        stack_to_pot_ratio: float = None,
    ) -> Tuple[Action, int]:
        """Aggressive Strategie – delegiert an generische Strategielogik."""
        return self._generic_strategy_decision(
            profile="aggressive",
            player=player,
            pot=pot,
            to_call=to_call,
            community_cards=community_cards,
            betting_round=betting_round,
            stack_to_pot_ratio=stack_to_pot_ratio,
        )

    def _tight_strategy(
        self,
        player: Player,
        pot: int,
        to_call: int,
        community_cards: List[Card],
        betting_round: str,
        stack_to_pot_ratio: float = None,
    ) -> Tuple[Action, int]:
        """Tight Strategie – delegiert an generische Strategielogik."""
        return self._generic_strategy_decision(
            profile="tight",
            player=player,
            pot=pot,
            to_call=to_call,
            community_cards=community_cards,
            betting_round=betting_round,
            stack_to_pot_ratio=stack_to_pot_ratio,
        )

    def _cfr_strategy(
        self,
        player: Player,
        pot: int,
        to_call: int,
        community_cards: List[Card],
        betting_round: str,
        stack_to_pot_ratio: float = None,
    ) -> Tuple[Action, int]:
        """CFR-basierte Strategie – delegiert an generische Strategielogik."""
        return self._generic_strategy_decision(
            profile="cfr",
            player=player,
            pot=pot,
            to_call=to_call,
            community_cards=community_cards,
            betting_round=betting_round,
            stack_to_pot_ratio=stack_to_pot_ratio,
        )

    def _generic_strategy_decision(
        self,
        profile: str,
        player: Player,
        pot: int,
        to_call: int,
        community_cards: List[Card],
        betting_round: str,
        stack_to_pot_ratio: float | None,
    ) -> Tuple[Action, int]:
        """Generischer Entscheidungs-Algorithmus für mehrere Strategietypen.

        Vereinheitlicht die zuvor duplizierte Logik von _aggressive_strategy,
        _tight_strategy und _cfr_strategy. Unterschiede werden über Parameter-
        Tabellen (Thresholds & SPR-Regeln) gesteuert.
        """
        if to_call > player.chips:
            return Action.FOLD, 0
        hand_strength = self._evaluate_hand_strength(
            player.hole_cards, community_cards
        )["hand_strength"]

        # Bluff-Komponente nur für aggressives Profil
        if (
            profile == "aggressive"
            and player.chips > 0
            and to_call < max(1, player.chips // 2)
            and random.random() < 0.2
        ):
            return Action.RAISE, min(max(1, to_call * 3), player.chips)

        # SPR-bedingte Anpassungen: (min_strength_raise, min_strength_call)
        spr_rules = {
            "aggressive": {
                "high": (0.5, 0.2),
                "mid": (0.4, 0.2),
            },
            "tight": {
                "high": (0.8, 0.5),
                "mid": (0.7, 0.5),
            },
            "cfr": {
                "high": (0.7, 0.4),
                "mid": (0.6, 0.4),
            },
        }

        # Rundenabhängige Thresholds: (strong, medium)
        round_thresholds = {
            "aggressive": {
                "preflop": (0.6, 0.3),
                "flop": (0.5, 0.2),
                "turn": (0.55, 0.25),
                "river": (0.7, 0.4),
                "default": (0.5, 0.2),
            },
            "tight": {
                "preflop": (0.9, 0.6),
                "flop": (0.8, 0.5),
                "turn": (0.85, 0.55),
                "river": (0.95, 0.7),
                "default": (0.8, 0.5),
            },
            "cfr": {
                "preflop": (0.8, 0.5),
                "flop": (0.7, 0.4),
                "turn": (0.75, 0.45),
                "river": (0.85, 0.6),
                "default": (0.7, 0.4),
            },
        }

        thresholds = round_thresholds[profile].get(
            betting_round, round_thresholds[profile]["default"]
        )
        strong, medium = thresholds

        # SPR Logik
        if stack_to_pot_ratio is not None:
            spr = stack_to_pot_ratio
            if spr > 6:
                min_r, min_c = spr_rules[profile]["high"]
                if hand_strength > min_r:
                    return Action.RAISE, min(pot if profile == "aggressive" else pot // 2, player.chips)
                if hand_strength > min_c:
                    return Action.CALL, to_call
                return Action.FOLD, 0
            if spr < 2:
                min_r, _ = spr_rules[profile]["high"]
                if hand_strength > min_r:
                    return Action.RAISE, player.chips
                return Action.FOLD, 0
            # middle SPR
            min_r, min_c = spr_rules[profile]["mid"]
            if hand_strength > min_r:
                mult = 3 if profile in ("aggressive", "cfr") else 2
                return Action.RAISE, min(max(1, to_call * mult), player.chips)
            if hand_strength > min_c:
                return Action.CALL, to_call
            return Action.FOLD, 0

        # Standard rundenbasierte Logik ohne SPR
        if hand_strength > strong:
            raise_mult = 3 if profile in ("aggressive", "cfr") else 2
            if to_call == 0:
                # Pot-orientiert für aggressiv, halber Pot sonst
                base = pot if profile == "aggressive" else pot // 2
                return Action.RAISE, min(max(1, base), player.chips)
            return Action.RAISE, min(max(1, to_call * raise_mult), player.chips)
        if hand_strength > medium:
            # Call-Grenzen variieren leicht mit Profil
            call_limit_fraction = 0.5 if profile == "aggressive" else 0.25
            if to_call <= max(1, int(pot * call_limit_fraction)):
                return Action.CALL, to_call
            return Action.FOLD, 0
        # Schwache Hände
        if to_call == 0:
            return Action.CHECK, 0
        return Action.FOLD, 0

    def _evaluate_hand_strength(
        self, hole_cards: List[Card], community_cards: List[Card]
    ) -> Dict:
        """Comprehensive hand strength evaluation"""
        all_cards = hole_cards + community_cards

        # Basic hand strength
        if len(all_cards) >= 5:
            best_hand = self._get_best_hand(all_cards)
            hand_rank = best_hand.rank.value
            normalized_strength = hand_rank / 10.0
        else:
            # Pre-flop hand strength based on hole cards
            hand_rank = self._evaluate_preflop_strength(hole_cards)
            normalized_strength = hand_rank

        # Calculate additional features
        features = {
            "hand_strength": normalized_strength,
            "hand_rank": hand_rank if len(all_cards) >= 5 else 0,
            "is_pair": self._has_pair(hole_cards),
            "is_suited": len(set(card.suit for card in hole_cards)) == 1,
            "is_connected": abs(
                hole_cards[0].rank.value - hole_cards[1].rank.value
            )
            <= 4,
            "high_card_value": max(card.rank.value for card in hole_cards),
            "low_card_value": min(card.rank.value for card in hole_cards),
            "gap_size": abs(
                hole_cards[0].rank.value - hole_cards[1].rank.value
            )
            - 1,
        }

        # Post-flop features
        if len(community_cards) >= 3:
            features.update(
                self._calculate_draw_strength(hole_cards, community_cards)
            )

        return features

    def _evaluate_preflop_strength(self, hole_cards: List[Card]) -> float:
        """Evaluate pre-flop hand strength"""
        if len(hole_cards) != 2:
            return 0.0

        card1, card2 = hole_cards
        rank1, rank2 = card1.rank.value, card2.rank.value

        # Pocket pairs
        if rank1 == rank2:
            if rank1 >= 10:  # TT+
                return 0.9
            elif rank1 >= 7:  # 77-99
                return 0.7
            else:  # 22-66
                return 0.5

        # Suited cards
        is_suited = card1.suit == card2.suit
        high_card = max(rank1, rank2)
        low_card = min(rank1, rank2)
        gap = high_card - low_card

        # High cards (A, K, Q)
        if high_card >= 12:  # Q+
            if low_card >= 10:  # QT+, KT+, AT+
                return 0.8 if is_suited else 0.7
            elif low_card >= 8:  # Q8+, K8+, A8+
                return 0.6 if is_suited else 0.5
            else:
                return 0.4 if is_suited else 0.3

        # Connected cards
        if gap <= 3 and high_card >= 8:
            return 0.5 if is_suited else 0.4

        # Default weak hands
        return 0.2 if is_suited else 0.1

    def _has_pair(self, hole_cards: List[Card]) -> bool:
        """Check if hole cards form a pair"""
        return (
            len(hole_cards) == 2
            and hole_cards[0].rank.value == hole_cards[1].rank.value
        )

    def _calculate_draw_strength(
        self, hole_cards: List[Card], community_cards: List[Card]
    ) -> Dict:
        """Calculate drawing potential"""
        all_cards = hole_cards + community_cards
        suits = [card.suit for card in all_cards]
        ranks = [card.rank.value for card in all_cards]

        # Flush draw
        suit_counts = {suit: suits.count(suit) for suit in set(suits)}
        max_suit_count = max(suit_counts.values())
        flush_draw = max_suit_count == 4

        # Straight draw
        unique_ranks = sorted(set(ranks))
        straight_draw = self._has_straight_draw(unique_ranks)

        return {
            "flush_draw": flush_draw,
            "straight_draw": straight_draw,
            "overcards": sum(
                1
                for card in hole_cards
                if card.rank.value
                > max(
                    community_cards[0].rank.value,
                    community_cards[1].rank.value,
                    community_cards[2].rank.value,
                )
            ),
        }

    def _has_straight_draw(self, ranks: List[int]) -> bool:
        """Check for straight draw potential"""
        if len(ranks) < 4:
            return False

        # Check for open-ended straight draws
        for i in range(len(ranks) - 3):
            if ranks[i + 3] - ranks[i] == 3:  # 4 cards in sequence
                return True

        # Check for A-2-3-4 or similar low straights
        if set(ranks) & {14, 2, 3, 4}:  # Has some low straight potential
            return True

        return False

    def simulate_hand(
        self,
        num_players: int = PLAYER_COUNT,
        strategy_profile: str = "random",
        dealer_index: int = 0,
        players: Optional[List[Player]] = None,
    ) -> Dict:
        """Simuliere eine Hand, stelle sicher, dass immer ein Gewinner existiert und Blinds korrekt im Pot bleiben"""
        # Spieler werden jetzt übergeben, nicht neu erzeugt
        if players is None:
            players = [
                Player(id=i, chips=self.start_chips, hole_cards=[])
                for i in range(num_players)
            ]
        # initial_chips_block für alle Spieler setzen, falls noch None (z.B. Einzelhand)
        for p in players:
            if getattr(p, "initial_chips_block", None) is None:
                p.initial_chips_block = p.chips
        # Gesamtsumme aller Chips initialisieren (nur beim ersten Mal)
        if self.total_chips_initial is None:
            self.total_chips_initial = sum(p.chips for p in players)
        # Entferne Spieler mit 0 Chips aus der Runde
        players = [p for p in players if p.chips > 0]
        num_players = len(players)
        if num_players == 0:
            return {}
        # Shuffle deck
        deck = self.deck.copy()
        random.shuffle(deck)
        card_index = 0
        # Deal hole cards (nur an aktive Spieler mit Chips > 0)
        for _ in range(2):
            for player in players:
                if player.chips > 0 and player.is_active:
                    player.hole_cards.append(deck[card_index])
                    card_index += 1
        # Initialize game state
        pot = 0
        community_cards = []
        small_blind = self.small_blind
        big_blind = self.big_blind
        # Post blinds
        if num_players == 2:
            sb_index = dealer_index % 2
            bb_index = (dealer_index + 1) % 2
        else:
            sb_index = (dealer_index + 1) % num_players
            bb_index = (dealer_index + 2) % num_players
        # Blinds nur abziehen, wenn Spieler genug Chips haben, sonst All-In
        # --- Blind-Handling mit Rückerstattung bei All-In ---
        sb_player = players[sb_index]
        bb_player = players[bb_index]
        sb_amount = min(small_blind, sb_player.chips)
        bb_amount = min(big_blind, bb_player.chips)
        # Falls einer der Blinds weniger als den Blind hat, passe den anderen an
        if sb_amount < small_blind and bb_amount > sb_amount:
            # Big Blind darf maximal so viel wie Small Blind setzen
            bb_amount = min(bb_amount, sb_amount)
        if bb_amount < big_blind and sb_amount > bb_amount:
            sb_amount = min(sb_amount, bb_amount)
        # Blinds abziehen
        sb_player.current_bet = sb_amount
        sb_player.chips -= sb_amount
        sb_player.total_invested += sb_amount
        bb_player.current_bet = bb_amount
        bb_player.chips -= bb_amount
        bb_player.total_invested += bb_amount
        pot = sb_amount + bb_amount
        action_history = []
        betting_rounds = ["preflop", "flop", "turn", "river"]
        strategy_func = self.strategies.get(
            strategy_profile, self.strategies["random"]
        )
        for round_name in betting_rounds:
            # Deal community cards
            if round_name == "flop":
                card_index += 1  # Burn card
                community_cards.extend(deck[card_index : card_index + 3])
                card_index += 3
            elif round_name in ["turn", "river"]:
                card_index += 1  # Burn card
                community_cards.append(deck[card_index])
                card_index += 1
            # Betting round
            pot, round_actions = self._betting_round(
                players,
                pot,
                strategy_func,
                community_cards,
                round_name,
                big_blind,
                dealer_index,
            )
            action_history.extend(round_actions)
            # Spieler mit 0 Chips als gefoldet markieren
            for p in players:
                if p.chips == 0 and p.is_active:
                    p.is_active = False
            # Check if only one player remains
            active_players = [p for p in players if p.is_active]
            if len(active_players) == 1:
                winner = active_players[0]
                winner.chips += pot
                action_history.append(
                    {
                        "player_id": winner.id,
                        "action": "win",
                        "amount": pot,  # Hier den tatsächlichen Pot eintragen!
                        "round": round_name,
                        "pot_after": 0,
                    }
                )
                pot = 0
                break

        # Showdown
        self._last_community_cards = (
            community_cards.copy()
        )  # Für Sidepot-Logik
        winners, winning_hands = self._showdown(players, community_cards)
        # Falls kein Gewinner erkannt wurde, setze den letzten aktiven Spieler als Gewinner
        if not winners:
            active_players = [p for p in players if p.is_active]
            if len(active_players) == 1:
                winners = active_players
                winning_hands = []
        # Distribute pot (mit Sidepot-Logik)
        if pot > 0:
            total_winnings = self._distribute_pot_with_sidepots(players, pot)
            for p in players:
                p.chips += total_winnings.get(p.id, 0)
        else:
            total_winnings = {p.id: 0 for p in players}
        # Gewinner-Aktion hinzufügen, falls keine vorhanden
        for w in winners:
            if not any(a["player_id"] == w.id for a in action_history):
                action_history.append(
                    {
                        "player_id": w.id,
                        "action": "win",
                        "amount": 0,
                        "round": "showdown",
                        "pot_after": pot,
                    }
                )
        # Korrigiere final_chips für alle Spieler
        for p in players:
            p.final_chips = p.chips
        # Chip-Summen-Check und Logging (gedrosselt)
        chip_sum = sum(p.chips for p in players)
        self._hand_counter = getattr(self, "_hand_counter", 0) + 1
        invariants_interval = getattr(self, "invariants_interval", 50)
        # Nur loggen wenn Intervall erreicht oder Abweichung vorhanden
        if (self._hand_counter % invariants_interval == 0) or abs(chip_sum - self.total_chips_initial) > 0.001:
            print(f"[LOG] Nach Hand {self._hand_counter}: Summe aller Chips = {chip_sum} (Start: {self.total_chips_initial})")

        # Überprüfe auf Chip-Inkonsistenzen mit kleiner Toleranz für Rundungsfehler
        if abs(chip_sum - self.total_chips_initial) > 0.001:
            print(
                f"[WARNUNG] Chip-Summe inkonsistent! Differenz: {chip_sum - self.total_chips_initial}"
            )
            # Chip-Balance-Wiederherstellung
            if self.auto_correct_chip_sum and chip_sum != self.total_chips_initial:
                diff = self.total_chips_initial - chip_sum
                try:
                    richest_player = max(players, key=lambda p: p.chips)
                    richest_player.chips += diff
                    print(
                        f"[INFO] Chip-Balance-Korrektur: {diff} Chips zu Spieler {richest_player.id} hinzugefügt"
                    )
                except ValueError:
                    print("[WARNUNG] Konnte Chip-Balance-Korrektur nicht anwenden (keine Spieler verfügbar)")
        return {
            "players": [
                {
                    "id": p.id,
                    "hole_cards": [str(card) for card in p.hole_cards],
                    "final_chips": p.final_chips,
                    "total_invested": p.total_invested,
                    "is_winner": p.id in [w.id for w in winners],
                }
                for p in players
            ],
            "community_cards": [str(card) for card in community_cards],
            "pot": pot,
            "winners": [w.id for w in winners],
            "winning_hands": (
                [str(hand.rank.name) for hand in winning_hands]
                if winning_hands
                else []
            ),
            "action_history": action_history,
            "total_winnings": total_winnings,
        }

    def _betting_round(
        self,
        players: List[Player],
        pot: int,
        strategy_func: Callable,
        community_cards: List[Card],
        round_name: str,
        big_blind: int,
        dealer_index: int = 0,
    ) -> Tuple[int, List[Dict]]:
        """Execute a betting round mit Mindest-Raise basierend auf big_blind und korrektem Start, jetzt mit SPR"""
        actions = []
        active_players = [p for p in players if p.is_active]
        if not active_players:
            return pot, actions
        current_bet = max(p.current_bet for p in active_players)
        # Reset current bets for new rounds (except preflop)
        if round_name != "preflop":
            for player in players:
                player.current_bet = 0
            current_bet = 0
        # Determine starting position
        if round_name == "preflop":
            if len(players) >= 3:
                start_pos = (dealer_index + 3) % len(players)  # UTG
            else:
                # Heads-Up: Small Blind beginnt PREFLOP (korrekt)
                sb_index = dealer_index % 2
                start_pos = sb_index
        else:
            # Post-flop: Small blind acts first (korrekt)
            if len(players) == 2:
                sb_index = dealer_index % 2  
                start_pos = sb_index
            else:
                start_pos = (dealer_index + 1) % len(players)  # Small blind position in multi-way
        active_players = [p for p in players if p.is_active]
        if len(active_players) <= 1:
            return pot, actions
        players_to_act = set(p.id for p in active_players)
        betting_complete = False
        while (
            not betting_complete
            and len([p for p in players if p.is_active]) > 1
        ):
            for i in range(len(players)):
                player_idx = (start_pos + i) % len(players)
                player = players[player_idx]
                if (
                    not player.is_active
                    or player.is_all_in
                    or player.id not in players_to_act
                ):
                    continue
                to_call = current_bet - player.current_bet
                # SPR für diesen Spieler berechnen
                stack_to_pot = player.chips / max(pot, 1)
                # Get action from strategy (mit SPR)
                action, amount = strategy_func(
                    player,
                    pot,
                    to_call,
                    community_cards,
                    round_name,
                    stack_to_pot,
                )
                # Mindest-Raise prüfen
                if action == Action.RAISE:
                    min_raise = max(current_bet + big_blind, big_blind)
                    total_bet = amount
                    if total_bet > player.chips:
                        total_bet = player.chips
                        player.is_all_in = True
                    if total_bet < min_raise:
                        # Raise zu klein, als Call behandeln
                        action = Action.CALL
                        amount = min(to_call, player.chips)
                    else:
                        current_bet = total_bet
                        amount = total_bet - player.current_bet
                        players_to_act = set(
                            p.id
                            for p in players
                            if p.is_active and p.id != player.id
                        )
                elif action == Action.FOLD:
                    player.is_active = False
                    amount = 0
                elif action == Action.CHECK:
                    if to_call > 0:
                        action = Action.FOLD
                        player.is_active = False
                    amount = 0
                elif action == Action.CALL:
                    amount = min(to_call, player.chips)
                    if amount == player.chips:
                        player.is_all_in = True
                # Update player state
                if action != Action.FOLD:
                    actual_amount = min(amount, player.chips)
                    player.chips -= actual_amount
                    player.current_bet += actual_amount
                    player.total_invested += actual_amount
                    pot += actual_amount
                actions.append(
                    {
                        "player_id": player.id,
                        "action": action.value,
                        "amount": amount,
                        "round": round_name,
                        "pot_after": pot,
                    }
                )
                # Remove player from those who need to act
                players_to_act.discard(player.id)
                # Check if betting is complete
                active_players = [p for p in players if p.is_active]
                if len(active_players) <= 1:
                    betting_complete = True
                    break
                if not players_to_act:
                    betting_complete = True
                    break
            if not players_to_act:
                betting_complete = True

        return pot, actions

    def _showdown(
        self, players: List[Player], community_cards: List[Card]
    ) -> Tuple[List[Player], List[PokerHand]]:
        """Determine winners at showdown"""
        active_players = [p for p in players if p.is_active]
        if len(active_players) == 1:
            return active_players, []
        # Evaluate hands
        player_hands = []
        for player in active_players:
            all_cards = player.hole_cards + community_cards
            if len(all_cards) < 2:
                continue  # Spieler ohne Karten ignorieren
            best_hand = self._get_best_hand(all_cards)
            player_hands.append((player, best_hand))
        # Fehlerbehandlung: keine aktiven Hände
        if not player_hands:
            return [], []
        # Find winners
        best_hand = max(player_hands, key=lambda x: x[1])[1]
        winners = [
            player for player, hand in player_hands if hand == best_hand
        ]
        winning_hands = [
            hand for player, hand in player_hands if hand == best_hand
        ]
        return winners, winning_hands

    def _get_best_hand(self, cards: List[Card]) -> PokerHand:
        """Get the best 5-card hand from available cards"""
        if len(cards) < 5:
            return PokerHand(cards)

        best_hand = None
        for combo in itertools.combinations(cards, 5):
            hand = PokerHand(list(combo))
            if best_hand is None or hand > best_hand:
                best_hand = hand

        return best_hand

    def _distribute_pot_with_sidepots(
        self, players: List[Player], pot: int
    ) -> dict:
        """Verteile den Pot korrekt mit Side-Pot-Logik für All-In-Szenarien"""
        # Sammle alle Einsätze
        invested = [
            (p, p.total_invested) for p in players if p.total_invested > 0
        ]
        if not invested:
            return {}
        invested.sort(key=lambda x: x[1])
        pots = []
        prev = 0
        while invested:
            min_invest = invested[0][1]
            contributors = [p for p, amt in invested if amt >= min_invest]
            pot_size = (min_invest - prev) * len(contributors)
            pots.append((pot_size, contributors))
            invested = [(p, amt) for p, amt in invested if amt > min_invest]
            prev = min_invest
        # Gewinne verteilen
        winnings = {p.id: 0 for p in players}
        for pot_size, contributors in pots:
            # Nur aktive Spieler können gewinnen
            eligible = [p for p in contributors if p.is_active]
            if not eligible:
                continue
            # Bestimme Gewinner für diesen Sidepot
            best_hand = None
            winners = []
            for p in eligible:
                all_cards = p.hole_cards + self._last_community_cards
                if len(all_cards) < 2:
                    continue
                hand = self._get_best_hand(all_cards)
                if best_hand is None or hand > best_hand:
                    best_hand = hand
                    winners = [p]
                elif hand == best_hand:
                    winners.append(p)
            if winners:
                share = pot_size // len(winners)
                rest = pot_size % len(winners)
                for idx, w in enumerate(winners):
                    winnings[w.id] += share + (rest if idx == 0 else 0)
        return winnings

    def simulate_games_detailed(
        self,
        num_games: int = NUM_GAMES,
        num_players: int = PLAYER_COUNT,
        strategy_profile: str = "random",
        use_config: bool = True,
    ) -> pd.DataFrame:
        """
        Generate a comprehensive dataset with all features needed for ML training

        Args:
            num_games: Anzahl der zu simulierenden Spiele
            num_players: Anzahl der Spieler pro Tisch
            strategy_profile: Strategie der Spieler ('random', 'tight', 'loose')
            use_config: Wenn True, werden weitere Parameter aus der Konfigurationsdatei verwendet

        Returns:
            DataFrame mit allen simulierten Spielaktionen
        """
        logger.info(
            f"Starte Simulation von {num_games} Pokerspielen mit {num_players} Spielern und Strategie '{strategy_profile}'"
        )

        # Debug-Informationen loggen
        logger.debug(
            f"Simulationsparameter: Small Blind={SMALL_BLIND}, Big Blind={BIG_BLIND}, Start Chips={START_CHIPS}"
        )
        logger.debug(
            f"Verwende Konfiguration: {use_config}, Random Seed: {RANDOM_SEED}"
        )

        all_data = []
        start_time = pd.Timestamp.now()

        # Anpassen der Simulation basierend auf Konfiguration
        if use_config:
            try:
                # Konfiguriere zusätzliche Parameter aus den globalen Variablen
                self.small_blind = SMALL_BLIND
                self.big_blind = BIG_BLIND
                self.start_chips = START_CHIPS

                # Erweiterte Einstellungen anwenden
                self.max_raises_per_round = (
                    MAX_RAISES_PER_ROUND
                    if "MAX_RAISES_PER_ROUND" in globals()
                    else 3
                )
                self.preflop_min_raise = self.big_blind * (
                    PREFLOP_MIN_RAISE
                    if "PREFLOP_MIN_RAISE" in globals()
                    else 2
                )
                self.postflop_min_raise = self.big_blind * (
                    POSTFLOP_MIN_RAISE
                    if "POSTFLOP_MIN_RAISE" in globals()
                    else 1
                )

                # Versuche auf poker_config zuzugreifen, falls verfügbar
                if "poker_config" in globals():
                    if "advanced" in poker_config:
                        self.allow_all_in = poker_config["advanced"].get(
                            "allow_all_in", True
                        )
                        self.use_antes = poker_config["advanced"].get(
                            "use_antes", False
                        )
                        self.ante_amount = poker_config["advanced"].get(
                            "ante_amount", 10
                        )

                    # Strategieeinstellungen
                    if "strategy" in poker_config:
                        self.tight_aggressiveness = poker_config[
                            "strategy"
                        ].get("tight_aggressiveness", 0.3)
                        self.loose_aggressiveness = poker_config[
                            "strategy"
                        ].get("loose_aggressiveness", 0.7)

                logger.debug(
                    f"Simuliere mit: SB={self.small_blind}, BB={self.big_blind}, Chips={self.start_chips}, "
                    f"Max Raises={self.max_raises_per_round}, Min Raise (Preflop)={self.preflop_min_raise}"
                )
            except Exception as e:
                logger.warning(
                    f"Fehler beim Anwenden der Konfiguration: {e}. Verwende Standardwerte."
                )

        # Initialisiere Spieler einmalig
        players = [
            Player(id=i, chips=self.start_chips, hole_cards=[])
            for i in range(num_players)
        ]
        # Setze initial_chips_block für alle Spieler zu Beginn des Blocks
        for p in players:
            p.initial_chips_block = p.chips
        for game_id in range(num_games):
            # Entferne Spieler mit 0 Chips
            players = [p for p in players if p.chips > 0]
            num_players = len(players)
            if num_players == 0:
                break
            dealer_index = game_id % num_players
            # Reset hole cards, bets, is_active, is_all_in, total_invested für neue Hand
            for p in players:
                p.hole_cards = []
                p.current_bet = 0
                p.is_active = True if p.chips > 0 else False
                p.is_all_in = False
                p.total_invested = 0
                # initial_chips_block bleibt erhalten!

            # Debug-Logging für jeden 100. Durchgang (reduzierte Häufigkeit)
            if game_id % 100 == 0 or game_id == 1:
                logger.debug(
                    f"Simuliere Spiel {game_id}/{num_games}, Dealer: Spieler {dealer_index}"
                )
                active_count = sum(1 for p in players if p.is_active)
                logger.debug(
                    f"  Aktive Spieler: {active_count}, Durchschnittliche Chips: {sum(p.chips for p in players)/len(players):.1f}"
                )

            # Fortschritt loggen (jedes 10%)
            if game_id % max(1, num_games // 10) == 0:
                progress = game_id / num_games * 100
                elapsed = (pd.Timestamp.now() - start_time).total_seconds()
                time_per_game = elapsed / max(1, game_id)
                estimated_total = time_per_game * num_games
                remaining = max(0, estimated_total - elapsed)
                logger.info(
                    f"Fortschritt: {progress:.1f}% ({game_id}/{num_games}), "
                    f"Zeit pro Spiel: {time_per_game:.3f}s, "
                    f"Verbleibend: {remaining/60:.1f}min"
                )

            hand_result = self.simulate_hand(
                num_players, strategy_profile, dealer_index, players
            )
            if not hand_result:
                logger.warning(
                    f"Hand {game_id} lieferte kein Ergebnis und wird übersprungen"
                )
                continue
            players_info = {p["id"]: p for p in hand_result["players"]}
            community_cards = hand_result["community_cards"]
            for action_idx, action in enumerate(hand_result["action_history"]):
                player_id = action["player_id"]
                player_info = players_info[player_id]
                hole_cards = [
                    self._parse_card_string(card_str)
                    for card_str in player_info["hole_cards"]
                ]
                community_at_action = self._get_community_cards_at_action(
                    community_cards, action["round"]
                )
                community_parsed = [
                    self._parse_card_string(card_str)
                    for card_str in community_at_action
                ]
                try:
                    hand_features = self._evaluate_hand_strength(
                        hole_cards, community_parsed
                    )
                    to_call = (
                        action["amount"]
                        if action["action"] in ["call", "raise"]
                        else 0
                    )
                    pot_odds = (
                        to_call
                        / (action["pot_after"] - action["amount"] + to_call)
                        if action["amount"] > 0
                        else 0
                    )
                    position = self._calculate_position(
                        player_id, num_players, action["round"], dealer_index
                    )
                    stack_to_pot = player_info["final_chips"] / max(
                        action["pot_after"], 1
                    )
                except Exception as e:
                    # Kritische Fehler bei Feature-Berechnung loggen
                    logger.error(
                        f"Fehler bei der Feature-Berechnung in Spiel {game_id}, Aktion {action_idx}: {e}"
                    )
                    # Mit sicheren Default-Werten fortfahren
                    hand_features = {
                        "hand_rank": 0,
                        "hand_strength": 0,
                        "hand_potential": 0,
                    }
                    to_call = 0
                    pot_odds = 0
                    position = 0
                    stack_to_pot = 1
                row = {
                    "game_id": game_id,
                    "action_id": action_idx,
                    "player_id": player_id,
                    "round": action["round"],
                    "action": action["action"],
                    "amount": action["amount"],
                    "pot_before": action["pot_after"] - action["amount"],
                    "pot_after": action["pot_after"],
                    "to_call": to_call,
                    "hole_card_1": player_info["hole_cards"][0],
                    "hole_card_2": player_info["hole_cards"][1],
                    "flop_1": (
                        community_at_action[0]
                        if len(community_at_action) > 0
                        else ""
                    ),
                    "flop_2": (
                        community_at_action[1]
                        if len(community_at_action) > 1
                        else ""
                    ),
                    "flop_3": (
                        community_at_action[2]
                        if len(community_at_action) > 2
                        else ""
                    ),
                    "turn": (
                        community_at_action[3]
                        if len(community_at_action) > 3
                        else ""
                    ),
                    "river": (
                        community_at_action[4]
                        if len(community_at_action) > 4
                        else ""
                    ),
                    "hand_strength": hand_features["hand_strength"],
                    "hand_rank": hand_features.get("hand_rank", 0),
                    "is_pair": hand_features["is_pair"],
                    "is_suited": hand_features["is_suited"],
                    "is_connected": hand_features["is_connected"],
                    "high_card_value": hand_features["high_card_value"],
                    "low_card_value": hand_features["low_card_value"],
                    "gap_size": hand_features["gap_size"],
                    "flush_draw": hand_features.get("flush_draw", False),
                    "straight_draw": hand_features.get("straight_draw", False),
                    "overcards": hand_features.get("overcards", 0),
                    "pot_odds": pot_odds,
                    "position": position,
                    "stack_to_pot_ratio": stack_to_pot,
                    "num_players": num_players,
                    "strategy": strategy_profile,
                    "is_winner": player_info["is_winner"],
                    "final_chips": player_info["final_chips"],
                    "total_invested": player_info["total_invested"],
                    "net_result": player_info["final_chips"]
                    - self.start_chips,
                }
                all_data.append(row)

        # Zusammenfassung der Simulation
        end_time = pd.Timestamp.now()
        duration = (end_time - start_time).total_seconds()
        df = pd.DataFrame(all_data)

        # Statistiken sammeln und loggen
        total_actions = len(df)
        unique_games = df["game_id"].nunique()
        action_types = df["action"].value_counts().to_dict()
        rounds_counts = df["round"].value_counts().to_dict()

        # Info-Logging für Zusammenfassung
        logger.info(
            f"Simulation abgeschlossen: {unique_games} Spiele, {total_actions} Aktionen in {duration:.2f} Sekunden"
        )
        logger.info(
            f"Durchschnittlich {total_actions/max(1, unique_games):.1f} Aktionen pro Spiel"
        )

        # Debug-Logging für detaillierte Statistiken
        logger.debug(f"Aktionsverteilung: {action_types}")
        logger.debug(f"Rundenverteilung: {rounds_counts}")

        return df

    def _parse_card_string(self, card_str: str) -> Card:
        """Parse card string back to Card object"""
        if len(card_str) < 2:
            return None

        rank_str = card_str[:-1]
        suit_str = card_str[-1]

        # Convert rank
        if rank_str.isdigit():
            rank_val = int(rank_str)
            rank = Rank(rank_val)
        else:
            rank_map = {"J": 11, "Q": 12, "K": 13, "A": 14}
            rank = Rank(rank_map.get(rank_str, 2))

        # Convert suit
        suit = Suit(suit_str)

        return Card(rank, suit)

    def _get_community_cards_at_action(
        self, all_community_cards: List[str], round_name: str
    ) -> List[str]:
        """Get community cards available at specific betting round"""
        if round_name == "preflop":
            return []
        elif round_name == "flop":
            return all_community_cards[:3]
        elif round_name == "turn":
            return all_community_cards[:4]
        elif round_name == "river":
            return all_community_cards[:5]
        else:
            return all_community_cards

    def _calculate_position(
        self,
        player_id: int,
        num_players: int,
        round_name: str,
        dealer_index: int = 0,
    ) -> str:
        if num_players <= 2:
            return "heads_up"
        sb_index = (dealer_index + 1) % num_players
        bb_index = (
            (dealer_index + 2) % num_players
            if num_players > 2
            else (dealer_index + 1) % num_players
        )
        if round_name == "preflop":
            if player_id == sb_index:
                return "small_blind"
            elif player_id == bb_index:
                return "big_blind"
            elif player_id == (dealer_index + 3) % num_players:
                return "under_the_gun"
            elif player_id == dealer_index:
                return "button"
            else:
                return "middle_position"
        else:
            if player_id == sb_index:
                return "small_blind"
            elif player_id == bb_index:
                return "big_blind"
            elif player_id == dealer_index:
                return "button"
            else:
                return "middle_position"

    def set_random_seed(self, seed: int) -> None:
        """Set random seed for reproducible results within the simulator"""
        random.seed(seed)
        np.random.seed(seed)

    def define_strategy(self, profile: str) -> Callable:
        """Define a strategy and return the corresponding decision function"""
        if profile in self.strategies:
            return self.strategies[profile]
        else:
            print(
                f"Unknown strategy profile: {profile}. Using random strategy."
            )
            return self.strategies["random"]


class PokerState:
    def __init__(self):
        self.reset_game()

    def reset_game(self):
        """Setzt den Spielzustand zurück."""
        self.players = [
            Player(id=i, chips=START_CHIPS, hole_cards=[])
            for i in range(PLAYER_COUNT)
        ]
        self.deck = list(itertools.product(list(Rank), list(Suit)))
        random.shuffle(self.deck)
        self.community_cards = []
        self.current_player = 0
        self.pot = 0
        self.stage = Stage.PREFLOP
        self.last_action = None
        self.last_raise = BIG_BLIND

    def clone(self) -> "PokerState":
        """Erstellt eine Kopie des aktuellen Spielzustands für CFR."""
        try:
            new_state = PokerState()
            # Spieler mit expliziter Fehlerbehandlung klonen
            new_state.players = []
            for player in self.players:
                try:
                    new_state.players.append(player.clone())
                except Exception as e:
                    # Bei Fehlern erstelle einen neuen leeren Spieler
                    import logging

                    logger = logging.getLogger("poker_ml")
                    logger.error(f"Fehler beim Klonen eines Spielers: {e}")
                    new_state.players.append(
                        Player(id=len(new_state.players), chips=START_CHIPS)
                    )

            # Karten sicher kopieren
            if hasattr(self, "deck") and self.deck:
                new_state.deck = self.deck.copy()
            else:
                # Deck neu erstellen wenn keins existiert
                new_state.deck = list(
                    itertools.product(list(Rank), list(Suit))
                )
                random.shuffle(new_state.deck)

            # Community Cards sicher kopieren
            if hasattr(self, "community_cards") and self.community_cards:
                new_state.community_cards = self.community_cards.copy()

            # Alle anderen Attribute kopieren
            for attr in [
                "current_player",
                "pot",
                "stage",
                "last_action",
                "last_raise",
            ]:
                try:
                    setattr(new_state, attr, getattr(self, attr))
                except AttributeError:
                    # Bei AttributError behalte den Standardwert aus reset_game
                    pass

            return new_state
        except Exception as e:
            # Bei schwerwiegenden Fehlern einen ganz neuen Zustand zurückgeben
            import logging

            logger = logging.getLogger("poker_ml")
            logger.error(
                f"Kritischer Fehler beim Klonen des Spielzustands: {e}"
            )
            return PokerState()

    def get_state_features(self) -> np.ndarray:
        """
        Extrahiert Features für das Deep CFR Modell.

        Returns:
            numpy.ndarray: Feature-Vektor mit Spielzustandsinformationen
        """
        features = []

        try:
            # Spieler-Features
            player_idx = min(
                self.current_player, len(self.players) - 1
            )  # Sicherheitscheck
            player = self.players[player_idx]
            features.extend(
                [
                    player.stack / START_CHIPS,  # normalisierter Stack
                    (
                        player.current_bet / self.pot if self.pot > 0 else 0
                    ),  # relativer Einsatz
                    self.current_player
                    / PLAYER_COUNT,  # normalisierte Position (verwende current_player als Position)
                ]
            )

            # Pot und Einsätze
            features.extend(
                [
                    self.pot
                    / (START_CHIPS * PLAYER_COUNT),  # normalisierter Pot
                    (
                        self.last_raise / self.pot if self.pot > 0 else 0
                    ),  # relatives letztes Raise
                ]
            )

            # Gemeinschaftskarten
            board_features = self._encode_cards(
                self.community_cards
                if hasattr(self, "community_cards") and self.community_cards
                else []
            )
            features.extend(board_features)

            # Handkarten des Spielers
            if hasattr(player, "hole_cards") and player.hole_cards:
                hand_features = self._encode_cards(player.hole_cards)
            else:
                hand_features = [0] * 52  # One-hot encoding für keine Karten
            features.extend(hand_features)
        except Exception as e:
            # Bei Fehlern geben wir einen Null-Vektor zurück, um Abstürze zu vermeiden
            print(f"Fehler bei der Feature-Extraktion: {e}")
            return np.zeros(
                150, dtype=np.float32
            )  # Geeignete Ersatz-Dimension

        # Spielphase
        stage_features = [0] * len(Stage)
        stage_features[self.stage.value] = 1
        features.extend(stage_features)

        return np.array(features, dtype=np.float32)

    def _encode_cards(
        self, cards: List[Union[Tuple[Rank, Suit], Card]]
    ) -> List[float]:
        """
        Kodiert Karten als One-hot Vector.

        Args:
            cards: Liste von Card-Objekten oder (Rank, Suit) Tupeln

        Returns:
            List[float]: One-hot encoding der Karten (52 Dimensionen)
        """
        encoding = [0] * 52
        for card in cards:
            if isinstance(card, Card):
                rank, suit = card.rank, card.suit
            elif isinstance(card, tuple) and len(card) == 2:
                rank, suit = card
            else:
                # Überspringe ungültige Karten
                continue

            try:
                # Sicherstellen, dass rank und suit gültige Enum-Werte sind
                if isinstance(rank, Rank) and isinstance(suit, Suit):
                    index = (rank.value - 2) * 4 + list(Suit).index(suit)
                    encoding[index] = 1
            except (ValueError, TypeError, AttributeError):
                # Fehler beim Zugriff auf Enum-Werte überspringen
                continue

        return encoding

    def get_legal_actions(self) -> List[int]:
        """
        Gibt die Liste der erlaubten Aktionen zurück.

        Returns:
            List[int]: Indizes der erlaubten Aktionen (0=Fold, 1=Call, 2=Raise)
        """
        legal_actions = []
        player = self.players[self.current_player]

        # Fold ist immer möglich
        legal_actions.append(0)  # Fold

        # Check/Call (spieler muss Chips haben)
        player_chips = getattr(player, "chips", 0)
        if player_chips > 0:
            legal_actions.append(1)  # Call

        # Raise (wenn noch ausreichend Chips übrig für mindestens ein Minimum-Raise)
        min_raise_amount = self.last_raise * 2
        if player_chips >= min_raise_amount:
            legal_actions.append(2)  # Raise

        return legal_actions

    def apply_action(self, action: int) -> "PokerState":
        """
        Wendet eine Aktion auf den Spielzustand an.

        Args:
            action: Index der Aktion (0=Fold, 1=Call, 2=Raise)

        Returns:
            PokerState: Neuer Spielzustand nach der Aktion
        """
        try:
            # Begrenze action auf gültigen Bereich (0-2)
            action = max(0, min(2, action))

            new_state = self.clone()

            # Überprüfe, ob current_player gültig ist
            if (
                not hasattr(new_state, "current_player")
                or new_state.current_player < 0
                or new_state.current_player >= len(new_state.players)
            ):
                new_state.current_player = 0

            player = new_state.players[new_state.current_player]

            # Stelle sicher, dass player alle notwendigen Attribute hat
            if not hasattr(player, "folded"):
                player.folded = False
            if not hasattr(player, "current_bet"):
                player.current_bet = 0
            if not hasattr(player, "chips"):
                player.chips = 0  # Default-Wert setzen, falls chips fehlt

            if action == 0:  # Fold
                # Direktes Setzen des Attributs statt mit setattr
                player.folded = True

            elif action == 1:  # Call
                # Sicherer Zugriff mit getattr
                current_bet = getattr(player, "current_bet", 0)
                stack = getattr(
                    player, "chips", 0
                )  # chips statt stack verwenden
                last_raise = getattr(new_state, "last_raise", BIG_BLIND)

                call_amount = min(last_raise - current_bet, stack)

                # Direktes Setzen der Attribute
                player.chips = stack - call_amount
                player.current_bet = current_bet + call_amount
                if not hasattr(new_state, "pot"):
                    new_state.pot = 0
                new_state.pot += call_amount

            else:  # Raise
                # Sicherer Zugriff mit getattr
                current_bet = getattr(player, "current_bet", 0)
                stack = getattr(
                    player, "chips", 0
                )  # chips statt stack verwenden
                last_raise = getattr(new_state, "last_raise", BIG_BLIND)

                raise_amount = min(last_raise * 2, stack)

                # Direktes Setzen der Attribute
                player.chips = stack - raise_amount
                player.current_bet = current_bet + raise_amount
                if not hasattr(new_state, "pot"):
                    new_state.pot = 0
                new_state.pot += raise_amount
                new_state.last_raise = raise_amount

            # Nächster Spieler mit Fehlerbehandlung
            new_state._next_player()

            return new_state

        except Exception as e:
            # Bei kritischen Fehlern geben wir eine Kopie des ursprünglichen Zustands zurück
            logger.error(f"Kritischer Fehler beim Anwenden der Aktion: {e}")
            return self.clone()

            # Stelle sicher, dass der Zustand gültig ist, bevor er zurückgegeben wird
            try:
                clone_state = self.clone()
                return clone_state
            except Exception as e:
                # Im absoluten Notfall einen leeren Zustand zurückgeben
                logging.warning(f"Fehler beim Klonen des Zustands: {e}")
                new_state = PokerState()
                new_state.reset_game()
                return new_state

    def is_terminal(self) -> bool:
        """
        Prüft, ob der Spielzustand terminal ist (Spiel vorbei).

        Returns:
            bool: True wenn das Spiel vorbei ist
        """
        # Spiel ist vorbei wenn:
        # 1. Nur noch ein Spieler übrig
        active_players = sum(
            1 for p in self.players if not getattr(p, "folded", False)
        )
        if active_players <= 1:
            return True

        # 2. River ist vorbei und alle Einsätze sind gleich
        if self.stage == Stage.RIVER:
            bets = [p.current_bet for p in self.players if not p.folded]
            if len(set(bets)) == 1:
                return True

        return False

    def get_reward(self) -> float:
        """
        Berechnet die Belohnung für den aktuellen Spieler.

        Returns:
            float: Gewinn/Verlust für den Spieler
        """
        if not self.is_terminal():
            return 0.0

        player = self.players[self.current_player]
        if getattr(player, "folded", False):
            return -player.current_bet

        # Berechne Gewinner
        active_players = [
            p for p in self.players if not getattr(p, "folded", False)
        ]
        if len(active_players) == 1:
            if active_players[0] == player:
                return self.pot - player.current_bet
            return -player.current_bet

        # Vergleiche Hände im Showdown
        hands = []
        for p in active_players:
            p_cards = getattr(p, "hole_cards", [])
            hands.append(
                (p, self._evaluate_hand(p_cards + self.community_cards))
            )
        best_hand = max(hands, key=lambda x: x[1])
        if best_hand[0] == player:
            return self.pot - player.current_bet
        return -player.current_bet

    def _next_player(self):
        """Setzt den nächsten aktiven Spieler."""
        try:
            # Sicherstellen, dass players existiert und initialisiert ist
            if not hasattr(self, "players") or not self.players:
                self.players = [
                    Player(id=i, chips=START_CHIPS)
                    for i in range(PLAYER_COUNT)
                ]

                # Stelle sicher, dass jeder Spieler das folded-Attribut hat
                for p in self.players:
                    if not hasattr(p, "folded"):
                        p.folded = False

            # Anzahl aktiver Spieler sicher zählen
            active_count = 0
            for p in self.players:
                # Stelle sicher, dass jeder Spieler ein folded-Attribut hat
                if not hasattr(p, "folded"):
                    p.folded = False

                if not p.folded:
                    active_count += 1

            if active_count <= 1:
                return

            # Sicherstellen, dass current_player gültig ist
            if not hasattr(self, "current_player"):
                self.current_player = 0

            # Begrenze current_player auf einen gültigen Bereich
            if self.current_player < 0 or self.current_player >= len(
                self.players
            ):
                self.current_player = 0

            # Nächsten Spieler finden
            self.current_player = (self.current_player + 1) % len(self.players)

            # Maximal n Versuche, um eine Endlosschleife zu vermeiden
            max_tries = len(self.players)
            tries = 0

            # Stelle bei jedem Schritt sicher, dass folded existiert
            while tries < max_tries:
                player = self.players[self.current_player]

                if not hasattr(player, "folded"):
                    player.folded = False

                if not player.folded:
                    # Nicht gefoldeter Spieler gefunden
                    break

                # Nächster Spieler
                self.current_player = (self.current_player + 1) % len(
                    self.players
                )
                tries += 1

            # Wenn alle Spieler gefolded sind, setze den ersten Spieler als aktiv
            if tries >= max_tries:
                self.current_player = 0
                # Direktes Setzen des Attributs
                self.players[0].folded = False

        except Exception as e:
            import logging

            logger = logging.getLogger("poker_ml")
            logger.error(f"Fehler beim Wechseln zum nächsten Spieler: {e}")
            import traceback

            logger.error(traceback.format_exc())

            # Setze auf den ersten Spieler im Fehlerfall
            self.current_player = 0

            # Stelle sicher, dass der erste Spieler ein folded-Attribut hat
            if len(self.players) > 0:
                if not hasattr(self.players[0], "folded"):
                    self.players[0].folded = False

    def _evaluate_hand(
        self, cards: List[Union[Tuple[Rank, Suit], Card]]
    ) -> int:
        """
        Vereinfachte Handevaluierung für CFR.

        Args:
            cards: Liste von Karten (Hole Cards + Community Cards)

        Returns:
            int: Handstärke (höher = besser)
        """
        if not cards or len(cards) < 5:
            return 0

        # Extrahiere Ranks und Suits mit besserer Fehlerbehandlung
        ranks = []
        suits = []

        for card in cards:
            try:
                if isinstance(card, Card):
                    ranks.append(card.rank.value)
                    suits.append(card.suit)
                elif isinstance(card, tuple) and len(card) == 2:
                    rank, suit = card
                    ranks.append(
                        rank.value if hasattr(rank, "value") else rank
                    )
                    suits.append(suit)
            except (AttributeError, IndexError):
                # Überspringe fehlerhafte Karten
                continue

        # Zähle Ranks
        rank_counts = {}
        for rank in ranks:
            rank_counts[rank] = rank_counts.get(rank, 0) + 1

        counts = sorted(rank_counts.values(), reverse=True)

        # Vereinfachte Handbewertung
        if counts[0] == 4:  # Four of a Kind
            return 7
        elif counts[0] == 3 and counts[1] == 2:  # Full House
            return 6
        elif len(set(suits)) == 1:  # Flush (vereinfacht)
            return 5
        elif counts[0] == 3:  # Three of a Kind
            return 3
        elif counts[0] == 2 and counts[1] == 2:  # Two Pair
            return 2
        elif counts[0] == 2:  # One Pair
            return 1
        else:  # High Card
            return 0

    # CFR-spezifische Methoden
    def is_chance_node(self) -> bool:
        """Prüft ob dies ein Zufallsknoten ist (z.B. Kartenverteilung)."""
        return False  # Vereinfacht: keine Chance Nodes in unserem Modell

    def get_chance_actions(self) -> List[Tuple[str, float]]:
        """Gibt Zufallsaktionen und ihre Wahrscheinlichkeiten zurück."""
        return []  # Keine Chance Actions in unserem vereinfachten Modell

    def get_current_player(self) -> int:
        """Gibt den aktuellen Spieler zurück."""
        return self.current_player

    def get_information_set(self, player: int) -> str:
        """
        Erstellt einen Informationssatz-String für CFR.

        Args:
            player: Spielerindex

        Returns:
            str: Informationssatz-Repräsentation
        """
        if player >= len(self.players):
            return "invalid"

        player_obj = self.players[player]

        # Informationssatz basierend auf:
        # - Eigene Karten
        # - Community Cards
        # - Pot-Größe (diskretisiert)
        # - Position
        # - Spielphase

        info_parts = []

        # Hole Cards (falls vorhanden)
        if hasattr(player_obj, "cards") and player_obj.cards:
            hole_cards = sorted(
                [
                    f"{card[0].value}{card[1].value}"
                    for card in player_obj.cards
                ]
            )
            info_parts.append("".join(hole_cards))
        else:
            info_parts.append("nocards")

        # Community Cards
        if self.community_cards:
            community_str = "".join(
                sorted(
                    [
                        f"{card[0].value}{card[1].value}"
                        for card in self.community_cards
                    ]
                )
            )
            info_parts.append(community_str)
        else:
            info_parts.append("noboard")

        # Pot-Größe (diskretisiert)
        pot_bucket = min(int(self.pot / 100), 10)  # Eimer von 0-10
        info_parts.append(f"pot{pot_bucket}")

        # Position
        info_parts.append(f"pos{player}")

        # Spielphase
        info_parts.append(f"stage{self.stage.value}")

        return "|".join(info_parts)

    def get_payoff(self, player: int) -> float:
        """
        Berechnet die Auszahlung für einen Spieler.

        Args:
            player: Spielerindex

        Returns:
            float: Auszahlung (positiv = Gewinn, negativ = Verlust)
        """
        return self.get_reward()  # Nutze die bereits implementierte Methode


# Global simulator instance
_simulator = PokerSimulator()


# Module-level functions for easy access
def simulate_hand(num_players: int, strategy_profile: str = "random") -> Dict:
    """Simulate a single No-Limit Texas Hold'em poker hand"""
    return _simulator.simulate_hand(num_players, strategy_profile)


def simulate_games(
    num_games: int,
    num_players: int,
    strategy_profile: str = "random",
    basic_mode: bool = False,
) -> pd.DataFrame:
    """Simuliere mehrere Poker-Hände und erzeuge einen Datensatz.

    Konsolidierte Funktion: ersetzte frühere `simulate_games_basic`.

    Args:
        num_games: Anzahl zu simulierender Hände
        num_players: Spieleranzahl
        strategy_profile: Strategieprofil
        basic_mode: Platzhalter-Flag für mögliche vereinfachte Pfade (z.Z. identisch)

    Returns:
        DataFrame mit simulierten Aktionen
    """
    # Aktuell keine Unterscheidung – Flag reserviert für spätere Optimierung
    return _simulator.simulate_games_detailed(num_games, num_players, strategy_profile)


def set_random_seed(seed: int) -> None:
    """
    Set random seed for reproducible simulation results.

    This is a convenience function that calls the simulator's set_random_seed method.

    Args:
        seed: Integer seed value for random number generators
    """
    _simulator.set_random_seed(seed)


def define_strategy(profile: str) -> Callable:
    """Define a strategy and return the corresponding decision function"""
    return _simulator.define_strategy(profile)


def simulate_sessions(use_config: bool = True) -> pd.DataFrame:
    """
    Simuliert mehrere Poker-Spielsessions gemäß der Konfiguration in poker_config.yaml.

    Diese Funktion durchläuft alle definierten Sessions in der Konfigurationsdatei
    und führt die Simulationen nacheinander aus. Die Ergebnisse aller Sessions werden
    zusammengeführt und zurückgegeben.

    Args:
        use_config: Wenn True, werden die Sessions aus der Konfigurationsdatei verwendet.
                   Wenn False oder keine Sessions definiert sind, wird eine Standardsimulation durchgeführt.

    Returns:
        pd.DataFrame: DataFrame mit allen simulierten Spielaktionen aus allen Sessions
    """
    all_sessions_data = []

    if use_config and SESSIONS:
        # Logge Start der Session-Simulation
        logger.info(
            f"Starte Simulation von {len(SESSIONS)} Sessions gemäß Konfiguration"
        )

        # Durchlaufe alle Sessions
        for session_idx, session in enumerate(SESSIONS):
            session_name = session.get("name", f"Session {session_idx+1}")

            # Lade Sessionspezifische Parameter mit Fallbacks auf globale Einstellungen
            num_games = int(session.get("num_games", NUM_GAMES))
            player_count = int(session.get("player_count", PLAYER_COUNT))
            small_blind = int(session.get("small_blind", SMALL_BLIND))
            big_blind = int(session.get("big_blind", BIG_BLIND))
            start_chips = int(session.get("start_chips", START_CHIPS))
            strategy_profile = session.get("strategy", "random")

            # Konfiguriere den Simulator für diese Session
            _simulator.small_blind = small_blind
            _simulator.big_blind = big_blind
            _simulator.start_chips = start_chips

            # Log Session-Start
            logger.info(
                f"Simuliere {session_name}: {num_games} Spiele, {player_count} Spieler, "
                f"SB={small_blind}, BB={big_blind}, Strategie={strategy_profile}"
            )

            # Führe Simulation für diese Session durch
            session_df = _simulator.simulate_games_detailed(
                num_games=num_games,
                num_players=player_count,
                strategy_profile=strategy_profile,
                use_config=False,  # Verwende die oben konfigurierten Parameter
            )

            # Füge Sessioninformationen hinzu
            session_df["session_id"] = session_idx
            session_df["session_name"] = session_name

            # Füge zu gesamten Daten hinzu
            all_sessions_data.append(session_df)

            logger.info(
                f"Session {session_name} abgeschlossen: {len(session_df)} Aktionen aufgezeichnet"
            )

        # Kombiniere alle Sessions
        if all_sessions_data:
            combined_df = pd.concat(all_sessions_data, ignore_index=True)
            logger.info(
                f"Alle Sessions erfolgreich simuliert. Gesamt: {len(combined_df)} Aktionen."
            )
            return combined_df
        else:
            logger.warning("Keine Daten aus Sessions generiert.")

    # Fallback: Wenn keine Sessions konfiguriert oder use_config=False, führe eine Standardsimulation durch
    logger.info(
        "Keine Sessions konfiguriert oder use_config=False. Führe Standardsimulation durch."
    )
    return _simulator.simulate_games_detailed(NUM_GAMES, PLAYER_COUNT)
