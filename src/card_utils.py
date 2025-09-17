"""
Hilfsfunktionen für Kartendarstellung und -konvertierung.

Dieses Modul stellt zentrale Funktionen zur Verfügung, um zwischen verschiedenen
Kartendarstellungen zu konvertieren und redundanten Code zwischen simulate_poker.py
und CFR-Modulen zu vermeiden.
"""

import logging
from enum import Enum
from typing import List, Tuple, Union

logger = logging.getLogger(__name__)


class Rank(Enum):
    """Kartenränge von niedrig zu hoch."""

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


class Suit(Enum):
    """Kartenfarben."""

    CLUBS = "C"
    DIAMONDS = "D"
    HEARTS = "H"
    SPADES = "S"


class Card:
    """Repräsentiert eine Spielkarte."""

    def __init__(self, rank: Union[Rank, int, str], suit: Union[Suit, str]):
        """
        Initialisiert eine Karte.

        Args:
            rank: Rang der Karte (Rank enum, int oder str)
            suit: Farbe der Karte (Suit enum oder str)
        """
        # Konvertiere verschiedene Eingabeformate zu standardisierten Enums
        if isinstance(rank, str):
            self.rank = self._parse_rank_from_string(rank)
        elif isinstance(rank, int):
            self.rank = Rank(rank)
        else:
            self.rank = rank

        if isinstance(suit, str):
            self.suit = self._parse_suit_from_string(suit)
        else:
            self.suit = suit

    def _parse_rank_from_string(self, rank_str: str) -> Rank:
        """Konvertiert String-Rang zu Rank enum."""
        rank_map = {
            "2": Rank.TWO,
            "3": Rank.THREE,
            "4": Rank.FOUR,
            "5": Rank.FIVE,
            "6": Rank.SIX,
            "7": Rank.SEVEN,
            "8": Rank.EIGHT,
            "9": Rank.NINE,
            "10": Rank.TEN,
            "T": Rank.TEN,
            "J": Rank.JACK,
            "Q": Rank.QUEEN,
            "K": Rank.KING,
            "A": Rank.ACE,
        }
        if rank_str.upper() in rank_map:
            return rank_map[rank_str.upper()]
        else:
            raise ValueError(f"Invalid rank string: {rank_str}")

    def _parse_suit_from_string(self, suit_str: str) -> Suit:
        """Konvertiert String-Farbe zu Suit enum."""
        suit_map = {
            "C": Suit.CLUBS,
            "D": Suit.DIAMONDS,
            "H": Suit.HEARTS,
            "S": Suit.SPADES,
        }
        if suit_str.upper() in suit_map:
            return suit_map[suit_str.upper()]
        else:
            raise ValueError(f"Invalid suit string: {suit_str}")

    def to_string(self, format_type: str = "standard") -> str:
        """
        Konvertiert Karte zu String-Darstellung.

        Args:
            format_type: 'standard' (z.B. 'AH'), 'verbose' (z.B. 'Ace of Hearts')

        Returns:
            String-Darstellung der Karte
        """
        if format_type == "standard":
            rank_str = self._rank_to_short_string()
            return f"{rank_str}{self.suit.value}"
        elif format_type == "verbose":
            return f"{self.rank.name.title()} of {self.suit.name.title()}"
        else:
            raise ValueError(f"Unknown format_type: {format_type}")

    def _rank_to_short_string(self) -> str:
        """Konvertiert Rank zu kurzem String."""
        if self.rank.value <= 9:
            return str(self.rank.value)
        elif self.rank == Rank.TEN:
            return "T"
        elif self.rank == Rank.JACK:
            return "J"
        elif self.rank == Rank.QUEEN:
            return "Q"
        elif self.rank == Rank.KING:
            return "K"
        elif self.rank == Rank.ACE:
            return "A"

    def __str__(self) -> str:
        return self.to_string()

    def __repr__(self) -> str:
        return f"Card({self.rank.name}, {self.suit.name})"

    def __eq__(self, other) -> bool:
        if isinstance(other, Card):
            return self.rank == other.rank and self.suit == other.suit
        return False

    def __hash__(self) -> int:
        return hash((self.rank, self.suit))

    def __lt__(self, other) -> bool:
        if isinstance(other, Card):
            return self.rank.value < other.rank.value
        return NotImplemented


def string_to_card(card_string: str) -> Card:
    """
    Konvertiert String-Darstellung zu Card-Objekt.

    Args:
        card_string: Karte als String (z.B. 'AH', 'Ks', '10d')

    Returns:
        Card-Objekt

    Examples:
        >>> string_to_card('AH')
        Card(ACE, HEARTS)
        >>> string_to_card('Ks')
        Card(KING, SPADES)
    """
    if not card_string or len(card_string) < 2:
        raise ValueError(f"Invalid card string: {card_string}")

    # Normalisiere String
    card_string = card_string.upper().strip()

    # Handle 10 specially
    if card_string.startswith("10"):
        rank_str = "10"
        suit_str = card_string[2:]
    else:
        rank_str = card_string[:-1]
        suit_str = card_string[-1:]

    return Card(rank_str, suit_str)


def card_to_string(card: Card) -> str:
    """
    Konvertiert Card-Objekt zu Standard-String.

    Args:
        card: Card-Objekt

    Returns:
        String-Darstellung (z.B. 'AH')
    """
    return card.to_string("standard")


def create_deck() -> List[Card]:
    """
    Erstellt ein vollständiges 52-Karten-Deck.

    Returns:
        Liste aller 52 Karten
    """
    deck = []
    for suit in Suit:
        for rank in Rank:
            deck.append(Card(rank, suit))
    return deck


def string_list_to_cards(card_strings: List[str]) -> List[Card]:
    """
    Konvertiert Liste von String-Darstellungen zu Card-Objekten.

    Args:
        card_strings: Liste von Karten als Strings

    Returns:
        Liste von Card-Objekten
    """
    return [
        string_to_card(card_str)
        for card_str in card_strings
        if card_str.strip()
    ]


def cards_to_string_list(cards: List[Card]) -> List[str]:
    """
    Konvertiert Liste von Card-Objekten zu String-Darstellungen.

    Args:
        cards: Liste von Card-Objekten

    Returns:
        Liste von String-Darstellungen
    """
    return [card.to_string() for card in cards]


def validate_hand(
    cards: List[Union[Card, str]], expected_size: int = 5
) -> bool:
    """
    Validiert eine Pokerhand.

    Args:
        cards: Liste von Karten (Card-Objekte oder Strings)
        expected_size: Erwartete Anzahl von Karten

    Returns:
        True wenn die Hand gültig ist
    """
    if len(cards) != expected_size:
        logger.warning(
            f"Invalid hand size: {len(cards)}, expected {expected_size}"
        )
        return False

    # Konvertiere zu Card-Objekten wenn nötig
    if cards and isinstance(cards[0], str):
        try:
            card_objects = string_list_to_cards(cards)
        except ValueError as e:
            logger.warning(f"Invalid card in hand: {e}")
            return False
    else:
        card_objects = cards

    # Prüfe auf Duplikate
    if len(set(card_objects)) != len(card_objects):
        logger.warning("Duplicate cards found in hand")
        return False

    return True


## Deprecated Helfer entfernt (get_compatibility_functions, parse_hole_cards, parse_community_cards, __main__ Demo)
