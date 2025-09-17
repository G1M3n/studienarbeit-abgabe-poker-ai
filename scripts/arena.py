#!/usr/bin/env python3
"""
Head-to-Head Arena für Poker-Modelle und Strategien mit erweiterten Analysefunktionen.

Kernfunktionalitäten:
- Head-to-Head Duelle zwischen verschiedenen Poker-Strategien und ML-Modellen
- Unterstützt eingebaute Policies (random, tight, aggressive) und trainierte Modelle
- Vollständige Feature-Rekonstruktion für ML-Modell-Kompatibilität mit Training-Pipeline
- Robuste Seed-Verwaltung für reproduzierbare Experimente

Unterstützte Modelltypen:
- XGBoost-Modelle mit Feature-Alignment und Label-Encoding
- Logistic Regression mit Feature-Synchronisation und Pipeline-Support
- CFR-Modelle mit spielerspezifischen Pfaden und abstrakten Information-Sets
- DeepCFR-Modelle mit automatischer Keras-Datei-Erkennung (optional bei TensorFlow-Verfügbarkeit)

Erweiterte Batch-Test-Modi:
- Multi-Seed-Testing: Parallele Ausführung mit verschiedenen Random-Seeds
- Seed-Abhängigkeits-Analyse: Automatische Stabilitätsanalyse über 4 Standard-Seeds
- Statistische Auswertung: Winrate-Varianz, Standardabweichung und Instabilitäts-Erkennung
- Batch-Processing: Systematische Evaluierung mit Progress-Tracking und Fehlerbehandlung

Feature-Engineering:
- Vollständige 182-Feature-Rekonstruktion kompatibel mit Training-Pipeline
- Legacy-Fallback für einfache Feature-Sets bei Kompatibilitätsproblemen
- Automatische Karten-, Positions- und Hand-Strength-Features
- Board-Analyse, Stack-Sizing und erweiterte Poker-Metriken
"""

from __future__ import annotations
import argparse
import os
import sys
import logging
import io
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from typing import Callable, Dict, List, Optional, Tuple, Any
import numpy as np

# Projektpfad hinzufügen (Skript liegt in poker-algorithms/scripts)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.append(PROJECT_DIR)

from src.simulate_poker import PokerSimulator, Player, Action  # noqa: E402
from src.models.cfr import (  # noqa: E402
    SimplifiedCFRAgent,
    GameState as CFRGameState,
    get_abstract_info_set,
    load_cfr_model,
)
# Deep CFR wird lazy importiert, um TensorFlow-Abhängigkeiten optional zu halten
# from src.models.deep_cfr import load_deep_cfr_model  # noqa: E402
from src.utils import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)


# -----------------------------
# Modell-Ladehilfen
# -----------------------------

def _latest_model_path(prefix: str) -> Optional[str]:
    """Findet das neueste Modell mit gegebenem Präfix basierend auf Dateierstellungszeit.
    
    Durchsucht das experiments/models/ Verzeichnis nach .pkl-Dateien, die mit dem
    angegebenen Präfix beginnen, und gibt den Pfad zur neuesten Datei zurück.
    
    Args:
        prefix: Dateiname-Präfix zum Filtern (z.B. 'xgboost', 'cfr_')
        
    Returns:
        Vollständiger Pfad zur neuesten Modell-Datei oder None wenn nicht gefunden
    """
    models_dir = os.path.join(PROJECT_DIR, 'experiments', 'models')
    if not os.path.isdir(models_dir):
        return None
    candidates = [os.path.join(models_dir, f) for f in os.listdir(models_dir) if f.startswith(prefix) and f.endswith('.pkl')]
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def load_xgb_model(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Lädt XGBoost-Modell mit Feature-Namen und Label-Encoder aus .pkl-Datei.
    
    Verwendet automatische Pfad-Erkennung basierend auf neuester 'xgboost'-Datei
    oder lädt spezifischen Pfad. Unterstützt das komplette Modell-Dict Format
    aus der Training-Pipeline.
    
    Args:
        path: Optionaler expliziter Pfad zur Modell-Datei
        
    Returns:
        Dictionary mit 'model', 'feature_names', 'label_encoder' oder None bei Fehlern
    """
    try:
        from src.models.xgboost_model import load_xgboost_model
        if path is None:
            path = _latest_model_path('xgboost')
        if not path:
            logger.warning("Kein XGBoost-Modell gefunden")
            return None
        return load_xgboost_model(path)
    except Exception as e:  # pragma: no cover
        logger.error(f"XGBoost Model laden fehlgeschlagen: {e}")
        return None


def load_logreg_model(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Lädt Logistic Regression-Modell aus .pkl-Datei via joblib.
    
    Automatische Erkennung der neuesten 'logistic_regression'-Datei oder
    expliziter Pfad-Support. Kompatibel mit sklearn Pipeline-Objekten.
    
    Args:
        path: Optionaler expliziter Pfad zur Modell-Datei
        
    Returns:
        Dictionary mit Modell-Objekten oder None bei Fehlern
    """
    try:
        import joblib
        if path is None:
            path = _latest_model_path('logistic_regression')
        if not path:
            logger.warning("Kein Logistic-Regression-Modell gefunden")
            return None
        return joblib.load(path)
    except Exception as e:  # pragma: no cover
        logger.error(f"LogReg Model laden fehlgeschlagen: {e}")
        return None


def load_cfr_avg_strategy(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Lädt CFR average_strategy aus Modell-Datei mit flexibler Pfad-Behandlung.
    
    Unterstützt sowohl automatische Erkennung der neuesten CFR-Datei als auch
    explizite Pfad-Angaben. Normalisiert Pfade für load_cfr_model() Kompatibilität
    und extrahiert die average_strategy aus dem geladenen Payload.
    
    Args:
        path: Pfad zur CFR-Datei (optional, verwendet neueste 'cfr_'-Datei wenn None)
        
    Returns:
        Dictionary mit CFR average_strategy oder None bei Fehlern
    """
    try:
        if path is None:
            path = _latest_model_path('cfr_')
        if not path:
            logger.warning("Kein CFR-Modell gefunden")
            return None
        
        # Normalisiere Pfad zu Dateiname für load_cfr_model
        if path.startswith('experiments/models/'):
            filename = os.path.basename(path)
        elif os.path.isabs(path):
            filename = os.path.basename(path)
        else:
            filename = path
            
        payload = load_cfr_model(filename)
        avg = payload.get('average_strategy') if isinstance(payload, dict) else None
        if not avg:
            logger.error("CFR average_strategy fehlt im geladenen Artefakt")
            return None
        return avg
    except Exception as e:  # pragma: no cover
        logger.error(f"CFR Model laden fehlgeschlagen: {e}")
        return None


def load_deepcfr(base_path: Optional[str] = None):
    """Lädt DeepCFR-Modell aus Keras-Dateien mit automatischer Suffix-Erkennung.
    
    Sucht automatisch nach Keras-Dateipaaren (_adv/_strat oder _advantage/_strategy)
    im models/ Verzeichnis oder verwendet expliziten Basis-Pfad. Bereinigt Pfade
    von bekannten Suffixen und lädt das DeepCFR-Modell mit optionaler TensorFlow-Abhängigkeit.
    
    Args:
        base_path: Basis-Pfad ohne _adv/_strat Suffix (optional, automatische Erkennung)
        
    Returns:
        DeepCFR-Modell-Objekt oder None bei Fehlern/fehlender TensorFlow-Abhängigkeit
    """
    try:
        if base_path is None:
            models_dir = os.path.join(PROJECT_DIR, 'experiments', 'models')
            if not os.path.isdir(models_dir):
                logger.warning("Kein DeepCFR-Modelbasis gefunden")
                return None
            # Suche kompatible Suffix-Paare
            suffix_pairs = [('_adv.keras', '_strat.keras'), ('_advantage.keras', '_strategy.keras')]
            candidates: List[Tuple[str, float]] = []
            for fname in os.listdir(models_dir):
                fpath = os.path.join(models_dir, fname)
                for adv_suf, strat_suf in suffix_pairs:
                    if fname.endswith(adv_suf):
                        base = fpath[: -len(adv_suf)]
                        try:
                            mtime = os.path.getmtime(fpath)
                        except Exception:
                            mtime = 0.0
                        candidates.append((base, mtime))
                        break
            if not candidates:
                logger.warning("Kein DeepCFR-Modelbasis gefunden")
                return None
            base_path = max(candidates, key=lambda x: x[1])[0]
        if not base_path:
            logger.warning("Kein DeepCFR-Modelbasis gefunden")
            return None
        # Bereinige Pfad von bekannten Suffixen
        for suf in ('_adv.keras', '_strat.keras', '_advantage.keras', '_strategy.keras'):
            if base_path.endswith(suf):
                base_path = base_path[: -len(suf)]
        
        try:
            from src.models.deep_cfr import load_deep_cfr_model
            return load_deep_cfr_model(base_path)
        except ImportError as e:
            logger.warning(f"Deep CFR nicht verfügbar (TensorFlow-Abhängigkeit): {e}")
            return None
    except Exception as e:  # pragma: no cover
        logger.error(f"DeepCFR Model laden fehlgeschlagen: {e}")
        return None


# -----------------------------
# Feature-Building für Policies
# -----------------------------

def build_runtime_features_legacy(sim: PokerSimulator, player: Player, pot: int, to_call: int, community_cards, round_name: str,
                           stack_to_pot_ratio: float, num_players: int) -> Dict[str, float]:
    """Berechnet vereinfachtes Feature-Set zur Laufzeit (Legacy-Version).
    
    DEPRECATED: Verwende build_runtime_features() für vollständige Modell-Kompatibilität.
    Diese Version erzeugt nur ~17 grundlegende Features basierend auf Hand-Strength-Evaluation
    und führt zu Feature-Mismatch mit trainierten 182-Feature-Modellen. Nur als Fallback verwendet.
    
    Args:
        sim: PokerSimulator für Hand-Strength-Evaluation
        player: Aktueller Spieler mit Hole-Cards
        pot: Aktueller Pot-Betrag
        to_call: Zu zahlendes Call-Betrag
        community_cards: Community Cards für Evaluation
        round_name: Spielrunde (preflop, flop, turn, river)
        stack_to_pot_ratio: Stack-zu-Pot-Verhältnis
        num_players: Anzahl aktive Spieler
        
    Returns:
        Dictionary mit grundlegenden Features (~17 Features)
    """
    # Handstärke-Bewertung
    fs = sim._evaluate_hand_strength(player.hole_cards, community_cards)
    # Pot-Odds-Berechnung
    pot_odds = (to_call / (max(1, (pot - to_call)) + to_call)) if to_call > 0 else 0.0
    feats = {
        'hand_strength': float(fs.get('hand_strength', 0.0)),
        'hand_rank': float(fs.get('hand_rank', 0.0)),
        'is_pair': float(1.0 if fs.get('is_pair', False) else 0.0),
        'is_suited': float(1.0 if fs.get('is_suited', False) else 0.0),
        'is_connected': float(1.0 if fs.get('is_connected', False) else 0.0),
        'high_card_value': float(fs.get('high_card_value', 0.0)),
        'low_card_value': float(fs.get('low_card_value', 0.0)),
        'gap_size': float(fs.get('gap_size', 0.0)),
        'flush_draw': float(1.0 if fs.get('flush_draw', False) else 0.0),
        'straight_draw': float(1.0 if fs.get('straight_draw', False) else 0.0),
        'overcards': float(fs.get('overcards', 0.0)),
        'to_call': float(to_call),
        'pot_after': float(pot),  # Aktueller Pot als Näherung
        'pot_odds': float(pot_odds),
        'stack_to_pot_ratio': float(stack_to_pot_ratio),
        'num_players': float(num_players),
    }
    # Rundendefinition als Feature
    rn = round_name.lower() if isinstance(round_name, str) else str(round_name)
    feats[f'round_is_{rn}'] = 1.0
    return feats


def build_runtime_features(sim: PokerSimulator, player: Player, pot: int, to_call: int, community_cards, round_name: str,
                           stack_to_pot_ratio: float, num_players: int) -> Dict[str, float]:
    """Generiert vollständiges Feature-Set kompatibel mit trainierten ML-Modellen.
    
    Rekonstruiert das komplette 182-Feature-Set aus der Training-Pipeline für maximale
    Kompatibilität mit XGBoost- und LogisticRegression-Modellen. Verwendet die Original
    Feature-Engineering-Pipeline (encode_cards, encode_positions, etc.) zur Laufzeit.
    
    Feature-Kategorien:
    - Basis-Features: pot_size, stack_size, bet_amount, to_call, num_players
    - Karten-Features: Hole-Card und Community-Card Encoding über encode_cards()
    - Positions-Features: Spieler-Position Encoding über encode_positions() 
    - Action-Features: Filtered Action-Features ohne Data-Leakage
    - Hand-Strength: compute_hand_strength() Pipeline-Integration
    - Runden-Features: Preflop/Postflop-Kategorisierung
    - Board-Analyse: Suit/Rank-Verteilungen, Flop/Turn/River-Karten
    - Stack-Sizing: Short/Medium/Deep-Stack Kategorisierung
    - Erweiterte Features: Preflop-Strength, Pocket-Pairs, Connected/Suited-Boni
    
    Args:
        sim: PokerSimulator-Instanz für Hand-Evaluation
        player: Aktueller Spieler mit Hole-Cards und Chips
        pot: Aktueller Pot-Betrag
        to_call: Zu zahlendes Call-Betrag
        community_cards: Community Cards für Board-Analyse
        round_name: Spielrunde (preflop, flop, turn, river)
        stack_to_pot_ratio: Stack-zu-Pot-Verhältnis
        num_players: Anzahl aktive Spieler
        
    Returns:
        Dictionary mit ~182 Features (Ziel-Kompatibilität mit Training-Pipeline)
    """
    from src.features import encode_cards, encode_positions, create_action_features, compute_hand_strength
    import pandas as pd
    
    # Konvertiere Arena-Zustand zu DataFrame-Format für Feature-Pipeline
    player_cards_str = ''.join([str(card) for card in player.hole_cards]) if player.hole_cards else ''
    community_cards_str = ''.join([str(card) for card in community_cards]) if community_cards else ''
    
    # Schätze fehlende Werte basierend auf Arena-Kontext
    pot_before = max(0, pot - to_call)
    stack_size = getattr(player, 'chips', 1000)
    bet_amount = to_call
    position = 'BTN'  # Standard-Position für Arena-Simulationen
    
    # DataFrame für Feature-Engineering-Pipeline erstellen
    df_row = pd.DataFrame({
        'pot_size': [pot],
        'pot_before': [pot_before], 
        'pot_after': [pot],
        'stack_size': [stack_size],
        'bet_amount': [bet_amount],
        'to_call': [to_call],
        'num_players': [num_players],
        'final_chips': [stack_size],
        'net_result': [0],
        'simulation_batch': [0],
        'player_cards': [player_cards_str],
        'community_cards': [community_cards_str],
        'position': [position],
        'action': ['fold'],  # Dummy
        'round': [round_name.lower()],
    })
    
    try:
        # Feature-Engineering durch Training-Pipeline
        feats = {}
        
        # 1. Basis-Features aus Arena-Kontext
        feats.update({
            'pot_size': float(pot),
            'pot_before': float(pot_before),
            'pot_after': float(pot),
            'stack_size': float(stack_size),
            'bet_amount': float(bet_amount),
            'to_call': float(to_call),
            'num_players': float(num_players),
            'final_chips': float(stack_size),
            'net_result': 0.0,
            'simulation_batch': 0.0,
        })
        
        # 2. Karten-Features durch Encoding-Pipeline
        try:
            df_with_cards = encode_cards(df_row.copy())
            card_cols = [col for col in df_with_cards.columns if col not in df_row.columns]
            for col in card_cols:
                if not df_with_cards[col].isna().all():
                    feats[col] = float(df_with_cards[col].iloc[0])
        except Exception as e:
            logger.warning(f"Card encoding failed: {e}")
        
        # 3. Positions-Features
        try:
            df_with_pos = encode_positions(df_row.copy())
            pos_cols = [col for col in df_with_pos.columns if col not in df_row.columns]
            for col in pos_cols:
                if not df_with_pos[col].isna().all():
                    feats[col] = float(df_with_pos[col].iloc[0])
        except Exception as e:
            logger.warning(f"Position encoding failed: {e}")
        
        # 4. Action-Features (ohne Data-Leakage)
        try:
            df_with_actions = create_action_features(df_row.copy())
            action_cols = [col for col in df_with_actions.columns if col not in df_row.columns]
            for col in action_cols:
                # Filtere potentielle Leakage-Features
                if not any(leak in col.lower() for leak in ['action_', 'bet_size', 'aggr']):
                    if not df_with_actions[col].isna().all():
                        feats[col] = float(df_with_actions[col].iloc[0])
        except Exception as e:
            logger.warning(f"Action features failed: {e}")
        
        # 5. Hand-Strength-Features
        try:
            df_with_strength = compute_hand_strength(df_row.copy())
            strength_cols = [col for col in df_with_strength.columns if col not in df_row.columns]
            for col in strength_cols:
                if not df_with_strength[col].isna().all():
                    value = df_with_strength[col].iloc[0]
                    # Konvertiere kategorische zu numerischen Werten
                    if isinstance(value, str):
                        # Mapping für kategorische Hand-Strength-Werte
                        strength_map = {'weak': 0.2, 'medium': 0.5, 'strong': 0.8, 'very_strong': 0.95}
                        feats[col] = float(strength_map.get(value, 0.5))
                    else:
                        feats[col] = float(value)
        except Exception as e:
            logger.warning(f"Hand strength failed: {e}")
        
        # 6. Runden-Features
        round_features = {
            'round_numeric': {'preflop': 1, 'flop': 2, 'turn': 3, 'river': 4}.get(round_name.lower(), 1),
            'is_preflop': 1 if round_name.lower() == 'preflop' else 0,
            'is_flop': 1 if round_name.lower() == 'flop' else 0,
            'is_turn': 1 if round_name.lower() == 'turn' else 0,
            'is_river': 1 if round_name.lower() == 'river' else 0,
            'is_postflop': 0 if round_name.lower() == 'preflop' else 1,
        }
        feats.update({k: float(v) for k, v in round_features.items()})
        
        # 7. Erweiterte Hole-Card-Analyse
        if player.hole_cards and len(player.hole_cards) >= 2:
            hole1, hole2 = player.hole_cards[0], player.hole_cards[1]
            
            # Basis Hole-Card-Eigenschaften
            feats['hole_card_1_rank'] = float(hole1.rank.value)
            feats['hole_card_2_rank'] = float(hole2.rank.value)
            # Suit-Mapping zu numerischen Werten
            suit_map = {'H': 1, 'D': 2, 'C': 3, 'S': 4}
            feats['hole_card_1_suit'] = float(suit_map.get(hole1.suit.value, 1))
            feats['hole_card_2_suit'] = float(suit_map.get(hole2.suit.value, 1))
            feats['hole_cards_suited'] = float(1 if hole1.suit == hole2.suit else 0)
            feats['hole_cards_connected'] = float(1 if abs(hole1.rank.value - hole2.rank.value) == 1 else 0)
            
            # Pocket-Pair-Analyse
            is_pair = hole1.rank == hole2.rank
            feats['is_pocket_pair'] = float(1 if is_pair else 0)
            if is_pair:
                feats['pocket_pair_strength'] = float(hole1.rank.value / 14.0)  # Normalisierung auf 0-1
            else:
                feats['pocket_pair_strength'] = 0.0
                
            # High-Card/Low-Card-Analyse
            high_card = max(hole1.rank.value, hole2.rank.value)
            low_card = min(hole1.rank.value, hole2.rank.value)
            feats['high_card_strength'] = float(high_card / 14.0)
            feats['low_card_value_rank'] = float(low_card)
            
            # Boolean-Features für spezielle Karten
            for i, card in enumerate([hole1, hole2], 1):
                for rank_name in ['ace', 'king', 'queen', 'jack', 'ten']:
                    rank_val = {'ace': 14, 'king': 13, 'queen': 12, 'jack': 11, 'ten': 10}[rank_name]
                    feats[f'hole_card_{i}_is_{rank_name}'] = float(1 if card.rank.value == rank_val else 0)
                    
                # Suit-Name-Mapping
                suit_name_map = {'H': 'hearts', 'D': 'diamonds', 'C': 'clubs', 'S': 'spades'}
                card_suit = suit_name_map.get(card.suit.value, 'hearts')
                
                for suit_name in ['hearts', 'diamonds', 'clubs', 'spades']:
                    feats[f'hole_card_{i}_is_{suit_name}'] = float(1 if card_suit == suit_name else 0)
        
        # 8. Board-Analyse-Features
        if community_cards:
            # Suit- und Rank-Verteilungen
            suits = {'hearts': 0, 'diamonds': 0, 'clubs': 0, 'spades': 0}
            rank_counts = {r: 0 for r in range(2, 15)}  # Ranks 2-14 (Ace high)
            
            # Suit-Mapping für Community Cards
            suit_name_map = {'H': 'hearts', 'D': 'diamonds', 'C': 'clubs', 'S': 'spades'}
            suit_value_map = {'H': 1, 'D': 2, 'C': 3, 'S': 4}
            
            for card in community_cards:
                suit_name = suit_name_map.get(card.suit.value, 'hearts')
                suits[suit_name] += 1
                rank_counts[card.rank.value] += 1
            
            # Suit-Verteilungs-Features
            for suit, count in suits.items():
                feats[f'board_{suit}_count'] = float(count)
                
            # Rank-Verteilungs-Features  
            for rank, count in rank_counts.items():
                feats[f'board_rank_{rank}_count'] = float(count)
                
            # Individuelle Karten-Features für Flop/Turn/River
            for i, card in enumerate(community_cards):
                if i < 3:  # Flop-Karten
                    feats[f'flop_{i+1}_rank'] = float(card.rank.value)
                    feats[f'flop_{i+1}_suit'] = float(suit_value_map.get(card.suit.value, 1))
                    
                    # Boolean-Features für spezielle Karten
                    for rank_name in ['ace', 'king', 'queen', 'jack']:
                        rank_val = {'ace': 14, 'king': 13, 'queen': 12, 'jack': 11}[rank_name]
                        feats[f'flop_{i+1}_is_{rank_name}'] = float(1 if card.rank.value == rank_val else 0)
                    
                    card_suit = suit_name_map.get(card.suit.value, 'hearts')
                    for suit_name in ['hearts', 'diamonds', 'clubs', 'spades']:
                        feats[f'flop_{i+1}_is_{suit_name}'] = float(1 if card_suit == suit_name else 0)
                        
                elif i == 3:  # Turn-Karte
                    feats['turn_rank'] = float(card.rank.value)
                    feats['turn_suit'] = float(suit_value_map.get(card.suit.value, 1))
                    
                    card_suit = suit_name_map.get(card.suit.value, 'hearts')
                    for suit_name in ['hearts', 'diamonds', 'clubs', 'spades']:
                        feats[f'turn_is_{suit_name}'] = float(1 if card_suit == suit_name else 0)
                        
                elif i == 4:  # River-Karte
                    feats['river_rank'] = float(card.rank.value)
                    feats['river_suit'] = float(suit_value_map.get(card.suit.value, 1))
                    
                    card_suit = suit_name_map.get(card.suit.value, 'hearts')
                    for suit_name in ['hearts', 'diamonds', 'clubs', 'spades']:
                        feats[f'river_is_{suit_name}'] = float(1 if card_suit == suit_name else 0)
        
        # 9. Stack- und Bet-Sizing-Features
        if stack_size > 0 and pot > 0:
            stack_pot_ratio = stack_size / pot
            feats['is_short_stack'] = float(1 if stack_pot_ratio < 5 else 0)
            feats['is_medium_stack'] = float(1 if 5 <= stack_pot_ratio < 20 else 0)
            feats['is_deep_stack'] = float(1 if stack_pot_ratio >= 20 else 0)
            
        if to_call > 0 and pot > 0:
            bet_pot_ratio = to_call / pot
            feats['is_small_bet'] = float(1 if bet_pot_ratio < 0.5 else 0)
            feats['is_large_bet'] = float(1 if bet_pot_ratio > 1.0 else 0)
        else:
            feats['is_small_bet'] = 0.0
            feats['is_large_bet'] = 0.0
            
        # 10. Abgeleitete Features
        if 'pot_size' in feats and 'to_call' in feats and feats['to_call'] > 0:
            feats['pot_odds'] = float(feats['to_call'] / (feats['pot_size'] + feats['to_call']))
        else:
            feats['pot_odds'] = 0.0
            
        if 'stack_size' in feats and 'pot_size' in feats and feats['pot_size'] > 0:
            feats['stack_to_pot_ratio'] = float(feats['stack_size'] / feats['pot_size'])
        else:
            feats['stack_to_pot_ratio'] = float(stack_to_pot_ratio)
            
        # 11. Erweiterte Hand-Strength-Features
        if 'hand_strength' in feats:
            # Preflop-Strength-Schätzung
            if round_name.lower() == 'preflop' and player.hole_cards and len(player.hole_cards) >= 2:
                hole1, hole2 = player.hole_cards[0], player.hole_cards[1]
                
                # Basis-Preflop-Strength-Berechnung
                pair_bonus = 0.3 if hole1.rank == hole2.rank else 0
                suit_bonus = 0.1 if hole1.suit == hole2.suit else 0  
                connected_bonus = 0.05 if abs(hole1.rank.value - hole2.rank.value) == 1 else 0
                high_card_bonus = max(hole1.rank.value, hole2.rank.value) / 28.0  # Normalisierung
                
                feats['preflop_strength'] = float(min(1.0, pair_bonus + suit_bonus + connected_bonus + high_card_bonus))
                feats['suited_bonus'] = float(suit_bonus)
                feats['connected_bonus'] = float(connected_bonus)
            else:
                feats['preflop_strength'] = float(feats.get('hand_strength', 0.5))
                feats['suited_bonus'] = 0.0
                feats['connected_bonus'] = 0.0
        
        # 12. Duplikate für Trainings-Kompatibilität
        if 'round_numeric' in feats:
            feats['round_numeric.1'] = feats['round_numeric']
        if 'is_preflop' in feats:
            feats['is_preflop.1'] = feats['is_preflop']
        if 'is_postflop' in feats:
            feats['is_postflop.1'] = feats['is_postflop']
        if 'hand_strength' in feats:
            feats['hand_strength.1'] = feats['hand_strength']
            
        # 13. Normalisierte Features
        if 'final_chips' in feats and feats['final_chips'] > 0:
            feats['final_chips_normalized'] = float(feats['final_chips'] / 2000.0)  # Standard 2k Starting Stack
        
        logger.debug(f"Runtime features generated: {len(feats)} features (target: 182)")
        
        # Fallback zu Legacy-Features bei geringer Feature-Anzahl
        if len(feats) < 60:
            logger.warning("Low feature count, adding legacy features...")
            legacy_feats = build_runtime_features_legacy(sim, player, pot, to_call, community_cards,
                                                       round_name, stack_to_pot_ratio, num_players)
            # Ergänze fehlende Features ohne Überschreibung
            for k, v in legacy_feats.items():
                if k not in feats:
                    feats[k] = v
                    
        return feats
        
    except Exception as e:
        logger.warning(f"Advanced feature generation failed: {e}")
        logger.info("Falling back to legacy feature generation...")
        return build_runtime_features_legacy(sim, player, pot, to_call, community_cards, 
                                           round_name, stack_to_pot_ratio, num_players)


@contextmanager
def _suppress_output(enabled: bool):
    """Unterdrückt stdout/stderr und Logging bei aktiviertem quiet-Mode."""
    if not enabled:
        yield
    else:
        # Temporäres Deaktivieren von Logging und Ausgabe-Redirection
        prev_disable = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            with io.StringIO() as _buf, redirect_stdout(_buf), redirect_stderr(_buf):
                yield
        finally:
            logging.disable(prev_disable)


def make_xgb_strategy(model_dict: Dict[str, Any], quiet: bool = False) -> Callable:
    """Erstellt Strategy-Funktion für XGBoost-Modelle mit Feature-Alignment."""
    # Lokale Imports für reduzierte Abhängigkeiten
    from src.models.xgboost_model import align_features_for_inference

    feature_names_train: List[str] = model_dict.get('feature_names', []) or []
    label_encoder = model_dict.get('label_encoder')

    def strategy(player: Player, pot: int, to_call: int, community_cards, round_name: str, spr: float) -> Tuple[Action, int]:
        sim = strategy._sim  # type: ignore[attr-defined]
        num_players = getattr(sim, 'last_num_players', 2)
        feats = build_runtime_features(sim, player, pot, to_call, community_cards, round_name, spr, num_players)
        # Feature-Namen und -Array für Modell-Eingabe
        names = list(feats.keys())
        X = np.array([[feats[n] for n in names]], dtype=float)
        with _suppress_output(quiet):
            X_aligned, _ = align_features_for_inference(model_dict, X, feature_names=names)
            pred = model_dict['model'].predict(X_aligned)
        if label_encoder is not None:
            try:
                pred = label_encoder.inverse_transform(pred)
            except Exception:
                pass
        action_str = str(pred[0]) if isinstance(pred, (list, np.ndarray)) else str(pred)
        return _normalize_action(action_str, to_call, pot, player)

    return strategy


def make_logreg_strategy(model_dict: Dict[str, Any], quiet: bool = False) -> Callable:
    """Erstellt Strategy-Funktion für Logistic Regression mit Feature-Synchronisation."""
    try:
        from src.utils.feature_sync import synchronize_features
    except Exception:
        synchronize_features = None  # type: ignore

    feature_names_train: List[str] = model_dict.get('feature_names', []) or []
    lr_model = model_dict.get('model')

    def _expected_feature_count(m) -> Optional[int]:
        """Ermittelt erwartete Feature-Anzahl aus Modell-Attributen."""
        try:
            if hasattr(m, 'coef_'):
                return int(m.coef_.shape[1])  # type: ignore[attr-defined]
            if hasattr(m, 'n_features_in_'):
                return int(getattr(m, 'n_features_in_'))
            # Pipeline-Steps durchsuchen
            if hasattr(m, 'steps'):
                for _name, step in getattr(m, 'steps', []):
                    if hasattr(step, 'coef_'):
                        return int(step.coef_.shape[1])  # type: ignore[attr-defined]
                    if hasattr(step, 'n_features_in_'):
                        return int(getattr(step, 'n_features_in_'))
        except Exception:
            return None
        return None

    expected_feat_count = _expected_feature_count(lr_model)

    def strategy(player: Player, pot: int, to_call: int, community_cards, round_name: str, spr: float) -> Tuple[Action, int]:
        sim = strategy._sim  # type: ignore[attr-defined]
        num_players = getattr(sim, 'last_num_players', 2)
        feats = build_runtime_features(sim, player, pot, to_call, community_cards, round_name, spr, num_players)
        names = list(feats.keys())
        X = np.array([[feats[n] for n in names]], dtype=float)
        if feature_names_train and synchronize_features is not None:
            try:
                with _suppress_output(quiet):
                    X_sync, _ = synchronize_features(X, names, feature_names_train)
            except Exception:
                X_sync = X
        else:
            X_sync = X
        # Feature-Anzahl an Trainingsmodell anpassen (Padding/Truncation)
        if expected_feat_count is not None:
            try:
                current = X_sync.shape[1]
                if current < expected_feat_count:
                    pad = np.zeros((X_sync.shape[0], expected_feat_count - current), dtype=X_sync.dtype)
                    X_sync = np.concatenate([X_sync, pad], axis=1)
                elif current > expected_feat_count:
                    X_sync = X_sync[:, :expected_feat_count]
            except Exception:
                pass
        with _suppress_output(quiet):
            pred = lr_model.predict(X_sync)
        action_str = str(pred[0]) if isinstance(pred, (list, np.ndarray)) else str(pred)
        return _normalize_action(action_str, to_call, pot, player)

    return strategy


# -----------------------------
# CFR/Deep-CFR Adapter
# -----------------------------

_RANK_MAP = {11: 'J', 12: 'Q', 13: 'K', 14: 'A', 10: 'T'}


def _rank_to_str(v: int) -> str:
    return _RANK_MAP.get(int(v), str(int(v)))


def _card_to_str(card) -> str:
    try:
        # card ist src.simulate_poker.Card
        r = getattr(card, 'rank').value if hasattr(getattr(card, 'rank', None), 'value') else getattr(card, 'rank')
        s = getattr(card, 'suit').value if hasattr(getattr(card, 'suit', None), 'value') else getattr(card, 'suit')
        return f"{_rank_to_str(int(r))}{str(s)}"
    except Exception:
        return "XX"


def _build_cfr_gamestate(players: List[Player], current_player_id: int, community_cards, round_name: str, pot: float) -> CFRGameState:
    """Konvertiert Arena-Zustand zu CFR GameState mit deterministischer Action-History.
    
    Erstellt ein CFRGameState-Objekt aus dem aktuellen Arena-Zustand für CFR-Modell-Integration.
    Verwendet deterministische Action-History-Rekonstruktion basierend auf spielneutralen Faktoren
    (Pot-Größe, Betting-Patterns, Runde) um konsistente Information-Sets zu gewährleisten.
    
    Action-History-Algorithmus:
    - MD5-Hash aus Runde, Community-Cards, Bet-Totals und aktiven Spielern
    - Preflop: Call/Raise-Pattern basierend on Betting-Level
    - Postflop: Check/Bet-Pattern abhängig von Pot-Verhältnis
    - Deterministischer Fallback ohne Player-spezifische Informationen
    
    Args:
        players: Liste aller Spieler mit Hole-Cards und Bet-Status
        current_player_id: ID des aktuell handelnden Spielers
        community_cards: Community Cards für Board-State
        round_name: Spielrunde (preflop, flop, turn, river)
        pot: Aktueller Pot-Betrag
        
    Returns:
        CFRGameState für SimplifiedCFRAgent.get_action()
    """
    # Hole Cards als String-Tupel
    player_cards: List[Tuple[str, str]] = []
    for p in players:
        hc = p.hole_cards if getattr(p, 'hole_cards', None) else []
        if len(hc) >= 2:
            player_cards.append((_card_to_str(hc[0]), _card_to_str(hc[1])))
        else:
            player_cards.append(("X", "X"))
    
    # Community Cards konvertieren
    comm = [_card_to_str(c) for c in community_cards] if community_cards else []
    
    # Aktuelle Bets und Spieler-Status
    bets = [float(getattr(p, 'current_bet', 0)) for p in players]
    active = [bool(getattr(p, 'is_active', True)) for p in players]
    
    # Runden-Normalisierung
    rn = str(round_name).lower()
    if rn not in ('preflop', 'flop', 'turn', 'river'):
        rn = 'preflop'
    
    # Deterministische Action-History für CFR-Kompatibilität
    hist: List[str] = []
    
    try:
        # Deterministischer Hash basierend auf neutraler Spielsituation
        import hashlib
        total_bets = sum(bets)
        max_bet = max(bets) if bets else 0
        num_active = sum(active)
        
        # Hash basiert nur auf spielneutralen Faktoren
        situation_str = f"{rn}_{len(comm)}_{total_bets:.0f}_{max_bet:.0f}_{num_active}"
        situation_hash = int(hashlib.md5(situation_str.encode()).hexdigest()[:8], 16)
        
        # Action-Pattern basierend auf Hash-Wert
        hash_mod = situation_hash % 100
        
        # Preflop-Pattern
        if rn == 'preflop':
            if total_bets <= 30:  # Frühe Phase
                hist = ['c'] if hash_mod < 60 else []
            elif total_bets <= 100:  # Standard-Betting
                hist = ['c', 'r'] if hash_mod < 70 else ['c']
            else:  # Heavy Action
                hist = ['c', 'r', 'r'] if hash_mod < 50 else ['c', 'r']
        
        # Postflop-Pattern
        else:
            if total_bets <= 20:  # Geringes Betting
                hist = ['c', 'c'] if hash_mod < 40 else ['c']
            elif total_bets <= pot * 0.5:  # Mittleres Betting
                hist = ['c', 'b'] if hash_mod < 60 else ['b']
            else:  # Hohes Betting
                hist = ['b', 'r'] if hash_mod < 50 else ['c', 'b', 'r']
                
        # History-Länge begrenzen
        hist = hist[:4]  # Maximal 4 Actions für Konsistenz
        
    except Exception as e:
        # Deterministischer Fallback ohne Player-Bias  
        fallback_seed = (len(rn) + len(comm)) % 7
        if rn == 'preflop':
            hist = [['c'], ['c', 'r'], []][fallback_seed % 3]
        else:
            hist = [['c'], ['c', 'b'], ['b']][fallback_seed % 3]
            
    # Current Player ID validieren
    cp = int(current_player_id) if 0 <= int(current_player_id) < len(players) else 0
    
    return CFRGameState(
        player_cards=player_cards,
        community_cards=comm,
        pot=float(pot),
        bets=bets,
        active_players=active,
        current_player=cp,
        round_name=rn,
        action_history=hist,  # Rekonstruierte Action-History
    )


def make_cfr_strategy(avg_strategy: Dict[str, Any]) -> Callable:
    """Erstellt CFR-Strategy-Funktion mit Information-Set-Abstraktion für Arena-Integration.
    
    Erstellt einen SimplifiedCFRAgent mit der geladenen average_strategy und aktivierter
    Information-Set-Abstraktion. Die Strategy-Funktion konvertiert Arena-Zustand zu 
    CFRGameState und nutzt get_abstract_info_set() für robuste Action-Auswahl.
    
    Args:
        avg_strategy: CFR average_strategy Dictionary aus load_cfr_avg_strategy()
        
    Returns:
        Strategy-Funktion kompatibel mit Arena dispatch_strategy()
    """
    agent = SimplifiedCFRAgent(avg_strategy, use_abstract_info=True)  # Abstraktions-Modus

    def strategy(player: Player, pot: int, to_call: int, community_cards, round_name: str, spr: float) -> Tuple[Action, int]:
        sim = strategy._sim  # type: ignore[attr-defined]
        players = strategy._players  # type: ignore[attr-defined]
        
        # GameState für CFR erstellen
        gs = _build_cfr_gamestate(players, player.id, community_cards, round_name, pot)
        
        # CFR-Agent mit abstrakten Information-Sets
        act = agent.get_action(gs)  # Nutzt get_abstract_info_set()
        return _normalize_action(act, to_call, pot, player)

    return strategy


def make_deepcfr_strategy(model) -> Callable:
    """Erstellt Strategy-Funktion für DeepCFR-Modelle mit Feature-Vektor-Eingabe.
    
    Konvertiert Arena-Features zu numerischem Vektor für DeepCFR Neural Network-Input.
    Verwendet eine Auswahl von 16 Basis-Features, die zu input_dim gepaddet/truncated werden.
    
    Feature-Auswahl für DeepCFR (16 Features):
    - Hand-Strength-Features: hand_strength, hand_rank, is_pair, is_suited, is_connected
    - Karten-Features: high_card_value, low_card_value, gap_size
    - Draw-Features: flush_draw, straight_draw, overcards  
    - Pot-Features: to_call, pot_after, pot_odds, stack_to_pot_ratio, num_players
    
    Hinweis: Feature-Kompatibilität ist eine Näherung ohne identisches Training-Set,
    da DeepCFR-Training andere Feature-Engineering verwendet als die Arena.
    
    Args:
        model: DeepCFR-Modell-Objekt mit act() Methode
        
    Returns:
        Strategy-Funktion kompatibel mit Arena dispatch_strategy()
    """
    # Ermittle Input-Dimension des Modells
    try:
        input_dim = int(getattr(model.trainer.network, 'input_dim', 64))  # type: ignore[attr-defined]
    except Exception:
        input_dim = 64

    def strategy(player: Player, pot: int, to_call: int, community_cards, round_name: str, spr: float) -> Tuple[Action, int]:
        sim = strategy._sim  # type: ignore[attr-defined]
        num_players = getattr(sim, 'last_num_players', 2)
        base_feats = build_runtime_features(sim, player, pot, to_call, community_cards, round_name, spr, num_players)
        # Auswahl numerischer Features für DeepCFR-Input
        keys = [
            'hand_strength','hand_rank','is_pair','is_suited','is_connected','high_card_value','low_card_value',
            'gap_size','flush_draw','straight_draw','overcards','to_call','pot_after','pot_odds','stack_to_pot_ratio','num_players'
        ]
        vec = np.array([float(base_feats.get(k, 0.0)) for k in keys], dtype=np.float32)
        if vec.shape[0] < input_dim:
            pad = np.zeros((input_dim - vec.shape[0],), dtype=np.float32)
            feats = np.concatenate([vec, pad], axis=0)
        else:
            feats = vec[:input_dim]
        # Action-Auswahl durch Modell
        try:
            idx = int(model.act(feats))
        except Exception:
            probs = getattr(model, 'strategy_probs', lambda x: np.ones(3)/3)(feats)
            idx = int(np.argmax(probs))
        action_str = {0: 'fold', 1: 'call', 2: 'raise'}.get(idx, 'fold')
        return _normalize_action(action_str, to_call, pot, player)

    return strategy


def _normalize_action(action: str, to_call: int, pot: int, player: Player) -> Tuple[Action, int]:
    """Konvertiert String-Action zu Simulator-Action unter Berücksichtigung der Tischsituation."""
    a = action.strip().lower()
    if a == 'raise':
        amt = max(1, to_call * 2) if to_call > 0 else max(1, pot // 2)
        return Action.RAISE, min(amt, player.chips)
    if a == 'call':
        if to_call == 0:
            return Action.CHECK, 0
        return Action.CALL, min(to_call, player.chips)
    if a == 'check':
        if to_call == 0:
            return Action.CHECK, 0
        # Check nicht möglich bei offener Bet - folden
        return Action.FOLD, 0
    # Standard-Fallback
    return Action.FOLD, 0


def make_builtin_strategy(sim: PokerSimulator, name: str) -> Callable:
    """Erstellt eingebaute Strategy-Funktion aus PokerSimulator."""
    fn = sim.define_strategy(name)
    return fn


def main():
    """Hauptfunktion der Arena mit erweiterten Batch-Test-Modi und statistischen Analysen.
    
    Unterstützt drei Modi:
    1. Seed-Analysis: --seed_analysis für automatische 4-Seed-Stabilitätsanalyse
    2. Multi-Seed: --multi_seed für benutzerdefinierte Seed-Listen  
    3. Standard: Einzelner Seed-basierter Head-to-Head-Test
    
    Seed-Analysis-Modus:
    - Führt Tests mit festen Seeds [42, 123, 456, 789] durch
    - Berechnet Winrate-Statistiken (Durchschnitt, Min/Max, Standardabweichung)
    - Erkennt Seed-Instabilität (>10% Standardabweichung = HOCH)
    - Markiert einzelne Seeds als Stabil/Abweichung (>5% vom Durchschnitt)
    
    Multi-Seed-Modus:
    - Parallele Ausführung mit benutzerdefinierten Seeds
    - Progress-Tracking und Fehlerbehandlung  
    - Batch-Zusammenfassung der erfolgreichen Läufe
    
    Standard-Modus:
    - Einzelner reproduzierbarer Test mit festem Seed
    - Vollständige Feature-Integration und Modell-Dispatch
    - JSON-Export der Ergebnisse in experiments/metrics/
    """
    parser = argparse.ArgumentParser(description="Head-to-Head Arena für Poker-Policies")
    parser.add_argument('--p1', type=str, default='random', help="Spieler 1 Policy (random|tight|aggressive|model:xgb|model:logreg|model:cfr|model:deepcfr)")
    parser.add_argument('--p2', type=str, default='aggressive', help="Spieler 2 Policy (random|tight|aggressive|model:xgb|model:logreg|model:cfr|model:deepcfr)")
    parser.add_argument('--hands', type=int, default=200, help="Anzahl Hände")
    parser.add_argument('--players', type=int, default=2, help="Anzahl Spieler (nur Heads-Up robust getestet)")
    parser.add_argument('--xgb_path', type=str, default=None, help="Optionaler Pfad zu einem XGBoost-Modell (.pkl)")
    parser.add_argument('--logreg_path', type=str, default=None, help="Optionaler Pfad zu einem LogReg-Modell (.pkl)")
    parser.add_argument('--cfr_path', type=str, default=None, help="Optionaler Pfad zu einem CFR-Modell (.pkl) (für beide Spieler, falls keine spezifischen Pfade angegeben)")
    parser.add_argument('--cfr_path_p1', type=str, default=None, help="Optionaler spezifischer CFR-Pfad nur für Spieler 1")
    parser.add_argument('--cfr_path_p2', type=str, default=None, help="Optionaler spezifischer CFR-Pfad nur für Spieler 2")
    parser.add_argument('--deepcfr_base', type=str, default=None, help="Basis-Pfad zu DeepCFR-Modell (ohne _adv/_strat Suffix)")
    parser.add_argument('--seed', type=int, default=42, help="Zufalls-Seed für reproduzierbare Läufe")
    parser.add_argument('--tag', type=str, default=None, help="Optionales Run-Tag für Aggregation/Filter")
    parser.add_argument('--quiet', action='store_true', help='Unterdrückt laute Feature-Sync/Predictions-Ausgaben')
    # Erweiterte Arena-Funktionen für Batch-Tests
    parser.add_argument('--multi_seed', type=str, default=None, help="Mehrere Seeds als Komma-getrennte Liste (z.B. '42,123,456')")
    parser.add_argument('--batch_test', action='store_true', help="Aktiviert erweiterten Batch-Testmodus mit statistischen Analysen")
    parser.add_argument('--seed_analysis', action='store_true', help="Führt Seed-Abhängigkeits-Analyse durch (automatisch mit Seeds 42,123,456,789)")
    args = parser.parse_args()

    setup_logging()
    
    # Erweiterte Batch-Test-Modi
    if args.seed_analysis:
        # Automatische Seed-Abhängigkeits-Analyse
        logger.info("AUTOMATISCHE SEED-ABHÄNGIGKEITS-ANALYSE")
        logger.info(f"Teste {args.p1} vs {args.p2} mit Seeds [42, 123, 456, 789]")
        logger.info(f"Hände pro Seed: {args.hands}")
        logger.info("="*60)
        
        results = []
        for seed in [42, 123, 456, 789]:
            logger.info(f"SEED {seed}:")
            import subprocess
            import sys
            cmd = [
                sys.executable, 
                'scripts/arena.py', 
                '--p1', args.p1, 
                '--p2', args.p2, 
                '--hands', str(args.hands),
                '--seed', str(seed),
                '--quiet' if args.quiet else '',
                '--tag', f'seed_analysis_{seed}'
            ]
            if args.cfr_path_p1:
                cmd.extend(['--cfr_path_p1', args.cfr_path_p1])
            if args.cfr_path_p2:
                cmd.extend(['--cfr_path_p2', args.cfr_path_p2])
            if args.cfr_path:
                cmd.extend(['--cfr_path', args.cfr_path])
            if args.xgb_path:
                cmd.extend(['--xgb_path', args.xgb_path])
            if args.logreg_path:
                cmd.extend(['--logreg_path', args.logreg_path])
            if args.deepcfr_base:
                cmd.extend(['--deepcfr_base', args.deepcfr_base])
            
            # Filter out empty strings
            cmd = [c for c in cmd if c]
            
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_DIR)
                output_lines = result.stdout.split('\n')
                # Parse Winraten aus Output
                for line in output_lines:
                    if "Winrate=" in line and args.p1 in line:
                        winrate_p1 = float(line.split('Winrate=')[1].split(',')[0])
                        results.append((seed, winrate_p1))
                        logger.info(f"   {args.p1}: {winrate_p1:.1%} Winrate")
                        break
            except Exception as e:
                logger.error(f"   Fehler bei Seed {seed}: {e}")
                
        # Zusammenfassung der Seed-Analyse
        logger.info("SEED-ABHÄNGIGKEITS-ZUSAMMENFASSUNG:")
        logger.info("="*60)
        if len(results) >= 2:
            winrates = [r[1] for r in results]
            avg_wr = sum(winrates) / len(winrates)
            min_wr = min(winrates)
            max_wr = max(winrates)
            std_wr = (sum((w - avg_wr)**2 for w in winrates) / len(winrates))**0.5
            
            logger.info(f"{args.p1} vs {args.p2}:")
            logger.info(f"   Durchschnittliche Winrate: {avg_wr:.1%}")
            logger.info(f"   Min/Max Bereich: {min_wr:.1%} - {max_wr:.1%}")
            logger.info(f"   Standardabweichung: {std_wr:.1%}")
            instability_status = "HOCH" if std_wr > 0.1 else "NIEDRIG"
            logger.info(f"   Seed-Instabilität: {instability_status}")
            
            for seed, winrate in results:
                deviation = abs(winrate - avg_wr)
                stability_status = "Abweichung" if deviation > 0.05 else "Stabil"
                logger.info(f"   Seed {seed}: {winrate:.1%} ({stability_status})")
        else:
            logger.warning("Nicht genug Daten für Analyse")
            
        return 0
    
    if args.multi_seed:
        # Multi-Seed Batch-Modus
        seeds = [int(s.strip()) for s in args.multi_seed.split(',')]
        logger.info(f"MULTI-SEED BATCH-TEST mit Seeds: {seeds}")
        logger.info(f"Match-up: {args.p1} vs {args.p2}")
        logger.info(f"Hände pro Seed: {args.hands}")
        logger.info("="*60)
        
        batch_results = []
        for i, seed in enumerate(seeds, 1):
            logger.info(f"[{i}/{len(seeds)}] SEED {seed}:")
            # Rekursiver Aufruf ohne multi_seed
            import subprocess
            import sys
            cmd = [sys.executable, 'scripts/arena.py', '--p1', args.p1, '--p2', args.p2, 
                   '--hands', str(args.hands), '--seed', str(seed)]
            if args.quiet:
                cmd.append('--quiet')
            if args.tag:
                cmd.extend(['--tag', f"{args.tag}_seed_{seed}"])
                
            # Weitere Parameter weitergeben
            if args.cfr_path_p1:
                cmd.extend(['--cfr_path_p1', args.cfr_path_p1])
            if args.cfr_path_p2:
                cmd.extend(['--cfr_path_p2', args.cfr_path_p2])
            if args.cfr_path:
                cmd.extend(['--cfr_path', args.cfr_path])
            if args.xgb_path:
                cmd.extend(['--xgb_path', args.xgb_path])
            if args.logreg_path:
                cmd.extend(['--logreg_path', args.logreg_path])
            if args.deepcfr_base:
                cmd.extend(['--deepcfr_base', args.deepcfr_base])
                
            try:
                result = subprocess.run(cmd, cwd=PROJECT_DIR)
                if result.returncode == 0:
                    batch_results.append(seed)
                    logger.info(f"   Seed {seed} abgeschlossen")
                else:
                    logger.error(f"   Seed {seed} fehlgeschlagen")
            except Exception as e:
                logger.error(f"   Fehler bei Seed {seed}: {e}")
                
        logger.info(f"BATCH-TEST ABGESCHLOSSEN: {len(batch_results)}/{len(seeds)} Seeds erfolgreich")
        return 0
    
    # Normale Einzeltest-Ausführung
    # Feste Seeds
    try:
        import random as _rnd
        import numpy as _np
        _rnd.seed(args.seed)
        _np.random.seed(args.seed)
    except Exception:
        pass
    sim = PokerSimulator()
    try:
        sim.set_random_seed(args.seed)
    except Exception:
        pass

    # Modelle ggf. laden
    want_xgb = ('model:xgb' in (args.p1, args.p2))
    want_lr = ('model:logreg' in (args.p1, args.p2))
    want_cfr = ('model:cfr' in (args.p1, args.p2))
    want_dcfr = ('model:deepcfr' in (args.p1, args.p2))
    xgb_model = load_xgb_model(args.xgb_path) if want_xgb else None
    lr_model = load_logreg_model(args.logreg_path) if want_lr else None
    # CFR-Modelle werden nun spielerspezifisch beim Strategiebau geladen (unterstützt unterschiedliche CFR-Varianten im direkten Duell)
    cfr_avg = None  # Legacy-Kompatibilität; nicht mehr global genutzt
    dcfr_model = load_deepcfr(args.deepcfr_base) if want_dcfr else None

    # Strategy-Funktionen nach Spieler-ID dispatchen
    strategy_map: Dict[int, Callable] = {}
    for pid, spec in enumerate([args.p1, args.p2]):
        if spec == 'model:xgb':
            if not xgb_model:
                logger.error("XGBoost-Modell nicht verfügbar – breche ab.")
                return 1
            fn = make_xgb_strategy(xgb_model, quiet=args.quiet)
        elif spec == 'model:logreg':
            if not lr_model:
                logger.error("LogReg-Modell nicht verfügbar – breche ab.")
                return 1
            fn = make_logreg_strategy(lr_model, quiet=args.quiet)
        elif spec == 'model:cfr':
            # Wähle spielerspezifischen Pfad (p1 priorisiert cfr_path_p1, p2 priorisiert cfr_path_p2, sonst globaler cfr_path)
            if pid == 0:
                sel_path = args.cfr_path_p1 or args.cfr_path
            else:
                sel_path = args.cfr_path_p2 or args.cfr_path
            avg_local = load_cfr_avg_strategy(sel_path)
            if not avg_local:
                logger.error(f"CFR-Modell für Spieler {pid} nicht ladbar (Pfad: {sel_path}) – breche ab.")
                return 1
            fn = make_cfr_strategy(avg_local)
        elif spec == 'model:deepcfr':
            if not dcfr_model:
                logger.error("DeepCFR-Modell nicht verfügbar – breche ab.")
                return 1
            fn = make_deepcfr_strategy(dcfr_model)
        else:
            fn = make_builtin_strategy(sim, spec)
        # Referenz auf Simulator/Spieler anhängen, falls Funktion Attribute zulässt
        try:
            setattr(fn, '_sim', sim)
        except Exception:
            pass
        try:
            setattr(fn, '_players', None)  # wird später gesetzt
        except Exception:
            pass
        strategy_map[pid] = fn

    # Dispatch-Strategie, die pro Spieler die passende Sub-Strategie nutzt
    def dispatch_strategy(player: Player, pot: int, to_call: int, community_cards, round_name: str, spr: float):
        # speichere zuletzt gesehene Spielerzahl, um Features zu füllen
        active = [p for p in current_players if p.chips > 0]
        sim.last_num_players = len(active) if active else len(current_players)  # type: ignore[attr-defined]
        fn = strategy_map.get(player.id, make_builtin_strategy(sim, 'random'))
        # aktualisiere Referenzen (für Featurebau/CFR)
        try:
            setattr(fn, '_sim', sim)
        except Exception:
            pass
        try:
            setattr(fn, '_players', current_players)
        except Exception:
            pass
        return fn(player, pot, to_call, community_cards, round_name, spr)

    # Strategy registrieren und ausführen
    sim.strategies['arena'] = dispatch_strategy

    # Initiale Spieler erzeugen
    current_players: List[Player] = [Player(id=i, chips=sim.start_chips, hole_cards=[]) for i in range(args.players)]

    # Ergebnisse
    chips_delta = {i: 0 for i in range(args.players)}
    wins = {i: 0 for i in range(args.players)}
    total_pot = 0
    # Tracke kumulative Investments je Spieler, um pro-Hand-Deltas zu berechnen
    prev_invested: Dict[int, int] = {i: 0 for i in range(args.players)}

    for hand in range(args.hands):
        # Entferne busto-Spieler nicht (Heads-Up), stattdessen per-Hand Reset wie in Trainingspipeline
        for p in current_players:
            if p.chips <= 0:
                p.chips = sim.start_chips
            # WICHTIG: Status je Hand zurücksetzen, sonst bleiben Folds/Investments über Hände erhalten
            p.hole_cards = []
            p.current_bet = 0
            p.total_invested = 0
            p.is_all_in = False
            p.is_active = True if p.chips > 0 else False
            
        # Dealer-Position normal rotieren (das ist korrekt)
        dealer_idx = hand % len(current_players)
        
        # Hand simulieren mit korrekter Strategiezuordnung
        result = sim.simulate_hand(num_players=len(current_players), strategy_profile='arena', dealer_index=dealer_idx, players=current_players)
        
        if not result:
            logger.warning(f"Hand {hand} ohne Ergebnis – überspringe")
            continue
        # Gewinne und Pot-Berechnung
        hand_pot = 0
        try:
            for pinfo in result.get('players', []):
                pid = int(pinfo.get('id', 0))
                inv = int(pinfo.get('total_invested', 0))
                delta_inv = max(0, inv - prev_invested.get(pid, 0))
                hand_pot += delta_inv
                prev_invested[pid] = inv
        except Exception:
            hand_pot = 0
        total_pot += int(hand_pot)
        
        # Winner-Tracking für Heads-Up-Spiele
        winners = result.get('winners', []) or []
        
        if len(winners) == 1:
            # Eindeutiger Gewinner
            wins[int(winners[0])] += 1
        elif len(winners) > 1:
            # Split-Pot: Jeder Gewinner bekommt anteiligen Sieg
            for w in winners:
                wins[int(w)] += 1.0 / len(winners)
        else:
            # Kein Gewinner gefunden - bestimme anhand Chip-Delta
            max_delta = float('-inf')
            winner_id = 0
            for pinfo in result.get('players', []):
                pid = int(pinfo['id'])
                final_chips = float(pinfo.get('final_chips', sim.start_chips))
                delta = final_chips - float(sim.start_chips)
                if delta > max_delta:
                    max_delta = delta
                    winner_id = pid
            wins[winner_id] += 1
            
        # Chip-Delta-Tracking
        for pinfo in result.get('players', []):
            pid = int(pinfo['id'])
            # Verwende die finale Chipanzahl aus dem Result
            final_chips = float(pinfo.get('final_chips', sim.start_chips))
            delta = final_chips - float(sim.start_chips)
            chips_delta[pid] += delta
            
        # Spieler-Chips für nächste Hand zurücksetzen auf Startstack
        for p in current_players:
            p.chips = sim.start_chips

    # Zusammenfassung
    print("\n=== Arena Ergebnis ===")
    print(f"Hände: {args.hands}")
    total_wins = sum(wins.values())
    print(f"Debug: Gesamte Siege gezählt: {total_wins:.1f}")
    for pid in range(args.players):
        name = args.p1 if pid == 0 else args.p2
        avg_delta = chips_delta[pid] / max(1, args.hands)
        wr = wins[pid] / max(1, args.hands)
        print(f"Spieler {pid} ({name}): Winrate={wr:.3f}, ØChip-Delta/Hand={avg_delta:.2f}")
    print(f"Ø Pot/Hand: {total_pot / max(1, args.hands):.2f}")

    # Ergebnis-Logging
    try:
        import json
        from datetime import datetime as _dt
        metrics_dir = os.path.join(PROJECT_DIR, 'experiments', 'metrics')
        os.makedirs(metrics_dir, exist_ok=True)
        ts = _dt.now().strftime('%Y%m%d_%H%M%S')
        out = {
            'timestamp': ts,
            'seed': int(args.seed),
            'hands': int(args.hands),
            'players': int(args.players),
            'p1': args.p1,
            'p2': args.p2,
            'run_group': args.tag,
            'winrate_p1': wins.get(0, 0) / max(1, args.hands),
            'winrate_p2': wins.get(1, 0) / max(1, args.hands),
            'avg_chip_delta_p1': chips_delta.get(0, 0.0) / max(1, args.hands),
            'avg_chip_delta_p2': chips_delta.get(1, 0.0) / max(1, args.hands),
            'avg_pot_per_hand': total_pot / max(1, args.hands),
        }
        out_path = os.path.join(metrics_dir, f"arena_results_{ts}.json")
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2)
        logger.info(f"Arena-Resultate gespeichert: {out_path}")
    except Exception as e:
        logger.warning(f"Konnte Arena-Resultate nicht speichern: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
