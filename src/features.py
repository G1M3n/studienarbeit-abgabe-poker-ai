"""
Feature-Generierung und -Transformation für Pokerdaten.

Dieses Modul enthält Funktionen zur Erstellung von Merkmalen (Features) aus Poker-Spielabläufen,
einschließlich Kartenkodierung, Positionskodierung, Aktionsmerkmale, Handstärkeberechnung
und weiteren pokerrelevanten Transformationen für maschinelles Lernen.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, List, Optional, Union
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
import itertools

# Logger konfigurieren
logger = logging.getLogger(__name__)


def encode_cards(data: pd.DataFrame) -> pd.DataFrame:
    """
    Kodiert die Kartendarstellung jeder Pokerhand in numerische Merkmale.
    
    Diese Funktion wandelt Kartendarstellungen (z.B. "AH" für Ass Herz) in 
    numerische Features um, darunter Rank, Suit, und abgeleitete Features wie
    "is_ace", "is_hearts" usw.
    
    Args:
        data: DataFrame mit Pokerdaten, die Kartenspalten enthalten
        
    Returns:
        DataFrame mit zusätzlichen numerischen Kartenmerkmalen
    """
    logger.info("Encoding card features...")
    
    # Wir sammeln alle neuen Features in einem Dictionary, um DataFrame-Fragmentierung zu vermeiden
    new_features = {}
    
    # Define card encoding functions
    def parse_card(card_str: str) -> Tuple[int, int]:
        """Parse card string to rank and suit values"""
        if pd.isna(card_str) or not isinstance(card_str, str) or card_str == '' or len(card_str) < 2:
            return 0, 0  # No card
        
        # Extract rank and suit
        rank_str = card_str[:-1]
        suit_str = card_str[-1]
        
        # Convert rank to numeric
        if rank_str.isdigit():
            rank = int(rank_str)
        else:
            rank_map = {'J': 11, 'Q': 12, 'K': 13, 'A': 14}
            rank = rank_map.get(rank_str, 0)
        
        # Convert suit to numeric
        suit_map = {'H': 1, 'D': 2, 'C': 3, 'S': 4}
        suit = suit_map.get(suit_str, 0)
        
        return rank, suit
    
    # Find all card columns
    card_columns = [col for col in data.columns if 'card' in col.lower() or col in ['flop_1', 'flop_2', 'flop_3', 'turn', 'river']]
    
    # Encode each card column
    for col in card_columns:
        if col in data.columns:
            # Parse cards into rank and suit
            card_data = data[col].apply(parse_card)
            
            # Extract rank and suit values (vektorisiert)
            ranks = np.array([x[0] for x in card_data])
            suits = np.array([x[1] for x in card_data])
            
            # Create separate columns for rank and suit
            new_features[f'{col}_rank'] = ranks
            new_features[f'{col}_suit'] = suits
            
            # Create binary features for high cards (vektorisiert)
            new_features[f'{col}_is_ace'] = (ranks == 14).astype(int)
            new_features[f'{col}_is_king'] = (ranks == 13).astype(int)
            new_features[f'{col}_is_queen'] = (ranks == 12).astype(int)
            new_features[f'{col}_is_jack'] = (ranks == 11).astype(int)
            new_features[f'{col}_is_ten'] = (ranks == 10).astype(int)
            
            # Create suit binary features (vektorisiert)
            for suit_name, suit_val in [('hearts', 1), ('diamonds', 2), ('clubs', 3), ('spades', 4)]:
                new_features[f'{col}_is_{suit_name}'] = (suits == suit_val).astype(int)
    
    # Calculate hole card combinations
    if 'hole_card_1' in data.columns and 'hole_card_2' in data.columns:
        hole_card_1_rank = new_features.get('hole_card_1_rank')
        hole_card_2_rank = new_features.get('hole_card_2_rank')
        hole_card_1_suit = new_features.get('hole_card_1_suit')
        hole_card_2_suit = new_features.get('hole_card_2_suit')
        
        if hole_card_1_rank is not None and hole_card_2_rank is not None:
            # Pocket pair indicator
            new_features['has_pocket_pair'] = (hole_card_1_rank == hole_card_2_rank).astype(int)
            
            # Suited hole cards
            if hole_card_1_suit is not None and hole_card_2_suit is not None:
                new_features['hole_cards_suited'] = (hole_card_1_suit == hole_card_2_suit).astype(int)
            
            # Connected cards (within 4 ranks)
            rank_diff = np.abs(hole_card_1_rank - hole_card_2_rank)
            new_features['hole_cards_connected'] = (rank_diff <= 4).astype(int)
            
            # High card value
            new_features['hole_cards_high'] = np.maximum(hole_card_1_rank, hole_card_2_rank)
            
            # Low card value
            new_features['hole_cards_low'] = np.minimum(hole_card_1_rank, hole_card_2_rank)
            
            # Gap size
            new_features['hole_cards_gap'] = rank_diff - 1
            
            # Broadway cards (T, J, Q, K, A)
            new_features['hole_cards_broadway'] = (
                (hole_card_1_rank >= 10) & (hole_card_2_rank >= 10)
            ).astype(int)
    
    # Calculate community card features
    community_columns = ['flop_1', 'flop_2', 'flop_3', 'turn', 'river']
    available_community = []
    
    # Prüfe ob Round-Information verfügbar ist
    is_preflop = False
    if 'round' in data.columns:
        is_preflop = (data['round'] == 'preflop').any()
    
    # Community Card Features nur für Post-Flop
    if not is_preflop:
        for col in community_columns:
            if f'{col}_rank' in new_features:
                available_community.append(col)
        
        if len(available_community) >= 3:  # At least flop available
            # Count suits on board (vektorisiert mit NumPy-Operationen)
            suits = {suit_val: np.zeros(len(data)) for _, suit_val in 
                    [('hearts', 1), ('diamonds', 2), ('clubs', 3), ('spades', 4)]}
            
            # Suit counts
            for col in available_community:
                if f'{col}_suit' in new_features:
                    col_suits = new_features[f'{col}_suit']
                    for suit_val in suits:
                        suits[suit_val] += (col_suits == suit_val).astype(int)
            
            # Add suit count features
            for suit_name, suit_val in [('hearts', 1), ('diamonds', 2), ('clubs', 3), ('spades', 4)]:
                new_features[f'board_{suit_name}_count'] = suits[suit_val]
            
            # Count ranks on board (vektorisiert)
            ranks = {r: np.zeros(len(data)) for r in range(2, 15)}
            
            # Rank counts
            for col in available_community:
                if f'{col}_rank' in new_features:
                    col_ranks = new_features[f'{col}_rank']
                    for rank in ranks:
                        ranks[rank] += (col_ranks == rank).astype(int)
            
            # Add rank count features
            for rank in range(2, 15):
                new_features[f'board_rank_{rank}_count'] = ranks[rank]
    else:
        # Im Preflop: Setze Board-Features auf 0
        for suit_name in ['hearts', 'diamonds', 'clubs', 'spades']:
            new_features[f'board_{suit_name}_count'] = np.zeros(len(data))
        for rank in range(2, 15):
            new_features[f'board_rank_{rank}_count'] = np.zeros(len(data))
    
    # Erstelle DataFrame aus neuen Features
    new_features_df = pd.DataFrame(new_features, index=data.index)
    
    # Zusammenführen der ursprünglichen Daten und der neuen Features
    encoded_data = pd.concat([data, new_features_df], axis=1)
    
    logger.info(f"Card encoding completed. Added {len(new_features)} new features")
    return encoded_data


def encode_positions(data: pd.DataFrame) -> pd.DataFrame:
    """
    Erstellt Positionsmerkmale für die Spielerposition im Tisch.
    
    Args:
        data: DataFrame mit Pokerdaten, die eine 'position'-Spalte enthalten
        
    Returns:
        DataFrame mit zusätzlichen positionsbezogenen Merkmalen
    """
    logger.info("Encoding position features...")
    
    # Wir sammeln alle neuen Features in einem Dictionary, um DataFrame-Fragmentierung zu vermeiden
    new_features = {}
    
    if 'position' in data.columns:
        # Create position strength mapping
        position_strength = {
            'small_blind': 1, 
            'big_blind': 2, 
            'under_the_gun': 3, 
            'middle_position': 4, 
            'button': 5, 
            'heads_up': 3
        }
        
        # Numeric position strength - vektorisiert
        position_array = data['position'].values
        strength_func = np.vectorize(lambda x: position_strength.get(x, 3))
        new_features['position_strength'] = strength_func(position_array)
        
        # One-hot encoding for positions - erst in separaten DataFrame
        position_dummies = pd.get_dummies(data['position'], prefix='pos')
        for col in position_dummies.columns:
            new_features[col] = position_dummies[col].values
        
        # Binary position features - vektorisiert
        new_features['is_blind'] = np.isin(position_array, ['small_blind', 'big_blind']).astype(int)
        new_features['is_early_position'] = np.isin(position_array, ['small_blind', 'big_blind', 'under_the_gun']).astype(int)
        new_features['is_late_position'] = np.isin(position_array, ['button']).astype(int)
        new_features['is_button'] = (position_array == 'button').astype(int)
        
        # Position relative to number of players
        if 'num_players' in data.columns:
            new_features['position_percentile'] = new_features['position_strength'] / 5.0  # Normalize to 0-1
    
    # Erstelle einen DataFrame aus den neuen Features
    new_features_df = pd.DataFrame(new_features, index=data.index)
    
    # Zusammenführen der ursprünglichen Daten mit den neuen Features
    encoded_data = pd.concat([data, new_features_df], axis=1)
    
    logger.info(f"Position encoding completed. Added {len(new_features)} new features")
    return encoded_data


def create_action_features(data: pd.DataFrame, exclude_target: str = None) -> pd.DataFrame:
    """
    Wandelt Aktionen und Spielverläufe in Merkmale um.
    
    Args:
        data: DataFrame mit Pokerdaten, die Aktions- und Rundeninformationen enthalten
        exclude_target: Optional. Name der Spalte, die als Target verwendet wird und nicht in Features umgewandelt werden sollte
        
    Returns:
        DataFrame mit zusätzlichen aktionsbezogenen Merkmalen
    """
    logger.info("Creating action features...")
    
    # Wir sammeln alle neuen Features in einem Dictionary, um DataFrame-Fragmentierung zu vermeiden
    new_features = {}
    
    # KRITISCHER FIX: Verhindere Datenleckage bei Action-Features
    # Action-Features dürfen NIEMALS erstellt werden, wenn 'action' das Ziel ist
    should_create_action_features = (
        'action' in data.columns and 
        exclude_target is not None and 
        exclude_target != 'action'
    )
    
    # Action type encoding nur, wenn action explizit NICHT das Vorhersageziel ist
    if should_create_action_features:
        logger.info("Creating action indicator features...")
        # Binary action indicators
        action_array = data['action'].values
        new_features['is_fold'] = (action_array == 'fold').astype(int)
        new_features['is_call'] = (action_array == 'call').astype(int)
        new_features['is_raise'] = (action_array == 'raise').astype(int)
        new_features['is_check'] = (action_array == 'check').astype(int)
        new_features['is_all_in'] = (action_array == 'all_in').astype(int)
        
        # Action aggressiveness - verwenden von numpy.vectorize für bessere Performance
        action_to_aggr = {'fold': 0, 'check': 1, 'call': 2, 'raise': 3, 'all_in': 4, 'win': 0}
        aggr_func = np.vectorize(lambda x: action_to_aggr.get(x, 0))
        new_features['action_aggressiveness'] = aggr_func(action_array)
        
        # Aggressive vs passive actions
        new_features['is_aggressive'] = np.isin(action_array, ['raise', 'all_in']).astype(int)
        new_features['is_passive'] = np.isin(action_array, ['check', 'call', 'fold']).astype(int)
        
        # Numerische Aktionsdarstellung
        action_to_num = {'fold': 0, 'check': 1, 'call': 2, 'raise': 3, 'all_in': 4, 'win': 5}
        num_func = np.vectorize(lambda x: action_to_num.get(x, 0))
        new_features['action_numeric'] = num_func(action_array)
        
        # One-hot encoding for actions - optimieren, indem wir zuerst eine neue DataFrame erstellen
        action_dummies = pd.get_dummies(data['action'], prefix='action')
        for col in action_dummies.columns:
            new_features[col] = action_dummies[col].values
    else:
        logger.info("Skipping action indicator features to prevent leakage")
    
    # Betting round features
    if 'round' in data.columns:
        # Round encoding
        round_mapping = {'preflop': 1, 'flop': 2, 'turn': 3, 'river': 4, 'showdown': 5}
        round_array = data['round'].values
        round_to_num = np.vectorize(lambda x: round_mapping.get(x, 0))
        new_features['round_numeric'] = round_to_num(round_array)
        
        # Binary round indicators
        new_features['is_preflop'] = (round_array == 'preflop').astype(int)
        new_features['is_flop'] = (round_array == 'flop').astype(int)
        new_features['is_turn'] = (round_array == 'turn').astype(int)
        new_features['is_river'] = (round_array == 'river').astype(int)
        new_features['is_postflop'] = np.isin(round_array, ['flop', 'turn', 'river']).astype(int)
    
    # Pot and betting features - NUR wenn nicht 'action' das Target ist
    # Da die Einsatzhöhe und Pot-Ratio direkt von der Aktion abhängen
    if exclude_target != 'action' and 'amount' in data.columns and 'pot_after' in data.columns:
        # Bet sizing relative to pot
        pot_before = data['pot_before'].values
        amount = data['amount'].values
        
        # Bet sizing relative to pot - vektorisiert
        bet_to_pot = np.zeros_like(pot_before, dtype=float)
        mask = pot_before > 0
        bet_to_pot[mask] = amount[mask] / pot_before[mask]
        new_features['bet_to_pot_ratio'] = bet_to_pot
        
        # Large bet indicator
        new_features['is_large_bet'] = (bet_to_pot > 0.75).astype(int)
        
        # Small bet indicator  
        new_features['is_small_bet'] = ((bet_to_pot > 0) & (bet_to_pot <= 0.33)).astype(int)
    elif exclude_target == 'action':
        logger.info("Skipping bet sizing features to prevent leakage")
    
    # Stack features (diese sind in Ordnung, da sie nicht von der Aktion direkt abhängen)
    if 'stack_to_pot_ratio' in data.columns:
        # Stack size categories
        stack_to_pot = data['stack_to_pot_ratio'].values
        new_features['is_short_stack'] = (stack_to_pot < 5).astype(int)
        new_features['is_medium_stack'] = ((stack_to_pot >= 5) & (stack_to_pot < 20)).astype(int)
        new_features['is_deep_stack'] = (stack_to_pot >= 20).astype(int)
    
    # Game-level aggregations nur wenn nicht Aktion vorhergesagt werden soll
    # Da diese Aggregationen direkte Datenleckage verursachen könnten
    if exclude_target != 'action' and 'game_id' in data.columns and 'player_id' in data.columns:
        logger.info("Creating player action aggregations...")
        
        # Player activity in game
        if should_create_action_features:
            # Hier verwenden wir das neue_features-Dictionary, falls es bereits Werte enthält
            features_df = pd.DataFrame(index=data.index)
            
            # Wenn die Aktionsfeatures bereits erstellt wurden, kopieren wir sie in den DataFrame
            if 'is_raise' in new_features:
                features_df['is_raise'] = new_features['is_raise']
                features_df['is_call'] = new_features['is_call']
                features_df['is_fold'] = new_features['is_fold']
            else:
                # Andernfalls aus den ursprünglichen Daten erstellen
                action_array = data['action'].values
                features_df['is_raise'] = (action_array == 'raise').astype(int)
                features_df['is_call'] = (action_array == 'call').astype(int)
                features_df['is_fold'] = (action_array == 'fold').astype(int)
            
            features_df['amount'] = data['amount']
            features_df['game_id'] = data['game_id']
            features_df['player_id'] = data['player_id']
            
            player_actions = features_df.groupby(['game_id', 'player_id']).agg({
                'is_raise': 'sum',
                'is_call': 'sum', 
                'is_fold': 'sum',
                'amount': 'sum'
            }).rename(columns={
                'is_raise': 'total_raises',
                'is_call': 'total_calls',
                'is_fold': 'total_folds',
                'amount': 'total_invested'
            })
            
            # Merge the aggregated features back
            merged_df = pd.merge(
                data[['game_id', 'player_id']], 
                player_actions, 
                left_on=['game_id', 'player_id'], 
                right_index=True,
                how='left'
            )
            
            # Füge die aggregierten Features zum Dictionary hinzu
            new_features['total_raises'] = merged_df['total_raises'].values
            new_features['total_calls'] = merged_df['total_calls'].values
            new_features['total_folds'] = merged_df['total_folds'].values
            new_features['total_invested_game_total'] = merged_df['total_invested'].values
    elif exclude_target == 'action':
        logger.info("Skipping player action aggregations to prevent leakage")
    
    # Erstelle einen DataFrame aus den neuen Features
    new_features_df = pd.DataFrame(new_features, index=data.index)
    
    # Zusammenführen der ursprünglichen Daten mit den neuen Features
    encoded_data = pd.concat([data, new_features_df], axis=1)
    
    logger.info(f"Action features completed. Added {len(new_features)} new features")
    return encoded_data


def compute_hand_strength(data: pd.DataFrame) -> pd.DataFrame:
    """
    Berechnet erweiterte Handstärke-Merkmale basierend auf Karten.
    
    Args:
        data: DataFrame mit Pokerdaten, die Karten enthalten
        
    Returns:
        DataFrame mit zusätzlichen Handstärkemerkmalen
    """
    logger.info("Computing hand strength features...")
    
    # Wir sammeln alle neuen Features in einem Dictionary, um DataFrame-Fragmentierung zu vermeiden
    new_features = {}
    
    # Use existing hand_strength if available, otherwise calculate
    if 'hand_strength' in data.columns:
        new_features['hand_strength'] = data['hand_strength'].values
    else:
        new_features['hand_strength'] = np.full(len(data), 0.5)  # Default neutral strength
    
    # Enhance with additional hand strength features
    if all(col in data.columns for col in ['hole_card_1', 'hole_card_2']):
        
        # Parse hole cards - vektorisiert
        def get_card_rank(card_str):
            if pd.isna(card_str) or card_str == '':
                return 0
            rank_str = card_str[:-1]
            if rank_str.isdigit():
                return int(rank_str)
            return {'J': 11, 'Q': 12, 'K': 13, 'A': 14}.get(rank_str, 0)
        
        def get_card_suit(card_str):
            if pd.isna(card_str) or card_str == '':
                return ''
            return card_str[-1]
        
        # Vektorisierte Versionen erstellen
        rank_func = np.vectorize(get_card_rank)
        suit_func = np.vectorize(get_card_suit)
        
        # Extract hole card info
        hole_card_1_array = data['hole_card_1'].values
        hole_card_2_array = data['hole_card_2'].values
        
        hole1_ranks = rank_func(hole_card_1_array)
        hole2_ranks = rank_func(hole_card_2_array)
        hole1_suits = suit_func(hole_card_1_array)
        hole2_suits = suit_func(hole_card_2_array)
        
        new_features['hole1_rank'] = hole1_ranks
        new_features['hole2_rank'] = hole2_ranks
        new_features['hole1_suit'] = hole1_suits
        new_features['hole2_suit'] = hole2_suits
        
        # Calculate hand strength components
        pocket_pair_mask = (hole1_ranks == hole2_ranks)
        new_features['pocket_pair_strength'] = np.zeros_like(hole1_ranks, dtype=float)
        new_features['pocket_pair_strength'][pocket_pair_mask] = hole1_ranks[pocket_pair_mask] / 14.0
        
        # High card strength
        new_features['high_card_strength'] = np.maximum(hole1_ranks, hole2_ranks) / 14.0
        
        # Suited bonus - vektorisiert
        suited_mask = (hole1_suits == hole2_suits)
        new_features['suited_bonus'] = suited_mask.astype(float) * 0.1
        
        # Connected bonus (straight potential)
        rank_diff = np.abs(hole1_ranks - hole2_ranks)
        connected_mask = (rank_diff <= 4) & (rank_diff > 0)
        new_features['connected_bonus'] = np.zeros_like(rank_diff, dtype=float)
        new_features['connected_bonus'][connected_mask] = (5 - rank_diff[connected_mask]) / 20.0
        
        # Combined pre-flop strength
        preflop_strength = (
            new_features['pocket_pair_strength'] + 
            new_features['high_card_strength'] + 
            new_features['suited_bonus'] + 
            new_features['connected_bonus']
        )
        new_features['preflop_strength'] = np.clip(preflop_strength, 0, 1)
    
    # Post-flop hand strength adjustments
    if any(col in data.columns for col in ['flop_1', 'turn', 'river']):
        # Use existing features if available
        draw_bonus = np.zeros(len(data))
        if 'flush_draw' in data.columns:
            draw_bonus += data['flush_draw'].values.astype(float) * 0.15
        if 'straight_draw' in data.columns:
            draw_bonus += data['straight_draw'].values.astype(float) * 0.15
        if 'overcards' in data.columns:
            draw_bonus += data['overcards'].values * 0.05
        
        # Adjust hand strength for draws
        if 'hand_strength' in data.columns:
            adjusted = np.clip(new_features['hand_strength'] + draw_bonus, 0, 1)
            new_features['adjusted_hand_strength'] = adjusted
        else:
            new_features['adjusted_hand_strength'] = new_features['hand_strength']
    else:
        new_features['adjusted_hand_strength'] = new_features['hand_strength']
    
    # Hand strength categories
    hand_strength_cat = pd.cut(
        new_features['adjusted_hand_strength'],
        bins=[0, 0.3, 0.6, 0.8, 1.0],
        labels=['weak', 'medium', 'strong', 'very_strong'],
        include_lowest=True
    )
    
    # Neue Spalte zum DataFrame hinzufügen
    new_features['hand_strength_category'] = hand_strength_cat
    
    # One-hot encode hand strength categories
    strength_dummies = pd.get_dummies(hand_strength_cat, prefix='strength')
    for col in strength_dummies.columns:
        new_features[col] = strength_dummies[col].values
    
    # Erstelle einen DataFrame aus den neuen Features
    new_features_df = pd.DataFrame(
        {k: v for k, v in new_features.items() if not isinstance(v, pd.Series)}, 
        index=data.index
    )
    
    # Zusammenführen der ursprünglichen Daten und der neuen Features
    encoded_data = pd.concat([data, new_features_df], axis=1)
    
    logger.info(f"Hand strength computation completed. Added {len(new_features)} new features")
    return encoded_data


def prepare_features(data: pd.DataFrame,
                     label_column: str = 'is_winner',
                     exclude_action_features: bool = False,
                     allowed_feature_names: Optional[List[str]] = None,
                     enforce_allowed: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Bereitet die Daten für das Modelltraining vor.
    
    Diese Funktion bereitet Feature-Daten für das Modelltraining vor,
    indem sie mehrere Transformationen anwendet und die Features in einer
    Matrix (X), die Labels in einem Vektor (y) und die Feature-Namen zurückgibt.
    
    Args:
        data: DataFrame mit rohen Pokerdaten
        label_column: Name der Zielspalte (Standard: 'is_winner')
        exclude_action_features: Ob aktionsbezogene Features ausgeschlossen werden sollen
        
    Returns:
        X: Feature-Matrix
        y: Label-Vektor
        feature_names: Liste der Feature-Namen
        
    Raises:
        ValueError: Wenn die Label-Spalte nicht in den Daten vorhanden ist
    """
    logger.info(f"Preparing features with {data.shape[1]} columns and {data.shape[0]} rows")
    logger.info(f"Label column: {label_column}")
    if allowed_feature_names is not None:
        logger.info(f"Allowed feature set (target enforcement={enforce_allowed}): {len(allowed_feature_names)} names übergeben")
    
    # Prüfen, ob Label-Spalte existiert
    if label_column not in data.columns:
        raise ValueError(f"Label column '{label_column}' not found in data")
    
    # Sicherstellen, dass wir mit einer Kopie arbeiten, um Datenverlust zu vermeiden
    featured_data = data.copy(deep=True)
    
    # ---------------------------
    # Pipeline für Feature-Engineering mit Early-Skip, um doppelte teure Berechnungen zu vermeiden
    # ---------------------------
    # Heuristiken für bereits vorhandene Feature-Gruppen
    card_feature_markers = ["hole_card_1_rank", "flop_1_rank", "river_rank"]
    has_card_encoding = any(m in featured_data.columns for m in card_feature_markers)
    if not has_card_encoding:
        logger.info("Step 1: Encoding card features (fresh run)...")
        featured_data = encode_cards(featured_data)
    else:
        logger.info("Step 1: Skip card encoding (already present)")

    position_markers = ["position_strength", "pos_small_blind"]
    has_position_encoding = any(m in featured_data.columns for m in position_markers)
    if not has_position_encoding:
        logger.info("Step 2: Encoding position features (fresh run)...")
        featured_data = encode_positions(featured_data)
    else:
        logger.info("Step 2: Skip position encoding (already present)")

    action_markers = ["is_fold", "is_raise", "action_aggressiveness"]
    has_action_encoding = any(m in featured_data.columns for m in action_markers)
    if not has_action_encoding:
        logger.info("Step 3: Creating action features (fresh run)...")
        # WICHTIG: exclude_action_features über label_column an create_action_features weitergeben,
        # damit bei Ziel 'action' keine abgeleiteten Aktionsfeatures erzeugt werden (Leckage vermeiden)
        featured_data = create_action_features(featured_data, exclude_target=label_column)
    else:
        logger.info("Step 3: Skip action features (already present)")

    hand_strength_markers = ["preflop_strength", "adjusted_hand_strength"]
    has_hand_strength = any(m in featured_data.columns for m in hand_strength_markers)
    if not has_hand_strength:
        logger.info("Step 4: Computing hand strength (fresh run)...")
        featured_data = compute_hand_strength(featured_data)
    else:
        logger.info("Step 4: Skip hand strength (already present)")
    
    # Prepare final feature matrix
    logger.info("Step 5: Preparing final feature matrix...")
    
    # Identify feature columns (exclude identifiers and labels)
    exclude_columns = {
        'game_id', 'action_id', 'player_id', 'hole_card_1', 'hole_card_2',
        'flop_1', 'flop_2', 'flop_3', 'turn', 'river', 'position', 'action', 
        'round', 'strategy', 'hand_strength_category', label_column, 'action_numeric'
    }
    
    # Ausschluss aller Feature-Spalten, die vom Label abgeleitet wurden oder damit korrelieren
    if exclude_action_features:
        # Direkt als Set definieren für effizientere Operationen
        action_related_columns = {
            'is_fold', 'is_call', 'is_raise', 'is_check', 'is_all_in', 
            'action_aggressiveness', 'is_aggressive', 'is_passive', 'action_numeric'
        }
        
        # Auch alle mit bestimmten Patterns in den Spalten
        for col in featured_data.columns:
            col_lower = col.lower()
            if (col.startswith('action_') or 
                'bet_to_pot' in col_lower or 
                'amount' in col_lower or 
                'total_raises' in col_lower or 
                'total_calls' in col_lower or 
                'total_folds' in col_lower or 
                'total_invested' in col_lower):
                action_related_columns.add(col)
        
        exclude_columns.update(action_related_columns)
        logger.info(f"Ausschluss von {len(action_related_columns)} action-bezogenen Spalten um Datenleckage zu vermeiden")
    
    # Get all numeric columns - Skalare Operation statt Liste-zu-Liste-Operation
    numeric_columns = featured_data.select_dtypes(include=[np.number]).columns
    feature_columns = [col for col in numeric_columns if col not in exclude_columns]
    
    logger.info(f"Selected {len(feature_columns)} feature columns (vor Enforcement)")
    logger.info(f"Feature columns: {feature_columns[:10]}{'...' if len(feature_columns) > 10 else ''}")

    # ------------------------------------------------------------
    # Feature-Set Enforcement (optional)
    # Falls allowed_feature_names gesetzt ist, wird die Feature-Matrix strikt
    # in dieser Reihenfolge aufgebaut. Fehlende Features werden mit 0 aufgefüllt.
    # Zusätzliche (nicht erlaubte) Features werden verworfen.
    # ------------------------------------------------------------
    enforcement_applied = False
    if allowed_feature_names is not None and enforce_allowed:
        enforcement_applied = True
        allowed_order = list(dict.fromkeys([str(f) for f in allowed_feature_names]))  # Ordnung + Duplikate raus
        present = set(feature_columns)
        missing = [f for f in allowed_order if f not in present]
        extras = [f for f in feature_columns if f not in allowed_order]
        if missing:
            logger.warning("%d erlaubte Features fehlen – füge Nullspalten hinzu: %s", len(missing), missing[:15])
        if extras:
            logger.info("Verwerfe %d nicht erlaubte Features: %s", len(extras), extras[:15])
        # Baue neuen DataFrame in erlaubter Reihenfolge
        enforced_cols = {}
        for fname in allowed_order:
            if fname in feature_columns:
                enforced_cols[fname] = featured_data[fname]
            else:
                enforced_cols[fname] = 0.0  # Platzhalter
        X_df = pd.DataFrame(enforced_cols, index=featured_data.index)
        feature_columns = allowed_order
        logger.info("Feature-Set Enforcement aktiv: finale Features=%d (missing padded=%d, dropped=%d)",
                    len(feature_columns), len(missing), len(extras))
    
    # Extract features and labels (direkt .values verwenden, um unnötige Kopien zu vermeiden)
    # Falls Enforcement X_df bereits gesetzt hat (oben) nicht überschreiben
    if not enforcement_applied:
        X_df = featured_data[feature_columns].copy()
    # Sicherheitsprüfung: Falls X_df Spalten enthält, die mehrfach vorkommen (sollte selten sein)
    if X_df.columns.duplicated().any():
        dup = int(X_df.columns.duplicated().sum())
        logger.warning("%d doppelte Spalten vor initialem Export – entferne Duplikate", dup)
        X_df = X_df.loc[:, ~X_df.columns.duplicated()]
        feature_columns = list(X_df.columns)
    X = X_df.values
    y = featured_data[label_column].values
    
    # Handle missing values in features
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # (c) Variance-/Konstanz-Check: Warnen und optional markieren
    try:
        zero_var_cols = []
        high_zero_share_cols = []
        n_rows = X.shape[0]
        if n_rows > 0:
            # 0-Varianz via std==0
            stds = X.std(axis=0)
            zero_var_mask = stds == 0
            zero_var_cols = [feature_columns[i] for i, z in enumerate(zero_var_mask) if z]
            # Hoher Null-Anteil (> 0.95)
            zero_counts = (X == 0).sum(axis=0)
            high_zero_share_cols = [feature_columns[i] for i in range(X.shape[1]) if zero_counts[i] / n_rows > 0.95]
        if zero_var_cols:
            logger.warning("%d Features mit 0-Varianz erkannt: %s", len(zero_var_cols), zero_var_cols[:15])
        if high_zero_share_cols:
            logger.warning("%d Features mit >95%% Null-Anteil erkannt: %s", len(high_zero_share_cols), high_zero_share_cols[:15])
    except Exception as _var_err:
        logger.debug(f"Variance check skipped due to error: {_var_err}")
    
    # Entferne etwaige doppelte Feature-Namen (behalte erstes Vorkommen)
    # Zweite Stage: Sicherheitsnetz falls Upstream doch zu viele Spalten erzeugt hat
    if X.shape[1] != len(feature_columns):
        logger.warning("Inkonsistenz X-Spalten (%d) vs feature_columns (%d) – setze feature_columns neu", X.shape[1], len(feature_columns))
        feature_columns = [str(c) for c in X_df.columns[: X.shape[1]]]
    # Final: Entduplizieren falls nötig
    if len(feature_columns) != len(set(feature_columns)):
        before = len(feature_columns)
        unique_map = []
        seen = set()
        for c in feature_columns:
            if c not in seen:
                unique_map.append(c)
                seen.add(c)
        X = X[:, : len(unique_map)]  # truncate falls nötig
        feature_columns = unique_map
        logger.warning("Entfernte %d doppelte Feature-Namen -> jetzt %d einzigartig", before - len(feature_columns), len(feature_columns))

    logger.info(f"Feature preparation completed.")
    logger.info(f"Feature matrix shape: {X.shape}")
    logger.info(f"Label vector shape: {y.shape}")
    logger.info(f"Feature names: {len(feature_columns)} features (unique)")

    return X, y, feature_columns


def prepare_features_with_sessions(df: pd.DataFrame,
                                   target_column: str,
                                   use_session_features: bool = True,
                                   allowed_feature_names: Optional[List[str]] = None,
                                   enforce_allowed: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Bereitet Features für das Modelltraining vor, mit optionaler Unterstützung für Sessions.
    
    Diese Funktion extrahiert Features aus dem DataFrame und bereitet sie für das Training vor.
    Wenn use_session_features=True, werden zusätzliche Features aus den Session-Informationen erstellt.
    
    Args:
        df: DataFrame mit Feature-Daten
        target_column: Name der Zielspalte (z.B. 'action')
        use_session_features: Ob Session-Features erstellt werden sollen
    
    Returns:
        Tuple aus Feature-DataFrame und Zielvariable-Series
    """
    # Prüfen, ob Session-Informationen vorhanden sind
    has_session_info = 'session_id' in df.columns
    
    # Erstelle eine Kopie des DataFrames - verwende copy(deep=True) für bessere Effizienz
    df_prep = df.copy(deep=True)
    
    if use_session_features and has_session_info:
        logger.info("Session-Features werden erstellt...")
        
        # One-Hot-Encoding für session_id - vorallokieren und dann zufügen statt concat
        session_ids = df_prep['session_id'].unique()
        n_sessions = len(session_ids)
        logger.info(f"Gefundene Sessions: {n_sessions}")
        
        # Erstelle Session-Features in einem Schritt, um DataFrame-Fragmentierung zu vermeiden
        session_features = {}
        
        # Durchschnittlicher Pot pro Session
        session_avg_pot = df.groupby('session_id')['pot_after'].mean().to_dict()
        df_prep['session_avg_pot'] = df_prep['session_id'].map(session_avg_pot)
        
        # Durchschnittliche Handstärke pro Session
        if 'hand_strength' in df.columns:
            session_avg_strength = df.groupby('session_id')['hand_strength'].mean().to_dict()
            df_prep['session_avg_strength'] = df_prep['session_id'].map(session_avg_strength)
        
        # One-Hot Encoding für Session IDs
        for idx, session_id in enumerate(session_ids):
            col_name = f'session_{idx}'
            df_prep[col_name] = (df_prep['session_id'] == session_id).astype(int)
        
        logger.info(f"Session-Features erstellt: {n_sessions + 2} neue Features")
    else:
        if not has_session_info:
            logger.info("Keine Session-Informationen gefunden. Fahre ohne Session-Features fort.")
    
    # Target extrahieren
    y = df_prep[target_column].copy()
    
    # Features auswählen, die keine Ziele und keine rohen Spiel-IDs sind
    features_to_drop = [target_column, 'game_id', 'action_id', 'session_name']
    X = df_prep.drop(columns=features_to_drop, errors='ignore')
    
    # Umgang mit kategorialen Features - alle auf einmal verarbeiten
    cat_features = X.select_dtypes(include=['object']).columns.tolist()
    if cat_features and len(cat_features) > 0:
        if 'session_id' in cat_features:
            cat_features.remove('session_id')  # Session ID bereits behandelt
        
        if cat_features:  # Nur wenn noch kategoriale Features vorhanden sind
            logger.info(f"Encoding {len(cat_features)} kategoriale Features")
            # Effizienter: alle kategorialen Features auf einmal in dummies umwandeln
            dummies = pd.get_dummies(X[cat_features])
            
            # Drop original columns and add dummies
            X = X.drop(columns=cat_features)
            X = pd.concat([X, dummies], axis=1)
    
    # Sitzungs-ID als numerisches Feature beibehalten, aber andere String-Spalten entfernen
    X = X.select_dtypes(exclude=['object'])
    
    # Optional Enforcement analog zu prepare_features (nur numerische Spalten bleiben ohnehin)
    if allowed_feature_names is not None and enforce_allowed:
        allowed_order = list(dict.fromkeys([str(f) for f in allowed_feature_names]))
        present = set(X.columns)
        missing = [f for f in allowed_order if f not in present]
        extras = [c for c in X.columns if c not in allowed_order]
        if missing:
            logger.warning("Session-Enforcement: %d fehlende Features -> Nullspalten", len(missing))
        if extras:
            logger.info("Session-Enforcement: verwerfe %d nicht erlaubte Features", len(extras))
        enforced = {}
        for fname in allowed_order:
            if fname in X.columns:
                enforced[fname] = X[fname]
            else:
                enforced[fname] = 0.0
        X = pd.DataFrame(enforced, index=X.index)
    return X, y


def get_feature_names(data: pd.DataFrame) -> List[str]:
    """
    Returns the names of features that would be created by prepare_features.
    """
    # Apply feature engineering (without labels)
    temp_data = data.copy()
    if 'is_winner' not in temp_data.columns:
        temp_data['is_winner'] = 0  # Dummy label
    
    featured_data = encode_cards(temp_data)
    featured_data = encode_positions(featured_data)
    featured_data = create_action_features(featured_data)
    featured_data = compute_hand_strength(featured_data)
    
    # Get feature column names
    exclude_columns = {
        'game_id', 'action_id', 'player_id', 'hole_card_1', 'hole_card_2',
        'flop_1', 'flop_2', 'flop_3', 'turn', 'river', 'position', 'action', 
        'round', 'strategy', 'hand_strength_category', 'is_winner', 'action_numeric'
    }
    
    numeric_columns = featured_data.select_dtypes(include=[np.number]).columns
    feature_columns = [col for col in numeric_columns if col not in exclude_columns]
    
    return feature_columns


# Beispiel-Workflow wurde in die Funktionsdokumentation verschoben und __main__ Block entfernt