"""
Modul für die Vorverarbeitung und Bereinigung von Poker-Spieldaten.

Dieses Modul bietet Funktionen zum Laden, Bereinigen und Transformieren von Poker-Spieldaten,
um sie für maschinelles Lernen und statistische Analyse vorzubereiten.
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd

# Sklearn Import mit Fehlerbehandlung
try:
    from sklearn.model_selection import train_test_split
except ImportError as e:
    print(f"Warnung in data_preprocessing: sklearn nicht verfügbar: {e}")
    # Fallback-Implementierung
    def train_test_split(X, y, test_size=0.2, random_state=42):
        """Einfache Fallback-Implementierung für train_test_split"""
        np.random.seed(random_state)
        
        if hasattr(X, 'values'):
            X = X.values
        if hasattr(y, 'values'):
            y = y.values
            
        n_samples = len(X)
        n_test = int(n_samples * test_size)
        
        indices = np.random.permutation(n_samples)
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        
        return X[train_indices], X[test_indices], y[train_indices], y[test_indices]

# Logger konfigurieren
logger = logging.getLogger(__name__)


def load_data(file_path: str) -> pd.DataFrame:
    """
    Lädt die simulierten Poker-Spieldaten aus der angegebenen Quelle.

    Versucht, die Daten mit verschiedenen Kodierungen und Formaten zu laden
    und gibt einen Pandas DataFrame mit den rohen Daten zurück.

    Args:
        file_path: Pfad zur Datendatei (CSV, Excel, JSON)

    Returns:
        DataFrame mit den geladenen Poker-Daten

    Raises:
        ValueError: Wenn das Dateiformat nicht unterstützt wird
        Exception: Bei anderen Ladefehlern
    """
    try:
        # Try different encodings and separators
        for encoding in ["utf-8", "latin-1", "cp1252"]:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                logger.info(
                    f"Successfully loaded data with {encoding} encoding"
                )
                logger.info(f"Dataset shape: {df.shape}")
                logger.info(f"Columns: {list(df.columns)}")
                return df
            except UnicodeDecodeError:
                continue

        # If CSV fails, try other formats
        if file_path.endswith(".xlsx"):
            df = pd.read_excel(file_path)
        elif file_path.endswith(".json"):
            df = pd.read_json(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")

        logger.info(f"Successfully loaded data from {file_path}")
        logger.info(f"Dataset shape: {df.shape}")
        return df

    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {str(e)}")
        raise


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Bereinigt den geladenen Datensatz.

    Behandelt ungültige oder fehlende Werte und vereinheitlicht Datentypen.
    Entfernt Zeilen mit fehlenden Werten in essentiellen Spalten und
    stellt sicher, dass Gemeinschaftskarten nur in den korrekten Spielphasen verfügbar sind.

    Args:
        data: Der zu bereinigende DataFrame mit Poker-Daten

    Returns:
        Bereinigter DataFrame
    """
    logger.info("Starting data cleaning...")

    # Create a copy to avoid modifying original data
    cleaned_data = data.copy()

    # Display initial data info
    logger.info(f"Initial shape: {cleaned_data.shape}")
    logger.info("Missing values per column:")
    logger.info(cleaned_data.isnull().sum())

    # Remove rows where essential columns are missing
    essential_columns = ["game_id", "player_id", "action"]
    for col in essential_columns:
        if col in cleaned_data.columns:
            initial_rows = len(cleaned_data)
            cleaned_data = cleaned_data.dropna(subset=[col])
            removed_rows = initial_rows - len(cleaned_data)
            if removed_rows > 0:
                logger.info(f"Removed {removed_rows} rows with missing {col}")

    # Handle missing values in numeric columns
    numeric_columns = cleaned_data.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if cleaned_data[col].isnull().sum() > 0:
            # Fill with 0 for amount columns, median for others
            if "amount" in col.lower() or "chips" in col.lower():
                cleaned_data[col] = cleaned_data[col].fillna(0)
            else:
                cleaned_data[col] = cleaned_data[col].fillna(
                    cleaned_data[col].median()
                )
            logger.info(f"Filled missing values in {col}")

    # Handle missing values in categorical columns
    categorical_columns = cleaned_data.select_dtypes(
        include=["object"]
    ).columns
    for col in categorical_columns:
        if cleaned_data[col].isnull().sum() > 0:
            if "card" in col.lower():
                # Hole Cards (immer füllen wenn fehlend)
                if col.lower() in ["hole_card_1", "hole_card_2"]:
                    cleaned_data[col] = cleaned_data[col].fillna("")
                    logger.info(f"Filled missing values in {col}")
                # Community Cards: NICHT füllen, nur leere Strings für ungültige Runden
                else:
                    # NaN-Werte intakt lassen für später
                    pass
            else:
                # For other categorical columns, use most frequent value
                mode_value = cleaned_data[col].mode()
                if len(mode_value) > 0:
                    cleaned_data[col] = cleaned_data[col].fillna(mode_value[0])
                else:
                    cleaned_data[col] = cleaned_data[col].fillna("unknown")
                logger.info(f"Handled missing values in {col}")

    # Remove duplicate rows
    initial_rows = len(cleaned_data)
    cleaned_data = cleaned_data.drop_duplicates()
    removed_duplicates = initial_rows - len(cleaned_data)
    if removed_duplicates > 0:
        logger.info(f"Removed {removed_duplicates} duplicate rows")

    # Validate data types
    if "game_id" in cleaned_data.columns:
        cleaned_data["game_id"] = cleaned_data["game_id"].astype(int)
    if "player_id" in cleaned_data.columns:
        cleaned_data["player_id"] = cleaned_data["player_id"].astype(int)
    if "amount" in cleaned_data.columns:
        cleaned_data["amount"] = pd.to_numeric(
            cleaned_data["amount"], errors="coerce"
        ).fillna(0)

    # Remove invalid actions
    if "action" in cleaned_data.columns:
        valid_actions = [
            "fold",
            "call",
            "raise",
            "check",
            "all_in",
            "game_end",
        ]
        initial_rows = len(cleaned_data)
        cleaned_data = cleaned_data[cleaned_data["action"].isin(valid_actions)]
        removed_invalid = initial_rows - len(cleaned_data)
        if removed_invalid > 0:
            logger.info(f"Removed {removed_invalid} rows with invalid actions")

    # Remove negative amounts (except for net_result which can be negative)
    amount_columns = [
        col
        for col in cleaned_data.columns
        if "amount" in col.lower() or "chips" in col.lower()
    ]
    amount_columns = [
        col for col in amount_columns if "net_result" not in col.lower()
    ]

    for col in amount_columns:
        if col in cleaned_data.columns:
            initial_rows = len(cleaned_data)
            cleaned_data = cleaned_data[cleaned_data[col] >= 0]
            removed_negative = initial_rows - len(cleaned_data)
            if removed_negative > 0:
                logger.info(
                    f"Removed {removed_negative} rows with negative {col}"
                )

    # Ensure community cards are only available in correct rounds
    # (Stellen sicher, dass Gemeinschaftskarten nur in den richtigen Runden existieren)
    community_card_rounds = {
        "flop_1": ["flop", "turn", "river"],  # Verfügbar ab Flop
        "flop_2": ["flop", "turn", "river"],  # Verfügbar ab Flop
        "flop_3": ["flop", "turn", "river"],  # Verfügbar ab Flop
        "turn": ["turn", "river"],  # Verfügbar ab Turn
        "river": ["river"],  # Verfügbar nur im River
    }

    for card_col, valid_rounds in community_card_rounds.items():
        if (
            card_col in cleaned_data.columns
            and "round" in cleaned_data.columns
        ):
            # Setze Community Cards auf NaN (leer) für ungültige Runden
            invalid_mask = ~cleaned_data["round"].isin(valid_rounds)
            invalid_count = invalid_mask.sum()

            if invalid_count > 0:
                cleaned_data.loc[invalid_mask, card_col] = np.nan
                logger.info(
                    f"Setze {invalid_count} ungültige {card_col} Einträge auf NaN"
                )

    # Zusammenfassung des Bereinigungsprozesses
    logger.info(f"Cleaning completed. Final shape: {cleaned_data.shape}")
    logger.info(
        f"Remaining missing values: {cleaned_data.isnull().sum().sum()}"
    )

    return cleaned_data


def transform_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Führt grundlegende Transformationen am Datensatz durch, wie z.B. Sortierung
    der Einträge nach zeitlichem Verlauf und das Hinzufügen abgeleiteter Spalten.
    """
    logger.info("Starting data transformation...")

    # Create a copy for transformation
    transformed_data = data.copy()

    # Sort by game_id and action_id to ensure chronological order
    if "game_id" in transformed_data.columns:
        sort_columns = ["game_id"]
        if "action_id" in transformed_data.columns:
            sort_columns.append("action_id")
        elif "round" in transformed_data.columns:
            sort_columns.append("round")

        transformed_data = transformed_data.sort_values(
            sort_columns
        ).reset_index(drop=True)
        logger.info("Data sorted chronologically")

    # Create round mapping for proper ordering
    if "round" in transformed_data.columns:
        round_order = {
            "preflop": 1,
            "flop": 2,
            "turn": 3,
            "river": 4,
            "showdown": 5,
        }
        transformed_data["round_numeric"] = (
            transformed_data["round"].map(round_order).fillna(0)
        )

    # Add derived columns

    # Pot odds calculation
    if (
        "amount" in transformed_data.columns
        and "pot_after" in transformed_data.columns
    ):
        transformed_data["pot_odds"] = np.where(
            transformed_data["amount"] > 0,
            transformed_data["amount"] / transformed_data["pot_after"],
            0,
        )

    # Action type encoding
    if "action" in transformed_data.columns:
        action_mapping = {
            "fold": 0,
            "check": 1,
            "call": 2,
            "raise": 3,
            "all_in": 4,
            "game_end": 5,
        }
        transformed_data["action_numeric"] = (
            transformed_data["action"].map(action_mapping).fillna(0)
        )

    # Betting round progression
    if "round" in transformed_data.columns:
        transformed_data["is_preflop"] = (
            transformed_data["round"] == "preflop"
        ).astype(int)
        transformed_data["is_postflop"] = (
            transformed_data["round"].isin(["flop", "turn", "river"])
        ).astype(int)

    # Player activity indicators
    if "action" in transformed_data.columns:
        transformed_data["is_aggressive"] = (
            transformed_data["action"].isin(["raise", "all_in"])
        ).astype(int)
        transformed_data["is_passive"] = (
            transformed_data["action"].isin(["call", "check"])
        ).astype(int)
        transformed_data["is_fold"] = (
            transformed_data["action"] == "fold"
        ).astype(int)

    # Normalize chip amounts if needed
    amount_columns = [
        col
        for col in transformed_data.columns
        if "chips" in col.lower() or "amount" in col.lower()
    ]
    for col in amount_columns:
        if col in transformed_data.columns and transformed_data[col].max() > 0:
            # Create normalized version
            col_normalized = f"{col}_normalized"
            max_val = transformed_data[col].max()
            transformed_data[col_normalized] = transformed_data[col] / max_val

    # Calculate relative position strength
    if "position" in transformed_data.columns:
        position_strength = {
            "small_blind": 1,
            "big_blind": 2,
            "under_the_gun": 3,
            "middle_position": 4,
            "button": 5,
            "heads_up": 3,
        }
        transformed_data["position_strength"] = (
            transformed_data["position"].map(position_strength).fillna(3)
        )

    # Add game progress indicator
    if (
        "game_id" in transformed_data.columns
        and "action_id" in transformed_data.columns
    ):
        game_lengths = transformed_data.groupby("game_id")["action_id"].max()
        transformed_data = transformed_data.merge(
            game_lengths.rename("game_length"),
            left_on="game_id",
            right_index=True,
        )
        transformed_data["game_progress"] = (
            transformed_data["action_id"] / transformed_data["game_length"]
        )

    logger.info(
        f"Transformation completed. New shape: {transformed_data.shape}"
    )
    logger.info(
        f"Added columns: {set(transformed_data.columns) - set(data.columns)}"
    )

    return transformed_data


def split_data(
    data: pd.DataFrame, test_size: float = 0.2, shuffle: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Teilt den vorbereiteten Datensatz in Trainings- und Testdaten auf.
    """
    logger.info(
        f"Splitting data with test_size={test_size}, shuffle={shuffle}"
    )

    # For poker data, we might want to split by games rather than individual actions
    # to avoid data leakage (actions from the same game shouldn't be in both train and test)

    if "game_id" in data.columns:
        # Split by unique games
        unique_games = data["game_id"].unique()

        if shuffle:
            np.random.shuffle(unique_games)

        n_test_games = int(len(unique_games) * test_size)
        test_games = unique_games[:n_test_games]
        train_games = unique_games[n_test_games:]

        train_data = data[data["game_id"].isin(train_games)].copy()
        test_data = data[data["game_id"].isin(test_games)].copy()

        logger.info(
            f"Split by games: {len(train_games)} training games, {len(test_games)} test games"
        )
        logger.info(f"Training data: {len(train_data)} rows")
        logger.info(f"Test data: {len(test_data)} rows")

    else:
        # Fall back to random split if no game_id available
        train_data, test_data = train_test_split(
            data, test_size=test_size, shuffle=shuffle, random_state=42
        )

        logger.info(
            f"Random split: {len(train_data)} training rows, {len(test_data)} test rows"
        )

    # Reset indices
    train_data = train_data.reset_index(drop=True)
    test_data = test_data.reset_index(drop=True)

    return train_data, test_data


## Entfernt: Deprecated Hilfsfunktionen (validate_data_quality, print_data_summary, ensure_correct_community_cards)


# Beispiel-Workflow wurde in die Funktionsdokumentation verschoben und __main__ Block entfernt
