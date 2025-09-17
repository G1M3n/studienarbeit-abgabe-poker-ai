#!/usr/bin/env python3
"""
Verbesserte XGBoost-Modellevaluierung mit robuster Feature-Synchronisierung.

Dieses Skript löst das Problem der Feature-Shape-Diskrepanz zwischen
Training und Evaluation, indem es Features intelligent synchronisiert und anpasst.
"""

import os
import sys
import pickle
import logging
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from datetime import datetime
import traceback

# Pfade konfigurieren
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

# Import zentrale Feature-Synchronisierung
try:
    from src.utils.feature_sync import synchronize_features
except Exception as _import_err:
    # Fallback: verzögert importieren innerhalb der Funktionen, falls nötig
    synchronize_features = None  # wird später geprüft

from src.utils.model_io import get_latest_model, load_model

# Logging Basis – detailliertes Logging via globaler Projekt-Config möglich
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    """Kommandozeilenparameter parsen"""
    parser = argparse.ArgumentParser(description="Verbesserte XGBoost-Modellevaluierung")
    parser.add_argument("--model", help="Spezifischer Modellpfad zur Evaluation")
    parser.add_argument("--debug", action="store_true", help="Debug-Ausgabe aktivieren")
    return parser.parse_args()


def setup_logging(debug=False):  # bleibt für CLI-Kompatibilität bestehen
    """(Deprecated) Lokales Debug-Flag – bevorzugt src.utils.setup_logging benutzen."""
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug-Modus aktiviert (lokal)")


def align_by_dimension(X, expected_features: int, fill_value: float = 0.0):
    """Passt X an die erwartete Featureanzahl an, wenn keine Namensinformation verfügbar ist.

    - Ist X breiter: Spalten abschneiden
    - Ist X schmaler: mit fill_value auffüllen
    Gibt stets ein numpy.ndarray zurück.
    """
    if expected_features <= 0:
        return X

    if isinstance(X, pd.DataFrame):
        df = X.copy()
        n_cols = df.shape[1]
        if n_cols > expected_features:
            logger.warning("Schneide Test-Features von %d auf %d Spalten zu", n_cols, expected_features)
            df = df.iloc[:, :expected_features]
        elif n_cols < expected_features:
            pad = expected_features - n_cols
            logger.warning("Paddi Test-Features: +%d Spalten (fill=%s)", pad, fill_value)
            for i in range(pad):
                df[f"pad_feature_{i}"] = fill_value
        return df.values.astype(float, copy=False)

    # numpy-ndarray
    X_arr = np.asarray(X)
    if X_arr.ndim != 2:
        raise ValueError(f"X muss 2D sein, erhalten: {X_arr.ndim}D")
    n_cols = X_arr.shape[1]
    if n_cols > expected_features:
        logger.warning("Schneide Test-Features von %d auf %d Spalten zu", n_cols, expected_features)
        X_arr = X_arr[:, :expected_features]
    elif n_cols < expected_features:
        pad = expected_features - n_cols
        logger.warning("Paddi Test-Features: +%d Spalten (fill=%s)", pad, fill_value)
        pad_block = np.full((X_arr.shape[0], pad), fill_value, dtype=float)
        X_arr = np.hstack([X_arr, pad_block])
    return X_arr.astype(float, copy=False)


def clean_numeric_data(X, fill_value: float = 0.0):
    """Säubert numerische Daten: konvertiert zu float, ersetzt NaN/Inf durch fill_value.

    Gibt stets ein numpy.ndarray zurück.
    """
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        df = df.apply(pd.to_numeric, errors='coerce')
        # Ersetze Inf/-Inf mit NaN und fülle anschließend
        df = df.replace([np.inf, -np.inf], np.nan).fillna(fill_value)
        return df.values.astype(float, copy=False)

    X_arr = np.asarray(X, dtype=float)
    # Ersetze Inf/-Inf mit NaN und anschließend NaN mit fill_value
    X_arr[~np.isfinite(X_arr)] = np.nan
    if np.isnan(X_arr).any():
        X_arr = np.nan_to_num(X_arr, nan=fill_value, posinf=fill_value, neginf=fill_value)
    return X_arr.astype(float, copy=False)


# Entfernte Wrapper: direkte Nutzung der zentralen model_io Funktionen.


def predict_xgboost_robust(model_dict, X_test, test_feature_names=None):
    """
    Robuste Vorhersagefunktion für XGBoost mit zentraler Feature-Synchronisierung.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        X_test: Feature-Matrix der Testdaten
        test_feature_names: Liste der Feature-Namen in X_test
        
    Returns:
        Array mit Vorhersagen
    """
    logger.info(f"Robuste XGBoost-Vorhersage mit Feature-Synchronisierung...")
    model = model_dict['model']
    
    # Erwartete Dimension (nur für Fallback)
    expected_features = getattr(model, 'n_features_in_', -1)
    if expected_features != -1:
        logger.info(f"Modell erwartet {expected_features} Features (aus n_features_in_)")
    
    # Zentralisierte Feature-Synchronisierung
    if 'feature_names' in model_dict and test_feature_names is not None:
        model_feature_names = model_dict['feature_names']
        try:
            X_sync, synced_names = synchronize_features(
                X_test,
                feature_names_test=list(test_feature_names),
                feature_names_train=list(model_feature_names),
                fill_value=0.0,
                strict_mode=False,
            )
            X_test = X_sync
            logger.info(f"Features synchronisiert: {X_test.shape[1]} Spalten nach Abgleich")
        except Exception as e:
            logger.warning(f"Zentrale Feature-Synchronisierung fehlgeschlagen ({e}). Fallback auf Dimensionsabgleich.")
            if expected_features > 0 and (hasattr(X_test, 'shape') and X_test.shape[1] != expected_features):
                X_test = align_by_dimension(X_test, expected_features)
    elif expected_features > 0 and (hasattr(X_test, 'shape') and X_test.shape[1] != expected_features):
        X_test = align_by_dimension(X_test, expected_features)
    
    # Behandle NaN/Inf
    X_test_clean = clean_numeric_data(X_test)
    
    # Vorhersage
    try:
        logger.info(f"Vorhersage mit Feature-Matrix der Form {X_test_clean.shape}")
        predictions = model.predict(X_test_clean)
        logger.info(f"Vorhersage erfolgreich: {len(predictions)} Vorhersagen")
        return predictions
    except Exception as e:
        logger.error(f"Fehler bei der Vorhersage: {e}")
        logger.error(traceback.format_exc())
        raise


def evaluate_xgboost_robust(model_dict, X_test, y_test, test_feature_names=None):
    """
    Robuste Evaluierungsfunktion für XGBoost mit Feature-Synchronisierung.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        X_test: Feature-Matrix der Testdaten
        y_test: Wahre Labels der Testdaten
        test_feature_names: Liste der Feature-Namen in X_test
        
    Returns:
        Dictionary mit Evaluationsmetriken
    """
    logger.info("Robuste XGBoost-Modellevaluierung...")
    
    # Label-Encoding für y_test, falls notwendig
    if model_dict.get('label_encoder') is not None:
        label_encoder = model_dict['label_encoder']
        try:
            y_test_eval = label_encoder.transform(y_test)
            logger.info(f"Labels transformiert: {np.unique(y_test)} -> {np.unique(y_test_eval)}")
        except Exception as e:
            logger.warning(f"Fehler beim Label-Encoding: {e}. Verwende Original-Labels.")
            y_test_eval = y_test
    else:
        y_test_eval = y_test
    
    # Vorhersagen mit robuster Feature-Synchronisierung
    try:
        y_pred = predict_xgboost_robust(model_dict, X_test, test_feature_names)
    except Exception as e:
        logger.error(f"Robuste Vorhersage fehlgeschlagen: {e}")
        return None
    
    # Metriken berechnen
    metrics = {}
    try:
        metrics['accuracy'] = accuracy_score(y_test_eval, y_pred)
        metrics['precision'] = precision_score(y_test_eval, y_pred, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(y_test_eval, y_pred, average='weighted', zero_division=0)
        metrics['f1_score'] = f1_score(y_test_eval, y_pred, average='weighted', zero_division=0)
        
        # Speichere Anzahl der einzigartigen Klassen
        unique_classes = np.unique(y_test_eval)
        metrics['num_unique_classes'] = len(unique_classes)
        
        # Für binäre Klassifikation weitere Metriken
        if len(unique_classes) == 2:
            metrics['precision_binary'] = precision_score(y_test_eval, y_pred, zero_division=0)
            metrics['recall_binary'] = recall_score(y_test_eval, y_pred, zero_division=0)
            metrics['f1_binary'] = f1_score(y_test_eval, y_pred, zero_division=0)
        
        # Klassifikationsbericht
        report = classification_report(y_test_eval, y_pred, zero_division=0)
        logger.info(f"\nKlassifikationsbericht:\n{report}")
        
        # Zeige Verteilung der Vorhersagen
        pred_unique, pred_counts = np.unique(y_pred, return_counts=True)
        logger.info("Verteilung der Vorhersagen:")
        for val, count in zip(pred_unique, pred_counts):
            logger.info(f"  Klasse {val}: {count} ({count/len(y_pred)*100:.2f}%)")
        
        # Überprüfe, ob das Modell verschiedene Klassen vorhersagt
        if len(pred_unique) < len(unique_classes):
            logger.warning(
                f"Warnung: Das Modell sagt nur {len(pred_unique)} von {len(unique_classes)} "
                f"möglichen Klassen vorher – mögliches Zeichen eines Problems."
            )
            
    except Exception as e:
        logger.warning(f"Fehler bei der Metrikenberechnung: {e}")
        logger.error(traceback.format_exc())
    
    # Zeige Metriken an
    logger.info("Evaluationsergebnisse:")
    for metric, value in metrics.items():
        if isinstance(value, (int, float)):
            logger.info(f"  {metric}: {value:.4f}")
        else:
            logger.info(f"  {metric}: {value}")
    
    return metrics


def prepare_data():
    """
    Bereitet die Daten für die Evaluierung vor.
    
    Lädt die Daten und teilt sie in Train/Test auf.
    
    Returns:
        Tuple (X_test, y_test, feature_names)
    """
    try:
        from src.utils import load_config, get_data_path
        from src.features import prepare_features
        
        # Lade Konfiguration und Daten
        config = load_config("data_config")
        feature_path = get_data_path(config, 'features', config['files']['feature_data'])
        logger.info(f"Lade Feature-Daten aus {feature_path}")
        df = pd.read_csv(feature_path)
        
        logger.info(f"Daten geladen: {df.shape[0]} Datenpunkte mit {df.shape[1]} Spalten")
        
        # Teile Daten nach game_id auf
        if 'game_id' in df.columns:
            logger.info("Verwende Stratified Game-ID Split für Train/Test-Aufteilung...")
            
            # Eindeutige Spiel-IDs extrahieren
            game_ids = df['game_id'].unique()
            
            # Spiel-IDs in Train/Test aufteilen
            from sklearn.model_selection import train_test_split
            train_game_ids, test_game_ids = train_test_split(
                game_ids, test_size=0.2, random_state=42
            )
            
            logger.info(f"Train-Set: {len(train_game_ids)} Spiele, Test-Set: {len(test_game_ids)} Spiele")
            
            # Daten entsprechend aufteilen
            test_data = df[df['game_id'].isin(test_game_ids)]
            
            # Features für Test separat erstellen
            X_test, y_test, feature_names = prepare_features(test_data, 'action', exclude_action_features=True)
            
            logger.info(f"Test-Daten: {X_test.shape[0]} Datenpunkte mit {X_test.shape[1]} Features")
            logger.info(f"Feature-Namen: {len(feature_names)} Features")
            logger.debug(f"Erste 5 Features: {feature_names[:5]}")
            logger.debug(f"Letzte 5 Features: {feature_names[-5:]}")
            
            # Prüfe auf Unterschiede zwischen Feature-Matrix und Feature-Namen
            if X_test.shape[1] != len(feature_names):
                logger.warning(
                    f"UNSTIMMIGKEIT: Feature-Matrix hat {X_test.shape[1]} Spalten, "
                    f"aber es gibt {len(feature_names)} Feature-Namen."
                )
        else:
            # Einfacher Train/Test-Split für den Fall, dass keine game_id vorhanden ist
            X, y, feature_names = prepare_features(df, 'action', exclude_action_features=True)
            
            # Train-Test-Split
            from sklearn.model_selection import train_test_split
            _, X_test, _, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
        
        # Überprüfe auf Unstimmigkeiten in den Feature-Dimensionen
        if len(feature_names) != X_test.shape[1]:
            logger.warning(
                f"UNSTIMMIGKEIT: Feature-Namen-Länge ({len(feature_names)}) stimmt nicht mit "
                f"Feature-Matrix-Spaltenanzahl ({X_test.shape[1]}) überein."
            )
            
            # Anpassen der Feature-Namen an die Matrix-Dimensionen für besseres Debugging
            if len(feature_names) < X_test.shape[1]:
                # Füge zusätzliche generische Feature-Namen hinzu
                additional = [f"unknown_feature_{i}" for i in range(X_test.shape[1] - len(feature_names))]
                feature_names = feature_names + additional
                logger.info(f"{len(additional)} generische Feature-Namen hinzugefügt")
            elif len(feature_names) > X_test.shape[1]:
                # Kürze die Feature-Namen-Liste
                feature_names = feature_names[:X_test.shape[1]]
                logger.info(f"Feature-Namen gekürzt auf {len(feature_names)}")
        
        return X_test, y_test, feature_names
    except Exception as e:
        logger.error(f"Fehler bei der Datenvorbereitung: {e}")
        logger.error(traceback.format_exc())
        return None, None, None


def log_to_metrics_file(metrics, model_name):
    """
    Protokolliert die Metriken in eine Datei im Metrics-Verzeichnis.
    
    Args:
        metrics: Dictionary mit Evaluationsmetriken
        model_name: Name des evaluierten Modells
    """
    try:
        # Importiere metrics_logger
        from src.metrics_logger import log_model_metrics
        
        # Erstelle Dataset-Info
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_info = {
            "dataset_name": "poker_training_data",
            "evaluation_type": "robust_sync",
            "timestamp": timestamp
        }
        
        # Füge Evaluationstyp zu Metriken hinzu
        metrics["evaluation_method"] = "robust_feature_sync"
        
        # Logge die Metriken
        log_model_metrics(
            model_name=f"XGBoost_{os.path.basename(model_name)}",
            metrics=metrics,
            dataset_info=dataset_info,
            tags={"model_type": "classification", "algorithm": "xgboost", "evaluation": "robust"}
        )
        
        logger.info(f"Metriken in metrics.log protokolliert")
    except Exception as e:
        logger.warning(f"Metriken konnten nicht protokolliert werden: {e}")
        logger.debug(traceback.format_exc())


def main():
    """Hauptfunktion zur verbesserten XGBoost-Modellevaluierung."""
    # Parse Kommandozeilenparameter
    args = parse_args()
    setup_logging(args.debug)
    
    logger.info("=== Verbesserte XGBoost-Modellevaluierung ===")
    
    # Modell laden
    if args.model:
        model_path = args.model
        if not os.path.exists(model_path):
            logger.error(f"Modell nicht gefunden: {model_path}")
            return
    else:
        model_path = get_latest_model("xgboost")
        if not model_path:
            return
    
    model_dict = load_model(model_path)
    if not model_dict:
        return
    
    # Daten für Evaluierung vorbereiten
    X_test, y_test, feature_names = prepare_data()
    if X_test is None:
        return
    
    # Modell robust evaluieren
    metrics = evaluate_xgboost_robust(model_dict, X_test, y_test, feature_names)
    
    # Metriken protokollieren
    if metrics:
        log_to_metrics_file(metrics, os.path.basename(model_path))
    
    # Zusammenfassung
    logger.info("=== Verbesserte XGBoost-Modellevaluierung abgeschlossen ===")
    if metrics and 'accuracy' in metrics:
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")

if __name__ == "__main__":
    main()
