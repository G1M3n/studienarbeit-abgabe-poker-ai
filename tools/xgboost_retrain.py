#!/usr/bin/env python3
"""
Dieses Skript trainiert ein neues XGBoost-Modell mit den aktuellen Feature-Dimensionen.

Es stellt sicher, dass das trainierte Modell mit der aktuellen Feature-Extraktion kompatibel ist,
indem es:
1. Feature-Namen korrekt speichert
2. Feature-Dimensionen konsistent hält
3. Das Modell mit denselben Parametern neu trainiert
"""

import os
import sys
import pickle
import logging
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
import traceback

# Pfade konfigurieren
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Stelle sicher, dass das Projektwurzelverzeichnis importierbar ist
ROOT_DIR = os.path.dirname(BASE_DIR)
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
# Optional: tools-Verzeichnis
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from src.utils.model_io import get_latest_model, load_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    """Kommandozeilenparameter parsen"""
    parser = argparse.ArgumentParser(description="XGBoost-Modell Neutraining")
    parser.add_argument("--reference", help="Pfad zu einem Referenz-Modell, dessen Parameter übernommen werden sollen")
    parser.add_argument("--params", help="JSON-Datei mit benutzerdefinierten Parametern")
    parser.add_argument("--output", help="Benutzerdefinierter Ausgabename für das Modell")
    parser.add_argument("--debug", action="store_true", help="Debug-Ausgabe aktivieren")
    return parser.parse_args()

def setup_logging(debug=False):  # kompatibler Wrapper
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug-Modus aktiviert (lokal)")

# Wrapper entfernt – direkte Nutzung zentraler Funktionen (model_io).

def prepare_training_data():
    """
    Bereitet die Trainingsdaten vor.
    
    Lädt die Daten und teilt sie in Train/Test auf.
    
    Returns:
        Tuple (X_train, y_train, X_test, y_test, feature_names)
    """
    try:
        # Importiere Module aus poker-algorithms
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
            train_data = df[df['game_id'].isin(train_game_ids)]
            test_data = df[df['game_id'].isin(test_game_ids)]
            
            # Features für Train und Test separat erstellen
            X_train, y_train, feature_names = prepare_features(train_data, 'action', exclude_action_features=True)
            X_test, y_test, _ = prepare_features(test_data, 'action', exclude_action_features=True)
            
            logger.info(f"Train-Daten: {X_train.shape[0]} Datenpunkte mit {X_train.shape[1]} Features")
            logger.info(f"Test-Daten: {X_test.shape[0]} Datenpunkte mit {X_test.shape[1]} Features")
            logger.info(f"Feature-Namen: {len(feature_names)} Features")
            
            # Überprüfe auf Übereinstimmung zwischen Feature-Namen und Matrix-Dimensionen
            if len(feature_names) != X_train.shape[1]:
                logger.warning(
                    f"UNSTIMMIGKEIT: Feature-Namen-Länge ({len(feature_names)}) stimmt nicht mit "
                    f"Feature-Matrix-Spaltenanzahl ({X_train.shape[1]}) überein."
                )
                # Anpassen der Feature-Namen an die Matrix-Dimensionen
                if len(feature_names) < X_train.shape[1]:
                    # Füge zusätzliche generische Feature-Namen hinzu
                    additional = [f"unknown_feature_{i}" for i in range(X_train.shape[1] - len(feature_names))]
                    feature_names = feature_names + additional
                    logger.info(f"{len(additional)} generische Feature-Namen hinzugefügt")
                elif len(feature_names) > X_train.shape[1]:
                    # Kürze die Feature-Namen-Liste
                    feature_names = feature_names[:X_train.shape[1]]
                    logger.info(f"Feature-Namen gekürzt auf {len(feature_names)}")
        else:
            # Einfacher Train/Test-Split für den Fall, dass keine game_id vorhanden ist
            X, y, feature_names = prepare_features(df, 'action', exclude_action_features=True)
            
            # Train-Test-Split
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
        
        return X_train, y_train, X_test, y_test, feature_names
    except Exception as e:
        logger.error(f"Fehler bei der Datenvorbereitung: {e}")
        logger.error(traceback.format_exc())
        return None, None, None, None, None

def get_model_parameters(reference_model=None, custom_params=None):
    """
    Bestimmt die Parameter für das XGBoost-Modell.
    
    Args:
        reference_model: Optionales Referenzmodell, dessen Parameter übernommen werden
        custom_params: Optionale benutzerdefinierte Parameter
        
    Returns:
        Dictionary mit Modellparametern
    """
    import json
    
    # Default-Parameter
    default_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 1
    }
    
    # Parameter aus Referenzmodell übernehmen, falls vorhanden
    if reference_model is not None and 'params' in reference_model:
        logger.info("Übernehme Parameter aus Referenzmodell")
        params = reference_model['params']
    else:
        params = default_params
    
    # Benutzerdefinierte Parameter überschreiben Referenzparameter
    if custom_params:
        try:
            with open(custom_params, 'r') as f:
                user_params = json.load(f)
            logger.info(f"Lade benutzerdefinierte Parameter aus {custom_params}")
            params.update(user_params)
        except Exception as e:
            logger.error(f"Fehler beim Laden benutzerdefinierter Parameter: {e}")
    
    logger.info("Modellparameter:")
    for key, value in params.items():
        logger.info(f"  {key}: {value}")
    
    return params

def train_xgboost_model(X_train, y_train, params, feature_names=None):
    """
    Trainiert ein XGBoost-Modell mit den gegebenen Daten und Parametern.
    
    Args:
        X_train: Trainings-Features
        y_train: Trainings-Labels
        params: Modellparameter
        feature_names: Feature-Namen
        
    Returns:
        Dictionary mit trainiertem Modell und Metadaten
    """
    logger.info("Training XGBoost Modell...")
    
    try:
        import xgboost as xgb
        from sklearn.preprocessing import LabelEncoder
        from sklearn.metrics import accuracy_score
        
        # Label-Encoding für String-Labels
        label_encoder = None
        if y_train.dtype.kind in {'U', 'S', 'O'}:
            label_encoder = LabelEncoder()
            y_train_encoded = label_encoder.fit_transform(y_train)
            logger.info(f"Labels kodiert: {np.unique(y_train)} -> {np.unique(y_train_encoded)}")
        else:
            y_train_encoded = y_train
        
        # Multi-Klassen-Klassifikation behandeln
        unique_classes = np.unique(y_train_encoded)
        if len(unique_classes) > 2:
            params['objective'] = 'multi:softprob'
            params['num_class'] = len(unique_classes)
            params['eval_metric'] = 'mlogloss'
            logger.info(f"Multi-Klassen-Problem erkannt: {len(unique_classes)} Klassen")
        
        # XGBoost-Modell initialisieren
        model = xgb.XGBClassifier(**params)
        
        # Modell trainieren
        logger.info(f"Training mit {X_train.shape[0]} Datenpunkten, {X_train.shape[1]} Features...")
        model.fit(X_train, y_train_encoded)
        
        # Training-Statistik
        train_predictions = model.predict(X_train)
        train_accuracy = accuracy_score(y_train_encoded, train_predictions)
        
        logger.info(f"Training abgeschlossen!")
        logger.info(f"Training Accuracy: {train_accuracy:.4f}")
        
        # Erstelle Modell-Dictionary
        result_dict = {
            'model': model,
            'label_encoder': label_encoder,
            'train_accuracy': train_accuracy,
            'params': params,
            'classes': label_encoder.classes_ if label_encoder is not None else np.unique(y_train),
            'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'n_features': X_train.shape[1],
            'n_samples': X_train.shape[0]
        }
        
        # Feature-Namen hinzufügen
        if feature_names is not None:
            # Sicherstellen, dass die Feature-Namen-Länge mit der Matrix übereinstimmt
            if len(feature_names) != X_train.shape[1]:
                logger.warning(f"Anpasse Feature-Namen-Länge von {len(feature_names)} auf {X_train.shape[1]}")
                if len(feature_names) > X_train.shape[1]:
                    feature_names = feature_names[:X_train.shape[1]]
                else:
                    feature_names = list(feature_names) + [f"feature_{i}" for i in range(len(feature_names), X_train.shape[1])]
            
            result_dict['feature_names'] = feature_names
            logger.info(f"{len(feature_names)} Feature-Namen im Modell gespeichert")
        
        return result_dict
    except Exception as e:
        logger.error(f"Fehler beim Training des XGBoost-Modells: {e}")
        logger.error(traceback.format_exc())
        return None

def evaluate_model(model_dict, X_test, y_test, feature_names=None):
    """
    Evaluiert das trainierte Modell auf den Testdaten.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        X_test: Test-Features
        y_test: Test-Labels
        feature_names: Feature-Namen
        
    Returns:
        Dictionary mit Evaluationsmetriken
    """
    logger.info("Evaluiere Modell auf Testdaten...")
    
    try:
        # Importiere die robuste Evaluierungsfunktion aus tools.xgboost_eval
        from tools.xgboost_eval import evaluate_xgboost_robust
        
        # Evaluiere das Modell
        metrics = evaluate_xgboost_robust(model_dict, X_test, y_test, feature_names)
        
        return metrics
    except Exception as e:
        logger.error(f"Fehler bei der Modellevaluierung: {e}")
        logger.error(traceback.format_exc())
        return None

def save_model(model_dict, output_name=None):
    """
    Speichert das trainierte Modell.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        output_name: Optionaler Name für die Ausgabedatei
        
    Returns:
        Pfad zur gespeicherten Modelldatei oder None bei Fehler
    """
    logger.info("Speichere trainiertes Modell...")
    
    try:
        # Generiere Dateinamen
        if not output_name:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_name = f"xgboost_new_{timestamp}"
        
        # Sicherstellen, dass das Ausgabeverzeichnis existiert
        models_dir = os.path.join(ROOT_DIR, "experiments", "models")
        os.makedirs(models_dir, exist_ok=True)
        
        # Speichere Modell
        model_path = os.path.join(models_dir, f"{output_name}.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(model_dict, f)
        
        # Speichere Feature-Namen separat
        if 'feature_names' in model_dict:
            feature_path = os.path.join(models_dir, f"{output_name}_features.txt")
            with open(feature_path, 'w') as f:
                f.write('\n'.join(model_dict['feature_names']))
        
        logger.info(f"Modell gespeichert: {model_path}")
        return model_path
    except Exception as e:
        logger.error(f"Fehler beim Speichern des Modells: {e}")
        logger.error(traceback.format_exc())
        return None

def log_metrics(metrics, model_name):
    """
    Protokolliert die Metriken in metrics.log.
    
    Args:
        metrics: Dictionary mit Evaluationsmetriken
        model_name: Name des Modells
    """
    try:
        # Importiere metrics_logger
        from src.metrics_logger import log_model_metrics
        
        # Erstelle Dataset-Info
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_info = {
            "dataset_name": "poker_training_data",
            "train_type": "retrain_xgboost",
            "timestamp": timestamp
        }
        
        # Füge Trainingsinformationen hinzu
        metrics["training_method"] = "retrain_with_current_features"
        metrics["model_type"] = "xgboost_new"
        
        # Logge die Metriken
        log_model_metrics(
            model_name=f"XGBoost_New_{os.path.basename(model_name)}",
            metrics=metrics,
            dataset_info=dataset_info,
            tags={"model_type": "classification", "algorithm": "xgboost", "training": "new"}
        )
        
        logger.info(f"Metriken in metrics.log protokolliert")
    except Exception as e:
        logger.warning(f"Metriken konnten nicht protokolliert werden: {e}")
        logger.debug(traceback.format_exc())

def main():
    """Hauptfunktion zum Training eines neuen XGBoost-Modells."""
    # Parse Kommandozeilenparameter
    args = parse_args()
    setup_logging(args.debug)
    
    logger.info("=== XGBoost-Modell Neutraining ===")
    
    # Lade Referenzmodell, falls angegeben
    reference_model = None
    if args.reference:
        reference_model = load_model(args.reference)
    elif args.reference is None:
        # Versuche, das neueste Modell zu laden, aber fahre auch fort, wenn keines gefunden wird
        latest_model_path = get_latest_model("xgboost")
        if latest_model_path:
            reference_model = load_model(latest_model_path)
    
    # Bereite Trainingsdaten vor
    X_train, y_train, X_test, y_test, feature_names = prepare_training_data()
    if X_train is None:
        return
    
    # Bestimme Modellparameter
    params = get_model_parameters(reference_model, args.params)
    
    # Trainiere Modell
    model_dict = train_xgboost_model(X_train, y_train, params, feature_names)
    if model_dict is None:
        return
    
    # Evaluiere Modell
    metrics = evaluate_model(model_dict, X_test, y_test, feature_names)
    
    # Speichere Modell
    output_name = args.output if args.output else None
    model_path = save_model(model_dict, output_name)
    
    # Protokolliere Metriken
    if metrics and model_path:
        log_metrics(metrics, os.path.basename(model_path))
    
    # Zusammenfassung
    logger.info("=== XGBoost-Modell Neutraining abgeschlossen ===")
    if metrics and 'accuracy' in metrics:
        logger.info(f"Test Accuracy: {metrics['accuracy']:.4f}")
    if model_path:
        logger.info(f"Modell gespeichert: {model_path}")

if __name__ == "__main__":
    main()
