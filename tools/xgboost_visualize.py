#!/usr/bin/env python3
"""
Visualisierung der XGBoost-Modellauswertung und Feature-Analyse.

Dieses Skript erstellt Visualisierungen für:
1. Feature-Wichtigkeiten
2. Klassen-Verteilung
3. Vorhersageleistung (Confusion Matrix)
4. Feature-Dimensionsanalyse
"""

import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from datetime import datetime
import logging
import traceback
from tools.xgboost_introspect import (
    summarize_model,
    extract_feature_context,
    compare_model_and_current,
    generate_feature_report,
)

# Pfade konfigurieren
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Stelle sicher, dass das Projektwurzelverzeichnis importierbar ist
ROOT_DIR = os.path.dirname(BASE_DIR)
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
# Optional: tools-Verzeichnis für imports wie tools.xgboost_eval
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from src.utils.model_io import get_latest_model, load_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    """Kommandozeilenparameter parsen"""
    parser = argparse.ArgumentParser(description="XGBoost-Modell Visualisierung")
    parser.add_argument("--model", help="Spezifischer Modellpfad für die Visualisierung")
    parser.add_argument("--output", default="experiments/visualizations", help="Ausgabeverzeichnis für Visualisierungen")
    parser.add_argument("--top_n", type=int, default=20, help="Anzahl der Top-Features für die Visualisierung")
    parser.add_argument("--report", action="store_true", help="Generiere zusätzlich einen Feature-Introspektions-Report")
    return parser.parse_args()

# Hinweis: frühere lokale Wrapper für get_latest_model / load_model entfernt.
# Zentrale Implementierung: src.utils.model_io (vereinheitlicht; Dup-Reduktion)

def prepare_output_dir(output_dir):
    """Bereitet das Ausgabeverzeichnis vor."""
    # Erstelle Ausgabeverzeichnis, falls es nicht existiert
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Ausgabeverzeichnis: {output_dir}")
    return output_dir

def visualize_feature_importance(model_dict, output_dir, top_n=20):
    """
    Visualisiert die Feature-Wichtigkeiten des Modells.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        output_dir: Verzeichnis für die Ausgabe
        top_n: Anzahl der Top-Features für die Visualisierung
    """
    logger.info(f"Erstelle Feature-Importance-Visualisierung (Top {top_n})...")
    
    try:
        model = model_dict.get('model')
        if not hasattr(model, 'feature_importances_'):
            logger.warning("Modell hat keine feature_importances_-Eigenschaft")
            return False
        
        importances = model.feature_importances_
        
        # Feature-Namen extrahieren oder generieren
        if 'feature_names' in model_dict and len(model_dict['feature_names']) == len(importances):
            feature_names = model_dict['feature_names']
            logger.info("Verwende Feature-Namen aus dem Modell-Dictionary")
        else:
            logger.info("Generiere Feature-Namen")
            feature_names = [f"feature_{i}" for i in range(len(importances))]
        
        # Erstelle Paare von Feature-Namen und Wichtigkeiten
        feature_importance = list(zip(feature_names, importances))
        
        # Sortiere nach Wichtigkeit (absteigend)
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        # Nehme die Top-N Features
        top_features = feature_importance[:top_n]
        
        # Erstelle den Plot
        plt.figure(figsize=(12, 8))
        
        # Balkendiagramm
        features, importances = zip(*top_features)
        y_pos = np.arange(len(features))
        
        plt.barh(y_pos, importances, align='center')
        plt.yticks(y_pos, features)
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} XGBoost Feature Importances')
        plt.gca().invert_yaxis()  # Wichtigste Feature oben
        plt.tight_layout()
        
        # Speichere die Visualisierung
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(output_dir, f"xgboost_feature_importance_{timestamp}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"Feature-Importance-Plot gespeichert: {output_file}")
        
        # Textversion ausgeben
        logger.info("\nTop 10 wichtigste Features:")
        for i, (feature, importance) in enumerate(top_features[:10]):
            logger.info(f"{i+1}. {feature}: {importance:.4f}")
        
        return True
    except Exception as e:
        logger.error(f"Fehler bei der Feature-Importance-Visualisierung: {e}")
        logger.error(traceback.format_exc())
        return False

def visualize_feature_dimensions(model_dict, output_dir):
    """
    Visualisiert die Feature-Dimensionen und mögliche Unstimmigkeiten.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        output_dir: Verzeichnis für die Ausgabe
    """
    logger.info("Analysiere und visualisiere Feature-Dimensionen...")
    
    try:
        # Dimensionsinformationen sammeln
        dimensions = {}
        
        # Modell-Dimensionen
        model = model_dict.get('model')
        if hasattr(model, 'n_features_in_'):
            dimensions['n_features_in_'] = model.n_features_in_
        
        # Feature-Namen aus dem Dictionary
        if 'feature_names' in model_dict:
            dimensions['feature_names_count'] = len(model_dict['feature_names'])
        
        # Wenn XGBoost-Modell, Booster-Informationen holen
        if hasattr(model, 'get_booster'):
            try:
                booster = model.get_booster()
                # Unterstütze sowohl Eigenschaft als auch Methode je nach Version
                if hasattr(booster, 'feature_names'):
                    names = booster.feature_names if not callable(getattr(booster, 'feature_names')) else booster.feature_names()
                    if names is not None:
                        dimensions['booster_feature_names'] = len(names)
            except Exception:
                pass
        
        # Wenn keine Dimensionsinformationen vorhanden sind
        if not dimensions:
            logger.warning("Keine Feature-Dimensionsinformationen gefunden")
            return False
        
        # Erstelle Visualisierung
        plt.figure(figsize=(10, 6))
        
        # Balkendiagramm für Dimensionen
        labels = list(dimensions.keys())
        values = list(dimensions.values())
        
        # Farbgebung (grün wenn gleich, rot wenn unterschiedlich)
        if len(set(values)) == 1:  # Alle Werte gleich
            colors = ['green'] * len(values)
        else:
            colors = ['red'] * len(values)
        
        plt.bar(labels, values, color=colors)
        plt.ylabel('Anzahl Features')
        plt.title('Feature-Dimensionen im Modell')
        plt.xticks(rotation=45)
        
        # Füge Werte über den Balken hinzu
        for i, v in enumerate(values):
            plt.text(i, v + 0.1, str(v), ha='center')
        
        plt.tight_layout()
        
        # Speichere die Visualisierung
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(output_dir, f"feature_dimensions_{timestamp}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"Feature-Dimensions-Plot gespeichert: {output_file}")
        
        # Textausgabe
        logger.info("\nFeature-Dimensionsanalyse:")
        for key, value in dimensions.items():
            logger.info(f"{key}: {value}")
        
        # Prüfe auf Unstimmigkeiten
        if len(set(values)) > 1:
            logger.warning("UNSTIMMIGKEIT: Die Feature-Dimensionen sind nicht konsistent.")
        else:
            logger.info("Feature-Dimensionen sind konsistent.")
        
        return True
    except Exception as e:
        logger.error(f"Fehler bei der Feature-Dimensionsvisualisierung: {e}")
        logger.error(traceback.format_exc())
        return False

def prepare_data_and_evaluate(model_dict):
    """
    Bereitet Testdaten vor und evaluiert das Modell.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        
    Returns:
        Tuple (y_test, y_pred, classes) oder None bei Fehler
    """
    try:
        # Importiere Module
        from src.utils import load_config, get_data_path
        from src.features import prepare_features
        # Importiere robuste Vorhersage-Funktion aus tools.xgboost_eval statt veraltetem improved_xgboost_eval
        from tools.xgboost_eval import predict_xgboost_robust
        
        # Lade Konfiguration und Daten
        config = load_config("data_config")
        feature_path = get_data_path(config, 'features', config['files']['feature_data'])
        logger.info(f"Lade Feature-Daten aus {feature_path}")
        df = pd.read_csv(feature_path)
        
        # Teile Daten nach game_id auf
        from sklearn.model_selection import train_test_split
        game_ids = df['game_id'].unique()
        train_game_ids, test_game_ids = train_test_split(game_ids, test_size=0.2, random_state=42)
        test_data = df[df['game_id'].isin(test_game_ids)]
        
        # Features für Test erstellen
        X_test, y_test, feature_names = prepare_features(test_data, 'action', exclude_action_features=True)
        
        # Vorhersagen machen (robust mit Feature-Sync)
        y_pred = predict_xgboost_robust(model_dict, X_test, feature_names)
        
        # Label-Encoder verwenden, falls vorhanden
        if model_dict.get('label_encoder') is not None:
            label_encoder = model_dict['label_encoder']
            y_test_eval = label_encoder.transform(y_test)
            classes = label_encoder.classes_
        else:
            y_test_eval = y_test
            classes = np.unique(y_test)
        
        return y_test_eval, y_pred, classes
    except Exception as e:
        logger.error(f"Fehler bei der Datenvorbereitung und Evaluation: {e}")
        logger.error(traceback.format_exc())
        return None, None, None

def visualize_confusion_matrix(model_dict, output_dir):
    """
    Erstellt eine Visualisierung der Confusion Matrix.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        output_dir: Verzeichnis für die Ausgabe
        
    Returns:
        True bei Erfolg, False bei Fehler
    """
    logger.info("Erstelle Confusion Matrix Visualisierung...")
    
    try:
        # Daten vorbereiten und evaluieren
        y_test, y_pred, classes = prepare_data_and_evaluate(model_dict)
        if y_test is None:
            return False
        
        # Confusion Matrix berechnen
        cm = confusion_matrix(y_test, y_pred)
        
        # Plot erstellen
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes)
        plt.xlabel('Vorhergesagte Klasse')
        plt.ylabel('Tatsächliche Klasse')
        plt.title('Confusion Matrix - XGBoost')
        plt.tight_layout()
        
        # Speichere die Visualisierung
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(output_dir, f"confusion_matrix_{timestamp}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion Matrix gespeichert: {output_file}")
        
        return True
    except Exception as e:
        logger.error(f"Fehler bei der Confusion Matrix Visualisierung: {e}")
        logger.error(traceback.format_exc())
        return False

def visualize_class_distribution(model_dict, output_dir):
    """
    Visualisiert die Klassenverteilung der Vorhersagen im Vergleich zu den tatsächlichen Klassen.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        output_dir: Verzeichnis für die Ausgabe
        
    Returns:
        True bei Erfolg, False bei Fehler
    """
    logger.info("Erstelle Klassenverteilungs-Visualisierung...")
    
    try:
        # Daten vorbereiten und evaluieren
        y_test, y_pred, classes = prepare_data_and_evaluate(model_dict)
        if y_test is None:
            return False
        
        # Klassenverteilung berechnen
        test_counts = np.bincount(y_test, minlength=len(classes))
        pred_counts = np.bincount(y_pred, minlength=len(classes))
        
        # Verteilung in Prozent
        test_percent = test_counts / test_counts.sum() * 100
        pred_percent = pred_counts / pred_counts.sum() * 100
        
        # Plot erstellen
        plt.figure(figsize=(12, 6))
        
        # Erstelle ein Datenrahmen für nebeneinanderstehende Balken
        index = np.arange(len(classes))
        bar_width = 0.35
        
        plt.bar(index, test_percent, bar_width, label='Tatsächlich', color='blue', alpha=0.7)
        plt.bar(index + bar_width, pred_percent, bar_width, label='Vorhergesagt', color='orange', alpha=0.7)
        
        plt.xlabel('Klasse')
        plt.ylabel('Anteil (%)')
        plt.title('Verteilung der Klassen - Tatsächlich vs. Vorhergesagt')
        plt.xticks(index + bar_width/2, classes)
        plt.legend()
        plt.tight_layout()
        
        # Speichere die Visualisierung
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(output_dir, f"class_distribution_{timestamp}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"Klassenverteilungs-Plot gespeichert: {output_file}")
        
        return True
    except Exception as e:
        logger.error(f"Fehler bei der Klassenverteilungs-Visualisierung: {e}")
        logger.error(traceback.format_exc())
        return False

def generate_introspection_report(model_dict, output_dir):
    """Erstellt optional einen Markdown-Report zur Feature-Introspektion."""
    try:
        from src.utils import load_config, get_data_path
        config = load_config("data_config")
        feature_path = get_data_path(config, 'features', config['files']['feature_data'])
        if not os.path.exists(feature_path):
            logger.warning("Kein Feature-Datensatz gefunden (%s) – Report übersprungen", feature_path)
            return None
        df = pd.read_csv(feature_path)
        X, y, feature_cols = extract_feature_context(df, target='action')
        report_path = generate_feature_report(model_dict, feature_cols, X.shape, output_dir)
        return report_path
    except Exception:
        logger.error("Fehler beim Erstellen des Introspektions-Reports", exc_info=True)
        return None


def main():
    """Hauptfunktion für XGBoost-Modellvisualisierung."""
    # Parse Kommandozeilenparameter
    args = parse_args()
    
    logger.info("=== XGBoost-Modell Visualisierung ===")
    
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
    
    # Ausgabeverzeichnis vorbereiten
    output_dir = prepare_output_dir(args.output)
    
    # Visualisierungen erstellen
    results = []
    results.append(visualize_feature_importance(model_dict, output_dir, args.top_n))
    results.append(visualize_feature_dimensions(model_dict, output_dir))
    results.append(visualize_confusion_matrix(model_dict, output_dir))
    results.append(visualize_class_distribution(model_dict, output_dir))
    report_path = None
    if args.report:
        report_path = generate_introspection_report(model_dict, output_dir)
    
    # Zusammenfassung
    success_count = sum(1 for r in results if r)
    logger.info(f"\nVisualisierung abgeschlossen: {success_count} von {len(results)} Visualisierungen erfolgreich erstellt.")
    if report_path:
        logger.info(f"Feature-Report: {report_path}")
    logger.info(f"Ausgabeverzeichnis: {output_dir}")
    
if __name__ == "__main__":
    main()
