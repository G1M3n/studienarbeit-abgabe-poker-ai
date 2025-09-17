#!/usr/bin/env python3

"""
Skript zum Untersuchen der Struktur eines gespeicherten Modells.
"""

import os
import sys
import pickle
import joblib

# Pfade konfigurieren
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                          "poker-algorithms", "experiments", "models")

def inspect_model(model_path):
    """
    Untersucht ein Modell und gibt Informationen über dessen Struktur aus.
    """
    print(f"Untersuche Modell: {os.path.basename(model_path)}")
    
    try:
        # Versuche, das Modell mit pickle zu laden
        print("Versuche Laden mit pickle...")
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        print(f"Modelltyp: {type(model)}")
        
        # Wenn es sich um ein Dictionary handelt, untersuche die Schlüssel
        if isinstance(model, dict):
            print("Modell ist ein Dictionary mit folgenden Schlüsseln:")
            for key in model.keys():
                print(f"  - {key}: {type(model[key])}")
                
            # Zeige mehr Details für bestimmte Schlüssel
            if 'model' in model:
                print(f"\nModell-Typ: {type(model['model'])}")
                if hasattr(model['model'], 'classes_'):
                    print(f"Klassen: {model['model'].classes_}")
                if hasattr(model['model'], 'coef_'):
                    print(f"Koeffizienten-Shape: {model['model'].coef_.shape}")
                    
            if 'scaler' in model:
                print(f"\nScaler-Typ: {type(model['scaler'])}")
                if hasattr(model['scaler'], 'n_features_in_'):
                    print(f"Anzahl der Features im Scaler: {model['scaler'].n_features_in_}")
                    
            if 'feature_names' in model:
                print(f"\nAnzahl der Feature-Namen: {len(model['feature_names'])}")
                print(f"Erste 5 Feature-Namen: {model['feature_names'][:5]}")
        else:
            # Wenn es sich direkt um ein Modell handelt
            print("Modell-Eigenschaften:")
            for attr in dir(model):
                if not attr.startswith('__') and not callable(getattr(model, attr)):
                    try:
                        value = getattr(model, attr)
                        print(f"  - {attr}: {type(value)}")
                    except Exception as e:
                        print(f"  - {attr}: <Konnte nicht geladen werden: {e}>")
    
    except Exception as e:
        print(f"Fehler beim Laden des Modells mit pickle: {e}")
        
        try:
            # Versuche, das Modell mit joblib zu laden
            print("\nVersuche Laden mit joblib...")
            model = joblib.load(model_path)
            
            print(f"Modelltyp: {type(model)}")
            # Weitere Analyse wie oben...
            
        except Exception as e:
            print(f"Fehler beim Laden des Modells mit joblib: {e}")

def main():
    """Hauptfunktion"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Poker Modell Inspektor")
    parser.add_argument('--model', type=str, required=True,
                       help='Name oder Pfad des zu untersuchenden Modells')
    
    args = parser.parse_args()
    
    # Überprüfe, ob ein vollständiger Pfad oder nur ein Name gegeben wurde
    if os.path.exists(args.model):
        model_path = args.model
    else:
        # Suche nach Modellen mit dem gegebenen Namen/Muster
        models = [f for f in os.listdir(MODEL_DIR) if args.model in f]
        if not models:
            print(f"Keine Modelle gefunden, die '{args.model}' enthalten.")
            return
        
        # Neuestes Modell wählen
        models.sort(key=lambda f: os.path.getctime(os.path.join(MODEL_DIR, f)))
        model_path = os.path.join(MODEL_DIR, models[-1])
        print(f"Verwende neuestes Modell: {os.path.basename(model_path)}")
    
    inspect_model(model_path)

if __name__ == "__main__":
    main()
