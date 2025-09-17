"""
Logistische Regressionsmodellimplementierung für Poker-Daten.

Dieses Modul enthält Funktionen zum Training, Evaluation, Hyperparameter-Tuning
und Analyse von logistischen Regressionsmodellen für Poker-Entscheidungen.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
import json  # neu für Metadatenpersistenz

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.preprocessing import StandardScaler
# Import der zentralisierten Feature-Synchronisierung
from ..utils.feature_sync import synchronize_features

# Neue Importe für Speichern/Laden
import os
import hashlib
from datetime import datetime
from joblib import dump as joblib_dump, load as joblib_load
import pickle

logger = logging.getLogger(__name__)


def train_logistic_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: Optional[dict] = None,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Trainiert ein logistisches Regressionsmodell auf den gegebenen Trainingsdaten.

    Args:
        X_train: Feature-Matrix der Trainingsdaten
        y_train: Zielvektor der Trainingsdaten
        params: Optionale Parameter für das Modell
        feature_names: Optionale Liste der Feature-Namen (wichtig für Feature-Synchronisierung)

    Returns:
        Dictionary mit trainiertem Modell und Scaler

    Raises:
        ValueError: Bei Problemen während des Trainings
    """
    logger.info("Training logistic regression model...")

    # Default parameters
    default_params = {
        "max_iter": 1000,
        "random_state": 42,
        # Wechsel auf lbfgs für stabileres Multi-Class Handling (auto erkennt multinomial)
        "solver": "lbfgs",
        "multi_class": "auto",
        "C": 1.0,
        "class_weight": "balanced",
    }

    # Sicherstellen, dass nur gültige Parameter an LogisticRegression übergeben werden
    if params:
        # Filter out any non-LogisticRegression parameters
        valid_params = {
            k: v for k, v in params.items() if k not in ["enabled"]
        }
        default_params.update(valid_params)

    logger.info(f"Model parameters: {default_params}")

    try:
        # Robuste Datentyp-Behandlung und NaN-Behandlung
        logger.info(f"Original X_train shape: {X_train.shape}")
        logger.info(f"X_train dtype: {X_train.dtype}")
        
        # Stelle sicher, dass X_train ein numpy array ist und konvertiere alle Spalten zu numerischen Werten
        if not isinstance(X_train, np.ndarray):
            X_train = np.array(X_train)
        
        # Behandle gemischte Datentypen
        try:
            # Versuche direkte Konvertierung zu float64
            X_train_float = X_train.astype(np.float64)
        except (ValueError, TypeError) as e:
            logger.warning(f"Direkte float64-Konvertierung fehlgeschlagen: {e}")
            # Falls das fehlschlägt, gehe spaltenweise vor
            X_train_float = np.zeros((X_train.shape[0], X_train.shape[1]), dtype=np.float64)
            for i in range(X_train.shape[1]):
                try:
                    col_data = pd.to_numeric(X_train[:, i], errors='coerce')
                    X_train_float[:, i] = col_data.fillna(0.0).values
                except Exception as col_error:
                    logger.warning(f"Spalte {i} konnte nicht konvertiert werden: {col_error}, setze auf 0")
                    X_train_float[:, i] = 0.0
        
        # Jetzt können wir sicher NaN-Behandlung durchführen
        nan_count = np.isnan(X_train_float).sum()
        logger.info(f"NaN count in X_train_float: {nan_count}")
        
        # Ersetze alle NaN, inf und -inf Werte
        X_train_clean = np.nan_to_num(X_train_float, nan=0.0, posinf=1e10, neginf=-1e10)
        
        # Zusätzliche Prüfung und Bereinigung
        if np.isnan(X_train_clean).any() or np.isinf(X_train_clean).any():
            logger.warning("Noch immer NaN/inf Werte gefunden, verwende erweiterte Bereinigung")
            mask = np.isnan(X_train_clean) | np.isinf(X_train_clean)
            X_train_clean[mask] = 0.0
        
        logger.info(f"Bereinigte X_train shape: {X_train_clean.shape}")
        logger.info(f"Finale NaN count: {np.isnan(X_train_clean).sum()}")
        logger.info(f"Finale inf count: {np.isinf(X_train_clean).sum()}")

        # Label-Behandlung - bleibe bei ursprünglichen Labels falls sie kategorisch sind
        if hasattr(y_train, 'dtype') and np.issubdtype(y_train.dtype, np.number):
            try:
                y_train_numeric = np.asarray(y_train, dtype=float)
                if np.isnan(y_train_numeric).any():
                    raise ValueError(
                        "NaN-Werte in Labels gefunden, diese müssen vor dem Training behandelt werden"
                    )
            except (TypeError, ValueError) as e:
                logger.warning(
                    f"Konnte NaN-Check für Labels nicht durchführen: {e}"
                )

        # Scale features for logistic regression
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_clean)
        
        # Prüfe skalierte Daten
        if np.isnan(X_train_scaled).any() or np.isinf(X_train_scaled).any():
            logger.warning("NaN/inf nach Skalierung gefunden, bereinige erneut")
            X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=1e10, neginf=-1e10)

        # Initialize and train model
        model = LogisticRegression(**default_params)
        model.fit(X_train_scaled, y_train)
    except Exception as e:
        logger.error(f"Error during model training: {e}")
        raise ValueError(f"Failed to train logistic regression model: {e}")

    # Training statistics
    train_accuracy = model.score(X_train_scaled, y_train)

    logger.info("Training completed!")
    logger.info(f"Training accuracy: {train_accuracy:.4f}")
    logger.info(f"Number of features: {X_train.shape[1]}")
    logger.info(f"Number of training samples: {X_train.shape[0]}")

    # Feature importance
    feature_importance = None
    try:
        # Get feature importance (coefficients)
        feature_importance = (
            np.abs(model.coef_[0])
            if model.coef_.ndim > 1
            else np.abs(model.coef_)
        )
        top_features_idx = np.argsort(feature_importance)[-10:][::-1]

        logger.info(
            "Top 10 most important features (by coefficient magnitude):"
        )
        for i, idx in enumerate(top_features_idx):
            logger.info(
                f"  {i+1}. Feature {idx}: {feature_importance[idx]:.4f}"
            )
    except Exception as e:
        logger.warning(f"Could not calculate feature importance: {e}")

    # Speichere die Feature-Namen für spätere Synchronisierung
    if feature_names is None:
        # Wenn keine Feature-Namen übergeben wurden, erzeuge numerische Namen
        feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

    return {
        "model": model,
        "scaler": scaler,
        "training_accuracy": train_accuracy,
        "feature_importance": feature_importance,
        "parameters": default_params,
        "feature_names": feature_names,  # Feature-Namen speichern
    }


def _align_and_scale_logistic(
    model_dict: Dict[str, Any],
    X_test: np.ndarray,
    feature_names_test: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Interne Hilfsfunktion: einmalige Feature-Synchronisierung + Skalierung.

    Gibt die skalierte Matrix sowie die (trainierten) Feature-Namen zurück.
    Verhindert doppelte Synchronisations-Logs bei evaluate().
    """
    model = model_dict["model"]
    scaler = model_dict["scaler"]
    feature_names_train = model_dict.get("feature_names") or []
    expected_features = getattr(scaler, "n_features_in_", X_test.shape[1])

    # Synchronisierung nur falls Trainingsnamen existieren
    if feature_names_train:
        if feature_names_test is None:
            feature_names_test = [f"feature_{i}" for i in range(X_test.shape[1])]
        elif len(feature_names_test) != X_test.shape[1]:
            logger.warning(
                "Feature-Namen-Länge (%d) stimmt nicht mit X_test-Spalten (%d) überein. Passe Namen an.",
                len(feature_names_test), X_test.shape[1]
            )
            if len(feature_names_test) > X_test.shape[1]:
                feature_names_test = feature_names_test[: X_test.shape[1]]
            else:
                feature_names_test = feature_names_test + [
                    f"feature_{i}" for i in range(X_test.shape[1] - len(feature_names_test))
                ]
        logger.debug("Synchronisiere Features (einmalig)")
        X_test, synced_names = synchronize_features(
            X_test, feature_names_test, feature_names_train
        )
        feature_names_effective = synced_names
    else:
        feature_names_effective = feature_names_test or [
            f"feature_{i}" for i in range(X_test.shape[1])
        ]

    # NaN/Inf Bereinigung
    X_test_float = X_test.astype(np.float64)
    X_clean = np.nan_to_num(X_test_float, nan=0.0, posinf=1e10, neginf=-1e10)
    if np.isnan(X_clean).any() or np.isinf(X_clean).any():
        mask = np.isnan(X_clean) | np.isinf(X_clean)
        X_clean[mask] = 0.0

    # Dimension sicherstellen
    if X_clean.shape[1] != expected_features:
        logger.warning(
            "Mismatch nach Alignment: expected=%d got=%d – passe Dimension an.",
            expected_features, X_clean.shape[1]
        )
        if X_clean.shape[1] > expected_features:
            X_clean = X_clean[:, :expected_features]
        else:
            pad = np.zeros((X_clean.shape[0], expected_features - X_clean.shape[1]))
            X_clean = np.hstack([X_clean, pad])

    # Skalieren
    X_scaled = scaler.transform(X_clean)
    return X_scaled, feature_names_effective


def predict_logistic(
    model_dict: Dict[str, Any],
    X_test: np.ndarray,
    feature_names_test: Optional[List[str]] = None,
) -> np.ndarray:
    """Vorhersage ohne doppelte Synchronisierung."""
    model = model_dict["model"]
    X_scaled, _ = _align_and_scale_logistic(model_dict, X_test, feature_names_test)
    return model.predict(X_scaled)


def predict_logistic_proba(
    model_dict: Dict[str, Any],
    X_test: np.ndarray,
    feature_names_test: Optional[List[str]] = None,
) -> np.ndarray:
    """Wahrscheinlichkeitsvorhersagen (einmalige Alignment-Pipeline)."""
    model = model_dict["model"]
    X_scaled, _ = _align_and_scale_logistic(model_dict, X_test, feature_names_test)
    try:
        return model.predict_proba(X_scaled)
    except Exception as e:
        logger.error(f"Error during probability prediction: {e}")
        raise ValueError(f"Failed to make probability predictions: {e}")


def evaluate_logistic(
    model_dict: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names_test: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Bewertet das logistische Regressionsmodell auf Testdaten.

    Args:
        model_dict: Dictionary mit Modell und Scaler
        X_test: Feature-Matrix der Testdaten
        y_test: Wahre Labels der Testdaten
        feature_names_test: Optionale Liste der Feature-Namen für X_test

    Returns:
        Dictionary mit Evaluationsmetriken

    Raises:
        ValueError: Bei Problemen während der Evaluation
    """
    logger.info("Evaluating logistic regression model...")
    
    # Dictionary für Metriken erstellen
    metrics = {}
    
    # Einmalige Vorbereitung (Alignment + Skalierung)
    try:
        X_scaled, _ = _align_and_scale_logistic(model_dict, X_test, feature_names_test)
        model = model_dict["model"]
        y_pred = model.predict(X_scaled)
        try:
            probas = model.predict_proba(X_scaled)
            logger.debug(
                "Probability prediction successful, shape: %s",
                getattr(probas, "shape", None),
            )
        except Exception as proba_error:
            probas = None
            logger.warning(
                "Probability prediction failed, but continuing: %s",
                proba_error,
            )
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise ValueError(f"Failed to make predictions: {e}")
    
    # Metriken berechnen mit Fehlerbehandlung
    try:
        # Grundlegende Metriken
        metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
        metrics["precision"] = float(precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ))
        metrics["recall"] = float(recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        ))
        metrics["f1_score"] = float(f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        ))
        
        # Einzigartige Klassen bestimmen ohne numpy
        if hasattr(y_test, 'tolist'):
            unique_classes = list(set(y_test.tolist()))
        else:
            unique_classes = list(set(y_test))
            
        unique_class_count = len(unique_classes)
        logger.debug(f"Unique classes: {unique_classes}, count: {unique_class_count}")
        
        # Anzahl der einzigartigen Klassen zu Metriken hinzufügen
        metrics["num_unique_classes"] = float(unique_class_count)
        
        # Für binäre Klassifikation zusätzliche Metriken
        if unique_class_count == 2:
            logger.info("Binary classification detected, calculating additional metrics")
            metrics["precision_binary"] = float(precision_score(
                y_test, y_pred, zero_division=0
            ))
            metrics["recall_binary"] = float(recall_score(
                y_test, y_pred, zero_division=0
            ))
            metrics["f1_binary"] = float(f1_score(y_test, y_pred, zero_division=0))
    
    except Exception as e:
        logger.warning(f"Could not calculate some metrics: {e}")
        # Fallback zur Genauigkeit, wenn andere Metriken fehlschlagen
        try:
            metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
        except Exception as acc_error:
            logger.error(f"Even accuracy calculation failed: {acc_error}")
            metrics["accuracy"] = 0.0
    
    # Ergebnisse protokollieren
    logger.info("Evaluation Results:")
    for metric, value in metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    
    # Detaillierter Klassifikationsbericht
    logger.info("\nDetailed Classification Report:")
    try:
        report = classification_report(y_test, y_pred, zero_division=0)
        logger.info(report)
    except Exception as e:
        logger.warning(f"Could not generate detailed classification report: {e}")
    
    return metrics


def get_logistic_feature_importance(
    model_dict: Dict[str, Any], feature_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Extrahiert Feature-Wichtigkeiten aus dem logistischen Regressionsmodell.

    Args:
        model_dict: Dictionary mit trainiertem Modell
        feature_names: Optional list of feature names

    Returns:
        Dictionary mit Feature-Wichtigkeiten

    Raises:
        ValueError: Wenn Feature-Wichtigkeiten nicht extrahiert werden können
    """
    model = model_dict["model"]

    # Get coefficients (feature importance)
    if hasattr(model, "coef_"):
        coefficients = model.coef_[0] if model.coef_.ndim > 1 else model.coef_

        # Use absolute values for importance
        importance_values = np.abs(coefficients)

        if feature_names and len(feature_names) == len(importance_values):
            importance_dict = dict(zip(feature_names, importance_values))
        else:
            importance_dict = {
                f"feature_{i}": importance_values[i]
                for i in range(len(importance_values))
            }

        # Sort by importance
        importance_dict = dict(
            sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        )

        return importance_dict
    else:
        logger.warning("Model does not have coefficient information")
        raise ValueError(
            "Cannot extract feature importance: model does not have coefficients"
        )


def cross_validate_logistic(
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int = 5,
    params: Optional[dict] = None,
) -> Dict[str, Any]:
    """
    Führt Kreuzvalidierung für das logistische Regressionsmodell durch.

    Args:
        X: Feature-Matrix
        y: Zielvektor
        cv_folds: Anzahl der Folds für Kreuzvalidierung
        params: Modellparameter

    Returns:
        Dictionary mit Kreuzvalidierungsergebnissen

    Raises:
        ValueError: Bei Problemen während der Kreuzvalidierung
    """
    logger.info(f"Performing {cv_folds}-fold cross-validation...")

    # Default parameters
    default_params = {
        "max_iter": 1000,
        "random_state": 42,
        "solver": "liblinear",
        "C": 1.0,
        "class_weight": "balanced",
    }

    if params:
        default_params.update(params)

    # Create model
    model = LogisticRegression(**default_params)
    scaler = StandardScaler()

    # Scale features
    X_scaled = scaler.fit_transform(X)

    # Stratified cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # Calculate cross-validation scores
    cv_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="accuracy")

    results = {
        "cv_scores": cv_scores,
        "mean_cv_score": cv_scores.mean(),
        "std_cv_score": cv_scores.std(),
        "cv_folds": cv_folds,
    }

    logger.info("Cross-validation results:")
    logger.info(
        f"  Mean accuracy: {results['mean_cv_score']:.4f} (+/- {results['std_cv_score']*2:.4f})"
    )
    logger.info(f"  Individual fold scores: {cv_scores}")

    return results


def tune_logistic_hyperparameters(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Hyperparameter-Tuning für logistische Regression.

    Args:
        X_train: Trainingsfeatures
        y_train: Trainingslabels
        X_val: Validierungsfeatures (optional)
        y_val: Validierungslabels (optional)

    Returns:
        Dictionary mit besten Parametern und Modell

    Raises:
        ValueError: Bei Problemen während des Hyperparameter-Tunings
    """
    logger.info("Tuning hyperparameters for logistic regression...")

    # Parameter grid
    param_grid = {
        "C": [0.1, 1.0, 10.0, 100.0],
        "solver": ["liblinear", "lbfgs"],
        "class_weight": [None, "balanced"],
        "max_iter": [1000, 2000],
    }

    # Create model
    model = LogisticRegression(random_state=42)
    scaler = StandardScaler()

    # Scale features
    X_train_scaled = scaler.fit_transform(X_train)

    # Grid search with cross-validation
    grid_search = GridSearchCV(
        model, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1
    )

    grid_search.fit(X_train_scaled, y_train)

    logger.info(f"Best parameters: {grid_search.best_params_}")
    logger.info(f"Best cross-validation score: {grid_search.best_score_:.4f}")

    # Train final model with best parameters
    best_model_dict = train_logistic_model(
        X_train, y_train, grid_search.best_params_
    )

    # Evaluate on validation set if provided
    if X_val is not None and y_val is not None:
        val_metrics = evaluate_logistic(best_model_dict, X_val, y_val)
        best_model_dict["validation_metrics"] = val_metrics

    best_model_dict["best_params"] = grid_search.best_params_
    best_model_dict["best_cv_score"] = grid_search.best_score_

    return best_model_dict


# Entfernt - Beispielcode zu Testzwecken ist für die Modulverwendung nicht nötig


# ------------------------------------------------------------
# Speichern/Laden für Logistic Regression Modelle
# ------------------------------------------------------------

def _compute_feature_hash(feature_names: List[str]) -> str:
    if not feature_names:
        return ""
    return hashlib.sha256("\n".join(feature_names).encode('utf-8')).hexdigest()


def save_logistic_model(model_dict: Dict[str, Any], path: str) -> str:
    """Speichert Modell + Scaler + Feature-Namen atomar.

    Erstellt zusätzlich eine JSON-Metadatendatei mit Feature-Namen & Timestamp.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    base, _ = os.path.splitext(path)
    model_path = base + '.pkl'
    meta_path = base + '.meta.json'
    payload = {
        'model': model_dict['model'],
        'scaler': model_dict['scaler'],
        'feature_names': model_dict.get('feature_names', []),
        'parameters': model_dict.get('parameters', {}),
    }
    joblib_dump(payload, model_path)
    meta = {
        'feature_names': payload['feature_names'],
        'feature_hash': _compute_feature_hash(payload['feature_names']),
        'saved_at': datetime.utcnow().isoformat(),
        'model_type': 'logistic_regression'
    }
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Logistic Modell gespeichert unter {model_path} (+ Meta)")
    return model_path


def load_logistic_model(path: str, expected_feature_names: Optional[List[str]] = None, strict: bool = False) -> Dict[str, Any]:
    """Lädt Modell + Scaler + Feature-Namen.

    Erwartet Pfad ohne/mit .pkl Endung.
    """
    base, ext = os.path.splitext(path)
    if ext != '.pkl':
        path = base + '.pkl'
    payload = joblib_load(path)
    if not isinstance(payload, dict) or 'model' not in payload:
        raise ValueError('Ungültiges LogReg Modell-Artifact')
    feat_names = payload.get('feature_names', [])
    logger.info(f"Logistic Modell geladen: {path} (Features={len(feat_names)})")
    # Meta prüfen falls vorhanden
    try:
        base2, _ = os.path.splitext(path)
        meta_path = base2 + '.meta.json'
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            stored_hash = meta.get('feature_hash')
            recomputed = _compute_feature_hash(feat_names)
            if stored_hash and stored_hash != recomputed:
                logger.warning("Feature-Hash Mismatch: stored=%s recomputed=%s", stored_hash, recomputed)
                if strict:
                    raise ValueError("Feature-Hash Mismatch beim Laden des Logistic Modells")
            if expected_feature_names:
                expected_hash = _compute_feature_hash(expected_feature_names)
                if expected_hash != stored_hash:
                    logger.warning("Expected Feature-Set Hash weicht ab (expected=%s stored=%s)", expected_hash, stored_hash)
                    if strict:
                        raise ValueError("Expected Feature-Set Hash mismatch (strict mode)")
    except Exception as e:
        logger.debug(f"Meta-Prüfung fehlgeschlagen oder nicht möglich: {e}")
    return {
        'model': payload['model'],
        'scaler': payload['scaler'],
        'feature_names': feat_names,
        'parameters': payload.get('parameters', {})
    }


__all__ = [
    'train_logistic_model', 'predict_logistic', 'predict_logistic_proba',
    'evaluate_logistic', 'save_logistic_model', 'load_logistic_model'
]
