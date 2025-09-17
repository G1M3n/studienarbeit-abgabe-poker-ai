"""
XGBoost-Modellimplementierung für Poker-Daten.

Dieses Modul enthält Funktionen zum Training, Evaluation, Hyperparameter-Tuning
und Speichern/Laden von XGBoost-Modellen für Poker-Daten.
"""

import os
import pickle
import json  # neu
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
import hashlib

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

import logging
logger = logging.getLogger(__name__)

# Importiere den Metrik-Logger und zentralisierte Feature-Synchronisierung
from ..metrics_logger import log_model_metrics  # noqa: E402
from ..utils.feature_sync import synchronize_features


def _get_expected_feature_count(model_dict: Dict[str, Any]) -> int:
    """Bestimmt die erwartete Feature-Anzahl des Modells.
    Priorität: model.n_features_in_ > gespeicherte 'n_features' > Länge der gespeicherten Feature-Namen.
    """
    try:
        model = model_dict.get('model')
        if model is not None and hasattr(model, 'n_features_in_'):
            return int(getattr(model, 'n_features_in_', -1))
    except Exception:
        pass
    try:
        if 'n_features' in model_dict and isinstance(model_dict['n_features'], int):
            return int(model_dict['n_features'])
    except Exception:
        pass
    try:
        if 'feature_names' in model_dict and isinstance(model_dict['feature_names'], list):
            return int(len(model_dict['feature_names']))
    except Exception:
        pass
    return -1


def _ensure_feature_names_length(names: Optional[List[str]], expected: int) -> List[str]:
    """Stellt sicher, dass die Liste der Feature-Namen genau 'expected' Elemente hat.
    Kürzt oder füllt mit Platzhaltern auf und protokolliert die Anpassungen.
    """
    if names is None:
        names = []
    names = [str(c).strip() for c in list(names)]
    if expected <= 0:
        return names
    if len(names) == expected:
        return names
    if len(names) > expected:
        logger.warning("Feature-Namen länger als erwartet (%d > %d). Trunkiere Namen.", len(names), expected)
        return names[:expected]
    # len(names) < expected
    logger.warning("Feature-Namen kürzer als erwartet (%d < %d). Ergänze Platzhalter.", len(names), expected)
    start = len(names)
    names.extend([f"feature_{i}" for i in range(start, expected)])
    return names


def _compute_feature_hash(feature_names: List[str]) -> str:
    """Berechnet einen stabilen Hash über die Feature-Namen für Reproduzierbarkeit."""
    if not feature_names:
        return ""
    joined = "\n".join(str(f) for f in feature_names)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def train_xgboost_model(X_train: np.ndarray, y_train: np.ndarray, params: dict = None, feature_names: List[str] = None) -> Dict[str, Any]:
    """
    Trainiert ein XGBoost-Modell auf den bereitgestellten Trainingsdaten.
    
    Args:
        X_train: Feature-Matrix der Trainingsdaten
        y_train: Zielvektor der Trainingsdaten
        params: Optionale Parameter für das XGBoost-Modell
        feature_names: Optionale Liste der Feature-Namen
    
    Returns:
        Dictionary mit trainiertem Modell und Metadaten
        
    Raises:
        ValueError: Bei Problemen während des Trainings
    """
    logger.info("Training XGBoost model...")
    
    # Default parameters optimized for poker data
    default_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
    'tree_method': 'hist',
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 1
    }
    
    if params:
        default_params.update(params)
    
    logger.info(f"Model parameters: {default_params}")

    # Label-Encoding für String-Labels
    label_encoder = None
    try:
        if y_train.dtype.kind in {'U', 'S', 'O'}:
            label_encoder = LabelEncoder()
            y_train_encoded = label_encoder.fit_transform(y_train)
        else:
            y_train_encoded = y_train
    except Exception as e:
        logger.error(f"Error encoding labels: {e}")
        raise ValueError(f"Failed to encode labels: {e}")

    # Handle multi-class classification
    unique_classes = np.unique(y_train_encoded)
    if len(unique_classes) > 2:
        default_params['objective'] = 'multi:softprob'
        default_params['num_class'] = len(unique_classes)
        default_params['eval_metric'] = 'mlogloss'

    # Initialize XGBoost model
    model = xgb.XGBClassifier(**default_params)

    try:
        # Train the model
        model.fit(X_train, y_train_encoded)

        # Training statistics
        train_predictions = model.predict(X_train)
        train_accuracy = accuracy_score(y_train_encoded, train_predictions)
        
        logger.info(f"Training completed!")
        logger.info(f"Training accuracy: {train_accuracy:.4f}")
        logger.info(f"Number of features: {X_train.shape[1]}")
        logger.info(f"Number of training samples: {X_train.shape[0]}")
        logger.info(f"Number of classes: {len(unique_classes)}")
    except Exception as e:
        logger.error(f"Error during model training: {e}")
        raise ValueError(f"Failed to train XGBoost model: {e}")
    
    result_dict = {
        'model': model,
        'label_encoder': label_encoder,
        'train_accuracy': train_accuracy,
        'params': default_params,
        'classes': label_encoder.classes_ if label_encoder is not None else np.unique(y_train),
        'n_features': int(X_train.shape[1]),
    }

    try:
        expected = int(X_train.shape[1])
        corrected_names = _ensure_feature_names_length(feature_names, expected) if feature_names is not None else [f'feature_{i}' for i in range(expected)]
        if feature_names is not None and len(feature_names) != expected:
            logger.warning(
                "Anzahl der übergebenen Feature-Namen (%d) stimmt nicht mit Trainings-Matrix (%d) überein. Korrigiere Namen.",
                len(feature_names), expected
            )
        result_dict['feature_names'] = corrected_names
        result_dict['feature_hash'] = _compute_feature_hash(corrected_names)
    except Exception as e:
        logger.warning(f"Konnte Feature-Namen/Hash nicht setzen: {e}")

    return result_dict


def _align_test_features(
    model_dict: Dict[str, Any],
    X: np.ndarray,
    feature_names_test: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Zentralisierte Ausrichtung für Vorhersage / Evaluation.

    Schritte:
    1. Erwartete Dimension bestimmen
    2. Falls Trainings-Feature-Namen vorhanden → synchronize_features anwenden
    3. Padding/Trunkierung nur einmal anwenden
    4. NaN/Inf säubern
    """
    expected = _get_expected_feature_count(model_dict)
    train_feature_names = model_dict.get('feature_names')

    # Namen generieren falls nicht übergeben
    if feature_names_test is None:
        feature_names_test = [f'feature_{i}' for i in range(X.shape[1])]

    # Falls Trainingsnamen existieren → Synchronisierung
    if train_feature_names:
        try:
            X, _ = synchronize_features(X, feature_names_test, train_feature_names)
        except Exception as e:
            logger.warning(f"Synchronisierung fehlgeschlagen, fahre ohne fort: {e}")
            # Fallback: nur sicherstellen dass Namen zur Matrixzahl passen
            if len(feature_names_test) != X.shape[1]:
                feature_names_test = _ensure_feature_names_length(feature_names_test, X.shape[1])
    else:
        # Sicherstellen dass Anzahl der Namen stimmt
        if len(feature_names_test) != X.shape[1]:
            feature_names_test = _ensure_feature_names_length(feature_names_test, X.shape[1])

    # Dimension erzwingen falls erwartet
    if expected > 0 and X.shape[1] != expected:
        logger.warning(
            "Feature-Dimension mismatch nach Alignment: expected=%d got=%d – wende einmalige Anpassung an.",
            expected, X.shape[1]
        )
        fixed = np.zeros((X.shape[0], expected))
        min_cols = min(X.shape[1], expected)
        fixed[:, :min_cols] = X[:, :min_cols]
        X = fixed

    # Numerische Säuberung
    X_clean = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)
    if np.isnan(X_clean).any() or np.isinf(X_clean).any():
        mask = np.isnan(X_clean) | np.isinf(X_clean)
        X_clean[mask] = 0.0

    return X_clean, (train_feature_names if train_feature_names else feature_names_test)


def predict_xgboost(model_dict: Dict[str, Any], X_test: np.ndarray, feature_names_test: List[str] = None) -> np.ndarray:
    """Vorhersagen mit vereinfachtem einmaligem Alignment."""
    model = model_dict['model']
    X_aligned, _ = _align_test_features(model_dict, X_test, feature_names_test)
    return model.predict(X_aligned)


def predict_xgboost_proba(model_dict: Dict[str, Any], X_test: np.ndarray, feature_names_test: List[str] = None) -> np.ndarray:
    """Wahrscheinlichkeitsvorhersagen mit einmaligem Alignment."""
    model = model_dict['model']
    X_aligned, _ = _align_test_features(model_dict, X_test, feature_names_test)
    return model.predict_proba(X_aligned)


def get_feature_importance(model_dict: Dict[str, Any], feature_names: List[str] = None) -> Dict[str, float]:
    """
    Extrahiert Feature-Importance-Werte aus dem trainierten XGBoost-Modell.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        feature_names: Optionale Liste mit Feature-Namen
    
    Returns:
        Dictionary mit Feature-Wichtigkeiten sortiert nach Wichtigkeit
    """
    model = model_dict['model']
    
    # Get feature importance
    importance_values = model.feature_importances_
    
    if feature_names and len(feature_names) == len(importance_values):
        importance_dict = dict(zip(feature_names, importance_values))
    else:
        importance_dict = {f'feature_{i}': importance_values[i] for i in range(len(importance_values))}
    
    # Sort by importance (descending)
    importance_dict = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
    
    print("Top 10 most important features:")
    for i, (feature, importance) in enumerate(list(importance_dict.items())[:10]):
        print(f"  {i+1}. {feature}: {importance:.4f}")
    
    return importance_dict


def evaluate_xgboost(model_dict: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray, feature_names_test: List[str] = None) -> Dict[str, float]:
    """
    Bewertet das XGBoost-Modell auf Testdaten.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        X_test: Feature-Matrix der Testdaten
        y_test: Wahre Labels der Testdaten
        feature_names_test: Optionale Liste der Feature-Namen in X_test
    
    Returns:
        Dictionary mit Evaluationsmetriken
        
    Raises:
        ValueError: Wenn die Evaluation fehlschlägt
    """
    logger.info("Evaluating XGBoost model...")

    metrics: Dict[str, Any] = {}

    try:
        model = model_dict['model']
        label_encoder = model_dict.get('label_encoder')
        X_aligned, _ = _align_test_features(model_dict, X_test, feature_names_test)

        # Labels ggf. encoden
        y_test_eval = y_test
        if label_encoder is not None:
            try:
                y_test_eval = label_encoder.transform(y_test)
            except Exception as e:
                logger.warning(f"Label-Encoding der Testlabels fehlgeschlagen: {e}. Verwende Original-Labels.")
                y_test_eval = y_test

        y_pred = model.predict(X_aligned)
        try:
            y_pred_proba = model.predict_proba(X_aligned)
        except Exception as e:
            logger.warning(f"Probability prediction failed: {e}")
            y_pred_proba = None
    except Exception as e:
        logger.error(f"Error preparing evaluation data: {e}")
        raise ValueError(f"Failed to prepare data for evaluation: {e}")

    # Metriken berechnen
    try:
        metrics['accuracy'] = float(accuracy_score(y_test_eval, y_pred))
        metrics['precision'] = float(precision_score(y_test_eval, y_pred, average='weighted', zero_division=0))
        metrics['recall'] = float(recall_score(y_test_eval, y_pred, average='weighted', zero_division=0))
        metrics['f1_score'] = float(f1_score(y_test_eval, y_pred, average='weighted', zero_division=0))

        unique_classes = np.unique(y_test_eval)
        metrics['num_unique_classes'] = int(len(unique_classes))
        if len(unique_classes) == 2:
            metrics['precision_binary'] = float(precision_score(y_test_eval, y_pred, zero_division=0))
            metrics['recall_binary'] = float(recall_score(y_test_eval, y_pred, zero_division=0))
            metrics['f1_binary'] = float(f1_score(y_test_eval, y_pred, zero_division=0))
    except Exception as e:
        logger.warning(f"Warning: Could not calculate some metrics: {e}")
        metrics['accuracy'] = float(accuracy_score(y_test_eval, y_pred))

    logger.info("Evaluation Results:")
    for metric, value in metrics.items():
        if isinstance(value, (int, float)):
            logger.info(f"  {metric}: {value:.4f}")
        else:
            logger.info(f"  {metric}: {value}")

    # Detaillierte Klassifikationsmetrik
    logger.info("\nDetailed Classification Report:")
    try:
        report = classification_report(y_test_eval, y_pred, zero_division=0)
        logger.info(report)
    except Exception as e:
        logger.warning(f"Could not generate detailed classification report: {e}")

    # Zusätzliche Diagnoseinformationen
    try:
        metrics['feature_count'] = int(X_aligned.shape[1])
        metrics['test_samples'] = int(len(y_test))
    except Exception:
        pass

    # Mehrheitklasse im Testset (falls möglich)
    try:
        y_eval_np = np.asarray(y_test_eval)
        if np.issubdtype(y_eval_np.dtype, np.integer):
            class_counts = np.bincount(y_eval_np)
            majority_class_idx = int(np.argmax(class_counts))
            majority_class_count = int(class_counts[majority_class_idx])
            if label_encoder is not None and hasattr(label_encoder, 'inverse_transform'):
                majority_class_name = label_encoder.inverse_transform([majority_class_idx])[0]
            else:
                majority_class_name = str(majority_class_idx)
            metrics['majority_class'] = str(majority_class_name)
            metrics['majority_class_ratio'] = float(majority_class_count / len(y_test))
    except Exception as e:
        logger.debug(f"Could not compute majority class info: {e}")

    # Prüfe, ob Vorhersagen zu homogen sind
    try:
        unique_predictions = np.unique(y_pred)
        metrics['unique_predictions'] = int(len(unique_predictions))
        if 'num_unique_classes' in metrics and len(unique_predictions) < metrics['num_unique_classes']:
            logger.warning(
                f"Das Modell sagt nur {len(unique_predictions)} von {metrics['num_unique_classes']} möglichen Klassen vorher - mögliches Zeichen eines Problems!"
            )
    except Exception:
        pass

    # Protokolliere die Metriken in die metrics.log-Datei
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_info = {
        "dataset_name": "poker_training_data",
        "test_size": int(len(y_test)),
        "feature_count": int(X_aligned.shape[1]),
        "timestamp": timestamp,
    }

    log_model_metrics(
        model_name="XGBoost",
        metrics=metrics,
        dataset_info=dataset_info,
        tags={"model_type": "classification", "algorithm": "xgboost"},
    )

    return metrics


def cross_validate_xgboost(X: np.ndarray, y: np.ndarray, cv_folds: int = 5, params: dict = None) -> Dict[str, Any]:
    """
    Führt Kreuzvalidierung für das XGBoost-Modell durch.
    
    Args:
        X: Feature-Matrix
        y: Zielvektor
        cv_folds: Anzahl der Folds für Kreuzvalidierung
        params: Modellparameter
    
    Returns:
        Dictionary mit Kreuzvalidierungsergebnissen
        
    Raises:
        ValueError: Bei Problemen mit der Kreuzvalidierung
    """
    logger.info(f"Performing {cv_folds}-fold cross-validation...")
    
    # Default parameters
    default_params = {
        'objective': 'binary:logistic',
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 0
    }
    
    if params:
        default_params.update(params)
    
    # Handle multi-class
    unique_classes = np.unique(y)
    if len(unique_classes) > 2:
        default_params['objective'] = 'multi:softprob'
        default_params['num_class'] = len(unique_classes)
    
    # Create model
    model = xgb.XGBClassifier(**default_params)
    
    # Stratified cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Calculate cross-validation scores
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    
    results = {
        'cv_scores': cv_scores,
        'mean_cv_score': cv_scores.mean(),
        'std_cv_score': cv_scores.std(),
        'cv_folds': cv_folds
    }
    
    logger.info(f"Cross-validation results:")
    logger.info(f"  Mean accuracy: {results['mean_cv_score']:.4f} (+/- {results['std_cv_score']*2:.4f})")
    logger.info(f"  Individual fold scores: {cv_scores}")
    
    return results


def tune_xgboost_hyperparameters(X_train: np.ndarray, y_train: np.ndarray,
                                X_val: Optional[np.ndarray] = None, 
                                y_val: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Hyperparameter-Tuning für XGBoost.
    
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
    logger.info("Tuning hyperparameters for XGBoost...")
    
    # Parameter grid for grid search
    param_grid = {
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.1, 0.2],
        'n_estimators': [50, 100, 200],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    
    # Base parameters
    base_params = {
        'objective': 'binary:logistic',
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 0
    }
    
    # Handle multi-class
    unique_classes = np.unique(y_train)
    if len(unique_classes) > 2:
        base_params['objective'] = 'multi:softprob'
        base_params['num_class'] = len(unique_classes)
    
    # Create model
    model = xgb.XGBClassifier(**base_params)
    
    # Grid search with cross-validation
    grid_search = GridSearchCV(
        model, param_grid,
        cv=3, scoring='accuracy',
        n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    logger.info(f"Best parameters: {grid_search.best_params_}")
    logger.info(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    # Train final model with best parameters
    best_params = {**base_params, **grid_search.best_params_}
    best_model_dict = train_xgboost_model(X_train, y_train, best_params)
    
    # Evaluate on validation set if provided
    if X_val is not None and y_val is not None:
        val_metrics = evaluate_xgboost(best_model_dict, X_val, y_val)
        best_model_dict['validation_metrics'] = val_metrics
    
    best_model_dict['best_params'] = best_params
    best_model_dict['best_cv_score'] = grid_search.best_score_
    
    return best_model_dict


def plot_feature_importance(model_dict: Dict[str, Any], 
                         feature_names: Optional[List[str]] = None, 
                         top_n: int = 20) -> None:
    """
    Visualisiert die Feature-Wichtigkeiten des XGBoost-Modells.
    
    Args:
        model_dict: Dictionary mit trainiertem Modell
        feature_names: Liste mit Feature-Namen
        top_n: Anzahl der top Features zum Anzeigen
        
    Returns:
        None
    """
    try:
        import matplotlib.pyplot as plt
        
        importance_dict = get_feature_importance(model_dict, feature_names)
        
        # Get top N features
        top_features = list(importance_dict.items())[:top_n]
        features, importances = zip(*top_features)
        
        # Create plot
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(features)), importances)
        plt.yticks(range(len(features)), features)
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} XGBoost Feature Importances')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        logger.warning("Matplotlib not available. Cannot create plot.")
        logger.info("Feature importances (text format):")
        importance_dict = get_feature_importance(model_dict, feature_names)
        for i, (feature, importance) in enumerate(list(importance_dict.items())[:top_n]):
            logger.info(f"  {i+1}. {feature}: {importance:.4f}")


def save_xgboost_model(model_dict: Dict[str, Any], path: str) -> str:
    """Speichert XGBoost Modell + LabelEncoder + Feature-Namen + Parameter.
    Zusätzlich Metadatei (.meta.json) für schnelle Inspektion.
    Robust: Falls kein Verzeichnisanteil im Pfad vorhanden ist, wird kein os.makedirs auf '' ausgeführt.
    """
    dir_name = os.path.dirname(path)
    if dir_name:  # nur erstellen wenn nicht leer
        os.makedirs(dir_name, exist_ok=True)
    base, _ = os.path.splitext(path)
    model_path = base + '.pkl'
    meta_path = base + '.meta.json'
    payload = {
        'model': model_dict['model'],
        'label_encoder': model_dict.get('label_encoder'),
        'feature_names': model_dict.get('feature_names', []),
        'params': model_dict.get('params', {}),
        'n_features': model_dict.get('n_features'),
        'classes': model_dict.get('classes')
    }
    with open(model_path, 'wb') as f:
        pickle.dump(payload, f)
    meta = {
        'feature_names': payload['feature_names'],
        'feature_hash': model_dict.get('feature_hash', _compute_feature_hash(payload['feature_names'])),
        'saved_at': datetime.utcnow().isoformat(),
        'model_type': 'xgboost_classifier',
        'n_features': payload.get('n_features'),
    }
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    logger.info(f"XGBoost Modell gespeichert unter {model_path} (+ Meta)")
    return model_path


def load_xgboost_model(path: str, expected_feature_names: Optional[List[str]] = None, strict: bool = False) -> Dict[str, Any]:
    """Lädt gespeichertes XGBoost Modell.
    Pfad darf mit oder ohne .pkl angegeben werden.
    """
    base, ext = os.path.splitext(path)
    if ext != '.pkl':
        path = base + '.pkl'
    with open(path, 'rb') as f:
        payload = pickle.load(f)
    if 'model' not in payload:
        raise ValueError('Ungültiges XGBoost Modell-Artifact')
    logger.info(f"XGBoost Modell geladen: {path} (Features={payload.get('n_features')})")
    # Meta + Hash Prüfung
    try:
        base2, _ = os.path.splitext(path)
        meta_path = base2 + '.meta.json'
        feature_names_loaded = payload.get('feature_names', [])
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            stored_hash = meta.get('feature_hash')
            recomputed = _compute_feature_hash(feature_names_loaded)
            if stored_hash and stored_hash != recomputed:
                logger.warning("Feature-Hash Mismatch (XGBoost): stored=%s recomputed=%s", stored_hash, recomputed)
                if strict:
                    raise ValueError("Feature-Hash Mismatch beim Laden des XGBoost Modells")
            if expected_feature_names:
                expected_hash = _compute_feature_hash(expected_feature_names)
                if stored_hash and expected_hash != stored_hash:
                    logger.warning("Expected Feature-Set Hash weicht ab (expected=%s stored=%s)", expected_hash, stored_hash)
                    if strict:
                        raise ValueError("Expected Feature-Set Hash mismatch (strict mode)")
    except Exception as e:
        logger.debug(f"Meta-Prüfung fehlgeschlagen oder nicht möglich: {e}")
    return payload


def align_features_for_inference(model_dict: Dict[str, Any], X: np.ndarray, feature_names: Optional[List[str]] = None) -> Tuple[np.ndarray, List[str]]:
    """High-Level Alignment (Wrapper) zur Vereinheitlichung für Skripte.
    Nutzt interne erwartete Dimensionalität + Namen.
    """
    expected = _get_expected_feature_count(model_dict)
    train_names = model_dict.get('feature_names', [])
    if feature_names is None:
        feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    if train_names:
        X_aligned, aligned_names = synchronize_features(X, feature_names, train_names)
    else:
        X_aligned, aligned_names = X, feature_names
    if expected > 0 and X_aligned.shape[1] != expected:
        logger.warning("Dimension nach Namen-Alignment (%d) != expected (%d). Erzwinge Anpassung.", X_aligned.shape[1], expected)
        fixed = np.zeros((X_aligned.shape[0], expected))
        min_cols = min(X_aligned.shape[1], expected)
        fixed[:, :min_cols] = X_aligned[:, :min_cols]
        X_aligned = fixed
    return X_aligned, aligned_names

__all__ = [
    'train_xgboost_model', 'predict_xgboost', 'predict_xgboost_proba',
    'get_feature_importance', 'save_xgboost_model', 'load_xgboost_model',
    'align_features_for_inference'
]