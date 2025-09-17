"""
Base Model Interface für einheitliche Modell-APIs.

Dieses Modul definiert eine gemeinsame Schnittstelle für alle Poker-ML-Modelle,
um Code-Duplikation zu vermeiden und einheitliche Evaluierung zu ermöglichen.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union, Tuple
import numpy as np
import pandas as pd
import logging
from datetime import datetime
import json
import pickle

logger = logging.getLogger(__name__)


class BasePokerModel(ABC):
    """
    Abstrakte Basisklasse für alle Poker-ML-Modelle.
    
    Diese Klasse definiert eine einheitliche Schnittstelle für Training,
    Vorhersage und Evaluierung von Poker-Modellen.
    """
    
    def __init__(self, model_name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialisiert das Basismodell.
        
        Args:
            model_name: Name des Modells (z.B. "XGBoost", "LogisticRegression")
            config: Konfigurationsparameter für das Modell
        """
        self.model_name = model_name
        self.config = config or {}
        self.model = None
        self.feature_names = None
        self.is_trained = False
        self.training_metadata = {}
        
        logger.info(f"Initialisiere {model_name} Modell")
    
    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Trainiert das Modell auf gegebenen Daten.
        
        Args:
            X: Feature-Matrix (n_samples, n_features)
            y: Zielvariable (n_samples,)
            **kwargs: Zusätzliche Trainingsparameter
            
        Returns:
            Dictionary mit Trainingsmetriken und -informationen
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Erstellt Vorhersagen für gegebene Daten.
        
        Args:
            X: Feature-Matrix (n_samples, n_features)
            
        Returns:
            Vorhersagearray (n_samples,)
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Erstellt Wahrscheinlichkeitsvorhersagen für gegebene Daten.
        
        Args:
            X: Feature-Matrix (n_samples, n_features)
            
        Returns:
            Wahrscheinlichkeitsarray (n_samples, n_classes)
        """
        pass
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluiert das Modell mit standardisierten Metriken.
        
        Args:
            X: Test-Feature-Matrix
            y: Wahre Labels
            
        Returns:
            Dictionary mit Evaluationsmetriken
        """
        if not self.is_trained:
            raise ValueError(f"Modell {self.model_name} muss erst trainiert werden")
        
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            classification_report, confusion_matrix
        )
        
        try:
            # Vorhersagen erstellen
            y_pred = self.predict(X)
            y_proba = self.predict_proba(X)
            
            # Standardmetriken berechnen
            metrics = {
                'accuracy': accuracy_score(y, y_pred),
                'precision_macro': precision_score(y, y_pred, average='macro', zero_division=0),
                'precision_weighted': precision_score(y, y_pred, average='weighted', zero_division=0),
                'recall_macro': recall_score(y, y_pred, average='macro', zero_division=0),
                'recall_weighted': recall_score(y, y_pred, average='weighted', zero_division=0),
                'f1_macro': f1_score(y, y_pred, average='macro', zero_division=0),
                'f1_weighted': f1_score(y, y_pred, average='weighted', zero_division=0),
                'n_samples': len(y),
                'n_features': X.shape[1]
            }
            
            # Log-Loss für Wahrscheinlichkeitsvorhersagen
            if y_proba is not None:
                from sklearn.metrics import log_loss
                try:
                    metrics['log_loss'] = log_loss(y, y_proba)
                except Exception as e:
                    logger.warning(f"Konnte Log-Loss nicht berechnen: {e}")
                    metrics['log_loss'] = np.nan
            
            logger.info(f"{self.model_name} Evaluation: Accuracy={metrics['accuracy']:.4f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Fehler bei Evaluation von {self.model_name}: {e}")
            return {'error': str(e)}
    
    def save_model(self, filepath: str) -> bool:
        """
        Speichert das trainierte Modell.
        
        Args:
            filepath: Pfad zur Speicherdatei
            
        Returns:
            True bei erfolgreichem Speichern
        """
        if not self.is_trained:
            logger.warning(f"Modell {self.model_name} ist nicht trainiert - speichere trotzdem")
        
        try:
            model_data = {
                'model': self.model,
                'model_name': self.model_name,
                'config': self.config,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained,
                'training_metadata': self.training_metadata,
                'timestamp': datetime.now().isoformat()
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.info(f"Modell {self.model_name} gespeichert nach {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Fehler beim Speichern von {self.model_name}: {e}")
            return False
    
    def load_model(self, filepath: str) -> bool:
        """
        Lädt ein gespeichertes Modell.
        
        Args:
            filepath: Pfad zur Modelldatei
            
        Returns:
            True bei erfolgreichem Laden
        """
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.model_name = model_data.get('model_name', self.model_name)
            self.config = model_data.get('config', {})
            self.feature_names = model_data.get('feature_names')
            self.is_trained = model_data.get('is_trained', False)
            self.training_metadata = model_data.get('training_metadata', {})
            
            logger.info(f"Modell {self.model_name} geladen von {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Fehler beim Laden von {self.model_name}: {e}")
            return False
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Extrahiert Feature-Wichtigkeiten vom Modell (falls verfügbar).
        
        Returns:
            Dictionary mit Feature-Namen und Wichtigkeiten oder None
        """
        logger.warning(f"Feature-Wichtigkeiten für {self.model_name} nicht implementiert")
        return None
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, Any]:
        """
        Führt Cross-Validation durch.
        
        Args:
            X: Feature-Matrix
            y: Zielvariable
            cv: Anzahl der CV-Folds
            
        Returns:
            Dictionary mit CV-Ergebnissen
        """
        from sklearn.model_selection import cross_validate
        from sklearn.base import clone
        
        if not hasattr(self, '_get_sklearn_model'):
            logger.warning(f"Cross-Validation für {self.model_name} nicht implementiert")
            return {}
        
        try:
            sklearn_model = self._get_sklearn_model()
            cv_results = cross_validate(
                sklearn_model, X, y, cv=cv,
                scoring=['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted'],
                return_train_score=True
            )
            
            # Mittelwerte und Standardabweichungen berechnen
            results = {}
            for metric in ['test_accuracy', 'test_precision_weighted', 'test_recall_weighted', 'test_f1_weighted']:
                if metric in cv_results:
                    values = cv_results[metric]
                    results[f"{metric}_mean"] = np.mean(values)
                    results[f"{metric}_std"] = np.std(values)
            
            logger.info(f"{self.model_name} Cross-Validation abgeschlossen")
            return results
            
        except Exception as e:
            logger.error(f"Fehler bei Cross-Validation für {self.model_name}: {e}")
            return {'error': str(e)}
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Gibt Informationen über das Modell zurück.
        
        Returns:
            Dictionary mit Modellinformationen
        """
        return {
            'model_name': self.model_name,
            'is_trained': self.is_trained,
            'config': self.config,
            'feature_count': len(self.feature_names) if self.feature_names else None,
            'training_metadata': self.training_metadata
        }
    
    def __str__(self) -> str:
        """String-Darstellung des Modells."""
        status = "trainiert" if self.is_trained else "nicht trainiert"
        feature_count = len(self.feature_names) if self.feature_names else "unbekannt"
        return f"{self.model_name} Modell ({status}, {feature_count} Features)"
    
    def __repr__(self) -> str:
        """Repr-Darstellung des Modells."""
        return f"{self.__class__.__name__}(model_name='{self.model_name}', is_trained={self.is_trained})"


class ModelFactory:
    """
    Factory-Klasse für die Erstellung von Poker-Modellen.
    """
    
    _models = {}
    
    @classmethod
    def register_model(cls, model_name: str, model_class: type):
        """
        Registriert ein neues Modell.
        
        Args:
            model_name: Name des Modells
            model_class: Modellklasse (muss BasePokerModel implementieren)
        """
        if not issubclass(model_class, BasePokerModel):
            raise ValueError(f"Modell {model_name} muss BasePokerModel implementieren")
        
        cls._models[model_name] = model_class
        logger.info(f"Modell {model_name} registriert")
    
    @classmethod
    def create_model(cls, model_name: str, config: Optional[Dict[str, Any]] = None) -> BasePokerModel:
        """
        Erstellt ein Modell basierend auf dem Namen.
        
        Args:
            model_name: Name des zu erstellenden Modells
            config: Konfiguration für das Modell
            
        Returns:
            Instanz des angeforderten Modells
        """
        if model_name not in cls._models:
            available = ', '.join(cls._models.keys())
            raise ValueError(f"Modell {model_name} nicht verfügbar. Verfügbar: {available}")
        
        model_class = cls._models[model_name]
        return model_class(model_name, config)
    
    @classmethod
    def get_available_models(cls) -> List[str]:
        """
        Gibt eine Liste der verfügbaren Modelle zurück.
        
        Returns:
            Liste der registrierten Modellnamen
        """
        return list(cls._models.keys())
