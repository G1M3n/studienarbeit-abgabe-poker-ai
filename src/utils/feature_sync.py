"""
Zentralisierte Feature-Synchronisierung für alle Modelle.

Dieses Modul behebt die Code-Duplikation von synchronize_features()
zwischen logistic_regression.py und xgboost_model.py.
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Tuple, Union, Optional

logger = logging.getLogger(__name__)


def _normalize_feature_names_for_array(
    X: np.ndarray,
    feature_names_test: List[str]
) -> List[str]:
    """
    Stellt sicher, dass die Anzahl der Namen zur Anzahl der Spalten passt.
    Trunkiert oder füllt die Namen entsprechend auf.
    """
    n_cols = X.shape[1]
    names = list(feature_names_test) if feature_names_test is not None else []
    if len(names) == n_cols:
        return [str(c).strip() for c in names]

    if len(names) > n_cols:
        logger.warning(
            "Anzahl der Feature-Namen (%d) > Anzahl der Test-Features (%d). Trunkiere Namen.",
            len(names), n_cols
        )
        return [str(c).strip() for c in names[:n_cols]]

    # len(names) < n_cols
    logger.warning(
        "Anzahl der Feature-Namen (%d) < Anzahl der Test-Features (%d). Ergänze Platzhalter-Namen.",
        len(names), n_cols
    )
    start = len(names)
    names = [str(c).strip() for c in names]
    names.extend([f"feature_{i}" for i in range(start, n_cols)])
    return names


def _normalize_train_names_keep_duplicates(feature_names_train: List[str]) -> List[str]:
    """
    Normalisiert Trainings-Feature-Namen (String/Trim), behält aber Duplikate BEWUSST bei.
    Hintergrund: Das Modell (z. B. XGBoost) ist exakt auf die Spaltenanzahl trainiert.
    Ein Entfernen/Entduplizieren würde die erwartete Feature-Anzahl verändern und zu
    "Feature shape mismatch" führen.
    """
    if feature_names_train is None:
        return []
    return [str(name).strip() for name in list(feature_names_train)]


def _drop_duplicate_test_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Entfernt doppelte Spaltennamen im Test-DataFrame, behält die erste Vorkommen.
    Dies verhindert Off-by-one-Probleme durch Duplikate und reduziert Fragmentierung.
    """
    if df.columns.duplicated().any():
        dup_count = int(df.columns.duplicated().sum())
        logger.warning("%d doppelte Spaltennamen in Test-Features gefunden. Entferne Duplikate (behalte erste).", dup_count)
        df = df.loc[:, ~df.columns.duplicated()]
    return df


def _log_train_duplicates_info(feature_names_train: List[str]) -> None:
    """Protokolliert Informationen über Duplikate in den Trainings-Features (nur Info/Warnung)."""
    if not feature_names_train:
        return
    counts = {}
    for n in feature_names_train:
        counts[n] = counts.get(n, 0) + 1
    dup_names = [n for n, c in counts.items() if c > 1]
    if dup_names:
        logger.info(
            "Train-Feature-Namen enthalten Duplikate: %d von %d einzigartigen (Gesamt %d). Beispiel: %s",
            len(dup_names), len(counts), len(feature_names_train), dup_names[:5]
        )


def synchronize_features(
    X_test: Union[np.ndarray, pd.DataFrame],
    feature_names_test: List[str],
    feature_names_train: List[str],
    fill_value: float = 0.0,
    strict_mode: bool = False,
    coerce_numeric: bool = True,
    drop_test_duplicates: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """
    Synchronisiert Features zwischen Training und Test-Daten.
    
    Diese zentrale Funktion ersetzt die duplizierten synchronize_features()
    Implementierungen in den verschiedenen Modell-Modulen.
    
    Args:
        X_test: Test-Feature-Matrix
        feature_names_test: Liste der Feature-Namen im Test-Set
        feature_names_train: Liste der Feature-Namen im Training-Set
        fill_value: Wert zum Füllen fehlender Features
        strict_mode: Wenn True, wirft Fehler bei Feature-Mismatch
        coerce_numeric: Wenn True, werden nicht-numerische Werte zu numerisch konvertiert (NaN->fill_value)
        drop_test_duplicates: Wenn True, werden doppelte Test-Spalten verworfen (erstes Vorkommen bleibt)
        
    Returns:
        Tuple aus synchronisierter Feature-Matrix und Feature-Namen
        
    Raises:
        ValueError: Bei kritischen Feature-Mismatches im strict_mode
    """
    # Trainings-Feature-Namen nur normalisieren (Strings/Trim), NICHT entduplizieren!
    feature_names_train = _normalize_train_names_keep_duplicates(feature_names_train)
    _log_train_duplicates_info(feature_names_train)

    logger.info(
        "Synchronisiere Features: Test=%d, Train=%d",
        0 if feature_names_test is None else len(feature_names_test),
        0 if feature_names_train is None else len(feature_names_train),
    )

    # Input-Validierung
    if not feature_names_train or len(feature_names_train) == 0:
        raise ValueError("Training-Feature-Namen dürfen nicht leer sein")

    # Konvertiere zu DataFrame für einfachere Manipulation und gleiche Längen sicherstellen
    if isinstance(X_test, np.ndarray):
        if X_test.ndim != 2:
            raise ValueError(f"X_test muss 2-dimensional sein, erhalten: {X_test.ndim}D")
        feature_names_test = _normalize_feature_names_for_array(X_test, feature_names_test)
        # Test-Feature-Namen als Strings säubern
        feature_names_test = [str(c).strip() for c in feature_names_test]
        X_test_df = pd.DataFrame(X_test, columns=feature_names_test)
    elif isinstance(X_test, pd.DataFrame):
        X_test_df = X_test.copy()
        # Stelle sicher, dass Spaltennamen Strings sind
        X_test_df.columns = [str(c).strip() for c in X_test_df.columns]
        # Falls keine oder fehlerhafte Test-Namen übergeben wurden, verwende die DF-Spalten
        if not feature_names_test or len(feature_names_test) != X_test_df.shape[1]:
            logger.debug("Verwende Spaltennamen aus DataFrame als feature_names_test")
            feature_names_test = list(map(lambda c: str(c).strip(), X_test_df.columns))
        else:
            # Verwende die vom Aufrufer bereitgestellten Spaltennamen explizit
            feature_names_test = [str(c).strip() for c in feature_names_test]
            X_test_df.columns = feature_names_test
    else:
        raise TypeError("X_test muss ein numpy.ndarray oder pandas.DataFrame sein")

    # Doppelte Test-Spalten entfernen, um Dimensionsprobleme zu vermeiden
    if drop_test_duplicates:
        X_test_df = _drop_duplicate_test_columns(X_test_df)
    feature_names_test = list(X_test_df.columns)

    # Feature-Differenzen (ohne Duplikat-Information, nur zur Protokollierung)
    test_set = set(feature_names_test)
    train_set = set(feature_names_train)
    missing_in_test = sorted(list(train_set - test_set))
    extra_in_test = sorted(list(test_set - train_set))

    if missing_in_test:
        logger.warning("Features fehlen in Test-Daten (erste 10): %s", missing_in_test[:10])
        if strict_mode:
            raise ValueError(f"Kritische Features fehlen in Test-Daten: {missing_in_test}")

    if extra_in_test:
        logger.warning("Zusätzliche Features in Test-Daten (erste 10): %s", extra_in_test[:10])
        if strict_mode and len(extra_in_test) > len(missing_in_test):
            raise ValueError(f"Zu viele unerwartete Features: {extra_in_test}")

    # Fehlende (eindeutige) Features hinzufügen
    if missing_in_test:
        missing_df = pd.DataFrame(fill_value, index=X_test_df.index, columns=missing_in_test)
        X_test_df = pd.concat([X_test_df, missing_df], axis=1)

    # Reihung/Multiplikation exakt nach Trainings-Feature-Reihenfolge herstellen:
    # loc mit einer Spaltenliste, die Duplikate enthalten darf, repliziert Spalten entsprechend.
    try:
        X_synchronized = X_test_df.loc[:, feature_names_train]
    except KeyError as e:
        # Fallback, falls doch noch Spalten fehlen: sichere Reindexierung
        logger.debug("Fallback auf Reindex wegen KeyError in loc: %s", e)
        X_synchronized = X_test_df.reindex(columns=feature_names_train, fill_value=fill_value)

    # Zusätzliche Sicherheitsprüfung
    if X_synchronized.shape[1] != len(feature_names_train):
        logger.warning(
            "Inkonsistente Feature-Anzahl nach Synchronisierung: df=%d, namen=%d. Erzwinge Reindex...",
            X_synchronized.shape[1], len(feature_names_train)
        )
        X_synchronized = X_test_df.reindex(columns=feature_names_train, fill_value=fill_value)

    # Nicht-numerische Werte zu numerisch konvertieren und NaNs füllen
    if coerce_numeric:
        before_na = int(X_synchronized.isna().sum().sum()) if hasattr(X_synchronized, "isna") else 0
        X_synchronized = X_synchronized.apply(pd.to_numeric, errors='coerce')
        after_coerce_na = int(X_synchronized.isna().sum().sum())
        if after_coerce_na > 0:
            logger.warning("%d NaN-Werte nach numerischer Konvertierung. Fülle mit %s.", after_coerce_na, fill_value)
            X_synchronized = X_synchronized.fillna(fill_value)
        elif before_na > 0:
            # Falls bereits NaNs vorhanden waren, aber nach Konvertierung nicht mehr – trotzdem protokollieren
            logger.info("NaN-Werte (%d) wurden während der Konvertierung entfernt/angepasst.", before_na)

    logger.info("Features erfolgreich synchronisiert: %s", X_synchronized.shape)
    # Rückgabe: exakt in Trainingsreihenfolge, Anzahl == len(feature_names_train) (inkl. Duplikate)
    return X_synchronized.values.astype(float, copy=False), list(feature_names_train)


def validate_feature_consistency(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    tolerance: float = 1e-6
) -> dict:
    """
    Validiert die Konsistenz zwischen Training- und Test-Features.
    
    Args:
        X_train: Training-Feature-Matrix
        X_test: Test-Feature-Matrix  
        feature_names: Liste der Feature-Namen
        tolerance: Toleranz für numerische Unterschiede
        
    Returns:
        Dict mit Validierungsergebnissen
    """
    results = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'statistics': {}
    }
    
    # Dimensionsvalidierung
    if X_train.shape[1] != X_test.shape[1]:
        results['valid'] = False
        results['errors'].append(
            f"Feature-Dimensionen stimmen nicht überein: "
            f"Train={X_train.shape[1]}, Test={X_test.shape[1]}"
        )
    
    if len(feature_names) != X_train.shape[1]:
        results['valid'] = False
        results['errors'].append(
            f"Feature-Namen stimmen nicht mit Matrix überein: "
            f"Names={len(feature_names)}, Matrix={X_train.shape[1]}"
        )
    
    # Statistische Validierung
    if X_train.shape[1] == X_test.shape[1]:
        train_stats = {
            'mean': np.mean(X_train, axis=0),
            'std': np.std(X_train, axis=0),
            'min': np.min(X_train, axis=0),
            'max': np.max(X_train, axis=0)
        }
        
        test_stats = {
            'mean': np.mean(X_test, axis=0),
            'std': np.std(X_test, axis=0),
            'min': np.min(X_test, axis=0),
            'max': np.max(X_test, axis=0)
        }
        
        # Prüfe auf große Unterschiede
        mean_diff = np.abs(train_stats['mean'] - test_stats['mean'])
        large_diffs = mean_diff > tolerance
        
        if np.any(large_diffs):
            problematic_features = [
                feature_names[i] for i in np.where(large_diffs)[0]
            ]
            results['warnings'].append(
                f"Große Unterschiede in Feature-Verteilungen: {problematic_features[:5]}"
            )
        
        results['statistics'] = {
            'train': train_stats,
            'test': test_stats,
            'max_mean_diff': float(np.max(mean_diff)) if mean_diff.size else 0.0
        }
    
    return results


def create_feature_mapping(
    feature_names_old: List[str],
    feature_names_new: List[str]
) -> dict:
    """
    Erstellt ein Mapping zwischen alten und neuen Feature-Namen.
    
    Hilfreich für die Migration zwischen verschiedenen Feature-Engineering-Versionen.
    
    Args:
        feature_names_old: Alte Feature-Namen
        feature_names_new: Neue Feature-Namen
        
    Returns:
        Dict mit Mapping {old_name: new_name}
    """
    mapping = {}
    
    # Exakte Matches
    exact_matches = set(feature_names_old) & set(feature_names_new)
    for name in exact_matches:
        mapping[name] = name
    
    # Fuzzy Matching für ähnliche Namen
    remaining_old = set(feature_names_old) - exact_matches
    remaining_new = set(feature_names_new) - exact_matches
    
    for old_name in remaining_old:
        best_match = None
        best_score = 0
        
        for new_name in remaining_new:
            # Einfache String-Ähnlichkeit
            score = len(set(old_name.lower()) & set(new_name.lower())) / max(len(old_name), len(new_name))
            if score > best_score and score > 0.7:  # 70% Ähnlichkeit
                best_match = new_name
                best_score = score
        
        if best_match:
            mapping[old_name] = best_match
            remaining_new.remove(best_match)
    
    logger.info(
        "Feature-Mapping erstellt: %d Matches von %d Features",
        len(mapping), len(feature_names_old)
    )
    
    return mapping
