"""
Hauptprogramm für die Poker-ML-Pipeline.

Dieses Modul steuert die gesamte Pipeline für die Poker-Algorithmen:
- Datensimulation
- Datenvorverarbeitung
- Feature-Engineering
- Modelltraining und -evaluierung

Der Code kann modular ausgeführt werden und unterstützt verschiedene 
Modelltypen (XGBoost, logistische Regression, CFR).
"""
# Standardbibliothek-Importe
import os
import logging
import traceback
from datetime import datetime

# Drittanbieter-Importe
import pandas as pd
import numpy as np
from joblib import dump, load as joblib_load
from sklearn.model_selection import train_test_split
# StandardScaler wurde nicht genutzt und entfernt

# Lokale Importe
from src.utils import load_config, setup_logging, ensure_directories, get_data_path
from src.simulate_poker import simulate_games
from src.config_supervised import (
    build_supervised_context,
    has_new_supervised_schema,
)
from src.data_preprocessing import load_data, clean_data, transform_data
from src.features import (
    prepare_features,
    encode_cards,
    encode_positions,
    create_action_features,
    compute_hand_strength,
)
# Model-Importe mit Fehlerbehandlung
try:
    from src.models.logistic_regression import train_logistic_model, evaluate_logistic
    logistic_available = True
except ImportError as e:
    logging.getLogger('poker_ml').warning(f"Logistic Regression nicht verfügbar: {e}")
    logistic_available = False
try:
    from src.models.xgboost_model import train_xgboost_model, evaluate_xgboost, save_xgboost_model
    xgboost_available = True
except ImportError as e:
    logging.getLogger('poker_ml').warning(f"XGBoost nicht verfügbar: {e}")
    xgboost_available = False
try:
    from src.models.cfr import train_cfr_from_data, save_cfr_model, evaluate_cfr_on_game_data
    cfr_available = True
except ImportError as e:
    logging.getLogger('poker_ml').warning(f"CFR nicht verfügbar: {e}")
    cfr_available = False
# WICHTIG: Deep CFR (TensorFlow) nur lazy importieren, um potenzielle SIGBUS/TF-Initialisierungsprobleme
# zu vermeiden, wenn Deep CFR gar nicht genutzt wird. Siehe Laufzeit-Branch in run_models().
deep_cfr_available = None  # wird in run_models() gesetzt, wenn benötigt
try:
    from src.evaluation import create_detailed_report
    evaluation_available = True
except ImportError as e:
    logging.getLogger('poker_ml').warning(f"Evaluation nicht verfügbar: {e}")
    evaluation_available = False

# Konfiguration laden und Setup
config = load_config("data_config")
model_config = load_config("model_config")
poker_config = load_config("poker_config")
setup_logging()
ensure_directories(config)
logger = logging.getLogger('poker_ml')

# -------------------------------------------------------------
# Utility
# -------------------------------------------------------------

def align_features(X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    if X_test.shape[1] == X_train.shape[1]:
        return X_test
    aligned = np.zeros((X_test.shape[0], X_train.shape[1]))
    m = min(X_test.shape[1], X_train.shape[1])
    aligned[:, :m] = X_test[:, :m]
    logger.debug(f"Feature-Ausrichtung durchgeführt (Train {X_train.shape[1]} vs Test {X_test.shape[1]})")
    return aligned

# 1. Simulation

def run_simulation(num_games: int = None, num_players: int = None, strategy: str = None,
                   dataset: str | None = None) -> pd.DataFrame:
    """
    Simuliert Poker-Spiele und speichert die Ergebnisse.
    
    Verwendet die Werte aus der Konfigurationsdatei, wenn keine Parameter übergeben werden.
    
    Args:
        num_games: Anzahl der zu simulierenden Spiele (überschreibt Konfiguration)
        num_players: Anzahl der Spieler pro Spiel (überschreibt Konfiguration)
        strategy: Spielstrategie ('random', 'tight', 'loose') (überschreibt Konfiguration)
        dataset: Name eines supervised_training_datasets aus der neuen Konfiguration.
                  Falls gesetzt, überschreibt num_games/num_players und deaktiviert sessions.
        
    Returns:
        pd.DataFrame: Der erstellte Datensatz mit simulierten Pokerspielen
    """
    output_path = get_data_path(config, 'raw', config['files']['raw_data'])
    
    supervised_available = has_new_supervised_schema(poker_config)
    if dataset and not supervised_available:
        raise ValueError("Dataset angegeben, aber neue supervised Konfiguration nicht vorhanden.")
    
    try:
        if dataset:
            # Neue Dataset Logik: wir simulieren exakt so viele Spiele wie in der Spezifikation
            ctx = build_supervised_context()
            ds_map = {d.name: d for d in ctx['datasets']}
            if dataset not in ds_map:
                raise ValueError(f"Unbekanntes Dataset '{dataset}'. Verfügbar: {list(ds_map)}")
            ds = ds_map[dataset]
            num_games = ds.games
            num_players = ds.players
            # Strategy: Nutze neutralen Default, Konfig-Block 'strategy' ist entfernt
            strategy = strategy or 'random'
            logger.info(f"Simuliere supervised Dataset '{dataset}' -> games={num_games} players={num_players} feature_set={ds.feature_set.name}")
            from src.simulate_poker import simulate_games as _sim
            df = _sim(num_games, num_players, strategy)
            # Metadaten annotieren
            df['dataset'] = dataset
            df.to_csv(output_path, index=False)
            logger.info(f"Dataset-Simulation '{dataset}' abgeschlossen: {len(df)} Aktionen.")
        else:
            # Einzelne Simulation mit optionalen Parametern
            # Verwende Werte aus Konfiguration, wenn keine Parameter übergeben wurden
            if num_games is None:
                num_games = poker_config['game_settings']['num_games']
            
            if num_players is None:
                num_players = poker_config['game_settings']['player_count']
            
            if strategy is None:
                strategy = 'random'
            
            logger.info(f"Simuliere {num_games} Poker-Spiele mit {num_players} Spielern ({strategy}-Strategie)")
            logger.info(f"Konfiguration: SB={poker_config['game_settings']['small_blind']}, "
                       f"BB={poker_config['game_settings']['big_blind']}, "
                       f"Chips={poker_config['game_settings']['start_chips']}")
            logger.info(f"Speichere Daten nach {output_path} ...")
            
            # Simuliere Spiele mit Konfiguration aus der YAML-Datei
            from src.simulate_poker import simulate_games
            df = simulate_games(num_games, num_players, strategy)
            df.to_csv(output_path, index=False)
            logger.info(f"Simulation erfolgreich abgeschlossen. {len(df)} Aktionen aufgezeichnet.")
        
        return df
    
    except Exception as e:
        logger.error(f"Fehler bei der Simulation: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise

# 2. Preprocessing

def run_preprocessing(input_path: str = None, output_path: str = None) -> pd.DataFrame:
    """
    Führt das Preprocessing der Poker-Daten durch.
    
    Die Funktion lädt die Rohdaten, bereinigt und transformiert sie und 
    speichert das Ergebnis als bereinigte Daten.
    
    Args:
        input_path: Optionaler Pfad zur Eingabedatei (sonst aus Konfiguration)
        output_path: Optionaler Pfad zur Ausgabedatei (sonst aus Konfiguration)
        
    Returns:
        pd.DataFrame: Die bereinigten und transformierten Daten
    """
    # Pfade bestimmen
    if input_path is None:
        input_path = get_data_path(config, 'raw', config['files']['raw_data'])
    
    if output_path is None:
        output_path = get_data_path(config, 'processed', config['files']['cleaned_data'])
    
    try:
        # Daten laden
        logger.info(f"Lade Daten aus {input_path} ...")
        df = load_data(input_path)
        logger.info(f"Daten geladen: {df.shape[0]} Zeilen, {df.shape[1]} Spalten")
        
        # Daten bereinigen
        logger.info("Bereinige Daten (entferne Duplikate, behandle fehlende Werte) ...")
        df_clean = clean_data(df)
        logger.info(f"Daten bereinigt: {df_clean.shape[0]} Zeilen verbleiben")
        
        # Daten transformieren
        logger.info("Transformiere Daten (Normalisierung, Kodierung) ...")
        df_trans = transform_data(df_clean)
        
        # Ergebnis speichern
        logger.info(f"Speichere bereinigte Daten nach {output_path} ...")
        df_trans.to_csv(output_path, index=False)
        logger.info("Preprocessing erfolgreich abgeschlossen.")
        
        return df_trans
    
    except Exception as e:
        logger.error(f"Fehler beim Preprocessing: {e}")
        raise

# 3. Feature Engineering

def run_feature_engineering():
    input_path = get_data_path(config, 'processed', config['files']['cleaned_data'])
    output_path = get_data_path(config, 'features', config['files']['feature_data'])
    
    logger.info(f"Lade Daten aus {input_path} ...")
    df = pd.read_csv(input_path)
    
    logger.info("Feature Engineering ...")
    feature_config = config.get('features', {})
    
    df_feat = df
    if feature_config.get('encode_cards', True):
        df_feat = encode_cards(df_feat)
    if feature_config.get('encode_positions', True):
        df_feat = encode_positions(df_feat)
    if feature_config.get('create_action_features', True):
        df_feat = create_action_features(df_feat)
    if feature_config.get('compute_hand_strength', True):
        df_feat = compute_hand_strength(df_feat)
    
    logger.info(f"Speichere nach {output_path} ...")
    df_feat.to_csv(output_path, index=False)
    logger.info("Feature Engineering abgeschlossen.")

# 4. Modelltraining & Evaluation

def run_models():
    """Training & Evaluation aller aktivierten Modelle (LogReg, XGBoost, Deep CFR, klassisches CFR)."""
    try:
        # --- NEU: Sicherstellen, dass genügend Spiele simuliert wurden ---
        target_num_games = model_config.get('common', {}).get('target_num_games')
        if target_num_games is None:
            # Fallback: mindestens 5x Standard falls nicht gesetzt
            base_default = poker_config['game_settings'].get('num_games', 1)
            target_num_games = max(base_default * 5, base_default)
        raw_path = get_data_path(config, 'raw', config['files']['raw_data'])
        regenerate = True
        current_games = 0
        if os.path.exists(raw_path):
            try:
                raw_df_existing = pd.read_csv(raw_path)
                if 'game_id' in raw_df_existing.columns:
                    current_games = int(raw_df_existing['game_id'].nunique())
                else:
                    current_games = 0
                if current_games >= target_num_games:
                    regenerate = False
                    logger.info(
                        f"Vorhandene Rohdaten enthalten {current_games} Spiele (>= Ziel {target_num_games}) – keine zusätzliche Simulation.")
                else:
                    logger.info(f"Rohdaten enthalten nur {current_games} Spiele (< {target_num_games}) – erweitere Dataset.")
            except Exception as e:
                logger.warning(f"Rohdatenprüfung fehlgeschlagen – simuliere neu: {e}")
        if regenerate:
            base_num_games = poker_config['game_settings'].get('num_games', 1)
            num_players = poker_config['game_settings']['player_count']
            strategy = 'random'
            games_remaining = target_num_games - current_games if current_games else target_num_games
            batches = []
            batch_index = 0
            logger.info(f"Starte Multi-Game-Simulation: Ziel zusätzliche Spiele = {games_remaining} (Batch-Größe ~ {base_num_games})")
            while games_remaining > 0:
                batch_games = min(base_num_games, games_remaining)
                logger.info(f"Simuliere Batch {batch_index} mit {batch_games} Spielen (verbleibend vor Batch {games_remaining})")
                batch_df = simulate_games(batch_games, num_players, strategy)
                batch_df['simulation_batch'] = batch_index
                batches.append(batch_df)
                games_remaining -= batch_games
                batch_index += 1
            if current_games and os.path.exists(raw_path):
                try:
                    batches.insert(0, raw_df_existing)
                except Exception:
                    pass
            full_raw = pd.concat(batches, ignore_index=True)
            full_raw.to_csv(raw_path, index=False)
            logger.info(
                f"Aggregierte Simulation abgeschlossen: {full_raw['game_id'].nunique()} Spiele, {len(full_raw)} Aktionen gespeichert -> {raw_path}")
            # Preprocessing + Feature Engineering neu ausführen
            run_preprocessing()
            run_feature_engineering()
        # --------------------------------------------------------------
        input_path = get_data_path(config, 'features', config['files']['feature_data'])
        logger.info(f"Lade Feature-Daten: {input_path}")
        df = pd.read_csv(input_path)
        has_sessions = False  # Sessions entfernt
        # Train/Test Split auf Game-ID Basis
        # Optional: Falls neue supervised Schema aktiv und Trainingsplan Feature-Set erzwingen möchte
        supervised_ctx = None
        allowed_features_global = None
        if has_new_supervised_schema(poker_config):
            try:
                supervised_ctx = build_supervised_context()
                # Sammle alle Feature-Sets der Datasets (target egal, später Filter möglich)
                active_sets = [ds.feature_set.name for ds in supervised_ctx['datasets']]
                unique_sets = list(dict.fromkeys(active_sets))
                if len(unique_sets) == 1:
                    fs_name = unique_sets[0]
                    allowed_features_global = supervised_ctx['feature_sets'][fs_name].features
                    logger.info(f"Feature-Set Enforcement (single-set) aktiv: {fs_name} -> {len(allowed_features_global)} Features")
                elif len(unique_sets) > 1:
                    policy = poker_config.get('feature_set_enforcement', {}).get('multi_policy', 'intersection')
                    set_map = {name: set(supervised_ctx['feature_sets'][name].features) for name in unique_sets}
                    if policy == 'union':
                        union_feats = sorted(set().union(*set_map.values()))
                        allowed_features_global = union_feats
                        logger.info(f"Feature-Set Enforcement (multi-set union) aktiv: Sets={unique_sets} -> {len(union_feats)} vereinigt")
                    else:
                        inter_feats = sorted(set.intersection(*set_map.values())) if len(set_map) > 1 else list(next(iter(set_map.values())))
                        allowed_features_global = inter_feats
                        logger.info(f"Feature-Set Enforcement (multi-set intersection) aktiv: Sets={unique_sets} -> {len(inter_feats)} geschnitten (policy={policy})")
                        # Diagnose (Debug-Level)
                        diagnostics = []
                        for n, feats in set_map.items():
                            missing_here = [f for f in inter_feats if f not in feats]
                            if missing_here:
                                diagnostics.append(f"{n}:{len(missing_here)}")
                        if diagnostics:
                            logger.debug("Intersection Diagnostics: " + ", ".join(diagnostics))
            except Exception as e:
                logger.warning(f"Konnte supervised Kontext nicht initialisieren (fahre ohne Enforcement fort): {e}")

        if 'game_id' in df.columns:
            game_ids = df['game_id'].unique()
            test_size = model_config['common'].get('test_size', 0.2)
            random_state = model_config['common'].get('random_state', 42)
            train_game_ids, test_game_ids = train_test_split(game_ids, test_size=test_size, random_state=random_state)
            train_data = df[df['game_id'].isin(train_game_ids)]
            test_data = df[df['game_id'].isin(test_game_ids)]
            X_train, y_train, feature_columns = prepare_features(train_data, 'action', exclude_action_features=True,
                                                                 allowed_feature_names=allowed_features_global)
            X_test, y_test, _ = prepare_features(test_data, 'action', exclude_action_features=True,
                                                 allowed_feature_names=allowed_features_global)
        else:
            logger.warning("Keine game_id – einfacher Split")
            X, y, feature_columns = prepare_features(df, 'action', exclude_action_features=True,
                                                     allowed_feature_names=allowed_features_global)
            test_size = model_config['common'].get('test_size', 0.2)
            random_state = model_config['common'].get('random_state', 42)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        logger.info(f"Train {X_train.shape}, Test {X_test.shape}, Features={len(feature_columns)}")
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        models_dir = os.path.join('experiments', 'models'); os.makedirs(models_dir, exist_ok=True)
        summary = {}
        results_for_report = {}
        # Logistic Regression
        if logistic_available and model_config.get('logistic_regression', {}).get('enabled', True):
            try:
                params = model_config['logistic_regression'].copy(); params.pop('enabled', None)
                logger.info("Trainiere Logistic Regression")
                lr_model = train_logistic_model(X_train, y_train, params, feature_columns)
                X_test_aligned = align_features(X_train, X_test)
                lr_metrics = evaluate_logistic(lr_model, X_test_aligned, y_test, lr_model.get('feature_names', feature_columns))
                dump(lr_model, os.path.join(models_dir, f"logistic_regression_{timestamp}.pkl"))
                summary['logistic_regression'] = lr_metrics.get('accuracy')
                logger.info(f"LogReg Accuracy={lr_metrics.get('accuracy')}")
                results_for_report['Logistic Regression'] = lr_metrics
            except Exception as e:
                logger.error(f"Fehler Logistic Regression: {e}")
        # XGBoost
        if xgboost_available and model_config.get('xgboost', {}).get('enabled', True):
            try:
                params = model_config['xgboost'].copy(); params.pop('enabled', None)
                logger.info("Trainiere XGBoost")
                xgb_model = train_xgboost_model(X_train, y_train, params, feature_columns)
                X_test_aligned = align_features(X_train, X_test)
                xgb_metrics = evaluate_xgboost(xgb_model, X_test_aligned, y_test, xgb_model.get('feature_names', feature_columns))
                # Speichere Modell IM models_dir
                save_xgboost_model(xgb_model, os.path.join(models_dir, f"xgboost_{timestamp}"))
                summary['xgboost'] = xgb_metrics.get('accuracy')
                logger.info(f"XGBoost Accuracy={xgb_metrics.get('accuracy')}")
                results_for_report['XGBoost'] = xgb_metrics
            except Exception as e:
                logger.error(f"Fehler XGBoost: {e}")
        # Deep CFR
        # Deep CFR nur laden, wenn explizit aktiviert – vermeidet unnötige TF-Initialisierung (Metal/GPU)
        if model_config.get('deep_cfr', {}).get('enabled', False):
            try:
                # Lazy Import hier – reduziert Risiko von „bus error" durch frühe TF-Initialisierung
                from src.models.deep_cfr import (
                    DeepCFRTrainer,
                    DeepCFRNetworkConfig,
                    DeepCFRTrainerConfig,
                    DeepCFRModel,
                    save_deep_cfr_model,
                    dummy_traversal_fn,
                )
                deep_cfr_available_local = True
            except ImportError as e:
                logging.getLogger('poker_ml').warning(f"Deep CFR nicht verfügbar: {e}")
                deep_cfr_available_local = False

            if deep_cfr_available_local:
                try:
                    import tensorflow as tf
                    try:
                        gpus = tf.config.list_physical_devices('GPU')
                        logger.info(f"TensorFlow GPUs erkannt: {gpus}")
                    except Exception as _gpu_err:
                        logger.debug(f"GPU-Check fehlgeschlagen: {_gpu_err}")
                    # Konfiguration extrahieren
                    dc_cfg = model_config['deep_cfr'].copy(); dc_cfg.pop('enabled', None)
                    net_params = dc_cfg.pop('network_params', {}) or {}
                    # Network Config
                    net_cfg = DeepCFRNetworkConfig(
                        hidden_layers=net_params.get('hidden_layers', [256,128,64]),
                        activation=net_params.get('activation', 'relu'),
                        dropout=net_params.get('dropout', net_params.get('dropout_rate', 0.2)),
                        l2_reg=net_params.get('l2_reg', 0.0),
                        learning_rate=float(net_params.get('learning_rate', 1e-3)),
                        optimizer=net_params.get('optimizer', 'adam'),
                    )
                    # Trainer Config Mapping
                    trainer_cfg = DeepCFRTrainerConfig(
                        iterations=int(dc_cfg.get('num_iterations', dc_cfg.get('iterations', 100))),
                        traversals_per_iter=int(dc_cfg.get('traversals_per_iter', 32)),
                        advantage_batch_size=int(dc_cfg.get('advantage_batch_size', 128)),
                        strategy_batch_size=int(dc_cfg.get('strategy_batch_size', 128)),
                        advantage_buffer_capacity=int(dc_cfg.get('advantage_buffer_capacity', 40000)),
                        strategy_buffer_capacity=int(dc_cfg.get('strategy_buffer_capacity', 40000)),
                        reservoir_sampling=bool(dc_cfg.get('reservoir_sampling', True)),
                        min_buffer_warmup=int(dc_cfg.get('min_buffer_warmup', 500)),
                        advantage_updates_per_iter=int(dc_cfg.get('advantage_updates_per_iter', 3)),
                        strategy_updates_per_iter=int(dc_cfg.get('strategy_updates_per_iter', 2)),
                        gradient_clip_norm=dc_cfg.get('gradient_clip_norm', 5.0),
                        checkpoint_interval=int(dc_cfg.get('checkpoint_interval', 1000)),
                        save_checkpoints=bool(dc_cfg.get('save_checkpoints', True)),
                        save_json_metrics=bool(dc_cfg.get('save_json_metrics', True)),
                        exploration_epsilon=float(dc_cfg.get('exploration_epsilon', 0.05)),
                        exploration_decay=dc_cfg.get('exploration_decay'),
                        min_exploration=float(dc_cfg.get('min_exploration', 0.01)),
                    )
                    # Ressourcen begrenzen für Smoke Run
                    if trainer_cfg.iterations > 50:
                        trainer_cfg.iterations = 50
                    if trainer_cfg.traversals_per_iter > 64:
                        trainer_cfg.traversals_per_iter = 64
                    # Thread-Anpassung
                    try:
                        tf.config.threading.set_inter_op_parallelism_threads(1)
                        tf.config.threading.set_intra_op_parallelism_threads(1)
                    except Exception:
                        pass
                    trainer = DeepCFRTrainer(input_dim=64, num_actions=3, net_cfg=net_cfg, trainer_cfg=trainer_cfg)
                    trainer.train(lambda n: dummy_traversal_fn(n, input_dim=64, num_actions=3))
                    model_wrapper = DeepCFRModel(trainer)
                    save_deep_cfr_model(model_wrapper, f"deep_cfr_{timestamp}")
                    logger.info("Deep CFR Training abgeschlossen & gespeichert")
                    # Optional: einfache Evaluationsmetriken erfassen
                    try:
                        from src.evaluation import evaluate_deep_cfr as _eval_dcfr
                        dcfr_metrics = _eval_dcfr(model_wrapper, test_data=None, model_name='Deep CFR')
                        results_for_report['Deep CFR'] = dcfr_metrics
                    except Exception as _ed_err:
                        logger.debug(f"Deep CFR Evaluation übersprungen: {_ed_err}")
                except Exception as e:
                    logger.error(f"Fehler Deep CFR: {e}")
        # Klassisches CFR
        if cfr_available and model_config.get('cfr', {}).get('enabled', False):
            try:
                cfr_cfg = model_config['cfr'].copy(); cfr_cfg.pop('enabled', None)
                # Kurzlauf (Smoke / schnelle Metrik)
                short_iter = int(cfr_cfg.get('num_iterations', 50))
                long_iter = cfr_cfg.get('long_iterations')
                checkpoint_interval = int(cfr_cfg.get('checkpoint_interval', 5000))
                diagnostic_mode = bool(cfr_cfg.get('diagnostic_mode', True))
                sample_df = df.sample(min(1000, len(df)))
                logger.info(f"[CFR] Starte Kurzlauf: {short_iter} Iterationen (diagnostic_mode={diagnostic_mode})")
                cfr_result_short = train_cfr_from_data(
                    sample_df,
                    short_iter,
                    exploration=cfr_cfg.get('exploration', 0.0),
                    multi_state=True,
                )
                test_sample = df.sample(min(200, len(df))).reset_index(drop=True)
                cfr_metrics_short = evaluate_cfr_on_game_data(cfr_result_short['average_strategy'], test_sample)
                save_cfr_model(cfr_result_short, f"cfr_short_{timestamp}.pkl")
                summary['cfr_short'] = cfr_metrics_short.get('accuracy')
                logger.info(f"[CFR] Kurzlauf Accuracy={cfr_metrics_short.get('accuracy')}")
                results_for_report['CFR (short)'] = cfr_metrics_short
                # Langlauf (nur wenn konfiguriert)
                if long_iter and isinstance(long_iter, int) and long_iter > short_iter:
                    try:
                        from src.models.cfr import run_long_diagnostic_training
                        logger.info(f"[CFR] Starte Langlauf: {long_iter} Iterationen im diagnostic_mode (Checkpoints alle {checkpoint_interval})")
                        long_result = run_long_diagnostic_training(
                            iterations=long_iter,
                            checkpoint_interval=checkpoint_interval,
                            exploration=cfr_cfg.get('exploration', 0.0),
                            exploration_decay=cfr_cfg.get('exploration_decay'),
                            min_exploration=cfr_cfg.get('min_exploration', 0.0),
                            max_recursion_depth=cfr_cfg.get('max_recursion_depth', 100),
                            enable_rm_plus=cfr_cfg.get('enable_rm_plus', True),
                            max_actions_per_node=cfr_cfg.get('max_actions_per_node', 4),
                        )
                        long_metrics = long_result.get('training_metrics', {})
                        logger.info(
                            f"[CFR] Langlauf abgeschlossen: InfoSets={long_metrics.get('info_sets')} avg_pos_regret={long_metrics.get('avg_positive_regret'):.4f} max_delta={long_metrics.get('max_strategy_delta'):.4f}"
                        )
                        save_cfr_model(long_result, f"cfr_long_{timestamp}.pkl")
                        summary['cfr_long_info_sets'] = long_metrics.get('info_sets')
                    except Exception as le:
                        logger.error(f"[CFR] Langlauf fehlgeschlagen: {le}")
            except Exception as e:
                logger.error(f"Fehler klassisches CFR: {e}")
        if summary:
            logger.info("Modell-Übersicht: " + ", ".join(f"{k}={v}" for k,v in summary.items()))
        # Vereinheitlichter Report für alle trainierten Modelle
        try:
            if evaluation_available and results_for_report:
                results_df = pd.DataFrame(results_for_report).T
                reports_dir = os.path.join('experiments', 'metrics')
                os.makedirs(reports_dir, exist_ok=True)
                report_path = os.path.join(reports_dir, f"evaluation_report_{timestamp}.html")
                create_detailed_report(results_df, output_file=report_path)
                logger.info(f"Gesamt-Report gespeichert unter: {report_path}")
        except Exception as rep_err:
            logger.warning(f"Konnte Gesamt-Report nicht erzeugen: {rep_err}")
    except Exception as pipeline_error:
        logger.error(f"Fehler in der Modell-Pipeline: {pipeline_error}")
        raise

## Entfernt: evaluate_model_from_file (veraltet) – Funktion vollständig gestrichen

def get_latest_model_path(model_prefix: str) -> str:
    """Gibt den Pfad zum neuesten Modell mit gegebenem Prefix im experiments/models-Ordner zurück."""
    import glob
    models_dir = os.path.join('experiments', 'models')
    os.makedirs(models_dir, exist_ok=True)
    candidates = glob.glob(os.path.join(models_dir, f"{model_prefix}_*.pkl"))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def evaluate_available_models() -> dict:
    """
    Evaluiert die neuesten Logistic- und XGBoost-Modelle robust mit synchronisierten Features.
    Gibt ein Dict {model_name: metrics} zurück und erstellt optional einen HTML-Report.
    """
    results = {}

    try:
        # Feature-Daten laden
        features_path = get_data_path(config, 'features', config['files']['feature_data'])
        logger.info(f"Lade Feature-Daten aus {features_path} …")
        df = pd.read_csv(features_path)

        # Train/Test-Split auf Game-ID Basis und Feature-Extraktion wie im Training
        if 'game_id' in df.columns:
            game_ids = df['game_id'].unique()
            test_size = model_config['common'].get('test_size', 0.2)
            random_state = model_config['common'].get('random_state', 42)
            train_game_ids, test_game_ids = train_test_split(game_ids, test_size=test_size, random_state=random_state)
            train_data = df[df['game_id'].isin(train_game_ids)]
            test_data = df[df['game_id'].isin(test_game_ids)]

            # prepare_features für action mit exclude_action_features=True nutzen
            X_train, y_train, feature_columns = prepare_features(train_data, 'action', exclude_action_features=True)
            X_test, y_test, _ = prepare_features(test_data, 'action', exclude_action_features=True)
        else:
            logger.warning("Keine game_id-Spalte gefunden. Fallback auf einfachen Train/Test-Split.")
            X_all, y_all, feature_columns = prepare_features(df, 'action', exclude_action_features=True)
            test_size = model_config['common'].get('test_size', 0.2)
            random_state = model_config['common'].get('random_state', 42)
            X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=test_size, random_state=random_state)

        logger.info(f"Eval-Daten vorbereitet. Train: {X_train.shape}, Test: {X_test.shape}, Features: {len(feature_columns)}")

        # Aktuelle Feature-Namen für Test-Set ableiten (falls None)
        feature_names_test = feature_columns if feature_columns is not None else [f"feature_{i}" for i in range(X_test.shape[1])]

        # Logistic Regression evaluieren
        try:
            from src.models.logistic_regression import evaluate_logistic
            lr_path = get_latest_model_path('logistic_regression')
            if lr_path:
                logger.info(f"Bewerte Logistic Regression Modell: {os.path.basename(lr_path)}")
                try:
                    lr_model = joblib_load(lr_path)
                    logger.info("Logistic Regression via joblib geladen")
                except Exception as e:
                    logger.warning(f"joblib.load fehlgeschlagen ({e}), versuche pickle…")
                    import pickle
                    with open(lr_path, 'rb') as f:
                        lr_model = pickle.load(f)
                lr_metrics = evaluate_logistic(lr_model, X_test, y_test, feature_names_test)
                results['logistic_regression'] = lr_metrics
            else:
                logger.info("Kein Logistic Regression Modell gefunden – überspringe.")
        except Exception as e:
            logger.error(f"Fehler bei der Logistic Regression Evaluation: {e}", exc_info=True)

        # XGBoost evaluieren
        try:
            from src.models.xgboost_model import evaluate_xgboost
            xgb_path = get_latest_model_path('xgboost')
            if xgb_path:
                logger.info(f"Bewerte XGBoost Modell: {os.path.basename(xgb_path)}")
                try:
                    xgb_model = joblib_load(xgb_path)
                    logger.info("XGBoost Modell via joblib geladen")
                except Exception as e:
                    logger.warning(f"joblib.load fehlgeschlagen ({e}), versuche pickle…")
                    import pickle
                    with open(xgb_path, 'rb') as f:
                        xgb_model = pickle.load(f)
                xgb_metrics = evaluate_xgboost(xgb_model, X_test, y_test, feature_names_test)
                results['xgboost'] = xgb_metrics
            else:
                logger.info("Kein XGBoost Modell gefunden – überspringe.")
        except Exception as e:
            logger.error(f"Fehler bei der XGBoost Evaluation: {e}", exc_info=True)

        # Optional: HTML-Report mit zusammengefassten Ergebnissen erzeugen
        try:
            if results:
                results_df = pd.DataFrame(results).T  # Modelle als Zeilen
                reports_dir = os.path.join('experiments', 'metrics')
                os.makedirs(reports_dir, exist_ok=True)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                report_path = os.path.join(reports_dir, f"evaluation_report_{timestamp}.html")
                if evaluation_available:
                    create_detailed_report(results_df, output_file=report_path)
                    logger.info(f"Detail-Report gespeichert unter: {report_path}")
        except Exception as rep_err:
            logger.warning(f"Konnte Detail-Report nicht erzeugen: {rep_err}")

    except Exception as e:
        logger.error(f"Fehler bei der Modellauswertung: {e}")
        logger.error(traceback.format_exc())

    return results

if __name__ == "__main__":
    import argparse
    
    # Kommandozeilenargumente definieren
    parser = argparse.ArgumentParser(description="Poker ML Pipeline")
    parser.add_argument('--mode', type=str, default='full', 
                       choices=['full', 'simulate', 'preprocess', 'features', 'train', 'evaluate'],
                       help='Ausführungsmodus der Pipeline')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualisierungen erstellen')
    
    args = parser.parse_args()
    
    try:
        logger.info(f"Starte Poker ML Pipeline im Modus: {args.mode}...")
        
        if args.mode == 'full':
            # End-to-End Pipeline ausführen
            run_simulation()
            run_preprocessing()
            run_feature_engineering()
            run_models()
        
        elif args.mode == 'simulate':
            # Nur Simulation durchführen
            run_simulation()
            
        elif args.mode == 'preprocess':
            # Nur Preprocessing durchführen
            run_preprocessing()
            
        elif args.mode == 'features':
            # Nur Feature Engineering durchführen
            run_feature_engineering()
            
        elif args.mode == 'train':
            # Nur Modelltraining durchführen
            run_models()
        
        elif args.mode == 'evaluate':
            # Evaluierung aller verfügbaren ML-Modelle (LR & XGBoost)
            evaluate_available_models()
        
        logger.info("Pipeline erfolgreich abgeschlossen!")
        
    except Exception as e:
        logger.error(f"Pipeline fehlgeschlagen: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise
