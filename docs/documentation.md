# Code-Dokumentation (How-To für Nutzer)

Stand: 16.09.2025

Diese Anleitung erklärt Einrichtung, Ausführung und Konfiguration des Projekts „Poker Algorithms“. Sie richtet sich an Nutzer ohne Vorwissen zum Code.

## 1) Projekt einrichten

Voraussetzungen:
- macOS, Python 3.11 (empfohlen), Git
- Optional: Apple Silicon GPU für Deep CFR (tensorflow-macos + tensorflow-metal)

Installation (im Projektordner `poker-algorithms`):

```bash
# 1) Virtuelle Umgebung
python3 -m venv .venv
source .venv/bin/activate

# 2) Abhängigkeiten
pip install -U pip
pip install -r requirements.txt

# 3) Ordnerstruktur anlegen (wird auch automatisch zur Laufzeit erstellt)
python - <<'PY'
import os, yaml
for p in [
  'experiments/models', 'experiments/metrics', 'experiments/logs', 'experiments/visualizations',
  'data/raw', 'data/processed', 'data/features']:
    os.makedirs(p, exist_ok=True)
print('OK')
PY
```

Konfigurationen liegen in `configs/`:
- `data_config.yaml`: Datenpfade und Dateinamen
- `model_config.yaml`: Modell- und Trainingsparameter (enabled-Schalter!)
- `poker_config.yaml`: Spiel-/Simulationsparameter, Player-Styles, Feature-Set-Optionen

Hinweis: Auf Apple Silicon wird Deep CFR automatisch über Metal beschleunigt, wenn `tensorflow-macos`/`tensorflow-metal` installiert sind.

## 2) Pipeline ausführen (Simulation → Preprocessing → Features → Training → Report)

Skript: `main.py` (Top-Level im Ordner `poker-algorithms`)

Modi:
- `--mode full`: Führt alle Schritte nacheinander aus
- `--mode simulate`: Nur Simulation (schreibt CSV in `data/raw`)
- `--mode preprocess`: Bereinigung/Transformation (`data/processed`)
- `--mode features`: Feature Engineering (`data/features`)
- `--mode train`: Modelle trainieren und evaluieren
- `--mode evaluate`: Neueste Modelle laden und bewerten

Beispiele:
```bash
python main.py --mode full
python main.py --mode train
python main.py --mode evaluate
```

Wichtige Schalter in `configs/model_config.yaml`:
- `common.target_num_games`: Zielanzahl simulierte Spiele (bei Training werden fehlende Spiele automatisch simuliert)
- `logistic_regression.enabled`, `xgboost.enabled`, `cfr.enabled`, `deep_cfr.enabled`: steuern, welche Modelle trainiert werden

Artefakte:
- Modelle: `experiments/models/` (z. B. `xgboost_<timestamp>`, `logistic_regression_<timestamp>.pkl`)
- Reports: `experiments/metrics/evaluation_report_<timestamp>.html` (ein gemeinsamer Bericht für alle trainierten Modelle)
- Metrik-Logs: `experiments/metrics/metrics.log`

## 3) Evaluierung – Metriken und Report

Einheitlicher HTML-Report (Beispiel siehe Anhang):
- Überwachte Modelle (LogReg, XGBoost):
  - accuracy, precision, recall, f1_score
  - num_unique_classes, feature_count, test_samples
  - majority_class, majority_class_ratio, unique_predictions
- Deep CFR/CFR (sofern vorhanden):
  - exploitability, strategy_entropy, prediction_accuracy, strategy_consistency, action_distribution_kl

Report-Erzeugung:
- Automatisch am Ende von `run_models()` in `main.py`, wenn mindestens ein Modell trainiert/evaluiert wurde.
- Alternativ: `--mode evaluate` lädt die neuesten Modelle und erzeugt einen Report.

Speicherort:
- `experiments/metrics/evaluation_report_<timestamp>.html`

## 4) Arena – Modelle/Policies gegeneinander antreten lassen

Skript: `scripts/arena.py`

### Basis-Argumente:
- `--p1`, `--p2`: Policy für Spieler 1 und 2
  - Werte: `random|tight|aggressive|model:xgb|model:logreg|model:cfr|model:deepcfr`
- `--hands`: Anzahl Hände (Standard: 200)
- `--players`: Spieleranzahl (robust für Heads-Up)
- `--seed`: Zufallsseed (deterministische Duelle)
- `--tag`: optionales Tag für spätere Aggregation
- `--quiet`: reduziert laute Ausgaben (Feature-Sync u. ä.)

### Modell-Pfade:
- `--xgb_path`, `--logreg_path`: Pfade zu ML-Modellen (.pkl)
- `--cfr_path`: Globaler CFR-Pfad (beide Spieler)
- `--cfr_path_p1`, `--cfr_path_p2`: Spielerspezifische CFR-Pfade
- `--deepcfr_base`: Basis-Pfad zu DeepCFR-Modell (ohne _adv/_strat Suffix)

### Erweiterte Batch-Test-Modi:

#### Seed-Abhängigkeits-Analyse:
```bash
python scripts/arena.py --p1 model:xgb --p2 random --hands 500 --seed_analysis --xgb_path experiments/models/xgboost_latest
```
- Führt automatisch Tests mit Seeds [42, 123, 456, 789] durch
- Berechnet Winrate-Statistiken (Durchschnitt, Min/Max, Standardabweichung)
- Erkennt Seed-Instabilität (>10% Standardabweichung = HOCH)
- Markiert einzelne Seeds als Stabil/Abweichung (>5% vom Durchschnitt)

#### Multi-Seed Batch-Tests:
```bash
python scripts/arena.py --p1 model:cfr --p2 model:logreg --hands 200 --multi_seed "42,123,456,789,999" --cfr_path experiments/models/cfr_latest --logreg_path experiments/models/logistic_regression_latest
```
- Parallele Ausführung mit benutzerdefinierten Seeds  
- Progress-Tracking und Fehlerbehandlung
- Batch-Zusammenfassung der erfolgreichen Läufe

#### Standard Einzeltest:
```bash
python scripts/arena.py --p1 model:xgb --p2 random --hands 1000 --seed 123 --xgb_path experiments/models/xgboost_20250916
```

### Ausgabe/Logging:
- Konsolen-Übersicht (Winrate, ØChip-Delta/Hand, ØPot/Hand)
- JSON-Datei unter `experiments/metrics/arena_results_<timestamp>.json`
- Seed-Analyse: Statistische Zusammenfassung mit Instabilitäts-Erkennung
- Multi-Seed: Batch-Progress und Erfolgs-Tracking

### Arena-Features:
- Automatische Modell-Erkennung (neueste Dateien bei fehlenden Pfaden)
- Vollständige 182-Feature-Rekonstruktion für ML-Modell-Kompatibilität
- CFR spielerspezifische Pfade für asymmetrische Duelle  
- DeepCFR mit optionaler TensorFlow-Unterstützung
- Deterministische Action-History-Rekonstruktion für CFR-Integration

Aggregation (optional, falls vorhanden):
- `scripts/aggregate_arena_results.py` fasst mehrere JSONs zusammen und erstellt Tabellen/Plots.

## 5) Wo stelle ich was ein? (Konfigurationsübersicht)

- Simulation/Spielregeln: `configs/poker_config.yaml`
  - `game_settings`: `player_count`, `num_games`, Blinds, Startchips, `random_seed`
  - `player_styles`: distributions für aggressiveness/bluff/tightness (uniform/normal/beta)
  - `rounds`: `preflop_min_raise`, `postflop_min_raise`
  - `feature_sets`, `supervised_training_datasets`, `feature_set_enforcement` (für überwachte Trainingspipelines)

- Training/Modelle: `configs/model_config.yaml`
  - `common`: `random_state`, `test_size`, `target_num_games`
  - `logistic_regression`: `enabled`, `max_iter`, `solver`, `C`, `class_weight`
  - `xgboost`: `enabled`, `max_depth`, `learning_rate`, `n_estimators`, `subsample`, `colsample_bytree`, `reg_lambda`, `tree_method`
  - `cfr`: `enabled`, kurze/lange Iterationen, Exploration, Diagnose- und Budget-Optionen
  - `deep_cfr`: `enabled`, Trainer- und Netzwerk-Parameter

- Datenpfade/Dateinamen: `configs/data_config.yaml`

## 6) Typische Workflows

### Schneller Smoke-Test (kleines Dataset, nur LogReg/XGB):
1. `model_config.yaml`: `target_num_games: 2000`, `deep_cfr.enabled: false`, `cfr.enabled: false`
2. `python main.py --mode full`

### Produktionsnahes Training (größeres Dataset, XGBoost aktiv):
1. `model_config.yaml`: `target_num_games: 50000`, `xgboost.enabled: true`
2. `python main.py --mode train`

### Arena-Duelle mit verschiedenen Analysen:
1. **Einzeltest**: `python scripts/arena.py --p1 model:xgb --p2 model:logreg --hands 500 --seed 42`
2. **Seed-Stabilität**: `python scripts/arena.py --p1 model:xgb --p2 random --seed_analysis --hands 200`  
3. **Batch-Tests**: `python scripts/arena.py --p1 model:cfr --p2 aggressive --multi_seed "42,123,456" --hands 100`
4. **CFR vs CFR**: `python scripts/arena.py --p1 model:cfr --p2 model:cfr --cfr_path_p1 experiments/models/cfr_short --cfr_path_p2 experiments/models/cfr_long --hands 1000`

### Vollständiger Modellvergleich:
1. `python main.py --mode full` (alle Modelle trainieren)
2. `python scripts/arena.py --p1 model:xgb --p2 model:logreg --seed_analysis --hands 500`
3. `python scripts/arena.py --p1 model:cfr --p2 model:deepcfr --seed_analysis --hands 300`

## 7) Fehlersuche (Troubleshooting)

- ImportError: `PokerSimulator` in `src/__init__.py`
  - Ursache: Früherer schwerer Import im Paket-Init. Behoben – `src/__init__.py` importiert `PokerSimulator` nicht mehr. Verwenden Sie stattdessen:
    ```python
    from src.simulate_poker import PokerSimulator
    ```

- `python main.py` bricht ab
  - Prüfen Sie die aktive Umgebung und Abhängigkeiten:
    ```bash
    which python
    python -c "import pandas, numpy, sklearn, xgboost; print('OK')"
    ```
  - Syntaxcheck:
    ```bash
    python -m compileall -q .
    ```

- Deep CFR auf macOS (Apple Silicon)
  - Stellen Sie sicher, dass `tensorflow-macos` und `tensorflow-metal` installiert sind (siehe `requirements.txt`).
  - Deep CFR wird nur geladen, wenn `deep_cfr.enabled: true` gesetzt ist.

- `tools/` für xgboost
 - Für xgboost wurden eine Sammlung an tools entwickelt, um die Modelle zu testen, da hier während der Entwicklung   viele Probleme entstanden sind

## 8) API-Referenz (kurz & praktisch)

- Simulation
  - `from src.simulate_poker import PokerSimulator`
  - `sim = PokerSimulator(); sim.simulate_games_detailed(num_games=1000, num_players=6, strategy_profile='random')`

- Feature Engineering
  - `from src.features import encode_cards, encode_positions, create_action_features, compute_hand_strength, prepare_features`

- Training LogReg/XGB
  - `from src.models.logistic_regression import train_logistic_model, evaluate_logistic`
  - `from src.models.xgboost_model import train_xgboost_model, evaluate_xgboost`

- CFR/Deep CFR
  - `from src.models.cfr import train_cfr_from_data, evaluate_cfr_on_game_data`
  - `from src.models.deep_cfr import DeepCFRTrainer, DeepCFRModel` (optional)

## 9) Ergebnis-Interpretation (Beispiel)

Im Auszug des Reports vom 16.09.2025 zeigen sich:
- XGBoost mit höherer `accuracy` (~0.975) als LogReg (~0.951)
- Deep CFR liefert spezialisierte Metriken (z. B. `exploitability`) statt klassischer Klassifikationsscores (NaN für Accuracy, etc.)

Damit ist der Report über Modelle vergleichbar, ohne CFR/Deep CFR künstlich zu Klassifikatoren zu machen.

---

Fragen oder Probleme? Siehe Logs unter `experiments/logs` und `experiments/metrics/metrics.log`, oder führen Sie die Pipeline mit kleinerem `target_num_games` aus, um schneller zu iterieren.
