#!/usr/bin/env python3
"""
Trainiert ein Multi-State CFR-Modell und evaluiert es auf verarbeiteten Daten.

Beispiel:
  python scripts/train_cfr_multi.py --iterations 3000 --states 24 --players 2 \
    --data data/processed/poker_training_data_cleaned.csv --sample 1500
"""
import argparse
import json
import os
from datetime import datetime

import pandas as pd

from src.models.cfr import (
    CFRTrainer,
    create_diversified_start_states,
    evaluate_cfr_on_game_data,
    save_cfr_model,
)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate Multi-State CFR")
    parser.add_argument("--iterations", type=int, default=3000, help="CFR Iterationen")
    parser.add_argument("--states", type=int, default=24, help="Anzahl Startzustände")
    parser.add_argument("--players", type=int, default=2, help="Anzahl Spieler")
    parser.add_argument(
        "--data",
        type=str,
        default="data/processed/poker_training_data_cleaned.csv",
        help="Pfad zu verarbeiteten Daten (CSV)",
    )
    parser.add_argument("--sample", type=int, default=2000, help="Eval-Stichprobe (Zeilen)")
    parser.add_argument("--diagnostic", action="store_true", help="Diagnostic Mode aktivieren")
    parser.add_argument("--out-prefix", type=str, default="cfr_multi", help="Prefix für Artefakte")
    args = parser.parse_args()

    # Diversifizierte Startzustände
    states = create_diversified_start_states(
        num_players=args.players, n_states=args.states, include_late_rounds=True
    )

    # Trainer konfigurieren
    trainer = CFRTrainer(
        max_recursion_depth=200,
        exploration=0.05,
        iterate_all_players=True,
        enable_pruning=False if args.diagnostic else False,
        use_node_budget=False if args.diagnostic else False,
        enable_regret_discount=False if args.diagnostic else False,
        enable_small_regret_boost=False if args.diagnostic else False,
        diagnostic_mode=args.diagnostic or True,
    )

    # Training
    result = trainer.train_cfr_multi(states, num_iterations=args.iterations)
    avg = result["average_strategy"]
    print(f"Trained info_sets: {len(avg)}")

    # Speichern des Modells
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{args.out_prefix}_{timestamp}.pkl"
    model_path = save_cfr_model(result, filename=model_name)
    print("Saved model:", model_path)

    # Basisverzeichnisse bestimmen (Skript liegt in poker-algorithms/scripts)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.abspath(os.path.join(script_dir, ".."))  # poker-algorithms
    repo_root = os.path.abspath(os.path.join(project_dir, ".."))

    # Evaluation laden (robuste Auflösung relativ zu poker-algorithms oder Repo-Root)
    data_path = args.data
    if not os.path.isabs(data_path):
        candidates = [
            os.path.join(project_dir, data_path),
            os.path.join(repo_root, data_path),
            os.path.join(os.getcwd(), data_path),
        ]
        data_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    df = pd.read_csv(data_path)
    if args.sample and len(df) > args.sample:
        df = df.sample(n=args.sample, random_state=42)

    metrics = evaluate_cfr_on_game_data(avg, df, use_abstract_info=True)

    # Metriken speichern
    metrics_dir = os.path.join(project_dir, "experiments", "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_path = os.path.join(
        metrics_dir, f"{args.out_prefix}_eval_{timestamp}.json"
    )
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("Saved metrics:", metrics_path)

    # Kurze Zusammenfassung drucken
    keep = [
        "accuracy",
        "total_predictions",
        "strategy_coverage_exact",
        "strategy_coverage_any",
        "raw_hits",
        "abstract_hits",
        "prefix_hits",
        "round_only_hits",
        "cfr_decisions",
        "heuristic_decisions",
    ]
    summary = {k: metrics.get(k) for k in keep}
    print("Summary:", summary)


if __name__ == "__main__":
    main()
