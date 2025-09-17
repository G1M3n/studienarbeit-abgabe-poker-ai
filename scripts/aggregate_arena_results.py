#!/usr/bin/env python3
"""
Aggregiert Arena-Resultate (experiments/metrics/arena_results_*.json),
erstellt Tabellen mit 95%-Konfidenzintervallen und generiert Diagramme.

Outputs:
- experiments/metrics/arena_aggregate_summary.csv
- experiments/metrics/arena_aggregate_summary.md
- experiments/report/arena_results_report.md
- experiments/visualizations/arena/*.png

Hinweis: EV/Hand-Verläufe beziehen sich hier auf Trends über Runs (Zeit),
da per-Hand-Zeitreihen aktuell nicht geloggt werden. Für echte per-Hand-Kurven
kann die Arena um per-Hand-Logging erweitert werden.
"""

from __future__ import annotations
import os
import json
from dataclasses import dataclass
from typing import List, Dict, Any
from datetime import datetime

import numpy as np
import pandas as pd

try:
    import seaborn as sns  # type: ignore
except Exception:
    sns = None
import matplotlib.pyplot as plt


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
METRICS_DIR = os.path.join(PROJECT_DIR, "experiments", "metrics")
VIZ_DIR = os.path.join(PROJECT_DIR, "experiments", "visualizations", "arena")
REPORT_DIR = os.path.join(PROJECT_DIR, "experiments", "report")


def _ensure_dirs() -> None:
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)


def _read_jsons() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if not os.path.isdir(METRICS_DIR):
        return pd.DataFrame()
    for fname in os.listdir(METRICS_DIR):
        if not (fname.startswith("arena_results_") and fname.endswith(".json")):
            continue
        fpath = os.path.join(METRICS_DIR, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Normalize and append
            ts = data.get("timestamp")
            # Accept both basic TS and formatted
            try:
                ts_parsed = datetime.strptime(ts, "%Y%m%d_%H%M%S") if isinstance(ts, str) else None
            except Exception:
                ts_parsed = None
            rows.append({
                "timestamp": ts,
                "ts_parsed": ts_parsed,
                "seed": data.get("seed"),
                "hands": data.get("hands"),
                "players": data.get("players"),
                "p1": data.get("p1"),
                "p2": data.get("p2"),
                "run_group": data.get("run_group"),
                "winrate_p1": data.get("winrate_p1"),
                "winrate_p2": data.get("winrate_p2"),
                "avg_chip_delta_p1": data.get("avg_chip_delta_p1"),
                "avg_chip_delta_p2": data.get("avg_chip_delta_p2"),
                "avg_pot_per_hand": data.get("avg_pot_per_hand"),
                "source_file": fname,
            })
        except Exception as e:
            print(f"[WARN] Konnte {fname} nicht laden: {e}")
    df = pd.DataFrame(rows)
    if not df.empty and df["ts_parsed"].notna().any():
        df = df.sort_values(by="ts_parsed").reset_index(drop=True)
    return df


def _agg_ci(series: pd.Series) -> Dict[str, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    n = len(s)
    if n == 0:
        return {"mean": np.nan, "std": np.nan, "n": 0, "ci_low": np.nan, "ci_high": np.nan}
    mean = float(np.mean(s))
    std = float(np.std(s, ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 1 else 0.0
    ci = 1.96 * sem if n > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "n": n,
        "ci_low": mean - ci,
        "ci_high": mean + ci,
    }


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["matchup"] = df["p1"].astype(str) + " vs " + df["p2"].astype(str)
    groups = []
    for matchup, g in df.groupby("matchup"):
        row = {"matchup": matchup}
        for col in ["winrate_p1", "avg_chip_delta_p1", "avg_pot_per_hand", "hands"]:
            stats = _agg_ci(g[col])
            row[f"{col}_mean"] = stats["mean"]
            row[f"{col}_std"] = stats["std"]
            row[f"{col}_n"] = stats["n"]
            row[f"{col}_ci_low"] = stats["ci_low"]
            row[f"{col}_ci_high"] = stats["ci_high"]
        groups.append(row)
    agg = pd.DataFrame(groups).sort_values(by="matchup").reset_index(drop=True)
    return agg


def _save_tables(df: pd.DataFrame, agg: pd.DataFrame) -> None:
    # CSVs
    df.to_csv(os.path.join(METRICS_DIR, "arena_aggregate_raw_runs.csv"), index=False)
    agg.to_csv(os.path.join(METRICS_DIR, "arena_aggregate_summary.csv"), index=False)
    # Markdown Summary
    md = ["# Arena Aggregat-Zusammenfassung\n"]
    md.append("\n## Pro Matchup – Winrate P1 (Mittelwert ± 95% CI)\n")
    tmp = agg[["matchup", "winrate_p1_mean", "winrate_p1_ci_low", "winrate_p1_ci_high", "winrate_p1_n"]].copy()
    tmp.rename(columns={
        "winrate_p1_mean": "mean",
        "winrate_p1_ci_low": "ci_low",
        "winrate_p1_ci_high": "ci_high",
        "winrate_p1_n": "n",
    }, inplace=True)
    md.append(tmp.to_markdown(index=False))
    md.append("\n## Pro Matchup – EV/Hand P1 (Mittelwert ± 95% CI)\n")
    tmp2 = agg[["matchup", "avg_chip_delta_p1_mean", "avg_chip_delta_p1_ci_low", "avg_chip_delta_p1_ci_high", "avg_chip_delta_p1_n"]].copy()
    tmp2.rename(columns={
        "avg_chip_delta_p1_mean": "mean",
        "avg_chip_delta_p1_ci_low": "ci_low",
        "avg_chip_delta_p1_ci_high": "ci_high",
        "avg_chip_delta_p1_n": "n",
    }, inplace=True)
    md.append(tmp2.to_markdown(index=False))
    with open(os.path.join(METRICS_DIR, "arena_aggregate_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))


def _bar_with_ci(ax, xlabels: List[str], means: List[float], ci_lows: List[float], ci_highs: List[float], ylabel: str, title: str):
    x = np.arange(len(xlabels))
    y = np.array(means)
    yerr = np.vstack([y - np.array(ci_lows), np.array(ci_highs) - y])
    ax.bar(x, y, color="#4c72b0", alpha=0.85)
    ax.errorbar(x, y, yerr=yerr, fmt='none', ecolor='black', capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=25, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis='y', alpha=0.2)


def _make_plots(df: pd.DataFrame, agg: pd.DataFrame) -> Dict[str, str]:
    paths: Dict[str, str] = {}
    if df.empty or agg.empty:
        return paths
    # Barplots mit 95% CI
    fig, ax = plt.subplots(figsize=(10, 5))
    _bar_with_ci(
        ax,
        agg["matchup"].tolist(),
        agg["winrate_p1_mean"].tolist(),
        agg["winrate_p1_ci_low"].tolist(),
        agg["winrate_p1_ci_high"].tolist(),
        ylabel="Winrate P1",
        title="Winrate P1 je Matchup (±95% CI)",
    )
    out1 = os.path.join(VIZ_DIR, "winrate_p1_ci.png")
    fig.tight_layout()
    fig.savefig(out1, dpi=160)
    plt.close(fig)
    paths["winrate"] = out1

    fig, ax = plt.subplots(figsize=(10, 5))
    _bar_with_ci(
        ax,
        agg["matchup"].tolist(),
        agg["avg_chip_delta_p1_mean"].tolist(),
        agg["avg_chip_delta_p1_ci_low"].tolist(),
        agg["avg_chip_delta_p1_ci_high"].tolist(),
        ylabel="EV/Hand (Chips)",
        title="EV/Hand P1 je Matchup (±95% CI)",
    )
    out2 = os.path.join(VIZ_DIR, "ev_per_hand_p1_ci.png")
    fig.tight_layout()
    fig.savefig(out2, dpi=160)
    plt.close(fig)
    paths["ev_hand"] = out2

    # Trend über Zeit: EV/Hand P1
    if df["ts_parsed"].notna().any():
        fig, ax = plt.subplots(figsize=(10, 5))
        if sns is not None:
            sns.lineplot(data=df.sort_values("ts_parsed"), x="ts_parsed", y="avg_chip_delta_p1", hue="matchup", ax=ax)
        else:
            for matchup, g in df.sort_values("ts_parsed").groupby("p1"):
                ax.plot(g["ts_parsed"], g["avg_chip_delta_p1"], label=str(matchup))
            ax.legend()
        ax.set_title("EV/Hand P1 – Trend über Runs")
        ax.set_xlabel("Zeit")
        ax.set_ylabel("EV/Hand (Chips)")
        ax.grid(axis='y', alpha=0.2)
        out3 = os.path.join(VIZ_DIR, "ev_per_hand_trend.png")
        fig.tight_layout()
        fig.savefig(out3, dpi=160)
        plt.close(fig)
        paths["trend"] = out3
    return paths


def _write_report(agg: pd.DataFrame, paths: Dict[str, str]) -> None:
    lines = ["# Arena Ergebnisse – Zusammenfassung",""]
    lines.append("Diese Auswertung aggregiert alle vorhandenen Arena-JSON-Logs und zeigt Mittelwerte mit 95%-CI.")
    lines.append("")
    if not agg.empty:
        lines.append("## Top-Zusammenfassung je Matchup")
        sum_cols = [
            "matchup",
            "winrate_p1_mean","winrate_p1_ci_low","winrate_p1_ci_high","winrate_p1_n",
            "avg_chip_delta_p1_mean","avg_chip_delta_p1_ci_low","avg_chip_delta_p1_ci_high",
            "avg_pot_per_hand_mean",
        ]
        view = agg[sum_cols].copy()
        view.rename(columns={
            "winrate_p1_mean":"winrate_p1_mean",
            "winrate_p1_ci_low":"winrate_p1_ci_low",
            "winrate_p1_ci_high":"winrate_p1_ci_high",
            "winrate_p1_n":"n_runs",
            "avg_chip_delta_p1_mean":"ev_per_hand_p1_mean",
            "avg_chip_delta_p1_ci_low":"ev_per_hand_p1_ci_low",
            "avg_chip_delta_p1_ci_high":"ev_per_hand_p1_ci_high",
            "avg_pot_per_hand_mean":"avg_pot_per_hand_mean",
        }, inplace=True)
        lines.append(view.to_markdown(index=False))
        lines.append("")
    if paths:
        lines.append("## Diagramme")
        for title, p in [
            ("Winrate P1 (±95% CI)", paths.get("winrate")),
            ("EV/Hand P1 (±95% CI)", paths.get("ev_hand")),
            ("EV/Hand Trend über Runs", paths.get("trend")),
        ]:
            if p and os.path.exists(p):
                lines.append(f"### {title}")
                rel = os.path.relpath(p, start=os.path.dirname(REPORT_DIR)) if os.path.isdir(REPORT_DIR) else p
                lines.append(f"![{title}]({p})")
                lines.append("")
    out_md = os.path.join(REPORT_DIR, "arena_results_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Report geschrieben: {out_md}")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Aggregate Arena Results")
    ap.add_argument("--tag", type=str, default=None, help="Optional: Nur Runs mit diesem run_group-Tag aggregieren")
    args = ap.parse_args()
    _ensure_dirs()
    df = _read_jsons()
    if df.empty:
        print(f"Keine Arena JSON Logs in {METRICS_DIR} gefunden.")
        return 0
    if args.tag:
        before = len(df)
        df = df[df["run_group"].astype(str) == args.tag]
        print(f"Gefiltert auf Tag='{args.tag}': {len(df)} / {before} Runs")
    # Ableitungen
    df["matchup"] = df["p1"].astype(str) + " vs " + df["p2"].astype(str)
    agg = aggregate(df)
    _save_tables(df, agg)
    paths = _make_plots(df, agg)
    _write_report(agg, paths)
    print(f"Aggregiert: {len(df)} Runs, {len(agg)} Matchups. Dateien unter {METRICS_DIR} und {VIZ_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
