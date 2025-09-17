"""Reporting & Visualisierung (vereinheitlicht)."""
from __future__ import annotations
import logging
import pandas as pd
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)


def print_evaluation_summary(results_df: pd.DataFrame) -> None:
    numeric_cols = results_df.select_dtypes(include=np.number).columns.tolist()
    if not numeric_cols:
        logger.warning("Keine numerischen Metriken gefunden.")
        return
    logger.info("="*60)
    logger.info("MODEL EVALUATION SUMMARY")
    logger.info("="*60)
    for metric in numeric_cols:
        valid = results_df[results_df[metric].notna()]
        if valid.empty:
            continue
        best_model = valid[metric].idxmax()
        best_val = valid.loc[best_model, metric]
        logger.info(f"\n{metric.upper()}")
        sorted_models = valid.sort_values(by=metric, ascending=False)
        for i, (m, row) in enumerate(sorted_models.iterrows()):
            val = row[metric]
            if i == 0:
                logger.info(f"  *{m}: {val:.4f} (BEST)")
            else:
                diff = ((best_val - val)/best_val*100) if best_val else 0
                logger.info(f"   {m}: {val:.4f} ({diff:.1f}% lower)")
    logger.info("="*60)


def create_detailed_report(results_df: pd.DataFrame, output_file: Optional[str] = None) -> str:
    try:
        numeric_cols = results_df.select_dtypes(include=np.number).columns.tolist()
        lines = ["<html><body>", "<h1>Model Evaluation Report</h1>"]
        lines.append(f"<p>Generated: {pd.Timestamp.now()}</p>")
        if numeric_cols:
            lines.append("<h2>Summary</h2><ul>")
            for metric in numeric_cols:
                valid = results_df[results_df[metric].notna()]
                if valid.empty:
                    continue
                best_model = valid[metric].idxmax()
                best_val = valid.loc[best_model, metric]
                lines.append(f"<li>{metric}: <b>{best_model}</b> ({best_val:.4f})</li>")
            lines.append("</ul>")
        lines.append("<h2>Details</h2>")
        lines.append(results_df.to_html())
        lines.append("</body></html>")
        html = "\n".join(lines)
        if output_file:
            with open(output_file, 'w') as f:
                f.write(html)
            logger.info(f"Report gespeichert: {output_file}")
        return html
    except Exception as e:  # pragma: no cover
        logger.error(f"Report Fehler: {e}")
        return f"<html><body><h1>Error</h1><p>{e}</p></body></html>"

__all__ = ['print_evaluation_summary', 'create_detailed_report']
