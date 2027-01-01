"""Immuno-CellScope: the run log.

A run log records exactly what was done to the data (settings, random seed, software versions,
timings, cell-type suggestions, differential-expression runs) so a methods section can be written
and a reviewer can check or repeat the analysis. No Streamlit code here.
"""
import json
import sys
from datetime import datetime, timezone
from importlib import metadata

APP_NAME = "Immuno-CellScope"
APP_VERSION = "0.4.0"
APP_URL = "https://immuno-cellscope.streamlit.app"
PACKAGES = ["scanpy", "anndata", "numpy", "pandas", "scipy", "scikit-learn", "igraph", "plotly", "streamlit"]

REFERENCES = [
    "Wolf FA, Angerer P, Theis FJ. SCANPY: large-scale single-cell gene expression data analysis. Genome Biology 19, 15 (2018).",
    "Traag VA, Waltman L, van Eck NJ. From Louvain to Leiden: guaranteeing well-connected communities. Scientific Reports 9, 5233 (2019).",
    "McInnes L, Healy J, Melville J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426 (2018).",
]


def library_versions():
    out = {"python": sys.version.split()[0]}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = "not installed"
    return out


def now_utc():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def timing_rows(info):
    """Rows for a small table: step name and seconds, plus the total."""
    rows = [{"Step": name, "Seconds": secs} for name, secs in info.get("timings", [])]
    if rows:
        rows.append({"Step": "Total", "Seconds": round(sum(r["Seconds"] for r in rows), 1)})
    return rows


def de_entry(group_col, target, reference, fc_cutoff, padj_cutoff, min_pct):
    """One differential-expression run, as recorded in the log."""
    return {
        "time_utc": now_utc(),
        "grouping_column": group_col,
        "group_A": target,
        "group_B": reference,
        "method": "Wilcoxon rank-sum test (Scanpy rank_genes_groups), Benjamini-Hochberg adjusted p-values",
        "display_cutoffs_when_run": {"log2_fold_change": fc_cutoff, "adjusted_p_value": padj_cutoff, "min_percent_cells_expressing": min_pct},
    }


def _cell_type_section(annotation):
    if not annotation or "table" not in annotation:
        return None
    table = annotation["table"]
    original = annotation.get("original_names") or table["Suggested cell type"].tolist()
    clusters = []
    for i, row in enumerate(table.to_dict("records")):
        clusters.append({
            "cluster": row["Cluster"], "suggested_name": original[i], "final_name": row["Suggested cell type"],
            "confidence": row["Confidence"], "score": row["Score"], "evidence_genes": row["Evidence genes"], "cells": row["Cells"],
        })
    return {
        "method": "Each cluster was scored against a built-in immune marker panel (specificity x fraction of cells expressing; "
                  "negative markers lower a score). Names can be edited by the user.",
        "panel_version": annotation.get("panel_version", ""),
        "clustering_column": annotation.get("cluster_col", ""),
        "clusters": clusters,
    }


def build_run_log(dataset_name, is_sample, adata, info, annotation, de_history, group_col):
    info = info or {}
    log = {
        "software": {"name": APP_NAME, "version": APP_VERSION, "url": APP_URL},
        "created_utc": now_utc(),
        "dataset": {
            "name": dataset_name,
            "source": "built-in sample (Scanpy pbmc3k_processed)" if is_sample else "uploaded by the user",
            "cells_in_analysis": int(adata.n_obs),
            "genes_in_analysis": int(adata.raw.n_vars if adata.raw is not None else adata.n_vars),
            "grouping_column_in_use": group_col,
            "input_note": adata.uns.get("cellscope_note", ""),
        },
        "processing": {
            "data_type_detected": info.get("kind"),
            "cells_before": info.get("cells_before"), "cells_after": info.get("cells_after"),
            "removed_cells_too_few_genes": info.get("removed_cells_qc"), "removed_cells_high_mito": info.get("removed_high_mito"),
            "parameters": info.get("params", {}),
            "quality_control_summary": info.get("qc_summary"),
            "step_seconds": dict(info.get("timings", [])),
            "clustering": info.get("clusterer"),
            "notes": info.get("notes", []),
        },
        "cell_type_suggestions": _cell_type_section(annotation),
        "differential_expression_runs": list(de_history or []),
        "library_versions": library_versions(),
        "please_cite": REFERENCES + [f"{APP_NAME} v{APP_VERSION} ({APP_URL}), accessed {now_utc()[:10]}."],
    }
    return log


def to_json(log):
    return json.dumps(log, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# END OF cellscope_runlog.py
