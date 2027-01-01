"""Immuno-CellScope: quality-control numbers for every cell (no Streamlit code).

For raw count data we measure, BEFORE any filtering, how many genes and counts each cell has and what
share of its counts come from mitochondrial genes. These numbers feed the QC report and the run log.
"""
import numpy as np
import pandas as pd
from scipy import sparse


def compute_cell_qc(adata):
    """Per-cell table: n_genes, total_counts, pct_mito (NaN if the data has no MT- genes)."""
    X = adata.X if sparse.issparse(adata.X) else sparse.csr_matrix(adata.X)
    n_genes = np.asarray((X > 0).sum(axis=1)).ravel()
    total = np.asarray(X.sum(axis=1)).ravel()
    mito = np.asarray(adata.var_names.str.upper().str.startswith("MT-"))
    if mito.any():
        pct = 100.0 * np.asarray(X[:, mito].sum(axis=1)).ravel() / np.maximum(total, 1.0)
    else:
        pct = np.full(len(total), np.nan)
    index = pd.Index([str(x) for x in adata.obs_names])
    return pd.DataFrame({"n_genes": n_genes, "total_counts": total, "pct_mito": pct}, index=index)


def mark_kept(qc, adata_after):
    """Add a True/False column: did this cell survive quality control?"""
    qc["kept"] = qc.index.isin(set(str(x) for x in adata_after.obs_names))
    return qc


def _median(series):
    return None if series.isna().all() else round(float(series.median()), 2)


def summarise_qc(qc, params):
    kept = qc[qc["kept"]]
    return {
        "cells_total": int(len(qc)), "cells_kept": int(len(kept)), "cells_removed": int(len(qc) - len(kept)),
        "min_genes_per_cell": params.get("min_genes_per_cell"), "max_mito_percent": params.get("max_mito_percent"),
        "median_genes_all_cells": _median(qc["n_genes"]), "median_genes_kept_cells": _median(kept["n_genes"]),
        "median_counts_all_cells": _median(qc["total_counts"]), "median_counts_kept_cells": _median(kept["total_counts"]),
        "median_pct_mito_all_cells": _median(qc["pct_mito"]), "median_pct_mito_kept_cells": _median(kept["pct_mito"]),
        "mito_genes_present": bool(qc["pct_mito"].notna().any()),
    }


def advice(summary):
    """Plain-language observations. General guidance only, not strict rules."""
    notes = []
    total = max(summary["cells_total"], 1)
    if summary["cells_removed"] / total > 0.3:
        notes.append("More than 30% of cells were removed. Check the sample quality, or whether the file already had low-quality cells removed.")
    if (summary["median_genes_kept_cells"] or 0) < 500:
        notes.append("The median cell has fewer than 500 detected genes, which suggests shallow sequencing or a very small gene panel.")
    mito = summary["median_pct_mito_kept_cells"]
    if mito is not None and mito > 10:
        notes.append("The median mitochondrial share is above 10%, which can mean stressed or dying cells.")
    if not summary["mito_genes_present"]:
        notes.append("No mitochondrial (MT-) genes were found, so the mitochondrial filter was skipped.")
    if not notes:
        notes.append("Nothing unusual stood out. Typical healthy samples keep most cells with a low mitochondrial share.")
    return notes


# END OF cellscope_qc.py
