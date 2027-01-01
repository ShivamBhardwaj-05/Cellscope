"""Immuno-CellScope: scientific helper functions.

This file contains NO Streamlit code. Keeping the science separate from the
screen layout (app.py) makes each part easier to test and to fix.
"""
import re
import time
from contextlib import contextmanager

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

import cellscope_qc as qcmod

# Genes shown first in the gene search box (only those present in the data).
IMMUNE_MARKERS = [
    # T cells
    "CD3D", "CD3E", "CD3G", "CD4", "CD8A", "CD8B", "IL7R", "CCR7", "SELL", "LEF1", "TCF7",
    "FOXP3", "IL2RA", "CTLA4", "PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX",
    # NK / cytotoxic
    "NKG7", "GNLY", "PRF1", "GZMA", "GZMB", "GZMH", "GZMK", "KLRD1", "KLRB1", "NCAM1",
    # B cells / plasma cells
    "MS4A1", "CD79A", "CD79B", "CD19", "CD74", "IGHM", "IGKC", "JCHAIN", "MZB1", "SDC1",
    # Myeloid
    "CD14", "LYZ", "S100A8", "S100A9", "FCGR3A", "MS4A7", "CST3", "CD68", "CSF1R", "ITGAM",
    "FCER1A", "CLEC10A", "CD1C", "LILRA4", "IRF7",
    # Platelets / other
    "PPBP", "PF4", "HBB",
    # Antigen presentation and signalling
    "HLA-DRA", "HLA-DRB1", "HLA-DQA1", "HLA-DPB1", "B2M",
    "IFNG", "TNF", "IL2", "IL6", "IL10", "IL1B", "CXCL8", "STAT1", "ISG15", "IFIT1", "MX1",
]

# Column names we prefer when choosing how to group cells.
GROUP_COLUMN_PRIORITY = [
    "cell_type", "celltype", "cell_types", "cell_type_annotation", "annotation",
    "louvain", "leiden", "clusters", "cluster", "seurat_clusters",
]

LFC_CAP = 10.0  # fold-changes beyond +/-10 are drawn at +/-10

_BARCODE = re.compile(r"^[ACGTN]{8,}([-_.][A-Za-z0-9]+)?$")


# ---------------------------------------------------------------------------
# Reading data
# ---------------------------------------------------------------------------
def looks_like_barcodes(labels, n=50):
    """True if most labels look like 10x-style cell barcodes (e.g. AAACATAC-1)."""
    sample = [str(x) for x in list(labels)[:n]]
    if not sample:
        return False
    hits = sum(bool(_BARCODE.match(s)) for s in sample)
    return hits / len(sample) >= 0.6


def orient_dataframe(df, orientation="auto"):
    """Return (cells x genes table, short explanation).

    orientation: "auto", "cells" (rows are cells) or "genes" (rows are genes).
    """
    if orientation == "cells":
        rows_are_cells, how = True, "you chose: rows are cells"
    elif orientation == "genes":
        rows_are_cells, how = False, "you chose: rows are genes"
    else:
        bc_rows = looks_like_barcodes(df.index)
        bc_cols = looks_like_barcodes(df.columns)
        if bc_cols and not bc_rows:
            rows_are_cells, how = False, "column names look like cell barcodes"
        elif bc_rows and not bc_cols:
            rows_are_cells, how = True, "row names look like cell barcodes"
        elif df.shape[0] > 10000 and df.shape[0] > df.shape[1]:
            rows_are_cells, how = False, "many more rows than columns, so rows are probably genes"
        else:
            rows_are_cells, how = True, "assumed rows are cells"
    if not rows_are_cells:
        df = df.T
    note = f"CSV read as {df.shape[0]:,} cells x {df.shape[1]:,} genes ({how})."
    return df, note


def csv_to_adata(df, orientation="auto"):
    """Turn a CSV table into an AnnData object (cells x genes)."""
    df, note = orient_dataframe(df, orientation)
    if df.shape[0] < 2 or df.shape[1] < 2:
        raise ValueError("The table is too small. It needs at least 2 cells and 2 genes.")
    matrix = sparse.csr_matrix(df.to_numpy(dtype=np.float32))
    adata = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=df.index.astype(str)),
        var=pd.DataFrame(index=df.columns.astype(str)),
    )
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    adata.uns["cellscope_note"] = note
    return adata


# ---------------------------------------------------------------------------
# Working out what kind of data we have
# ---------------------------------------------------------------------------
def sample_values(X, n_rows=300):
    """Look at the first few hundred cells to guess how the data was processed."""
    sub = X[:n_rows]
    if sparse.issparse(sub):
        return np.asarray(sub.data)
    return np.asarray(sub).ravel()


def kind_from_values(vals):
    """counts | normalized | lognorm | scaled | empty"""
    if vals.size == 0 or not np.any(vals):
        return "empty"
    if vals.min() < 0:
        return "scaled"
    if np.allclose(vals, np.round(vals)):
        return "counts"
    return "normalized" if vals.max() > 30 else "lognorm"


def detect_kind(adata):
    return kind_from_values(sample_values(adata.X))


def _is_groupable(series):
    return (
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    )


def candidate_group_columns(obs, min_groups=2, max_groups=40):
    """Columns of the cell table that can be used to group cells (best first)."""
    found = []
    for col in obs.columns:
        s = obs[col]
        if _is_groupable(s) and min_groups <= s.nunique() <= max_groups:
            found.append(col)
    lowered = {str(c).lower(): c for c in found}
    preferred = [lowered[p] for p in GROUP_COLUMN_PRIORITY if p in lowered]
    others = [c for c in found if c not in preferred]
    return preferred + others


def ordered_gene_list(names):
    """Immune marker genes first, then everything else alphabetically."""
    names = [str(n) for n in names]
    present = set(names)
    first = [g for g in IMMUNE_MARKERS if g in present]
    first_set = set(first)
    rest = sorted(g for g in names if g not in first_set)
    return first + rest


# ---------------------------------------------------------------------------
# Processing raw data: QC -> normalise -> PCA -> UMAP -> clusters
# ---------------------------------------------------------------------------
def _label_clusters(adata, labels, key):
    labels = pd.Series(np.asarray(labels).astype(str))
    order = sorted(labels.unique(), key=lambda s: int(s))
    adata.obs[key] = pd.Categorical(
        [f"Cluster {x}" for x in labels], categories=[f"Cluster {x}" for x in order]
    )


SEED = 0  # every random step uses this seed, so the same file always gives the same result


@contextmanager
def _timed(info, name):
    """Record how many seconds a step takes (shown to the user and saved in the run log)."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        info["timings"].append((name, round(time.perf_counter() - t0, 2)))


def add_clusters(adata, resolution=1.0, key="leiden"):
    """Cluster cells with Leiden; fall back to k-means if Leiden is unavailable."""
    try:
        sc.tl.leiden(
            adata, resolution=resolution, key_added=key,
            flavor="igraph", n_iterations=2, directed=False, random_state=SEED,
        )
        _label_clusters(adata, adata.obs[key].astype(str).to_numpy(), key)
        return "Leiden graph clustering"
    except Exception:
        from sklearn.cluster import KMeans

        k = int(max(2, min(8, adata.n_obs // 20)))
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(adata.obsm["X_pca"])
        _label_clusters(adata, labels, key)
        return "k-means clustering (Leiden was unavailable)"


def preprocess(adata, kind, resolution=1.0):
    """Standard single-cell workflow. Returns (processed adata, info dict)."""
    info = {
        "kind": kind,
        "cells_before": int(adata.n_obs),
        "genes_before": int(adata.n_vars),
        "removed_cells_qc": 0,
        "removed_high_mito": 0,
        "clusterer": "",
        "notes": [],
        "timings": [],
        "params": {"random_seed": SEED},
    }
    par = info["params"]
    if kind == "empty":
        raise ValueError("The matrix contains only zeros.")

    if not sparse.issparse(adata.X):
        adata.X = sparse.csr_matrix(adata.X)
    adata.X = adata.X.astype(np.float32)

    if kind == "counts":
        min_genes = int(min(200, max(10, adata.n_vars // 20)))
        par.update(min_genes_per_cell=min_genes, min_cells_per_gene=3, max_mito_percent=20, target_sum=10000)
        with _timed(info, "Quality control"):
            qc_table = qcmod.compute_cell_qc(adata)  # measured before any cell is removed
            before = adata.n_obs
            sc.pp.filter_cells(adata, min_genes=min_genes)
            sc.pp.filter_genes(adata, min_cells=3)
            info["removed_cells_qc"] = int(before - adata.n_obs)

            mito = np.asarray(adata.var_names.str.upper().str.startswith("MT-"))
            adata.var["mt"] = mito
            if mito.any():
                sc.pp.calculate_qc_metrics(
                    adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
                )
                keep = (adata.obs["pct_counts_mt"] < 20).to_numpy()
                info["removed_high_mito"] = int((~keep).sum())
                adata = adata[keep].copy()
            else:
                info["notes"].append("No mitochondrial (MT-) genes found, so the mito filter was skipped.")
        if adata.n_obs < 30:
            raise ValueError("Fewer than 30 cells passed quality control. Check that this is a cells x genes count table.")
        info["qc"] = qcmod.mark_kept(qc_table, adata)
        info["qc_summary"] = qcmod.summarise_qc(info["qc"], par)
        with _timed(info, "Normalisation"):
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
    elif kind == "normalized":
        with _timed(info, "Normalisation"):
            sc.pp.log1p(adata)
        info["notes"].append("Values looked normalised but not log-transformed, so log1p was applied.")
    elif kind == "lognorm":
        info["notes"].append("Values looked already log-normalised, so no normalisation was applied.")
    elif kind == "scaled":
        info["notes"].append(
            "Values include negatives (scaled data). Gene plots will show scaled values, and "
            "differential expression is less reliable. Upload raw counts if you can."
        )

    if adata.n_obs < 30:
        raise ValueError("Fewer than 30 cells are available, which is too few to cluster.")

    if kind != "scaled":
        with _timed(info, "Variable genes and scaling"):
            if adata.n_vars > 300:
                n_top = int(min(2000, adata.n_vars - 1))
                par.update(n_top_variable_genes=n_top, variable_gene_method="seurat")
                sc.pp.highly_variable_genes(adata, n_top_genes=n_top, flavor="seurat")
                adata.raw = adata.copy()  # keep all genes (log-normalised) for plots and DE
                adata = adata[:, adata.var["highly_variable"].to_numpy()].copy()
            else:
                adata.raw = adata.copy()
            par["scale_max_value"] = 10
            sc.pp.scale(adata, max_value=10)

    n_comps = int(min(30, adata.n_obs - 1, adata.n_vars - 1))
    if n_comps < 2:
        raise ValueError("Not enough genes or cells to run PCA.")
    n_nb = int(min(15, adata.n_obs - 1))
    par.update(n_pcs=n_comps, n_neighbors=n_nb, leiden_resolution=resolution, leiden_flavor="igraph", leiden_n_iterations=2)
    with _timed(info, "PCA"):
        sc.pp.pca(adata, n_comps=n_comps, random_state=SEED)
    with _timed(info, "Neighbours"):
        sc.pp.neighbors(adata, n_neighbors=n_nb, n_pcs=n_comps, random_state=SEED)
    with _timed(info, "UMAP"):
        sc.tl.umap(adata, random_state=SEED)
    with _timed(info, "Clustering"):
        info["clusterer"] = add_clusters(adata, resolution)

    info["cells_after"] = int(adata.n_obs)
    info["genes_after"] = int(adata.raw.n_vars if adata.raw is not None else adata.n_vars)
    info["total_seconds"] = round(sum(t for _, t in info["timings"]), 1)
    return adata, info


def describe_processing(info):
    """Plain-English lines describing what was done to the data."""
    kind = info.get("kind", "")
    if kind == "processed":
        return ["This file already contained UMAP coordinates and cell groups, so no extra processing was applied."]
    text = {
        "counts": "Raw counts detected. Applied quality control, normalisation to 10,000 counts per cell and a log transform.",
        "normalized": "Normalised values detected. Applied a log transform.",
        "lognorm": "Log-normalised values detected. No normalisation applied.",
        "scaled": "Scaled values detected. Normalisation skipped.",
    }.get(kind, "")
    lines = [text]
    if kind == "counts":
        lines.append(
            f"Cells: {info.get('cells_before', 0):,} -> {info.get('cells_after', 0):,} after quality control "
            f"(removed {info.get('removed_cells_qc', 0):,} with too few genes and "
            f"{info.get('removed_high_mito', 0):,} with over 20% mitochondrial reads)."
        )
    if kind != "scaled":
        lines.append("Used up to the 2,000 most variable genes for PCA, UMAP and clustering (fewer if the file has fewer genes). All genes remain searchable.")
    if info.get("clusterer"):
        lines.append(f"Grouping: {info['clusterer']}.")
    lines.extend(info.get("notes", []))
    return [ln for ln in lines if ln]


# ---------------------------------------------------------------------------
# Gene expression
# ---------------------------------------------------------------------------
def get_gene_values(adata, gene):
    """Expression of one gene in every cell, as a flat array."""
    if adata.raw is not None and gene in adata.raw.var_names:
        vals = adata.raw[:, gene].X
    else:
        vals = adata[:, gene].X
    if sparse.issparse(vals):
        vals = vals.toarray()
    return np.asarray(vals, dtype=float).ravel()


# ---------------------------------------------------------------------------
# Differential expression
# ---------------------------------------------------------------------------
def pct_expressing(X, mask):
    """Fraction of the selected cells in which each gene is detected (> 0)."""
    sub = X[mask]
    n = max(int(sub.shape[0]), 1)
    if sparse.issparse(sub):
        detected = np.asarray((sub > 0).sum(axis=0)).ravel()
    else:
        detected = (np.asarray(sub) > 0).sum(axis=0)
    return detected / n


def is_non_negative(X):
    try:
        return bool(X.min() >= 0)
    except Exception:
        return False


def annotate_de(df, X, var_names, mask_a, mask_b):
    """Add %-cells-expressing columns and a display-safe fold-change column."""
    df = df.copy()
    if is_non_negative(X):
        pct_a = pct_expressing(X, mask_a)
        pct_b = pct_expressing(X, mask_b)
        idx = pd.Index(var_names).get_indexer(df["names"])
        ok = idx >= 0
        safe = np.where(ok, idx, 0)
        df["pct_target"] = np.where(ok, pct_a[safe], np.nan)
        df["pct_reference"] = np.where(ok, pct_b[safe], np.nan)
    else:
        df["pct_target"] = np.nan
        df["pct_reference"] = np.nan
    df["lfc_plot"] = df["logfoldchanges"].astype(float).clip(-LFC_CAP, LFC_CAP)
    return df


def passes_min_pct(df, min_fraction):
    """True for genes detected in at least min_fraction of cells in either group."""
    too_low = (df["pct_target"] < min_fraction) & (df["pct_reference"] < min_fraction)
    return ~too_low.to_numpy()


def label_regulation(df, fc_cutoff, padj_cutoff):
    up = (df["lfc_plot"] >= fc_cutoff) & (df["pvals_adj"] < padj_cutoff)
    down = (df["lfc_plot"] <= -fc_cutoff) & (df["pvals_adj"] < padj_cutoff)
    return np.select([up.to_numpy(), down.to_numpy()], ["Upregulated", "Downregulated"], default="Not significant")


def run_de(adata, groupby, target, reference=None, key="cellscope_de"):
    """Wilcoxon rank-sum test: target group vs one other group (or all the rest)."""
    adata.obs[groupby] = adata.obs[groupby].astype(str).astype("category")
    target = str(target)
    use_raw = adata.raw is not None
    sc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        groups=[target],
        reference="rest" if reference is None else str(reference),
        method="wilcoxon",
        use_raw=use_raw,
        key_added=key,
    )
    df = sc.get.rank_genes_groups_df(adata, group=target, key=key)

    labels = adata.obs[groupby].astype(str).to_numpy()
    mask_a = labels == target
    mask_b = ~mask_a if reference is None else labels == str(reference)
    if use_raw:
        X, var_names = adata.raw.X, adata.raw.var_names
    else:
        X, var_names = adata.X, adata.var_names
    return annotate_de(df, X, var_names, mask_a, mask_b)


# END OF cellscope_core.py
