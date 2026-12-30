"""Immuno-CellScope: automatic cell-type suggestions from a built-in immune marker panel.

No Streamlit code here. How it works, in plain words:
1. For every cluster and every marker gene we measure how widely the gene is detected (% of cells)
   and how specific it is (how much higher it is in this cluster than in the low end of the other clusters).
2. A cell type's score is the average of its best markers. "Negative" markers lower the score
   (for example, T-cell genes lower an NK-cell score).
3. The best-scoring type is suggested, with a confidence level and the genes that support it.
Gene names are matched ignoring capital letters, so human (CD3D) and mouse (Cd3d) data both work.
"""
import re
import time

import numpy as np
import pandas as pd
from scipy import sparse

# lineage -> (positive markers, negative markers)
LINEAGES = {
    "T cells": (["CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2", "CD2", "LCK", "IL7R"], []),
    "B cells": (["MS4A1", "CD79A", "CD79B", "CD19", "CD22", "BANK1"], ["MZB1", "JCHAIN", "SDC1"]),
    "Plasma cells": (["MZB1", "JCHAIN", "SDC1", "TNFRSF17", "XBP1", "IGKC", "IGHA1", "IGHG1"], ["MS4A1"]),
    "NK cells": (["NKG7", "GNLY", "PRF1", "KLRD1", "KLRF1", "NCAM1", "GZMB", "CTSW"], ["CD3D", "CD3E", "CD3G"]),
    "Monocytes": (["LYZ", "S100A8", "S100A9", "CD14", "FCN1", "VCAN", "CST3", "MS4A7", "FCGR3A", "LST1", "AIF1", "CTSS"],
                  ["FCER1A", "CLEC10A", "CD1C", "C1QA", "C1QB", "MRC1"]),
    "Macrophages": (["C1QA", "C1QB", "C1QC", "MRC1", "MARCO", "CD163", "VSIG4"], []),
    "Dendritic cells": (["FCER1A", "CLEC10A", "CD1C", "CLEC9A", "CD1E", "XCR1"], []),
    "Plasmacytoid DCs": (["LILRA4", "CLEC4C", "IL3RA", "PLD4", "TCF4", "IRF7"], []),
    "Megakaryocytes/platelets": (["PPBP", "PF4", "GNG11", "TUBB1", "GP9", "ITGA2B", "CAVIN2", "SDPR"], []),
    "Erythrocytes": (["HBB", "HBA1", "HBA2", "HBD", "ALAS2", "SLC4A1", "GYPA", "HBB-BS", "HBA-A1", "HBA-A2"], []),
    "Neutrophils": (["FCGR3B", "CXCR2", "CSF3R", "G0S2", "LY6G"], []),
    "Mast cells": (["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HDC"], []),
}
ALL_MARKERS = sorted({g for pos, neg in LINEAGES.values() for g in pos + neg}
                     | {"CD8A", "CD8B", "CD4", "FOXP3", "IL2RA", "CTLA4", "TIGIT", "IKZF2",
                        "VCAN", "S100A12", "FCGR3A", "MS4A7", "LST1", "AIF1", "IFITM3", "SERPINA1"})

PANEL_VERSION = "1.0"  # bump when the marker panel changes
NEG_WEIGHT = 0.7   # how strongly a negative marker lowers a score
MIN_SCORE = 0.25   # below this: "Unassigned"


def _natural_key(text):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(text))]


def _best(values, genes, k=None):
    """Average of the highest k values among `genes` (all present ones if k is None)."""
    if not genes:
        return 0.0
    vals = np.sort(np.asarray([values[g] for g in genes], dtype=float))[::-1]
    k = max(2, int(np.ceil(len(vals) / 2))) if k is None else min(k, len(vals))
    return float(vals[:k].mean())


def _subtype(lineage, row, cols):
    """Refine T cells and monocytes into subtypes when the evidence is clear."""
    have = lambda genes: [g for g in genes if g in cols]
    if lineage == "T cells":
        if "FOXP3" in cols and row["FOXP3"] >= 0.2 and _best(row, have(["FOXP3", "IL2RA", "CTLA4", "TIGIT", "IKZF2"]), 2) >= 0.3:
            return "Regulatory T cells", ["FOXP3", "IL2RA", "CTLA4"]
        cd8, cd4 = _best(row, have(["CD8A", "CD8B"]), 1), _best(row, have(["CD4"]), 1)
        if cd8 >= 0.3 and cd8 > cd4 + 0.1:
            return "CD8 T cells", ["CD8A", "CD8B"]
        if cd4 >= 0.25 and cd4 > cd8 + 0.1:
            return "CD4 T cells", ["CD4"]
    if lineage == "Monocytes":
        classical = _best(row, have(["CD14", "VCAN", "S100A8", "S100A9", "S100A12"]), 2)
        non_classical = _best(row, have(["FCGR3A", "MS4A7", "LST1", "AIF1", "IFITM3", "SERPINA1"]), 2)
        if classical >= 0.3 and classical > non_classical + 0.1:
            return "CD14+ monocytes", ["CD14", "VCAN", "S100A8"]
        if non_classical >= 0.3 and non_classical > classical + 0.1:
            return "FCGR3A+ monocytes", ["FCGR3A", "MS4A7", "LST1"]
    return lineage, []


def score_clusters(mean_df, pct_df, sizes, display=None):
    """mean_df / pct_df: clusters x genes (upper-case gene names). Returns (table, lineage score matrix)."""
    display = display or {}
    cols = set(mean_df.columns)
    # specificity = how much higher a gene is in this cluster than in the LOW end (20th percentile) of the
    # other clusters. Using the low end means a cell type split into several clusters still counts as specific.
    m = mean_df.to_numpy(dtype=float)
    n_cl = m.shape[0]
    others = np.zeros_like(m)
    if n_cl > 1:
        for i in range(n_cl):
            others[i] = np.quantile(np.delete(m, i, axis=0), 0.2, axis=0)
    top = m.max(axis=0, keepdims=True)
    top[top == 0] = np.nan
    spec = pd.DataFrame(np.nan_to_num(np.clip((m - others) / top, 0.0, None)), index=mean_df.index, columns=mean_df.columns)
    S = spec * pct_df.reindex_like(spec).fillna(0.0)

    scores = {}
    for name, (pos, neg) in LINEAGES.items():
        present = [g for g in pos if g in cols]
        if len(present) < 2:
            continue
        vals = np.array([_best(S.loc[c], present) for c in S.index])
        negp = [g for g in neg if g in cols]
        pen = S[negp].max(axis=1).to_numpy() if negp else np.zeros(len(S))
        scores[name] = np.clip(vals - NEG_WEIGHT * pen, 0.0, None)
    if not scores:
        raise ValueError("Too few known immune marker genes were found in this dataset.")
    lineage_scores = pd.DataFrame(scores, index=S.index)

    rows = []
    for c in S.index:
        ranked = lineage_scores.loc[c].sort_values(ascending=False)
        top, top_s = ranked.index[0], float(ranked.iloc[0])
        second = ranked.index[1] if len(ranked) > 1 and float(ranked.iloc[1]) >= 0.15 else ""
        margin = top_s - (float(ranked.iloc[1]) if len(ranked) > 1 else 0.0)
        n = int(sizes.get(c, 0))
        if top_s < MIN_SCORE:
            label, conf, evidence = "Unassigned", "none", []
        else:
            label, sub_genes = _subtype(top, S.loc[c], cols)
            conf = "high" if (top_s >= 0.5 and margin >= 0.25) else "medium" if (top_s >= 0.35 and margin >= 0.1) else "low"
            if n < 10:
                conf = "low"
            pool = {g: S.loc[c, g] for g in LINEAGES[top][0] + sub_genes if g in cols}
            evidence = [g for g, v in sorted(pool.items(), key=lambda kv: -kv[1])[:3] if v > 0.1]
        rows.append({
            "Cluster": str(c), "Suggested cell type": label, "Confidence": conf,
            "Score": round(top_s, 2), "Runner-up": second if label != "Unassigned" else "",
            "Evidence genes": ", ".join(display.get(g, g) for g in evidence), "Cells": n,
        })
    table = pd.DataFrame(rows)
    table["Suggested cell type"] = _make_unique(table["Cluster"], table["Suggested cell type"])
    return table, lineage_scores


def _make_unique(clusters, labels):
    """If several clusters get the same name, add the cluster name so they stay distinguishable."""
    labels = list(labels)
    counts = pd.Series(labels).value_counts()
    return [f"{lab} ({cl})" if counts[lab] > 1 else lab for cl, lab in zip(clusters, labels)]


def apply_names(adata, cluster_col, mapping, key="cell_type"):
    """Write per-cell names into adata.obs[key] from a {cluster: name} mapping."""
    clusters = adata.obs[cluster_col].astype(str).to_numpy()
    names = [mapping.get(c, c) for c in clusters]
    order = list(dict.fromkeys(mapping.get(c, c) for c in sorted(set(clusters), key=_natural_key)))
    adata.obs[key] = pd.Categorical(names, categories=order)


def annotate_dataset(adata, cluster_col, dataset_name, write=True):
    """Suggest cell types for each cluster (and store them in adata.obs['cell_type'] unless write=False)."""
    t0 = time.perf_counter()
    source = adata.raw if adata.raw is not None else adata
    upper = {str(g).upper(): g for g in source.var_names}
    wanted = [g for g in ALL_MARKERS if g in upper]
    if len(wanted) < 6:
        raise ValueError("Too few known immune marker genes were found, so cell types cannot be suggested.")
    X = source[:, [upper[g] for g in wanted]].X
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    X = np.asarray(X, dtype=float)
    if X.min() < 0:
        raise ValueError("Cell types need log-normalised data (this file contains scaled values).")
    clusters = adata.obs[cluster_col].astype(str).to_numpy()
    expr = pd.DataFrame(X, columns=wanted)
    mean_df = expr.groupby(clusters).mean().loc[sorted(set(clusters), key=_natural_key)]
    pct_df = (expr > 0).groupby(clusters).mean().loc[mean_df.index]
    sizes = pd.Series(clusters).value_counts()
    table, scores = score_clusters(mean_df, pct_df, sizes, display={g: upper[g] for g in wanted})
    if write:
        apply_names(adata, cluster_col, dict(zip(table["Cluster"], table["Suggested cell type"])))
    return {"table": table, "scores": scores, "cluster_col": cluster_col, "dataset": dataset_name,
            "panel_version": PANEL_VERSION, "seconds": round(time.perf_counter() - t0, 2)}


# END OF cellscope_celltypes.py
