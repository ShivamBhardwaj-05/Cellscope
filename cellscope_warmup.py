"""Immuno-CellScope: pre-compile the heavy maths once, in the background.

Some of the libraries behind UMAP compile themselves the first time they run, which can take most of a
minute. Running a tiny dataset through the same steps when the app starts means a real upload does not
have to wait for that. If anything fails here it is ignored; the app works the same, just slower at first.
"""
import threading

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse


def _warm():
    try:
        rng = np.random.default_rng(0)
        adata = ad.AnnData(sparse.csr_matrix(rng.poisson(1.0, (300, 200)).astype(np.float32)))
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.pca(adata, n_comps=10, random_state=0)
        sc.pp.neighbors(adata, n_neighbors=10, n_pcs=10, random_state=0)
        sc.tl.umap(adata, random_state=0)
        sc.tl.leiden(adata, key_added="leiden", flavor="igraph", n_iterations=2, directed=False, random_state=0)
    except Exception:
        pass


def start():
    thread = threading.Thread(target=_warm, daemon=True)
    thread.start()
    return thread


# END OF cellscope_warmup.py
