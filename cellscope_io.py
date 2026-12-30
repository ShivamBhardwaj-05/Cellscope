"""Immuno-CellScope: reading uploaded files.

Supported: .h5ad, .csv, 10x Genomics .h5, and the three 10x matrix files
(matrix.mtx[.gz], barcodes.tsv[.gz], features.tsv[.gz] or genes.tsv).
"""
import gzip
import io
import os
import tempfile
from pathlib import Path

import pandas as pd
import scanpy as sc

import cellscope_core as core

HELP_TEXT = (
    "Upload one file (.h5ad, .csv or a 10x .h5), or the three 10x matrix files together "
    "(matrix.mtx, barcodes.tsv, features.tsv; .gz is fine)."
)


def file_role(name):
    """Which of the three 10x files is this? 'matrix', 'barcodes', 'features' or None."""
    n = str(name).lower()
    if "barcode" in n:
        return "barcodes"
    if "matrix" in n or n.endswith(".mtx") or n.endswith(".mtx.gz"):
        return "matrix"
    if "feature" in n or "gene" in n:
        return "features"
    return None


def _gz(raw):
    return raw if raw[:2] == b"\x1f\x8b" else gzip.compress(raw)


def _read_via_temp(f, suffix, reader):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(f.getvalue())
        path = tmp.name
    try:
        return reader(path)
    finally:
        os.remove(path)


def read_10x_trio(files):
    """Read matrix + barcodes + features files (compressed or not) into an AnnData object."""
    roles = {}
    for f in files:
        role = file_role(f.name)
        if role is None:
            raise ValueError(f"Could not tell what '{f.name}' is. {HELP_TEXT}")
        if role in roles:
            raise ValueError(f"Two files look like the {role} file ('{roles[role].name}' and '{f.name}'). {HELP_TEXT}")
        roles[role] = f
    missing = [r for r in ("matrix", "barcodes", "features") if r not in roles]
    if missing:
        raise ValueError(f"The 10x files are incomplete (missing: {', '.join(missing)}). {HELP_TEXT}")

    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        (d / "matrix.mtx.gz").write_bytes(_gz(roles["matrix"].getvalue()))
        (d / "barcodes.tsv.gz").write_bytes(_gz(roles["barcodes"].getvalue()))
        raw = roles["features"].getvalue()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        feats = pd.read_csv(io.BytesIO(raw), sep="\t", header=None, dtype=str)
        if feats.shape[1] == 1:      # genes only -> use the same text as the symbol
            feats[1] = feats[0]
        if feats.shape[1] == 2:      # older 10x files have no feature-type column
            feats[2] = "Gene Expression"
        (d / "features.tsv.gz").write_bytes(gzip.compress(feats.to_csv(sep="\t", header=False, index=False).encode()))
        adata = sc.read_10x_mtx(str(d), var_names="gene_symbols", make_unique=True)
    adata.uns["cellscope_note"] = "Read as 10x Genomics matrix files (Gene Expression features only)."
    return adata


def read_files(files, orientation="auto"):
    """Read what the user uploaded and return an AnnData object."""
    if len(files) == 0:
        raise ValueError("No file was uploaded.")
    if len(files) > 1:
        return read_10x_trio(files)

    f = files[0]
    name = f.name.lower()
    if name.endswith(".h5ad"):
        adata = _read_via_temp(f, ".h5ad", sc.read_h5ad)
    elif name.endswith(".h5"):
        try:
            adata = _read_via_temp(f, ".h5", sc.read_10x_h5)
        except Exception as e:
            raise ValueError(f"This .h5 file could not be read as 10x Genomics output (try the .h5ad version). Details: {e}")
        adata.uns["cellscope_note"] = "Read as a 10x Genomics .h5 file (Gene Expression features only)."
    elif name.endswith(".csv"):
        return core.csv_to_adata(pd.read_csv(f, index_col=0), orientation)
    elif name.endswith((".mtx", ".mtx.gz", ".tsv", ".tsv.gz")):
        raise ValueError(f"A 10x matrix needs all three files uploaded together. {HELP_TEXT}")
    else:
        raise ValueError(f"'{f.name}' is not a supported file type. {HELP_TEXT}")
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    return adata


# END OF cellscope_io.py
