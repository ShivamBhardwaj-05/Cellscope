"""Immuno-CellScope: the Streamlit screen.

The science lives in cellscope_core.py and the four result tabs in cellscope_tabs.py.
This file builds the page frame: settings, sidebar, loading and processing.
Secrets (webhook, Pro keys) come from the Streamlit Secrets box, never from here.
"""
import hmac
import json
import time
from types import SimpleNamespace

import pandas as pd
import requests
import scanpy as sc
import streamlit as st

import cellscope_celltypes as celltypes
import cellscope_core as core
import cellscope_io as cio
import cellscope_labels_ui as labels_ui
import cellscope_qc_ui as qc_ui
import cellscope_runlog as runlog
import cellscope_tabs as tabs_ui
import cellscope_warmup as warmup

# ==========================================
# 1. SETTINGS
# ==========================================
APP_NAME = "Immuno-CellScope"
FREE_CELL_LIMIT = 5000
BUYMEACOFFEE_URL = "https://buymeacoffee.com/ImmunoCellScope"

EXPORT_PRESETS = {
    "Journal Standard — 300 DPI (4200×3000 PNG)": ("png", 1400, 1000, 3),
    "Poster Ultra-Sharp — 600 DPI (5600×4000 PNG)": ("png", 1400, 1000, 4),
    "Presentation HD — 150 DPI (2400×1700 PNG)": ("png", 1200, 850, 2),
    "Infinite Vector — Editable (.SVG)": ("svg", 1400, 1000, 1),
}
FREE_PRESET_LABEL = "Free Standard — 96 DPI (900×630 PNG + Watermark)"
FREE_PRESET = ("png", 900, 630, 1)

st.set_page_config(page_title=f"{APP_NAME} | Single-Cell Explorer", page_icon="🧬", layout="wide")


def get_secret(name, default=None):
    """Read a value from the Streamlit Secrets box (safe if it is missing)."""
    try:
        return st.secrets[name]
    except Exception:
        return default


DISCORD_WEBHOOK_URL = get_secret("DISCORD_WEBHOOK_URL", "") or ""
PRO_KEYS = [str(k) for k in (get_secret("PRO_KEYS", []) or [])]

# Hide Streamlit default menu and footer
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stAppDeployButton {display: none;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title(f"🧬 {APP_NAME}: Single-Cell RNA-seq Explorer")
st.caption("No-code UMAP clustering, differential gene expression, volcano plots, and publication-ready figures.")
st.info(
    "🔒 **Private by design:** your file is processed in temporary memory for your session and is not "
    "saved by this app. Please do not upload data that could identify patients."
)

# ==========================================
# 2. SESSION MEMORY (what the app remembers between clicks)
# ==========================================
_DEFAULTS = {
    "adata": None,
    "dataset_name": None,
    "loaded_sig": None,
    "load_error": None,
    "prep_info": None,
    "de_result": None,
    "is_pro": False,
    "last_feedback": 0.0,
    "is_sample": False,
    "annotation": None,
    "de_history": [],
}
for _key, _value in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _value


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
@st.cache_resource(show_spinner=False)
def load_sample_dataset():
    return sc.datasets.pbmc3k_processed()


@st.cache_resource(show_spinner=False)
def _start_warmup():
    return warmup.start()  # pre-compiles the heavy maths in the background


_start_warmup()


def is_valid_key(candidate):
    if not candidate:
        return False
    cand = candidate.encode("utf-8")
    return any(hmac.compare_digest(cand, k.encode("utf-8")) for k in PRO_KEYS)


def send_feedback(category, email, message, screenshot):
    """Post feedback to Discord. Returns (ok, text to show)."""
    if not DISCORD_WEBHOOK_URL:
        return False, "Feedback is not set up yet. Please try again later."
    if time.time() - st.session_state.last_feedback < 30:
        return False, "Please wait a few seconds before sending another message."
    if screenshot is not None and len(screenshot.getvalue()) > 8 * 1024 * 1024:
        return False, "Screenshot is too large (limit 8 MB)."
    payload = {
        "content": (
            f"🚨 **New {APP_NAME} {category}**\n"
            f"**From:** {email or 'Anonymous'}\n"
            f"**Message:** {message}"
        )[:1900],
        "allowed_mentions": {"parse": []},
    }
    try:
        if screenshot is not None:
            files = {"file": (screenshot.name, screenshot.getvalue(), screenshot.type)}
            res = requests.post(DISCORD_WEBHOOK_URL, data={"payload_json": json.dumps(payload)}, files=files, timeout=10)
        else:
            res = requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=10)
    except Exception:
        return False, "Network error while sending feedback."
    if 200 <= res.status_code < 300:
        st.session_state.last_feedback = time.time()
        return True, "Sent! Thank you for helping improve the app."
    return False, "Could not send right now. Please try again."


# ==========================================
# 4. SIDEBAR
# ==========================================
with st.sidebar:
    st.header("📂 1. Load Dataset")
    if st.button("🧪 Load Sample PBMC Immune Data", use_container_width=True):
        with st.spinner("Loading 2,638 human immune cells (PBMC 3k)..."):
            try:
                st.session_state.adata = load_sample_dataset().copy()
                st.session_state.dataset_name = "Human PBMC 3k (Processed Immune Cells)"
                st.session_state.prep_info = {"kind": "processed"}
                st.session_state.de_result = None
                st.session_state.is_sample = True
                st.session_state.annotation = None
                st.session_state.de_history = []
                st.session_state.load_error = None
            except Exception:
                st.session_state.load_error = "Could not download the sample data. Please try again in a moment."

    st.markdown("**— OR —**")
    uploaded_files = st.file_uploader(
        "Upload your data (.h5ad, .csv, 10x .h5 or 10x matrix files)",
        type=["h5ad", "csv", "h5", "mtx", "tsv", "gz"], accept_multiple_files=True, help=cio.HELP_TEXT,
    )

    csv_orientation = "auto"
    if any(f.name.lower().endswith(".csv") for f in uploaded_files):
        _layout = st.radio(
            "CSV layout:",
            ["Auto-detect", "Rows are cells", "Rows are genes"],
            help="Most files list genes down the rows. Change this if the app guesses wrong.",
        )
        csv_orientation = {"Auto-detect": "auto", "Rows are cells": "cells", "Rows are genes": "genes"}[_layout]

    st.markdown("---")
    st.subheader("🔑 Pro / 24-Hr Pass")
    access_key = st.text_input("Enter Access Key:", type="password")
    if st.button("🔓 Unlock Pro", use_container_width=True):
        if is_valid_key(access_key):
            st.session_state.is_pro = True
        else:
            st.session_state.is_pro = False
            st.error("❌ Invalid key. Please try again.")
    is_pro = st.session_state.is_pro
    if is_pro:
        st.success("✅ Pro unlocked: unlimited cells, high-res exports, no watermark.")

    st.markdown("---")
    st.subheader("🎨 Plot & Export Settings")
    journal_theme = st.checkbox("📄 Journal White Background (For Papers)", value=True)

    if is_pro:
        quality_choice = st.selectbox("Select Export Quality & Pixels:", list(EXPORT_PRESETS.keys()))
        exp_fmt, exp_w, exp_h, exp_scale = EXPORT_PRESETS[quality_choice]
    else:
        quality_choice = FREE_PRESET_LABEL
        st.selectbox("Export Quality (Upgrade for 300/600 DPI & SVG):", [quality_choice], disabled=True)
        exp_fmt, exp_w, exp_h, exp_scale = FREE_PRESET

    st.markdown("---")
    st.subheader("☕ Support This Free Tool")
    st.caption("No pop-up ads—ever. If this saved you hours of coding, consider supporting development!")
    st.link_button("☕ Buy Me a Coffee (Donate)", BUYMEACOFFEE_URL, use_container_width=True)

    st.markdown("---")
    with st.expander("🐞 Report Bug / Suggest Feature"):
        fb_type = st.selectbox("Category:", ["Bug / Error", "Feature Request", "General Feedback"])
        fb_email = st.text_input("Your Email (optional, if you want a reply):")
        fb_msg = st.text_area("Describe the issue or idea:")
        fb_img = st.file_uploader("Attach Screenshot (optional):", type=["png", "jpg", "jpeg"])
        if st.button("📨 Send Feedback", use_container_width=True):
            if not fb_msg.strip():
                st.warning("Please write a short message first.")
            else:
                ok, text = send_feedback(fb_type, fb_email, fb_msg, fb_img)
                (st.success if ok else st.error)(("✅ " if ok else "⚠️ ") + text)

clean_slug = APP_NAME.lower().replace(" ", "_")
plot_config = {
    "toImageButtonOptions": {
        "format": exp_fmt,
        "filename": f"{clean_slug}_pro_figure" if is_pro else f"{clean_slug}_free_preview",
        "height": exp_h,
        "width": exp_w,
        "scale": exp_scale,
    },
    "displaylogo": False,
}
chart_template = "plotly_white" if journal_theme else None

# ==========================================
# 5. LOAD AN UPLOADED FILE (only once per file)
# ==========================================
if uploaded_files:
    signature = tuple((f.name, f.size) for f in uploaded_files) + (csv_orientation,)
    if st.session_state.loaded_sig != signature:
        st.session_state.loaded_sig = signature
        with st.spinner("Reading uploaded dataset..."):
            try:
                st.session_state.adata = cio.read_files(uploaded_files, csv_orientation)
                st.session_state.dataset_name = uploaded_files[0].name if len(uploaded_files) == 1 else "10x matrix files"
                st.session_state.de_history = []
                st.session_state.prep_info = None
                st.session_state.de_result = None
                st.session_state.is_sample = False
                st.session_state.annotation = None
                st.session_state.load_error = None
            except Exception as e:
                st.session_state.load_error = f"Could not read the uploaded file(s). Details: {e}"

# ==========================================
# 6. MAIN WORKSPACE
# ==========================================
if st.session_state.load_error:
    st.error("⚠️ " + st.session_state.load_error)

adata = st.session_state.adata

if adata is None:
    st.subheader("👋 Get Started in One Click")
    st.write(
        "Open the **sidebar** (`>>` at top-left) and tap **🧪 Load Sample PBMC Immune Data** "
        "to explore interactive UMAP clusters, marker genes, and differential expression!"
    )
    st.stop()

# --- Free-tier cell limit -------------------------------------------------
if adata.n_obs > FREE_CELL_LIMIT and not is_pro:
    st.warning(
        f"🔒 Your dataset has **{adata.n_obs:,} cells**, above the free limit of {FREE_CELL_LIMIT:,}. "
        "Pro plans for larger datasets are launching soon."
    )
    st.write(f"You can analyse a random {FREE_CELL_LIMIT:,}-cell subset for free right now.")
    if st.button(f"✂️ Analyse a random {FREE_CELL_LIMIT:,}-cell subset", type="primary"):
        sc.pp.subsample(adata, n_obs=FREE_CELL_LIMIT, random_state=0)
        st.session_state.dataset_name = f"{st.session_state.dataset_name} (random {FREE_CELL_LIMIT:,}-cell subset)"
        st.session_state.de_result = None
        st.rerun()
    st.stop()

# --- One-time processing for new data -------------------------------------
if not adata.uns.get("cellscope_ready", False):
    already_processed = "X_umap" in adata.obsm and len(core.candidate_group_columns(adata.obs)) > 0
    if already_processed:
        st.session_state.prep_info = {"kind": "processed"}
    else:
        with st.spinner("Processing: quality control, normalisation, PCA, UMAP and clustering (about a minute)..."):
            try:
                kind = core.detect_kind(adata)
                adata, info = core.preprocess(adata, kind)
                st.session_state.adata = adata
                st.session_state.prep_info = info
            except Exception as e:
                st.session_state.adata = None
                st.session_state.load_error = f"Processing failed: {e}"
                st.rerun()
    adata.uns["cellscope_ready"] = True

# --- Suggest immune cell types for uploaded data (once per dataset) --------
_has_names = any(str(c).lower() == "cell_type" for c in adata.obs.columns)
if not st.session_state.is_sample and st.session_state.annotation is None and not _has_names:
    _base = core.candidate_group_columns(adata.obs)
    if _base and str(_base[0]).lower() in core.GROUP_COLUMN_PRIORITY:
        try:
            with st.spinner("Suggesting cell types..."):
                st.session_state.annotation = celltypes.annotate_dataset(adata, _base[0], st.session_state.dataset_name)
        except Exception as e:
            st.session_state.annotation = {"error": str(e), "dataset": st.session_state.dataset_name}

# --- Choose how cells are grouped -----------------------------------------
group_cols = core.candidate_group_columns(adata.obs)
if not group_cols:
    st.error("No cell groups were found in this dataset, and automatic clustering did not produce any.")
    st.stop()
if len(group_cols) > 1:
    group_col = st.selectbox("Group cells by:", group_cols, index=0)
else:
    group_col = group_cols[0]

# --- Summary --------------------------------------------------------------
n_genes_total = adata.raw.n_vars if adata.raw is not None else adata.n_vars
st.success(f"✅ Active Dataset: **{st.session_state.dataset_name}**")
col1, col2, col3 = st.columns(3)
col1.metric("Total Cells", f"{adata.n_obs:,}")
col2.metric("Total Genes", f"{n_genes_total:,}")
col3.metric("Detected Groups", adata.obs[group_col].nunique())

_info = st.session_state.prep_info
if _info:
    with st.expander("ℹ️ How was this dataset processed?"):
        for line in core.describe_processing(_info):
            st.write("• " + line)
        if adata.uns.get("cellscope_note"):
            st.write("• " + adata.uns["cellscope_note"])
        if st.session_state.annotation and "table" in st.session_state.annotation:
            st.write("• Cell types were suggested from a built-in immune marker panel (see the Cell Types tab). Please check them.")
        _rows = runlog.timing_rows(_info)
        if _rows:
            st.write("• Time taken per step (seconds):")
            st.dataframe(pd.DataFrame(_rows), hide_index=True, use_container_width=True)
        _log = runlog.build_run_log(st.session_state.dataset_name, st.session_state.is_sample, adata, _info,
                                    st.session_state.annotation, st.session_state.de_history, group_col)
        st.download_button("📥 Download run log (JSON)", data=runlog.to_json(_log),
                           file_name=f"{clean_slug}_run_log.json", mime="application/json")

st.markdown("---")
st.caption(f"📸 **Active Camera Export:** `{quality_choice}` — Tap the camera icon at the top-right of any chart to download.")

ctx = SimpleNamespace(
    is_pro=is_pro, template=chart_template, config=plot_config,
    app_name=APP_NAME, slug=clean_slug,
)

tab1, tab_types, tab_qc, tab2, tab3, tab4 = st.tabs([
    "🗺️ UMAP Clusters",
    "🏷️ Cell Types",
    "🧪 QC Report",
    "🧬 Gene Expression",
    "🌋 Differential Expression (Volcano)",
    "📋 Cell Metadata",
])

umap_df = pd.DataFrame(adata.obsm["X_umap"][:, :2], columns=["UMAP_1", "UMAP_2"], index=adata.obs_names)
umap_df["Cluster"] = adata.obs[group_col].astype(str).to_numpy()

with tab1:
    tabs_ui.render_umap(umap_df, st.session_state.dataset_name, ctx)
with tab_types:
    labels_ui.render_cell_types(adata, st.session_state.dataset_name, ctx)
with tab_qc:
    qc_ui.render_qc(st.session_state.prep_info, ctx)
with tab2:
    tabs_ui.render_gene(adata, umap_df, ctx)
with tab3:
    tabs_ui.render_de(adata, group_col, st.session_state.dataset_name, ctx)
with tab4:
    tabs_ui.render_metadata(adata)

st.markdown("---")
st.caption(f"{APP_NAME} is a research tool. Please validate important findings with independent methods.")

# END OF app.py
