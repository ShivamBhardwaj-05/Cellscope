"""Immuno-CellScope: the Streamlit screen.

The science lives in cellscope_core.py. This file only builds the page.
Secrets (webhook, Pro keys) come from the Streamlit Secrets box, never from here.
"""
import hmac
import json
import os
import tempfile
import time

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import scanpy as sc
import streamlit as st

import cellscope_core as core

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


def style_figure(fig, is_pro_user, template_name, wm_shift=-70, bottom=100):
    """Apply the theme and (for free users) a watermark below the plot."""
    fig.update_layout(template=template_name, margin=dict(b=bottom))
    if not is_pro_user:
        fig.add_annotation(
            text=f"Generated with {APP_NAME}",
            xref="paper", yref="paper", x=1.0, y=0, yshift=wm_shift,
            showarrow=False, font=dict(size=11, color="rgba(120,120,120,0.85)"),
            xanchor="right", yanchor="top",
        )
    return fig


def is_valid_key(candidate):
    if not candidate:
        return False
    cand = candidate.encode("utf-8")
    return any(hmac.compare_digest(cand, k.encode("utf-8")) for k in PRO_KEYS)


def read_uploaded_file(uploaded, orientation):
    """Read an uploaded .h5ad or .csv file into an AnnData object."""
    if uploaded.name.lower().endswith(".h5ad"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".h5ad") as tmp:
            tmp.write(uploaded.getvalue())
            path = tmp.name
        try:
            adata = sc.read_h5ad(path)
        finally:
            os.remove(path)
        adata.obs_names_make_unique()
        adata.var_names_make_unique()
        return adata
    df = pd.read_csv(uploaded, index_col=0)
    return core.csv_to_adata(df, orientation)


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
                st.session_state.load_error = None
            except Exception:
                st.session_state.load_error = "Could not download the sample data. Please try again in a moment."

    st.markdown("**— OR —**")
    uploaded_file = st.file_uploader("Upload .h5ad or .csv matrix", type=["h5ad", "csv"])

    csv_orientation = "auto"
    if uploaded_file is not None and uploaded_file.name.lower().endswith(".csv"):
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
if uploaded_file is not None:
    signature = (uploaded_file.name, uploaded_file.size, csv_orientation)
    if st.session_state.loaded_sig != signature:
        st.session_state.loaded_sig = signature
        with st.spinner("Reading uploaded dataset..."):
            try:
                st.session_state.adata = read_uploaded_file(uploaded_file, csv_orientation)
                st.session_state.dataset_name = uploaded_file.name
                st.session_state.prep_info = None
                st.session_state.de_result = None
                st.session_state.load_error = None
            except Exception as e:
                st.session_state.load_error = (
                    f"Could not read this file. Check that it is a valid .h5ad file or a CSV containing "
                    f"only numbers (plus gene and cell names). Details: {e}"
                )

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

st.markdown("---")
st.caption(f"📸 **Active Camera Export:** `{quality_choice}` — Tap the camera icon at the top-right of any chart to download.")

tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ UMAP Clusters",
    "🧬 Gene Expression",
    "🌋 Differential Expression (Volcano)",
    "📋 Cell Metadata",
])

umap_df = pd.DataFrame(adata.obsm["X_umap"][:, :2], columns=["UMAP_1", "UMAP_2"], index=adata.obs_names)
umap_df["Cluster"] = adata.obs[group_col].astype(str).to_numpy()

# --------------------------- TAB 1: UMAP ----------------------------------
with tab1:
    st.subheader("Interactive UMAP Cell Clusters")
    fig_cluster = px.scatter(
        umap_df, x="UMAP_1", y="UMAP_2", color="Cluster",
        title=f"Cell Clusters ({st.session_state.dataset_name})", opacity=0.85, height=520,
    )
    fig_cluster.update_traces(marker=dict(size=5))
    fig_cluster = style_figure(fig_cluster, is_pro, chart_template)
    st.plotly_chart(fig_cluster, use_container_width=True, config=plot_config)

# --------------------------- TAB 2: GENE EXPRESSION -----------------------
with tab2:
    st.subheader("Search Any Gene")
    raw_names = adata.raw.var_names if adata.raw is not None else adata.var_names
    all_genes = core.ordered_gene_list(raw_names)
    default_idx = all_genes.index("NKG7") if "NKG7" in all_genes else 0
    selected_gene = st.selectbox(
        "Type or select a gene (immune markers are listed first, e.g. CD3D, CD8A, MS4A1, NKG7, LYZ):",
        all_genes, index=default_idx,
    )

    if selected_gene:
        plot_df = umap_df.copy()
        plot_df["Expression"] = core.get_gene_values(adata, selected_gene)

        fig_gene = px.scatter(
            plot_df.sort_values("Expression"), x="UMAP_1", y="UMAP_2", color="Expression",
            color_continuous_scale="Viridis", labels={"Expression": selected_gene},
            title=f"{selected_gene} Expression Across Single Cells", height=500,
        )
        fig_gene.update_traces(marker=dict(size=5))
        fig_gene = style_figure(fig_gene, is_pro, chart_template)
        st.plotly_chart(fig_gene, use_container_width=True, config=plot_config)

        st.subheader(f"🎻 {selected_gene} Expression by Group (Violin Plot)")
        fig_violin = px.violin(
            plot_df, x="Cluster", y="Expression", color="Cluster",
            box=True, points=False, height=520,
            labels={"Expression": f"{selected_gene} expression"},
        )
        fig_violin.update_traces(spanmode="hard")  # never draw past the real data range
        fig_violin.update_yaxes(rangemode="tozero")
        fig_violin.update_layout(xaxis_tickangle=-35, showlegend=False)
        fig_violin = style_figure(fig_violin, is_pro, chart_template, wm_shift=-135, bottom=170)
        st.plotly_chart(fig_violin, use_container_width=True, config=plot_config)

# --------------------------- TAB 3: DIFFERENTIAL EXPRESSION ---------------
with tab3:
    st.subheader("🌋 Differential Gene Expression & Volcano Plot")
    st.write("Compare one group of cells against another (or against all remaining cells) to find marker genes.")

    group_values = sorted(adata.obs[group_col].astype(str).unique().tolist())
    c1, c2 = st.columns(2)
    with c1:
        target_group = st.selectbox("Target group (A):", group_values, index=0)
    with c2:
        ref_choices = ["All other cells (rest)"] + [g for g in group_values if g != target_group]
        ref_group = st.selectbox("Compare against (B):", ref_choices, index=0)

    c3, c4, c5 = st.columns(3)
    with c3:
        fc_thresh = st.slider("Log2 fold-change cutoff:", 0.25, 3.0, 1.0, 0.25)
    with c4:
        pval_thresh = st.selectbox("Adjusted p-value cutoff:", [0.05, 0.01, 0.001, 1e-5], index=0)
    with c5:
        min_pct = st.slider(
            "Min. % cells expressing:", 0, 50, 10, 5,
            help="Hides genes detected in fewer than this % of cells in BOTH groups. Removes unreliable extreme fold-changes.",
        )

    if st.button("🚀 Run Differential Expression Analysis", type="primary"):
        with st.spinner(f"Running Wilcoxon rank-sum test for {target_group}..."):
            try:
                reference = None if ref_group.startswith("All other") else ref_group
                table = core.run_de(adata, group_col, target_group, reference)
                st.session_state.de_result = {
                    "table": table,
                    "dataset": st.session_state.dataset_name,
                    "group_col": group_col,
                    "target": target_group,
                    "reference": ref_group,
                }
            except Exception as e:
                st.session_state.de_result = None
                st.error(f"Could not run this comparison: {e}")

    res = st.session_state.de_result
    if res and res["dataset"] == st.session_state.dataset_name and res["group_col"] == group_col:
        table = res["table"].copy()
        keep = core.passes_min_pct(table, min_pct / 100.0)
        table["Regulation"] = core.label_regulation(table, fc_thresh, pval_thresh)

        plot = table[keep].dropna(subset=["lfc_plot", "pvals_adj"]).copy()
        plot["neg_log10_padj"] = -np.log10(plot["pvals_adj"].clip(lower=1e-300))
        n_up = int((plot["Regulation"] == "Upregulated").sum())
        n_down = int((plot["Regulation"] == "Downregulated").sum())
        n_hidden = int((~keep).sum())
        st.caption(
            f"{res['target']} vs {res['reference']}: {n_up:,} upregulated, {n_down:,} downregulated. "
            f"{n_hidden:,} low-expression genes hidden."
        )

        if plot.empty:
            st.warning("No genes pass the filters. Try lowering 'Min. % cells expressing'.")
        else:
            plot["label"] = ""
            up_top = plot[plot["Regulation"] == "Upregulated"].nlargest(6, "scores").index
            down_top = plot[plot["Regulation"] == "Downregulated"].nsmallest(6, "scores").index
            labelled = up_top.append(down_top)
            plot.loc[labelled, "label"] = plot.loc[labelled, "names"]

            color_map = {
                "Upregulated": "#E63946",
                "Downregulated": "#457B9D",
                "Not significant": "rgba(160, 160, 160, 0.45)",
            }
            fig_volcano = px.scatter(
                plot, x="lfc_plot", y="neg_log10_padj"), color