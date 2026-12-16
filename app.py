import tempfile
import os
import requests
import numpy as np
import streamlit as st
import pandas as pd
import scanpy as sc
import anndata as ad
import plotly.express as px
from scipy.sparse import issparse

# ==========================================
# 1. CENTRAL BRAND & LINKS CONFIG
# ==========================================
APP_NAME = "Immuno-CellScope"
FREE_CELL_LIMIT = 5000
BUYMEACOFFEE_URL = "https://buymeacoffee.com/ImmunoCellScope"

# Reads from Streamlit Secrets first; falls back safely so public GitHub doesn't revoke it
try:
    DISCORD_WEBHOOK_URL = st.secrets["DISCORD_WEBHOOK_URL"]
except Exception:
    DISCORD_WEBHOOK_URL = ""

st.set_page_config(page_title=f"{APP_NAME} | Single-Cell Explorer", page_icon="🧬", layout="wide")

# Hide Streamlit default menus and footer badges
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
st.info("🔒 **100% Private:** Uploaded datasets are processed in temporary memory and automatically deleted when you close this tab.")

if "adata" not in st.session_state:
    st.session_state.adata = None
if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = None

def get_gene_values(adata_obj, gene_name):
    source = adata_obj.raw if (adata_obj.raw is not None and gene_name in adata_obj.raw.var_names) else adata_obj
    vals = source[:, gene_name].X
    if issparse(vals):
        return vals.toarray().flatten()
    return np.asarray(vals).flatten()

def style_figure(fig, is_pro_user, template_name, wm_shift=-70, bottom=100):
            fig.update_layout(template=template_name, margin=dict(b=bottom))
    if not is_pro_user:
        fig.add_annotation(
            text=f"Generated with {APP_NAME}",
            xref="paper", yref="paper", x=1.0, y=0,
            yshift=wm_shift,
            showarrow=False, font=dict(size=11, color="rgba(120,120,120,0.85)"),
            xanchor="right", yanchor="top"
        )
    return fig

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("📂 1. Load Dataset")
    if st.button("🧪 Load Sample PBMC Immune Data", use_container_width=True):
        with st.spinner("Loading 2,638 human immune cells (PBMC 3k)..."):
            st.session_state.adata = sc.datasets.pbmc3k_processed()
            st.session_state.dataset_name = "Human PBMC 3k (Processed Immune Cells)"

    st.markdown("**— OR —**")
    uploaded_file = st.file_uploader("Upload .h5ad or .csv matrix", type=["h5ad", "csv"])

    st.markdown("---")
    st.subheader("🔑 Pro / 24-Hr Pass")
    if "is_pro" not in st.session_state:
        st.session_state.is_pro = False

    access_key = st.text_input("Enter Access Key:", type="password")
    try:
        _keys = list(st.secrets.get("PRO_KEYS", []))
    except Exception:
        _keys = []

    if st.button("🔓 Unlock Pro", use_container_width=True):
        if access_key and access_key in _keys:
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
        quality_choice = st.selectbox(
            "Select Export Quality & Pixels:",
            [
                "Journal Standard — 300 DPI (4200×3000 PNG)",
                "Poster Ultra-Sharp — 600 DPI (5600×4000 PNG)",
                "Presentation HD — 150 DPI (2400×1700 PNG)",
                "Infinite Vector — Editable (.SVG)"
            ]
        )
    else:
        quality_choice = "Free Standard — 96 DPI (900×630 PNG + Watermark)"
        st.selectbox("Export Quality (Upgrade for 300/600 DPI & SVG):", [quality_choice], disabled=True)

    # Layer 5: Buy Me a Coffee Donation & Bug/Screenshot Reporter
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
                try:
                    payload = {
                        "content": (
                            f"🚨 **New {APP_NAME} {fb_type}**\n"
                            f"**From:** {fb_email or 'Anonymous'}\n"
                            f"**Message:** {fb_msg}"
                        )
                    }
                    if fb_img is not None:
                        files = {"file": (fb_img.name, fb_img.getvalue(), fb_img.type)}
                        res = requests.post(DISCORD_WEBHOOK_URL, data=payload, files=files, timeout=10)
                    else:
                        res = requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=10)

                    if 200 <= res.status_code < 300:
                        st.success("✅ Sent! Thank you for helping improve the app.")
                    else:
                        st.error("⚠️ Could not send right now. Please try again.")
                except Exception:
                    st.error("⚠️ Network error while sending feedback.")

if "600 DPI" in quality_choice:
    exp_fmt, exp_w, exp_h, exp_scale = "png", 1400, 1000, 4
elif "300 DPI" in quality_choice:
    exp_fmt, exp_w, exp_h, exp_scale = "png", 1400, 1000, 3
elif "150 DPI" in quality_choice:
    exp_fmt, exp_w, exp_h, exp_scale = "png", 1200, 850, 2
elif "SVG" in quality_choice:
    exp_fmt, exp_w, exp_h, exp_scale = "svg", 1400, 1000, 1
else:
    exp_fmt, exp_w, exp_h, exp_scale = "png", 900, 630, 1

clean_slug = APP_NAME.lower().replace(" ", "_")
plot_config = {
    "toImageButtonOptions": {
        "format": exp_fmt,
        "filename": f"{clean_slug}_pro_figure" if is_pro else f"{clean_slug}_free_preview",
        "height": exp_h,
        "width": exp_w,
        "scale": exp_scale
    },
    "displaylogo": False
}
chart_template = "plotly_white" if journal_theme else None

if uploaded_file is not None:
    with st.spinner("Reading uploaded dataset..."):
        try:
            if uploaded_file.name.endswith(".h5ad"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".h5ad") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                loaded_data = sc.read_h5ad(tmp_path)
                os.remove(tmp_path)
            else:
                df = pd.read_csv(uploaded_file, index_col=0)
                loaded_data = ad.AnnData(df.astype(np.float32))

            st.session_state.adata = loaded_data
            st.session_state.dataset_name = uploaded_file.name
        except Exception as e:
            st.error(f"⚠️ Could not read file. Details: {e}")

# --- MAIN WORKSPACE ---
adata = st.session_state.adata

if adata is None:
    st.subheader("👋 Get Started in One Click")
    st.write(
        "Open the **sidebar** (`>>` at top-left) and tap **🧪 Load Sample PBMC Immune Data** "
        "to explore interactive UMAP clusters, marker genes, and differential expression!"
    )
else:
    n_cells, n_genes = adata.n_obs, adata.n_vars

    if n_cells > FREE_CELL_LIMIT and not is_pro:
        st.warning(f"🔒 Your dataset contains **{n_cells:,} cells**, exceeding the Free Tier limit ({FREE_CELL_LIMIT:,} cells).")
        st.markdown(
            "**Unlock Unlimited Cells, Unwatermarked Figures & 300/600-DPI Exports:**\n"
            "- ⚡ **24-Hour Day Pass ($9)** — Full access for 24 hours.\n"
            "- 🚀 **Pro Plan ($19/mo or $149/yr)** — Unlimited analyses all year."
        )
    else:
        st.success(f"✅ Active Dataset: **{st.session_state.dataset_name}**")

        if "X_umap" not in adata.obsm:
            with st.spinner("Normalizing & computing PCA, Neighbors, and UMAP..."):
                sc.pp.normalize_total(adata, target_sum=1e4)
                sc.pp.log1p(adata)
                sc.pp.pca(adata)
                sc.pp.neighbors(adata)
                sc.tl.umap(adata)

        cat_cols = [c for c in adata.obs.columns if adata.obs[c].dtype.name in ["category", "object"] or adata.obs[c].nunique() < 25]
        default_cluster = "louvain" if "louvain" in cat_cols else (cat_cols[0] if cat_cols else None)

        if default_cluster is None:
            adata.obs["auto_cluster"] = pd.cut(adata.obsm["X_umap"][:, 0], bins=4, labels=["Cluster 1", "Cluster 2", "Cluster 3", "Cluster 4"])
            default_cluster = "auto_cluster"

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Cells", f"{n_cells:,}")
        col2.metric("Total Genes", f"{n_genes:,}")
        col3.metric("Detected Clusters", adata.obs[default_cluster].nunique())

        st.markdown("---")
        st.caption(f"📸 **Active Camera Export:** `{quality_choice}` — Tap the camera icon at the top-right of any chart to download.")

        tab1, tab2, tab3, tab4 = st.tabs([
            "🗺️ UMAP Clusters",
            "🧬 Gene Expression",
            "🌋 Differential Expression (Volcano)",
            "📋 Cell Metadata"
        ])

        umap_df = pd.DataFrame(adata.obsm["X_umap"][:, :2], columns=["UMAP_1", "UMAP_2"], index=adata.obs_names)
        umap_df["Cluster"] = adata.obs[default_cluster].astype(str).values

        # TAB 1: UMAP CLUSTERS
        with tab1:
            st.subheader("Interactive UMAP Cell Clusters")
            fig_cluster = px.scatter(umap_df, x="UMAP_1", y="UMAP_2", color="Cluster", title=f"Cell Clusters ({st.session_state.dataset_name})", opacity=0.85, height=520)
           
            fig_cluster = style_figure(fig_cluster, is_pro, chart_template);fig_cluster.update_traces(marker=dict(size=5))
            st.plotly_chart(fig_cluster, use_container_width=True, config=plot_config)


                                            
        # TAB 2: SINGLE GENE EXPRESSION
        with tab2:
            st.subheader("Search Any Immune or Neural Marker Gene")
            all_genes = list(adata.raw.var_names) if adata.raw is not None else list(adata.var_names)
            default_idx = all_genes.index("NKG7") if "NKG7" in all_genes else 0
            selected_gene = st.selectbox("Type or select a gene (e.g., CD3D, CD8A, MS4A1, NKG7, LYZ):", all_genes, index=default_idx)

            if selected_gene:
                umap_df[selected_gene] = get_gene_values(adata, selected_gene)

                fig_gene = px.scatter(
                    umap_df, x="UMAP_1", y="UMAP_2", color=selected_gene,
                    color_continuous_scale="Viridis",
                    title=f"{selected_gene} Expression Across Single Cells",
                    height=500
                )
                fig_gene.update_traces(marker=dict(size=5))
                fig_gene = style_figure(fig_gene, is_pro, chart_template)
                st.plotly_chart(fig_gene, use_container_width=True, config=plot_config)

                st.subheader(f"🎻 {selected_gene} Expression by Cell Type (Violin Plot)")
                fig_violin = px.violin(
                        umap_df, x="Cluster", y=selected_gene, color="Cluster",
                    box=True, points=False, height=520
                )
                
                fig_violin = style_figure(fig_violin, is_pro, chart_template, wm_shift=-135, bottom=170); fig_violin.update_traces(spanmode="hard"); fig_violin.update_yaxes(rangemode="tozero"); fig_violin.update_layout(xaxis_tickangle=-35)
                st.plotly_chart(fig_violin, use_container_width=True, config=plot_config)

        # TAB 3: DIFFERENTIAL EXPRESSION & VOLCANO PLOT
        with tab3:
            st.subheader("🌋 Differential Gene Expression & Volcano Plot")
            st.write("Compare one cell population against another (or against all remaining cells) to discover statistically significant marker genes.")

            cluster_options = sorted(adata.obs[default_cluster].astype(str).unique().tolist())
            c1, c2 = st.columns(2)
            with c1:
                target_group = st.selectbox("Target Cell Cluster (Group A):", cluster_options, index=0)
            with c2:
                ref_choices = ["All Other Cells (Rest)"] + [c for c in cluster_options if c != target_group]
                ref_group = st.selectbox("Compare Against (Group B):", ref_choices, index=0)

            col_fc, col_pval = st.columns(2)
            with col_fc:
                fc_thresh = st.slider("Log2 Fold-Change Cutoff:", min_value=0.25, max_value=3.0, value=1.0, step=0.25)
            with col_pval:
                pval_thresh = st.selectbox("Adjusted P-Value Cutoff:", [0.05, 0.01, 0.001, 1e-5], index=0)

            if st.button("🚀 Run Differential Expression Analysis", type="primary"):
                with st.spinner(f"Running Wilcoxon rank-sum test for {target_group}..."):
                    adata.obs[default_cluster] = adata.obs[default_cluster].astype("category")
                    ref_arg = "rest" if ref_group == "All Other Cells (Rest)" else ref_group

                    sc.tl.rank_genes_groups(
                        adata,
                        groupby=default_cluster,
                        groups=[target_group],
                        reference=ref_arg,
                        method="wilcoxon",
                        use_raw=(adata.raw is not None)
                    )

                    de_df = sc.get.rank_genes_groups_df(adata, group=target_group)
                    de_df["pvals_adj_safe"] = de_df["pvals_adj"].clip(lower=1e-300)
                    de_df["neg_log10_padj"] = -np.log10(de_df["pvals_adj_safe"])

                    conditions = [
                        (de_df["logfoldchanges"] >= fc_thresh) & (de_df["pvals_adj"] < pval_thresh),
                        (de_df["logfoldchanges"] <= -fc_thresh) & (de_df["pvals_adj"] < pval_thresh)
                    ]
                    de_df["Regulation"] = np.select(conditions, ["Upregulated", "Downregulated"], default="Not Significant")

                    color_map = {
                        "Upregulated": "#E63946",
                        "Downregulated": "#457B9D",
                        "Not Significant": "rgba(160, 160, 160, 0.45)"
                    }

                    fig_volcano = px.scatter(
                        de_df,
                        x="logfoldchanges",
                        y="neg_log10_padj",
                        color="Regulation",
                        color_discrete_map=color_map,
                        hover_name="names",
                        hover_data={"logfoldchanges": ":.2f", "pvals_adj": ":.2e", "neg_log10_padj": False},
                        labels={
                            "logfoldchanges": f"Log2 Fold Change ({target_group} vs {ref_group})",
                            "neg_log10_padj": "-Log10 Adjusted P-Value"
                        },
                        title=f"Volcano Plot: {target_group} vs {ref_group}",
                        height=540
                    )
                    fig_volcano.add_vline(x=fc_thresh, line_dash="dash", line_color="gray")
                    fig_volcano.add_vline(x=-fc_thresh, line_dash="dash", line_color="gray")
                    fig_volcano.add_hline(y=-np.log10(pval_thresh), line_dash="dash", line_color="gray")
                    fig_volcano.update_traces(marker=dict(size=6))
                    fig_volcano = style_figure(fig_volcano, is_pro, chart_template)

                    st.plotly_chart(fig_volcano, use_container_width=True, config=plot_config)

                    sig_up = de_df[de_df["Regulation"] == "Upregulated"][["names", "logfoldchanges", "pvals_adj", "scores"]].head(25)
                    st.subheader(f"🏆 Top Upregulated Marker Genes in {target_group}")
                    st.dataframe(sig_up, use_container_width=True)

                    csv_data = de_df[["names", "logfoldchanges", "pvals", "pvals_adj", "scores", "Regulation"]].to_csv(index=False)
                    st.download_button(
                        label="📥 Download Full Differential Expression Table (.CSV)",
                        data=csv_data,
                        file_name=f"{clean_slug}_{target_group}_DGE.csv",
                        mime="text/csv"
                    )

        # TAB 4: CELL METADATA
        with tab4:
            st.subheader("📋 Cell Metadata Preview (First 20 Cells)")
            st.dataframe(adata.obs.head(20), use_container_width=True)
