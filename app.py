import tempfile
import os
import numpy as np
import streamlit as st
import pandas as pd
import scanpy as sc
import anndata as ad
import plotly.express as px
from scipy.sparse import issparse

st.set_page_config(page_title="CellScope | Single-Cell Explorer", page_icon="🧬", layout="wide")

st.title("🧬 Single-Cell RNA-seq & Immunology Explorer")
st.caption("No-code differential gene expression, UMAP clustering, and publication-ready plots.")
st.info("🔒 **100% Private:** Uploaded datasets are processed in temporary memory and automatically deleted when you close this tab.")

if "adata" not in st.session_state:
    st.session_state.adata = None
if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = None

FREE_CELL_LIMIT = 5000

def get_gene_values(adata_obj, gene_name):
    source = adata_obj.raw if (adata_obj.raw is not None and gene_name in adata_obj.raw.var_names) else adata_obj
    vals = source[:, gene_name].X
    if issparse(vals):
        return vals.toarray().flatten()
    return np.asarray(vals).flatten()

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
    access_key = st.text_input("Enter Access Key (unlocks >5,000 cells & 300/600 DPI):", type="password")
    is_pro = (access_key == "DEMO-PRO-2027")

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
        quality_choice = "Free Standard — 96 DPI (1500×1050 PNG)"
        st.selectbox("Export Quality (Upgrade for 300/600 DPI & SVG):", [quality_choice], disabled=True)

# Map selected preset to exact pixel dimensions & format
if "600 DPI" in quality_choice:
    exp_fmt, exp_w, exp_h, exp_scale = "png", 1400, 1000, 4
elif "300 DPI" in quality_choice:
    exp_fmt, exp_w, exp_h, exp_scale = "png", 1400, 1000, 3
elif "150 DPI" in quality_choice:
    exp_fmt, exp_w, exp_h, exp_scale = "png", 1200, 850, 2
elif "SVG" in quality_choice:
    exp_fmt, exp_w, exp_h, exp_scale = "svg", 1400, 1000, 1
else:
    exp_fmt, exp_w, exp_h, exp_scale = "png", 1000, 700, 1.5

plot_config = {
    "toImageButtonOptions": {
        "format": exp_fmt,
        "filename": "cellscope_pro_figure" if is_pro else "cellscope_free_preview",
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
        "to explore interactive UMAP clusters and immune marker genes!"
    )
else:
    n_cells, n_genes = adata.n_obs, adata.n_vars

    if n_cells > FREE_CELL_LIMIT and not is_pro:
        st.warning(f"🔒 Your dataset contains **{n_cells:,} cells**, exceeding the Free Tier limit ({FREE_CELL_LIMIT:,} cells).")
        st.markdown(
            "**Unlock Unlimited Cells & 300/600-DPI Publication Exports:**\n"
            "- ⚡ **24-Hour Day Pass ($9)** — Full access for 24 hours.\n"
            "- 🚀 **Pro Plan ($19/mo or $149/yr)** — Unlimited analyses all year."
        )
    else:
        st.success(f"✅ Active Dataset: **{st.session_state.dataset_name}**")

        if "X_umap" not in adata.obsm:
            with st.spinner("Computing PCA, Neighbors, and UMAP coordinates..."):
                sc.pp.normalize_total(adata, target_sum=1e4)
                sc.pp.log1p(adata)
                sc.pp.pca(adata)
                sc.pp.neighbors(adata)
                sc.tl.umap(adata)

        cat_cols = [c for c in adata.obs.columns if adata.obs[c].dtype.name in ["category", "object"] or adata.obs[c].nunique() < 25]
        default_cluster = "louvain" if "louvain" in cat_cols else (cat_cols[0] if cat_cols else None)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Cells", f"{n_cells:,}")
        col2.metric("Total Genes", f"{n_genes:,}")
        col3.metric("Detected Clusters", adata.obs[default_cluster].nunique() if default_cluster else 1)

        st.markdown("---")
        st.caption(f"📸 **Active Camera Export:** `{quality_choice}` — Tap the camera icon at the top-right of any chart to download.")

        tab1, tab2, tab3 = st.tabs(["🗺️ UMAP Clusters", "🧬 Gene Expression Explorer", "📋 Cell Metadata"])

        umap_df = pd.DataFrame(adata.obsm["X_umap"][:, :2], columns=["UMAP_1", "UMAP_2"], index=adata.obs_names)
        umap_df["Cluster"] = adata.obs[default_cluster].astype(str).values if default_cluster else "All Cells"

        with tab1:
            st.subheader("Interactive UMAP Cell Clusters")
            fig_cluster = px.scatter(
                umap_df, x="UMAP_1", y="UMAP_2", color="Cluster",
                title=f"Cell Clusters ({st.session_state.dataset_name})",
                template=chart_template, opacity=0.85, height=520
            )
            fig_cluster.update_traces(marker=dict(size=5))
            st.plotly_chart(fig_cluster, use_container_width=True, config=plot_config)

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
                    template=chart_template, height=500
                )
                fig_gene.update_traces(marker=dict(size=5))
                st.plotly_chart(fig_gene, use_container_width=True, config=plot_config)

                st.subheader(f"🎻 {selected_gene} Expression by Cell Type (Violin Plot)")
                fig_violin = px.violin(
                    umap_df, x="Cluster", y=selected_gene, color="Cluster",
                    box=True, points=False, template=chart_template, height=480
                )
                fig_violin.update_layout(xaxis_tickangle=-35)
                st.plotly_chart(fig_violin, use_container_width=True, config=plot_config)

        with tab3:
            st.subheader("📋 Cell Metadata Preview (First 20 Cells)")
            st.dataframe(adata.obs.head(20), use_container_width=True)
