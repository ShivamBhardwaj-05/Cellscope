import tempfile
import os
import streamlit as st
import pandas as pd
import scanpy as sc
import anndata as ad

st.set_page_config(page_title="CellScope | Single-Cell Explorer", page_icon="🧬", layout="wide")

st.title("🧬 Single-Cell RNA-seq & Immunology Explorer")
st.caption("No-code differential gene expression, UMAP clustering, and publication-ready plots.")
st.info("🔒 **100% Private:** Uploaded datasets are processed in temporary memory and automatically deleted when you close this tab.")

# Initialize memory state so loaded data stays active while clicking around
if "adata" not in st.session_state:
    st.session_state.adata = None
if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = None

FREE_CELL_LIMIT = 5000

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("📂 1. Load Dataset")

    # One-click sample immunology dataset
    if st.button("🧪 Load Sample PBMC Immune Data", use_container_width=True):
        with st.spinner("Downloading 2,638 human immune cells (PBMC 3k)..."):
            st.session_state.adata = sc.datasets.pbmc3k_processed()
            st.session_state.dataset_name = "Human PBMC 3k (Processed Immune Cells)"

    st.markdown("**— OR —**")

    # Custom file uploader
    uploaded_file = st.file_uploader("Upload .h5ad or .csv matrix", type=["h5ad", "csv"])

    st.markdown("---")
    st.subheader("🔑 Pro / 24-Hr Pass")
    access_key = st.text_input("Enter Access Key (unlocks >5,000 cells):", type="password")
    is_pro = (access_key == "DEMO-PRO-2027")  # Temporary test key until Layer 6 Lemon Squeezy setup

# Handle uploaded file safely within 1GB RAM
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
                loaded_data = ad.AnnData(df)

            st.session_state.adata = loaded_data
            st.session_state.dataset_name = uploaded_file.name
        except Exception as e:
            st.error(f"⚠️ Could not read file. Make sure it is a valid .h5ad or .csv count matrix. Details: {e}")

# --- MAIN WORKSPACE ---
adata = st.session_state.adata

if adata is None:
    st.subheader("👋 Get Started in One Click")
    st.write(
        "Open the **sidebar** (tap **`>>`** at the top-left on mobile) and tap "
        "**🧪 Load Sample PBMC Immune Data** to explore 2,638 human immune cells immediately, "
        "or upload your own `.h5ad` / `.csv` matrix."
    )
else:
    n_cells, n_genes = adata.n_obs, adata.n_vars

    # Check 5,000-cell free limit
    if n_cells > FREE_CELL_LIMIT and not is_pro:
        st.warning(f"🔒 Your dataset contains **{n_cells:,} cells**, which exceeds the Free Tier limit ({FREE_CELL_LIMIT:,} cells).")
        st.markdown(
            "**Unlock Unlimited Cells & 300-DPI Exports:**\n"
            "- ⚡ **24-Hour Day Pass ($9)** — Full access for 24 hours, no subscription.\n"
            "- 🚀 **Pro Plan ($19/mo or $149/yr)** — Unlimited analyses all year.\n\n"
            "*(Payment links coming in Layer 6!)*"
        )
    else:
        st.success(f"✅ Loaded: **{st.session_state.dataset_name}**")

        # Summary Metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Cells", f"{n_cells:,}")
        col2.metric("Total Genes", f"{n_genes:,}")
        clusters = adata.obs["louvain"].nunique() if "louvain" in adata.obs else "Raw / Unclustered"
        col3.metric("Detected Clusters", clusters)

        # Preview Cell Metadata Table
        st.subheader("📋 Cell Metadata Preview (First 10 Cells)")
        st.dataframe(adata.obs.head(10), use_container_width=True)
