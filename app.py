import streamlit as st

st.set_page_config(page_title="CellScope | Single-Cell Explorer", page_icon="🧬", layout="wide")

st.title("🧬 Single-Cell RNA-seq & Immunology Explorer")
st.caption("No-code differential gene expression, UMAP clustering, and publication-ready plots.")
st.info("🔒 **100% Private:** Uploaded datasets are processed in temporary memory and automatically deleted when you close this tab.")

st.subheader("🚀 Server Status: Live & Free!")
st.write("Layer 1 complete. Next up: adding the file uploader and one-click PBMC immune sample dataset.")

with st.sidebar:
    st.header("⚙️ Controls")
    st.write("Upload & filter tools coming in Layer 2.")
    st.markdown("---")
    st.write("☕ Donation & Feedback boxes coming in Layer 5.")
