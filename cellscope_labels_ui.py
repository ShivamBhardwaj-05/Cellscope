"""Immuno-CellScope: the "Cell Types" tab, where suggested names can be reviewed and renamed."""
import plotly.express as px
import streamlit as st

import cellscope_celltypes as ct
import cellscope_tabs as tabs


def _family(name):
    """Broad cell family of a name, so 'CD4 T cells' and 'T cells' count as agreeing."""
    n = str(name).lower()
    for key, fam in [("plasmacytoid", "pdc"), ("plasma", "plasma"), ("megakaryocyte", "mk"), ("platelet", "mk"),
                     ("dendritic", "dc"), ("nk", "nk"), ("monocyte", "mono"), ("macrophage", "mac"),
                     ("b cell", "b"), ("t cell", "t"), ("neutrophil", "neut"), ("mast", "mast"), ("erythro", "ery")]:
        if key in n:
            return fam
    return n


def _benchmark(adata):
    st.markdown("**🔬 Test the suggestions on real data.** This sample already carries expert cell-type names. "
                "Run the suggester on its clusters and compare.")
    if st.button("Run suggestions on the sample"):
        col = next((c for c in ("louvain", "leiden", "cell_type") if c in adata.obs.columns), None)
        if col is None:
            st.warning("No named clusters were found in this sample.")
            return
        try:
            res = ct.annotate_dataset(adata, col, "benchmark", write=False)
            t = res["table"][["Cluster", "Suggested cell type", "Confidence", "Evidence genes", "Cells"]].copy()
            t = t.rename(columns={"Cluster": "Known name in file"})
            t["Agrees?"] = ["✅" if _family(a) == _family(b) else "⚠️" for a, b in zip(t["Known name in file"], t["Suggested cell type"])]
            st.session_state.benchmark = t
        except Exception as e:
            st.warning(f"Could not run the test: {e}")
    t = st.session_state.get("benchmark")
    if t is not None:
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.caption(f"{int((t['Agrees?'] == '✅').sum())} of {len(t)} clusters agree with the names in the file "
                   "(a broad match such as 'T cells' for 'CD4 T cells' counts as agreeing).")


def render_cell_types(adata, dataset_name, ctx):
    st.subheader("🏷️ Suggested Cell Types")
    ann = st.session_state.annotation
    if not ann or ann.get("dataset") != dataset_name:
        st.info(
            "Cell types are suggested automatically for uploaded data. This dataset "
            "(the built-in sample, or a file that already had cell-type names) keeps its own labels."
        )
        if st.session_state.is_sample:
            _benchmark(adata)
        return
    if "error" in ann:
        st.warning(f"Cell types could not be suggested for this dataset: {ann['error']}")
        return

    st.caption(
        "Each cluster is scored against a built-in panel of immune marker genes (human or mouse names). "
        "These are suggestions, not a verdict: check the evidence genes and rename anything you disagree with. "
        "Confidence: high / medium / low show how clearly one type beat the others; none means no known type matched."
    )

    table = ann["table"]
    shown = table[["Cluster", "Suggested cell type", "Confidence", "Evidence genes", "Cells"]]
    edited = st.data_editor(
        shown, hide_index=True, use_container_width=True, num_rows="fixed",
        disabled=["Cluster", "Confidence", "Evidence genes", "Cells"],
        key=f"ct_editor_{ann.get('version', 0)}",
    )
    st.caption("Tap a name in the **Suggested cell type** column to rename it, then press Apply.")

    if st.button("✅ Apply these names", type="primary"):
        old = table["Suggested cell type"].tolist()
        new = [str(n).strip() for n in edited["Suggested cell type"]]
        new = [n if n and n.lower() != "nan" else o for n, o in zip(new, old)]
        ann.setdefault("original_names", list(old))  # kept for the run log
        ct.apply_names(adata, ann["cluster_col"], dict(zip(table["Cluster"], new)))
        ann["table"]["Suggested cell type"] = new
        ann["version"] = ann.get("version", 0) + 1
        st.session_state.de_result = None
        st.rerun()

    st.download_button(
        "📥 Download cell-type table (.CSV)",
        data=table.to_csv(index=False), file_name=f"{ctx.slug}_cell_types.csv", mime="text/csv",
    )
    st.info("Use **Group cells by** (above the tabs) to switch between these names and the original clusters.")

    scores = ann["scores"]
    keep = scores.columns[scores.max(axis=0) >= 0.1]
    if len(keep):
        shown_scores = scores[keep].copy()
        shown_scores.index = [n if f"({c})" in n else f"{c}: {n}" for c, n in zip(table["Cluster"], table["Suggested cell type"])]
        st.caption("Rows are your clusters with their current names. Columns are the built-in marker-panel cell types, "
                   "so they stay the same when you rename a cluster.")
        fig = px.imshow(
            shown_scores, text_auto=".2f", aspect="auto", color_continuous_scale="Blues", zmin=0, zmax=1,
            labels=dict(color="Score", x="Cell type", y="Cluster"),
            title="How well each cluster matches each cell type", height=max(320, 38 * len(scores) + 200),
        )
        fig.update_xaxes(tickangle=-45, dtick=1, tickfont=dict(size=10))
        fig.update_yaxes(dtick=1, tickfont=dict(size=10))
        fig.update_traces(textfont=dict(size=9))
        fig.update_coloraxes(showscale=False)
        fig = tabs.style_figure(fig, ctx, wm_shift=-125, bottom=160)
        st.plotly_chart(fig, use_container_width=True, config=ctx.config)


# END OF cellscope_labels_ui.py
