"""Immuno-CellScope: the "QC Report" tab (how many cells passed quality control, and why)."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import cellscope_qc as qcmod
import cellscope_tabs as tabs

KEPT, REMOVED = "Kept", "Removed"
COLORS = {KEPT: "#457B9D", REMOVED: "#E63946"}


def _dash(value):
    return "-" if value is None else value


def _hist(qc, column, title, xlabel, ctx, threshold=None, log=False):
    """Stacked histogram (kept vs removed cells). Counts are binned here, so even huge files draw fast."""
    ok = qc[column].notna().to_numpy()
    vals = qc.loc[ok, column].to_numpy(dtype=float)
    kept = qc.loc[ok, "kept"].to_numpy()
    if log:
        vals = np.log10(vals + 1.0)
    edges = np.histogram_bin_edges(vals, bins=50)
    centres = (edges[:-1] + edges[1:]) / 2
    parts = []
    for status, mask in ((KEPT, kept), (REMOVED, ~kept)):
        counts, _ = np.histogram(vals[mask], bins=edges)
        parts.append(pd.DataFrame({"x": centres, "Cells": counts, "Status": status}))
    fig = px.bar(
        pd.concat(parts), x="x", y="Cells", color="Status", color_discrete_map=COLORS,
        barmode="stack", labels={"x": xlabel}, title=title, height=320,
    )
    if threshold is not None:
        fig.add_vline(x=float(np.log10(threshold + 1.0)) if log else float(threshold), line_dash="dash", line_color="gray")
    fig.update_layout(bargap=0.05, margin=dict(t=90),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""))
    return tabs.style_figure(fig, ctx)


def render_qc(info, ctx):
    st.subheader("🧪 Quality-Control Report")
    qc = (info or {}).get("qc")
    if qc is None:
        st.info(
            "A QC report is made for uploaded raw count data. This dataset was already processed, or arrived "
            "normalised, so there are no per-cell counts to check."
        )
        return
    s = info["qc_summary"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Cells in file", f"{s['cells_total']:,}")
    c2.metric("Cells kept", f"{s['cells_kept']:,}")
    c3.metric("Cells removed", f"{s['cells_removed']:,}")
    rules = f"Rules used: at least {s['min_genes_per_cell']} detected genes per cell"
    if s["mito_genes_present"]:
        rules += f" and at most {s['max_mito_percent']}% mitochondrial counts"
    st.caption(rules + "; genes seen in fewer than 3 cells were dropped.")

    st.dataframe(pd.DataFrame({
        "Measure": ["Median genes per cell", "Median counts per cell", "Median % mitochondrial"],
        "All cells": [_dash(s["median_genes_all_cells"]), _dash(s["median_counts_all_cells"]), _dash(s["median_pct_mito_all_cells"])],
        "Kept cells": [_dash(s["median_genes_kept_cells"]), _dash(s["median_counts_kept_cells"]), _dash(s["median_pct_mito_kept_cells"])],
    }), hide_index=True, use_container_width=True)

    st.plotly_chart(_hist(qc, "n_genes", "Detected genes per cell", "Genes detected", ctx, s["min_genes_per_cell"]),
                    use_container_width=True, config=ctx.config)
    st.plotly_chart(_hist(qc, "total_counts", "Total counts per cell", "log10 (total counts + 1)", ctx, log=True),
                    use_container_width=True, config=ctx.config)
    if s["mito_genes_present"]:
        st.plotly_chart(_hist(qc, "pct_mito", "Mitochondrial share per cell", "% of counts from mitochondrial genes", ctx, s["max_mito_percent"]),
                        use_container_width=True, config=ctx.config)

    st.markdown("**What this means** (general guidance, not strict rules)")
    for note in qcmod.advice(s):
        st.write("• " + note)
    st.download_button(
        "📥 Download per-cell QC table (.CSV)", data=qc.to_csv(), file_name=f"{ctx.slug}_cell_qc.csv", mime="text/csv",
    )


# END OF cellscope_qc_ui.py
