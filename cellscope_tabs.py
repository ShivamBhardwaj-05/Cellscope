"""Immuno-CellScope: the four result tabs.

app.py decides WHAT data to show; this file draws it.
`ctx` carries the shared settings: is_pro, template, config, app_name, slug.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import cellscope_core as core
import cellscope_runlog as runlog


def style_figure(fig, ctx, wm_shift=-70, bottom=100):
    """Apply the theme and (for free users) a watermark below the plot."""
    fig.update_layout(template=ctx.template, margin=dict(b=bottom, r=40), font=dict(family="Source Sans Pro, Helvetica, Arial, sans-serif"))
    if not ctx.is_pro:
        fig.add_annotation(
            text=f"Generated with {ctx.app_name}",
            xref="paper", yref="paper", x=1.0, y=0, yshift=wm_shift,
            showarrow=False, font=dict(size=11, color="rgba(120,120,120,0.85)"),
            xanchor="right", yanchor="top",
        )
    return fig


# --------------------------- TAB 1: UMAP ----------------------------------
def render_umap(umap_df, dataset_name, ctx):
    st.subheader("Interactive UMAP Cell Clusters")
    short = dataset_name if len(dataset_name) <= 30 else dataset_name[:29] + "…"
    fig = px.scatter(
        umap_df, x="UMAP_1", y="UMAP_2", color="Cluster",
        title=f"Cell Clusters ({short})", opacity=0.85, height=520,
    )
    fig.update_traces(marker=dict(size=5))
    fig = style_figure(fig, ctx)
    st.plotly_chart(fig, use_container_width=True, config=ctx.config)
    st.caption("UMAP axes have no units: only which cells sit close together matters, not the numbers.")


# --------------------------- TAB 2: GENE EXPRESSION -----------------------
def render_gene(adata, umap_df, ctx):
    st.subheader("Search Any Gene")
    raw_names = adata.raw.var_names if adata.raw is not None else adata.var_names
    all_genes = core.ordered_gene_list(raw_names)
    default_idx = all_genes.index("NKG7") if "NKG7" in all_genes else 0
    gene = st.selectbox(
        "Type or select a gene (immune markers are listed first, e.g. CD3D, CD8A, MS4A1, NKG7, LYZ):",
        all_genes, index=default_idx,
    )
    if not gene:
        return

    plot_df = umap_df.copy()
    plot_df["Expression"] = core.get_gene_values(adata, gene)

    fig = px.scatter(
        plot_df.sort_values("Expression"), x="UMAP_1", y="UMAP_2", color="Expression",
        color_continuous_scale="Viridis", labels={"Expression": gene},
        title=f"{gene} Expression Across Single Cells", height=500,
    )
    fig.update_traces(marker=dict(size=5))
    fig = style_figure(fig, ctx)
    st.plotly_chart(fig, use_container_width=True, config=ctx.config)

    st.subheader(f"🎻 {gene} Expression by Group (Violin Plot)")
    violin = px.violin(
        plot_df, x="Cluster", y="Expression", color="Cluster",
        box=True, points=False, height=520,
        labels={"Expression": f"{gene} expression"},
    )
    violin.update_traces(spanmode="hard")  # never draw past the real data range
    lo = min(0.0, float(plot_df["Expression"].min()))
    hi = float(plot_df["Expression"].max())
    pad = 0.08 * ((hi - lo) or 1.0)
    violin.update_yaxes(range=[lo, hi + pad])  # axis starts at 0 for normal expression data
    violin.update_layout(xaxis_tickangle=-35, showlegend=False)
    violin = style_figure(violin, ctx, wm_shift=-135, bottom=170)
    st.plotly_chart(violin, use_container_width=True, config=ctx.config)


# --------------------------- TAB 3: DIFFERENTIAL EXPRESSION ---------------
def render_de(adata, group_col, dataset_name, ctx):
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
            help="Hides genes detected in fewer than this % of cells in BOTH groups. "
                 "Removes unreliable extreme fold-changes.",
        )

    n_labels = st.slider(
        "Genes to label on each side:", 0, 10, 5,
        help="Labels are only drawn where they will not overlap. Tap any dot to see its gene name.",
    )

    if st.button("🚀 Run Differential Expression Analysis", type="primary"):
        with st.spinner(f"Running Wilcoxon rank-sum test for {target_group}..."):
            try:
                reference = None if ref_group.startswith("All other") else ref_group
                table = core.run_de(adata, group_col, target_group, reference)
                st.session_state.de_result = {
                    "table": table, "dataset": dataset_name, "group_col": group_col,
                    "target": target_group, "reference": ref_group,
                }
                st.session_state.de_history = list(st.session_state.get("de_history") or []) + [
                    runlog.de_entry(group_col, target_group, ref_group, fc_thresh, pval_thresh, min_pct)
                ]
            except Exception as e:
                st.session_state.de_result = None
                st.error(f"Could not run this comparison: {e}")

    res = st.session_state.de_result
    if not (res and res["dataset"] == dataset_name and res["group_col"] == group_col):
        st.info("Choose two groups above and tap **Run Differential Expression Analysis**.")
        return

    table = res["table"].copy()
    keep = core.passes_min_pct(table, min_pct / 100.0)
    table["Regulation"] = core.label_regulation(table, fc_thresh, pval_thresh)

    plot = table[keep].dropna(subset=["lfc_plot", "pvals_adj"]).copy()
    plot["neg_log10_padj"] = -np.log10(plot["pvals_adj"].astype("float64").clip(lower=1e-300))
    n_up = int((plot["Regulation"] == "Upregulated").sum())
    n_down = int((plot["Regulation"] == "Downregulated").sum())
    st.caption(
        f"{res['target']} vs {res['reference']}: {n_up:,} upregulated, {n_down:,} downregulated. "
        f"{int((~keep).sum()):,} low-expression genes hidden."
    )

    if plot.empty:
        st.warning("No genes pass the filters. Try lowering 'Min. % cells expressing'.")
    else:
        _draw_volcano(plot, res, fc_thresh, pval_thresh, n_labels, ctx)
        _draw_top_table(plot, res)

    export = table[["names", "logfoldchanges", "pvals", "pvals_adj", "scores",
                    "pct_target", "pct_reference", "Regulation"]].copy()
    export["passes_min_pct_filter"] = keep
    st.download_button(
        label="📥 Download Full Differential Expression Table (.CSV)",
        data=export.to_csv(index=False),
        file_name=f"{ctx.slug}_{res['target']}_DGE.csv",
        mime="text/csv",
    )
    st.caption(
        "ℹ️ The Wilcoxon test treats every cell as an independent sample. It is well suited to finding marker "
        "genes between cell groups, but p-values are optimistic when comparing experimental conditions. "
        "For that, use replicate-aware (pseudobulk) methods."
    )


# Label placement. Each gene label is modelled as a box of real pixel size, and a label is only kept if
# it overlaps nothing at ANY plot width from a small phone (240 px) to a wide monitor (1400 px).
# Text width is deliberately over-estimated (8 px per character) to allow for different fonts.
_CHAR_PX, _LABEL_H, _GAP = 8.0, 15.0, 5.0
_PLOT_H0 = 330.0
_WIDTHS = (240, 290, 350, 420, 500, 600, 720, 860, 1020, 1200, 1400)
_SLOTS = ["top center", "bottom center", "middle right", "middle left", "top right", "bottom left"]


def _label_box(slot, x, y, text):
    w, h, g = _CHAR_PX * len(text) + 4.0, _LABEL_H, _GAP
    if slot == "top center":
        return (x - w / 2, y + g, x + w / 2, y + g + h)
    if slot == "bottom center":
        return (x - w / 2, y - g - h, x + w / 2, y - g)
    if slot == "middle right":
        return (x + g, y - h / 2, x + g + w, y + h / 2)
    if slot == "middle left":
        return (x - g - w, y - h / 2, x - g, y + h / 2)
    if slot == "top right":
        return (x + g, y + g, x + g + w, y + g + h)
    return (x - g - w, y - g - h, x - g, y - g)  # bottom left


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _covers_dots(box, ox, oy):
    return bool(np.any((ox + 4 > box[0]) & (ox - 4 < box[2]) & (oy + 4 > box[1]) & (oy - 4 < box[3])))


def _place_labels(ranked_frames, n_each, lim, ytop, others):
    """Return {gene: textposition} for up to n_each genes per frame, with no overlapping labels.

    `others` holds the other significant genes. A label avoids covering their dots wherever there is room.
    """
    boxes = {w: [] for w in _WIDTHS}
    dots = {w: [] for w in _WIDTHS}
    if len(others) > 1500:
        others = others.sample(1500, random_state=0)
    ox = {w: ((others["lfc_plot"].to_numpy() + lim) / (2 * lim) * w) for w in _WIDTHS}
    oy = others["neg_log10_padj"].to_numpy() / ytop * _PLOT_H0
    chosen = {}
    for ranked in ranked_frames:
        count = 0
        for _, row in ranked.head(40).iterrows():
            if count >= n_each:
                break
            name = str(row["names"])
            y = row["neg_log10_padj"] / ytop * _PLOT_H0
            xs = {w: (row["lfc_plot"] + lim) / (2 * lim) * w for w in _WIDTHS}
            placed = False
            for avoid_dots in (True, False):  # first try a spot that covers no other dot
                for slot in _SLOTS:
                    ok = True
                    for w in _WIDTHS:
                        box = _label_box(slot, xs[w], y, name)
                        dot = (xs[w] - 4, y - 4, xs[w] + 4, y + 4)
                        outside = box[0] < -30 or box[2] > w + 30 or box[3] > _PLOT_H0 + 20 or box[1] < -2
                        if outside or any(_overlap(box, b) for b in boxes[w]) or any(_overlap(box, d) for d in dots[w]) \
                                or any(_overlap(dot, b) for b in boxes[w]) \
                                or (avoid_dots and _covers_dots(box, ox[w], oy)):
                            ok = False
                            break
                    if ok:
                        for w in _WIDTHS:
                            boxes[w].append(_label_box(slot, xs[w], y, name))
                            dots[w].append((xs[w] - 4, y - 4, xs[w] + 4, y + 4))
                        chosen[name] = slot
                        count += 1
                        placed = True
                        break
                if placed:
                    break
    return chosen


_ANCHORS = {  # slot -> (x anchor, y anchor, x shift px, y shift px)
    "top center": ("center", "bottom", 0, 5),
    "bottom center": ("center", "top", 0, -5),
    "middle right": ("left", "middle", 5, 0),
    "middle left": ("right", "middle", -5, 0),
    "top right": ("left", "bottom", 5, 5),
    "bottom left": ("right", "top", -5, -5),
}


def _add_labels(fig, plot, slots):
    """Draw gene labels with a faint white background so they stay readable over dots."""
    for _, r in plot[plot["names"].isin(list(slots))].iterrows():
        xa, ya, dx, dy = _ANCHORS[slots[r["names"]]]
        fig.add_annotation(
            x=r["lfc_plot"], y=r["neg_log10_padj"], xref="x", yref="y", text=str(r["names"]),
            showarrow=False, xanchor=xa, yanchor=ya, xshift=dx, yshift=dy,
            font=dict(size=10, color="#333"), bgcolor="rgba(255,255,255,0.8)", borderpad=1,
        )


def _draw_volcano(plot, res, fc_thresh, pval_thresh, n_labels, ctx):
    lim = max(2.0, float(plot["lfc_plot"].abs().max()) * 1.1)
    ytop = max(float(plot["neg_log10_padj"].max()) * 1.15, 5.0)
    up_all = plot[plot["Regulation"] == "Upregulated"].sort_values("scores", ascending=False)
    down_all = plot[plot["Regulation"] == "Downregulated"].sort_values("scores", ascending=True)
    others = plot[plot["Regulation"] != "Not significant"]
    slots = _place_labels([up_all, down_all], n_labels, lim, ytop, others)

    colors = {
        "Upregulated": "#E63946",
        "Downregulated": "#457B9D",
        "Not significant": "rgba(160, 160, 160, 0.45)",
    }
    comparison = f"{res['target']} vs {res['reference']}"
    fig = px.scatter(
        plot, x="lfc_plot", y="neg_log10_padj", color="Regulation",
        color_discrete_map=colors,
        category_orders={"Regulation": ["Upregulated", "Downregulated", "Not significant"]},
        hover_name="names",
        hover_data={
            "logfoldchanges": ":.2f", "pvals_adj": ":.2e",
            "pct_target": ":.0%", "pct_reference": ":.0%",
            "lfc_plot": False, "neg_log10_padj": False,
        },
        labels={
            "lfc_plot": "Log2 fold change",
            "neg_log10_padj": "-Log10 adjusted p-value",
        },
        title=f"Volcano Plot: {comparison}", height=560,
    )
    fig.update_traces(marker=dict(size=6))
    _add_labels(fig, plot, slots)
    fig.update_yaxes(range=[0, ytop])  # headroom so top labels are not cut off
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, title_text=""),
        margin=dict(t=110),
    )
    fig.update_xaxes(range=[-lim, lim])
    fig.add_vline(x=fc_thresh, line_dash="dash", line_color="gray")
    fig.add_vline(x=-fc_thresh, line_dash="dash", line_color="gray")
    fig.add_hline(y=-np.log10(pval_thresh), line_dash="dash", line_color="gray")
    fig = style_figure(fig, ctx)
    st.plotly_chart(fig, use_container_width=True, config=ctx.config)


def _draw_top_table(plot, res):
    up = plot[plot["Regulation"] == "Upregulated"].sort_values("scores", ascending=False).head(25)
    st.subheader(f"🏆 Top Upregulated Marker Genes in {res['target']}")
    if up.empty:
        st.info("No upregulated genes at these cutoffs. Try a lower fold-change cutoff.")
        return
    shown = pd.DataFrame({
        "Gene": up["names"].to_numpy(),
        "Log2 FC (capped ±10)": up["lfc_plot"].round(2).to_numpy(),
        "Adj. p-value": up["pvals_adj"].map(lambda v: f"{v:.2e}").to_numpy(),
        "% cells (A)": (up["pct_target"] * 100).round(0).to_numpy(),
        "% cells (B)": (up["pct_reference"] * 100).round(0).to_numpy(),
    })
    st.dataframe(shown, use_container_width=True, hide_index=True)


# --------------------------- TAB 4: METADATA ------------------------------
def render_metadata(adata):
    st.subheader("📋 Cell Metadata Preview (First 20 Cells)")
    meta = adata.obs.head(20).drop(columns=["n_genes_by_counts"], errors="ignore")  # duplicate of n_genes
    st.dataframe(meta, use_container_width=True)


# END OF cellscope_tabs.py
