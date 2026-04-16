from __future__ import annotations

import io
import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import ttest_ind
from sklearn.decomposition import PCA
from streamlit_sortables import sort_items


st.set_page_config(page_title="RNAseqAPP", layout="wide")


@dataclass
class GroupDef:
    name: str
    color: str
    samples: List[str]


def _clean_sample_name(filename: str) -> str:
    return Path(filename).stem


def _read_star_tsv(file_bytes: bytes, filename: str) -> pd.Series:
    df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")
    if df.empty:
        raise ValueError(f"{filename}: file is empty.")

    gene_col = df.columns[0]
    numeric_cols = [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        raise ValueError(f"{filename}: no numeric count column found.")

    # Prefer the last numeric column; many STAR outputs append final-count columns at the end.
    count_col = numeric_cols[-1]
    series = df[[gene_col, count_col]].copy()
    series.columns = ["gene", "count"]
    series = series.dropna(subset=["gene"]).copy()
    series["gene"] = series["gene"].astype(str).str.strip()
    series = series[series["gene"] != ""]
    series = series.groupby("gene", as_index=True)["count"].sum()
    return series


def _build_count_matrix(uploaded_files) -> pd.DataFrame:
    sample_series: Dict[str, pd.Series] = {}
    used_names = set()
    for f in uploaded_files:
        sample = _clean_sample_name(f.name)
        if sample in used_names:
            i = 2
            while f"{sample}_{i}" in used_names:
                i += 1
            sample = f"{sample}_{i}"
        used_names.add(sample)
        sample_series[sample] = _read_star_tsv(f.read(), f.name)

    matrix = pd.DataFrame(sample_series).fillna(0.0)
    matrix = matrix.sort_index()
    return matrix


def _bh_adjust(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(np.nan_to_num(pvals, nan=1.0))
    ranked = pvals[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank if not np.isnan(ranked[i]) else np.nan
        prev = min(prev, val if not np.isnan(val) else prev)
        adj[i] = prev
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0, 1)
    return out


def _pairwise_dge(counts: pd.DataFrame, groups: List[GroupDef]) -> Dict[str, pd.DataFrame]:
    results: Dict[str, pd.DataFrame] = {}
    log_counts = np.log2(counts + 1.0)

    for g1, g2 in itertools.combinations(groups, 2):
        key = f"{g1.name} vs {g2.name}"
        s1 = [s for s in g1.samples if s in counts.columns]
        s2 = [s for s in g2.samples if s in counts.columns]
        if len(s1) == 0 or len(s2) == 0:
            continue

        mean1 = log_counts[s1].mean(axis=1)
        mean2 = log_counts[s2].mean(axis=1)
        log2fc = mean1 - mean2

        if len(s1) > 1 and len(s2) > 1:
            _, pvals = ttest_ind(log_counts[s1].values, log_counts[s2].values, axis=1, equal_var=False, nan_policy="omit")
        else:
            pvals = np.full(shape=log2fc.shape[0], fill_value=np.nan)

        padj = _bh_adjust(pvals)
        res = pd.DataFrame(
            {
                "gene": counts.index,
                "mean_log2_group_1": mean1.values,
                "mean_log2_group_2": mean2.values,
                "log2FC": log2fc.values,
                "pvalue": pvals,
                "padj": padj,
            }
        )
        res["neg_log10_padj"] = -np.log10(res["padj"].replace(0, np.nextafter(0, 1)))
        results[key] = res.sort_values(["padj", "pvalue"], na_position="last")

    return results


def _volcano_plot(df: pd.DataFrame, left_label: str, right_label: str) -> go.Figure:
    fig = px.scatter(
        df,
        x="log2FC",
        y="neg_log10_padj",
        hover_data=["gene", "pvalue", "padj"],
        opacity=0.7,
    )
    fig.update_layout(
        xaxis_title=f"log2 Fold Change ({left_label} < 0 | > 0 {right_label})",
        yaxis_title="-log10(adjusted p-value)",
        margin=dict(l=40, r=40, t=60, b=80),
    )
    fig.add_annotation(x=0.02, y=1.08, xref="paper", yref="paper", text=left_label, showarrow=False, font=dict(size=14))
    fig.add_annotation(x=0.98, y=1.08, xref="paper", yref="paper", text=right_label, showarrow=False, font=dict(size=14))
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    return fig


def _get_group_for_sample(sample: str, groups: List[GroupDef]) -> str:
    for g in groups:
        if sample in g.samples:
            return g.name
    return "Unassigned"


def _pca_frames(counts: pd.DataFrame, groups: List[GroupDef]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    x = np.log2(counts.T + 1.0)
    if x.shape[0] < 2:
        return pd.DataFrame(), pd.DataFrame()

    n_comp_2d = min(2, x.shape[0], x.shape[1])
    n_comp_3d = min(3, x.shape[0], x.shape[1])
    if n_comp_2d < 2:
        return pd.DataFrame(), pd.DataFrame()

    pca2 = PCA(n_components=n_comp_2d)
    p2 = pca2.fit_transform(x.values)
    frame2 = pd.DataFrame({"sample": x.index, "PC1": p2[:, 0], "PC2": p2[:, 1]})
    frame2["group"] = frame2["sample"].apply(lambda s: _get_group_for_sample(s, groups))

    frame3 = pd.DataFrame()
    if n_comp_3d == 3:
        pca3 = PCA(n_components=3)
        p3 = pca3.fit_transform(x.values)
        frame3 = pd.DataFrame({"sample": x.index, "PC1": p3[:, 0], "PC2": p3[:, 1], "PC3": p3[:, 2]})
        frame3["group"] = frame3["sample"].apply(lambda s: _get_group_for_sample(s, groups))
    return frame2, frame3


def _parse_gene_csv(file_bytes: bytes) -> List[str]:
    df = pd.read_csv(io.BytesIO(file_bytes))
    if df.empty:
        return []
    first_col = df.columns[0]
    genes = df[first_col].dropna().astype(str).str.strip()
    genes = genes[genes != ""].tolist()
    return genes


def _canonical_gene_set(genes: List[str]) -> List[str]:
    seen = set()
    out = []
    for g in genes:
        key = g.upper()
        if key not in seen:
            seen.add(key)
            out.append(g)
    return out


def _merge_gene_inputs(selected_csv_genes: List[str], manual_text: str) -> List[str]:
    manual_genes = []
    if manual_text.strip():
        raw = re.split(r",\s*", manual_text.strip())
        manual_genes = [g.strip() for g in raw if g.strip()]
    return _canonical_gene_set(selected_csv_genes + manual_genes)


def _render_group_editor(samples: List[str]) -> List[GroupDef]:
    st.subheader("2) Define Groups")
    st.caption("Create as many groups as needed, name them, and assign TSV samples to each group.")

    if "groups" not in st.session_state:
        st.session_state.groups = [{"name": "Group A", "color": "#1f77b4", "samples": []}]

    col_a, col_b = st.columns([1, 2])
    with col_a:
        if st.button("Add Group"):
            st.session_state.groups.append({"name": f"Group {len(st.session_state.groups) + 1}", "color": "#ff7f0e", "samples": []})
    with col_b:
        st.caption("Tip: assign each sample to one group for clear pairwise DGE.")

    to_delete = None
    for i, g in enumerate(st.session_state.groups):
        with st.expander(f"Group {i + 1}: {g['name']}", expanded=True):
            g["name"] = st.text_input("Group name", value=g["name"], key=f"group_name_{i}")
            g["color"] = st.color_picker("Group color (used for PCA + heatmap annotation)", value=g["color"], key=f"group_color_{i}")
            g["samples"] = st.multiselect("Samples in this group", options=samples, default=[s for s in g["samples"] if s in samples], key=f"group_samples_{i}")
            if st.button("Delete this group", key=f"delete_group_{i}"):
                to_delete = i

    if to_delete is not None:
        st.session_state.groups.pop(to_delete)
        st.rerun()

    groups = [GroupDef(name=g["name"].strip() or f"Group {i+1}", color=g["color"], samples=g["samples"]) for i, g in enumerate(st.session_state.groups)]
    return groups


def _validate_groups(groups: List[GroupDef], samples: List[str]) -> List[str]:
    errors = []
    valid_groups = [g for g in groups if g.samples]
    if len(valid_groups) < 2:
        errors.append("Create at least two groups with one or more samples each.")

    sample_to_groups: Dict[str, List[str]] = {s: [] for s in samples}
    for g in groups:
        for s in g.samples:
            sample_to_groups[s].append(g.name)

    overlaps = {s: gs for s, gs in sample_to_groups.items() if len(gs) > 1}
    if overlaps:
        errors.append("Some samples are in multiple groups. Keep one group per sample for clean comparisons.")

    unassigned = [s for s, gs in sample_to_groups.items() if len(gs) == 0]
    if unassigned:
        errors.append(f"Unassigned samples: {', '.join(unassigned)}")
    return errors


def main() -> None:
    st.title("RNAseqAPP")
    st.write("RNA-seq differential expression and plotting for non-coding scientists.")

    st.header("1) Upload STAR TSV Count Files")
    uploaded = st.file_uploader("Upload one or more TSV files", type=["tsv", "txt"], accept_multiple_files=True)
    if not uploaded:
        st.info("Upload TSV files to begin.")
        return

    try:
        counts = _build_count_matrix(uploaded)
    except Exception as exc:
        st.error(f"Could not read input files: {exc}")
        return

    if counts.shape[1] < 2:
        st.warning("At least two samples are needed.")
        return

    st.success(f"Loaded {counts.shape[1]} samples and {counts.shape[0]} genes.")
    st.dataframe(counts.head(20), use_container_width=True)

    groups = _render_group_editor(list(counts.columns))
    group_errors = _validate_groups(groups, list(counts.columns))
    for e in group_errors:
        st.warning(e)
    valid_groups = [g for g in groups if g.samples]
    if group_errors:
        return

    st.header("3) Pairwise Differential Gene Expression")
    dge_results = _pairwise_dge(counts, valid_groups)
    if not dge_results:
        st.warning("No pairwise comparisons available.")
        return

    comparison = st.selectbox("Select comparison", list(dge_results.keys()))
    dge_df = dge_results[comparison]
    st.dataframe(dge_df, use_container_width=True, height=400)
    st.download_button(
        "Download comparison CSV",
        data=dge_df.to_csv(index=False).encode("utf-8"),
        file_name=f"dge_{comparison.replace(' ', '_')}.csv",
        mime="text/csv",
    )

    st.header("4) Volcano Plot")
    left, right = [x.strip() for x in comparison.split("vs")]
    volc = _volcano_plot(dge_df, left_label=left, right_label=right)
    st.plotly_chart(volc, use_container_width=True)

    st.header("5) PCA (2D and 3D)")
    pca_width = st.slider("PCA width", min_value=500, max_value=1800, value=900, step=50)
    pca_height = st.slider("PCA height", min_value=400, max_value=1200, value=650, step=50)

    frame2, frame3 = _pca_frames(counts, valid_groups)
    color_map = {g.name: g.color for g in valid_groups}
    if not frame2.empty:
        fig2 = px.scatter(frame2, x="PC1", y="PC2", color="group", hover_name="sample", color_discrete_map=color_map)
        fig2.update_layout(width=pca_width, height=pca_height)
        st.plotly_chart(fig2, use_container_width=False)
    else:
        st.info("Need at least 2 components for PCA 2D.")

    if not frame3.empty:
        fig3 = px.scatter_3d(frame3, x="PC1", y="PC2", z="PC3", color="group", hover_name="sample", color_discrete_map=color_map)
        fig3.update_layout(width=pca_width, height=pca_height)
        st.plotly_chart(fig3, use_container_width=False)
    else:
        st.info("Need enough samples/features to generate PCA 3D.")

    st.header("6) Heatmap")
    st.caption("Select gene-list CSVs and/or manually enter genes. Manual input is non-case-sensitive.")

    gene_csvs = st.file_uploader("Upload gene list CSV files", type=["csv"], accept_multiple_files=True, key="gene_csvs")
    csv_gene_map: Dict[str, List[str]] = {}
    if gene_csvs:
        for gf in gene_csvs:
            try:
                csv_gene_map[gf.name] = _parse_gene_csv(gf.read())
            except Exception:
                csv_gene_map[gf.name] = []

    selected_csvs = st.multiselect("Select gene-list CSVs", options=list(csv_gene_map.keys()))
    selected_csv_genes = []
    for csv_name in selected_csvs:
        selected_csv_genes.extend(csv_gene_map.get(csv_name, []))

    manual_gene_text = st.text_input("Additional genes (comma + space separated, e.g. TP53, MYC, EGFR)")
    merged_genes = _merge_gene_inputs(selected_csv_genes, manual_gene_text)

    if not merged_genes:
        st.info("Select at least one gene from CSV and/or manual input.")
        return

    gene_index_upper = {g.upper(): g for g in counts.index}
    selected_present_genes = [gene_index_upper[g.upper()] for g in merged_genes if g.upper() in gene_index_upper]
    missing_genes = [g for g in merged_genes if g.upper() not in gene_index_upper]
    if missing_genes:
        st.warning(f"These genes were not found in loaded TSVs: {', '.join(missing_genes[:20])}")

    selected_present_genes = _canonical_gene_set(selected_present_genes)
    if not selected_present_genes:
        st.info("No selected genes found in count data.")
        return

    st.subheader("Reorder genes (drag and drop)")
    reordered_genes = sort_items(selected_present_genes, direction="vertical")
    if not reordered_genes:
        reordered_genes = selected_present_genes

    heat_df = np.log2(counts.loc[reordered_genes] + 1.0)
    fig_hm = go.Figure(
        data=go.Heatmap(
            z=heat_df.values,
            x=heat_df.columns.tolist(),
            y=heat_df.index.tolist(),
            colorbar=dict(title="log2(count + 1)"),
            colorscale="Viridis",
        )
    )
    fig_hm.update_layout(
        xaxis_title="Samples (TSVs)",
        yaxis_title="Genes",
        height=max(500, min(1400, 40 * len(reordered_genes))),
        margin=dict(l=120, r=40, t=50, b=140),
    )

    samples = list(heat_df.columns)
    n = len(samples)
    for g in valid_groups:
        idx = [samples.index(s) for s in g.samples if s in samples]
        if not idx:
            continue
        x0 = (min(idx) - 0.5) / n
        x1 = (max(idx) + 0.5) / n
        fig_hm.add_shape(
            type="line",
            xref="paper",
            yref="paper",
            x0=max(0.0, x0),
            x1=min(1.0, x1),
            y0=-0.08,
            y1=-0.08,
            line=dict(color=g.color, width=8),
        )
        fig_hm.add_annotation(
            x=((x0 + x1) / 2.0),
            y=-0.16,
            xref="paper",
            yref="paper",
            text=g.name,
            showarrow=False,
            font=dict(color=g.color),
        )

    st.plotly_chart(fig_hm, use_container_width=True)


if __name__ == "__main__":
    main()
