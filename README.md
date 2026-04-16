# RNAseqAPP

User-friendly Streamlit app for non-coding scientists to run RNA-seq differential gene expression (DGE) analyses and generate publication-ready plots from STAR-aligned TSV count outputs.

## Goals

- Make RNA-seq count analysis accessible to non-programmers.
- Support flexible experiment setup across any number of user-defined groups.
- Automatically run pairwise DGE comparisons across all groups.
- Generate interactive, scientist-friendly visualizations (volcano, PCA, heatmap).

## Core Features

### 1) Data Input

- Accept STAR-aligned TSV outputs containing count data.
- Let users upload/select multiple TSV files from various sources.
- Treat each TSV file as one sample.

### 2) Group Builder

- Users can create any number of groups.
- Users can name each group.
- Users can assign one or more TSV files to each group.
- The UI should clearly show which files belong to which group.

### 3) Differential Gene Expression (DGE)

- DGE must run for every pairwise group combination.
- Example with groups `A`, `B`, and `C`:
  - `A vs B`
  - `A vs C`
  - `B vs C`
- Present results per comparison in a clear, selectable format.

### 4) Volcano Plots

- Generate one volcano plot for each pairwise group comparison.
- Label the top of the plot on each side to indicate which group the upregulated genes correspond to.
- Keep naming consistent with group names selected by the user.

### 5) PCA (2D and 3D)

- Each TSV/sample should be a single point.
- Samples in the same group should share color.
- Users should be able to interactively:
  - change group colors (PCA-specific color controls),
  - adjust plot dimensions (width/height).
- Provide both 2D PCA and 3D PCA views.

### 6) Heatmaps with Gene List Selection

- Load selectable gene lists from CSV files.
- Show gene-list CSV names in a dropdown.
- Allow selecting multiple CSVs at once.
- If a gene appears in multiple selected CSVs, keep it only once (deduplicated, still selected).
- Allow manual additional gene entry via text input:
  - non-case-sensitive matching,
  - genes separated by `, ` (comma + space).
- Heatmap layout:
  - Y-axis: genes
  - X-axis: samples (one column per TSV)
  - Group annotation line beneath X-axis, spanning the samples in each group
  - Annotation line color should match that group's PCA color
- Users should be able to reorder genes interactively by dragging rows up/down.

## Suggested Project Structure

```text
RNAseqAPP/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── sample_counts/
│   └── gene_lists/
├── src/
│   ├── io/
│   ├── grouping/
│   ├── dge/
│   └── plots/
└── tests/
```

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies from `requirements.txt`.
3. Start app:

```bash
streamlit run app.py
```

## Usability Principles

- Use plain-language UI labels (avoid coding terms where possible).
- Include step-by-step workflow sections:
  1. Upload/select files
  2. Define groups
  3. Run DGE
  4. Explore plots
- Validate common user mistakes early (missing files, empty groups, invalid gene names).
- Provide downloadable result tables and plot exports.

## Planned Outputs

- Pairwise DGE result tables for every group pair.
- Volcano plots for every pairwise comparison.
- 2D PCA and 3D PCA plots with interactive group color controls.
- Heatmaps from selected/manual genes with group-aware sample annotation.

## License

This project is licensed under the terms in `LICENSE`.
