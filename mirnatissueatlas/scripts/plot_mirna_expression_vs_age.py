from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from scipy.stats import false_discovery_control, pearsonr, spearmanr

# Expression of individual miRNAs against age, one figure per miRNA with all samples in one
# panel, points coloured by project, a linear fit per project (in the project's colour), and an
# overall linear fit (black, dashed) with the Pearson/Spearman correlation on all samples. Settings come from
# config.yaml (expression_plots): the h5ad file, the projects to use (empty = all), and the
# miRNAs. With an empty miRNA list, top_n > 0 plots the top_n miRNAs most correlated with age
# (|Spearman rho| on the selected samples) and top_n = 0 plots every miRNA.
# Independently of the plotted miRNAs, the Pearson and Spearman correlation with age of every
# miRNA on all selected samples (the whole cohort: no age, prevalence or train/test filter) is
# saved to the correlations output with Benjamini-Hochberg FDRs, sorted by |Spearman rho|, and the
# top report_top printed.
# All miRNAs in the h5ad are used: the high-confidence miRNAs (rule clean_original_h5ad), without
# the prevalence filter.

h5ad_path = snakemake.input.h5ad
output_dir = Path(snakemake.output.plot_dir)
correlations_path = snakemake.output.correlations
report_top = snakemake.params.report_top
projects_to_keep = snakemake.params.projects
requested = snakemake.params.mirnas
top_n = snakemake.params.top_n
log2 = snakemake.params.log2

adata = sc.read_h5ad(h5ad_path)
if projects_to_keep:
    adata = adata[adata.obs["Project"].astype(str).isin(projects_to_keep)].copy()
    if adata.n_obs == 0:
        raise ValueError(f"No samples from projects {projects_to_keep} in {h5ad_path}")
print(f"{adata.n_obs} samples from {adata.obs['Project'].astype(str).unique().tolist()}")

age = adata.obs["Age"].astype(float).to_numpy()
output_dir.mkdir(parents=True, exist_ok=True)

# Correlation of every miRNA with age on the whole cohort, on the plotted scale (log2 or raw):
# Spearman is rank-based, so only Pearson depends on the log2 transform
all_expression = adata.to_df()
if log2:
    all_expression = np.log2(1 + all_expression)
correlations = []
for mirna in all_expression.columns:
    values = all_expression[mirna].to_numpy()
    if np.ptp(values) == 0:
        continue
    pearson_r, pearson_p = pearsonr(age, values)
    spearman_r, spearman_p = spearmanr(age, values)
    correlations.append((mirna, pearson_r, pearson_p, spearman_r, spearman_p))
correlations = pd.DataFrame(correlations, columns=["miRNA", "Pearson_r", "Pearson_pval",
                                                   "Spearman_rho", "Spearman_pval"])
# Benjamini-Hochberg FDR over all tested miRNAs, separately for Pearson and Spearman
correlations.insert(3, "Pearson_FDR", false_discovery_control(correlations["Pearson_pval"], method="bh"))
correlations["Spearman_FDR"] = false_discovery_control(correlations["Spearman_pval"], method="bh")
correlations = correlations.reindex(
    correlations["Spearman_rho"].abs().sort_values(ascending=False).index
).reset_index(drop=True)
correlations.insert(0, "Rank", correlations.index + 1)
Path(correlations_path).parent.mkdir(parents=True, exist_ok=True)
correlations.to_csv(correlations_path, sep="\t", index=False)
print(f"Correlation with age on {adata.n_obs} samples (ages {age.min():.0f}-{age.max():.0f}), "
      f"{len(correlations)} non-constant high-confidence miRNAs; top {report_top} by |Spearman rho|:")
print(correlations.head(report_top).to_string(index=False, float_format=lambda x: f"{x:.3g}"))
by_pearson = correlations.reindex(correlations["Pearson_r"].abs().sort_values(ascending=False).index)
print(f"Top {report_top} by |Pearson r|:")
print(by_pearson.head(report_top).to_string(index=False, float_format=lambda x: f"{x:.3g}"))

if requested:
    missing = [mirna for mirna in requested if mirna not in adata.var_names]
    if missing:
        print(f"Warning: miRNAs not in {h5ad_path}, skipped: {missing}")
    mirnas = [mirna for mirna in requested if mirna in adata.var_names]
    if not mirnas:
        raise ValueError(f"None of the configured miRNAs are in {h5ad_path}")
elif top_n > 0:
    mirnas = correlations["miRNA"].head(top_n).tolist()
else:
    mirnas = adata.var_names.tolist()
print(f"Plotting {len(mirnas)} miRNAs from {h5ad_path}")

expression = adata[:, mirnas].to_df()
if log2:
    expression = np.log2(1 + expression)
projects = adata.obs["Project"].astype(str).to_numpy()
y_label = "log2(1 + expression)" if log2 else "Expression"

project_order = adata.obs["Project"].astype(str).value_counts().index.tolist()
palette = dict(zip(project_order, sns.color_palette("tab10", len(project_order))))

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)


def can_fit(age, values):
    return len(values) > 2 and np.ptp(values) > 0 and np.ptp(age) > 0


def plot_fit(ax, age, values, **line_kwargs):
    slope, intercept = np.polyfit(age, values, 1)
    ages = np.array([age.min(), age.max()])
    ax.plot(ages, intercept + slope * ages, **line_kwargs)


for mirna in mirnas:
    values = expression[mirna].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 6))
    legend_handles, legend_labels = [], []

    for project in project_order[::-1]:  # largest project drawn first, small ones stay visible
        mask = projects == project
        ax.scatter(age[mask], values[mask], s=12, alpha=0.4, color=palette[project])

    # Per-project fits on top of all points; legend lists projects largest first
    for project in project_order:
        mask = projects == project
        label = f"{project} (n={mask.sum()})"
        if can_fit(age[mask], values[mask]):
            plot_fit(ax, age[mask], values[mask], color=palette[project], linewidth=2)
            rho, _ = spearmanr(age[mask], values[mask])
            label += f", ρ={rho:.2f}"
        legend_handles.append(plt.Line2D([], [], marker="o", linewidth=2, alpha=0.8,
                                         color=palette[project]))
        legend_labels.append(label)

    if can_fit(age, values):
        plot_fit(ax, age, values, color="black", linewidth=2, linestyle="--")
        pearson_r, pearson_p = pearsonr(age, values)
        spearman_r, spearman_p = spearmanr(age, values)
        stats = (f"All samples: Pearson r = {pearson_r:.3f} (p = {pearson_p:.1e})\n"
                 f"Spearman ρ = {spearman_r:.3f} (p = {spearman_p:.1e})")
        legend_handles.append(plt.Line2D([], [], color="black", linewidth=2, linestyle="--"))
        legend_labels.append("all samples")
    else:
        stats = "too few samples or constant expression"
    ax.text(0.02, 0.97, stats, transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="lightgray"))

    ax.set_xlabel("Age (years)")
    ax.set_ylabel(y_label)
    ax.set_title(f"{mirna} (n = {len(values)} samples)")
    ax.legend(legend_handles, legend_labels, title="Project: linear fit", fontsize=8,
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / f"{mirna}.svg")
    plt.close(fig)
