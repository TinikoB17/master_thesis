from itertools import combinations
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import false_discovery_control

from analysis_config import age_bins

# Differential expression of miRNAs between age groups.
# Input (config.yaml, differential_expression_age_groups: samples): the whole cohort (all healthy
# blood samples and high-confidence miRNAs, RPMM, log2(1 + RPMM) taken here), or the
# prevalence-filtered log2(1 + RPMM) 40-80 cohort (training set, or training and test set).
# Samples are put in
# age groups (by default the age bins of config.yaml age, as in the per-age-group model
# errors), and every miRNA is fitted with
#   expression ~ age group + covariates (Project, Sex)
# by ordinary least squares, the youngest group as reference.
#   omnibus:   F-test of all age-group terms together (does expression differ between any
#              age groups?)
#   contrasts: t-test of the difference between two groups (log2 fold change, older vs younger
#              group), each group vs the youngest ("reference") or every pair ("pairwise")
# Both use the Benjamini-Hochberg FDR over all miRNAs: significant if FDR < alpha, separately for
# the omnibus test and for each contrast.

inputs = snakemake.input.expression
output_omnibus = snakemake.output.omnibus
output_contrasts = snakemake.output.contrasts
output_volcano = snakemake.output.volcano
output_heatmap = snakemake.output.heatmap
covariates = snakemake.params.covariates
alpha = snakemake.params.alpha
contrast_mode = snakemake.params.contrasts
sample_label = snakemake.params.sample_label
log2_transform = snakemake.params.log2_transform
min_group_size = snakemake.params.min_group_size
edges = snakemake.params.bin_edges or age_bins()

if contrast_mode not in ("reference", "pairwise"):
    raise ValueError(f"contrasts must be 'reference' or 'pairwise', not {contrast_mode!r}")

adata = ad.concat([ad.read_h5ad(path) for path in inputs], join="inner")
expression = adata.to_df()
if log2_transform:
    expression = np.log2(1 + expression)
# Constant miRNAs (e.g. never detected) cannot be tested
expression = expression.loc[:, expression.std() > 0]
obs = adata.obs.copy()
age = obs["Age"].astype(float)
n_mirnas = expression.shape[1]


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR; untestable miRNAs (NaN p-value) count as p = 1."""
    return false_discovery_control(np.nan_to_num(np.asarray(pvals, dtype=float), nan=1.0), method="bh")


def p_cutoff(pvals, fdr):
    """Largest raw p-value with FDR < alpha (the BH cut-off), NaN if none is significant."""
    significant = np.asarray(pvals)[np.asarray(fdr) < alpha]
    return significant.max() if len(significant) else np.nan


# --- Age groups -------------------------------------------------------------------------------
def group_label(left, right):
    return f"{left:g}-{right:g}"


labels = [group_label(a, b) for a, b in zip(edges[:-1], edges[1:])]
group = pd.cut(age, bins=edges, labels=labels, include_lowest=True)
outside = group.isna()
if outside.any():
    print(f"Dropping {outside.sum()} samples outside the age groups {edges[0]}-{edges[-1]}")
group = group[~outside]
expression = expression.loc[group.index]
obs = obs.loc[group.index]

counts = group.value_counts().reindex(labels)
too_small = counts[counts < min_group_size]
if len(too_small):
    raise ValueError(f"Age groups with fewer than {min_group_size} samples: {too_small.to_dict()}. "
                     f"Merge them by setting bin_edges in config.yaml (differential_expression_age_groups).")
print("Samples per age group:\n" + counts.to_string())


# --- Design matrix: intercept, age-group dummies (youngest = reference), covariates ----------
group_dummies = pd.get_dummies(group, prefix="group", prefix_sep=":", dtype=float)
group_cols = [f"group:{label}" for label in labels[1:]]
design = pd.DataFrame({"intercept": 1.0}, index=obs.index).join(group_dummies[group_cols])
for covariate in covariates:
    dummies = pd.get_dummies(obs[covariate].astype(str), prefix=covariate, drop_first=True, dtype=float)
    design = design.join(dummies)
X = design.to_numpy()
Y = expression.to_numpy(dtype=float)
n, p = X.shape
if np.linalg.matrix_rank(X) < p:
    raise ValueError("Design matrix is rank deficient (age groups confounded with the covariates)")


def ols(X, Y):
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ Y
    rss = ((Y - X @ beta) ** 2).sum(axis=0)
    return beta, XtX_inv, rss


beta, XtX_inv, rss_full = ols(X, Y)
df_resid = n - p
sigma2 = rss_full / df_resid


# --- Omnibus F-test: full model vs model without the age-group terms -------------------------
reduced_cols = [c for c in design.columns if c not in group_cols]
_, _, rss_reduced = ols(design[reduced_cols].to_numpy(), Y)
df_groups = len(group_cols)
with np.errstate(divide="ignore", invalid="ignore"):
    f_stat = ((rss_reduced - rss_full) / df_groups) / sigma2
f_pval = stats.f.sf(f_stat, df_groups, df_resid)
# Share of the variance left by the covariates that the age groups explain
partial_eta2 = (rss_reduced - rss_full) / rss_reduced

group_means = expression.groupby(group, observed=True).mean().T[labels]
omnibus = pd.DataFrame({
    "miRNA": expression.columns,
    "F": f_stat,
    "df_groups": df_groups,
    "df_resid": df_resid,
    "partial_eta2": partial_eta2,
    "pval": f_pval,
    "fdr": bh_fdr(f_pval),
    "mean_log2": expression.mean().values,
})
omnibus = omnibus.join(group_means.add_prefix("mean_log2:").reset_index(drop=True))
omnibus["significant"] = omnibus["fdr"] < alpha
omnibus = omnibus.sort_values("pval").reset_index(drop=True)
Path(output_omnibus).parent.mkdir(parents=True, exist_ok=True)
omnibus.to_csv(output_omnibus, sep="\t", index=False)


# --- Contrasts between groups: c' beta, older group minus younger group ---------------------
def contrast_vector(older, younger):
    c = np.zeros(p)
    for label, sign in ((older, 1.0), (younger, -1.0)):
        if label != labels[0]:
            c[design.columns.get_loc(f"group:{label}")] = sign
    return c


pairs = ([(labels[0], label) for label in labels[1:]] if contrast_mode == "reference"
         else list(combinations(labels, 2)))
contrast_tables = []
for younger, older in pairs:
    c = contrast_vector(older, younger)
    estimate = c @ beta
    se = np.sqrt(sigma2 * (c @ XtX_inv @ c))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = estimate / se
    pval = 2 * stats.t.sf(np.abs(t_stat), df_resid)
    table = pd.DataFrame({
        "contrast": f"{older} vs {younger}",
        "older_group": older,
        "younger_group": younger,
        "n_older": counts[older],
        "n_younger": counts[younger],
        "miRNA": expression.columns,
        "log2FC": estimate,
        "se": se,
        "t": t_stat,
        "pval": pval,
        "fdr": bh_fdr(pval),
    })
    table["significant"] = table["fdr"] < alpha
    table["direction"] = np.where(~table["significant"], "",
                                  np.where(table["log2FC"] > 0, "higher in older", "lower in older"))
    contrast_tables.append(table.sort_values("pval"))
contrasts = pd.concat(contrast_tables, ignore_index=True)
contrasts.to_csv(output_contrasts, sep="\t", index=False)

significant = omnibus[omnibus["significant"]]
print(f"{n_mirnas} miRNAs, {n} samples ({sample_label}), {len(labels)} age groups, "
      f"covariates: {covariates}")
print(f"Benjamini-Hochberg FDR < {alpha} over {n_mirnas} miRNAs "
      f"(omnibus: P < {p_cutoff(omnibus['pval'], omnibus['fdr']):.2e})")
print(f"Omnibus F-test: {len(significant)} miRNAs differ between age groups")
print(significant.head(20)[["miRNA", "F", "partial_eta2", "pval", "fdr"]].to_string(index=False))
summary = (contrasts.groupby("contrast", sort=False)
           .agg(up=("direction", lambda d: (d == "higher in older").sum()),
                down=("direction", lambda d: (d == "lower in older").sum())))
print("Significant miRNAs per contrast (higher / lower in the older group):\n" + summary.to_string())


# --- Volcano plots: one SVG per contrast, same axis limits in all -----------------------------
def repel_labels(ax, annotations, step=1.5, max_iter=400):
    """Move overlapping labels apart vertically (in offset points) until none overlap."""
    renderer = ax.figure.canvas.get_renderer()
    for _ in range(max_iter):
        boxes = [a.get_window_extent(renderer).expanded(1.04, 1.25) for a in annotations]
        moved = False
        for i in range(len(annotations)):
            for j in range(i + 1, len(annotations)):
                if boxes[i].overlaps(boxes[j]):
                    lower, upper = (i, j) if boxes[i].y0 <= boxes[j].y0 else (j, i)
                    for k, shift in ((lower, -step), (upper, step)):
                        x, y = annotations[k].xyann
                        annotations[k].xyann = (x, y + shift)
                    moved = True
        if not moved:
            break


colors = {"higher in older": "#c0392b", "lower in older": "#2e6da4", "": "lightgray"}
labels_legend = {"higher in older": "higher in older group", "lower in older": "lower in older group",
                 "": "not significant"}
all_fc = contrasts["log2FC"].replace([np.inf, -np.inf], np.nan)
all_logp = -np.log10(contrasts["pval"].clip(lower=1e-300))
x_limit = 1.08 * np.nanmax(np.abs(all_fc))
y_limit = 1.12 * np.nanmax(all_logp)
volcano_dir = Path(output_volcano)
volcano_dir.mkdir(parents=True, exist_ok=True)
n_labels = 8

for table in contrast_tables:
    first = table.iloc[0]
    fig, ax = plt.subplots(figsize=(8, 6))
    logp = -np.log10(table["pval"].clip(lower=1e-300))
    for key in ["", "lower in older", "higher in older"]:
        mask = table["direction"] == key
        ax.scatter(table.loc[mask, "log2FC"], logp[mask], s=14, alpha=0.75, color=colors[key],
                   edgecolors="none", label=f"{labels_legend[key]} ({mask.sum()})")
    cutoff = p_cutoff(table["pval"], table["fdr"])
    if not np.isnan(cutoff):
        ax.axhline(-np.log10(cutoff), color="grey", linestyle=":", linewidth=0.9)
    ax.axvline(0, color="grey", linewidth=0.6)
    ax.set_xlim(-x_limit, x_limit)
    ax.set_ylim(0, y_limit)
    fig.canvas.draw()

    # Labels of the top significant miRNAs: placed without leader lines (a line would count in
    # the overlap test), moved apart, then joined to their points by a line
    annotations = []
    for idx, row in table[table["significant"]].head(n_labels).iterrows():
        right = row["log2FC"] >= 0
        annotations.append(ax.annotate(
            row["miRNA"].replace("hsa-", ""), (row["log2FC"], logp[idx]),
            xytext=(8 if right else -8, 4), textcoords="offset points",
            ha="left" if right else "right", va="center", fontsize=8))
    repel_labels(ax, annotations)
    for annotation in annotations:
        ax.annotate("", annotation.xy, xytext=annotation.xyann, textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color="dimgray", linewidth=0.6,
                                    shrinkA=0, shrinkB=2))

    ax.set_xlabel("log2 fold change, older vs younger group")
    ax.set_ylabel("-log10 p-value")
    ax.set_title(f"{first['older_group']} (n = {first['n_older']}) vs "
                 f"{first['younger_group']} (n = {first['n_younger']}) years\n"
                 f"healthy blood, {sample_label}\n"
                 f"adjusted for {', '.join(covariates) or 'nothing'}; "
                 + (f"dotted line: FDR = {alpha} (P = {cutoff:.1e})" if not np.isnan(cutoff)
                    else f"no miRNA at FDR < {alpha}"), fontsize=9)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    fig.savefig(volcano_dir / f"volcano_{first['older_group']}_vs_{first['younger_group']}.svg",
                bbox_inches="tight")
    plt.close(fig)


# --- Heatmap: group means of the top omnibus miRNAs, z-scored across groups ------------------
top = significant.head(40)
fig_height = 2 + 0.22 * max(len(top), 1)
fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 3, fig_height))
if len(top):
    means = top.set_index("miRNA")[[f"mean_log2:{label}" for label in labels]]
    z = means.sub(means.mean(axis=1), axis=0).div(means.std(axis=1).replace(0, np.nan), axis=0)
    limit = np.nanmax(np.abs(z.to_numpy()))
    image = ax.imshow(z.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_yticks(range(len(z)), [name.replace("hsa-", "") for name in z.index], fontsize=7)
    ax.set_xticks(range(len(labels)), [f"{label}\n(n = {counts[label]})" for label in labels], fontsize=8)
    fig.colorbar(image, ax=ax, label="group mean, z-score", shrink=0.8)
    ax.set_xlabel("age group (years)")
    ax.set_title(f"Top {len(top)} of {len(significant)} miRNAs differing between age groups\n"
                 f"(F-test, FDR < {alpha}; mean log2 expression per group, z-scored per miRNA)", fontsize=10)
else:
    ax.axis("off")
    ax.text(0.5, 0.5, f"No miRNA differs between age groups\n(F-test, FDR < {alpha})",
            ha="center", va="center")
fig.tight_layout()
fig.savefig(output_heatmap)
plt.close(fig)
