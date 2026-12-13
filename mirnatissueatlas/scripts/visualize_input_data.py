
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import seaborn as sns
import pandas as pd
from scipy.stats import gaussian_kde

# Every UMAP figure uses the same canvas: a square plot area at a fixed position plus a fixed strip
# on the right for the legend or colour bar. Files of the same kind then line up as panels
# without rescaling (scanpy's own saving crops each file to its legend, so sizes differed).
UMAP_FIGSIZE = (7.5, 5.0)              # inches
UMAP_AXES = [0.04, 0.06, 0.56, 0.84]   # left, bottom, width, height (figure fractions) -> 4.2 x 4.2 in
UMAP_STRIP_LEFT = 0.62                 # legend / colour bar start
LEGEND_ROWS = 35                       # rows per legend column before another column is added
UMAP_LABELS = {"Sequencing_Method": "Sequencing method", "Disease_Condition": "Condition"}


def compute_umap(annotated_object: sc.AnnData) -> sc.AnnData:
    """Scale, PCA (50 components), neighbour graph and UMAP, with scanpy's defaults
    (random_state 0, so the embedding is reproducible). Modifies the object in place."""
    sc.pp.scale(annotated_object)
    sc.pp.pca(annotated_object, n_comps=50)
    sc.pp.neighbors(annotated_object)
    sc.tl.umap(annotated_object)
    return annotated_object


def _category_palette(n):
    if n <= 20:
        return sc.pl.palettes.default_20[:n]
    if n <= 28:
        return sc.pl.palettes.default_28[:n]
    return sc.pl.palettes.default_102[:n]


def plot_umap(annotated_object: sc.AnnData, color_by: str, saveas: str, title: str = None,
              palette: dict = None, point_size: float = 4):
    """UMAP coloured by an obs column on the fixed canvas; needs obsm['X_umap'] (compute_umap)."""
    xy = annotated_object.obsm["X_umap"]
    values = annotated_object.obs[color_by]
    fig = plt.figure(figsize=UMAP_FIGSIZE)
    ax = fig.add_axes(UMAP_AXES)
    strip_width = 1 - UMAP_STRIP_LEFT - 0.01

    if pd.api.types.is_numeric_dtype(values):
        order = np.argsort(values.to_numpy())          # high values drawn on top
        points = ax.scatter(xy[order, 0], xy[order, 1], c=values.to_numpy()[order], cmap="plasma",
                            s=point_size, linewidths=0, rasterized=True)
        cax = fig.add_axes([UMAP_STRIP_LEFT, 0.2, 0.025, 0.56])
        cbar = fig.colorbar(points, cax=cax)
        cbar.set_label(UMAP_LABELS.get(color_by, color_by.replace("_", " ")), fontsize=10)
        cbar.ax.tick_params(labelsize=9)
        cbar.outline.set_visible(False)
    else:
        categories = values.astype(str)
        levels = list(values.cat.categories) if hasattr(values, "cat") else sorted(categories.unique())
        levels = [str(level) for level in levels if (categories == str(level)).any()]
        colors = palette or dict(zip(levels, _category_palette(len(levels))))
        for level in levels:
            mask = (categories == level).to_numpy()
            ax.scatter(xy[mask, 0], xy[mask, 1], color=colors[level], s=point_size, linewidths=0,
                       rasterized=True, label=level)
        ncol = int(np.ceil(len(levels) / LEGEND_ROWS))
        fontsize = 9 if len(levels) <= 22 else 5.5      # long legends (all-atlas) in small type
        ax.legend(loc="upper left", bbox_to_anchor=(UMAP_STRIP_LEFT, 0.9), bbox_transform=fig.transFigure,
                  ncol=ncol, fontsize=fontsize, frameon=False, markerscale=2.5 if len(levels) <= 22 else 2,
                  handletextpad=0.2, columnspacing=0.6, borderaxespad=0,
                  title=UMAP_LABELS.get(color_by, color_by.replace("_", " ")), title_fontsize=10,
                  alignment="left")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP1", fontsize=10)
    ax.set_ylabel("UMAP2", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title or UMAP_LABELS.get(color_by, color_by.replace("_", " ")), fontsize=12, loc="left")
    fig.savefig(saveas, dpi=300)   # no bbox_inches="tight": every file keeps the same size
    plt.close(fig)


def plot_highlight_blood(annotated_object: sc.AnnData, saveas: str, title: str = "Blood samples"):
    tissues = annotated_object.obs["Tissue"].astype(str)
    obj = annotated_object.copy()
    obj.obs["Blood"] = pd.Categorical(np.where(tissues == "blood", "blood", "other tissues"),
                                      categories=["other tissues", "blood"])
    plot_umap(obj, "Blood", saveas, title=title,
              palette={"blood": "tab:red", "other tissues": "lightgray"})


SEX_LABELS = {"m": "Male", "f": "Female"}
SEX_COLORS = {"Male": "mediumspringgreen", "Female": "salmon", "Unknown": "lightgray"}


def plot_age_histograms(annotated_object: sc.AnnData,
                        condition: str = None,
                        tissue: str = None,
                        train_test: str = None):
    """Age histogram with the bars stacked by sex, plus the overall age density (KDE)."""

    obs = annotated_object.obs.copy()
    obs["Sex"] = obs["Sex"].astype(str).map(SEX_LABELS).fillna("Unknown")
    sexes = [sex for sex in SEX_COLORS if (obs["Sex"] == sex).any()]
    n_samples = len(obs)

    sns.set_theme(
        style="whitegrid",
        context="paper",
        font_scale=1.3
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    bins = np.histogram_bin_edges(obs["Age"], bins=20)
    sns.histplot(
        data=obs,
        x="Age",
        hue="Sex",
        hue_order=sexes,
        palette=SEX_COLORS,
        multiple="stack",
        bins=bins,
        stat="count",
        edgecolor="black",
        alpha=0.8,
        ax=ax,
        legend=False
    )
    # Density of all samples, scaled to the number of samples per bin
    if n_samples > 1 and obs["Age"].nunique() > 1:
        ages = np.linspace(bins[0], bins[-1], 300)
        density = gaussian_kde(obs["Age"].astype(float))(ages)
        ax.plot(ages, density * n_samples * (bins[1] - bins[0]), color="black", linewidth=1.5)

    ax.set_xlim(0, 100)

    ax.set_xlabel("Age (years)", fontsize=12)
    ax.set_ylabel("Number of samples", fontsize=12)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=SEX_COLORS[sex], edgecolor="black", alpha=0.8)
               for sex in sexes]
    labels = [f"{sex} (n = {(obs['Sex'] == sex).sum()})" for sex in sexes]
    handles.append(plt.Line2D([], [], color="black", linewidth=1.5))
    labels.append("All samples (density)")
    ax.legend(handles, labels, fontsize=10, loc="upper left", frameon=False)

    if train_test:
        title = f"Age Distribution\n{train_test.capitalize()} set (n = {n_samples})"
        saveas = f"figures/{train_test}_age_histogram.svg"
    else:
        if tissue == "All" and condition == "All":
            title = f"Age Distribution of All Samples (n = {n_samples})"
        else:
            title = (
                f"Age Distribution\n"
                f"Condition: {condition}, Tissue: {tissue}\n"
                f"(n = {n_samples})"
            )
        saveas = f"figures/{condition}_{tissue}_age_histogram.svg"

    ax.set_title(title, fontsize=14)

    sns.despine()

    fig.tight_layout()
    fig.savefig(saveas, bbox_inches="tight")

    plt.close(fig)

def plot_count_of_miRNAs_at_threshold(annotated_object: sc.AnnData, saveas: str):
    expressions = annotated_object.to_df()
    exp_transposed = expressions.T
    exp_transposed['count_exceeds_1'] = (exp_transposed > 1).sum(axis=1)
    exp_transposed['count_exceeds_one_in_fraction'] = exp_transposed['count_exceeds_1'] / (len(exp_transposed.columns.to_list()) - 1)
    exp_transposed.index.name = "miRNA"
    print(exp_transposed)
    mirnas_that_pass_threshold = exp_transposed[exp_transposed["count_exceeds_one_in_fraction"] >= 0.2].index.tolist()
    other_mirnas = len(exp_transposed[exp_transposed["count_exceeds_one_in_fraction"] >= 0.2].index.tolist())
    print(other_mirnas)
    print(len(mirnas_that_pass_threshold), "0.5")

    fractions = np.linspace(0, 1, 101)

    num_miRNAs = [
        (exp_transposed['count_exceeds_one_in_fraction'] >= f).sum()
        for f in fractions
    ]

    plt.figure()
    plt.plot(fractions * 100, num_miRNAs)
    plt.xlabel('% of samples with expression > 1')
    plt.ylabel('Number of miRNAs')
    plt.title('miRNAs expressed above rpmm 1 across samples')

    plt.savefig(saveas, dpi=300, bbox_inches='tight')
    plt.close()
    return mirnas_that_pass_threshold
