from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Compares the SHAP feature importances of all age models (shap_comparison rule).
# Input: one importance table per model (shap rule). Output: all tables in one, and a heatmap
# of the features in the top top_n of any model. Colour = the feature's share of the model's
# total mean |SHAP| (comparable between models with different numbers of features and
# prediction ranges); sign = direction (+: higher feature value, older predicted age).

top_n = snakemake.params.top_n
models = snakemake.params.models  # display order

importance = pd.concat([pd.read_csv(path, sep="\t") for path in snakemake.input.importance])
Path(snakemake.output.table).parent.mkdir(parents=True, exist_ok=True)
importance.to_csv(snakemake.output.table, sep="\t", index=False)

top_features = importance.loc[importance["rank"] <= top_n, "feature"].unique()
share = importance.pivot(index="feature", columns="model", values="share").reindex(columns=models)
direction = importance.pivot(index="feature", columns="model", values="direction").reindex(columns=models)
rank = importance.pivot(index="feature", columns="model", values="rank").reindex(columns=models)
share = share.loc[top_features]
# Order: by the number of models with the feature in their top top_n, then mean share
in_top = (rank.loc[top_features] <= top_n).sum(axis=1)
order = pd.DataFrame({"in_top": in_top, "share": share.mean(axis=1)}).sort_values(
    ["in_top", "share"], ascending=False).index
share, direction, in_top = share.loc[order], direction.loc[order], in_top.loc[order]

print(f"{len(order)} features in the top {top_n} of at least one model; "
      f"in the top {top_n} of every model: {list(in_top[in_top == len(models)].index)}")

fig, ax = plt.subplots(figsize=(1.0 * len(models) + 4, 0.26 * len(order) + 2))
values = share.to_numpy() * 100
image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap="Blues", vmin=0,
                  vmax=np.nanmax(values))
image.cmap.set_bad("#f2f2f2")
for i in range(values.shape[0]):
    for j in range(values.shape[1]):
        if np.isnan(values[i, j]) or direction.iat[i, j] == 0:
            continue
        light = values[i, j] > 0.55 * np.nanmax(values)
        ax.text(j, i, "+" if direction.iat[i, j] > 0 else "−", ha="center", va="center",
                fontsize=8, color="white" if light else "#333333")
ax.set_xticks(range(len(models)), models, rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(len(order)), [f"{f.replace('hsa-', '')} ({in_top[f]})" for f in order], fontsize=7)
ax.set_xticks(np.arange(len(models) + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(len(order) + 1) - 0.5, minor=True)
ax.grid(which="minor", color="white", linewidth=1.5)
ax.tick_params(which="minor", length=0)
fig.colorbar(image, ax=ax, label="share of the model's total mean |SHAP| (%)", shrink=0.6)
ax.set_title(f"SHAP feature importance across age models\n"
             f"features in the top {top_n} of any model (in brackets: number of models); "
             f"+/−: higher value → older/younger predicted age; grey: not used by the model",
             fontsize=9)
fig.tight_layout()
Path(snakemake.output.heatmap).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(snakemake.output.heatmap)
plt.close(fig)
