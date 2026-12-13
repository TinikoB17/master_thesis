import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, norm, pearsonr
from sklearn.metrics import mean_absolute_error

# Applies every trained age model to the healthy test set and to the disease samples
# (produce_disease_data; z-scored with the same healthy training-set stats) and compares the
# age gap = predicted - actual age between the two groups.
#
# Age models regress towards the mean training age (old samples are under-, young ones
# over-predicted), so the raw gap depends on age. Two age-independent comparisons:
#   adjusted_gap: gap minus the gap expected at that age, from a linear fit of gap ~ age on
#                 the healthy test set (the reference group)
#   OLS:          gap ~ disease + Age + Sex on both groups; the disease coefficient is the
#                 mean age gap of the disease samples relative to healthy at equal age and sex

MODELS = snakemake.params.models  # {name: (model pkl, "scaled" | "all")}
INPUTS = {
    "scaled": (snakemake.input.healthy_scaled, snakemake.input.disease_scaled),
    "all": (snakemake.input.healthy_all, snakemake.input.disease_all),
}
HEALTHY = "Healthy"
CONDITIONS = snakemake.params.conditions  # order of the disease groups; empty = as in the data

# Categorical slots in fixed order: healthy is always slot 1, the disease groups follow
# in the order of config disease_conditions
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK = "#333333"
MUTED = "#8a8a8a"


def load(path, group=None):
    data = pd.read_csv(path, sep="\t").set_index("Sample")
    if group is not None:
        data["Disease_Condition"] = group
    return data


def predict(name, model_path, input_kind):
    model = joblib.load(model_path)
    healthy_path, disease_path = INPUTS[input_kind]
    data = pd.concat([load(healthy_path, HEALTHY), load(disease_path)])
    features = data.drop(columns=["Age", "Disease_Condition"])
    out = data[["Age", "Sex", "Disease_Condition"]].copy()
    out["predicted_age"] = model.predict(features)
    out["gap"] = out["predicted_age"] - out["Age"]

    healthy = out["Disease_Condition"] == HEALTHY
    slope, intercept = np.polyfit(out.loc[healthy, "Age"], out.loc[healthy, "gap"], 1)
    out["adjusted_gap"] = out["gap"] - (intercept + slope * out["Age"])
    out.insert(0, "model", name)
    return out


def group_order(pred):
    present = [g for g in pred["Disease_Condition"].unique() if g != HEALTHY]
    ordered = [g for g in CONDITIONS if g in present] + sorted(g for g in present if g not in CONDITIONS)
    return [HEALTHY] + ordered


def group_colors(groups):
    if len(groups) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS) - 1} disease groups can be plotted")
    return dict(zip(groups, SERIES_COLORS))


def pearson_ci(r, n, level=0.95):
    z = np.arctanh(r)
    half = norm.ppf(0.5 + level / 2) / np.sqrt(n - 3)
    return np.tanh(z - half), np.tanh(z + half)


def summarise(pred):
    rows = []
    groups = group_order(pred)
    disease_groups = groups[1:]
    for name, model_pred in pred.groupby("model", sort=False):
        for group in groups:
            part = model_pred[model_pred["Disease_Condition"] == group]
            r = pearsonr(part["Age"], part["predicted_age"])[0]
            r_low, r_high = pearson_ci(r, len(part))
            rows.append({
                "model": name, "group": group, "n": len(part),
                "age_mean": part["Age"].mean(),
                "MAE": mean_absolute_error(part["Age"], part["predicted_age"]),
                "pearson_r": r, "pearson_r_ci_low": r_low, "pearson_r_ci_high": r_high,
                # slope of predicted on actual age: 1 = tracks age fully, 0 = no age signal
                "slope": np.polyfit(part["Age"], part["predicted_age"], 1)[0],
                "gap_mean": part["gap"].mean(),
                "adjusted_gap_mean": part["adjusted_gap"].mean(),
                "adjusted_gap_sd": part["adjusted_gap"].std(),
            })
        for disease in disease_groups:
            part = model_pred[model_pred["Disease_Condition"].isin([HEALTHY, disease])].copy()
            part["disease"] = (part["Disease_Condition"] == disease).astype(int)
            fit = smf.ols("gap ~ disease + Age + C(Sex)", data=part).fit()
            low, high = fit.conf_int().loc["disease"]
            mw = mannwhitneyu(part.loc[part["disease"] == 1, "adjusted_gap"],
                              part.loc[part["disease"] == 0, "adjusted_gap"])
            rows.append({
                "model": name, "group": f"{disease} vs {HEALTHY}",
                "n": int(part["disease"].sum()),
                "ols_disease_effect": fit.params["disease"],
                "ols_ci_low": low, "ols_ci_high": high,
                "ols_pvalue": fit.pvalues["disease"],
                "mannwhitney_pvalue": mw.pvalue,
            })
    return pd.DataFrame(rows)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)


def plot_gaps(pred, path):
    models = list(pred["model"].unique())
    groups = group_order(pred)
    colors = group_colors(groups)
    fig, ax = plt.subplots(figsize=(max(7, 0.55 * len(models) * len(groups) + 2), 4.5))
    width = 0.8 / len(groups)
    for i, group in enumerate(groups):
        offset = (i - (len(groups) - 1) / 2) * width
        values = [pred.loc[(pred["model"] == m) & (pred["Disease_Condition"] == group), "adjusted_gap"]
                  for m in models]
        positions = np.arange(len(models)) + offset
        box = ax.boxplot(values, positions=positions, widths=width * 0.85, patch_artist=True,
                         showfliers=False, medianprops={"color": INK, "linewidth": 1.5},
                         whiskerprops={"color": MUTED}, capprops={"color": MUTED})
        for patch in box["boxes"]:
            patch.set(facecolor=colors[group], alpha=0.75, edgecolor="white", linewidth=1)
        n = len(values[0])
        ax.plot([], [], "s", color=colors[group], alpha=0.75, label=f"{group} (n={n})")
    ax.axhline(0, color=MUTED, linewidth=1, linestyle="--", zorder=0)
    ax.set_xticks(np.arange(len(models)), models, rotation=30, ha="right")
    ax.set_ylabel("Age-adjusted age gap (years)", color=INK)
    ax.set_title("Predicted − actual age, corrected for age (reference: healthy test set)",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_scatter(pred, path):
    models = list(pred["model"].unique())
    ncols = 4
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.3 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    # axis range from the central 99.8% of the predictions, so a few outliers don't squash the plots
    low = min(pred["Age"].min(), pred["predicted_age"].quantile(0.001)) - 2
    high = max(pred["Age"].max(), pred["predicted_age"].quantile(0.999)) + 2
    groups = group_order(pred)
    colors = group_colors(groups)
    for ax, name in zip(axes, models):
        part = pred[pred["model"] == name]
        healthy = part[part["Disease_Condition"] == HEALTHY]
        # With one disease group its points are shown (faint, below the healthy points); with
        # several, only their trend lines, as overlapping clouds of thousands of points are unreadable
        if len(groups) == 2:
            disease = part[part["Disease_Condition"] == groups[1]]
            ax.scatter(disease["Age"], disease["predicted_age"], s=8, color=colors[groups[1]],
                       alpha=0.25, linewidths=0)
        ax.scatter(healthy["Age"], healthy["predicted_age"], s=14, color=colors[HEALTHY], alpha=0.9,
                   edgecolors="white", linewidths=0.6)
        # trend lines, healthy drawn last so it stays on top
        for group in groups[1:] + [HEALTHY]:
            data = part[part["Disease_Condition"] == group]
            slope, intercept = np.polyfit(data["Age"], data["predicted_age"], 1)
            xs = np.array([data["Age"].min(), data["Age"].max()])
            ax.plot(xs, intercept + slope * xs, color=colors[group], linewidth=2.5 if group == HEALTHY else 2,
                    solid_capstyle="round")
        ax.plot([low, high], [low, high], color=MUTED, linestyle="--", linewidth=1)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        style(ax)
    for ax in axes[len(models):]:
        ax.axis("off")
    for ax in axes[::ncols]:
        ax.set_ylabel("Predicted age", color=INK)
    for ax in axes[-ncols:]:
        ax.set_xlabel("Actual age", color=INK)
    counts = part.groupby("Disease_Condition").size()
    handles = [plt.Line2D([], [], color=colors[g], linewidth=2.5, marker="o" if g == HEALTHY else None,
                          markersize=5) for g in groups]
    labels = [f"{'Healthy test' if g == HEALTHY else g} (n={counts[g]})" for g in groups]
    fig.legend(handles, labels, frameon=False, loc="lower right", fontsize=9,
               title="Trend: predicted ~ actual age", title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


predictions = pd.concat([predict(name, path, kind) for name, (path, kind) in MODELS.items()])
predictions.to_csv(snakemake.output.predictions, sep="\t", index_label="Sample")

summary = summarise(predictions)
summary.to_csv(snakemake.output.summary, sep="\t", index=False, float_format="%.4g")
with pd.option_context("display.width", 200, "display.max_columns", None):
    print(summary)

plot_gaps(predictions, snakemake.output.gap_plot)
plot_scatter(predictions, snakemake.output.scatter_plot)
