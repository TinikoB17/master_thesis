import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

# Applies every blood age model to the healthy samples of other tissues
# (build_external_tissue_dataset.py) and, as reference, to the healthy blood test set.
# Metrics per cohort (Tissue | Biotype | Project), for all samples and for the samples inside
# the blood models' age range.

MODELS = snakemake.params.models  # {name: (model pkl, "scaled" | "all")}
EXTERNAL = {"scaled": snakemake.input.external_scaled, "all": snakemake.input.external_all}
BLOOD = {"scaled": snakemake.input.blood_scaled, "all": snakemake.input.blood_all}
MIN_AGE, MAX_AGE = snakemake.params.model_min_age, snakemake.params.model_max_age
BLOOD_COHORT = "blood | tissue | healthy test set"

INK, MUTED = "#333333", "#8a8a8a"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def load(path, blood):
    data = pd.read_csv(path, sep="\t").set_index("Sample")
    if blood:
        data = data.copy().assign(Cohort=BLOOD_COHORT, Tissue="blood", in_model_age_range=True)
    return data


def predict(name, model_path, kind):
    model = joblib.load(model_path)
    data = pd.concat([load(BLOOD[kind], True), load(EXTERNAL[kind], False)])
    features = list(model.feature_names_in_)
    out = data[["Age", "Sex", "Tissue", "Cohort", "in_model_age_range"]].copy()
    out["predicted_age"] = model.predict(data[features])
    out["gap"] = out["predicted_age"] - out["Age"]
    out.insert(0, "model", name)
    return out


def metrics(part):
    row = {"n": len(part), "age_mean": part["Age"].mean(),
           "MAE": np.abs(part["gap"]).mean(), "gap_mean": part["gap"].mean(),
           "predicted_mean": part["predicted_age"].mean(),
           "predicted_sd": part["predicted_age"].std()}
    if len(part) >= 3 and part["Age"].nunique() > 1:
        row["pearson_r"], row["pearson_p"] = pearsonr(part["Age"], part["predicted_age"])
        row["slope"] = np.polyfit(part["Age"], part["predicted_age"], 1)[0]
    return row


def summarise(pred):
    rows = []
    for (name, cohort), part in pred.groupby(["model", "Cohort"], sort=False):
        rows.append({"model": name, "cohort": cohort, "samples": "all", **metrics(part)})
        inside = part[part["in_model_age_range"]]
        if len(inside) and len(inside) < len(part):
            rows.append({"model": name, "cohort": cohort, "samples": f"age {MIN_AGE}-{MAX_AGE}",
                         **metrics(inside)})
    return pd.DataFrame(rows)


def plot(pred, path):
    models = list(pred["model"].unique())
    cohorts = [BLOOD_COHORT] + sorted(c for c in pred["Cohort"].unique() if c != BLOOD_COHORT)
    colors = {c: (MUTED if c == BLOOD_COHORT else COLORS[i % len(COLORS)]) for i, c in enumerate(cohorts)}
    ncols = 4
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.4 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    low = min(pred["Age"].min(), pred["predicted_age"].quantile(0.005)) - 3
    high = max(pred["Age"].max(), pred["predicted_age"].quantile(0.995)) + 3
    for ax, name in zip(axes, models):
        part = pred[pred["model"] == name]
        ax.axvspan(MIN_AGE, MAX_AGE, color="#f2f2f2", zorder=0)
        for cohort in cohorts:
            data = part[part["Cohort"] == cohort]
            ax.scatter(data["Age"], data["predicted_age"], s=14 if cohort == BLOOD_COHORT else 20,
                       color=colors[cohort], alpha=0.5 if cohort == BLOOD_COHORT else 0.9,
                       edgecolors="white", linewidths=0.5)
        ax.plot([low, high], [low, high], color=MUTED, linestyle="--", linewidth=1)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK)
    for ax in axes[len(models):]:
        ax.axis("off")
    for ax in axes[::ncols]:
        ax.set_ylabel("Predicted age", color=INK)
    for ax in axes[-ncols:]:
        ax.set_xlabel("Actual age", color=INK)
    counts = pred[pred["model"] == models[0]].groupby("Cohort").size()
    handles = [plt.Line2D([], [], linestyle="", marker="o", color=colors[c], markersize=6) for c in cohorts]
    fig.legend(handles, [f"{c} (n={counts[c]})" for c in cohorts], frameon=False, fontsize=8,
               loc="lower right", title=f"Grey band: training age range {MIN_AGE}-{MAX_AGE}",
               title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


predictions = pd.concat([predict(name, path, kind) for name, (path, kind) in MODELS.items()])
predictions.to_csv(snakemake.output.predictions, sep="\t", index_label="Sample")

summary = summarise(predictions)
summary.to_csv(snakemake.output.summary, sep="\t", index=False, float_format="%.4g")
with pd.option_context("display.width", 220, "display.max_columns", None):
    print(summary)

plot(predictions, snakemake.output.scatter_plot)
