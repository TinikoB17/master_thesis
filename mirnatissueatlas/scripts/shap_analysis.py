from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor

# SHAP values for one trained age model (shap rule; settings in config.yaml, shap).
# Every model is a pipeline: preprocess (power transform, one-hot Sex) -> SelectKBest ->
# [polynomial features / scaling] -> estimator. SHAP explains the part after the feature
# selection, so the features are the selected miRNAs (and Sex) as the estimator sees them
# (z-scored log2 expression; the power-transformed miRNAs on that scale):
#   LinearRegression, Lasso:        LinearExplainer (exact; reference = training-set mean)
#   HistGradientBoostingRegressor:  TreeExplainer (exact, tree path dependent)
#   anything else (poly2, SVR):     model-agnostic (exact for <= 10 features, otherwise
#                                   permutation), with background_size training samples as
#                                   the reference distribution
# The one-hot Sex columns are summed into one feature "Sex" (feature value 1 = male).
# A SHAP value is the number of years the feature moves this sample's predicted age away from
# the mean prediction; per sample they sum to prediction - base value.

model_path = snakemake.input.model
train_path = snakemake.input.train
test_path = snakemake.input.test
model_name = snakemake.params.model_name
samples = snakemake.params.samples
background_size = snakemake.params.background_size
max_display = snakemake.params.max_display
n_dependence = snakemake.params.n_dependence
seed = snakemake.params.seed

if samples not in ("test", "train", "all"):
    raise ValueError(f"shap samples must be 'test', 'train' or 'all', not {samples!r}")


def load(path):
    return pd.read_csv(path, sep="\t").set_index("Sample")


train = load(train_path)
test = load(test_path)
explained = {"test": test, "train": train, "all": pd.concat([train, test])}[samples]
sample_label = {"test": "test set", "train": "training set", "all": "training and test set"}[samples]

pipeline = joblib.load(model_path)
steps = [name for name, _ in pipeline.steps]
cut = steps.index("feature_selection") + 1
selector, head = pipeline[:cut], pipeline[cut:]
estimator = pipeline[-1]

X_train = selector.transform(train.drop(columns="Age"))
X = selector.transform(explained.drop(columns="Age"))
X_train = np.asarray(X_train.toarray() if hasattr(X_train, "toarray") else X_train, dtype=float)
X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)
raw_names = [name.split("__", 1)[-1] for name in selector.get_feature_names_out()]

rng = np.random.default_rng(seed)
background = X_train[rng.choice(len(X_train), min(background_size, len(X_train)), replace=False)]

if len(head) == 1 and isinstance(estimator, (LinearRegression, Lasso)):
    method = "linear (exact)"
    explainer = shap.LinearExplainer(estimator, shap.maskers.Independent(X_train, max_samples=len(X_train)))
    values = explainer(X)
elif len(head) == 1 and isinstance(estimator, HistGradientBoostingRegressor):
    method = "tree (exact)"
    explainer = shap.TreeExplainer(estimator)
    values = explainer(X)
else:
    masker = shap.maskers.Independent(background, max_samples=len(background))
    if X.shape[1] <= 10:
        method = f"exact, {len(background)} background samples"
        explainer = shap.ExactExplainer(head.predict, masker)
        values = explainer(X)
    else:
        method = f"permutation, {len(background)} background samples"
        explainer = shap.PermutationExplainer(head.predict, masker, seed=seed)
        values = explainer(X, max_evals=2 * X.shape[1] + 1, silent=True)

shap_values = pd.DataFrame(values.values, index=explained.index, columns=raw_names)
feature_values = pd.DataFrame(X, index=explained.index, columns=raw_names)
base_value = float(np.ravel(values.base_values)[0])

# Sex one-hot columns -> one feature
sex_cols = [c for c in raw_names if c.startswith("Sex_")]
if sex_cols:
    shap_values["Sex"] = shap_values[sex_cols].sum(axis=1)
    feature_values["Sex"] = (explained["Sex"] == "m").astype(float)
    shap_values = shap_values.drop(columns=sex_cols)
    feature_values = feature_values.drop(columns=sex_cols)

prediction = pipeline.predict(explained.drop(columns="Age"))
additivity = np.abs(shap_values.sum(axis=1) + np.ravel(values.base_values) - prediction).max()
print(f"{model_name}: {shap_values.shape[1]} features, {len(explained)} samples ({sample_label}), "
      f"SHAP {method}; max |sum(SHAP) + base - prediction| = {additivity:.2e}")

out = shap_values.copy()
out.insert(0, "base_value", np.ravel(values.base_values))
out.insert(0, "predicted_age", prediction)
out.insert(0, "Age", explained["Age"])
Path(snakemake.output.values).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(snakemake.output.values, sep="\t")

importance = pd.DataFrame({
    "model": model_name,
    "feature": shap_values.columns,
    "mean_abs_shap": shap_values.abs().mean().values,
    # sign of the relation between feature value and SHAP value: + = higher value, older age
    "direction": [np.sign(np.corrcoef(feature_values[c], shap_values[c])[0, 1])
                  if feature_values[c].std() > 0 and shap_values[c].std() > 0 else 0.0
                  for c in shap_values.columns],
}).sort_values("mean_abs_shap", ascending=False)
importance["share"] = importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()
importance["rank"] = np.arange(1, len(importance) + 1)
importance.to_csv(snakemake.output.importance, sep="\t", index=False)
print(importance.head(10)[["feature", "mean_abs_shap", "share", "direction"]].to_string(index=False))

explanation = shap.Explanation(
    values=shap_values.to_numpy(), base_values=np.ravel(values.base_values),
    data=feature_values.to_numpy(), feature_names=[c.replace("hsa-", "") for c in shap_values.columns])


# --- Summary: beeswarm + mean |SHAP| bar -----------------------------------------------------
n_show = min(max_display, shap_values.shape[1])
height = 1.5 + 0.32 * n_show
fig, (ax_swarm, ax_bar) = plt.subplots(1, 2, figsize=(14, height), gridspec_kw={"width_ratios": [1.4, 1]})
shap.plots.beeswarm(explanation, max_display=n_show, ax=ax_swarm, show=False, plot_size=None)
ax_swarm.set_xlabel("SHAP value (years of predicted age)")
ax_swarm.set_title("Per sample (colour: feature value)", fontsize=10)
shap.plots.bar(explanation, max_display=n_show, ax=ax_bar, show=False)
ax_bar.set_xlabel("mean |SHAP value| (years)")
ax_bar.set_title("Mean absolute contribution", fontsize=10)
fig.suptitle(f"SHAP values, {model_name} ({sample_label}, n = {len(explained)}; {method})", fontsize=11)
fig.tight_layout()
Path(snakemake.output.summary).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(snakemake.output.summary)
plt.close(fig)


# --- Dependence plots: SHAP value vs feature value for the top features -----------------------
top = [c for c in importance["feature"] if c != "Sex"][:n_dependence]
n_cols = min(3, max(len(top), 1))
n_rows = int(np.ceil(max(len(top), 1) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.3 * n_cols, 3.6 * n_rows), squeeze=False)
for ax, feature in zip(axes.flat, top):
    color = np.where(feature_values.get("Sex", pd.Series(0, index=explained.index)) == 1, "#2a78d6", "#eb6834")
    ax.scatter(feature_values[feature], shap_values[feature], s=10, alpha=0.7, c=color, edgecolors="none")
    ax.axhline(0, color="grey", linewidth=0.6)
    ax.set_title(feature.replace("hsa-", ""), fontsize=10)
    ax.set_xlabel("feature value (model input scale)", fontsize=8)
    ax.set_ylabel("SHAP value (years)", fontsize=8)
for ax in axes.flat[len(top):]:
    ax.set_visible(False)
if "Sex" in feature_values:
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=l)
               for c, l in (("#2a78d6", "male"), ("#eb6834", "female"))]
    fig.legend(handles=handles, loc="upper right", fontsize=8, frameon=False)
fig.suptitle(f"SHAP dependence, top {len(top)} miRNAs, {model_name} ({sample_label})", fontsize=11)
fig.tight_layout()
fig.savefig(snakemake.output.dependence)
plt.close(fig)
