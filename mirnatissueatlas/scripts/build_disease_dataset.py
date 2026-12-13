import pandas as pd
import scanpy as sc

from zscore import add_obs_columns, apply_zscore, compute_train_stats

# Disease samples from the projects used to train the age models, processed exactly like the
# healthy test set so the trained models can be applied to them:
#   1. blood samples from the configured projects, age range and disease conditions
#      (an empty condition list keeps every non-healthy condition)
#   2. the miRNAs kept by the RPMM filter on the healthy training set, log2(1 + RPMM)
#   3. per-project z-score with the healthy training set's statistics
#      (model_preprocessing_train_stats.py), for the age-correlated and for all miRNAs

blood_all = snakemake.input.blood_h5ad_all_diseases
healthy_train = snakemake.input.rpmm_filtered_train
eligible_mirnas_path = snakemake.input.threshold_miRNAs

disease_h5ad = snakemake.output.disease_h5ad
disease_counts = snakemake.output.disease_counts
model_input = snakemake.output.model_input
model_input_all = snakemake.output.model_input_all

projects = snakemake.params.projects
conditions = snakemake.params.conditions
min_age = snakemake.params.min_age
max_age = snakemake.params.max_age

cols_to_add = ["Age", "Project", "Sex"]

adata = sc.read_h5ad(blood_all)
train = sc.read_h5ad(healthy_train)

obs = adata.obs
# An empty project list means all projects, as in filter_age.py
keep = obs["Disease_Condition"].astype(str) != "Healthy"
if conditions:
    missing = set(conditions) - set(obs["Disease_Condition"].astype(str))
    if missing:
        raise ValueError(f"Disease conditions not found in the data: {sorted(missing)}")
    keep &= obs["Disease_Condition"].astype(str).isin(conditions)
if projects:
    keep &= obs["Project"].astype(str).isin(projects)
keep &= (obs["Age"] >= min_age) & (obs["Age"] <= max_age)

# Only projects in the healthy training set: the disease samples are z-scored with their own
# project's training statistics (projects dropped by min_project_size have none)
outside = keep & ~obs["Project"].astype(str).isin(train.obs["Project"].astype(str).unique())
if outside.any():
    print(f"Dropped disease samples from projects not in the healthy training set: "
          f"{obs.loc[outside, 'Project'].astype(str).value_counts().to_dict()}")
keep &= ~outside

disease = adata[keep, train.var_names].copy()
disease.obs = disease.obs.copy()
for col in disease.obs.select_dtypes("category"):
    disease.obs[col] = disease.obs[col].cat.remove_unused_categories()
sc.pp.log1p(disease, base=2)
disease.write_h5ad(disease_h5ad)

counts = (disease.obs.groupby(["Project", "Disease_Condition"], observed=True)
          .agg(n=("Age", "size"), age_mean=("Age", "mean"), age_min=("Age", "min"),
               age_max=("Age", "max"), n_female=("Sex", lambda s: (s == "f").sum())))
counts.to_csv(disease_counts, sep="\t")
print(counts)

train_df = add_obs_columns(train, cols_to_add)
disease_df = add_obs_columns(disease, cols_to_add)
mirna_cols = [col for col in train_df.columns if col not in cols_to_add]
eligible = pd.read_csv(eligible_mirnas_path)["miRNA"].to_list()

scaled = apply_zscore(disease_df, mirna_cols, compute_train_stats(train_df, mirna_cols))
scaled = scaled.join(disease.obs["Disease_Condition"].astype(str))

extra = ["Age", "Sex", "Disease_Condition"]
scaled[eligible + extra].to_csv(model_input, sep="\t", index_label="Sample")
scaled[mirna_cols + extra].to_csv(model_input_all, sep="\t", index_label="Sample")
