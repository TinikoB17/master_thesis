import pandas as pd
import scanpy as sc

# Healthy samples of other tissues (config external_tissues) as external test sets for the
# blood age models:
#   1. samples of the configured tissues, biotypes, conditions and age range
#   2. the miRNAs of the blood model input (prevalence filter on healthy blood), log2(1 + RPMM)
#   3. z-score per cohort (Project x Tissue x Biotype) with the cohort's OWN mean and SD.
#      None of these projects is in the blood training set, so the blood statistics would only
#      measure the expression difference between the tissues, not differences between samples.
#      Cohorts smaller than min_cohort_size are dropped.

cleaned = snakemake.input.cleaned_data
blood_train = snakemake.input.rpmm_filtered_train
eligible_path = snakemake.input.threshold_miRNAs

out_h5ad = snakemake.output.h5ad
out_counts = snakemake.output.counts
out_scaled = snakemake.output.model_input
out_all = snakemake.output.model_input_all

cfg = {key: snakemake.params[key] for key in
       ["tissues", "biotypes", "conditions", "min_cohort_size", "min_age", "max_age"]}
min_age_model = snakemake.params.model_min_age
max_age_model = snakemake.params.model_max_age

adata = sc.read_h5ad(cleaned)
train = sc.read_h5ad(blood_train, backed="r")
mirnas = list(train.var_names)

obs = adata.obs
keep = (obs["Tissue"].astype(str).isin(cfg["tissues"])
        & obs["Biotype"].astype(str).isin(cfg["biotypes"])
        & obs["Disease_Condition"].astype(str).isin(cfg["conditions"])
        & (obs["Age"] >= cfg["min_age"]) & (obs["Age"] <= cfg["max_age"]))

data = adata[keep, mirnas].copy()
data.obs = data.obs.copy()
data.obs["Cohort"] = (data.obs["Tissue"].astype(str) + " | " + data.obs["Biotype"].astype(str)
                      + " | " + data.obs["Project"].astype(str))

sizes = data.obs["Cohort"].value_counts()
small = sizes[sizes < cfg["min_cohort_size"]]
if len(small):
    print(f"Dropped cohorts with fewer than {cfg['min_cohort_size']} samples: {small.to_dict()}")
data = data[data.obs["Cohort"].isin(sizes[sizes >= cfg["min_cohort_size"]].index)].copy()
if data.n_obs == 0:
    raise ValueError("No external samples left; check config external_tissues")

sc.pp.log1p(data, base=2)
data.obs["in_model_age_range"] = (data.obs["Age"] >= min_age_model) & (data.obs["Age"] <= max_age_model)
data.write_h5ad(out_h5ad)

counts = (data.obs.groupby(["Tissue", "Biotype", "Project"], observed=True)
          .agg(n=("Age", "size"), n_in_model_age_range=("in_model_age_range", "sum"),
               age_mean=("Age", "mean"), age_min=("Age", "min"), age_max=("Age", "max"),
               n_female=("Sex", lambda s: (s == "f").sum())))
counts.to_csv(out_counts, sep="\t")
print(counts)

# z-score each cohort with its own statistics; miRNAs constant in a cohort become 0
expr = data.to_df()
grouped = expr.groupby(data.obs["Cohort"])
means = grouped.transform("mean")
stds = grouped.transform(lambda col: col.std(ddof=1)).replace(0, 1.0)
scaled = ((expr - means) / stds).fillna(0)

meta = data.obs[["Age", "Sex", "Tissue", "Biotype", "Project", "Cohort", "in_model_age_range"]].astype(
    {"Sex": str, "Tissue": str, "Biotype": str, "Project": str})
eligible = pd.read_csv(eligible_path)["miRNA"].to_list()

scaled[eligible].join(meta).to_csv(out_scaled, sep="\t", index_label="Sample")
scaled[mirnas].join(meta).to_csv(out_all, sep="\t", index_label="Sample")
