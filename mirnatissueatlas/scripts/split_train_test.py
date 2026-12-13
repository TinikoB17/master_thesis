import pandas as pd
import scanpy as sc
from sklearn.model_selection import train_test_split


# Splits the prevalence-filtered, log2-transformed healthy blood samples (rpmm_thresholds.py)
# into training and test set, stratified by project and age half.
h5ad_to_process = snakemake.input.rpmm_filtered
train = snakemake.output.rpmm_filtered_train
test = snakemake.output.rpmm_filtered_test

to_process = sc.read_h5ad(h5ad_to_process)
print(to_process.obs)

#filtering out projects with 2 or less occurences for stratified sampling

to_process.obs["age_bin"] = pd.cut(to_process.obs["Age"], bins=2)
to_process.obs["strata"] = (to_process.obs["Project"].astype(str) + "_" + to_process.obs["age_bin"].astype(str)) 

train_id, test_id = train_test_split(to_process.obs_names.to_numpy(),
                                     test_size=0.1,
                                     random_state=42,
                                     stratify=to_process.obs["strata"])

adata_train = to_process[train_id].copy()
adata_test = to_process[test_id].copy()
print(adata_train.obs["Age"].min())
print(adata_test.obs)

adata_train.obs.drop(columns=["age_bin", "strata"], inplace=True)
adata_test.obs.drop(columns=["age_bin", "strata"], inplace=True)


adata_train.write_h5ad(train)
adata_test.write_h5ad(test)
