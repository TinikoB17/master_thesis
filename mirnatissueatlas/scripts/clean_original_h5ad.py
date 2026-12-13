import re

import pandas as pd
import scanpy as sc
from preprocess_disease_condition import alter_disease_condition

annotated_miRNA_path = snakemake.input.original_h5ad
metadata_path = snakemake.input.metadata
high_confidence_mirnas = snakemake.input.high_confidence_mirnas

output_cleaned = snakemake.output.cleaned_data
print(metadata_path)

annotated_miRNA = sc.read_h5ad(annotated_miRNA_path)


with open(high_confidence_mirnas) as f:
    mirnas = {line.strip() for line in f if line.strip()}
print(f"High-confidence mature miRNA names: {len(mirnas)}")

# The high-confidence list (scraped from miRBase) always carries an arm suffix
# (e.g. hsa-miR-451a-5p), while the atlas names single-arm miRNAs without one
# (hsa-miR-451a). Also accept a suffix-free atlas name if the list has it with -5p/-3p.
ARM_SUFFIX = re.compile(r"-[35]p$")
mirnas_without_arm = {ARM_SUFFIX.sub("", m) for m in mirnas}


def is_high_confidence(name):
    return name in mirnas or (not ARM_SUFFIX.search(name) and name in mirnas_without_arm)


valid_mirnas = [m for m in annotated_miRNA.var_names if is_high_confidence(m)]
n_exact = sum(m in mirnas for m in valid_mirnas)
print(f"Matched {len(valid_mirnas)} miRNAs ({n_exact} exact, {len(valid_mirnas) - n_exact} without arm suffix)")
annotated_miRNA = annotated_miRNA[:, valid_mirnas].copy()
print(f"Number of miRNAs retained after high-confidence filtering: {annotated_miRNA.n_vars}")
metadata = pd.read_csv(metadata_path, sep='\t').set_index("Sample").drop(columns=["Unnamed: 0"])

#Find the common columns betweeen the metadata and annotated_miRNA.obs
common_ind = annotated_miRNA.obs.index.intersection(metadata.index)

#Columns that need to be added from metadata, even though the annotated data object already includes "Project"
new_columns = ["Age", "Disease_Condition", "Project", "Sequencing_Method"]

annotated_miRNA = annotated_miRNA[common_ind]
annotated_miRNA.obs = annotated_miRNA.obs.drop(columns=["Project"])

annotated_miRNA.obs = annotated_miRNA.obs.join(metadata[new_columns])
annotated_miRNA = annotated_miRNA[~annotated_miRNA.obs.isna().any(axis=1)].copy()

annotated_miRNA = alter_disease_condition(annotated_miRNA)

annotated_miRNA = annotated_miRNA[annotated_miRNA.obs["Sex"] != "u"]
annotated_miRNA.write_h5ad(output_cleaned)

