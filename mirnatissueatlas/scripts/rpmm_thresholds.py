import scanpy as sc
import visualize_input_data

# Prevalence filter on all healthy blood samples (before the train/test split): keeps the
# miRNAs with RPMM > 1 in at least 20% of the samples, then log2(1 + RPMM).

age_filtered = snakemake.input.age_filtered
saveas = snakemake.output.prevalence
rpmm_filtered = snakemake.output.rpmm_filtered

adata = sc.read_h5ad(age_filtered)
rpmm_filtered_mirnas = visualize_input_data.plot_count_of_miRNAs_at_threshold(adata, saveas)
filtered = adata[:, rpmm_filtered_mirnas].copy()
sc.pp.log1p(filtered, base=2)
print(f"{len(rpmm_filtered_mirnas)} of {adata.n_vars} miRNAs pass the prevalence filter "
      f"({adata.n_obs} samples)")
filtered.write_h5ad(rpmm_filtered)
