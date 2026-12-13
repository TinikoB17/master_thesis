import scanpy as sc
from visualize_input_data import compute_umap, plot_highlight_blood, plot_umap

# UMAPs of all cleaned samples and of all whole-blood samples (every condition). The embedding is
# computed once per dataset; all figures share the same canvas size (see plot_umap).
cleaned_h5ad = snakemake.input.cleaned_data
blood_h5ad = snakemake.input.blood_h5ad_all_diseases
out = "figures/umap_{}.svg"

all_samples = sc.read_h5ad(cleaned_h5ad)
sdai = all_samples[all_samples.obs["Disease_Condition"].str.contains("SDAI")].copy()
blood = sc.read_h5ad(blood_h5ad)

LABELS = {"Tissue": "tissue", "Project": "project", "Sequencing_Method": "sequencing method", "Age": "age"}


def title(dataset, adata, color_by):
    return f"{dataset} (n = {adata.n_obs:,}), colored by {LABELS[color_by]}"


compute_umap(all_samples)
for color_by in LABELS:
    plot_umap(all_samples, color_by, out.format(f"all_{color_by}"),
              title=title("All atlas samples", all_samples, color_by))
plot_highlight_blood(all_samples, out.format("highlight_blood"),
                     title=f"All atlas samples (n = {all_samples.n_obs:,}), whole blood highlighted")

compute_umap(blood)
for color_by in LABELS:
    plot_umap(blood, color_by, out.format(f"blood_{color_by}"),
              title=title("Whole-blood samples", blood, color_by))

compute_umap(sdai)
plot_umap(sdai, "Disease_Condition", out.format("sdai"),
          title=f"SDAI samples (n = {sdai.n_obs:,}), colored by SDAI class")
