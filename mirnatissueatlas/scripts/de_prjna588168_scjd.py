"""Differential expression of blood miRNAs in PRJNA588168: sCJD vs. healthy controls.

Standalone (not part of the Snakemake pipeline). Run from mirnatissueatlas/:
    python scripts/de_prjna588168_scjd.py

Steps:
  1. PRJNA588168 samples (sCJD and Healthy) from the cleaned blood h5ad (RPMM), all ages.
  2. Prevalence filter within this project, as in rpmm_thresholds.py: keep miRNAs with
     RPMM > 1 in at least 20% of the samples; then log2(1 + RPMM).
  3. Per miRNA, OLS: expression ~ sCJD + Age + Sex. The sCJD coefficient is the log2 fold
     change (sCJD vs. healthy) adjusted for age and sex, tested with a t-test.
  4. Benjamini-Hochberg FDR across the tested miRNAs (significant: FDR < alpha); Bonferroni
     p-values are given too. A Mann-Whitney U test (unadjusted for covariates) is reported
     as a non-parametric check.

Composition: hsa-miR-486-5p takes ~87% (Healthy) vs. ~93% (sCJD) of the RPMM in this
project, so every other miRNA looks lower in sCJD. --renormalize-without hsa-miR-486-5p drops
the listed miRNAs and rescales the rest to 1e6 per sample before step 2.
"""
import argparse
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--h5ad", default="test_output/all_human_miRNA_rpmm_harmonized_cleaned_blood.h5ad")
parser.add_argument("--project", default="PRJNA588168")
parser.add_argument("--case", default="sCJD")
parser.add_argument("--control", default="Healthy")
parser.add_argument("--min-rpmm", type=float, default=1.0)
parser.add_argument("--min-fraction", type=float, default=0.2)
parser.add_argument("--alpha", type=float, default=0.05)
parser.add_argument("--renormalize-without", nargs="*", default=[],
                    help="miRNAs to drop before rescaling the rest to 1e6 RPMM per sample")
parser.add_argument("--out-table", default="test_output/de_PRJNA588168_sCJD_vs_healthy.tsv")
parser.add_argument("--out-volcano", default="figures/de_PRJNA588168_sCJD_vs_healthy_volcano.svg")
args = parser.parse_args()

# --- Samples --------------------------------------------------------------------------------
adata = ad.read_h5ad(args.h5ad)
obs = adata.obs
keep = (obs["Project"].astype(str) == args.project) & \
       obs["Disease_Condition"].astype(str).isin([args.case, args.control])
adata = adata[keep].copy()
obs = adata.obs.copy()
group = obs["Disease_Condition"].astype(str)
is_case = (group == args.case).astype(float)
age = obs["Age"].astype(float)
sex = obs["Sex"].astype(str)

print(f"{args.project}: {int(is_case.sum())} {args.case}, {int((1 - is_case).sum())} {args.control}")
summary = pd.DataFrame({"group": group, "Age": age, "male": sex == "m"}).groupby("group").agg(
    n=("Age", "size"), age_mean=("Age", "mean"), age_sd=("Age", "std"),
    age_min=("Age", "min"), age_max=("Age", "max"), fraction_male=("male", "mean"))
print(summary.round(2).to_string())
print(f"Age difference (Mann-Whitney): p = "
      f"{stats.mannwhitneyu(age[group == args.case], age[group == args.control]).pvalue:.2e}; "
      f"sex (Fisher): p = {stats.fisher_exact(pd.crosstab(group, sex).to_numpy())[1]:.2e}")

# --- Prevalence filter, log2 -----------------------------------------------------------------
rpmm = adata.to_df()
if args.renormalize_without:
    missing = [m for m in args.renormalize_without if m not in rpmm.columns]
    if missing:
        raise ValueError(f"Not in {args.h5ad}: {missing}")
    rpmm = rpmm.drop(columns=args.renormalize_without)
    rpmm = rpmm.div(rpmm.sum(axis=1), axis=0) * 1e6
    print(f"Dropped {args.renormalize_without}, rescaled the remaining miRNAs to 1e6 per sample")
prevalent = (rpmm > args.min_rpmm).mean() >= args.min_fraction
rpmm = rpmm.loc[:, prevalent]
expression = np.log2(1 + rpmm)
n_mirnas = expression.shape[1]
print(f"{n_mirnas} of {adata.n_vars} miRNAs pass the prevalence filter "
      f"(RPMM > {args.min_rpmm} in >= {args.min_fraction:.0%} of samples)")

# --- OLS for all miRNAs at once (same design for every miRNA) -------------------------------
design = pd.DataFrame({"intercept": 1.0, "case": is_case, "age": age,
                       "sex_m": (sex == "m").astype(float)}, index=obs.index)
X = design.to_numpy()
Y = expression.to_numpy(dtype=float)
n, p = X.shape
XtX_inv = np.linalg.inv(X.T @ X)
beta = XtX_inv @ X.T @ Y
residuals = Y - X @ beta
df_resid = n - p
sigma2 = (residuals ** 2).sum(axis=0) / df_resid
case_idx = design.columns.get_loc("case")
log2fc = beta[case_idx]
se = np.sqrt(sigma2 * XtX_inv[case_idx, case_idx])
with np.errstate(divide="ignore", invalid="ignore"):
    t_stat = log2fc / se
pval = 2 * stats.t.sf(np.abs(t_stat), df_resid)
pval = np.nan_to_num(pval, nan=1.0)

case_mask = (group == args.case).to_numpy()
mw_p = np.array([stats.mannwhitneyu(Y[case_mask, j], Y[~case_mask, j]).pvalue for j in range(n_mirnas)])

table = pd.DataFrame({
    "miRNA": expression.columns,
    "log2FC_adjusted": log2fc,
    "se": se,
    "t": t_stat,
    "pval": pval,
    "fdr_bh": multipletests(pval, method="fdr_bh")[1],
    "p_bonferroni": np.minimum(pval * n_mirnas, 1.0),
    f"mean_log2_{args.case}": Y[case_mask].mean(axis=0),
    f"mean_log2_{args.control}": Y[~case_mask].mean(axis=0),
    "log2FC_unadjusted": Y[case_mask].mean(axis=0) - Y[~case_mask].mean(axis=0),
    "mannwhitney_p": mw_p,
    "mannwhitney_fdr_bh": multipletests(mw_p, method="fdr_bh")[1],
})
table["significant"] = table["fdr_bh"] < args.alpha
table["direction"] = np.where(~table["significant"], "",
                              np.where(table["log2FC_adjusted"] > 0, "up", "down"))
table = table.sort_values("pval").reset_index(drop=True)
Path(args.out_table).parent.mkdir(parents=True, exist_ok=True)
table.to_csv(args.out_table, sep="\t", index=False)

sig = table[table["significant"]]
print(f"{len(sig)} miRNAs differentially expressed at FDR < {args.alpha} "
      f"({(sig['direction'] == 'up').sum()} up, {(sig['direction'] == 'down').sum()} down in {args.case}); "
      f"{(table['p_bonferroni'] < args.alpha).sum()} at Bonferroni < {args.alpha}; "
      f"{(table['mannwhitney_fdr_bh'] < args.alpha).sum()} by Mann-Whitney FDR < {args.alpha}")
print(table.head(25)[["miRNA", "log2FC_adjusted", "pval", "fdr_bh", "p_bonferroni", "mannwhitney_fdr_bh"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print(f"Table: {args.out_table}")

# --- Volcano plot ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5.5))
colors = {"up": "#c0392b", "down": "#2e6da4", "": "lightgray"}
labels = {"up": f"higher in {args.case}", "down": f"lower in {args.case}", "": "not significant"}
for key in ["", "down", "up"]:
    d = table[table["direction"] == key]
    ax.scatter(d["log2FC_adjusted"], -np.log10(d["pval"]), s=12, alpha=0.75, color=colors[key],
               edgecolors="none", label=f"{labels[key]} ({len(d)})")
for _, row in sig.head(15).iterrows():
    ax.annotate(row["miRNA"].replace("hsa-", ""), (row["log2FC_adjusted"], -np.log10(row["pval"])),
                fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.axvline(0, color="grey", linewidth=0.6)
ax.set_xlabel(f"log2 fold change, {args.case} vs. {args.control} (adjusted for age, sex)")
ax.set_ylabel("-log10 p-value")
ax.set_title(f"{args.project}: {args.case} (n = {int(case_mask.sum())}) vs. "
             f"{args.control} (n = {int((~case_mask).sum())})\n"
             f"{len(sig)} of {n_mirnas} miRNAs at FDR < {args.alpha}")
ax.legend(fontsize=8, loc="upper left", frameon=False)
fig.tight_layout()
Path(args.out_volcano).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out_volcano)
plt.close(fig)
print(f"Volcano: {args.out_volcano}")
