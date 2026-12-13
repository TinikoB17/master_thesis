#!/usr/bin/env python
"""Find blood-specific human miRNAs in the miRNATissueAtlas 2025.

Usage
-----
    python blood_specific_mirnas.py --inspect   # step 1 only: describe the inputs, no analysis
    python blood_specific_mirnas.py             # full analysis (steps 2-7)

Definitions (match how the published "Atlas_2025_tissue_TSI" was built):
  * samples: Biotype == "tissue" (35,620 samples; EV and cell lines dropped)
  * groups:  Organ_system, except that the "blood" group is restricted to the
             samples listed in BLOOD_DEF (default: Tissue == "blood", i.e. whole blood).
             The other Organ_system == "blood" tissues (plasma, serum, PBMC, ...) are
             handled according to OTHER_BLOOD_MODE.
  * values:  .X of the h5ad, which is RPMM (the only matrix in the file).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# ============================== PARAMETERS ==============================
BASE = Path(__file__).resolve().parents[1]
H5AD = BASE / "original_input" / "all_human_miRNA_rpmm_harmonized_meta_data.h5ad"
TSI_CSV = BASE / "original_input" / "tsi_summary_display.csv"
OUTDIR = BASE / "blood_specificity"

SPECIES = "hsa"
BIOTYPES = ["tissue"]            # TSI 2025 tissue was computed on tissue samples only
GROUP_COL = "Organ_system"       # organ-level grouping used by the TSI
BLOOD_GROUP = "blood"            # name of the blood group
BLOOD_DEF = {"Organ_system": ["blood"], "Tissue": ["blood"]}  # samples forming the blood group
# What to do with Organ_system == blood samples NOT in BLOOD_DEF (plasma, serum, PBMC, ...):
#   "exclude"  -> drop them from the comparison (default)
#   "separate" -> keep each as its own group, e.g. "blood:plasma"
#   "merge"    -> put them in the blood group (= the published TSI grouping)
OTHER_BLOOD_MODE = "exclude"
MIN_GROUP_SAMPLES = 1            # drop organ groups with fewer samples (1 = keep all, like the TSI)

PSEUDOCOUNT = 1.0                # RPMM added to both means before the fold change
DETECT_THRESHOLD = 1.0           # "detected" means RPMM >= this value

STRICT = dict(tsi=0.8, fc=4.0, detect=0.5)
LOOSE = dict(tsi=0.6, fc=2.0, detect=0.5)

TSI_COL = "Atlas_2025_tissue_TSI"
EXPR_COUNT_COL = "Atlas_2025_tissue_expressed_samples_count"

KNOWN_HEMATOPOIETIC = [
    "hsa-miR-144-3p", "hsa-miR-451a", "hsa-miR-142-3p", "hsa-miR-142-5p",
    "hsa-miR-150-5p", "hsa-miR-223-3p", "hsa-miR-486-5p", "hsa-miR-16-5p",
]

N_BOXPLOT = 10
CHUNK = 4000                     # rows read per chunk from the backed h5ad
# Sequential single-hue ramp (light -> dark blue) for the heatmap.
SEQ_RAMP = ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BLOOD_COLOR, OTHER_COLOR = "#2370cd", "#b4b4b4"
# ========================================================================

BLOOD_PATTERN = re.compile(
    r"blood|pbmc|eryth|leuk|plasma|serum|marrow|platelet|lymph|mono|neutro|baso|"
    r"macroph|dendrit|natural_killer|cd\d+|immune|spleen",
    re.I,
)


def load_tsi() -> pd.DataFrame:
    tsi = pd.read_csv(TSI_CSV, low_memory=False)
    return tsi


# ------------------------------------------------------------------ step 1
def inspect() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    a = ad.read_h5ad(H5AD, backed="r")
    print(f"== {H5AD.name}\nshape (obs x var): {a.shape}")
    looks_mirna = pd.Index(a.var_names).str.match(r"^[a-z]{3}-(miR|let|lin)").mean()
    looks_mirna_obs = pd.Index(a.obs_names).str.match(r"^[a-z]{3}-(miR|let|lin)").mean()
    print(f"fraction of var_names that look like miRNAs: {looks_mirna:.2f}; obs_names: {looks_mirna_obs:.2f}")
    print("-> miRNAs are in", "var" if looks_mirna > looks_mirna_obs else "obs")
    print("obs columns:", list(a.obs.columns))
    print("var columns:", list(a.var.columns))
    print("layers:", list(a.layers.keys()) if a.layers is not None else [], "(.X is the only matrix)")
    for col in ["Species", "Biotype", "Organ_system", "Project", "Sex"]:
        if col in a.obs:
            print(f"\n-- {col}:\n{a.obs[col].value_counts().to_string()}")
    print(f"\n-- Tissue ({a.obs['Tissue'].nunique()} values):")
    print(sorted(a.obs["Tissue"].astype(str).unique()))

    x = a.X[:500]
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    print(f"\n.X check (first 500 rows): min={x.min():.3g} max={x.max():.3g} "
          f"row sums {np.percentile(x.sum(1), [5, 50, 95]).round(0)} -> RPMM (sums < 1e6: miRNA subset)")

    o = a.obs
    t = o.groupby(["Organ_system", "Tissue", "Biotype"], observed=True).size().reset_index(name="n")
    hit = t["Organ_system"].astype(str).str.contains(BLOOD_PATTERN) | t["Tissue"].astype(str).str.contains(BLOOD_PATTERN)
    print("\n-- blood-related labels:\n", t[hit].to_string(index=False))

    tsi = load_tsi()
    print(f"\n== {TSI_CSV.name}: {tsi.shape}\ncolumns: {list(tsi.columns)}\n{tsi.head().to_string()}")
    print("\nspecies x type:\n", pd.crosstab(tsi["type"], tsi["species"]).to_string())
    print(f"max {EXPR_COUNT_COL}: {tsi[EXPR_COUNT_COL].max()} vs tissue samples: {(o.Biotype == 'tissue').sum()}")


# ------------------------------------------------------------------ helpers
def assign_groups(obs: pd.DataFrame) -> pd.Series:
    """Return the organ group label per sample (NaN = excluded)."""
    grp = obs[GROUP_COL].astype(str).copy()
    is_blood = pd.Series(True, index=obs.index)
    for col, vals in BLOOD_DEF.items():
        is_blood &= obs[col].astype(str).isin(vals)
    other_blood = (grp == BLOOD_GROUP) & ~is_blood
    if OTHER_BLOOD_MODE == "exclude":
        grp[other_blood] = np.nan
    elif OTHER_BLOOD_MODE == "separate":
        grp[other_blood] = BLOOD_GROUP + ":" + obs.loc[other_blood, "Tissue"].astype(str)
    elif OTHER_BLOOD_MODE != "merge":
        raise ValueError(OTHER_BLOOD_MODE)
    grp[is_blood] = BLOOD_GROUP
    return grp


def read_rows(a: ad.AnnData, rows: np.ndarray) -> np.ndarray:
    """Read the selected (sorted) rows of a backed .X in chunks, as float32."""
    out = np.empty((len(rows), a.n_vars), dtype=np.float32)
    pos = 0
    for start in range(0, a.n_obs, CHUNK):
        sel = rows[(rows >= start) & (rows < start + CHUNK)]
        if len(sel) == 0:
            continue
        block = a.X[start:start + CHUNK]
        block = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
        out[pos:pos + len(sel)] = block[sel - start]
        pos += len(sel)
    return out


def tsi_from_means(means: pd.DataFrame) -> pd.Series:
    """Tissue specificity index (Ludwig et al. 2016) from an organs x miRNAs mean table."""
    m = means.to_numpy()
    mx = m.max(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (1 - m / mx).sum(0) / (m.shape[0] - 1)
    return pd.Series(np.where(mx > 0, t, np.nan), index=means.columns)


def why_not(row: pd.Series, th: dict) -> str:
    r = []
    if row["top_organ"] != BLOOD_GROUP:
        r.append(f"top organ is {row['top_organ']} (blood rank {int(row['blood_rank'])})")
    if not row["tsi_2025"] >= th["tsi"]:
        r.append(f"TSI {row['tsi_2025']:.2f} < {th['tsi']}")
    if not row["fc_top_vs_second"] >= th["fc"]:
        r.append(f"FC {row['fc_top_vs_second']:.2f} < {th['fc']}")
    if not row["blood_detect_frac"] >= th["detect"]:
        r.append(f"detected in {row['blood_detect_frac']:.0%} of blood < {th['detect']:.0%}")
    return "; ".join(r) or "PASS"


# ------------------------------------------------------------------ steps 2-7
def analyse() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    a = ad.read_h5ad(H5AD, backed="r")
    obs = a.obs
    mirna_mask = pd.Index(a.var_names).str.startswith(SPECIES + "-")
    keep = (obs["Species"].astype(str) == SPECIES) & obs["Biotype"].astype(str).isin(BIOTYPES)
    groups_all = assign_groups(obs)
    keep &= groups_all.notna()
    sizes = groups_all[keep].value_counts()
    small = sizes[sizes < MIN_GROUP_SAMPLES].index
    keep &= ~groups_all.isin(small)
    rows = np.flatnonzero(keep.to_numpy())
    groups = groups_all.iloc[rows].to_numpy()
    print(f"[step 2] species={SPECIES}, biotypes={BIOTYPES}, OTHER_BLOOD_MODE={OTHER_BLOOD_MODE}: "
          f"{len(rows)} samples, {mirna_mask.sum()} miRNAs, {len(set(groups))} organ groups "
          f"({(groups == BLOOD_GROUP).sum()} blood samples); dropped groups < {MIN_GROUP_SAMPLES}: {list(small)}")

    X = read_rows(a, rows)[:, mirna_mask]
    mirnas = pd.Index(a.var_names)[mirna_mask]
    df = pd.DataFrame(X, columns=mirnas)
    df["_g"] = groups

    # ---- step 3: per-organ mean / median, top two organs, FC, detection in blood
    g = df.groupby("_g", observed=True)
    means = g.mean()
    medians = g.median()
    n_per_group = g.size()
    blood = df.loc[df["_g"] == BLOOD_GROUP, mirnas].to_numpy()
    detect = pd.Series((blood >= DETECT_THRESHOLD).mean(0), index=mirnas)

    m = means.to_numpy()
    order = np.argsort(-m, axis=0, kind="stable")
    organs = means.index.to_numpy()
    top, second = organs[order[0]], organs[order[1]]
    top_mean = m[order[0], np.arange(m.shape[1])]
    second_mean = m[order[1], np.arange(m.shape[1])]
    blood_rank = pd.Series((means.rank(ascending=False, method="min").loc[BLOOD_GROUP]).astype(int), index=mirnas)
    other = means.drop(index=BLOOD_GROUP)

    summary = pd.DataFrame({
        "mirna": mirnas,
        "top_organ": top,
        "top_mean_rpmm": top_mean,
        "second_organ": second,
        "second_mean_rpmm": second_mean,
        "fc_top_vs_second": (top_mean + PSEUDOCOUNT) / (second_mean + PSEUDOCOUNT),
        "blood_mean_rpmm": means.loc[BLOOD_GROUP].to_numpy(),
        "blood_median_rpmm": medians.loc[BLOOD_GROUP].to_numpy(),
        "blood_rank": blood_rank.to_numpy(),
        "best_nonblood_organ": other.idxmax().to_numpy(),
        "fc_blood_vs_best_nonblood": ((means.loc[BLOOD_GROUP] + PSEUDOCOUNT) / (other.max() + PSEUDOCOUNT)).to_numpy(),
        "blood_detect_frac": detect.to_numpy(),
        "tsi_recomputed": tsi_from_means(means).to_numpy(),
    })
    summary.loc[top_mean == 0, ["top_organ", "second_organ"]] = np.nan  # never expressed

    # Check that we reproduce the published TSI with its own grouping (all blood tissues merged).
    pub_groups = np.where(pd.Series(groups).str.startswith(BLOOD_GROUP), BLOOD_GROUP, groups)
    if OTHER_BLOOD_MODE != "exclude" and MIN_GROUP_SAMPLES <= 1:
        tsi_pub_grouping = tsi_from_means(df[mirnas].groupby(pub_groups).mean())
        summary["tsi_recomputed_published_grouping"] = tsi_pub_grouping.to_numpy()

    # ---- step 4: merge the published TSI
    tsi = load_tsi()
    tsi = tsi[(tsi["species"] == SPECIES) & (tsi["type"] == "mirna")]
    tsi = tsi[["acc", TSI_COL, EXPR_COUNT_COL]].rename(
        columns={"acc": "mirna", TSI_COL: "tsi_2025", EXPR_COUNT_COL: "expressed_samples_2025"})
    if tsi["mirna"].duplicated().any():
        print(f"[step 4] WARNING: {tsi['mirna'].duplicated().sum()} duplicated accessions in the TSI CSV; keeping first")
        tsi = tsi.drop_duplicates("mirna")
    summary = summary.merge(tsi, on="mirna", how="left", indicator=True)
    unmatched = summary.loc[summary["_merge"] == "left_only", "mirna"]
    csv_only = set(tsi["mirna"]) - set(summary["mirna"])
    print(f"[step 4] {len(unmatched)} / {len(summary)} miRNAs from the h5ad have no row in the TSI CSV"
          + (f": {list(unmatched[:20])}" if len(unmatched) else ""))
    print(f"         {len(csv_only)} hsa miRNAs in the CSV are not in the h5ad; "
          f"{summary['tsi_2025'].isna().sum()} matched miRNAs have TSI = NaN")
    summary = summary.drop(columns="_merge")
    for c in [c for c in summary.columns if c.startswith("tsi_recomputed")]:
        ok = summary[["tsi_2025", c]].dropna()
        print(f"         published TSI vs {c}: Spearman={ok.corr(method='spearman').iloc[0, 1]:.3f}, "
              f"median |diff|={(ok.iloc[:, 0] - ok.iloc[:, 1]).abs().median():.3f} (n={len(ok)})")

    # ---- step 5: call hits
    def passes(th: dict) -> pd.Series:
        return ((summary["top_organ"] == BLOOD_GROUP)
                & (summary["tsi_2025"] >= th["tsi"])
                & (summary["fc_top_vs_second"] >= th["fc"])
                & (summary["blood_detect_frac"] >= th["detect"]))

    summary["strict"] = passes(STRICT)
    summary["candidate"] = passes(LOOSE)
    summary["fails_strict"] = summary.apply(why_not, axis=1, th=STRICT)
    summary = summary.sort_values(["strict", "candidate", "tsi_2025"], ascending=False)

    # wide per-organ mean / median columns
    wide = pd.concat([means.T.add_prefix("mean_"), medians.T.add_prefix("median_")], axis=1)
    full = summary.merge(wide, left_on="mirna", right_index=True)
    full.to_csv(OUTDIR / "all_mirnas_organ_summary.csv", index=False)
    strict = summary[summary["strict"]]
    loose = summary[summary["candidate"]]
    strict.to_csv(OUTDIR / "blood_specific_mirnas.csv", index=False)
    loose.to_csv(OUTDIR / "blood_candidates.csv", index=False)
    n_per_group.rename("n_samples").to_csv(OUTDIR / "organ_group_sizes.csv")

    # ---- step 6: known hematopoietic miRNAs
    pd.set_option("display.width", 250)
    known = summary.set_index("mirna").reindex(KNOWN_HEMATOPOIETIC)
    cols = ["top_organ", "second_organ", "fc_top_vs_second", "blood_rank", "fc_blood_vs_best_nonblood",
            "best_nonblood_organ", "blood_detect_frac", "tsi_2025", "strict", "candidate"]
    print("\n[step 6] known hematopoietic miRNAs:\n" + known[cols].round(3).to_string())
    print("\nwhy not strict:")
    for mir, row in known.iterrows():
        print(f"  {mir:16s} {row['fails_strict'] if isinstance(row['fails_strict'], str) else 'not in data'}")

    # ---- step 7: plots
    organ_order = [BLOOD_GROUP] + sorted(o for o in means.index if o != BLOOD_GROUP)
    labels = [f"{o} (n={n_per_group[o]})" for o in organ_order]
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)

    if len(strict):
        hm = np.log2(means.loc[organ_order, strict["mirna"]].T + 1)
        h = max(3, 0.28 * len(hm) + 2.5)
        fig, ax = plt.subplots(figsize=(max(10, 0.26 * len(organ_order) + 3), h))
        im = ax.imshow(hm.to_numpy(), aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(hm)), hm.index, fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label("log2(mean RPMM + 1)")
        cb.outline.set_visible(False)
        ax.set_title(f"Strict blood-specific miRNAs (n={len(hm)}) — mean expression per organ", loc="left")
        fig.tight_layout()
        fig.savefig(OUTDIR / "heatmap_strict_blood_mirnas.png", dpi=200)
        plt.close(fig)
    else:
        print("[step 7] no strict hits -> heatmap skipped")

    box_src = strict if len(strict) else loose
    top_hits = box_src.sort_values("tsi_2025", ascending=False)["mirna"].head(N_BOXPLOT).tolist()
    if top_hits:
        logX = np.log2(df[top_hits] + 1)
        idx = {o: np.flatnonzero(groups == o) for o in organ_order}
        fig, axes = plt.subplots(len(top_hits), 1, figsize=(max(12, 0.24 * len(organ_order) + 2), 2.4 * len(top_hits)),
                                 sharex=True)
        axes = np.atleast_1d(axes)
        for ax, mir in zip(axes, top_hits):
            vals = logX[mir].to_numpy()
            bp = ax.boxplot([vals[idx[o]] for o in organ_order], showfliers=False, widths=0.6,
                            patch_artist=True, medianprops=dict(color="#1a1a1a", lw=1.2),
                            whiskerprops=dict(color="#808080", lw=0.8), capprops=dict(color="#808080", lw=0.8),
                            boxprops=dict(lw=0))
            for patch, o in zip(bp["boxes"], organ_order):
                patch.set_facecolor(BLOOD_COLOR if o == BLOOD_GROUP else OTHER_COLOR)
            r = summary.set_index("mirna").loc[mir]
            ax.set_title(f"{mir}   TSI={r['tsi_2025']:.2f}   FC vs {r['second_organ']}={r['fc_top_vs_second']:.1f}"
                         f"   detected in {r['blood_detect_frac']:.0%} of blood", loc="left", fontsize=9)
            ax.set_ylabel("log2(RPMM+1)", fontsize=8)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[-1].set_xticks(range(1, len(labels) + 1), labels, rotation=90, fontsize=7)
        fig.suptitle(f"Top {len(top_hits)} {'strict' if len(strict) else 'candidate'} hits by TSI "
                     "(boxes without outliers; blue = blood)", x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(OUTDIR / "boxplots_top_hits.png", dpi=150)
        plt.close(fig)

    # ---- summary
    print(f"\n== {len(strict)} strict hits (TSI>={STRICT['tsi']}, FC>={STRICT['fc']}, "
          f"detect>={STRICT['detect']:.0%}); {len(loose)} candidates (TSI>={LOOSE['tsi']}, FC>={LOOSE['fc']})")
    print(f"   blood is the top organ for {(summary['top_organ'] == BLOOD_GROUP).sum()} miRNAs")
    print("\ntop 20 strict hits by TSI:")
    show = ["mirna", "tsi_2025", "second_organ", "fc_top_vs_second", "blood_mean_rpmm", "blood_detect_frac"]
    print(strict.sort_values("tsi_2025", ascending=False)[show].head(20).round(3).to_string(index=False))
    print(f"\noutputs in {OUTDIR}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inspect", action="store_true", help="only describe the input files (step 1)")
    p.add_argument("--min-group-samples", type=int, default=MIN_GROUP_SAMPLES)
    p.add_argument("--other-blood", choices=["exclude", "separate", "merge"], default=OTHER_BLOOD_MODE)
    p.add_argument("--outdir", type=Path, default=OUTDIR)
    args = p.parse_args()
    MIN_GROUP_SAMPLES, OTHER_BLOOD_MODE, OUTDIR = args.min_group_samples, args.other_blood, args.outdir
    inspect() if args.inspect else analyse()
