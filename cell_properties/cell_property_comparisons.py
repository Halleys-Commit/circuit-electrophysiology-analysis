"""
Cell Property Comparisons — Electrophysiology & Morphology (WT vs LIS)
-----------------------------------------------------------------------
Statistical comparison and visualization of intrinsic electrophysiological
and morphological properties across genotype (WT vs LIS) and apical dendrite
complexity class (complex=0 vs simple=1) in CA1 pyramidal cells.

Cells are grouped along two axes simultaneously:
    - Genotype:    wildtype (wt) vs lissencephaly (lis)
    - Morphology:  complex apical dendrite (CPU_compl=0)
                   vs simple apical dendrite (CPU_compl=1)

This yields four groups per property:
    wt-complex, wt-simple, lis-complex, lis-simple

For each measured property, two comparisons are made:
    1. Within-genotype: complex vs simple (are the morphological subtypes
       electrophysiologically distinct within each genotype?)
    2. Cross-genotype:  wt-complex vs lis-complex, and wt-simple vs lis-simple
       (does lissencephaly shift properties within each morphological class?)

All t-tests use Welch's correction (equal_var=False) to handle unequal
group variances, which is standard for small, unbalanced neuroscience datasets.

Input:
    PC_basicprops_v15.xlsx — sheet: 'Sorting_python_final_orilri'
    Required columns: genotype, CPU_compl2, exclude, + electrophysiology columns

Output:
    Per-property swarm + point plots saved as .svg
    ttest_results.xlsx — p-values for all four comparisons per property
    Descriptive stats: wt_stats.xlsx, lis_stats.xlsx
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.pylab as pylab
import seaborn as sns
import scipy.stats as stats


# ── Configuration ──────────────────────────────────────────────────────────────

DATA_DIR  = "data/Updated_mastersheets"
DATA_FILE = "PC_basicprops_v15.xlsx"
SHEET     = "Sorting_python_final_orilri"

# Column range for properties to plot and test — adjust if mastersheet changes
PLOT_COL_START = 18
PLOT_COL_END   = 32

PALETTE_COMPLEXITY = {
    0: sns.xkcd_rgb["dark sky blue"],   # complex
    1: sns.xkcd_rgb["orangish red"],    # simple
}

# Publication-quality plot settings
PLOT_PARAMS = {
    "xtick.labelsize":  "16",
    "ytick.labelsize":  "16",
    "axes.labelsize":   "17",
    "axes.titlesize":   "16",
    "axes.linewidth":   "2",
    "legend.fontsize":  "13",
    "mathtext.fontset": "stix",
    "font.family":      "STIXGeneral",
}


# ── Data loading ───────────────────────────────────────────────────────────────

def load_data(filepath, sheet):
    """
    Load cell properties mastersheet. Drop excluded recordings and
    cells with ambiguous morphological classification (CPU_compl2 == 2).
    Returns the cleaned full DataFrame plus WT and LIS subsets.
    """
    df = pd.read_excel(filepath, sheet_name=sheet)
    df = df[df["CPU_compl2"] != 2].copy()
    df = df[pd.isnull(df["exclude"])].copy()

    wt_df  = df[df["genotype"] == "wt"].copy()
    lis_df = df[df["genotype"] == "lis"].copy()

    print(f"Loaded: {len(wt_df)} WT, {len(lis_df)} LIS cells (after exclusions)")
    return df, wt_df, lis_df


# ── Statistics ─────────────────────────────────────────────────────────────────

def run_comparisons(df, property_list):
    """
    Run Welch's t-tests for each property across four group comparisons:
        wt_clus:   WT complex vs WT simple
        lis_clus:  LIS complex vs LIS simple
        wt0_lis0:  WT complex vs LIS complex
        wt1_lis1:  WT simple vs LIS simple

    Returns a DataFrame of p-values indexed by property name.
    """
    results = {
        "property":    [],
        "wt_clus_p":   [],
        "lis_clus_p":  [],
        "wt0_lis0_p":  [],
        "wt1_lis1_p":  [],
    }

    for prop in property_list:
        wt0  = df[(df["genotype"] == "wt")  & (df["CPU_compl2"] == 0)][prop].dropna()
        wt1  = df[(df["genotype"] == "wt")  & (df["CPU_compl2"] == 1)][prop].dropna()
        lis0 = df[(df["genotype"] == "lis") & (df["CPU_compl2"] == 0)][prop].dropna()
        lis1 = df[(df["genotype"] == "lis") & (df["CPU_compl2"] == 1)][prop].dropna()

        results["property"].append(prop)
        results["wt_clus_p"].append(
            stats.ttest_ind(wt0, wt1,   equal_var=False).pvalue if len(wt0) > 1 and len(wt1)  > 1 else np.nan)
        results["lis_clus_p"].append(
            stats.ttest_ind(lis0, lis1, equal_var=False).pvalue if len(lis0) > 1 and len(lis1) > 1 else np.nan)
        results["wt0_lis0_p"].append(
            stats.ttest_ind(wt0, lis0,  equal_var=False).pvalue if len(wt0) > 1 and len(lis0) > 1 else np.nan)
        results["wt1_lis1_p"].append(
            stats.ttest_ind(wt1, lis1,  equal_var=False).pvalue if len(wt1) > 1 and len(lis1) > 1 else np.nan)

    return pd.DataFrame(results).set_index("property")


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_property(df, prop, palette, save_path):
    """
    Overlaid point plot (means ± SEM) and swarm plot for a single property,
    grouped by genotype on x-axis, split by morphological complexity (hue).
    """
    fig, ax = plt.subplots(figsize=(4, 5))

    sns.pointplot(
        x="genotype", y=prop, hue="CPU_compl2", data=df,
        palette=palette, dodge=True, join=False, markers="x",
        errwidth=1, capsize=0.035, order=("wt", "lis"), ax=ax
    )
    sns.swarmplot(
        x="genotype", y=prop, hue="CPU_compl2", data=df,
        size=8, dodge=True, palette=palette, alpha=0.4,
        order=("wt", "lis"), ax=ax
    )

    ax.set_xlabel("Genotype")
    ax.set_ylabel(prop)
    ax.set_title(prop)
    if ax.get_legend():
        ax.get_legend().remove()

    plt.tight_layout()
    plt.savefig(save_path, format="svg")
    plt.close()


def plot_correlation(df, x_var, y_var, save_path):
    """
    Joint regression plot of two variables split by genotype.
    Useful for examining whether soma position correlates with
    electrophysiological properties within each genotype.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (geno, gdf) in zip(axes, df.groupby("genotype")):
        sub = gdf[[x_var, y_var]].dropna()
        ax.scatter(sub[x_var], sub[y_var], alpha=0.6, s=50, edgecolors="k", linewidths=0.5)
        # Simple regression line
        m, b, r, p, _ = stats.linregress(sub[x_var], sub[y_var])
        x_line = np.linspace(sub[x_var].min(), sub[x_var].max(), 100)
        ax.plot(x_line, m * x_line + b, color="red", linewidth=1.5)
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        ax.set_title(f"{geno.upper()}  r={r:.2f}  p={p:.3f}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main():
    pylab.rcParams.update(PLOT_PARAMS)
    os.chdir(DATA_DIR)
    filepath = os.path.join(DATA_DIR, DATA_FILE)

    df, wt_df, lis_df = load_data(filepath, SHEET)

    # Identify property columns to analyze
    all_cols    = df.columns.tolist()
    plot_list   = all_cols[PLOT_COL_START:PLOT_COL_END]
    print(f"\nProperties to analyze: {list(plot_list)}")

    # ── Per-property plots ─────────────────────────────────────────────────
    print("\nGenerating per-property plots...")
    for prop in plot_list:
        plot_property(df, prop, PALETTE_COMPLEXITY,
                      save_path=f"{prop}_geno_complexity.svg")

    # ── Statistical comparisons ────────────────────────────────────────────
    print("Running t-tests...")
    ttest_results = run_comparisons(df, plot_list)
    print(ttest_results.round(4))
    ttest_results.to_excel("ttest_results.xlsx")
    print("Saved: ttest_results.xlsx")

    # ── Descriptive stats by genotype × complexity ─────────────────────────
    wt_stats  = wt_df.groupby("CPU_compl2")[plot_list].describe()
    lis_stats = lis_df.groupby("CPU_compl2")[plot_list].describe()
    wt_stats.to_excel("wt_stats.xlsx")
    lis_stats.to_excel("lis_stats.xlsx")
    print("Saved: wt_stats.xlsx, lis_stats.xlsx")

    # ── Correlation: soma position vs electrophysiology ────────────────────
    print("Generating soma depth correlation plots...")
    for prop in plot_list:
        if "PCL depth" in df.columns and prop != "PCL depth":
            plot_correlation(df, "PCL depth", prop,
                             save_path=f"PCLdepth_vs_{prop}_corr.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
