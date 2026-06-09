"""
CA1 Cell Distribution Analysis
--------------------------------
Analyzes calbindin (CB) and DAPI-labeled cell distributions across
deep and superficial layers of CA1 in lissencephaly vs. wildtype tissue.

Imaris software exports cell body positions (as distances from the CA1
border) from two fluorescence channels per image:
    - DAPI channel (*d.xls):  all nuclei — used as total cell reference
    - CB channel (*cb.xls):   calbindin-positive cells only

For each image, cells are filtered into deep and superficial CA1 bands
using coordinate boundaries defined in a separate key file. The fraction
of CB+ cells within each band (CB count / DAPI count) is the primary
output metric — this normalizes for differences in tissue volume and
section thickness across animals and images.

Input:
    - Imaris-exported .xls files: paired per image (*d.xls = DAPI, *cb.xls = CB)
    - Band key file: defines deep/superficial z-coordinate boundaries per image
      (columns: geno, Dstrt, Dstp, Sstrt, Sstp)

Output:
    - Concatenated_imaris_data.xlsx  : raw cell positions across all images
    - Band_filtered_cells.xlsx       : cells filtered into deep/superficial bands
    - CB_fraction_per_band.xlsx      : CB+ fraction of DAPI per band per image
    - Normalized depth histograms    : saved as .png

Usage:
    Set DATA_DIR and KEY_FILE to your local paths before running.
    Expects paired *d.xls and *cb.xls files in DATA_DIR.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.pylab as pylab


# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR = "data/Lis_paper/fig_cbbanding/distal CA1"
KEY_FILE = "lis_cb_distal_bandkeys.xlsx"
BAND_INDEX = ["geno", "Dstrt", "Dstp", "Sstrt", "Sstp"]
BIN_EDGES = np.arange(0, 1.05, 0.05)  # normalized depth: 0 to 1 in 0.05 steps

# Publication-quality plot settings (matching other scripts in this project)
plt.style.use("ggplot")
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
pylab.rcParams.update(PLOT_PARAMS)


# ── File discovery ─────────────────────────────────────────────────────────────

def find_paired_files(directory):
    """Return sorted lists of matched DAPI and CB .xls file paths."""
    os.chdir(directory)
    dapi_files = sorted(glob.glob("*d.xls"))
    cb_files   = sorted(glob.glob("*cb.xls"))

    if len(dapi_files) != len(cb_files):
        raise ValueError(
            f"Mismatched file counts: {len(dapi_files)} DAPI, {len(cb_files)} CB. "
            "Check that every image has both a *d.xls and *cb.xls file."
        )

    print(f"Found {len(dapi_files)} image pairs.")
    return dapi_files, cb_files


# ── Data loading ───────────────────────────────────────────────────────────────

def load_imaris_files(file_list):
    """
    Load a list of Imaris .xls exports into a single wide DataFrame.
    Each file becomes one column; shorter files are padded with NaN.
    Returns the DataFrame and a list of per-file cell counts.
    """
    cell_counts = []
    series_list = []

    for path in file_list:
        df = pd.read_excel(path, usecols=[0], skiprows=1, header=None)
        series_list.append(df.iloc[:, 0].reset_index(drop=True))
        cell_counts.append(len(df))

    master_df = pd.concat(series_list, axis=1)
    master_df.columns = file_list
    return master_df, cell_counts


def load_band_keys(key_path, index_labels):
    """Load the band boundary key file and set named index."""
    keys = pd.read_excel(key_path)
    keys.index = index_labels
    return keys


# ── Band filtering ─────────────────────────────────────────────────────────────

def filter_by_band(master_df, file_list, start_series, stop_series):
    """
    Filter each column of master_df to values within [start, stop] bounds.
    Returns a DataFrame of the same shape, with out-of-band values as NaN.
    """
    filtered = pd.DataFrame(index=master_df.index)

    for i, fname in enumerate(file_list):
        col    = master_df[fname]
        lo, hi = start_series.iloc[i], stop_series.iloc[i]
        mask   = (col >= lo) & (col <= hi)
        filtered[fname] = col[mask]

    return filtered


# ── CB fraction calculation ────────────────────────────────────────────────────

def compute_cb_fractions(deep_dapi, sup_dapi, deep_cb, sup_cb, file_list, genotypes):
    """
    Compute the fraction of CB+ cells out of total DAPI cells per band per image.
    This normalizes for differences in tissue volume across sections.

    Returns a DataFrame with columns:
        file, genotype, deep_dapi_n, deep_cb_n, deep_cb_fraction,
        sup_dapi_n, sup_cb_n, sup_cb_fraction
    """
    rows = []
    for i, fname in enumerate(file_list):
        deep_dapi_n = deep_dapi[fname].count()
        sup_dapi_n  = sup_dapi[fname].count()
        deep_cb_n   = deep_cb[fname].count()
        sup_cb_n    = sup_cb[fname].count()

        rows.append({
            "file":              fname,
            "genotype":          genotypes.iloc[i] if genotypes is not None else "unknown",
            "deep_dapi_n":       deep_dapi_n,
            "deep_cb_n":         deep_cb_n,
            "deep_cb_fraction":  deep_cb_n / deep_dapi_n if deep_dapi_n > 0 else np.nan,
            "sup_dapi_n":        sup_dapi_n,
            "sup_cb_n":          sup_cb_n,
            "sup_cb_fraction":   sup_cb_n  / sup_dapi_n  if sup_dapi_n  > 0 else np.nan,
        })

    return pd.DataFrame(rows)


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_normalized_histogram(values, bin_edges, xlabel, ylabel,
                               title, save_path, color="steelblue"):
    """
    Normalized histogram of cell positions along the CA1 depth axis.
    Y-axis = proportion of total cells per bin (sums to 1.0).
    """
    counts, _ = np.histogram(values, bins=bin_edges)
    normalized = counts / counts.sum() if counts.sum() > 0 else counts.astype(float)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(bin_edges[:-1], normalized, width=np.diff(bin_edges),
           align="edge", color=color, edgecolor="white")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim([0, max(normalized.max() * 1.2, 0.01)])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved: {save_path}")


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main():

    # 1. Find files
    dapi_files, cb_files = find_paired_files(DATA_DIR)

    # 2. Load all images into master dataframes
    print("Loading DAPI files...")
    masterd_df, dapi_counts = load_imaris_files(dapi_files)

    print("Loading CB files...")
    mastercb_df, cb_counts = load_imaris_files(cb_files)

    print(f"  DAPI cell counts per image: {dapi_counts}")
    print(f"  CB cell counts per image:   {cb_counts}")

    # 3. Save concatenated raw data
    with pd.ExcelWriter("Concatenated_imaris_data.xlsx", engine="xlsxwriter") as writer:
        masterd_df.to_excel(writer, sheet_name="Dapi")
        mastercb_df.to_excel(writer, sheet_name="CB")
    print("Saved: Concatenated_imaris_data.xlsx")

    # 4. Load band boundaries and genotype labels
    cb_bandkeys = load_band_keys(KEY_FILE, BAND_INDEX)
    genotypes   = cb_bandkeys.T["geno"]
    Dstrt       = cb_bandkeys.T["Dstrt"]
    Dstp        = cb_bandkeys.T["Dstp"]
    Sstrt       = cb_bandkeys.T["Sstrt"]
    Sstp        = cb_bandkeys.T["Sstp"]

    # 5. Filter cells into deep and superficial bands
    print("Filtering cells by band...")
    deep_dapi = filter_by_band(masterd_df,  dapi_files, Dstrt, Dstp)
    sup_dapi  = filter_by_band(masterd_df,  dapi_files, Sstrt, Sstp)
    deep_cb   = filter_by_band(mastercb_df, cb_files,   Dstrt, Dstp)
    sup_cb    = filter_by_band(mastercb_df, cb_files,   Sstrt, Sstp)

    # 6. Report band counts
    print("\nCell counts per band:")
    print(f"  Deep DAPI: {deep_dapi.count().values}")
    print(f"  Sup  DAPI: {sup_dapi.count().values}")
    print(f"  Deep CB:   {deep_cb.count().values}")
    print(f"  Sup  CB:   {sup_cb.count().values}")

    # 7. Save band-filtered data
    with pd.ExcelWriter("Band_filtered_cells.xlsx", engine="xlsxwriter") as writer:
        deep_dapi.to_excel(writer, sheet_name="Deep DAPI")
        sup_dapi.to_excel(writer,  sheet_name="Superficial DAPI")
        deep_cb.to_excel(writer,   sheet_name="Deep CB")
        sup_cb.to_excel(writer,    sheet_name="Superficial CB")
    print("Saved: Band_filtered_cells.xlsx")

    # 8. CB fraction per band (primary biological metric)
    print("\nComputing CB+ fractions...")
    fractions_df = compute_cb_fractions(
        deep_dapi, sup_dapi, deep_cb, sup_cb, dapi_files, genotypes
    )
    fractions_df.to_excel("CB_fraction_per_band.xlsx", index=False)
    print(fractions_df[["genotype", "deep_cb_fraction", "sup_cb_fraction"]].round(3))
    print("Saved: CB_fraction_per_band.xlsx")

    # 9. Normalized depth histograms
    all_dapi_vals = masterd_df.values.flatten()
    all_dapi_vals = all_dapi_vals[~np.isnan(all_dapi_vals)]

    all_cb_vals = mastercb_df.values.flatten()
    all_cb_vals = all_cb_vals[~np.isnan(all_cb_vals)]

    plot_normalized_histogram(
        all_dapi_vals, BIN_EDGES,
        xlabel="Normalized CA1 Depth",
        ylabel="Proportion of DAPI Cells",
        title="DAPI Cell Depth Distribution",
        save_path="DAPI_depth_histogram.png",
        color="steelblue"
    )

    plot_normalized_histogram(
        all_cb_vals, BIN_EDGES,
        xlabel="Normalized CA1 Depth",
        ylabel="Proportion of CB+ Cells",
        title="CB+ Cell Depth Distribution",
        save_path="CB_depth_histogram.png",
        color="firebrick"
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
