"""
CA1 Cell Distribution Analysis
--------------------------------
Analyzes calbindin (CB) and DAPI-labeled cell distributions across
deep and superficial layers of CA1 in lissencephaly vs. wildtype tissue.

Input:
    - Imaris-exported .xls files: paired per image (*d.xls = DAPI, *cb.xls = CB)
    - Band key file: defines deep/superficial z-coordinate boundaries per image

Output:
    - Concatenated_imaris_data.xlsx  : raw cell positions across all images
    - Band_filtered_cells.xlsx       : cells filtered into deep/superficial bands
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


# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR = r"C:\Users\user\Documents\Imaris_analysis\CB\distal CA1"
KEY_FILE = "lis_cb_distal_bandkeys.xlsx"
BAND_INDEX = ["geno", "Dstrt", "Dstp", "Sstrt", "Sstp"]
BIN_EDGES = np.arange(0, 1.05, 0.05)  # 0 to 1 in 0.05 steps


# ── File discovery ─────────────────────────────────────────────────────────────

def find_paired_files(directory):
    """Return sorted lists of matched DAPI and CB .xls file paths."""
    os.chdir(directory)
    dapi_files = sorted(glob.glob("*d.xls"))
    cb_files = sorted(glob.glob("*cb.xls"))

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
        col = master_df[fname]
        lo, hi = start_series.iloc[i], stop_series.iloc[i]
        mask = (col >= lo) & (col <= hi)
        filtered[fname] = col[mask]

    return filtered


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_normalized_histogram(values, bin_edges, xlabel, ylabel, save_path, color="steelblue"):
    """
    Plot a normalized histogram of cell positions along the CA1 depth axis.
    Normalizes counts so the y-axis represents proportion of total cells.
    """
    counts, _ = np.histogram(values, bins=bin_edges)
    normalized = counts / counts.sum() if counts.sum() > 0 else counts

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(bin_edges[:-1], normalized, width=np.diff(bin_edges),
           align="edge", color=color, edgecolor="white")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim([0, normalized.max() * 1.2 if normalized.max() > 0 else 1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main():

    # 1. Find files
    dapi_files, cb_files = find_paired_files(DATA_DIR)

    # 2. Load all images into master dataframes
    print("Loading DAPI files...")
    masterd_df, dapi_counts = load_imaris_files(dapi_files)

    print("Loading CB files...")
    mastercb_df, cb_counts = load_imaris_files(cb_files)

    print(f"DAPI cell counts per image: {dapi_counts}")
    print(f"CB cell counts per image:   {cb_counts}")

    # 3. Save concatenated raw data
    with pd.ExcelWriter("Concatenated_imaris_data.xlsx", engine="xlsxwriter") as writer:
        masterd_df.to_excel(writer, sheet_name="Dapi")
        mastercb_df.to_excel(writer, sheet_name="CB")
    print("Saved: Concatenated_imaris_data.xlsx")

    # 4. Load band boundaries
    cb_bandkeys = load_band_keys(KEY_FILE, BAND_INDEX)
    Dstrt = cb_bandkeys.T["Dstrt"]
    Dstp  = cb_bandkeys.T["Dstp"]
    Sstrt = cb_bandkeys.T["Sstrt"]
    Sstp  = cb_bandkeys.T["Sstp"]

    # 5. Filter cells into deep and superficial bands
    deep_dapi = filter_by_band(masterd_df,  dapi_files, Dstrt, Dstp)
    sup_dapi  = filter_by_band(masterd_df,  dapi_files, Sstrt, Sstp)
    deep_cb   = filter_by_band(mastercb_df, cb_files,   Dstrt, Dstp)
    sup_cb    = filter_by_band(mastercb_df, cb_files,   Sstrt, Sstp)

    # 6. Report band counts
    print("\nCell counts per band:")
    print("  Deep DAPI: ", deep_dapi.count().values)
    print("  Sup  DAPI: ", sup_dapi.count().values)
    print("  Deep CB:   ", deep_cb.count().values)
    print("  Sup  CB:   ", sup_cb.count().values)

    # 7. Save band-filtered data
    with pd.ExcelWriter("Band_filtered_cells.xlsx", engine="xlsxwriter") as writer:
        deep_dapi.to_excel(writer, sheet_name="Deep DAPI")
        sup_dapi.to_excel(writer, sheet_name="Superficial DAPI")
        deep_cb.to_excel(writer, sheet_name="Deep CB")
        sup_cb.to_excel(writer, sheet_name="Superficial CB")
    print("Saved: Band_filtered_cells.xlsx")

    # 8. Normalized depth histograms
    # Flatten all values across images, drop NaNs
    all_dapi_vals = masterd_df.values.flatten()
    all_dapi_vals = all_dapi_vals[~np.isnan(all_dapi_vals)]

    all_cb_vals = mastercb_df.values.flatten()
    all_cb_vals = all_cb_vals[~np.isnan(all_cb_vals)]

    plot_normalized_histogram(
        all_dapi_vals, BIN_EDGES,
        xlabel="Normalized CA1 Depth",
        ylabel="Proportion of DAPI Cells",
        save_path="DAPI_depth_histogram.png",
        color="steelblue"
    )

    plot_normalized_histogram(
        all_cb_vals, BIN_EDGES,
        xlabel="Normalized CA1 Depth",
        ylabel="Proportion of CB Cells",
        save_path="CB_depth_histogram.png",
        color="firebrick"
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
