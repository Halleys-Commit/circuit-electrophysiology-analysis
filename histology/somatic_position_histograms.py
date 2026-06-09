"""
Somatic Position Histograms — CA1 Interneuron Distribution
-----------------------------------------------------------
Compares the normalized cortical depth distributions of four inhibitory
interneuron subtypes (PV, SOM, CCK, CB) between lissencephaly (LIS) and
wildtype (WT) mice across the CA1 pyramidal layer.

Cell positions are measured as normalized distances (0–1) from the CA1
layer border, allowing comparison across tissue sections of varying thickness.

Statistical comparison between genotypes uses the two-sample
Kolmogorov-Smirnov test, which is sensitive to differences in both the
shape and location of distributions.

Input:
    IHC Somatic_position_mastersheet_v2.xlsx
        Sheets: 'PV', 'SOM', 'CCK', 'CB_PCs_distal'
        Columns per sheet: 'WT', 'LIS' (normalized soma positions, 0–1)

Output:
    Normd_PV_somas.png
    Normd_SOM_somas.png
    Normd_CCK_somas.png
    Normd_CB_somas.png
    ks_test_results.csv

Usage:
    Set DATA_DIR and DATA_FILE to your local paths before running.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats


# ── Configuration ──────────────────────────────────────────────────────────────

DATA_DIR  = "data/soma_positions"
DATA_FILE = "IHC Somatic_position_mastersheet_v2.xlsx"

BIN_EDGES = np.arange(0, 1.05, 0.05)   # normalized depth: 0 to 1 in 0.05 steps

# Cell types to analyze: (sheet name, display label, WT color, LIS color)
CELL_TYPES = [
    ("PV",           "PV",  "xkcd:sage",      (0.3, 0.6, 0.3, 0.5)),
    ("SOM",          "SOM", "c",               (0.8, 0.2, 0.5, 0.5)),
    ("CCK",          "CCK", "xkcd:sky blue",   (0.2, 0.2, 0.8, 0.5)),
    ("CB_PCs_distal","CB",  "red",             (0.0, 0.0, 1.0, 0.5)),
]


# ── Data loading ───────────────────────────────────────────────────────────────

def load_soma_data(filepath):
    """
    Load soma position data from all cell type sheets.
    Returns a dict: {label: {'wt': Series, 'lis': Series}}
    """
    data = {}
    for sheet, label, _, _ in CELL_TYPES:
        df = pd.read_excel(filepath, sheet_name=sheet, usecols=[2, 3])
        data[label] = {
            "wt":  df["WT"].dropna().values,
            "lis": df["LIS"].dropna().values,
        }
        print(f"  {label}: {len(data[label]['wt'])} WT, {len(data[label]['lis'])} LIS cells")
    return data


# ── Normalization ──────────────────────────────────────────────────────────────

def normalized_histogram(values, bin_edges):
    """
    Compute a normalized histogram (proportion of total cells per bin).
    Uses np.histogram directly — avoids redundant plt.hist() calls.
    Returns normalized counts array.
    """
    counts, _ = np.histogram(values, bins=bin_edges)
    total = counts.sum()
    return counts / total if total > 0 else counts.astype(float)


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_soma_distribution(wt_vals, lis_vals, bin_edges,
                            label, wt_color, lis_color,
                            save_path, ylim=0.5):
    """
    Overlaid normalized bar histograms of WT vs LIS soma positions.
    WT bars are opaque, LIS bars are semi-transparent overlay.
    """
    wt_norm  = normalized_histogram(wt_vals,  bin_edges)
    lis_norm = normalized_histogram(lis_vals, bin_edges)
    width    = np.diff(bin_edges)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(bin_edges[:-1], wt_norm,  width=width, align="edge",
           color=wt_color,  edgecolor="k", label="WT")
    ax.bar(bin_edges[:-1], lis_norm, width=width, align="edge",
           color=lis_color, edgecolor="k", label="LIS", alpha=0.7)

    ax.set_xlabel("Normalized CA1 Depth")
    ax.set_ylabel("Normalized Cell Count")
    ax.set_title(f"{label} Soma Distribution — WT vs LIS")
    ax.set_ylim([0, ylim])
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved: {save_path}")


# ── Statistics ─────────────────────────────────────────────────────────────────

def run_ks_tests(soma_data):
    """
    Two-sample KS test (WT vs LIS) for each cell type.
    Returns a DataFrame of results.
    """
    results = []
    for label, groups in soma_data.items():
        stat, pval = stats.ks_2samp(groups["wt"], groups["lis"])
        results.append({
            "cell_type":  label,
            "n_wt":       len(groups["wt"]),
            "n_lis":      len(groups["lis"]),
            "ks_stat":    round(stat, 4),
            "p_value":    round(pval, 4),
            "significant": pval < 0.05,
        })
        print(f"  {label}: KS={stat:.4f}, p={pval:.4f}")
    return pd.DataFrame(results)


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main():
    os.chdir(DATA_DIR)
    filepath = os.path.join(DATA_DIR, DATA_FILE)

    print("Loading soma position data...")
    soma_data = load_soma_data(filepath)

    print("\nGenerating distribution plots...")
    for sheet, label, wt_color, lis_color in CELL_TYPES:
        plot_soma_distribution(
            wt_vals   = soma_data[label]["wt"],
            lis_vals  = soma_data[label]["lis"],
            bin_edges = BIN_EDGES,
            label     = label,
            wt_color  = wt_color,
            lis_color = lis_color,
            save_path = f"Normd_{label}_somas.png",
        )

    print("\nRunning KS tests...")
    ks_results = run_ks_tests(soma_data)
    ks_results.to_csv("ks_test_results.csv", index=False)
    print("\nKS test results:")
    print(ks_results.to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
