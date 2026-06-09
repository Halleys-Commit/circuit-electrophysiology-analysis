"""
Electrophysiology Clustering — WT and LIS Pyramidal Cells
----------------------------------------------------------
Unsupervised K-means clustering of CA1 pyramidal cell electrophysiological
properties to identify whether intrinsic cellular subtypes emerge from
the data independently of hand-assigned morphological classifications.

Two genotypes are analyzed separately: wildtype (WT) and lissencephaly (LIS).
WT clustering uses 2D features (Sag Index + RMP) for interpretability.
LIS clustering is additionally run in higher-dimensional feature space
(RMP, Spike Threshold, AHP amplitude, Sag Index, Rin) with t-SNE
dimensionality reduction for visualization.

For each genotype, K-means cluster labels are compared against hand-assigned
morphological complexity scores (CPU_compl: 0=complex, 1=simple) to assess
how well electrophysiology alone recovers the morphological classification.

Input:
    PC_basicprops_v11.xlsx — sheet: 'Sorting_python_test'
    Required columns: genotype, CPU_compl, exclude,
                      Sag_Index, RMP, Spike_Thresh, AHP_amp, Rin

Output:
    Per-cluster summary statistics printed to console
    Scatter plots of clustered cells (2D feature space and t-SNE projection)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.cluster
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE


# ── Configuration ──────────────────────────────────────────────────────────────

DATA_DIR  = "data/Updated_mastersheets"
DATA_FILE = "PC_basicprops_v11.xlsx"
SHEET     = "Sorting_python_test"

# Features for 2D clustering (most complete across cells)
FEATURES_2D = ["Sag_Index", "RMP"]

# Features for high-dimensional LIS clustering
FEATURES_HD = ["RMP", "Spike_Thresh", "AHP_amp", "Sag_Index", "Rin"]

PALETTE = {0: sns.xkcd_rgb["dark sky blue"], 1: sns.xkcd_rgb["orangish red"]}


# ── Data loading ───────────────────────────────────────────────────────────────

def load_ephys_data(filepath, sheet):
    """
    Load electrophysiology mastersheet, drop excluded recordings,
    and split into WT and LIS DataFrames.
    """
    data = pd.read_excel(filepath, sheet_name=sheet)
    data = data[pd.isnull(data["exclude"])].copy()

    wt  = data[data["genotype"] == "wt"].copy()
    lis = data[data["genotype"] == "lis"].copy()

    print(f"Loaded: {len(wt)} WT cells, {len(lis)} LIS cells (after exclusions)")
    return wt, lis


# ── Clustering ─────────────────────────────────────────────────────────────────

def run_kmeans(features_scaled, n_clusters=2, random_state=0):
    """Fit K-means and return cluster labels."""
    km = sklearn.cluster.KMeans(n_clusters=n_clusters,
                                random_state=random_state,
                                n_init=10)
    return km.fit_predict(features_scaled)


def score_clusters(true_labels, predicted_labels, label=""):
    """
    Compare K-means cluster assignments to hand-scored morphological labels.
    Reports the proportion of cells where the two agree (after excluding
    ambiguous CPU_compl == 2 cells).
    """
    mask        = true_labels != 2
    true_f      = true_labels[mask]
    pred_f      = predicted_labels[mask]
    n_agree     = np.sum(true_f == pred_f)
    n_total     = len(true_f)
    accuracy    = n_agree / n_total if n_total > 0 else 0
    print(f"  {label} cluster accuracy vs CPU_compl: {accuracy:.2%} ({n_agree}/{n_total})")
    return accuracy


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_clusters_2d(features_scaled, labels, title, xlabel, ylabel, save_path):
    """Scatter plot of 2D feature space coloured by cluster."""
    fig, ax = plt.subplots(figsize=(5, 4))
    for cluster_id in np.unique(labels):
        mask = labels == cluster_id
        ax.scatter(features_scaled[mask, 0], features_scaled[mask, 1],
                   label=f"Cluster {cluster_id}", alpha=0.6, s=80,
                   edgecolors="k", linewidths=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_feature_distributions(df, feature, group_col, title, save_path):
    """Histogram of a single feature split by group."""
    fig, ax = plt.subplots(figsize=(5, 3))
    for grp in df[group_col].dropna().unique():
        vals = df[df[group_col] == grp][feature].dropna()
        ax.hist(vals, alpha=0.6, label=str(grp), bins=15)
    ax.set_xlabel(feature)
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main():
    os.chdir(DATA_DIR)
    filepath = os.path.join(DATA_DIR, DATA_FILE)

    wt_cells, lis_cells = load_ephys_data(filepath, SHEET)

    # ── WT: 2D clustering (Sag Index + RMP) ──────────────────────────────────
    print("\n── WT 2D Clustering ──")
    wt_ephys = wt_cells.filter(["CPU_compl"] + FEATURES_2D).dropna().copy()
    wt_feats = wt_ephys[FEATURES_2D]
    wt_targs = wt_ephys["CPU_compl"]

    scaler_wt = StandardScaler()
    wt_scaled = scaler_wt.fit_transform(wt_feats)

    wt_labels = run_kmeans(wt_scaled)
    wt_ephys["cluster"] = wt_labels

    score_clusters(wt_targs.values, wt_labels, label="WT")

    plot_clusters_2d(wt_scaled, wt_labels,
                     title="WT — K-means (Sag Index + RMP)",
                     xlabel="Sag Index (standardized)",
                     ylabel="RMP (standardized)",
                     save_path="WT_kmeans_2D.png")

    print("  WT cluster means:")
    print(wt_ephys.groupby("cluster")[FEATURES_2D].mean().round(3))

    # ── LIS: 2D clustering ────────────────────────────────────────────────────
    print("\n── LIS 2D Clustering ──")
    lis_ephys = lis_cells.filter(["CPU_compl"] + FEATURES_2D).dropna().copy()
    lis_feats = lis_ephys[FEATURES_2D]
    lis_targs = lis_ephys["CPU_compl"]

    scaler_lis = StandardScaler()
    lis_scaled = scaler_lis.fit_transform(lis_feats)

    lis_labels = run_kmeans(lis_scaled)
    lis_ephys["cluster"] = lis_labels

    score_clusters(lis_targs.values, lis_labels, label="LIS")

    plot_clusters_2d(lis_scaled, lis_labels,
                     title="LIS — K-means (Sag Index + RMP)",
                     xlabel="Sag Index (standardized)",
                     ylabel="RMP (standardized)",
                     save_path="LIS_kmeans_2D.png")

    # ── LIS: high-dimensional clustering with t-SNE projection ───────────────
    print("\n── LIS High-Dimensional Clustering ──")
    lis_data = lis_cells.filter(["CPU_compl"] + FEATURES_HD).dropna().copy()
    lis_hd_feats = lis_data[FEATURES_HD]
    lis_hd_targs = lis_data["CPU_compl"]

    scaler_hd = StandardScaler()
    lis_hd_scaled = scaler_hd.fit_transform(lis_hd_feats)

    # t-SNE for 2D projection of high-dimensional space
    tsne = TSNE(n_components=2, perplexity=8, learning_rate=400, random_state=0)
    lis_tsne = tsne.fit_transform(lis_hd_scaled)

    lis_hd_labels = run_kmeans(lis_hd_scaled)
    lis_data["cluster"] = lis_hd_labels

    score_clusters(lis_hd_targs.values, lis_hd_labels, label="LIS HD")

    # Plot t-SNE coloured by hand labels, then by K-means labels
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, labels, title in zip(
        axes,
        [lis_hd_targs.values, lis_hd_labels],
        ["Hand labels (CPU_compl)", "K-means clusters"]
    ):
        scatter = ax.scatter(lis_tsne[:, 0], lis_tsne[:, 1],
                             c=labels, alpha=0.6, s=80,
                             edgecolors="k", linewidths=0.5, cmap="coolwarm")
        ax.set_title(f"LIS t-SNE — {title}")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig("LIS_tsne_clustering.png", dpi=300)
    plt.close()
    print("  Saved: LIS_tsne_clustering.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
