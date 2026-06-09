"""
Apical Dendrite Morphology Classification — ORI & LRI
------------------------------------------------------
Classifies hippocampal CA1 pyramidal cells as 'complex' or 'simple' based
on the branching structure of their apical dendrite, reconstructed in 3D
using Neurolucida Explorer after intracellular dye fills.

Two complementary metrics are computed at every branch node per cell:

  ORI (Order Ratio Index):
    Compares the number of sub-nodes in each daughter branch at a given
    bifurcation point. A high ORI indicates strongly asymmetric branching —
    one branch is much more elaborated than the other — which is the hallmark
    of a 'complex' cell morphology.
    Formula: log( (subA_count / subB_count) * (subA_count + subB_count) * 0.1 )
    Note: subA is always the SHORTER branch (smaller node count), subB the longer.
    This ordering is critical — division must be small/large to yield a ratio ≤ 1.

  LRI (Length Ratio Index):
    Analogous to ORI but uses cumulative branch lengths rather than node counts.
    Captures asymmetry in the physical extent of daughter branches.
    A distance penalty is applied when the max-LRI or max-ORI node is located
    >300 µm from the soma — distal asymmetries are weighted down to reduce
    the influence of incidental peripheral branching.

For each cell, the maximum ORI and LRI values across all nodes are extracted.
These per-cell maxima are used for downstream K-means clustering and
genotype comparisons (WT vs LIS).

Input:
    Neurolucida Explorer .xlsx exports, one file per cell (*branch.xlsx)
    Required sheets:
        'Neuron Summary'         — genotype label at iloc[8, 0] ('wt' or 'lis')
        'Nodes - Apical Dendrites' — columns: 'Nodes', 'Distance Along Process(µm)'
    Node naming convention: shaft-style addresses (R, R1, R2, R11, R12, ...)
    Each bifurcation must have exactly two daughter branches.

Output:
    ORI_LRI_results.xlsx  — per-cell max ORI, max LRI, genotype, max-node distance

Usage:
    Set DATA_DIR to the folder containing your *branch.xlsx files.

Notes:
    - Remove any cells with duplicate 'R' root nodes before running (invalid tracing).
    - Cells returning NaN for ORI (no valid bifurcations found) are flagged as -10
      in intermediate lists and converted to NaN in the output dataframe.
"""

import os
import math
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans


# ── Configuration ──────────────────────────────────────────────────────────────

DATA_DIR     = "data/Lis_paper/fig6/FFI_reconstructions"
DIST_PENALTY_THRESHOLD = 300   # µm — nodes beyond this distance are penalized
DIST_PENALTY_RATE      = 0.04  # penalty per 10 µm beyond threshold
SENTINEL               = -10   # placeholder for invalid/missing values


# ── ORI / LRI math ────────────────────────────────────────────────────────────

def compute_ORI(subA_counts, subB_counts):
    """
    Compute the Order Ratio Index for all nodes in a cell.

    subA_counts: node counts for the shorter daughter branch at each bifurcation
    subB_counts: node counts for the longer daughter branch (subB >= subA always)

    Returns a pandas Series of ORI values, one per node.
    """
    ratio = subA_counts.truediv(subB_counts)          # small / large, so ratio <= 1
    total = subA_counts + subB_counts
    scaled = ratio.rmul(total) * 0.1
    return np.log(scaled)


def compute_distance_penalty(value, node_dist, threshold, rate):
    """
    Apply a distance-based penalty to an ORI or LRI value when the selected
    node is located beyond `threshold` µm from the soma. For every 10 µm
    past the threshold, the value is reduced by `rate`.
    """
    if node_dist > threshold:
        penalty = ((node_dist - (threshold - 0.1)) / 10) * rate
        return value - penalty, penalty
    return value, 0.0


# ── Node parsing ───────────────────────────────────────────────────────────────

def parse_nodes(df):
    """
    Clean Neurolucida node addresses (remove '-' characters) and compute
    corrected inter-node distances (each node's distance minus its parent's).

    Returns a DataFrame with columns:
        cleaned_nodes, node_order (= len of address), node_dists, corr_nod_dist
    """
    raw_nodes  = df["Nodes"]
    node_dists = df["Distance Along Process(µm)"]

    cleaned = [str(n).replace("-", "") for n in raw_nodes]
    orders  = [len(n) for n in cleaned]

    node_df = pd.DataFrame({
        "cleaned_nodes":    cleaned,
        "node_order":       orders,
        "node_dists":       node_dists.values,
        "corr_nod_dist":    np.nan,
    })

    # Corrected distance = this node's cumulative dist minus its parent's dist
    for idx in range(len(node_df)):
        name         = node_df.loc[idx, "cleaned_nodes"]
        raw_dist     = node_df.loc[idx, "node_dists"]
        parent_name  = name[:-1]
        parent_row   = node_df[node_df["cleaned_nodes"] == parent_name]
        if not parent_row.empty:
            node_df.loc[idx, "corr_nod_dist"] = raw_dist - parent_row["node_dists"].values[0]

    return node_df


def build_subbranch_dataframes(node_df, cleaned_nodes):
    """
    For each node that has two daughter branches (subnodes ending in '1' and '2'),
    populate two DataFrames (subA, subB) with those daughter sub-trees.

    subB always holds the longer branch (more nodes), subA the shorter.
    Nodes without two daughters are skipped — they don't contribute to ORI.
    """
    n = len(cleaned_nodes)
    subA = pd.DataFrame(index=range(n), columns=cleaned_nodes)
    subB = pd.DataFrame(index=range(n), columns=cleaned_nodes)

    for current_node in cleaned_nodes:
        has_1 = len(node_df[node_df["cleaned_nodes"].str.contains(current_node + "1", regex=False)]) > 0
        has_2 = len(node_df[node_df["cleaned_nodes"].str.contains(current_node + "2", regex=False)]) > 0

        if not (has_1 and has_2):
            continue

        branch_1 = node_df[node_df["cleaned_nodes"].str.contains(current_node + "1", regex=False)]["cleaned_nodes"]
        branch_2 = node_df[node_df["cleaned_nodes"].str.contains(current_node + "2", regex=False)]["cleaned_nodes"]

        # subA = shorter (fewer nodes), subB = longer — critical for ORI direction
        if len(branch_1) >= len(branch_2):
            subA[current_node] = branch_2.values[:n] if len(branch_2) <= n else branch_2.values[:n]
            subB[current_node] = branch_1.values[:n] if len(branch_1) <= n else branch_1.values[:n]
        else:
            subA[current_node] = branch_1.values[:n] if len(branch_1) <= n else branch_1.values[:n]
            subB[current_node] = branch_2.values[:n] if len(branch_2) <= n else branch_2.values[:n]

    return subA, subB


# ── LRI calculator ─────────────────────────────────────────────────────────────

def compute_LRI_for_cell(subA_df, subB_df, node_df):
    """
    Compute the Length Ratio Index at each bifurcation node.
    Uses corrected inter-node distances (corr_nod_dist) summed across
    all nodes in each daughter branch.

    Returns a list of LRI values (one per node column in subA/subB).
    Nodes where LA_sum == 0 are assigned the sentinel value.
    """
    lri_values = []

    for col_idx in range(subB_df.shape[1]):
        subA_nodes = subA_df.iloc[:, col_idx].dropna()
        subB_nodes = subB_df.iloc[:, col_idx].dropna()

        LA = node_df.loc[node_df["cleaned_nodes"].isin(subA_nodes), "corr_nod_dist"]
        LB = node_df.loc[node_df["cleaned_nodes"].isin(subB_nodes), "corr_nod_dist"]

        LA_sum = LA.sum()
        LB_sum = LB.sum()

        if LA_sum == 0:
            lri_values.append(SENTINEL)
        else:
            node_lri = np.log(0.004 * (LA_sum + LB_sum) * (LA_sum / LB_sum))
            lri_values.append(node_lri)

    return lri_values


# ── Per-cell processing ────────────────────────────────────────────────────────

def process_cell(file_handle):
    """
    Full ORI + LRI pipeline for a single cell.
    Returns a dict with max ORI, max LRI, max-node distances, and penalty values.
    Returns None if the file cannot be processed.
    """
    df       = pd.read_excel(file_handle, sheet_name="Nodes - Apical Dendrites")
    node_df  = parse_nodes(df)
    cleaned  = node_df["cleaned_nodes"].tolist()

    subA_df, subB_df = build_subbranch_dataframes(node_df, cleaned)

    subA_counts = subA_df.count(axis=0)
    subB_counts = subB_df.count(axis=0)
    ORI_series  = compute_ORI(subA_counts, subB_counts)

    lri_values  = compute_LRI_for_cell(subA_df, subB_df, node_df)

    # ── Extract max ORI ──────────────────────────────────────────────────────
    max_ori = ORI_series.max()

    if math.isnan(max_ori):
        ori_result = SENTINEL
        max_ori_dist = SENTINEL
        ori_penalty  = 0
    else:
        ori_node  = ORI_series[ORI_series == max_ori].index[0]
        ori_row   = node_df.loc[node_df["cleaned_nodes"] == ori_node, "node_dists"]
        max_ori_dist = ori_row.item() if not ori_row.empty else SENTINEL
        ori_result, ori_penalty = compute_distance_penalty(
            max_ori, max_ori_dist, DIST_PENALTY_THRESHOLD, DIST_PENALTY_RATE
        )

    # ── Extract max LRI ──────────────────────────────────────────────────────
    max_lri = max(lri_values)

    if max_lri == SENTINEL:
        lri_result   = SENTINEL
        max_lri_dist = SENTINEL
        lri_penalty  = 0
    else:
        lri_idx      = lri_values.index(max_lri)
        max_lri_dist = node_df.iloc[lri_idx, 2]
        lri_result, lri_penalty = compute_distance_penalty(
            max_lri, max_lri_dist, DIST_PENALTY_THRESHOLD, DIST_PENALTY_RATE
        )

    return {
        "ori":         ori_result,
        "lri":         lri_result,
        "ori_dist":    max_ori_dist,
        "lri_dist":    max_lri_dist,
        "ori_penalty": ori_penalty,
        "lri_penalty": lri_penalty,
    }


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main():
    os.chdir(DATA_DIR)

    morph_files = sorted(glob.glob("*branch.xlsx"))
    print(f"Found {len(morph_files)} cell files.")

    # Read genotype from each file's Neuron Summary sheet (row 8, col 0)
    genotypes = []
    for f in morph_files:
        summary = pd.read_excel(f, sheet_name="Neuron Summary")
        genotypes.append(summary.iloc[8, 0])

    # Process each cell
    results = []
    for f, geno in zip(morph_files, genotypes):
        print(f"  Processing: {f}")
        res = process_cell(f)
        res["cell"]     = f
        res["genotype"] = geno
        results.append(res)

    # Build results dataframe
    results_df = pd.DataFrame(results)
    results_df[results_df == SENTINEL] = np.nan

    output = results_df[["cell", "genotype", "ori", "lri", "lri_dist"]].rename(columns={
        "ori":     "Max ORI",
        "lri":     "Max LRI",
        "lri_dist": "Symm_node_dist",
    })

    print(f"\nProcessed {len(output)} cells.")
    print(output)

    output.to_excel("ORI_LRI_results.xlsx", index=False)
    print("Saved: ORI_LRI_results.xlsx")

    # ── Visualization: ORI vs LRI scatter by genotype ─────────────────────
    clean = output.dropna(subset=["Max ORI", "Max LRI"])
    fig, ax = plt.subplots(figsize=(6, 5))
    for geno, color in [("wt", "steelblue"), ("lis", "firebrick")]:
        sub = clean[clean["genotype"] == geno]
        ax.scatter(sub["Max ORI"], sub["Max LRI"], label=geno,
                   color=color, alpha=0.7, s=60, edgecolors="k", linewidths=0.5)
    ax.set_xlabel("Max ORI")
    ax.set_ylabel("Max LRI")
    ax.set_title("Apical Dendrite Complexity — ORI vs LRI")
    ax.legend()
    plt.tight_layout()
    plt.savefig("ORI_vs_LRI_scatter.png", dpi=300)
    plt.close()
    print("Saved: ORI_vs_LRI_scatter.png")

    # ── K-means clustering (2 clusters: simple vs complex) ────────────────
    for geno in ["wt", "lis"]:
        sub = clean[clean["genotype"] == geno].copy()
        if len(sub) < 2:
            continue
        features = sub[["Max ORI", "Max LRI"]].values
        km = KMeans(n_clusters=2, random_state=0, n_init=10)
        sub["cluster"] = km.fit_predict(features)
        print(f"\n{geno.upper()} cluster counts:")
        print(sub.groupby("cluster")[["Max ORI", "Max LRI"]].mean())


if __name__ == "__main__":
    main()
