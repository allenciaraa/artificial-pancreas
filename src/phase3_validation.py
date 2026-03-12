#!/usr/bin/env python3
"""
Phase 3: Cluster Validation
Clusters meal CGM data by carbohydrate bin and evaluates with SSE, entropy, and purity.

Pipeline:
  1. Extract meal windows and their carb amounts from InsulinData + CGMData
  2. Discretize carb amounts into bins of size 20 to form ground-truth cluster labels
  3. Extract features (shared with Phase 2)
  4. Cluster with KMeans and DBSCAN into n clusters
  5. Evaluate each with SSE, entropy, and purity
  6. Write a 1x6 Result.csv: [KM_SSE, DB_SSE, KM_Entropy, DB_Entropy, KM_Purity, DB_Purity]

"""

import math
import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from phase2_train import features_to_row, FEATURE_COLS

CGM_DATA_FILEPATH     = "../data/CGMData.csv"
INSULIN_DATA_FILEPATH = "../data/InsulinData.csv"
RESULTS_FILEPATH      = "../results/Phase3Results.csv"

MEAL_WINDOW_SAMPLES = 30  # 2h30m at 5-min intervals


# ── Binning ───────────────────────────────────────────────────────────────────

def calc_bins(carb_min, carb_max):
    """
    Discretize carb range into bins of size 20.
    Returns (n_bins, bin_edges) where bin_edges has n_bins+1 values.
    """
    n = math.ceil((carb_max - carb_min) / 20)
    edges = list(np.arange(carb_min, carb_min + (n + 1) * 20, 20))
    return n, edges


def assign_bin(carb_amount, bin_edges):
    """
    Assign a carb amount to a bin index (0-based).
    """
    for i in range(len(bin_edges) - 1):
        if carb_amount <= bin_edges[i + 1]:
            return i
    return len(bin_edges) - 2  # clamp to last bin


def find_next_meal_idx(df, start_idx):
    for i in range(start_idx + 1, len(df)):
        val = df.loc[i, 'BWZ Carb Input (grams)']
        if not pd.isna(val) and val != 0:
            return i
    return None


def get_meal_window(cgm_df, meal_start, meal_end):
    """
    Retrieve a meal CGM window. Returns None if sample count or NaN check fails.
    """
    mask = (cgm_df['Datetime'] >= meal_start) & (cgm_df['Datetime'] <= meal_end)
    window_df = cgm_df.loc[mask, 'Sensor Glucose (mg/dL)']

    if len(window_df) != MEAL_WINDOW_SAMPLES:
        return None
    if window_df.isnull().any():
        return None
    return window_df.tolist()


def extract_meal_dataset(insulin_df, cgm_df, bin_edges):
    """
    Walk through insulin data, extract valid meal windows and their bin labels.
    Returns (feature_df, ground_truth_labels).
    """
    feature_rows = []
    gt_labels    = []

    meal_idx = find_next_meal_idx(insulin_df, 0)

    while meal_idx is not None:
        meal_row  = insulin_df.iloc[meal_idx]
        meal_time = meal_row['Datetime']
        carb_amt  = meal_row['BWZ Carb Input (grams)']

        meal_start = meal_time - timedelta(minutes=30)
        meal_end   = meal_time + timedelta(hours=2)

        window = get_meal_window(cgm_df, meal_start, meal_end)
        if window is not None:
            ft = features_to_row(window)
            if ft is not None:
                feature_rows.append(ft)
                gt_labels.append(assign_bin(carb_amt, bin_edges))

        meal_idx = find_next_meal_idx(insulin_df, meal_idx)

    features_df = pd.DataFrame(feature_rows, columns=FEATURE_COLS)
    return features_df, np.array(gt_labels)


# ── DBSCAN parameter tuning ───────────────────────────────────────────────────

def estimate_dbscan_eps(X_scaled, n_clusters):
    """
    Estimate eps using the k-distance elbow method.
    k = n_clusters is a common heuristic. We find the 'elbow' in the
    sorted k-nearest-neighbor distances, which gives a principled eps
    rather than an arbitrary hardcoded value.
    """
    k = max(2, n_clusters)
    nbrs = NearestNeighbors(n_neighbors=k).fit(X_scaled)
    distances, _ = nbrs.kneighbors(X_scaled)
    k_distances = np.sort(distances[:, -1])

    # Find elbow: point of maximum curvature in the sorted distance curve
    diffs = np.diff(k_distances)
    elbow_idx = int(np.argmax(diffs))
    eps = float(k_distances[elbow_idx])

    # Ensure eps is reasonable — fallback to median if elbow is too small
    if eps < 0.1:
        eps = float(np.median(k_distances))

    return eps


# ── Clustering ────────────────────────────────────────────────────────────────

def run_kmeans(X_scaled, n):
    km = KMeans(n_clusters=n, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sse = float(km.inertia_)
    return sse, labels


def run_dbscan(X_scaled, n):
    """
    Run DBSCAN with principled eps from k-distance elbow method.
    Noise points (label == -1) are excluded from entropy/purity calculations.
    SSE for DBSCAN is computed manually from cluster centroids since DBSCAN
    has no inertia_ attribute.
    """
    eps = estimate_dbscan_eps(X_scaled, n)
    min_samples = max(2, n // 2)

    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_scaled)

    noise_mask = labels != -1
    n_noise = (~noise_mask).sum()
    if n_noise > 0:
        print(f"  DBSCAN: {n_noise} noise point(s) excluded from evaluation.")

    # Compute SSE from cluster centroids over non-noise points
    sse = 0.0
    unique_labels = set(labels[noise_mask])
    for lbl in unique_labels:
        cluster_pts = X_scaled[labels == lbl]
        centroid = cluster_pts.mean(axis=0)
        sse += float(((cluster_pts - centroid) ** 2).sum())

    return sse, labels


# ── Evaluation metrics ────────────────────────────────────────────────────────

def compute_entropy(cluster_labels, gt_labels):
    """
    Compute clustering entropy.

    For each cluster, compute the entropy of the ground-truth label
    distribution within that cluster. The overall entropy is the
    weighted average across clusters (excluding noise points, label == -1).

    Lower entropy = more pure clusters.
    """
    mask = cluster_labels != -1
    c_labels = cluster_labels[mask]
    g_labels = gt_labels[mask]

    total = len(c_labels)
    if total == 0:
        return 0.0

    entropy = 0.0
    for cluster in np.unique(c_labels):
        cluster_mask = c_labels == cluster
        cluster_gt   = g_labels[cluster_mask]
        cluster_size = len(cluster_gt)

        _, counts = np.unique(cluster_gt, return_counts=True)
        probs = counts / cluster_size

        cluster_entropy = -np.sum(probs * np.log2(probs + 1e-10))

        entropy += (cluster_size / total) * cluster_entropy

    return float(entropy)


def compute_purity(cluster_labels, gt_labels):
    """
    Compute clustering purity.

    For each cluster, find the majority ground-truth class.
    Purity = sum of majority class counts / total non-noise points.
    Higher purity = better alignment with ground truth.
    """
    mask = cluster_labels != -1
    c_labels = cluster_labels[mask]
    g_labels = gt_labels[mask]

    total = len(c_labels)
    if total == 0:
        return 0.0

    correct = 0
    for cluster in np.unique(c_labels):
        cluster_gt = g_labels[c_labels == cluster]
        # Count of the most common ground-truth label in this cluster
        _, counts = np.unique(cluster_gt, return_counts=True)
        correct += counts.max()

    return float(correct / total)


def print_results(n, km_sse, db_sse, km_entropy, db_entropy, km_purity, db_purity):
    print()
    print("─" * 50)
    print(f"Clustering Results  (n = {n} clusters)")
    print("─" * 50)
    print(f"{'Metric':<20} {'KMeans':>12} {'DBSCAN':>12}")
    print(f"{'SSE':<20} {km_sse:>12.3f} {db_sse:>12.3f}")
    print(f"{'Entropy':<20} {km_entropy:>12.3f} {db_entropy:>12.3f}")
    print(f"{'Purity':<20} {km_purity:>12.3f} {db_purity:>12.3f}")
    print("─" * 50)


def write_results(km_sse, db_sse, km_entropy, db_entropy, km_purity, db_purity, path):
    row = [km_sse, db_sse, km_entropy, db_entropy, km_purity, db_purity]
    pd.DataFrame([row]).to_csv(path, index=False, header=False)
    print(f"Results written to {path}")

def run():
    print("Loading data...")
    insulin_df = pd.read_csv(INSULIN_DATA_FILEPATH, low_memory=False)
    insulin_df['Datetime'] = pd.to_datetime(insulin_df['Date'] + ' ' + insulin_df['Time'])

    cgm_df = pd.read_csv(CGM_DATA_FILEPATH, low_memory=False)
    cgm_df['Datetime'] = pd.to_datetime(cgm_df['Date'] + ' ' + cgm_df['Time'])

    # Compute bin structure from carb range
    carb_col = insulin_df['BWZ Carb Input (grams)'].dropna()
    carb_col = carb_col[carb_col > 0]
    carb_min, carb_max = carb_col.min(), carb_col.max()
    n, bin_edges = calc_bins(carb_min, carb_max)
    print(f"Carb range: {carb_min}g – {carb_max}g  →  {n} bins of size 20g")

    print("Extracting meal features...")
    features_df, gt_labels = extract_meal_dataset(insulin_df, cgm_df, bin_edges)
    print(f"  Valid meal windows : {len(features_df)}")

    if len(features_df) == 0:
        print("ERROR: No valid meal windows found. Check data paths and format.")
        return

    # Scale features for KMeans and DBSCAN
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(features_df[FEATURE_COLS])

    print(f"\nRunning KMeans (n={n})...")
    km_sse, km_labels = run_kmeans(X_scaled, n)

    print(f"Running DBSCAN...")
    db_sse, db_labels = run_dbscan(X_scaled, n)

    print("\nComputing evaluation metrics...")
    km_entropy = compute_entropy(km_labels, gt_labels)
    db_entropy = compute_entropy(db_labels, gt_labels)
    km_purity  = compute_purity(km_labels,  gt_labels)
    db_purity  = compute_purity(db_labels,  gt_labels)

    print_results(n, km_sse, db_sse, km_entropy, db_entropy, km_purity, db_purity)
    write_results(km_sse, db_sse, km_entropy, db_entropy, km_purity, db_purity, RESULTS_FILEPATH)


if __name__ == '__main__':
    run()