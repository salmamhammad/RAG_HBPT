# phase5_analytics/clustering.py
import time
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from typing import Dict, Any, Optional


def run_kmeans(df: pd.DataFrame,
               n_clusters: int = 3,
               features: Optional[list] = None,
               max_rows: Optional[int] = 20_000) -> Dict[str, Any]:
    """
    Apply KMeans clustering on numeric features.

    Args:
        n_clusters: number of clusters to fit (also the ceiling for auto-tuning)
        features:   explicit column list; None = all numeric
        max_rows:   optional row cap for speed (20K is plenty for centroids)
    """
    t0 = time.time()

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if features is None:
        features = numeric_cols
    # keep only numeric features that actually exist
    features = [f for f in features if f in numeric_cols]
    if not features:
        return {'error': 'No numeric data for clustering.'}

    data = df[features].dropna()
    if data.empty:
        return {'error': 'No numeric data for clustering.'}

    if max_rows and len(data) > max_rows:
        print(f"    [kmeans] capping {len(data):,} → {max_rows:,} rows")
        data = data.sample(max_rows, random_state=42).reset_index(drop=True)

    print(f"    [kmeans] scaling {len(data):,} rows × {len(features)} features ...",
          end="", flush=True)
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    print(f" done in {time.time() - t0:.1f}s")

    k_lo, k_hi = 2, min(max(n_clusters + 2, n_clusters), 10)
    best_km, best_inertia, best_k = None, float("inf"), n_clusters

    ks = list(range(k_lo, k_hi + 1))
    print(f"    [kmeans] trying k in {ks} ...", end="", flush=True)
    t_k = time.time()
    for k in tqdm(ks, desc="    [kmeans] k", leave=False, unit="fit"):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled_data)
        if km.inertia_ < best_inertia:
            best_inertia, best_km, best_k = km.inertia_, km, k
    print(f" chose k={best_k} in {time.time() - t_k:.1f}s")

    print(f"    [kmeans] final fit with k={n_clusters} ...", end="", flush=True)
    t_final = time.time()
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_data)
    print(f" done in {time.time() - t_final:.1f}s")

    df_clust = data.copy()
    df_clust["cluster"] = labels

    centers_scaled = kmeans.cluster_centers_
    centers_orig = scaler.inverse_transform(centers_scaled)

    cluster_means = df_clust.groupby("cluster").mean().to_dict(orient="index")
    cluster_sizes = df_clust["cluster"].value_counts().to_dict()

    results = {
        "n_clusters": n_clusters,
        "best_k_from_tuning": best_k,
        "features": features,
        "cluster_sizes": {int(k): int(v) for k, v in cluster_sizes.items()},
        "centers": {
            int(i): {col: float(centers_orig[i, j]) for j, col in enumerate(features)}
            for i in range(n_clusters)
        },
        "cluster_means": {
            int(k): {col: float(v) for col, v in cluster_means[k].items() if col != "cluster"}
            for k in cluster_means
        },
        "inertia": float(kmeans.inertia_),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"    [kmeans] finished in {results['elapsed_sec']}s")
    return results