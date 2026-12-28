# analytics/feature_importance.py
import time
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from typing import Dict, Any, Optional


def compute_feature_importance(df: pd.DataFrame,
                               target: str,
                               task: str = "regression",
                               max_rows: Optional[int] = 20_000,
                               n_estimators: int = 100,
                               n_jobs: Optional[int] = None) -> Dict[str, Any]:
    """
    Compute feature importance using Random Forest.

    Args:
        max_rows:     cap rows for speed
        n_estimators: number of trees
        n_jobs:       -1 = all cores; 1 = single-threaded (safer on Win11)
    """
    t0 = time.time()

    features = [c for c in df.columns if c != target]
    X = df[features].select_dtypes(include=np.number).dropna()
    if X.empty:
        return {"error": "No numeric features."}

    y = df.loc[X.index, target]

    if max_rows and len(X) > max_rows:
        print(f"    [rf] capping {len(X):,} → {max_rows:,} rows")
        sample_idx = X.sample(max_rows, random_state=42).index
        X = X.loc[sample_idx]
        y = y.loc[sample_idx]

    if task == "classification" and y.dtype == "object":
        y = LabelEncoder().fit_transform(y)

    Model = RandomForestClassifier if task == "classification" else RandomForestRegressor
    if n_jobs is None:
      
        n_jobs = 1 if os.name == "nt" else -1

    model = Model(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=n_jobs,
        verbose=1,         
    )

    print(f"    [rf] fitting {Model.__name__} "
          f"({n_estimators} trees, n_jobs={n_jobs}) on "
          f"{X.shape[0]:,} rows × {X.shape[1]} features")
    model.fit(X, y)
    print(f"    [rf] fit done in {time.time() - t0:.1f}s")

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    importance_dict = {
        features[idx]: float(importances[idx])
        for idx in indices
    }

    result = {
        "target": target,
        "task": task,
        "feature_importance": importance_dict,
        "top_features": [features[idx] for idx in indices[:5]],
        "n_estimators": n_estimators,
        "n_rows_used": int(X.shape[0]),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"    [rf] finished in {result['elapsed_sec']}s")
    return result