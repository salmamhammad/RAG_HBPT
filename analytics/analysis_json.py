# analytics/analysis_json.py

import pandas as pd
import numpy as np
import json
import time

from typing import Dict, Any, Optional
from .descriptive_stats import compute_descriptive_stats
from .correlation import compute_correlations
from .hypothesis_testing import run_hypothesis_tests
from .regression import run_linear_regression
from .clustering import run_kmeans
from .survival import run_survival_analysis
from .feature_importance import compute_feature_importance
from .dataframe_profiler import profile_dataframe

def convert_to_json_serializable(obj):
    """Recursively convert numpy/pandas types to Python native types."""
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Series):
        return obj.to_dict()
    elif isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(v) for v in obj]
    elif isinstance(obj, (bool, int, float, str)):
        return obj
    else:
        # For any other object, try to convert to string or handle
        return str(obj) if hasattr(obj, '__dict__') else obj
def _step(name, fn, *args, **kwargs):
    """Run one Phase-5 sub-analysis with timing + progress output."""
    print(f"    [phase5] {name} ... ", end="", flush=True)
    t0 = time.time()
    try:
        result = fn(*args, **kwargs)
        print(f"done in {time.time() - t0:.1f}s")
        return result
    except Exception as e:
        print(f"FAILED after {time.time() - t0:.1f}s: {e}")
        return {"error": str(e)}
def generate_analysis_json(df: pd.DataFrame,
                           target_col: str = None,
                           group_col: str = None,
                           time_col: str = None,
                           event_col: str = None,
                           n_clusters: int = 3,
                           max_rows_for_analytics: int = None) -> Dict[str, Any]:

    if max_rows_for_analytics and len(df) > max_rows_for_analytics:
        print(f"    [phase5] capping to {max_rows_for_analytics} rows "
              f"(had {len(df)}) for speed")
        df = df.sample(max_rows_for_analytics, random_state=42).reset_index(drop=True)

    print(f"    [phase5] starting analytics on {len(df):,} rows × {len(df.columns)} cols")

    analysis = {}

    analysis['profile'] = _step("profile_dataframe",
                                profile_dataframe, df)
    analysis['descriptive_stats'] = _step("compute_descriptive_stats",
                                         compute_descriptive_stats, df)
    analysis['correlations'] = _step("compute_correlations",
                                     compute_correlations, df)

    if group_col and target_col:
        analysis['hypothesis_tests'] = _step("run_hypothesis_tests (grouped)",
                                             run_hypothesis_tests,
                                             df, group_col, target_col)
    else:
        analysis['hypothesis_tests'] = _step("run_hypothesis_tests (basic)",
                                             run_hypothesis_tests, df)

    numeric_cols = df.select_dtypes(include="number").columns
    if target_col and target_col in numeric_cols:
        analysis['regression'] = _step("run_linear_regression",
                                       run_linear_regression, df, target_col)

    analysis['clustering'] = _step("run_kmeans",
                                   run_kmeans, df, n_clusters=n_clusters)

    if time_col and event_col:
        analysis['survival'] = _step("run_survival_analysis",
                                     run_survival_analysis,
                                     df, time_col, event_col)

    if target_col and target_col in df.columns:
        task = 'regression' if df[target_col].dtype in ['int64', 'float64'] else 'classification'
        analysis['feature_importance'] = _step(f"compute_feature_importance ({task})",
                                               compute_feature_importance,
                                               df, target_col, task)

    analysis['summary'] = {
        'total_rows':     len(df),
        'total_columns':  len(df.columns),
        'numeric_features':    len(df.select_dtypes(include='number').columns),
        'categorical_features': len(df.select_dtypes(include=['object', 'category']).columns),
        'missing_cells':       int(df.isna().sum().sum()),
        'missing_percentage':  float(df.isna().sum().sum() / df.size * 100),
    }

    print("    [phase5] serializing to JSON ... ", end="", flush=True)
    t0 = time.time()
    analysis = convert_to_json_serializable(analysis)
    print(f"done in {time.time() - t0:.1f}s")

    return analysis

def save_analysis_json(df: pd.DataFrame, output_path: str, **kwargs) -> None:
    """
    Generate and save analysis JSON to file.
    """
    analysis = generate_analysis_json(df, **kwargs)
    with open(output_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    return analysis