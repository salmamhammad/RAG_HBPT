# analytics/correlation.py

import pandas as pd
import numpy as np
from typing import Dict, Any

def compute_correlations(df: pd.DataFrame, method: str = 'pearson') -> Dict[str, Any]:
    """
    Compute pairwise correlation matrix for numeric columns.
    Returns a dict with 'method', 'matrix' (as list of dicts), and 'top_pairs' (top 5 absolute correlations).
    """
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.empty:
        return {'method': method, 'matrix': [], 'top_pairs': []}
    corr_matrix = numeric_df.corr(method=method)
    # Convert to list of dicts for JSON
    matrix = []
    for col in corr_matrix.columns:
        row = {'column': col}
        row.update({other: float(corr_matrix.loc[col, other]) for other in corr_matrix.columns})
        matrix.append(row)
    # Top correlations (excluding self)
    pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            val = corr_matrix.iloc[i, j]
            if not np.isnan(val):
                pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], val))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    top_pairs = [{'col1': p[0], 'col2': p[1], 'corr': float(p[2])} for p in pairs[:5]]
    return {'method': method, 'matrix': matrix, 'top_pairs': top_pairs}