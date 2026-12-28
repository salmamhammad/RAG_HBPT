# analytics/descriptive_stats.py

import pandas as pd
import numpy as np
from typing import Dict, Any

def compute_descriptive_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute descriptive statistics for all columns.
    Returns a dict with 'numeric' and 'categorical' sections.
    """
    stats = {}
    # Numeric columns
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        desc = df[numeric_cols].describe(percentiles=[0.25, 0.5, 0.75]).T
        # Add skewness and kurtosis
        skew = df[numeric_cols].skew()
        kurt = df[numeric_cols].kurtosis()
        missing = df[numeric_cols].isna().sum()
        stats['numeric'] = []
        for col in numeric_cols:
            stats['numeric'].append({
                'column': col,
                'count': int(desc.loc[col, 'count']),
                'mean': float(desc.loc[col, 'mean']),
                'std': float(desc.loc[col, 'std']),
                'min': float(desc.loc[col, 'min']),
                '25%': float(desc.loc[col, '25%']),
                '50%': float(desc.loc[col, '50%']),
                '75%': float(desc.loc[col, '75%']),
                'max': float(desc.loc[col, 'max']),
                'skew': float(skew[col]),
                'kurtosis': float(kurt[col]),
                'missing': int(missing[col])
            })
    # Categorical columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if cat_cols:
        stats['categorical'] = []
        for col in cat_cols:
            value_counts = df[col].value_counts(dropna=False).to_dict()
            stats['categorical'].append({
                'column': col,
                'unique': int(df[col].nunique()),
                'missing': int(df[col].isna().sum()),
                'mode': str(df[col].mode().iloc[0]) if not df[col].mode().empty else None,
                'value_counts': {str(k): int(v) for k, v in value_counts.items()}
            })
    return stats