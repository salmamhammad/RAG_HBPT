# analytics/dataframe_profiler.py

import pandas as pd
import numpy as np
from typing import Dict, Any

def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Basic DataFrame profiling: rows, columns, missing, duplicates, data types.
    """
    profile = {
        'rows': int(len(df)),
        'columns': int(len(df.columns)),
        'column_names': df.columns.tolist(),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
        'missing_values': {col: int(df[col].isna().sum()) for col in df.columns},
        'duplicate_rows': int(df.duplicated().sum()),
        'memory_usage': float(df.memory_usage(deep=True).sum() / 1024**2)  # MB
    }
    # Count of numeric/categorical/other
    numeric_count = df.select_dtypes(include=np.number).shape[1]
    categorical_count = df.select_dtypes(include=['object', 'category']).shape[1]
    other_count = len(df.columns) - numeric_count - categorical_count
    profile['numeric_columns'] = numeric_count
    profile['categorical_columns'] = categorical_count
    profile['other_columns'] = other_count
    return profile