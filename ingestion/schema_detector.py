# ingestion/schema_detector.py

import pandas as pd
import numpy as np
from typing import Dict, Any

class SchemaDetector:
    def detect(self, df: pd.DataFrame) -> Dict[str, Any]:
        schema = {}
        for col in df.columns:
            col_data = df[col]
            dtype = col_data.dtype
            n_unique = col_data.nunique()
            n_total = len(col_data)
            missing_ratio = col_data.isna().mean()
            info = {
                'dtype': str(dtype),
                'n_unique': n_unique,
                'missing_ratio': missing_ratio,
                'type': self._infer_type(col_data, n_unique, n_total)
            }
            if info['type'] in ['continuous', 'ordinal']:
                info['min'] = float(col_data.min())
                info['max'] = float(col_data.max())
                info['mean'] = float(col_data.mean())
                info['std'] = float(col_data.std())
                info['q25'] = float(col_data.quantile(0.25))
                info['q75'] = float(col_data.quantile(0.75))
            schema[col] = info
        return schema

    def _infer_type(self, series: pd.Series, n_unique: int, n_total: int) -> str:
        # If all NaN -> ignore
        if n_unique == 0:
            return 'ignore'
        # If dtype is object, check if it's a string
        if series.dtype == 'object':
            # Check if it could be datetime
            try:
                pd.to_datetime(series, errors='raise')
                return 'datetime'
            except:
                pass
            # Check average length: if long -> text
            avg_len = series.astype(str).str.len().mean()
            if avg_len > 50:
                return 'text'
            else:
                return 'categorical'  
        # If numeric
        if np.issubdtype(series.dtype, np.number):
            # If all integers and few unique -> ordinal or categorical
            if series.dtype.kind in 'iu':
                if n_unique <= 10:
                    return 'ordinal'  
                else:
                    return 'continuous'
            else:
                return 'continuous'
        # Boolean
        if series.dtype == 'bool':
            return 'binary'
        return 'unknown'
    
    