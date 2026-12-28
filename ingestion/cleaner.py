# ingestion/cleaner.py

import numpy as np
from typing import Dict, Any

class Cleaner:
    def clean(self, data: Dict[str, Any]) -> Dict[str, Any]:
        # Work on data['features'] if present (for tabular data)
        if 'features' in data:
            for col, arr in data['features'].items():
                if isinstance(arr, np.ndarray) and arr.dtype.kind in 'fiu':
                    # Missing value imputation: replace NaN with median
                    if np.isnan(arr).any():
                        median = np.nanmedian(arr)
                        arr = np.nan_to_num(arr, nan=median)
                    # Outlier detection (optional): cap at 3 std
                    # Could be made configurable
                    mean = np.mean(arr)
                    std = np.std(arr)
                    if std > 0:
                        lower = mean - 3*std
                        upper = mean + 3*std
                        arr = np.clip(arr, lower, upper)
                    data['features'][col] = arr
        # For images, we might skip cleaning or apply different methods
        return data
    
    