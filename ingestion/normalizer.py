# ingestion/normalizer.py

import numpy as np
from typing import Dict, Any

class Normalizer:
    def __init__(self, method: str = 'standard'):
        self.method = method
        self.params = {} 

    def normalize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if 'features' in data:
            for col, arr in data['features'].items():
                if isinstance(arr, np.ndarray) and arr.dtype.kind in 'fiu':
                    if self.method == 'standard':
                        mean = np.mean(arr)
                        std = np.std(arr)
                        if std > 0:
                            arr = (arr - mean) / std
                        else:
                            arr = arr - mean
                        self.params[col] = {'mean': mean, 'std': std}
                    elif self.method == 'minmax':
                        min_val = np.min(arr)
                        max_val = np.max(arr)
                        if max_val > min_val:
                            arr = (arr - min_val) / (max_val - min_val)
                        else:
                            arr = arr - min_val
                        self.params[col] = {'min': min_val, 'max': max_val}
                    data['features'][col] = arr
        return data
    
    