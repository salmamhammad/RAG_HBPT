# ingestion/fc_parser.py

import numpy as np
from scipy.io import loadmat
from typing import Dict, Any

class FCParser:
    def parse(self, file_path: str, **kwargs) -> Dict[str, Any]:
        # Assume .fc is a plain text matrix or .mat file
        if file_path.endswith('.mat'):
            mat = loadmat(file_path)
            # Assume the matrix is in a variable named 'fc' or similar
            key = kwargs.get('mat_key', 'fc')
            fc_matrix = mat[key]
        else:
            fc_matrix = np.loadtxt(file_path)

        return {
            'fc_matrix': fc_matrix,
            'shape': fc_matrix.shape,
        }
        
        
        