# ingestion/nifti_parser.py

import nibabel as nib
import numpy as np
from typing import Dict, Any

class NiftiParser:
    def parse(self, file_path: str, **kwargs) -> Dict[str, Any]:
        img = nib.load(file_path)
        data = img.get_fdata()  
        header = img.header
        affine = img.affine

        # Optionally apply preprocessing (e.g., resampling) via kwargs
        if kwargs.get('resample_to_mm', None):
            pass

        return {
            'image': data,
            'affine': affine,
            'shape': data.shape,
            'dtype': str(data.dtype),
            'header': dict(header),
        }
        
        