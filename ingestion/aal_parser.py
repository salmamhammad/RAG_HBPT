# ingestion/aal_parser.py

import nibabel as nib
import numpy as np
from typing import Dict, Any

class AALParser:
    def parse(self, file_path: str, **kwargs) -> Dict[str, Any]:
        # If NIfTI
        if file_path.endswith(('.nii', '.nii.gz')):
            img = nib.load(file_path)
            labels = img.get_fdata()
            # Return label map
            return {
                'aal_labels': labels,
                'affine': img.affine,
                'shape': labels.shape,
            }
        else:
            # Possibly a text file with region names and indices
            with open(file_path, 'r') as f:
                lines = f.readlines()
            # parse as needed
            return {'aal_regions': lines}
        