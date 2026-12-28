# ingestion/loader.py

import os
import torch
import numpy as np
from typing import Dict, Any, Optional
from .nifti_parser import NiftiParser
from .fc_parser import FCParser
from .aal_parser import AALParser
from .clinical_parser import ClinicalParser
from .csv_parser import CSVParser
from .cleaner import Cleaner
from .normalizer import Normalizer
from .tokenizer import Tokenizer
from .cache_manager import CacheManager
from .feature_registry import FeatureRegistry

class DataLoader:
    def __init__(self, cache_dir: str = "./data/cache", model_path: str = "./models/Qwen3-8B"):
        self.cache_manager = CacheManager(cache_dir)
        self.feature_registry = FeatureRegistry()
        self.cleaner = Cleaner()
        self.normalizer = Normalizer()
        self.tokenizer = Tokenizer(model_name_or_path=model_path)

        self.parsers = {
            '.nii': NiftiParser(),
            '.nii.gz': NiftiParser(),
            '.fc': FCParser(),
            '.aal': AALParser(),
            '.csv': CSVParser(),
            '.xlsx': CSVParser(),
            '.json': ClinicalParser(),
            '.txt': ClinicalParser(),
        }

    def load(self, file_path: str, source_type: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        # Determine parser (unchanged)
        if source_type is None:
            ext = os.path.splitext(file_path)[1].lower()
            if ext == '.gz':
                ext = os.path.splitext(os.path.splitext(file_path)[0])[1].lower() + '.gz'
            parser = self.parsers.get(ext, None)
            if parser is None:
                raise ValueError(f"No parser registered for extension: {ext}")
        else:
            parser_map = {
                'nifti': NiftiParser,
                'fc': FCParser,
                'aal': AALParser,
                'clinical': ClinicalParser,
                'csv': CSVParser,
            }
            parser_class = parser_map.get(source_type.lower())
            if parser_class is None:
                raise ValueError(f"Unknown source_type: {source_type}")
            parser = parser_class()

        # Check cache
        cache_key = self.cache_manager.compute_key(file_path, kwargs)
        cached = self.cache_manager.load(cache_key)
        if cached is not None:
            return cached

        # Parse
        raw_data = parser.parse(file_path, **kwargs)
        cleaned_data = self.cleaner.clean(raw_data)
        normalized_data = self.normalizer.normalize(cleaned_data)

        # Tokenize
        tokenized_data = self.tokenizer.tokenize(normalized_data)

        # Convert to tensors (but keep all keys)
        tensors = self._to_tensors(tokenized_data)

        # Register features
        self.feature_registry.register(file_path, tensors)

        # Cache
        self.cache_manager.save(cache_key, tensors)

        return tensors

    def _to_tensors(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Recursively convert numeric lists/arrays to torch tensors.
        Non‑numeric values are kept as they are (copied) to preserve metadata.
        """
        tensor_dict = {}
        for key, val in data.items():
            if isinstance(val, (list, tuple)):
                # Try to convert to tensor; if fails, keep as list
                try:
                
                    tensor_val = torch.tensor(val, dtype=torch.float32)
                    tensor_dict[key] = tensor_val
                except (TypeError, ValueError):
                    # Not numeric, keep as is
                    tensor_dict[key] = val
            elif isinstance(val, np.ndarray):
                # Convert if numeric dtype; otherwise keep as ndarray (or convert to list?)
                if np.issubdtype(val.dtype, np.number):
                    tensor_dict[key] = torch.from_numpy(val).float()
                else:
                    # For string/object arrays, we may want to keep as list or leave as array
                    tensor_dict[key] = val  
            elif isinstance(val, (int, float)):
                tensor_dict[key] = torch.tensor([val], dtype=torch.float32)
            else:
                # For strings, dicts, etc. – keep as is
                tensor_dict[key] = val
        return tensor_dict
    
    
    