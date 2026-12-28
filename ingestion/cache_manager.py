# ingestion/cache_manager.py

import os
import hashlib
import torch
import pickle
from typing import Dict, Any, Optional

class CacheManager:
    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def compute_key(self, file_path: str, kwargs: Dict) -> str:
   
        content = f"{file_path}_{sorted(kwargs.items())}"
        return hashlib.md5(content.encode()).hexdigest()

    def load(self, key: str) -> Optional[Dict[str, Any]]:
        cache_path = os.path.join(self.cache_dir, f"{key}.pt")
        if os.path.exists(cache_path):
            try:
                return torch.load(cache_path, map_location='cpu')
            except:
                pass
        return None

    def save(self, key: str, data: Dict[str, Any]):
        cache_path = os.path.join(self.cache_dir, f"{key}.pt")
        torch.save(data, cache_path)
        
        
        