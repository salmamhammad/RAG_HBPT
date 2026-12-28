# ingestion/feature_registry.py

import json
import os
from typing import Dict, Any

class FeatureRegistry:
    def __init__(self, registry_path: str = "./data/feature_registry.json"):
        self.registry_path = registry_path
        self.registry = {}
        if os.path.exists(registry_path):
            with open(registry_path, 'r') as f:
                self.registry = json.load(f)

    def register(self, source: str, data: Dict[str, Any]):
        # Extract feature names and shapes
        features = {}
        for key, val in data.items():
            if hasattr(val, 'shape'):
                features[key] = list(val.shape)
            elif isinstance(val, dict):
                # recursively? For simplicity, just record keys
                features[key] = 'dict'
            else:
                features[key] = str(type(val))
        self.registry[source] = features
        self._save()

    def _save(self):
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2)
            
            
            