# langgraph/utils.py
import os
import yaml

def get_model_path() -> str:
    config_path = os.path.join("configs", "model.yaml")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config.get('model', {}).get('path', './models/Qwen3-8B')
    return './models/Qwen3-8B'