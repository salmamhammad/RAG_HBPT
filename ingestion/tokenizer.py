# ingestion/tokenizer.py

from transformers import AutoTokenizer
import torch
from typing import Dict, Any, Optional
import numpy as np
class Tokenizer:
    def __init__(self, model_name_or_path: str = "./models/Qwen3-8B", max_length: int = 512):
        """
        Initialize tokenizer from a local model directory.
        Args:
            model_name_or_path: Path to local Qwen model (or HF hub name)
            max_length: Maximum sequence length for tokenization
        """
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True   
        )
        self.max_length = max_length

    def tokenize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        # Tokenize text fields as before...
        if 'features' in data:
            for col, val in data['features'].items():
                if isinstance(val, np.ndarray) and val.dtype == 'object': 
                    tokens = []
                    for text in val:
                        if isinstance(text, str):
                            encoded = self.tokenizer(
                                text,
                                truncation=True,
                                padding='max_length',
                                max_length=self.max_length,
                                return_tensors='pt'
                            )
                            tokens.append(encoded['input_ids'].squeeze(0))
                    if tokens:
                        data['features'][col + '_tokens'] = torch.stack(tokens)
        if 'text' in data and isinstance(data['text'], str):
            encoded = self.tokenizer(
                data['text'],
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            data['text_tokens'] = encoded['input_ids'].squeeze(0)
        return data
    
    