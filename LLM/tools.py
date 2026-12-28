# LLM/tools.py

import re
from typing import Any, Dict, Optional

def extract_number_from_text(text: str, pattern: str = r'(\d+\.?\d*)') -> Optional[float]:
    """Extract first floating-point number from text."""
    match = re.search(pattern, text)
    if match:
        return float(match.group(1))
    return None

def format_embedding_for_prompt(embedding: Any, max_dims: int = 10) -> str:
    """Shorten embedding vector for prompt."""
    if hasattr(embedding, 'shape'):
        # If it's a torch tensor or numpy array
        arr = embedding.flatten().tolist()
        if len(arr) > max_dims:
            return f"Embedding (first {max_dims} dims): {arr[:max_dims]} ... (total {len(arr)} dims)"
        else:
            return f"Embedding: {arr}"
    return str(embedding)

def combine_patient_data(patient_embedding, response: float, cate: float, analytics: Dict,
                         retrieved_papers: list, embedding_summary: str = None) -> Dict:
    """Build a unified patient_data dict for prompt building."""
    data = {
        'embedding_summary': embedding_summary or format_embedding_for_prompt(patient_embedding, 5),
        'response': response,
        'cate': cate,
        'analytics': analytics,
        'retrieved_papers': retrieved_papers
    }
    return data