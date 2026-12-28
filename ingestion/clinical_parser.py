# ingestion/clinical_parser.py

import json
from typing import Dict, Any

class ClinicalParser:
    def parse(self, file_path: str, **kwargs) -> Dict[str, Any]:
        if file_path.endswith('.json'):
            with open(file_path, 'r') as f:
                data = json.load(f)
        else:
            # plain text
            with open(file_path, 'r') as f:
                text = f.read()
            data = {'text': text}
        return data
    
    
    
    
    