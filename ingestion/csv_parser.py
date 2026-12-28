# ingestion/csv_parser.py

import pandas as pd
import numpy as np
from typing import Dict, Any
from .schema_detector import SchemaDetector

class CSVParser:
    def __init__(self):
        self.schema_detector = SchemaDetector()

    def parse(self, file_path: str, **kwargs) -> Dict[str, Any]:
        # Read CSV/Excel
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_path)
        else:
            raise ValueError("Unsupported file format for CSV parser")

        # Detect schema
        schema = self.schema_detector.detect(df)

        # Convert to tensors (numeric arrays) and keep metadata
        result = {
            'dataframe': df, 
            'schema': schema,
            'features': {},   
        }

        for col, info in schema.items():
            col_data = df[col].values
            if info['type'] in ['continuous', 'ordinal']:
                result['features'][col] = col_data.astype(np.float32)
            elif info['type'] == 'categorical':
                # Encode as integers
                codes, uniques = pd.factorize(col_data)
                result['features'][col] = codes.astype(np.int64)
                result['schema'][col]['categories'] = uniques.tolist()
            elif info['type'] == 'text':
                result['features'][col] = col_data.astype(str)  
            # else: ignore

        return result
    
    
    