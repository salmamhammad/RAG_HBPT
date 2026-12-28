# memory/retrieval.py

from .chroma_manager import ChromaManager
from typing import List, Dict, Optional

class Retrieval:
    def __init__(self, chroma_manager: ChromaManager):
        self.chroma = chroma_manager

    def retrieve(self, query: str, collections: List[str], n_results: int = 5) -> Dict[str, List[Dict]]:
        """
        Query multiple collections and return results per collection.
        """
        results = {}
        for col in collections:
            results[col] = self.chroma.query(col, query, n_results)
        return results

    def retrieve_combined(self, query: str, collections: List[str], n_results: int = 5) -> List[Dict]:
        """
        Query multiple collections and combine results, sorted by score.
        """
        all_results = []
        for col in collections:
            items = self.chroma.query(col, query, n_results)
            for item in items:
                item['source_collection'] = col
                all_results.append(item)
        # Sort by score descending
        all_results.sort(key=lambda x: x['score'], reverse=True)
        return all_results[:n_results]