# memory/dataset_memory.py

from typing import List, Dict, Any
from .chroma_manager import ChromaManager

class DatasetMemory:
    def __init__(self, chroma_manager: ChromaManager):
        self.chroma = chroma_manager
        self.collection_name = "datasets"

    def add_dataset_knowledge(self, dataset_name: str, findings: List[str]):
        """
        findings: list of textual findings about this dataset.
        """
        documents = findings
        metadatas = [{"dataset": dataset_name} for _ in findings]
        ids = [f"{dataset_name}_{i}" for i in range(len(findings))]
        self.chroma.add_documents(self.collection_name, documents, metadatas, ids)

    def retrieve_dataset_findings(self, query: str, n_results: int = 5) -> List[Dict]:
        return self.chroma.query(self.collection_name, query, n_results)