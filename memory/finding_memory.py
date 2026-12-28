# memory/finding_memory.py

from typing import List, Dict, Any
from .chroma_manager import ChromaManager
import uuid

class FindingMemory:
    def __init__(self, chroma_manager: ChromaManager):
        self.chroma = chroma_manager
        self.collection_name = "findings"

    def add_finding(self, finding_text: str, metadata: Dict[str, Any] = None):
        """
        Add a single finding.
        metadata can include patient_id, timestamp, cate_value, etc.
        """
        if metadata is None:
            metadata = {}
        doc_id = str(uuid.uuid4())
        self.chroma.add_documents(self.collection_name, [finding_text], [metadata], [doc_id])

    def add_findings(self, findings: List[str], metadatas: List[Dict[str, Any]] = None):
        if metadatas is None:
            metadatas = [{} for _ in findings]
        ids = [str(uuid.uuid4()) for _ in findings]
        self.chroma.add_documents(self.collection_name, findings, metadatas, ids)

    def retrieve_findings(self, query: str, n_results: int = 5) -> List[Dict]:
        return self.chroma.query(self.collection_name, query, n_results)