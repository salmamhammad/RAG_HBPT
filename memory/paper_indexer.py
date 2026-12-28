# memory/paper_indexer.py

import uuid
from typing import List, Dict, Any
from .chroma_manager import ChromaManager

class PaperIndexer:
    def __init__(self, chroma_manager: ChromaManager):
        self.chroma = chroma_manager
        self.collection_name = "papers"

    def add_papers(self, papers: List[Dict[str, Any]]):
        documents = []
        metadatas = []
        ids = []
        for paper in papers:
            doc_text = f"{paper.get('title', '')}. {paper.get('abstract', '')}"
            documents.append(doc_text)
            meta = {k: v for k, v in paper.items() if k not in ['title', 'abstract', 'id']}
            metadatas.append(meta)
            ids.append(paper.get('id') or str(uuid.uuid4()))
        self.chroma.add_documents(self.collection_name, documents, metadatas, ids)

    def search_papers(self, query: str, n_results: int = 5) -> List[Dict]:
        return self.chroma.query(self.collection_name, query, n_results)