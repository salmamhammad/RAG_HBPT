# memory/rag_pipeline.py

from .chroma_manager import ChromaManager
from .retrieval import Retrieval
from typing import List, Dict, Optional
import json

class RAGPipeline:
    def __init__(self, chroma_manager: ChromaManager, llm=None):
        self.chroma = chroma_manager
        self.retriever = Retrieval(chroma_manager)
        self.llm = llm 

    def retrieve_context(self, query: str, collections: List[str] = ["datasets", "papers", "guidelines", "findings"],
                         n_results: int = 3) -> str:
        """
        Retrieve relevant documents and format as context string.
        """
        results = self.retriever.retrieve(query, collections, n_results)
        context_parts = []
        for col, items in results.items():
            if items:
                header = f"--- {col.upper()} ---"
                col_texts = []
                for i, item in enumerate(items):
                    doc_text = item['document']
                    metadata = item['metadata']
                    meta_str = json.dumps(metadata) if metadata else ''
                    col_texts.append(f"{i+1}. {doc_text} {meta_str}".strip())
                context_parts.append(header + "\n" + "\n".join(col_texts))
        return "\n\n".join(context_parts)

    def generate_prompt(self, query: str, context: str, system_prompt: Optional[str] = None) -> str:
        """
        Create a prompt that includes system instruction, context, and user query.
        """
        if system_prompt is None:
            system_prompt = (
                "You are a clinical AI assistant. Use the following retrieved knowledge to answer the question. "
                "If the knowledge does not contain relevant information, say so."
            )
        prompt = f"{system_prompt}\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
        return prompt

    def answer(self, query: str, collections: List[str] = None, n_results: int = 3) -> Dict:
        """
        Full RAG: retrieve, build prompt, and call LLM (if provided).
        """
        if collections is None:
            collections = ["datasets", "papers", "guidelines", "findings"]
        context = self.retrieve_context(query, collections, n_results)
        prompt = self.generate_prompt(query, context)
        answer = None
        if self.llm is not None:
            answer = self.llm(prompt)
        return {
            'query': query,
            'context': context,
            'prompt': prompt,
            'answer': answer
        }