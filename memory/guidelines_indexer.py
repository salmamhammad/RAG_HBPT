from datasets import load_dataset
from .chroma_manager import ChromaManager

def index_meditron_guidelines(chroma: ChromaManager, max_docs=1000):
    ds = load_dataset("epfl-llm/guidelines", split="train", streaming=True)
    docs, metas, ids = [], [], []
    
    for i, row in enumerate(ds):
        if i >= max_docs: break
        text = row.get("clean_text", "")
        if len(text) > 200:
            docs.append(text[:1500]) # Chunk
            metas.append({"source": row.get("source", "unknown"), "type": "guideline"})
            ids.append(f"guide_{i}")
            
    chroma.add_documents("guidelines", docs, metas, ids)