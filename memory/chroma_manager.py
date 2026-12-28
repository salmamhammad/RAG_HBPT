# memory/chroma_manager.py
import gc
import uuid
import torch
import chromadb
try:
    from chromadb.errors import NotFoundError
except ImportError:
    try:
        from chromadb.errors import InvalidCollectionException as NotFoundError
    except ImportError:
        NotFoundError = Exception
from chromadb.config import Settings
from tqdm import tqdm
from typing import Optional

from .embedding_store import EmbeddingStore


class ChromaManager:
    def __init__(self,
                 persist_directory: str = "./data/chroma_db",
                 embedding_model: Optional[str] = None,
                 embedding_device: Optional[str] = None,
                 embedding_batch_size: int = 32,
                 embedding_max_seq_length: int = 256):
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymous_telemetry=False),
        )
        col = self.client.get_or_create_collection(
           name="csv_knowledge",
           metadata={"hnsw:space": "cosine"},  
         )
        print("count:", col.count())
        self.embedder = EmbeddingStore(
            model_name=embedding_model,
            device=embedding_device,
            batch_size=embedding_batch_size,
            max_seq_length=embedding_max_seq_length,
        )
        self.collections = {}

    def get_collection(self, collection_name: str):
        if collection_name not in self.collections:
            try:
                self.collections[collection_name] = self.client.get_collection(collection_name)
            except NotFoundError:
                self.collections[collection_name] = self.client.create_collection(collection_name)
        return self.collections[collection_name]

    def add_documents(self, collection_name, documents, metadatas=None, ids=None,
                      embed_batch_size: int = 256):
        """
        Insert documents in chunks with a visible tqdm progress bar.

        Args:
            embed_batch_size: how many docs are embedded per .encode() call
                              (also the granularity of the progress bar)
        """
        if not documents:
            return
        collection = self.get_collection(collection_name)
        if metadatas is None:
            metadatas = [{} for _ in documents]
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]

        total = len(documents)
        n_chunks = (total + embed_batch_size - 1) // embed_batch_size

        print(f"    [chroma] inserting {total:,} docs into '{collection_name}' "
              f"({n_chunks} chunks of {embed_batch_size})")

        bar = tqdm(
            range(0, total, embed_batch_size),
            desc=f"    [chroma] {collection_name}",
            unit="chunk",
            total=n_chunks,
        )
        for i in bar:
            end = min(i + embed_batch_size, total)
            chunk_docs = documents[i:end]
            chunk_meta = metadatas[i:end]
            chunk_ids = ids[i:end]

            embs = self.embedder.embed_texts(chunk_docs)
            collection.add(
                documents=chunk_docs,
                embeddings=embs,
                metadatas=chunk_meta,
                ids=chunk_ids,
            )
            count = collection.count()
            print(f"[chroma] {collection.name}: count={count} (expected {end}/{total})")
            bar.set_postfix({
                "inserted": f"{end}/{total}",
                "device": self.embedder.device,
            })

            # free GPU memory between chunks
            if self.embedder.device == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            gc.collect()

        bar.close()
        print(f"    [chroma] ✓ {total:,} docs in '{collection_name}'")

    def query(self, collection_name, query_text, n_results=5):
        collection = self.get_collection(collection_name)
        q_emb = self.embedder.embed_text(query_text)
        res = collection.query(
            query_embeddings=[q_emb],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"document": d, "metadata": m, "score": 1.0 - s}
            for d, m, s in zip(res["documents"][0],
                               res["metadatas"][0],
                               res["distances"][0])
        ]

    def delete_collection(self, collection_name):
        try:
            self.client.delete_collection(collection_name)
            self.collections.pop(collection_name, None)
        except NotFoundError:
            pass

    def close(self):
        self.collections.clear()
        self.client = None
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        gc.collect()