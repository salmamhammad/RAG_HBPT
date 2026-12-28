# memory/embedding_store.py
import os
import gc
import torch
from sentence_transformers import SentenceTransformer


# Named presets — selectable from config via `embedding_backend`
EMBEDDING_PRESETS = {
    "bge-small":  "BAAI/bge-small-en-v1.5",              
    "bge-base":   "BAAI/bge-base-en-v1.5",              
    "minilm":     "sentence-transformers/all-MiniLM-L6-v2",
    "qwen-0.6b":  "Qwen/Qwen3-Embedding-0.6B",
    "qwen-8b":    "./models/Qwen3-8B",                   
    "qwen-8b-hf": "Qwen/Qwen3-8B",                      
}


def _resolve_device(requested: str | None) -> str:
    """Turn a config value into a safe PyTorch device string."""
    has_cuda = torch.cuda.is_available()
    has_mps  = getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()

    if requested is None or requested == "auto":
        if has_cuda: return "cuda"
        if has_mps:  return "mps"
        return "cpu"

    if requested == "cuda" and not has_cuda:
        print("[EmbeddingStore] WARN: 'cuda' requested but torch has no CUDA. "
              "Falling back to CPU. Install CUDA torch to use GPU.")
        return "cpu"

    if requested == "mps" and not has_mps:
        print("[EmbeddingStore] WARN: 'mps' requested but not available. Falling back to CPU.")
        return "cpu"

    return requested


class EmbeddingStore:
    def __init__(self,
                 model_name: str = None,
                 device: str = None,
                 batch_size: int = 32,
                 max_seq_length: int = 256,
                 normalize: bool = True):
        if model_name is None:
            model_name = os.environ.get("EMBEDDING_MODEL", EMBEDDING_PRESETS["bge-small"])

        self._model_name     = model_name
        self.device          = _resolve_device(device)
        self.batch_size      = batch_size
        self.max_seq_length  = max_seq_length
        self.normalize       = normalize

        # Pre-flight VRAM check
        if self.device == "cuda":
            try:
                free_b, total_b = torch.cuda.mem_get_info()
                free_gb = free_b / (1024 ** 3)
                print(f"[EmbeddingStore] GPU free VRAM: {free_gb:.2f} / "
                      f"{total_b / (1024**3):.2f} GB")
                if "8B" in model_name and free_gb < 18:
                    print("[EmbeddingStore] WARN: 8B model + insufficient VRAM "
                          "→ falling back to CPU before load.")
                    self.device = "cpu"
            except Exception as e:
                print(f"[EmbeddingStore] mem_get_info failed: {e}")

        print(f"[EmbeddingStore] model={model_name} device={self.device} "
              f"batch={batch_size} max_seq_len={max_seq_length}")

        try:
            self.model = SentenceTransformer(model_name, device=self.device)
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            print(f"[EmbeddingStore] load failed on {self.device} ({e}); using CPU.")
            try:
                del self.model
            except Exception:
                pass
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            self.device = "cpu"
            self.model = SentenceTransformer(model_name, device="cpu")

        if max_seq_length:
            self.model.max_seq_length = max_seq_length

        dim_fn = getattr(self.model, "get_embedding_dimension",
                         self.model.get_sentence_embedding_dimension)
        self.embedding_dim = dim_fn()
        print(f"[EmbeddingStore] embedding_dim={self.embedding_dim}")

    def embed_texts(self, texts, show_progress=False):
        try:
            return self.model.encode(
                texts,
                batch_size=self.batch_size,
                device=self.device,
                convert_to_tensor=False,
                normalize_embeddings=self.normalize,
                show_progress_bar=show_progress,
            ).tolist()
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            print(f"[EmbeddingStore] OOM during encode ({e}); recovering on CPU.")

            # 1) free GPU state as much as possible, without assuming CUDA is healthy
            try:
                self.model = self.model.to("cpu")
            except Exception as e2:
                print(f"[EmbeddingStore] model.to('cpu') failed ({e2}); "
                      f"re-instantiating a fresh CPU model.")
               
                del self.model
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self._model_name, device="cpu")
                if self.max_seq_length:
                    self.model.max_seq_length = self.max_seq_length

            self.device = "cpu"

            # 2) retry with a smaller CPU batch
            return self.model.encode(
                texts,
                batch_size=max(4, self.batch_size // 4),
                device="cpu",
                convert_to_tensor=False,
                normalize_embeddings=self.normalize,
            ).tolist()

    def embed_text(self, text):
        return self.embed_texts([text])[0]