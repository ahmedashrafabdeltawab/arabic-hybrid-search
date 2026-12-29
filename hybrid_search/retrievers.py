"""The retrieval stages. Every ranking is a list of corpus row indices, best first."""

import hashlib
import os
from collections.abc import Callable
from pathlib import Path

import bm25s
import httpx
import numpy as np

from .data import DATA_DIR
from .fusion import reciprocal_rank_fusion

OLLAMA_URL = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
EMBEDDER = "bge-m3"
RERANKER = "BAAI/bge-reranker-v2-m3"


class BM25Retriever:
    def __init__(self, texts: list[str], tokenizer: Callable[[str], list[str]]):
        self.tokenizer = tokenizer
        self.index = bm25s.BM25(k1=1.5, b=0.75)
        self.index.index([tokenizer(t) for t in texts], show_progress=False)

    def search(self, query: str, k: int) -> list[int]:
        known = [t for t in self.tokenizer(query) if t in self.index.vocab_dict]
        if not known:
            return []
        docs, scores = self.index.retrieve([known], k=k, show_progress=False)
        return [int(d) for d, s in zip(docs[0], scores[0], strict=True) if s > 0]


class DenseRetriever:
    """Exact cosine search; approximate indexes are unnecessary at this corpus size."""

    def __init__(self, texts: list[str], cache_dir: Path = DATA_DIR):
        self.client = httpx.Client(base_url=OLLAMA_URL, timeout=300)
        digest = hashlib.sha256("\x00".join([EMBEDDER, *texts]).encode()).hexdigest()[:16]
        cache = cache_dir / f"embeddings-{digest}.npy"
        if cache.exists():
            self.embeddings = np.load(cache)
        else:
            self.embeddings = self._encode_corpus(texts)
            np.save(cache, self.embeddings)

    def _encode(self, texts: list[str]) -> np.ndarray:
        response = self.client.post(
            "/api/embed", json={"model": EMBEDDER, "input": texts, "keep_alive": "30m"}
        )
        response.raise_for_status()
        vectors = np.asarray(response.json()["embeddings"], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _encode_corpus(self, texts: list[str], batch: int = 64) -> np.ndarray:
        parts = []
        for start in range(0, len(texts), batch):
            parts.append(self._encode(texts[start : start + batch]))
            if start % (batch * 50) == 0:
                print(f"embedded {start + len(parts[-1])}/{len(texts)}", flush=True)
        return np.concatenate(parts)

    def search(self, query: str, k: int) -> list[int]:
        scores = self.embeddings @ self._encode([query])[0]
        top = np.argpartition(-scores, k)[:k] if k < len(scores) else np.arange(len(scores))
        return top[np.argsort(-scores[top])].tolist()


class Reranker:
    """Cross-encoder that reads the query and the passage together."""

    def __init__(self, texts: list[str]):
        # Imported here so that BM25 and dense search work without installing torch.
        import torch
        from sentence_transformers import CrossEncoder

        cuda = torch.cuda.is_available()
        self.texts = texts
        self.model = CrossEncoder(
            RERANKER,
            device="cuda" if cuda else "cpu",
            max_length=512,
            model_kwargs={"torch_dtype": torch.float16 if cuda else torch.float32},
        )

    def rerank(self, query: str, candidates: list[int]) -> list[int]:
        if not candidates:
            return []
        pairs = [(query, self.texts[i]) for i in candidates]
        scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False)
        return [candidates[i] for i in np.argsort(-scores, kind="stable")]


def hybrid(bm25: list[int], dense: list[int], dense_weight: float = 0.5) -> list[int]:
    return reciprocal_rank_fusion([bm25, dense], weights=[1 - dense_weight, dense_weight])
