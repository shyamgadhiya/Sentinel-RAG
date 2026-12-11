import hashlib
import re
from typing import Protocol

import numpy as np


_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


class Embedder(Protocol):
    """Swappable embedding interface (HuggingFace self-hosted or mock for offline tests)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HuggingFaceEmbedder:
    """Self-hosted CPU/GPU embedder via sentence-transformers (e.g., BAAI/bge-small-en-v1.5, BAAI/bge-m3)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                # Prefer local HF cache first so startup/queries skip slow Hub HTTP metadata checks.
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def preload(self) -> None:
        self._get_model()

    def _query_prefix(self) -> str:
        lower = self.model_name.lower()
        # English BGE v1.5 models use a retrieval query instruction prefix; BGE-M3 does not.
        if "bge-" in lower and "bge-m3" not in lower and "reranker" not in lower and "-en" in lower:
            return "Represent this sentence for searching relevant passages: "
        return ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vecs = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        prefixed = f"{self._query_prefix()}{text}"
        vec = model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32).tolist()


class MockEmbedder:
    """Deterministic local n-gram + token projection embedder for fast offline testing."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _encode_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        lower = text.lower()
        tokens = _WORD_RE.findall(lower)
        features = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                features.extend(tok[i : i + 3] for i in range(len(tok) - 2))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)
