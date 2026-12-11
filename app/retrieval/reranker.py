import math
import re
from typing import Protocol

from app.storage.interfaces import SearchHit


_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class Reranker(Protocol):
    """Cross-encoder reranking interface."""

    def rerank(self, query: str, hits: list[SearchHit], top_n: int) -> list[SearchHit]: ...


class HuggingFaceCrossEncoderReranker:
    """Cross-encoder reranker via sentence-transformers (e.g., ms-marco-MiniLM-L-6-v2, bge-reranker-v2-m3)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            try:
                # Prefer local HF cache first so queries skip Hub HTTP metadata checks.
                self._model = CrossEncoder(self.model_name, local_files_only=True)
            except Exception:
                self._model = CrossEncoder(self.model_name)
        return self._model

    def preload(self) -> None:
        self._get_model()

    def rerank(self, query: str, hits: list[SearchHit], top_n: int) -> list[SearchHit]:
        if not hits or top_n <= 0:
            return []
        model = self._get_model()
        pairs = [(query, h.content) for h in hits]
        raw_scores = model.predict(pairs, show_progress_bar=False)
        for hit, raw in zip(hits, raw_scores, strict=True):
            val = float(raw)
            hit.rerank_score = val if 0.0 <= val <= 1.0 else _sigmoid(val)
        return sorted(hits, key=lambda h: h.rerank_score, reverse=True)[:top_n]


class MockReranker:
    """Deterministic lexical overlap + RRF scorer for offline tests without HF weights."""

    def rerank(self, query: str, hits: list[SearchHit], top_n: int) -> list[SearchHit]:
        if not hits or top_n <= 0:
            return []
        q_tokens = set(_WORD_RE.findall(query.lower()))
        for hit in hits:
            d_tokens = set(_WORD_RE.findall(hit.content.lower()))
            overlap = (len(q_tokens & d_tokens) / len(q_tokens)) if q_tokens else 0.0
            # Blend token overlap with retrieval signals so out-of-domain queries fall below threshold.
            hit.rerank_score = min(1.0, 0.75 * overlap + 0.25 * max(hit.vector_score, 0.0))
        return sorted(hits, key=lambda h: h.rerank_score, reverse=True)[:top_n]
