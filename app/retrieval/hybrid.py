from app.core.schemas import Principal
from app.core.telemetry import traced_span
from app.retrieval.embeddings import Embedder
from app.retrieval.reranker import Reranker
from app.storage.interfaces import RAGStore, SearchHit


class HybridRetriever:
    """Runs ACL-filtered vector + BM25 search, Reciprocal Rank Fusion, and cross-encoder reranking."""

    def __init__(self, store: RAGStore, embedder: Embedder, reranker: Reranker):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    def retrieve(
        self,
        *,
        query: str,
        principal: Principal,
        collection_ids: list[str] | None = None,
        vector_top_k: int = 20,
        keyword_top_k: int = 20,
        rerank_top_n: int = 8,
        rrf_k: int = 60,
    ) -> list[SearchHit]:
        with traced_span("retrieval.hybrid", {"user_id": principal.user_id}):
            q_vec = self.embedder.embed_query(query)
            vec_hits = self.store.search_vector(
                query_embedding=q_vec,
                principal=principal,
                top_k=vector_top_k,
                collection_ids=collection_ids,
            )
            kw_hits = self.store.search_keyword(
                query=query,
                principal=principal,
                top_k=keyword_top_k,
                collection_ids=collection_ids,
            )

            fused_map: dict[str, SearchHit] = {}
            for rank, hit in enumerate(vec_hits, start=1):
                entry = fused_map.get(hit.chunk_id, hit)
                entry.vector_score = hit.vector_score
                entry.rrf_score += 1.0 / (rrf_k + rank)
                fused_map[hit.chunk_id] = entry

            for rank, hit in enumerate(kw_hits, start=1):
                entry = fused_map.get(hit.chunk_id, hit)
                entry.bm25_score = hit.bm25_score
                entry.rrf_score += 1.0 / (rrf_k + rank)
                fused_map[hit.chunk_id] = entry

            fused = sorted(fused_map.values(), key=lambda h: h.rrf_score, reverse=True)
            if not fused:
                return []

        with traced_span("retrieval.rerank", {"candidates": len(fused), "top_n": rerank_top_n}):
            candidates = fused[: max(rerank_top_n * 3, 20)]
            reranked = self.reranker.rerank(query, candidates, top_n=len(candidates))
            reranked.sort(
                key=lambda h: 0.70 * h.rerank_score + 0.30 * max(h.vector_score, 0.0),
                reverse=True,
            )
            return reranked[:rerank_top_n]
