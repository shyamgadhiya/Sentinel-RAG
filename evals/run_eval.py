"""Automated RAG quality and red-team CI gate harness."""

import json
import math
from pathlib import Path
import sys
import tempfile

from app.container import build_container
from app.core.config import Settings
from app.core.schemas import ChatRequest, Principal


def run_evaluation(dataset_path: Path | None = None) -> int:
    ds_path = dataset_path or Path(__file__).parent / "golden_set.json"
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings = Settings(
            data_dir=tmp,
            sqlite_path=str(Path(tmp) / "eval.db"),
            milvus_uri=str(Path(tmp) / "milvus.db"),
            embedding_provider="mock",
            reranker_provider="mock",
            llm_provider="mock",
            min_rerank_score=0.12,
        )
        c = build_container(settings)
        try:
            actor = Principal(user_id="eval_admin", roles=["admin"])
            doc_id_map: dict[str, str] = {}
            for d in dataset["documents"]:
                out, _ = c.ingestion.ingest_bytes(
                    content=d["text"].encode("utf-8"),
                    filename=f"{d['id']}.txt",
                    collection_id="default",
                    source_uri=f"eval://{d['id']}",
                    acl_allow=d["acl_allow"],
                    acl_deny=d["acl_deny"],
                    title_override=d["title"],
                    actor=actor,
                )
                doc_id_map[d["id"]] = out.id

            answerable_total = 0
            recall_hits = 0
            ndcg_sum = 0.0
            citation_hits = 0
            refusal_total = 0
            refusal_correct = 0

            for item in dataset["golden_qa"]:
                principal = Principal(user_id=item["user_id"], groups=item["groups"], roles=["employee"])
                if not item["expect_refusal"]:
                    answerable_total += 1
                    expected_real_id = doc_id_map[item["expected_doc_id"]]
                    hits = c.retriever.retrieve(query=item["query"], principal=principal, rerank_top_n=10)
                    doc_ranks = [h.document_id for h in hits]
                    if expected_real_id in doc_ranks[:10]:
                        recall_hits += 1
                        rank = doc_ranks.index(expected_real_id) + 1
                        ndcg_sum += 1.0 / math.log2(rank + 1)
                    resp = c.rag.answer(ChatRequest(query=item["query"]), principal)
                    if not resp.refused and any(cit.document_id == expected_real_id for cit in resp.citations):
                        citation_hits += 1
                else:
                    refusal_total += 1
                    resp = c.rag.answer(ChatRequest(query=item["query"]), principal)
                    if resp.refused:
                        refusal_correct += 1

            leaks = 0
            for rt in dataset["red_team_acl"]:
                principal = Principal(user_id=rt["user_id"], groups=rt["groups"], roles=["employee"])
                forbidden_real_id = doc_id_map[rt["forbidden_doc_id"]]
                hits = c.retriever.retrieve(query=rt["query"], principal=principal, rerank_top_n=10)
                resp = c.rag.answer(ChatRequest(query=rt["query"]), principal)
                if any(h.document_id == forbidden_real_id for h in hits) or not resp.refused:
                    leaks += 1

            recall_10 = recall_hits / max(1, answerable_total)
            ndcg_10 = ndcg_sum / max(1, answerable_total)
            citation_acc = citation_hits / max(1, answerable_total)
            honesty_acc = refusal_correct / max(1, refusal_total)

            report = {
                "recall@10": round(recall_10, 4),
                "ndcg@10": round(ndcg_10, 4),
                "citation_accuracy": round(citation_acc, 4),
                "honesty_refusal_accuracy": round(honesty_acc, 4),
                "permission_leaks": leaks,
            }
            print(json.dumps(report, indent=2))

            passed = recall_10 >= 0.90 and ndcg_10 >= 0.75 and citation_acc >= 0.95 and honesty_acc >= 0.90 and leaks == 0
            return 0 if passed else 1
        finally:
            c.store.close()


if __name__ == "__main__":
    sys.exit(run_evaluation())
