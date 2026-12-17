import json
import re
import sys
import time
import uuid

import requests
from app import app
from core.app.entities.app_invoke_entities import UserFrom
from core.rag.retrieval.dataset_retrieval import DatasetRetrieval
from extensions.ext_database import db
from models import Dataset, Document

RETRIEVAL_SERVICE = DatasetRetrieval._retriever.__globals__["RetrievalService"]
DOCUMENT_NAMES = {}


def normalize(document, rank):
    metadata = document.metadata or {}
    document_name = DOCUMENT_NAMES.get(metadata.get("document_id")) or metadata.get("title") or metadata.get("document_name") or ""
    source_match = re.search(r"dsid_[0-9a-f]{32}", document_name)
    return {
        "position": rank,
        "document_id": source_match.group(0) if source_match else metadata.get("document_id"),
        "dify_document_id": metadata.get("document_id"),
        "document_name": document_name,
        "segment_id": metadata.get("doc_id"),
        "segment_position": metadata.get("position"),
        "score": metadata.get("score"),
        "content": document.page_content,
        "source": {"doc_id": metadata.get("doc_id"), "document_id": metadata.get("document_id"), "title": document_name, "score": metadata.get("score")},
    }


def retrieve(query, dataset, method):
    started = time.perf_counter()
    documents = RETRIEVAL_SERVICE.retrieve(
        retrieval_method=method,
        dataset_id=dataset.id,
        query=query,
        top_k=12,
        score_threshold=0.0,
        reranking_model=None,
        document_ids_filter=None,
    )
    elapsed = (time.perf_counter() - started) * 1000
    return [normalize(document, index + 1) for index, document in enumerate(documents)], elapsed


def rerank(query, documents):
    started = time.perf_counter()
    response = requests.post(
        "http://enterprise-rag-rerank:8002/v1/rerank",
        json={"query": query, "documents": [row["content"] for row in documents], "top_n": len(documents)},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    elapsed = (time.perf_counter() - started) * 1000
    ordered = []
    for item in payload["results"]:
        row = dict(documents[item["index"]])
        row["score"] = item["relevance_score"]
        ordered.append(row)
    return ordered, elapsed, payload


def merge(lists):
    started = time.perf_counter()
    if len(lists) == 1:
        return lists[0], (time.perf_counter() - started) * 1000
    merged = {}
    for result in lists:
        for rank, row in enumerate(result, 1):
            key = row["segment_id"]
            if key not in merged:
                merged[key] = {"row": dict(row), "rrf": 0.0, "ranks": []}
            merged[key]["rrf"] += 1 / (60 + rank)
            merged[key]["ranks"].append(rank)
    rows = []
    for value in merged.values():
        row = value["row"]
        row["rrf_score"] = value["rrf"]
        row["rrf_ranks"] = value["ranks"]
        rows.append(row)
    rows.sort(key=lambda row: (-row["rrf_score"], -(row["score"] or 0), row["segment_id"] or ""))
    return rows, (time.perf_counter() - started) * 1000


def main():
    payload = json.loads(open("/tmp/semantic-input.json", encoding="utf-8").read())
    with app.app_context(), db.session() as session:
        dataset = session.get(Dataset, payload["dataset_id"])
        if dataset is None:
            raise RuntimeError("Dataset not found")
        DOCUMENT_NAMES.update({row.id: row.name for row in session.query(Document).filter(Document.dataset_id == dataset.id).all()})
        for question in payload["questions"]:
            for mode in ("original", "single", "multi"):
                queries = {
                    "original": [question["question"]],
                    "single": [question["single_query"]],
                    "multi": question["multi_queries"],
                }[mode]
                lists = []
                vector_ms = 0.0
                raw_queries = []
                for query in queries:
                    rows, elapsed = retrieve(query, dataset, payload["search_method"])
                    lists.append(rows)
                    vector_ms += elapsed
                    raw_queries.append({"query": query, "candidate_count": len(rows), "segment_ids": [row["segment_id"] for row in rows], "scores": [row["score"] for row in rows], "elapsed_ms": elapsed})
                merged, merge_ms = merge(lists)
                for rerank_enabled in (False, True):
                    final_query = question["single_query"] if mode == "single" else question["question"]
                    rerank_ms = 0.0
                    rerank_payload = None
                    if rerank_enabled:
                        final, rerank_ms, rerank_payload = rerank(final_query, merged[:12])
                    else:
                        final = merged
                    final = final[:payload["final_k"]]
                    for index, row in enumerate(final, 1):
                        row["position"] = index
                    context = "\n\n".join(row["content"] for row in final)
                    retrieval_ms = vector_ms + merge_ms + rerank_ms
                    rewrite_ms = question["rewrite_ms"].get(mode, 0.0)
                    record = {
                        "measurement": "direct Dify RetrievalService plus custom RRF and optional CPU reranker",
                        "request_id": "semantic-" + uuid.uuid4().hex,
                        "config_id": f"{payload['config_id'].removesuffix('-semantic')}-{mode}-r{1 if rerank_enabled else 0}",
                        "phase": "semantic-retrieval",
                        "question_id": question["question_id"],
                        "question_type": question["question_type"],
                        "split": question["split"],
                        "fact_id": question["fact_id"],
                        "parent_question_id": question.get("parent_question_id"),
                        "original_question": question["question"],
                        "query_mode": mode,
                        "queries": queries,
                        "reranker_enabled": rerank_enabled,
                        "search_method": payload["search_method"],
                        "final_k": payload["final_k"],
                        "candidate_pool_per_query": 12,
                        "merged_candidate_count": len(merged),
                        "raw_queries": raw_queries,
                        "ordered_segments": final,
                        "context": context,
                        "context_token_count": None,
                        "context_character_count": len(context),
                        "vector_calls": len(lists),
                        "rerank_calls": int(rerank_enabled),
                        "vector_ms": vector_ms,
                        "merge_ms": merge_ms,
                        "rerank_ms": rerank_ms,
                        "retrieval_ms": retrieval_ms,
                        "rewrite_ms": rewrite_ms,
                        "semantic_complete_ms": retrieval_ms + rewrite_ms,
                        "rerank_response": rerank_payload,
                    }
                    print("RECORD " + json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
