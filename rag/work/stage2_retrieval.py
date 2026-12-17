import json
import logging
import re
import time
import unicodedata
from collections import Counter
from threading import Lock
from unittest.mock import patch
from urllib.request import Request, urlopen

from app import app
from core.rag.datasource.retrieval_service import RetrievalService
from extensions.ext_database import db
from models import Dataset, Document

DATASET = "__DIFY_DATASET_320_ID__"


def evidence_text(value):
    value = unicodedata.normalize("NFKC", str(value)).replace("–", "-").replace("—", "-")
    normalized = re.sub(r"\s+", " ", value.casefold()).strip().replace("**", "").replace("`", "")
    return re.sub(r"^[-*+]\s+", "", normalized)


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def normalize(document, names):
    meta = document.metadata
    document_id = meta.get("document_id")
    match = re.search(r"dsid_[0-9a-f]{32}", names.get(document_id, ""))
    return {"segment_id": meta["doc_id"], "document_id": match.group() if match else document_id,
            "score": float(meta.get("score") or 0), "content": document.page_content}


def probe_branch(dataset_id, query, mode, depth, names, audit):
    started = time.monotonic()
    configured = dict(mode)
    method = configured.pop("name")
    documents = RetrievalService.retrieve(
        retrieval_method=method, dataset_id=dataset_id, query=query, top_k=depth,
        score_threshold=0.0, **configured,
    )
    rows = [normalize(document, names) for document in documents]
    if not 0 < len(rows) <= depth or len({row["segment_id"] for row in rows}) != len(rows):
        raise RuntimeError(f"{method} returned {len(rows)} rows with "
                           f"{len({row['segment_id'] for row in rows})} unique segment IDs")
    return {"candidates": rows, "elapsed_ms": (time.monotonic() - started) * 1000,
            "backend_calls": dict(audit)}


def fuse(branches):
    if len(branches) == 1:
        return branches[0]["candidates"]
    merged = {}
    for branch in branches:
        for rank, row in enumerate(branch["candidates"], 1):
            item = merged.setdefault(row["segment_id"], {**row, "rrf": 0.0})
            item["rrf"] += 1 / (60 + rank)
    return sorted(merged.values(), key=lambda row: (-row["rrf"], -row["score"], row["segment_id"]))


def rerank(query, selected, target):
    started = time.monotonic()
    request = Request(target, data=json.dumps({
        "query": query, "documents": [row["content"] for row in selected], "top_n": len(selected),
    }).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=20) as response:
        indices = [result["index"] for result in json.load(response)["results"]]
    if sorted(indices) != list(range(len(selected))):
        raise RuntimeError("Reranker response did not contain one score for every input segment")
    return [selected[i] for i in indices], (time.monotonic() - started) * 1000


def evaluate(question, input_branches, shape, target, ranking_cache):
    branches = input_branches[:shape["queries"]]
    fused = fuse(branches)
    selected = fused[:shape["pool"]]
    key = (shape["queries"], shape["pool"])
    if shape["rerank"] and key not in ranking_cache:
        ranking_cache[key] = rerank(question["question"], selected, target)
    ranked, rerank_ms = ranking_cache[key] if shape["rerank"] else (selected, 0.0)
    final = ranked[:shape["k"]]
    stages = {"recall": [row for branch in branches for row in branch["candidates"]],
              "fused": fused, "rerank_input": selected, "context": final}
    gold_docs = set(question["gold_document_ids"])
    quote_paths = []
    for evidence in question["gold_evidence"]:
        quote = evidence_text(evidence["quote"])
        quote_paths.append({
            "document_id": evidence["document_id"], "line": evidence["line"],
            **{key: [{"rank": rank, "segment_id": row["segment_id"]}
                     for rank, row in enumerate(rows, 1) if quote in evidence_text(row["content"])]
               for key, rows in stages.items()},
        })
    return {"recall_ms": sum(branch["elapsed_ms"] for branch in branches), "rerank_ms": rerank_ms,
            "counts": {key: len(rows) for key, rows in stages.items()},
            "document_hits": {key: len(gold_docs & {row["document_id"] for row in rows})
                              for key, rows in stages.items()},
            "document_target_count": len(gold_docs), "evidence": quote_paths,
            "final_ids": [row["segment_id"] for row in final],
            "context_chars": len("\n\n".join(row["content"] for row in final))}


def main(payload):
    logging.disable(logging.INFO)
    counts = Counter()
    lock = Lock()

    def track(method, name):
        def tracked(*args, **kwargs):
            with lock:
                counts[name] += 1
            return method(*args, **kwargs)
        return staticmethod(tracked)

    dataset_id = payload.get("dataset_id", DATASET)
    with app.app_context(), db.session() as session:
        dataset = session.get(Dataset, dataset_id)
        initial = dict(dataset.retrieval_model)
        names = dict(session.query(Document.id, Document.name).filter_by(dataset_id=dataset_id).all())
        weights = {"vector_setting": {"vector_weight": payload.get("vector_weight", 0.7),
                                      "embedding_model_name": dataset.embedding_model,
                                      "embedding_provider_name": dataset.embedding_model_provider},
                   "keyword_setting": {"keyword_weight": 1 - payload.get("vector_weight", 0.7)}}
        modes = {"semantic": {"name": "semantic_search"},
                 "hybrid": {"name": "hybrid_search", "reranking_mode": "weighted_score", "weights": weights}}
        emit({"kind": "metadata", "dataset": dataset_id, "document_count": len(names),
              "index": dataset.indexing_technique, "embedding": dataset.embedding_model,
              "fixed": initial, "mode": modes, "shapes": payload["shapes"]})

    with (
        app.app_context(),
        patch.object(RetrievalService, "embedding_search", track(RetrievalService.embedding_search, "vector")),
        patch.object(RetrievalService, "full_text_index_search",
                     track(RetrievalService.full_text_index_search, "fulltext")),
    ):
        for index, question in enumerate(payload["questions"]):
            order = list(payload["modes"])[::(-1 if index % 2 else 1)]
            for mode in order:
                branches = []
                for query in question["queries"][:max(shape["queries"] for shape in payload["shapes"].values())]:
                    counts.clear()
                    branch = probe_branch(dataset_id, query, modes[mode], 12, names, counts)
                    expected = {"vector": 1} if mode == "semantic" else {"vector": 1, "fulltext": 1}
                    if branch["backend_calls"] != expected:
                        raise RuntimeError(f"{mode} missing an expected retrieval channel: {branch['backend_calls']}")
                    branches.append(branch)
                ranking_cache = {}
                for label, shape in payload["shapes"].items():
                    score = evaluate(question, branches, shape, payload["reranker"], ranking_cache)
                    emit({"kind": "result", "question_id": question["question_id"],
                          "type": question["question_type"], "fact_id": question["fact_id"],
                          "parent_question_id": question["parent_question_id"], "method": mode, "shape": label,
                          "branches": [{"count": len(branch["candidates"]), "backend": branch["backend_calls"],
                                        "segment_ids": [row["segment_id"] for row in branch["candidates"]]}
                                       for branch in branches[:shape["queries"]]], **score})
    with app.app_context(), db.session() as session:
        if dict(session.get(Dataset, dataset_id).retrieval_model) != initial:
            raise RuntimeError("Dataset retrieval settings changed during the comparison")
    emit({"kind": "complete", "question_count": len(payload["questions"]), "unchanged_dataset": True})
