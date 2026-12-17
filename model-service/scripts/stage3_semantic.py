import hashlib
import json
import re
import time
import uuid

import requests

from request_deadline import HardDeadlineExceeded, RequestCancelled, RequestDeadline
from rewrite_all import MULTI_PROMPT

DATASET_ID = "__DIFY_DATASET_320_ID__"


class SemanticClient:
    def __init__(self, gateway_url, rerank_url, vllm_url="http://127.0.0.1:8000", hard_timeout=90,
                 *, dataset_id=DATASET_ID, rewrite=True, rerank=True):
        self.gateway_url = gateway_url
        self.rerank_url = rerank_url
        self.vllm_url = vllm_url
        self.hard_timeout = hard_timeout
        self.dataset_id = dataset_id
        self.rewrite = rewrite
        self.rerank = rerank

    def prepare(self, question, deadline=None, stop_event=None):
        started = time.perf_counter()
        absolute_deadline = started + self.hard_timeout if deadline is None else deadline
        deadline_watch = RequestDeadline(absolute_deadline, stop_event)
        request_id = uuid.uuid4().hex
        raw_queries = []
        queries = []
        stage = "rewrite"
        rewrite_calls = 0
        rewrite_response = None
        rewrite_error = None
        rewrite_ms = None
        vector_ms = 0.0
        merge_ms = None
        rerank_ms = None
        gateway_peak = 0

        def post_json(session, url, payload, connect_timeout, headers=None):
            deadline_watch.check()
            response = session.post(
                url, json=payload, headers=headers,
                timeout=(min(connect_timeout, deadline_watch.remaining()), deadline_watch.remaining()),
                stream=True,
            )
            deadline_watch.register(response)
            try:
                response.raise_for_status()
                value = response.json()
                deadline_watch.check()
                return value
            finally:
                response.close()

        try:
            with requests.Session() as session:
                deadline_watch.register(session)
                session.trust_env = False
                rewrite_started = time.perf_counter()
                try:
                    content = ""
                    if self.rewrite:
                        rewrite_calls += 1
                        rewrite_response = post_json(session, self.vllm_url + "/v1/chat/completions", {
                            "model": "qwen3-1.7B",
                            "messages": [{"role": "system", "content": MULTI_PROMPT}, {"role": "user", "content": question["question"]}],
                            "temperature": 0.0,
                            "max_tokens": 128,
                            "stream": False,
                        }, 10)
                        content = rewrite_response["choices"][0]["message"]["content"].strip()
                except (HardDeadlineExceeded, RequestCancelled):
                    raise
                except Exception as error:
                    rewrite_error = f"{type(error).__name__}: {error}"
                    content = ""
                finally:
                    rewrite_ms = (time.perf_counter() - rewrite_started) * 1000

                variants = []
                if content:
                    try:
                        match = re.search(r"\[.*\]", content, re.S)
                        variants = json.loads(match.group(0) if match else content)
                        if not isinstance(variants, list) or not all(isinstance(item, str) and item.strip() for item in variants):
                            raise ValueError("Expected a JSON string array")
                    except Exception as error:
                        rewrite_error = f"{type(error).__name__}: {error}"
                        variants = []
                for item in [question["question"], *variants]:
                    item = item.strip()
                    if item and item not in queries:
                        queries.append(item)
                queries = queries[:3]
                fallback = self.rewrite and bool(rewrite_error or len(queries) < 2)
                if fallback:
                    queries = [question["question"]]

                stage = "vector"
                lists = []
                for query in queries:
                    payload = post_json(session, self.gateway_url + "/v1/retrieve", {
                        "dataset_id": self.dataset_id,
                        "query": query,
                        "top_k": 12,
                        "search_method": "semantic_search",
                    }, 5, headers={"X-Request-ID": request_id})
                    if "error" in payload:
                        raise RuntimeError(payload["error"])
                    candidates = payload["candidates"]
                    lists.append(candidates)
                    vector_ms += payload["elapsed_ms"]
                    gateway_peak = max(gateway_peak, payload.get("gateway_peak", 0))
                    raw_queries.append({
                        "query": query,
                        "candidate_count": len(candidates),
                        "elapsed_ms": payload["elapsed_ms"],
                        "gateway_in_flight": payload.get("gateway_in_flight"),
                        "gateway_peak": payload.get("gateway_peak"),
                        "segment_ids": [row["segment_id"] for row in candidates],
                        "scores": [row["score"] for row in candidates],
                    })

                stage = "merge"
                merge_started = time.perf_counter()
                merged = {}
                if len(lists) == 1:
                    merged_rows = lists[0]
                else:
                    for rows in lists:
                        for rank, row in enumerate(rows, 1):
                            key = row["segment_id"]
                            if key not in merged:
                                merged[key] = {"row": dict(row), "rrf": 0.0, "ranks": []}
                            merged[key]["rrf"] += 1 / (60 + rank)
                            merged[key]["ranks"].append(rank)
                    merged_rows = []
                    for value in merged.values():
                        row = value["row"]
                        row["rrf_score"] = value["rrf"]
                        row["rrf_ranks"] = value["ranks"]
                        merged_rows.append(row)
                    merged_rows.sort(key=lambda row: (-row["rrf_score"], -(row["score"] or 0), row["segment_id"] or ""))
                merge_ms = (time.perf_counter() - merge_started) * 1000

                stage = "rerank"
                rerank_started = time.perf_counter()
                if self.rerank:
                    rerank_payload = post_json(session, self.rerank_url, {
                        "query": question["question"],
                        "documents": [row["content"] for row in merged_rows[:12]],
                        "top_n": min(12, len(merged_rows)),
                    }, 5)
                    order = [item["index"] for item in rerank_payload["results"]]
                    if sorted(order) != list(range(min(12, len(merged_rows)))):
                        raise RuntimeError("Invalid rerank response")
                    rerank_ms = (time.perf_counter() - rerank_started) * 1000
                    ordered = []
                    for item in rerank_payload["results"]:
                        row = dict(merged_rows[item["index"]])
                        row["score"] = item["relevance_score"]
                        ordered.append(row)
                else:
                    rerank_payload = None
                    rerank_ms = 0.0
                    ordered = merged_rows[:12]
                final = ordered[:8]
                for index, row in enumerate(final, 1):
                    row["position"] = index
                context = "\n\n".join(row["content"] for row in final)
                if not context.strip():
                    raise RuntimeError("Semantic preparation produced an empty context")
                deadline_watch.check()
                ended = time.perf_counter()
                semantic_ms = (ended - started) * 1000
                return context, {
                    "request_id": request_id,
                    "success": True,
                    "failure_reason": None,
                    "failure_stage": None,
                    "error_type": None,
                    "timed_out": False,
                    "original_question": question["question"],
                    "queries": queries,
                    "ordered_segments": final,
                    "context": context,
                    "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
                    "context_character_count": len(context),
                    "context_token_count": None,
                    "raw_queries": raw_queries,
                    "merged_candidate_count": len(merged_rows),
                    "candidate_evidence": [{"segment_id": row["segment_id"], "document_id": row.get("document_id"), "content": row["content"]} for row in merged_rows],
                    "rerank_input_segment_ids": [row["segment_id"] for row in merged_rows[:12]] if self.rerank else [],
                    "reranked_segment_ids": [row["segment_id"] for row in ordered] if self.rerank else [],
                    "rewrite_response": rewrite_response,
                    "rewrite_ms": rewrite_ms,
                    "vector_ms": vector_ms,
                    "merge_ms": merge_ms,
                    "rerank_ms": rerank_ms,
                    "retrieval_ms": semantic_ms,
                    "stage_sum_ms": rewrite_ms + vector_ms + merge_ms + rerank_ms,
                    "remaining_timeout": max(0.0, absolute_deadline - ended),
                    "semantic_start_monotonic": started,
                    "semantic_end_monotonic": ended,
                    "semantic_complete_ms": semantic_ms,
                    "deadline_monotonic": absolute_deadline,
                    "rewrite_calls": rewrite_calls,
                    "vector_calls": len(lists),
                    "rerank_calls": int(self.rerank),
                    "rerank_response": rerank_payload,
                    "fallback_single_query": fallback,
                    "rewrite_error": rewrite_error,
                    "context_truncated": False,
                    "gateway_peak": gateway_peak,
                    "retriever_from": "online_semantic_client",
                }
        except Exception as error:
            ended = time.perf_counter()
            elapsed = (ended - started) * 1000
            return "", {
                "request_id": request_id,
                "success": False,
                "failure_reason": f"{type(error).__name__}: {error}",
                "failure_stage": stage,
                "error_type": type(error).__name__,
                "timed_out": isinstance(error, (HardDeadlineExceeded, requests.Timeout)),
                "original_question": question["question"],
                "queries": queries,
                "ordered_segments": [],
                "context": "",
                "context_sha256": hashlib.sha256(b"").hexdigest(),
                "context_character_count": 0,
                "context_token_count": None,
                "raw_queries": raw_queries,
                "merged_candidate_count": 0,
                "rewrite_response": rewrite_response,
                "rewrite_ms": rewrite_ms,
                "vector_ms": vector_ms,
                "merge_ms": merge_ms,
                "rerank_ms": rerank_ms,
                "retrieval_ms": elapsed,
                "stage_sum_ms": None,
                "remaining_timeout": max(0.0, absolute_deadline - ended),
                "semantic_start_monotonic": started,
                "semantic_end_monotonic": ended,
                "semantic_complete_ms": elapsed,
                "deadline_monotonic": absolute_deadline,
                "rewrite_calls": rewrite_calls,
                "vector_calls": len(raw_queries),
                "rerank_calls": 0,
                "rerank_response": None,
                "fallback_single_query": False,
                "rewrite_error": rewrite_error or f"{type(error).__name__}: {error}",
                "context_truncated": False,
                "gateway_peak": gateway_peak,
                "retriever_from": "online_semantic_client",
            }
        finally:
            deadline_watch.close()
