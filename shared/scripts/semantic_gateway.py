import json
import re
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app import app
from core.rag.retrieval.dataset_retrieval import DatasetRetrieval
from extensions.ext_database import db
from models import Dataset, Document

RETRIEVAL_SERVICE = DatasetRetrieval._retriever.__globals__["RetrievalService"]
COUNTER_LOCK = threading.Lock()
IN_FLIGHT = 0
PEAK = 0


def normalize(document, position, document_names):
    metadata = document.metadata or {}
    document_name = document_names.get(metadata.get("document_id")) or metadata.get("title") or metadata.get("document_name") or ""
    match = re.search(r"dsid_[0-9a-f]{32}", document_name)
    return {
        "position": position,
        "document_id": match.group(0) if match else metadata.get("document_id"),
        "dify_document_id": metadata.get("document_id"),
        "document_name": document_name,
        "segment_id": metadata.get("doc_id"),
        "segment_position": metadata.get("position"),
        "score": metadata.get("score"),
        "content": document.page_content,
        "source": {"doc_id": metadata.get("doc_id"), "document_id": metadata.get("document_id"), "title": document_name, "score": metadata.get("score")},
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def reply(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            with COUNTER_LOCK:
                self.reply(200, {"ok": True, "in_flight": IN_FLIGHT, "peak": PEAK})
        else:
            self.reply(404, {"error": "not_found"})

    def do_POST(self):
        global IN_FLIGHT, PEAK
        if self.path != "/v1/retrieve":
            self.reply(404, {"error": "not_found"})
            return
        request_id = self.headers.get("X-Request-ID") or uuid.uuid4().hex
        with COUNTER_LOCK:
            IN_FLIGHT += 1
            if IN_FLIGHT > PEAK:
                PEAK = IN_FLIGHT
            current = IN_FLIGHT
        started = time.perf_counter()
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            dataset_id = body["dataset_id"]
            query = body["query"]
            top_k = int(body.get("top_k", 12))
            method = body.get("search_method", "semantic_search")
            if not isinstance(query, str) or not query.strip() or top_k < 1 or top_k > 32:
                raise ValueError("Invalid query or top_k")
            with app.app_context(), db.session() as session:
                dataset = session.get(Dataset, dataset_id)
                if dataset is None:
                    raise ValueError("Dataset not found")
                document_names = {row.id: row.name for row in session.query(Document).filter(Document.dataset_id == dataset.id).all()}
                documents = RETRIEVAL_SERVICE.retrieve(
                    retrieval_method=method,
                    dataset_id=dataset.id,
                    query=query,
                    top_k=top_k,
                    score_threshold=0.0,
                    reranking_model=None,
                    document_ids_filter=None,
                )
            elapsed = (time.perf_counter() - started) * 1000
            self.reply(200, {
                "request_id": request_id,
                "candidates": [normalize(document, index + 1, document_names) for index, document in enumerate(documents)],
                "elapsed_ms": elapsed,
                "gateway_in_flight": current,
                "gateway_peak": PEAK,
            })
        except Exception as error:
            traceback.print_exc()
            self.reply(500, {"request_id": request_id, "error": f"{type(error).__name__}: {error}"})
        finally:
            with COUNTER_LOCK:
                IN_FLIGHT -= 1


if __name__ == "__main__":
    from pathlib import Path
    Path("/tmp/semantic-gateway.pid").write_text(str(__import__("os").getpid()))
    ThreadingHTTPServer(("0.0.0.0", 9001), Handler).serve_forever()
