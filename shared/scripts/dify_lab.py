import argparse
import base64
import copy
import getpass
import json
import re
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import requests

from request_deadline import HardDeadlineExceeded, RequestCancelled, RequestDeadline

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "inputs" / "pilot"
BASELINE_APP_ID = "__DIFY_PROVISION_SOURCE_APP_ID__"
BASELINE_DATASET_ID = "__DIFY_PROVISION_SOURCE_DATASET_ID__"
PROVIDER = "langgenius/openai_api_compatible/openai_api_compatible"
DATASET_512_NAME = "EnterpriseRAG-Bench exp BGE 512-64"
APP_NAMES = {
    "320-32": "EnterpriseRAG exp 20261208 - c320-k-variable",
    "512-64": "EnterpriseRAG exp 20261208 - c512-k-variable",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class DifyConsole:
    def __init__(self, host, email, password):
        self.host = host.rstrip("/")
        self.base = self.host + "/console/api"
        self.session = requests.Session()
        self.session.trust_env = False
        login = self.call("POST", self.base + "/login", json={
            "email": email,
            "password": base64.b64encode(password.encode()).decode(),
            "remember_me": False,
        })
        if login.get("result") != "success":
            raise RuntimeError("Dify console login failed")
        csrf = next(cookie.value for cookie in self.session.cookies if cookie.name.endswith("csrf_token"))
        self.session.headers["X-CSRF-Token"] = csrf

    def call(self, method, url, **kwargs):
        response = self.session.request(method, url, timeout=60, **kwargs)
        try:
            result = response.json() if response.content else {}
        except ValueError:
            result = {"body": response.text[:1000]}
        if not response.ok:
            raise RuntimeError(f"{method} {url}: HTTP {response.status_code}; {result.get('code') or result.get('message') or result}")
        return result

    def app_key(self, app_id):
        return self.call("POST", f"{self.base}/apps/{app_id}/api-keys")

    def delete_app_key(self, app_id, key_id):
        self.call("DELETE", f"{self.base}/apps/{app_id}/api-keys/{key_id}")

    @contextmanager
    def temporary_app_key(self, app_id):
        key = self.app_key(app_id)
        try:
            yield key["token"]
        finally:
            self.delete_app_key(app_id, key["id"])

    def dataset_by_name(self, name):
        rows = self.call("GET", self.base + "/datasets", params={"keyword": name, "limit": 100})["data"]
        return next((row for row in rows if row["name"] == name), None)

    def app_by_name(self, name):
        rows = self.call("GET", self.base + "/apps", params={"name": name, "limit": 100})["data"]
        return next((row for row in rows if row["name"] == name), None)

    def provision_512_dataset(self):
        dataset = self.dataset_by_name(DATASET_512_NAME)
        created = dataset is None
        if dataset is None:
            dataset = self.call("POST", self.base + "/datasets", json={
                "name": DATASET_512_NAME,
                "description": "Independent 512-token/64-overlap index for the frozen 39-document EnterpriseRAG experiment.",
                "indexing_technique": None,
            })
        dataset_id = dataset["id"]
        docs_url = f"{self.base}/datasets/{dataset_id}/documents"
        docs = self.call("GET", docs_url, params={"limit": 100})["data"]
        present = {row["name"] for row in docs}
        files = sorted((PILOT / "sample" / "documents").glob("*.txt"))
        missing = [path for path in files if path.name not in present]
        if missing:
            key_record = self.call("POST", self.base + "/datasets/api-keys", json={"dataset_ids": [dataset_id]})
            knowledge = requests.Session()
            knowledge.trust_env = False
            knowledge.headers["Authorization"] = "Bearer " + key_record["token"]
            try:
                for path in missing:
                    response = knowledge.post(
                        self.host + f"/v1/datasets/{dataset_id}/document/create-by-text",
                        json={
                            "name": path.name,
                            "text": path.read_text(encoding="utf-8"),
                            "indexing_technique": "high_quality",
                            "embedding_model": "bge-small-en-v1.5",
                            "embedding_model_provider": PROVIDER,
                            "process_rule": {
                                "mode": "custom",
                                "rules": {
                                    "pre_processing_rules": [],
                                    "segmentation": {"separator": "\n\n", "max_tokens": 512, "chunk_overlap": 64},
                                },
                            },
                        },
                        timeout=90,
                    )
                    if not response.ok:
                        raise RuntimeError(f"Create document {path.name}: HTTP {response.status_code}; {response.text[:500]}")
            finally:
                self.call("DELETE", self.base + "/datasets/api-keys/" + key_record["id"])
        expected_names = {path.name for path in files}
        retried = set()
        for _ in range(240):
            docs = self.call("GET", docs_url, params={"limit": 100})["data"]
            imported = [row for row in docs if row["name"] in expected_names]
            complete = sum(row.get("indexing_status") == "completed" for row in imported)
            errors = {row["id"] for row in imported if row.get("indexing_status") == "error"}
            retry = errors - retried
            if retry:
                self.call("POST", self.base + f"/datasets/{dataset_id}/retry", json={"document_ids": sorted(retry)})
                retried.update(retry)
            if complete == len(files):
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"512/64 indexing did not finish: {complete}/{len(files)}")
        result = {
            "dataset": dataset,
            "created": created,
            "documents_created_this_run": [path.name for path in missing],
            "documents": docs,
            "declared_process_rule": {"separator": "\n\n", "max_tokens": 512, "chunk_overlap": 64},
            "completed_at": utc_now(),
        }
        write_json(ROOT / "results" / "environment" / "dataset-512-provisioning.json", result)
        return dataset_id

    def provision_apps(self, dataset_512_id):
        result = {}
        for chunks, dataset_id in (("320-32", BASELINE_DATASET_ID), ("512-64", dataset_512_id)):
            name = APP_NAMES[chunks]
            app = self.app_by_name(name)
            created = app is None
            if app is None:
                app = self.call("POST", self.base + "/apps", json={
                    "name": name,
                    "mode": "advanced-chat",
                    "description": "Independent retrieval experiment; baseline application is not modified.",
                })
            result[chunks] = {"app_id": app["id"], "name": name, "dataset_id": dataset_id, "created": created}
        write_json(ROOT / "results" / "environment" / "experiment-apps.json", result)
        return result

    def configure(self, app_id, dataset_id, config_id, top_k):
        try:
            current = self.call("GET", f"{self.base}/apps/{app_id}/workflows/draft")
        except RuntimeError as error:
            if "draft_workflow_not_exist" not in str(error):
                raise
            baseline = json.loads((ROOT / "results" / "environment" / "dify-config.json").read_text(encoding="utf-8"))
            active = next(row for row in reversed(baseline["workflows"]) if row["version"] != "draft")
            current = {"graph": copy.deepcopy(active["graph"]), "features": copy.deepcopy(active["features"])}
        graph = copy.deepcopy(current["graph"])
        features = copy.deepcopy(current["features"])
        retrieval_nodes = [node for node in graph["nodes"] if node.get("data", {}).get("type") == "knowledge-retrieval"]
        llm_nodes = [node for node in graph["nodes"] if node.get("data", {}).get("type") == "llm"]
        if len(retrieval_nodes) != 1 or len(llm_nodes) != 1:
            raise RuntimeError("Expected exactly one retrieval and one LLM node")
        retrieval = retrieval_nodes[0]["data"]
        retrieval.update(
            dataset_ids=[dataset_id],
            retrieval_mode="multiple",
            single_retrieval_config=None,
            multiple_retrieval_config={"top_k": top_k, "reranking_enable": False},
            metadata_filtering_mode="disabled",
        )
        llm = llm_nodes[0]["data"]
        llm["model"] = {
            "name": "qwen3-1.7B",
            "provider": PROVIDER,
            "mode": "chat",
            "completion_params": {"temperature": 0.0, "max_tokens": 256},
        }
        llm["context"] = {"enabled": True, "variable_selector": [retrieval_nodes[0]["id"], "result"]}
        llm["prompt_template"] = [
            {
                "role": "system",
                "text": "Answer using only the retrieved enterprise documents. Include the relevant evidence. When there is insufficient evidence, say that the information was not found.\n{{#context#}}",
            },
            {"role": "user", "text": "{{#sys.query#}}"},
        ]
        features["retriever_resource"] = {"enabled": True}
        if "suggested_questions_after_answer" in features:
            features["suggested_questions_after_answer"]["enabled"] = False
        draft = {"graph": graph, "features": features}
        version_hash = current.get("hash") or current.get("unique_hash")
        if version_hash:
            draft["hash"] = version_hash
        saved = self.call("POST", f"{self.base}/apps/{app_id}/workflows/draft", json=draft)
        published = self.call("POST", f"{self.base}/apps/{app_id}/workflows/publish", json={
            "marked_name": config_id,
            "marked_comment": "EnterpriseRAG English questions v1.0.0; fixed Qwen generation; reranker disabled.",
        })
        export = {
            "config_id": config_id,
            "captured_at": utc_now(),
            "app_id": app_id,
            "dataset_id": dataset_id,
            "request": draft,
            "draft_response": {key: saved.get(key) for key in ("hash", "unique_hash", "updated_at") if key in saved},
            "publish_response": {key: published.get(key) for key in ("id", "version", "marked_name", "created_at") if key in published},
            "reranker": {"enabled": False, "reason": "No reranker model is registered or locally available."},
        }
        write_json(ROOT / "results" / "configs" / f"{config_id}.json", export)
        return export


def normalize_segment(source, position):
    metadata = source.get("metadata") or {}
    document_name = source.get("document_name") or source.get("title") or metadata.get("document_name") or source.get("document", {}).get("name") or ""
    dify_document_id = source.get("document_id") or metadata.get("document_id") or source.get("document", {}).get("id")
    match = re.search(r"dsid_[0-9a-f]{32}", document_name)
    document_id = match.group(0) if match else dify_document_id
    return {
        "position": position,
        "document_id": document_id,
        "dify_document_id": dify_document_id,
        "document_name": document_name,
        "segment_id": source.get("segment_id") or metadata.get("segment_id") or source.get("id"),
        "segment_position": source.get("segment_position", metadata.get("segment_position", metadata.get("position", source.get("position")))),
        "score": source.get("score", metadata.get("score")),
        "tokens": source.get("tokens", metadata.get("tokens")),
        "word_count": source.get("word_count", metadata.get("segment_word_count")),
        "content": source.get("content") or source.get("text") or "",
        "source": source,
    }


def stream_chat(
    host, token, question, config_id, phase, timeout=240, event_callback=None,
    stop_event=None, inputs=None, request_started=None, request_started_wall=None,
    absolute_deadline=None,
):
    started = time.perf_counter() if request_started is None else request_started
    started_wall = utc_now() if request_started_wall is None else request_started_wall
    deadline = started + timeout if absolute_deadline is None else absolute_deadline
    deadline_watch = RequestDeadline(deadline, stop_event)
    request_id = uuid.uuid4().hex
    events = []
    answer_parts = []
    timestamps = {}
    node_times = {}
    retriever_resources = []
    metadata = None
    http_status = None
    response_headers = {}
    workflow_status = None
    failure_reason = None
    error_type = None
    error_message = None
    sent = False
    timed_out = False
    dify_started = None
    response = None
    client = requests.Session()
    deadline_watch.register(client)
    client.trust_env = False
    client.headers["Authorization"] = "Bearer " + token
    body = {
        "inputs": inputs or {},
        "response_mode": "streaming",
        "query": question["question"],
        "user": f"rag-exp-{request_id}",
        "auto_generate_name": False,
    }

    def elapsed_ms():
        return (time.perf_counter() - started) * 1000

    def mark(name):
        if name not in timestamps:
            timestamps[name] = elapsed_ms()

    try:
        deadline_watch.check()
        sent = True
        dify_started = time.perf_counter()
        response = client.post(
            host.rstrip("/") + "/v1/chat-messages", json=body,
            timeout=(min(10, deadline_watch.remaining()), deadline_watch.remaining()), stream=True,
        )
        deadline_watch.register(response)
        with response:
            http_status = response.status_code
            response_headers = {key: value for key, value in response.headers.items() if key.lower() in {"content-type", "x-request-id", "x-envoy-upstream-service-time"}}
            response.raise_for_status()
            for raw_line in response.iter_lines(chunk_size=1):
                deadline_watch.check()
                if not raw_line:
                    continue
                relative_ms = elapsed_ms()
                if not raw_line.startswith(b"data:"):
                    if event_callback:
                        event_callback({"request_id": request_id, "relative_ms": relative_ms, "non_data_line": raw_line.decode("utf-8", errors="replace")})
                    continue
                payload = raw_line[5:].strip()
                if payload == b"[DONE]":
                    mark("done")
                    continue
                event = json.loads(payload)
                kind = event.get("event")
                sequence = len(events)
                event_record = {"request_id": request_id, "sequence": sequence, "relative_ms": relative_ms, "event": event}
                events.append(event_record)
                if event_callback:
                    event_callback(event_record)
                mark("first_event")
                if kind == "workflow_started":
                    mark("workflow_started")
                elif kind == "node_started":
                    data = event.get("data") or {}
                    node_type = data.get("node_type")
                    if node_type == "knowledge-retrieval":
                        mark("retrieval_started")
                    elif node_type == "llm":
                        mark("llm_started")
                elif kind == "node_finished":
                    data = event.get("data") or {}
                    node_type = data.get("node_type")
                    if node_type == "knowledge-retrieval":
                        mark("retrieval_finished")
                        outputs = data.get("outputs") or {}
                        candidates = outputs.get("result") or outputs.get("retriever_resources") or []
                        if isinstance(candidates, list):
                            retriever_resources = candidates
                    elif node_type == "llm":
                        mark("llm_finished")
                    if node_type in {"knowledge-retrieval", "llm"} and isinstance(data.get("elapsed_time"), (int, float)):
                        node_times[node_type] = data["elapsed_time"] * 1000
                elif kind in {"message", "agent_message"}:
                    text = event.get("answer") or ""
                    if text:
                        mark("first_text")
                        answer_parts.append(text)
                        timestamps["last_text"] = elapsed_ms()
                elif kind == "workflow_finished":
                    mark("workflow_finished")
                    data = event.get("data") or {}
                    workflow_status = data.get("status")
                    if workflow_status != "succeeded":
                        failure_reason = data.get("error") or workflow_status
                elif kind == "message_end":
                    mark("message_end")
                    metadata = event.get("metadata") or {}
                    if metadata.get("retriever_resources"):
                        retriever_resources = metadata["retriever_resources"]
                elif kind == "error":
                    mark("error")
                    failure_reason = event.get("message") or event.get("code")
                elif kind == "message_replace":
                    replacement = event.get("answer")
                    if replacement is not None:
                        answer_parts = [replacement]
                        mark("first_text")
            deadline_watch.check()
            mark("eof")
    except (HardDeadlineExceeded, RequestCancelled) as error:
        error_type = type(error).__name__
        error_message = str(error)
        failure_reason = failure_reason or error_message
        timed_out = isinstance(error, HardDeadlineExceeded)
    except Exception as error:
        if deadline_watch.reason == "deadline":
            error = HardDeadlineExceeded("Hard request deadline exceeded")
            timed_out = True
        elif deadline_watch.reason == "cancelled":
            error = RequestCancelled("Request cancelled")
        error_type = type(error).__name__
        error_message = str(error)[:4000]
        failure_reason = failure_reason or error_message
    finally:
        ended = time.perf_counter()
        deadline_watch.close()
        client.close()

    if deadline_watch.reason and error_type is None:
        error_type = "HardDeadlineExceeded" if deadline_watch.reason == "deadline" else "RequestCancelled"
        failure_reason = "Hard request deadline exceeded" if deadline_watch.reason == "deadline" else "Request cancelled"
        error_message = failure_reason
        timed_out = deadline_watch.reason == "deadline"
    if ended > deadline and error_type is None:
        error_type = "HardDeadlineExceeded"
        failure_reason = "Hard request deadline exceeded"
        error_message = failure_reason
        timed_out = True
    if http_status != 200:
        failure_reason = failure_reason or f"HTTP {http_status}"
    if metadata is None and http_status == 200:
        failure_reason = failure_reason or "Missing message_end"
    if workflow_status is not None and workflow_status != "succeeded":
        failure_reason = failure_reason or workflow_status
    if not answer_parts and http_status == 200:
        failure_reason = failure_reason or "No visible answer text"
    success = http_status == 200 and metadata is not None and not failure_reason
    segments = [normalize_segment(source, index + 1) for index, source in enumerate(retriever_resources)]
    if stop_event is not None and "out of memory" in f"{error_message or ''} {failure_reason or ''}".lower():
        stop_event.set()
    return {
        "request_id": request_id,
        "config_id": config_id,
        "phase": phase,
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "split": question["split"],
        "fact_id": question["fact_id"],
        "parent_question_id": question.get("parent_question_id"),
        "started_at": started_wall,
        "ended_at": utc_now(),
        "start_monotonic": started,
        "end_monotonic": ended,
        "sent": sent,
        "dify_sent": sent,
        "http_status": http_status,
        "response_headers": response_headers,
        "success": success,
        "failure_reason": failure_reason,
        "error_type": error_type,
        "error_message": error_message,
        "failure_stage": "dify_stream" if failure_reason else None,
        "deadline_monotonic": deadline,
        "timed_out": timed_out,
        "cancel_reason": deadline_watch.reason,
        "dify_start_monotonic": dify_started,
        "request_body": body,
        "request_did_not_include_conversation_id": "conversation_id" not in body,
        "answer": "".join(answer_parts),
        "complete_ms": (ended - started) * 1000,
        "dify_complete_ms": (ended - dify_started) * 1000 if dify_started is not None else None,
        "dify_first_text_ms": (
            timestamps["first_text"] - (dify_started - started) * 1000
            if dify_started is not None and "first_text" in timestamps else None
        ),
        "first_text_ms": timestamps.get("first_text"),
        "last_text_ms": timestamps.get("last_text"),
        "workflow_started_ms": timestamps.get("workflow_started"),
        "workflow_started_to_first_text_ms": (
            timestamps["first_text"] - timestamps["workflow_started"]
            if "first_text" in timestamps and "workflow_started" in timestamps else None
        ),
        "message_end_ms": timestamps.get("message_end"),
        "eof_ms": timestamps.get("eof"),
        "timestamps_ms": timestamps,
        "node_elapsed_ms": node_times,
        "ordered_segments": segments,
        "metadata": metadata,
        "event_count": len(events),
    }


def command_provision(args, console):
    dataset_id = console.provision_512_dataset()
    apps = console.provision_apps(dataset_id)
    baseline = console.call("GET", f"{console.base}/apps/{BASELINE_APP_ID}/workflows/draft")
    write_json(ROOT / "results" / "configs" / "baseline-draft-readonly.json", {
        "captured_at": utc_now(),
        "app_id": BASELINE_APP_ID,
        "graph": baseline["graph"],
        "features": baseline["features"],
    })
    for config_id, chunks, dataset_id, top_k in (
        ("c320-k3-r0", "320-32", BASELINE_DATASET_ID, 3),
        ("c320-k5-r0", "320-32", BASELINE_DATASET_ID, 5),
        ("c512-k3-r0", "512-64", dataset_id, 3),
    ):
        console.configure(apps[chunks]["app_id"], dataset_id, config_id, top_k)
    catalog = console.call("GET", console.base + "/workspaces/current/models/model-types/rerank")
    write_json(ROOT / "results" / "environment" / "reranker-catalog.json", catalog)
    print(json.dumps({"dataset_512_id": dataset_id, "apps": apps, "reranker_catalog": catalog}, ensure_ascii=False, indent=2))


def command_smoke(args, console):
    questions = {row["question_id"]: row for row in load_jsonl(ROOT / "inputs" / "questions" / "questions-100.jsonl")}
    output_dir = ROOT / "results" / "smoke"
    output_dir.mkdir(parents=True, exist_ok=True)
    with console.temporary_app_key(BASELINE_APP_ID) as token:
        records = []
        for question_id in ("Q002", "Q003", "Q093"):
            events_path = output_dir / f"{question_id}-events.jsonl"
            with events_path.open("w", encoding="utf-8") as event_stream:
                def callback(event):
                    event_stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                record = stream_chat(console.host, token, questions[question_id], "baseline-c320-k3-r0", "smoke", event_callback=callback)
            records.append(record)
            write_json(output_dir / f"{question_id}.json", record)
            print(f"Smoke {question_id}: success={record['success']} segments={len(record['ordered_segments'])}", flush=True)
        with (output_dir / "requests.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["provision", "smoke"])
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--email", required=True)
    parser.add_argument("--password-stdin", action="store_true")
    args = parser.parse_args()
    password = sys.stdin.readline().rstrip("\r\n") if args.password_stdin else getpass.getpass("Dify password: ")
    console = DifyConsole(args.host, args.email, password)
    if args.command == "provision":
        command_provision(args, console)
    elif args.command == "smoke":
        command_smoke(args, console)


if __name__ == "__main__":
    main()
