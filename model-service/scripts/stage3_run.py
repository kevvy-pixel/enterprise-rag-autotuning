import argparse
import concurrent.futures
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).parent
HISTORY = (Path(__file__).resolve().parents[2] / "shared")
sys.path.insert(0, str(HISTORY / "scripts"))
from dify_lab import stream_chat, utc_now
from online_experiment import OnlineRuntime
from scoring import score_record
from stage3_semantic import SemanticClient

APPS = {"B1": "__DIFY_BASE_APP_ID__",
        "candidate": "__DIFY_CANDIDATE_APP_ID__"}
ARMS = {"B1": None, "C8_candidate": {}, "C8_no_rerank": {"rerank": False},
        "C8_one_query": {"rewrite": False},
        "C8_512": {"dataset_id": "__DIFY_DATASET_512_ID__"},
        "C8_joint": {"rewrite": False, "rerank": False}}
PRIMARY = ("B1", "C8_candidate", "C8_no_rerank", "C8_one_query", "C8_512")
DEV = HISTORY / "inputs/questions/questions-dev.jsonl"
DEV_SHA = "d0eb904656deb17ffe7c02b83d267aac5d6279df8694a3358cd9b5c1f9ed3545"
PHASE = "stage3_dev_selection"
COMPOSE = "__DIFY_COMPOSE_DIR__"


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def app_python(code):
    return subprocess.check_output(["docker", "compose", "exec", "-T", "api", "python", "-"],
                                   input=code, text=True, cwd=COMPOSE, timeout=40)


def create_keys():
    code = f"""
import json
from app import app
from extensions.ext_database import db
from models.model import ApiToken, ApiTokenType
with app.app_context(), db.session() as session:
    output = {{}}
    for name, app_id in {APPS!r}.items():
        token = ApiToken.generate_api_key('app-', 24, session=session)
        row = ApiToken(type=ApiTokenType.APP, token=token, app_id=app_id)
        session.add(row)
        output[name] = (row.id, token)
    session.commit()
    print(json.dumps(output))
"""
    return json.loads(app_python(code).splitlines()[-1])


def remove_keys(keys):
    token_ids = [row[0] for row in keys.values()]
    code = f"""
from app import app
from extensions.ext_database import db
from models.model import ApiToken
with app.app_context(), db.session() as session:
    for key_id in {token_ids!r}:
        row = session.get(ApiToken, key_id)
        if row:
            session.delete(row)
    session.commit()
    assert not any(session.get(ApiToken, item) for item in {token_ids!r})
"""
    app_python(code)


def worker_concurrency():
    top = subprocess.check_output(["docker", "top", "dify-worker-1"], text=True)
    return sorted(set(int(value) for line in top.splitlines()
                      if "celery" in line and "worker" in line
                      for value in re.findall(r"(?:^|\s)-c\s+(\d+)(?:\s|$)", line)))


def run_group(folder, questions, arm, client, token, concurrency, *, phase=PHASE,
              record_upstream_failures=False, scorer=score_record, expected_worker=6, duration_s=None):
    active = peak = 0
    lock = threading.Lock()
    cancel = threading.Event()

    def request(question):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        start = time.perf_counter()
        wall = utc_now()
        deadline = start + 90.0
        trace = None
        events = {"workflow_status": None, "conversation_id": None}

        def observe(record):
            event = record.get("event", {})
            events["conversation_id"] = event.get("conversation_id") or events["conversation_id"]
            data = event.get("data") or {}
            if event.get("event") == "node_finished" and data.get("node_type") == "llm":
                detail = data.get("process_data") or {}
                events["llm_observation"] = {
                    "prompts": detail.get("prompts"), "process_data_truncated": data.get("process_data_truncated"),
                    "inputs_truncated": data.get("inputs_truncated"), "model": detail.get("model_name"),
                    "finish_reason": detail.get("finish_reason"), "usage": detail.get("usage"),
                    "node_elapsed_s": data.get("elapsed_time"),
                }
            if event.get("event") == "workflow_finished":
                events["workflow_status"] = (event.get("data") or {}).get("status")

        try:
            if client is None:
                context = None
            else:
                context, trace = client.prepare(question, deadline=deadline, stop_event=cancel)
            if trace is not None and not trace["success"]:
                end = time.perf_counter()
                row = {"request_id": trace["request_id"], "config_id": arm, "phase": phase,
                       "question_id": question["question_id"], "question_type": question["question_type"],
                       "sent": False, "success": False, "start_monotonic": start, "end_monotonic": end,
                       "complete_ms": (end-start)*1000, "failure_reason": trace["failure_reason"],
                       "failure_stage": trace["failure_stage"], "ordered_segments": []}
            else:
                row = stream_chat("http://127.0.0.1:8080", token, question, arm, phase, timeout=90,
                                  event_callback=observe, stop_event=cancel,
                                  inputs={"retrieved_context": context} if context is not None else {},
                                  request_started=start, request_started_wall=wall, absolute_deadline=deadline)
                if row["success"] and (events["workflow_status"] != "succeeded" or not events["conversation_id"]
                                       or row["eof_ms"] is None or row["message_end_ms"] is None):
                    row.update(success=False, failure_reason="Incomplete workflow/stream/conversation trace")
                if trace is not None:
                    sent_context = row["request_body"]["inputs"]["retrieved_context"]
                    if trace["context_sha256"] != hashlib.sha256(sent_context.encode()).hexdigest():
                        raise RuntimeError("Sent context does not match retrieval trace")
                    row["ordered_segments"] = trace["ordered_segments"]
            row["conversation_id"] = events["conversation_id"]
            row["llm_observation"] = events.get("llm_observation")
            row["workflow_status"] = events["workflow_status"]
            row["trace"] = {key: trace[key] for key in (
                "rewrite_calls", "vector_calls", "rerank_calls", "rewrite_ms", "vector_ms", "merge_ms", "rerank_ms",
                "queries", "fallback_single_query", "context_sha256", "context_character_count", "raw_queries",
            )} if trace is not None else None
            scored = scorer(row, question)
            row["score"] = scored
            return row
        finally:
            with lock:
                active -= 1

    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    planned = None if duration_s is not None else len(questions)

    def record(future, stream):
        row = future.result()
        rows.append(row)
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        step = 100 if duration_s is not None else 20
        if len(rows) % step == 0:
            total = f"/{planned}" if planned is not None else ""
            print(f"{folder.name}: {len(rows)}{total}, success={sum(r['success'] for r in rows)}", flush=True)

    with (folder / "requests.jsonl").open("x", encoding="utf-8") as stream:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            load_start = time.perf_counter()
            deadline = None if duration_s is None else load_start + duration_s
            if deadline is None:
                futures = [executor.submit(request, question) for question in questions]
                for future in concurrent.futures.as_completed(futures):
                    record(future, stream)
            else:
                question_cycle = itertools.cycle(questions)
                pending = {executor.submit(request, next(question_cycle)) for _ in range(concurrency)}
                while pending:
                    done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        record(future, stream)
                        if not cancel.is_set() and time.perf_counter() < deadline:
                            pending.add(executor.submit(request, next(question_cycle)))
    ids = [row["conversation_id"] for row in rows if row["success"]]
    manifest = {"planned": len(questions), "requested_concurrency": concurrency, "actual_peak": peak,
                "question_order": [q["question_id"] for q in questions], "success": sum(row["success"] for row in rows),
                "before_dify_failures": sum(not row["sent"] for row in rows),
                "distinct_conversations": len(set(ids)), "worker_concurrency": worker_concurrency()}
    if duration_s is not None:
        manifest.update(planned=len(rows), load_started_monotonic=load_start,
                        submission_deadline_monotonic=deadline, nominal_duration_s=duration_s,
                        scheduler_cancelled=cancel.is_set())
    dump(folder / "manifest.json", manifest)
    if ((duration_s is None and len(rows) != len(questions)) or peak != concurrency or len(ids) != len(set(ids))
            or (not record_upstream_failures and any(not row["sent"] for row in rows))
            or manifest["worker_concurrency"] != [expected_worker]):
        raise RuntimeError(f"Group integrity check failed for {arm}: {manifest}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--arm", action="append", choices=ARMS)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--seed", type=int, default=4060)
    args = parser.parse_args()
    order = args.arm or list(PRIMARY)
    output = ROOT / args.tag
    output.mkdir(exist_ok=False)
    if worker_concurrency() != [6]:
        raise RuntimeError("Expected six Dify Worker slots")
    if hashlib.sha256(DEV.read_bytes()).hexdigest() != DEV_SHA:
        raise RuntimeError("Dev question fingerprint changed")
    if subprocess.check_output(["docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$",
                                "--format", "{{.Names}}"], text=True).strip():
        raise RuntimeError("A pre-existing experiment gateway must not be overwritten")
    questions = [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines() if line]
    random.Random(args.seed).shuffle(questions)
    warmup = [next(q for q in questions if q["question_type"] == kind) for kind in ("precise", "fuzzy", "similar")]
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    runtime = OnlineRuntime(output)
    keys = {}
    dump(output / "run.json", {"arms": order, "seed": args.seed, "concurrency": 10, "dev_sha": DEV_SHA,
                              "worker_concurrency": worker_concurrency(), "settings": ARMS, "started_at": utc_now()})
    try:
        runtime.start()
        keys = create_keys()
        for arm in order:
            print(f"Starting {arm} warmup", flush=True)
            overrides = ARMS[arm]
            client = None if overrides is None else SemanticClient(
                runtime.client.gateway_url, runtime.client.rerank_url, **overrides)
            token = keys["B1" if client is None else "candidate"][1]
            warm = run_group(output / (arm + "-warmup"), warmup, arm, client, token, 3)
            if not all(row["success"] for row in warm):
                raise RuntimeError(f"Warmup failed for {arm}: "
                                   f"{[(r['question_id'], r['failure_reason']) for r in warm if not r['success']]}")
            if not args.smoke_only:
                print(f"Starting {arm} 80-question c10 replay", flush=True)
                run_group(output / arm, questions, arm, client, token, 10)
    finally:
        try:
            if keys:
                remove_keys(keys)
        finally:
            runtime.stop()
    dump(output / "complete.json", {"arms": order, "smoke_only": args.smoke_only,
                                   "temporary_keys_removed": True, "ended_at": utc_now()})


if __name__ == "__main__":
    main()
