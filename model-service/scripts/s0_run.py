import concurrent.futures
import hashlib
import json
import os
import random
import re
import subprocess
import threading
import time
from pathlib import Path

import m6_run as common
from m0_run import SCHEDULE, gpu_watch
from m0_summarize import samples
from m6_run import trial
from stage3_run import APPS, app_python, dump, score_record, stream_chat, utc_now

ROOT = common.ROOT
RAW = ROOT / "raw/S0"
DATA = common.MAIN_DATA
MODEL = "enterprise-rag-s0-temp"
SERVICE_VARS = {
    "MODE", "DEBUG", "SERVER_WORKER_AMOUNT", "SERVER_WORKER_CLASS", "SERVER_WORKER_CONNECTIONS",
    "GUNICORN_TIMEOUT", "GUNICORN_KEEP_ALIVE", "CELERY_WORKER_AMOUNT", "CELERY_WORKER_CONCURRENCY",
    "CELERY_WORKER_POOL", "CELERY_AUTO_SCALE", "CELERY_QUEUES", "CELERY_WORKER_QUEUES", "CELERY_PREFETCH_MULTIPLIER",
    "APP_MAX_ACTIVE_REQUESTS", "APP_DEFAULT_ACTIVE_REQUESTS", "WORKFLOW_MAX_EXECUTION_TIME",
    "WORKFLOW_NODE_EXECUTION_STORAGE", "WORKFLOW_NODE_MAX_RETRIES", "ENABLE_WORKFLOW_ASYNC_EXECUTION",
}
GAUGES = {
    "running": "vllm:num_requests_running", "waiting": "vllm:num_requests_waiting",
    "kv_used_fraction": "vllm:gpu_cache_usage_perc", "preemptions_total": "vllm:num_preemptions_total",
}
SOURCES = {
    "completion.py": "/app/api/controllers/service_api/app/completion.py",
    "app_generate_service.py": "/app/api/services/app_generate_service.py",
    "advanced_chat_app_generator.py": "/app/api/core/app/apps/advanced_chat/app_generator.py",
    "advanced_chat_app_runner.py": "/app/api/core/app/apps/advanced_chat/app_runner.py",
    "advanced_chat_pipeline.py": "/app/api/core/app/apps/advanced_chat/generate_task_pipeline.py",
}


def service_snapshot():
    result = {}
    for container in ("dify-api-1", "dify-worker-1", "dify-nginx-1", MODEL):
        info = json.loads(trial.cmd("docker", "inspect", container))[0]
        env = dict(line.split("=", 1) for line in info["Config"]["Env"] if "=" in line)
        processes = trial.cmd("docker", "top", container, "-eo", "pid,ppid,comm,args")
        result[container] = {
            "image": info["Config"]["Image"], "image_id": info["Image"], "container_id": info["Id"],
            "restart_count": info["RestartCount"], "oom_killed": info["State"]["OOMKilled"],
            "started_at": info["State"]["StartedAt"],
            "effective_environment_allowlist": {k: v for k, v in env.items() if k in SERVICE_VARS},
            "processes": [line for line in processes.splitlines() if re.search(
                r"gunicorn|celery_entrypoint.celery|nginx|vllm serve", line)],
        }
    return result


def deployment_evidence():
    for name, path in SOURCES.items():
        source = trial.cmd("docker", "exec", "dify-api-1", "cat", path)
        (RAW / "evidence" / name).write_text(source, encoding="utf-8")
    nginx = trial.cmd("docker", "exec", "dify-nginx-1", "nginx", "-T")
    lines = [line.strip() for line in nginx.splitlines() if re.match(
        r"^\s*(worker_processes|worker_connections|keepalive_timeout|log_format|access_log|limit_req|limit_conn|proxy_http_version|proxy_read_timeout|proxy_buffering|proxy_pass)\s", line)]
    (RAW / "evidence/nginx-directives.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = app_python(f"""
import hashlib, json
from app import app
from extensions.ext_database import db
from models import App, Dataset, Workflow
from configs import dify_config
with app.app_context(), db.session() as s:
    a = s.get(App, {APPS["candidate"]!r})
    w = s.get(Workflow, a.workflow_id)
    ds = s.get(Dataset, "__DIFY_DATASET_320_ID__")
    llm = next(n["data"] for n in w.graph_dict["nodes"] if n["data"]["type"] == "llm")
    digest = hashlib.sha256(json.dumps(llm["prompt_template"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    fields = {{}}
    for name in type(dify_config).model_fields:
        if not name.isupper():
            continue
        if not (any(h in name for h in ("WORKFLOW", "ACTIVE_REQUESTS", "SERVER_WORKER", "QUEUE")) and
                any(h in name for h in ("ASYNC", "DISPATCH", "CELERY", "EXECUTION", "ACTIVE_REQUESTS", "SERVER_WORKER"))):
            continue
        value = getattr(dify_config, name, None)
        if isinstance(value, (bool, int, float)) or value is None:
            fields[name] = value
    print(json.dumps(dict(app_mode=str(a.mode), app_max_active_requests=getattr(a, "max_active_requests", None),
                          workflow_id=w.id, prompt_sha256=digest, dataset_id=ds.id,
                          embedding=ds.embedding_model, retrieval=ds.retrieval_model, model=llm["model"],
                          runtime_controls=fields), default=str))
""")
    result = json.loads(result.splitlines()[-1])
    dump(RAW / "evidence/workflow.json", result)
    model = result["model"]
    assert result["workflow_id"] == "__DIFY_CANDIDATE_WORKFLOW_ID__"
    assert result["prompt_sha256"] == "435c5d4e412cadebe76770211c0affe72c4e4a9803053b622ede8695e60cd436"
    assert model["name"].lower() == "qwen3-1.7b"
    assert model["completion_params"].get("temperature") == 0 and model["completion_params"].get("max_tokens") == 256


def celery_totals():
    try:
        text = app_python("""
import json
from celery_entrypoint import celery
stats = celery.control.inspect(timeout=2).stats() or {}
print(json.dumps({name: data.get("total", {}) for name, data in stats.items()}))
""")
        return {"workers": json.loads(text.splitlines()[-1])}
    except (ValueError, subprocess.SubprocessError):
        return {"workers": None}


def watch_engine(stop, path):
    with path.open("x", encoding="utf-8") as stream:
        while not stop.is_set():
            item = {"utc": utc_now(), "monotonic": time.perf_counter()}
            try:
                values = samples(trial.metrics())
                item.update({key: values.get(metric) for key, metric in GAUGES.items()})
            except OSError as exc:
                item["error"] = type(exc).__name__
            stream.write(json.dumps(item) + "\n")
            stream.flush()
            stop.wait(1)


def probe_request(q, client, token, diagnostics):
    started, wall = time.perf_counter(), utc_now()
    context, trace = client.prepare(q, deadline=started + 90)
    if not trace["success"]:
        raise RuntimeError("Probe retrieval failed")
    event_ids = []

    def events(record):
        event = record.get("event") or {}
        if event.get("event") in {"workflow_started", "workflow_finished", "message_end"}:
            data = event.get("data") or {}
            event_ids.append({"event": event["event"], "relative_ms": record["relative_ms"],
                              "task_id": event.get("task_id"), "conversation_id": event.get("conversation_id"),
                              "workflow_run_id": event.get("workflow_run_id") or (
                                  data.get("id") if event["event"].startswith("workflow") else None),
                              "server_created_at": data.get("created_at"), "status": data.get("status")})

    row = stream_chat("http://127.0.0.1:8080", token, q, "SB0", "s0_probe", timeout=90,
                      inputs={"retrieved_context": context}, event_callback=events if diagnostics else None,
                      request_started=started, request_started_wall=wall, absolute_deadline=started + 90)
    if not row["success"]:
        raise RuntimeError(f"S0 probe failed: {row['failure_reason']}")
    return {key: row[key] for key in ("request_id", "question_id", "first_text_ms", "workflow_started_ms",
                                      "complete_ms", "response_headers", "started_at", "ended_at")} | {
               "diagnostics": diagnostics, "events": event_ids, "context_sha256": trace["context_sha256"]}


def probe_db(ids):
    if not ids:
        return []
    try:
        text = app_python(f"""
import json
from sqlalchemy import text
from app import app
from extensions.ext_database import db
with app.app_context(), db.session() as s:
    out = []
    for id_ in {ids!r}:
        r = s.execute(text("select id, status, created_at, finished_at, elapsed_time from workflow_runs "
                           "where cast(id as text)=:id"), {{"id": id_}}).mappings().first()
        if r:
            out.append(dict(r))
    print(json.dumps(out, default=str))
""")
        return json.loads(text.splitlines()[-1])
    except (ValueError, subprocess.SubprocessError):
        return None


def probes(questions, client, token):
    chosen = [next(q for q in questions if q["question_type"] == k) for k in trial.KINDS]
    for q in chosen:
        probe_request(q, client, token, False)
    before = celery_totals()
    records = []
    sample_file = RAW / "evidence/probe-engine.jsonl"
    for i, q in enumerate(chosen):
        for diagnostics in ((False, True) if i % 2 == 0 else (True, False)):
            if diagnostics:
                stop = threading.Event()
                part = sample_file.with_name(f"probe-engine-{i}.jsonl")
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    sampled = pool.submit(watch_engine, stop, part)
                    try:
                        records.append(probe_request(q, client, token, True))
                    finally:
                        stop.set()
                        sampled.result()
            else:
                records.append(probe_request(q, client, token, False))
    after = celery_totals()
    ids = sorted({e["workflow_run_id"] for r in records for e in r["events"] if e["workflow_run_id"]})
    result = {"requests": records, "celery_before": before, "celery_after": after,
              "matching_workflow_runs": probe_db(ids), "probe_excluded_from_formal": True}
    dump(RAW / "evidence/probe.json", result)
    print(f"Path probe complete: {len(records)} paired requests and {len(ids)} workflow IDs", flush=True)


def main():
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    common.trial.RAW, common.trial.MODEL = RAW, MODEL
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == common.FILE_SHA[DATA]
    if (RAW / "complete.json").exists():
        raise FileExistsError("S0 is complete")
    for folder in ("evidence", "startup", "formal", "engine-live"):
        (RAW / folder).mkdir(parents=True, exist_ok=True)
    trial.worker_ready()
    if trial.cmd("docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$",
                 "--format", "{{.Names}}").strip():
        raise RuntimeError("Pre-existing semantic gateway")
    config = common.configurations()["graph"]
    if config != trial.config("fp16", "graph", 8, 2048):
        raise RuntimeError(f"Unexpected SB0 candidate: {config}")
    plan = {"seed_and_load": SCHEDULE, "config": config, "data_sha256": common.FILE_SHA[DATA],
            "formal_requests": 600, "worker": 6, "started_at": utc_now()}
    dump(RAW / "schedule.json", plan)
    deployment_evidence()
    state = trial.start(config, "SB0")
    if not state["available"]:
        raise RuntimeError(f"SB0 model could not start: {state}")
    dump(RAW / "evidence/services-before.json", service_snapshot())
    runtime, keys = trial.OnlineRuntime(RAW), {}
    groups = {}
    try:
        runtime.start()
        keys = trial.create_keys()
        token = keys["candidate"][1]
        client = trial.SemanticClient(runtime.client.gateway_url, runtime.client.rerank_url,
                                      rewrite=False, rerank=False)
        questions = trial.read(DATA)
        if not (RAW / "evidence/probe.json").exists():
            for orphan in (RAW / "evidence").glob("probe-engine-*.jsonl"):
                orphan.rename(orphan.with_suffix(f".orphan-{int(time.time())}.jsonl"))
            probes(questions, client, token)
        for seed, load in SCHEDULE:
            label = f"seed{seed}-c{load}"
            folder = RAW / "formal" / label
            if (folder / "summary.json").exists():
                groups[label] = common.read(folder / "summary.json")
                continue
            if folder.exists():
                common.archive(folder)
            live = RAW / "engine-live" / f"{label}.jsonl"
            if live.exists():
                live.rename(live.with_suffix(f".orphan-{int(time.time())}.jsonl"))
            ordered = questions[:]
            random.Random(seed).shuffle(ordered)
            stop = threading.Event()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                sampled = pool.submit(watch_engine, stop, live)
                try:
                    groups[label] = common.collect(folder, config, "SB0", ordered, load, client, token,
                                                   score_record, "s0_profile")
                finally:
                    stop.set()
                    sampled.result()
            dump(RAW / "progress.json", groups)
        dump(RAW / "evidence/services-after.json", service_snapshot())
    finally:
        try:
            if keys:
                trial.remove_keys(keys)
        finally:
            runtime.stop()
    dump(RAW / "complete.json", {"groups": groups, "ended_at": utc_now(), "temporary_keys_removed": True})


if __name__ == "__main__":
    main()
