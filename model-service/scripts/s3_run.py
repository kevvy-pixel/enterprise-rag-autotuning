import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import threading
import time

import m6_run as common
import s0_run as profile
import s1_run as service
from m0_summarize import resource_stats
from m6_run import trial
from stage3_run import APPS, DEV, DEV_SHA, app_python, dump, score_record, utc_now, worker_concurrency

ROOT = common.ROOT
RAW = ROOT / "raw/S3"
MODEL = "enterprise-rag-s3-temp"
WORKER = 8
SCHEDULE = [(4360, (10, 20), (0, 8)), (4361, (20, 10), (8, 0))]
QUEUE = "workflow_based_app_execution"
BROKER_MONITOR = """
import json
import select
import sys
import time
from celery_entrypoint import celery

with celery.connection_for_read() as connection:
    connection.ensure_connection(max_retries=2)
    if connection.transport.driver_type != "redis":
        print(json.dumps({"unavailable": connection.transport.driver_type}), flush=True)
        sys.exit(0)
    channel = connection.channel()
    while True:
        at = time.perf_counter()
        try:
            print(json.dumps({"monotonic": at, "broker_pending": channel._size("workflow_based_app_execution")}), flush=True)
        except Exception as exc:
            print(json.dumps({"monotonic": at, "error": type(exc).__name__}), flush=True)
        if select.select([sys.stdin], [], [], 1)[0]:
            break
"""


def get_limit():
    text = app_python(f"""
import json
from app import app
from configs import dify_config
from extensions.ext_database import db
from models import App
from services.app_generate_service import AppGenerateService
with app.app_context(), db.session() as session:
    target = session.get(App, {APPS["candidate"]!r})
    print(json.dumps(dict(value=target.max_active_requests,
                          effective=AppGenerateService._get_max_active_requests(target),
                          default=dify_config.APP_DEFAULT_ACTIVE_REQUESTS,
                          global_max=dify_config.APP_MAX_ACTIVE_REQUESTS)))
""")
    return json.loads(text.splitlines()[-1])


def change_limit(expected, target):
    text = app_python(f"""
import json
from sqlalchemy import update
from app import app
from extensions.ext_database import db
from models import App
from services.app_generate_service import AppGenerateService
with app.app_context(), db.session() as session:
    result = session.execute(update(App).where(
        App.id == {APPS["candidate"]!r},
        App.max_active_requests.isnot_distinct_from({expected!r})
    ).values(max_active_requests={target!r}, updated_at=App.updated_at))
    if result.rowcount != 1:
        raise RuntimeError("Concurrent change to test application active-request limit")
    session.commit()
    item = session.get(App, {APPS["candidate"]!r})
    print(json.dumps(dict(value=item.max_active_requests,
                          effective=AppGenerateService._get_max_active_requests(item))))
""")
    result = json.loads(text.splitlines()[-1])
    assert result["value"] == target and result["effective"] == (target or 0)
    return result


def broker_trace_path(label):
    return RAW / "broker-live" / f"{label}.jsonl"


def samples_in(path, start, stop, key):
    if not path.is_file():
        return []
    return [r[key] for r in trial.read(path) if r.get(key) is not None and start <= r["monotonic"] <= stop]


def collect(seed, cap, load, qs, config, client, key):
    label = f"cap{cap}-seed{seed}-c{load}"
    path = RAW / "formal" / label
    engine = RAW / "engine-live" / f"{label}.jsonl"
    broker = broker_trace_path(label)
    if (path / "s3-summary.json").is_file():
        return common.read(path / "s3-summary.json")
    if path.exists():
        common.archive(path)
    for item in (engine, broker):
        if item.exists():
            item.rename(item.with_suffix(f".orphan-{int(time.time())}.jsonl"))
    stop = threading.Event()
    with broker.open("w", encoding="utf-8") as out, broker.with_suffix(".stderr.log").open("w", encoding="utf-8") as err:
        probe = subprocess.Popen(["docker", "exec", "-i", "dify-worker-1", "python", "-u", "-c", BROKER_MONITOR],
                                 stdin=subprocess.PIPE, stdout=out, stderr=err)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            sampled = pool.submit(profile.watch_engine, stop, engine)
            try:
                stats = common.collect(path, config, f"CAP{cap}", qs, load, client, key, score_record,
                                       "s3_admission", expected_worker=WORKER)
            finally:
                stop.set()
                try:
                    probe.communicate(input=b"stop\n", timeout=10)
                except subprocess.TimeoutExpired:
                    probe.kill()
                    probe.communicate(timeout=5)
                sampled.result()
    records = trial.read(path / "full/requests.jsonl")
    start = min(r["start_monotonic"] for r in records)
    end = max(r["end_monotonic"] for r in records)
    depth = samples_in(broker, start, end, "broker_pending")
    waiting = samples_in(engine, start, end, "waiting")
    stats.update({
        "broker_pending_peak": max(depth, default=None), "broker_samples": len(depth),
        "broker_positive_samples": sum(n > 0 for n in depth),
        "model_waiting_peak": max(waiting, default=None), "model_waiting_samples": len(waiting),
        "free_mib_min": resource_stats(path)["free_mib"]["min"],
        "failure_status": {str(code): sum(r.get("http_status") == code and not r["success"] for r in records)
                           for code in sorted({r["http_status"] for r in records if r.get("http_status") is not None
                                               and not r["success"]})},
        "http_429": sum(r.get("http_status") == 429 for r in records),
        "timeouts": sum(r.get("timed_out", False) for r in records),
        "before_dify": sum(not r["sent"] for r in records),
        "model_healthy": common.endpoint_ready(),
    })
    dump(path / "s3-summary.json", stats)
    print(f"{label}: broker pending peak={stats['broker_pending_peak']}, vLLM waiting peak={stats['model_waiting_peak']}, "
          f"429={stats['http_429']}, min free={stats['free_mib_min']} MiB, SLO={stats['slo']}", flush=True)
    assert stats["model_healthy"]
    return stats


def main():
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    common.RAW = trial.RAW = profile.RAW = service.RAW = RAW
    trial.MODEL = profile.MODEL = MODEL
    for name in ("evidence", "startup", "formal", "engine-live", "broker-live", "config"):
        (RAW / name).mkdir(parents=True, exist_ok=True)
    if (RAW / "complete.json").is_file():
        raise FileExistsError("S3 is complete")
    if hashlib.sha256(DEV.read_bytes()).hexdigest() != DEV_SHA:
        raise RuntimeError("Frozen dev set fingerprint mismatch")
    questions = trial.read(DEV)
    assert len(questions) == len({q["question_id"] for q in questions}) == 80
    config = common.configurations()["graph"]
    assert config == trial.config("fp16", "graph", 8, 2048)
    trial.worker_ready()
    if trial.cmd("docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$",
                 "--format", "{{.Names}}").strip():
        raise RuntimeError("Pre-existing semantic gateway")
    dump(RAW / "schedule.json", {"schedule": SCHEDULE, "dev_sha256": DEV_SHA, "config": config, "worker": WORKER,
                                "celery_queue": QUEUE, "formal_max": 640, "started_at": utc_now()})
    profile.deployment_evidence()
    baseline = get_limit()
    if baseline["value"] is not None or baseline["effective"] != 0:
        raise RuntimeError("App limit differs from S2 baseline; check for previous interrupted run")
    dump(RAW / "evidence/app-limit-before.json", baseline)
    source = app_python("import inspect; from core.app.features.rate_limiting import RateLimit; print(inspect.getsource(RateLimit))")
    (RAW / "evidence/rate_limiting.py").write_text(source, encoding="utf-8")
    if not trial.start(config, "SB0")["available"]:
        raise RuntimeError("CUDA Graph startup failed")
    service.compose_worker(WORKER)
    before = profile.service_snapshot()
    api_cmd = " ".join(before["dify-api-1"]["processes"])
    assert "--worker-connections 10 " in api_cmd and "--workers 1 " in api_cmd
    assert worker_concurrency() == [WORKER]
    dump(RAW / "evidence/services-before.json", before)
    gateway, keys, groups = trial.OnlineRuntime(RAW), {}, {}
    active = None
    real_queue = None
    try:
        gateway.start()
        keys = trial.create_keys()
        key = keys["candidate"][1]
        client = trial.SemanticClient(gateway.client.gateway_url, gateway.client.rerank_url,
                                     rewrite=False, rerank=False)
        for seed, loads, caps in SCHEDULE:
            ordered = questions[:]
            random.Random(seed).shuffle(ordered)
            for cap in caps:
                if cap and not real_queue:
                    print("No pending requests observed in first 20-concurrency baseline; skipping cap arm.", flush=True)
                    continue
                target = cap or None
                actual = get_limit()
                if actual["value"] != active:
                    raise RuntimeError("App limit changed outside the experiment")
                if target != active:
                    dump(RAW / "evidence/app-limit-transition.json", {"from": active, "to": target})
                    change_limit(active, target)
                    active = target
                for load in loads:
                    label = f"cap{cap}-seed{seed}-c{load}"
                    g = collect(seed, cap, load, ordered, config, client, key)
                    groups[label] = g
                    if not cap and load == 20 and real_queue is None:
                        real_queue = (g["broker_pending_peak"] or 0) > 0 or (g["model_waiting_peak"] or 0) > 0
                        print(f"Baseline queue evidence found: {real_queue}", flush=True)
                    after = profile.service_snapshot()
                    assert all(after[name]["container_id"] == before[name]["container_id"]
                               and after[name]["restart_count"] == before[name]["restart_count"]
                               and not after[name]["oom_killed"] for name in before)
                    dump(RAW / "progress.json", groups)
    finally:
        try:
            state = get_limit()
            if state["value"] == 8:
                change_limit(8, None)
            restored = get_limit()
            if restored != baseline:
                raise RuntimeError("Test app active-request limit was not restored")
            dump(RAW / "evidence/app-limit-restored.json", restored)
        finally:
            try:
                if keys:
                    trial.remove_keys(keys)
            finally:
                gateway.stop()
    dump(RAW / "complete.json", {"groups": groups, "queue_evidence": real_queue, "ended_at": utc_now(),
                                 "temporary_keys_removed": True})


if __name__ == "__main__":
    main()
