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
from m6_run import trial
from m0_summarize import resource_stats
from s0_report import failure_counts
from stage3_run import DEV, DEV_SHA, dump, score_record, utc_now, worker_concurrency

ROOT = common.ROOT
RAW = ROOT / "raw/S1"
MODEL = "enterprise-rag-s1-temp"
SEED = 4160
SCHEDULE = [(4, (10, 20)), (6, (20, 10)), (8, (10, 20)), (10, (20, 10)), (12, (10, 20))]
DEPLOYMENT_FREE_MIB = 512
MIN_SCREENING_FREE_MIB = 128


def compose_worker(slots):
    override = RAW / "config" / f"worker-{slots}.yaml"
    override.write_text(f'services:\n  worker:\n    environment:\n      CELERY_WORKER_AMOUNT: "{slots}"\n',
                        encoding="utf-8")
    subprocess.run(["docker", "compose", "-f", "docker-compose.yaml", "-f", str(override),
                    "up", "-d", "--no-deps", "worker"], cwd="__DIFY_COMPOSE_DIR__", check=True, timeout=90)
    deadline = time.monotonic() + 110
    while time.monotonic() < deadline:
        if worker_concurrency() == [slots]:
            reply = profile.celery_totals()
            if reply["workers"]:
                return reply
        time.sleep(2)
    raise RuntimeError(f"Worker {slots} did not become ready")


def assemble(rows, groups, before, after):
    task_changes = {}
    if before["workers"] and after["workers"] and before["workers"].keys() == after["workers"].keys():
        for key in before["workers"]:
            names = set(before["workers"][key]) | set(after["workers"][key])
            for name in names:
                delta = after["workers"][key].get(name, 0) - before["workers"][key].get(name, 0)
                if delta:
                    task_changes[name] = task_changes.get(name, 0) + delta
    all_fail = failure_counts(rows)
    return {"groups": groups, "failure_counts": all_fail, "task_changes": task_changes}


def group_run(slots, load, qs, config, client, key):
    label = f"w{slots}-c{load}"
    folder = RAW / "formal" / label
    monitor_path = RAW / "engine-live" / f"{label}.jsonl"
    if (folder / "s1-summary.json").exists():
        saved = common.read(folder / "s1-summary.json")
        return saved, trial.read(folder / "full/requests.jsonl")
    if folder.exists():
        common.archive(folder)
    if monitor_path.exists():
        monitor_path.rename(monitor_path.with_suffix(f".orphan-{int(time.time())}.jsonl"))
    stop = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        sampled = pool.submit(profile.watch_engine, stop, monitor_path)
        try:
            g = common.collect(folder, config, f"W{slots}", qs, load, client, key, score_record, "s1_worker",
                               expected_worker=slots)
        finally:
            stop.set()
            sampled.result()
    records = trial.read(folder / "full/requests.jsonl")
    g["free_mib_min"] = resource_stats(folder)["free_mib"]["min"]
    g["model_health"] = common.endpoint_ready()
    dump(folder / "s1-summary.json", g)
    print(f"{label} SLO={g['slo']}, minimum GPU free={g['free_mib_min']} MiB, model healthy={g['model_health']}", flush=True)
    return g, records


def checks(minimum, g, records):
    reasons = []
    if not g["model_health"]:
        reasons.append("model_health_failed")
    if not g["slo"]:
        reasons.append("slo_failed")
    if any("out of memory" in (r.get("failure_reason") or "").lower() for r in records):
        reasons.append("oom_request")
    if g["free_mib_min"] is None or g["free_mib_min"] < minimum:
        reasons.append("insufficient_sampled_gpu_headroom")
    return reasons


def main():
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    common.RAW = trial.RAW = profile.RAW = RAW
    trial.MODEL = profile.MODEL = MODEL
    for folder in ("evidence", "startup", "formal", "engine-live", "config"):
        (RAW / folder).mkdir(parents=True, exist_ok=True)
    if (RAW / "complete.json").exists():
        raise FileExistsError("S1 is complete")
    if hashlib.sha256(DEV.read_bytes()).hexdigest() != DEV_SHA:
        raise RuntimeError("Frozen dev set fingerprint mismatch")
    questions = trial.read(DEV)
    assert len(questions) == len({q["question_id"] for q in questions}) == 80
    random.Random(SEED).shuffle(questions)
    config = common.configurations()["graph"]
    assert config == trial.config("fp16", "graph", 8, 2048)
    trial.worker_ready()
    if trial.cmd("docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$",
                 "--format", "{{.Names}}").strip():
        raise RuntimeError("Pre-existing semantic gateway")
    dump(RAW / "schedule.json", {
        "schedule": SCHEDULE, "seed": SEED, "dev_sha256": DEV_SHA, "config": config,
        "s0_fixture_min_free_mib": 242, "additional_arm_min_free_mib": DEPLOYMENT_FREE_MIB,
        "screening_sanity_min_free_mib": MIN_SCREENING_FREE_MIB, "started_at": utc_now(),
    })
    profile.deployment_evidence()
    started = trial.start(config, "SB0")
    if not started["available"]:
        raise RuntimeError(f"SB0 model start failed: {started}")
    before = profile.service_snapshot()
    dump(RAW / "evidence/services-before.json", before)
    api = " ".join(before["dify-api-1"]["processes"])
    if not ("--workers 1 " in api and "--worker-connections 10 " in api):
        raise RuntimeError("Gunicorn configuration differs from S0")
    app_runtime, keys, results = trial.OnlineRuntime(RAW), {}, {}
    stop_reasons = []
    try:
        app_runtime.start()
        keys = trial.create_keys()
        key = keys["candidate"][1]
        client = trial.SemanticClient(app_runtime.client.gateway_url, app_runtime.client.rerank_url,
                                      rewrite=False, rerank=False)
        for slots, loads in SCHEDULE:
            if stop_reasons:
                break
            worker_before = compose_worker(slots)
            snapshot = profile.service_snapshot()
            assert all(snapshot[name]["container_id"] == before[name]["container_id"]
                       for name in ("dify-api-1", "dify-nginx-1", MODEL))
            assert all(snapshot[name]["restart_count"] == before[name]["restart_count"]
                       for name in ("dify-api-1", "dify-nginx-1", MODEL))
            cmd = " ".join(snapshot["dify-worker-1"]["processes"])
            if f"-P gevent -c {slots} " not in cmd or "--prefetch-multiplier=1" not in cmd:
                raise RuntimeError(f"Celery effective settings differ from the planned arm {slots}")
            dump(RAW / "evidence" / f"w{slots}-services.json", snapshot)
            groups, records = {}, []
            for load in loads:
                g, rows = group_run(slots, load, questions, config, client, key)
                groups[str(load)] = g
                records.extend(rows)
                failures = checks(MIN_SCREENING_FREE_MIB, g, rows)
                if g["model_health"] is False or "oom_request" in failures:
                    stop_reasons.extend(f"W{slots}/c{load}: {reason}" for reason in failures)
                    break
            worker_after = profile.celery_totals()
            results[str(slots)] = assemble(records, groups, worker_before, worker_after)
            dump(RAW / "progress.json", results)
            threshold = DEPLOYMENT_FREE_MIB if slots >= 8 else MIN_SCREENING_FREE_MIB
            for load, g in groups.items():
                why = checks(threshold, g, [r for r in records if not r["success"]])
                stop_reasons.extend(f"W{slots}/c{load}: {reason} (threshold {threshold} MiB)" for reason in why)
            latest = profile.service_snapshot()
            for name in ("dify-api-1", "dify-nginx-1", "dify-worker-1", MODEL):
                if (latest[name]["oom_killed"] or latest[name]["restart_count"] != snapshot[name]["restart_count"]
                        or latest[name]["container_id"] != snapshot[name]["container_id"]):
                    stop_reasons.append(f"W{slots}: {name} changed, restarted, or was OOM-killed")
            if stop_reasons:
                print("S1 will skip higher slots: " + "; ".join(stop_reasons), flush=True)
        dump(RAW / "evidence/services-after.json", profile.service_snapshot())
    finally:
        try:
            if keys:
                trial.remove_keys(keys)
        finally:
            app_runtime.stop()
    dump(RAW / "complete.json", {"arms": results, "stop_reasons": list(dict.fromkeys(stop_reasons)),
                                 "not_run": [n for n, _ in SCHEDULE if str(n) not in results],
                                 "ended_at": utc_now(), "temporary_keys_removed": True})


if __name__ == "__main__":
    main()
