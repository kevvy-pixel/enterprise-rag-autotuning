import concurrent.futures
import hashlib
import os
import random
import threading
import time

import m6_run as common
import s0_run as profile
import s1_run as service
import s4_run as joint
from m0_summarize import engine_stats, resource_stats
from m6_run import trial
from s3_run import get_limit
from stage3_run import dump, run_group, score_record, utc_now, worker_concurrency

ROOT = common.ROOT
RAW = ROOT / "raw/S5"
MODEL = "enterprise-rag-s5-temp"
S4_RESULT = ROOT / "reports/S4-服务与推理联合搜索统计.json"
SCHEDULE = [
    (4560, (10, 20), ("sb0", "candidate")),
    (4561, (20, 10), ("candidate", "sb0")),
    (4562, (10, 20), ("sb0", "candidate")),
]
STABILITY_SECONDS = 900
STABILITY_CONCURRENCY = 20
STABILITY_SEED = 4563
ARMS = {
    "sb0": {"worker": 6, "model": trial.config("fp16", "graph", 8, 2048)},
    "candidate": {"worker": 8, "model": trial.config("fp16", "graph", 8, 1024)},
}


def archive_if_present(path):
    if path.exists():
        common.archive(path)


def measure(path, arm, questions, load, client, key, *, duration=None):
    params = ARMS[arm]
    if (path / "s5-summary.json").is_file():
        return common.read(path / "s5-summary.json")
    archive_if_present(path)
    live = RAW / "engine-live" / f"{path.name}.jsonl"
    archive_if_present(live)
    if duration is None:
        stop = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            sample = pool.submit(profile.watch_engine, stop, live)
            try:
                stats = common.collect(path, params["model"], arm, questions, load, client, key, score_record,
                                       "s5_formal", expected_worker=params["worker"])
            finally:
                stop.set()
                sample.result()
    else:
        path.mkdir()
        warm = [next(q for q in questions if q["question_type"] == kind) for kind in trial.KINDS]
        check = run_group(path / "warmup", warm, arm, client, key, 3, phase="s5_stability_warmup",
                          scorer=score_record, expected_worker=params["worker"])
        if not all(r["success"] for r in check):
            raise RuntimeError("S5 stability warmup failed")
        (path / "engine-before.prom").write_text(trial.metrics(), encoding="utf-8")
        stop = threading.Event()
        print(f"Starting {arm} sustained load for {duration}s at concurrency {load}", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            monitors = [pool.submit(profile.watch_engine, stop, live),
                        pool.submit(trial.sample_resources, stop, path / "resources.jsonl")]
            try:
                records = run_group(path / "full", questions, arm, client, key, load, phase="s5_stability",
                                    scorer=score_record, record_upstream_failures=True,
                                    expected_worker=params["worker"], duration_s=duration)
            finally:
                stop.set()
                for future in monitors:
                    future.result()
        (path / "engine-after.prom").write_text(trial.metrics(), encoding="utf-8")
        good = [r for r in records if r["success"]]
        resource = resource_stats(path)
        stats = trial.stats(records, params["model"], resource["used_mib"]["max"])
        stats.update(engine=engine_stats(path, good), order=[q["question_id"] for q in questions],
                     ended_at=utc_now(), duration_s=duration)
    stats["free_mib_min"] = resource_stats(path)["free_mib"]["min"]
    stats["model_healthy"] = common.endpoint_ready()
    manifest = common.read(path / "full/manifest.json")
    stats["scheduler_cancelled"] = manifest.get("scheduler_cancelled", False)
    dump(path / "s5-summary.json", stats)
    print(f"Finished {path.name}: {stats['success']}/{stats['requests']}, SLO={stats['slo']}, "
          f"minimum GPU free={stats['free_mib_min']} MiB", flush=True)
    return stats


def startup_test(arm, tag):
    state = joint.start_engine(ARMS[arm]["model"], tag)
    state["free_mib_after_ready"] = None
    if state["available"]:
        free = trial.cmd("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits").split()[0]
        if free.isdigit():
            state["free_mib_after_ready"] = float(free)
    if not state["available"] or (state["free_mib_after_ready"] or 0) < 128:
        raise RuntimeError(f"Unhealthy startup for {arm}: {state}")
    return state


def check_fixed(now, initial, slots, worker_id):
    joint.verify_service(now, initial, slots)
    worker = now["dify-worker-1"]
    if worker["container_id"] != worker_id or worker["oom_killed"] or worker["restart_count"]:
        raise RuntimeError("Worker unexpectedly changed or restarted during S5")


def main():
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    common.RAW = trial.RAW = profile.RAW = service.RAW = joint.RAW = RAW
    trial.MODEL = profile.MODEL = joint.MODEL = MODEL
    for key in ("startup", "evidence", "config", "formal", "stability", "engine-live"):
        (RAW / key).mkdir(parents=True, exist_ok=True)
    if (RAW / "complete.json").exists():
        raise FileExistsError("S5 already complete")
    if common.read(S4_RESULT)["s5_finalists"] != ["w8-s8-b1024"]:
        raise RuntimeError("S5 candidate does not match the verified S4 report")
    path = common.MAIN_DATA
    assert hashlib.sha256(path.read_bytes()).hexdigest() == common.FILE_SHA[path]
    questions = trial.read(path)
    assert len(questions) == len({q["question_id"] for q in questions}) == 100
    trial.worker_ready()
    if trial.cmd("docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$",
                 "--format", "{{.Names}}").strip():
        raise RuntimeError("Pre-existing semantic gateway")
    dump(RAW / "schedule.json", {"schedule": SCHEDULE, "arms": ARMS, "formal_requests": 1200,
                                "stability_seconds_each": STABILITY_SECONDS, "stability_load": STABILITY_CONCURRENCY,
                                "stability_order": ["candidate", "sb0"], "stability_seed": STABILITY_SEED,
                                "dataset_sha256": common.FILE_SHA[path], "started_at": utc_now(),
                                "max_failure_pct": 5, "overall_p95_limit_s": 20, "min_paired_exact_gain_pct": 10,
                                "min_memory_free_mib": 512})
    profile.deployment_evidence()
    admission = get_limit()
    assert admission["value"] is None and admission["effective"] == 0
    dump(RAW / "evidence/admission.json", admission)
    initial = profile.service_snapshot()
    api = " ".join(initial["dify-api-1"]["processes"])
    assert "--workers 1 " in api and "--worker-connections 10 " in api
    dump(RAW / "evidence/services-before.json", initial)

    runtime, keys, groups, stability, startups = trial.OnlineRuntime(RAW), {}, {}, {}, {}
    active_arm = None
    active_worker = 6

    def activate(arm, tag):
        nonlocal active_arm, active_worker
        slots = ARMS[arm]["worker"]
        if active_worker != slots:
            service.compose_worker(slots)
            active_worker = slots
        if active_arm != arm or not common.endpoint_ready():
            state = startup_test(arm, tag)
            startups[tag] = {"arm": arm, **state}
            dump(RAW / "startup-progress.json", startups)
            active_arm = arm
        now = profile.service_snapshot()
        check_fixed(now, initial, slots, now["dify-worker-1"]["container_id"])
        dump(RAW / "evidence" / f"{tag}-services.json", now)
        return now["dify-worker-1"]["container_id"]

    def checkpoint(label, stats, arm, worker_id):
        check_fixed(profile.service_snapshot(), initial, ARMS[arm]["worker"], worker_id)
        if not stats["model_healthy"] or stats["scheduler_cancelled"]:
            raise RuntimeError(f"Model health or OOM interrupted {label}")
        dump(RAW / "progress.json", {"formal": groups, "stability": stability})

    try:
        runtime.start()
        keys = trial.create_keys()
        key = keys["candidate"][1]
        client = trial.SemanticClient(runtime.client.gateway_url, runtime.client.rerank_url, rewrite=False, rerank=False)
        for seed, loads, arms in SCHEDULE:
            ordered = questions[:]
            random.Random(seed).shuffle(ordered)
            for arm in arms:
                labels = [f"{arm}-seed{seed}-c{load}" for load in loads]
                if all((RAW / "formal" / label / "s5-summary.json").is_file() for label in labels):
                    for label in labels:
                        groups[label] = common.read(RAW / "formal" / label / "s5-summary.json")
                    continue
                worker_id = activate(arm, f"formal-{arm}-seed{seed}")
                for load, label in zip(loads, labels, strict=True):
                    stats = measure(RAW / "formal" / label, arm, ordered, load, client, key)
                    groups[label] = stats
                    checkpoint(label, stats, arm, worker_id)
        ordered = questions[:]
        random.Random(STABILITY_SEED).shuffle(ordered)
        for arm in ("candidate", "sb0"):
            label = f"sustain-{arm}-c{STABILITY_CONCURRENCY}"
            folder = RAW / "stability" / label
            if (folder / "s5-summary.json").is_file():
                stability[arm] = common.read(folder / "s5-summary.json")
                continue
            worker_id = activate(arm, label)
            stats = measure(folder, arm, ordered, STABILITY_CONCURRENCY, client, key, duration=STABILITY_SECONDS)
            stability[arm] = stats
            checkpoint(label, stats, arm, worker_id)
        dump(RAW / "evidence/services-after.json", profile.service_snapshot())
    finally:
        try:
            if keys:
                trial.remove_keys(keys)
        finally:
            runtime.stop()
    dump(RAW / "complete.json", {"formal": groups, "stability": stability, "startup": startups,
                                 "ended_at": utc_now(), "temporary_keys_removed": True})


if __name__ == "__main__":
    main()
