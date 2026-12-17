import concurrent.futures
import hashlib
import os
import random
import subprocess
import threading
from urllib.error import URLError

import m6_run as common
import s0_run as profile
import s1_run as service
from m0_summarize import resource_stats
from m6_run import trial
from s3_run import get_limit
from stage3_run import DEV, DEV_SHA, dump, score_record, utc_now, worker_concurrency

ROOT = common.ROOT
RAW = ROOT / "raw/S4"
MODEL = "enterprise-rag-s4-temp"
SEED = 4460
SCHEDULE = [
    (8, 2048, ((6, (10, 20)), (8, (20, 10)))),
    (8, 1024, ((8, (10, 20)), (6, (20, 10)))),
    (4, 2048, ((6, (10, 20)), (8, (20, 10)))),
    (12, 2048, ((8, (20, 10)), (6, (10, 20)))),
]
SCREENING_FREE_MIB = 128
TARGET_FREE_MIB = 512


def load_group(folder, name, load, slots, ordered, config, client, key):
    if (folder / "s4-summary.json").is_file():
        return common.read(folder / "s4-summary.json")
    if folder.exists():
        common.archive(folder)
    live = RAW / "engine-live" / f"{folder.name}.jsonl"
    if live.exists():
        common.archive(live)
    stop = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        sampler = pool.submit(profile.watch_engine, stop, live)
        try:
            stats = common.collect(folder, config, name, ordered, load, client, key, score_record, "s4_joint",
                                   expected_worker=slots)
        finally:
            stop.set()
            sampler.result()
    resources = resource_stats(folder)
    raw = trial.read(folder / "full/requests.jsonl")
    stats["free_mib_min"] = resources["free_mib"]["min"]
    stats["model_healthy"] = common.endpoint_ready()
    stats["oom_observed"] = any("out of memory" in (r.get("failure_reason") or "").lower() for r in raw)
    dump(folder / "s4-summary.json", stats)
    print(f"{folder.name}: SLO={stats['slo']}, minimum device free={stats['free_mib_min']} MiB", flush=True)
    return stats


def start_engine(config, section):
    resources = RAW / "startup" / f"{section}-resources.jsonl"
    if resources.exists():
        common.archive(resources)
    stop = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        sampling = pool.submit(trial.sample_resources, stop, resources)
        try:
            return trial.start(config, section)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError) as exc:
            return {"available": False, "reason": f"{type(exc).__name__}: model startup did not complete"}
        finally:
            stop.set()
            sampling.result()


def verify_service(snapshot, before, slots):
    for name in ("dify-api-1", "dify-nginx-1", MODEL):
        if (snapshot[name]["container_id"] != before[name]["container_id"] or
                snapshot[name]["restart_count"] != before[name]["restart_count"] or snapshot[name]["oom_killed"]):
            raise RuntimeError(f"Fixed service {name} changed or restarted")
    cmd = " ".join(snapshot["dify-worker-1"]["processes"])
    if f"-P gevent -c {slots} " not in cmd or "--prefetch-multiplier=1" not in cmd:
        raise RuntimeError(f"Expected Celery worker slot count {slots} and prefetch 1")


def main():
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    common.RAW = trial.RAW = profile.RAW = service.RAW = RAW
    trial.MODEL = profile.MODEL = MODEL
    for folder in ("config", "evidence", "startup", "formal", "engine-live"):
        (RAW / folder).mkdir(parents=True, exist_ok=True)
    if (RAW / "complete.json").exists():
        raise FileExistsError("S4 already finished")
    assert hashlib.sha256(DEV.read_bytes()).hexdigest() == DEV_SHA
    questions = trial.read(DEV)
    assert len(questions) == len({q["question_id"] for q in questions}) == 80
    random.Random(SEED).shuffle(questions)
    trial.worker_ready()
    if trial.cmd("docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$",
                 "--format", "{{.Names}}").strip():
        raise RuntimeError("Pre-existing semantic gateway")
    plan = {"schedule": SCHEDULE, "seed": SEED, "dataset_sha256": DEV_SHA,
            "startup_safety_floor_mib": SCREENING_FREE_MIB, "target_free_mib": TARGET_FREE_MIB,
            "baseline": "w6-s8-b2048", "planned_formal_requests": 1280, "started_at": utc_now()}
    dump(RAW / "schedule.json", plan)
    profile.deployment_evidence()
    admission = get_limit()
    assert admission["effective"] == 0 and admission["value"] is None
    dump(RAW / "evidence/admission.json", admission)
    before = profile.service_snapshot()
    api = " ".join(before["dify-api-1"]["processes"])
    assert "--workers 1 " in api and "--worker-connections 10 " in api
    dump(RAW / "evidence/services-before.json", before)

    gateway, keys, groups, status, unavailable = trial.OnlineRuntime(RAW), {}, {}, {}, {}
    current_worker = 6
    try:
        gateway.start()
        keys = trial.create_keys()
        key = keys["candidate"][1]
        client = trial.SemanticClient(gateway.client.gateway_url, gateway.client.rerank_url,
                                     rewrite=False, rerank=False)
        for seqs, batch, arms in SCHEDULE:
            name = f"s{seqs}-b{batch}"
            config = trial.config("fp16", "graph", seqs, batch)
            state = start_engine(config, name)
            status[name] = state
            gpu_free = trial.cmd("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits").split()[0]
            state["startup_free_mib"] = float(gpu_free) if gpu_free.isdigit() else None
            dump(RAW / "startup-status.json", status)
            if not state["available"] or state["startup_free_mib"] is None or state["startup_free_mib"] < SCREENING_FREE_MIB:
                unavailable[name] = state["reason"] if not state["available"] else "startup GPU free below safety floor"
                print(f"Skipping {name}: {unavailable[name]}", flush=True)
                continue
            for slots, loads in arms:
                if not common.endpoint_ready():
                    retry_tag = name + "-recover"
                    state_recover = start_engine(config, retry_tag)
                    status[retry_tag] = state_recover
                    if not state_recover["available"]:
                        unavailable[f"w{slots}-{name}"] = state_recover["reason"]
                        continue
                if slots != current_worker:
                    service.compose_worker(slots)
                    current_worker = slots
                if worker_concurrency() != [slots]:
                    raise RuntimeError(f"Worker {slots} was not effective")
                arm = f"w{slots}-{name}"
                snapshot = profile.service_snapshot()
                verify_service(snapshot, before, slots)
                dump(RAW / "evidence" / f"{arm}-services.json", snapshot)
                for load in loads:
                    folder = RAW / "formal" / f"{arm}-c{load}"
                    try:
                        stats = load_group(folder, arm, load, slots, questions, config, client, key)
                    except (URLError, TimeoutError, RuntimeError) as exc:
                        if common.endpoint_ready():
                            raise
                        unavailable[folder.name] = f"engine unavailable: {type(exc).__name__}"
                        print(f"Skipping remainder of {arm}: model did not stay online", flush=True)
                        break
                    groups[folder.name] = stats
                    dump(RAW / "progress.json", groups)
                    current = profile.service_snapshot()
                    verify_service(current, before, slots)
                    verify_service(current, snapshot, slots)
                    if current["dify-worker-1"]["container_id"] != snapshot["dify-worker-1"]["container_id"]:
                        raise RuntimeError(f"Worker restarted under load in {arm}")
                    if not stats["model_healthy"] or stats["oom_observed"] or (
                        stats["free_mib_min"] is None or stats["free_mib_min"] < SCREENING_FREE_MIB
                    ):
                        unavailable[arm] = "runtime GPU safety or health guard"
                        print(f"Stopping {arm}: runtime GPU safety or health guard", flush=True)
                        break
            dump(RAW / "availability-progress.json", unavailable)
    finally:
        try:
            if keys:
                trial.remove_keys(keys)
        finally:
            gateway.stop()
    dump(RAW / "complete.json", {"groups": groups, "startup": status, "unavailable": unavailable,
                                 "ended_at": utc_now(), "temporary_keys_removed": True})


if __name__ == "__main__":
    main()
