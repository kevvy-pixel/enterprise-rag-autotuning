import concurrent.futures
import hashlib
import os
import random
import re
import subprocess
import threading
import time

import m6_run as common
import s0_run as profile
import s1_run as service
from m0_summarize import resource_stats
from m6_run import trial
from stage3_run import DEV, DEV_SHA, dump, score_record, utc_now, worker_concurrency

ROOT = common.ROOT
RAW = ROOT / "raw/S2"
MODEL = "enterprise-rag-s2-temp"
WORKER = 8
CONTROLS = ("dify-worker-1", "dify-nginx-1", MODEL)
SCHEDULE = [
    (4260, (10, 20), (10, 20)),
    (4261, (20, 10), (20, 10)),
]


def api_connections(snapshot):
    text = " ".join(snapshot["dify-api-1"]["processes"])
    matches = re.findall(r"--worker-connections\s+(\d+)", text)
    if not matches or len(set(matches)) != 1 or "--workers 1 " not in text:
        raise RuntimeError("Gunicorn process settings cannot be attributed")
    return int(matches[0])


def switch_api(connections, before):
    args = ["docker", "compose", "-f", "docker-compose.yaml"]
    if connections != 10:
        override = RAW / "config" / f"api-connections-{connections}.yaml"
        override.write_text(f'services:\n  api:\n    environment:\n      SERVER_WORKER_CONNECTIONS: "{connections}"\n',
                            encoding="utf-8")
        args.extend(["-f", str(override)])
    subprocess.run([*args, "up", "-d", "--no-deps", "--wait", "--wait-timeout", "130", "api"],
                   check=True, cwd="__DIFY_COMPOSE_DIR__", timeout=155)
    actual = profile.service_snapshot()
    assert api_connections(actual) == connections and worker_concurrency() == [WORKER]
    for name in CONTROLS:
        assert actual[name]["container_id"] == before[name]["container_id"]
        assert actual[name]["restart_count"] == before[name]["restart_count"]
        assert not actual[name]["oom_killed"]
    return actual


def run_measurement(seed, slots, load, qs, config, client, key):
    label = f"a{slots}-seed{seed}-c{load}"
    path = RAW / "formal" / label
    monitor_path = RAW / "engine-live" / f"{label}.jsonl"
    if (path / "s2-summary.json").is_file():
        return common.read(path / "s2-summary.json")
    if path.exists():
        common.archive(path)
    if monitor_path.exists():
        monitor_path.rename(monitor_path.with_suffix(f".orphan-{int(time.time())}.jsonl"))
    stop = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        sampled = pool.submit(profile.watch_engine, stop, monitor_path)
        try:
            stats = common.collect(path, config, f"A{slots}", qs, load, client, key, score_record, "s2_api",
                                   expected_worker=WORKER)
        finally:
            stop.set()
            sampled.result()
    stats["free_mib_min"] = resource_stats(path)["free_mib"]["min"]
    stats["model_health"] = common.endpoint_ready()
    dump(path / "s2-summary.json", stats)
    print(f"{label} SLO={stats['slo']}, minimum GPU free={stats['free_mib_min']} MiB", flush=True)
    records = trial.read(path / "full/requests.jsonl")
    if not stats["model_health"] or any("out of memory" in (r.get("failure_reason") or "").lower() for r in records):
        raise RuntimeError(f"Model OOM or unhealthy in {label}")
    return stats


def main():
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    common.RAW = trial.RAW = profile.RAW = service.RAW = RAW
    trial.MODEL = profile.MODEL = MODEL
    for folder in ("evidence", "startup", "formal", "engine-live", "config"):
        (RAW / folder).mkdir(parents=True, exist_ok=True)
    if (RAW / "complete.json").is_file():
        raise FileExistsError("S2 is complete")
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
    dump(RAW / "schedule.json", {"schedule": SCHEDULE, "dev_sha256": DEV_SHA, "config": config,
                                "worker": WORKER, "started_at": utc_now(), "formal_count": 640,
                                "screening_gain_pct": 5, "screening_loss_limit_pct": 5})
    profile.deployment_evidence()
    if not trial.start(config, "SB0")["available"]:
        raise RuntimeError("CUDA Graph did not initialize")
    service.compose_worker(WORKER)
    before = profile.service_snapshot()
    assert api_connections(before) == 10
    dump(RAW / "evidence/services-before.json", before)
    current = 10
    arm_start = before
    gateway, keys, groups = trial.OnlineRuntime(RAW), {}, {}
    try:
        gateway.start()
        keys = trial.create_keys()
        key = keys["candidate"][1]
        client = trial.SemanticClient(gateway.client.gateway_url, gateway.client.rerank_url,
                                      rewrite=False, rerank=False)
        for seed, loads, arms in SCHEDULE:
            ordered = questions[:]
            random.Random(seed).shuffle(ordered)
            for arm in arms:
                if arm != current:
                    arm_start = switch_api(arm, before)
                    current = arm
                print(f"Seed {seed}: Gunicorn --workers 1 --worker-connections {arm}, Celery={WORKER}", flush=True)
                dump(RAW / "evidence" / f"a{arm}-seed{seed}-services.json", arm_start)
                for load in loads:
                    label = f"a{arm}-seed{seed}-c{load}"
                    groups[label] = run_measurement(seed, arm, load, ordered, config, client, key)
                    snapshot = profile.service_snapshot()
                    for name in (*CONTROLS, "dify-api-1"):
                        assert snapshot[name]["container_id"] == arm_start[name]["container_id"]
                        assert snapshot[name]["restart_count"] == arm_start[name]["restart_count"]
                        assert not snapshot[name]["oom_killed"]
                    dump(RAW / "progress.json", groups)
        dump(RAW / "evidence/services-after.json", profile.service_snapshot())
    finally:
        try:
            if keys:
                trial.remove_keys(keys)
        finally:
            gateway.stop()
    dump(RAW / "complete.json", {"groups": groups, "ended_at": utc_now(), "temporary_keys_removed": True})


if __name__ == "__main__":
    main()
