import argparse
import getpass
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from deadline_smoke import run_deadline_smoke
from dify_lab import load_jsonl, utc_now, write_json
from log_utils import sha256
from online_audit import audit_candidate_group, audit_semantic_failure_group
from online_semantic import SemanticClient
from service_run import ServiceManager, run_concurrent_group
from v101_control import V101Console

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "__DIFY_DATASET_320_ID__"
CODE_FILES = ("online_experiment.py", "online_semantic.py", "service_run.py", "dify_lab.py", "request_deadline.py", "online_audit.py", "deadline_smoke.py")


class OnlineRuntime:
    def __init__(self, output_root):
        self.output_root = Path(output_root)
        self.gateway_url = None
        self.client = None

    def start(self):
        subprocess.run(["docker", "rm", "-f", "enterprise-semantic-gateway"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        environment = json.loads(subprocess.check_output([
            "docker", "inspect", "-f", "{{json .Config.Env}}", "dify-worker-1"
        ], text=True))
        create_args = [
            "docker", "create", "--name", "enterprise-semantic-gateway", "--network", "dify_default",
            "-e", "PYTHONPATH=/app/api", "-w", "/app/api", "--entrypoint", "/app/api/.venv/bin/python",
        ]
        for item in environment:
            create_args.extend(["-e", item])
        create_args.extend(["langgenius/dify-api:1.20.0", "/tmp/semantic_gateway.py"])
        subprocess.run(create_args, check=True)
        subprocess.run(["docker", "cp", str(ROOT / "scripts" / "semantic_gateway.py"), "enterprise-semantic-gateway:/tmp/semantic_gateway.py"], check=True)
        subprocess.run(["docker", "start", "enterprise-semantic-gateway"], check=True)
        ip = subprocess.check_output([
            "docker", "inspect", "-f", "{{.NetworkSettings.Networks.dify_default.IPAddress}}", "enterprise-semantic-gateway"
        ], text=True).strip()
        rerank_ip = subprocess.check_output([
            "docker", "inspect", "-f", "{{.NetworkSettings.Networks.dify_default.IPAddress}}", "enterprise-rag-rerank"
        ], text=True).strip()
        self.gateway_url = f"http://{ip}:9001"
        self.client = SemanticClient(self.gateway_url, f"http://{rerank_ip}:8002/v1/rerank", vllm_url=os.environ.get("RAG_VLLM_URL", "http://127.0.0.1:8000"))
        deadline = time.time() + 60
        last_error = None
        while time.time() < deadline:
            try:
                response = requests.get(self.gateway_url + "/health", timeout=3)
                if response.status_code == 200:
                    write_json(self.output_root / "environment" / "gateway-lifecycle.json", {
                        "gateway_url": self.gateway_url,
                        "health": response.json(),
                        "started_at": utc_now(),
                    })
                    return
                last_error = f"HTTP {response.status_code}: {response.text[:500]}"
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
            time.sleep(1)
        raise RuntimeError(f"GATEWAY_START_FAILED: {self.gateway_url}; last_error={last_error}")

    def health(self):
        response = requests.get(self.gateway_url + "/health", timeout=5)
        response.raise_for_status()
        return response.json()

    def prepare_request(self, question, deadline, stop_event):
        context, trace = self.client.prepare(question, deadline=deadline, stop_event=stop_event)
        inputs = {"retrieved_context": context} if trace.get("success") else {}
        return inputs, trace

    def stop(self):
        subprocess.run(["docker", "rm", "-f", "enterprise-semantic-gateway"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lifecycle = self.output_root / "environment" / "gateway-lifecycle.json"
        if lifecycle.is_file():
            value = json.loads(lifecycle.read_text(encoding="utf-8"))
            if "stopped_at" not in value:
                value["stopped_at"] = utc_now()
                write_json(lifecycle, value)


def enrich(record, question, raw):
    if raw is None:
        return record
    record["ordered_segments"] = raw["ordered_segments"]
    record["actual_returned_segment_count"] = len(raw["ordered_segments"])
    record["unique_source_document_count"] = len({row.get("document_id") for row in raw["ordered_segments"]})
    record["dataset_candidate_pool"] = 12
    record["node_top_k"] = 8
    record["reranker_enabled"] = True
    record["search_method"] = "semantic_search"
    record["node_elapsed_ms"] = {"knowledge-retrieval": raw["semantic_complete_ms"]}
    record["semantic_direct"] = raw
    record["semantic_request_id"] = raw["request_id"]
    record["semantic_context_sha256"] = raw["context_sha256"]
    record["rewrite_ms"] = raw["rewrite_ms"]
    record["rewrite_calls"] = raw["rewrite_calls"]
    record["vector_ms"] = raw["vector_ms"]
    record["merge_ms"] = raw["merge_ms"]
    record["rerank_ms"] = raw["rerank_ms"]
    record["vector_calls"] = raw["vector_calls"]
    record["rerank_calls"] = raw["rerank_calls"]
    record["degraded"] = bool(raw["success"] and (raw["fallback_single_query"] or raw["context_truncated"]))
    record["degrade_reason"] = "rewrite_fallback_single_query" if raw["fallback_single_query"] else ("context_truncated" if raw["context_truncated"] else None)
    return record


def code_hashes():
    return {name: sha256(ROOT / "scripts" / name) for name in CODE_FILES}


def historical_reference():
    paths = {
        "zip": ROOT.parent / f"{ROOT.name}.zip",
        "final_summary": ROOT / "results" / "final-summary.json",
        "delivery_validation": ROOT / "results" / "delivery-validation.json",
        "report": ROOT / "真实全链路并发补测报告.md",
    }
    files = {}
    for name, path in paths.items():
        available = path.is_file()
        files[name] = {"path": str(path), "available": available, "sha256": sha256(path) if available else None}
    return {
        "role": "historical_only_not_acceptance_evidence_for_this_fix",
        "files": files,
        "old_b1_groups": "results/replay/final-B1-seed*/requests.jsonl",
        "old_candidate_engine_requests_per_100": 300,
        "old_candidate_context_mismatch_of_600": 12,
        "old_candidate_e2e_not_recomputable_of_600": 600,
        "expected_fixed_candidate_engine_requests_per_100": 200,
    }


def run_smoke(console, runtime, candidate, output_root):
    smoke_root = output_root / "smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)
    wanted = ("Q002", "Q003", "Q093")
    questions = [row for row in load_jsonl(ROOT / "inputs" / "questions" / "questions-dev.jsonl") if row["question_id"] in wanted]
    if {row["question_id"] for row in questions} != set(wanted):
        raise RuntimeError("The three frozen smoke questions were not found")
    smoke_path = smoke_root / "questions.jsonl"
    smoke_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in questions), encoding="utf-8")
    normal = run_concurrent_group(
        console, candidate, 12, 8, True, "candidate-concurrency-c2", smoke_path, 2,
        6, 8, 1024, smoke_root, quality_baseline=None,
        request_preparer=runtime.prepare_request, enrich_record=enrich, trial_log_root=output_root,
    )
    gateway_health = runtime.health()
    write_json(normal["folder"] / "gateway-health-after.json", gateway_health)
    normal_audit = audit_candidate_group(
        normal["folder"], expected_questions=3, expected_engine_requests=6,
        require_concurrency=2, gateway_health=gateway_health,
    )
    if not normal_audit["passed"]:
        raise RuntimeError("Candidate concurrent smoke raw audit failed: " + json.dumps(normal_audit["violations"], ensure_ascii=False))

    failure_questions = smoke_root / "failure-question.jsonl"
    failure_questions.write_text(json.dumps(questions[0], ensure_ascii=False) + "\n", encoding="utf-8")
    failing_client = SemanticClient("http://127.0.0.1:1", runtime.client.rerank_url)
    failure = run_concurrent_group(
        console, candidate, 12, 8, True, "candidate-semantic-failure-injected", failure_questions, 1,
        6, 8, 1024, smoke_root, quality_baseline=None,
        request_preparer=failing_client.prepare, enrich_record=enrich, trial_log_root=output_root,
    )
    failure_audit = audit_semantic_failure_group(failure["folder"], expected_engine_requests=1)
    if not failure_audit["passed"]:
        raise RuntimeError("Semantic fail-closed smoke failed: " + json.dumps(failure_audit["violations"], ensure_ascii=False))
    deadline = run_deadline_smoke(smoke_root / "deadline-and-cancellation-online")
    result = {
        "captured_at": utc_now(),
        "code_sha256": code_hashes(),
        "normal": normal_audit,
        "semantic_failure": failure_audit,
        "deadline_and_cancellation": deadline,
        "passed": bool(deadline["passed"]),
    }
    write_json(output_root / "smoke-validation.json", result)
    if not result["passed"]:
        raise RuntimeError("Slow-stream deadline or cancellation smoke failed")
    print("SMOKE_RAW_AUDIT_PASSED", flush=True)
    return result


def run_formal(console, runtime, candidate, output_root):
    smoke_path = output_root / "smoke-validation.json"
    if not smoke_path.is_file():
        raise RuntimeError("Formal groups are blocked: no smoke-validation.json")
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    if not smoke.get("passed") or smoke.get("code_sha256") != code_hashes():
        raise RuntimeError("Formal groups are blocked: smoke did not pass for the current code")
    replay = {}
    for seed in (4060, 4061, 4062):
        for concurrency in (10, 20):
            phase = f"fixed-candidate-seed{seed}-c{concurrency}"
            result = run_concurrent_group(
                console, candidate, 12, 8, True, phase,
                ROOT / "inputs" / "questions" / "questions-100.jsonl", concurrency,
                6, 8, 1024, output_root / "replay", seed=seed, quality_baseline=None,
                request_preparer=runtime.prepare_request, enrich_record=enrich, trial_log_root=output_root,
            )
            raw_audit = audit_candidate_group(
                result["folder"], expected_questions=100, expected_engine_requests=200,
                require_concurrency=concurrency,
            )
            replay[f"candidate-seed{seed}-c{concurrency}"] = {
                "summary": result["summary"],
                "slo": result["slo"],
                "raw_audit_passed": raw_audit["passed"],
                "folder": str(result["folder"].relative_to(ROOT)),
            }
            write_json(output_root / "formal-progress.json", {"replay": replay, "updated_at": utc_now()})
            if not raw_audit["passed"]:
                raise RuntimeError(f"Formal raw audit failed for {phase}: {raw_audit['violations']}")
    candidate_values = [value for value in replay.values() if value["slo"]["feasible"]]
    result = {
        "captured_at": utc_now(),
        "service_config": {"worker": 6, "max_num_seqs": 8, "max_num_batched_tokens": 1024, "gpu_memory_utilization": 0.65},
        "gateway": {"url": runtime.gateway_url, "online": True, "historical_context_used": False},
        "question_set": "v1.0.1 all 100; seeds 4060/4061/4062; concurrency 10/20",
        "replay": replay,
        "candidate_min_slo_rps": min((value["slo"]["slo_successful_rps"] for value in candidate_values), default=None),
        "historical_b1_reference": "Old B1 groups only; no same-batch B1 rerun and no direct performance recommendation",
        "router": "not_tested",
    }
    write_json(output_root / "final-summary.json", result)
    return result


def run(console, output_root, mode):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    state_path = output_root / "run-state.json"
    if state_path.is_file() and mode != "formal":
        raise FileExistsError(f"Refusing to reuse run directory {output_root}")
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    state.update({"mode": mode, "status": "running", "started_at": state.get("started_at", utc_now()), "code_sha256": code_hashes()})
    write_json(state_path, state)
    write_json(output_root / "historical-reference.json", historical_reference())
    manager = None
    runtime = OnlineRuntime(output_root)
    result = None
    try:
        manager = ServiceManager(output_root)
        manager.set_worker(6)
        manager.set_vllm(8, 1024)
        runtime.start()
        app = json.loads((ROOT / "results" / "environment" / "semantic-app.json").read_text(encoding="utf-8"))
        candidate = {"app_id": app["app_id"], "dataset_id": DATASET_ID, "chunks": "320-32", "kind": "semantic_context"}
        if mode in {"smoke", "all"}:
            run_smoke(console, runtime, candidate, output_root)
        if mode in {"formal", "all"}:
            result = run_formal(console, runtime, candidate, output_root)
        state["status"] = "completed"
        return result
    except Exception as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        restore_error = None
        try:
            runtime.stop()
        except Exception as error:
            restore_error = f"gateway: {type(error).__name__}: {error}"
        if manager is not None:
            try:
                state["service_restore"] = manager.restore()
            except Exception as error:
                restore_error = f"{restore_error or ''}; service: {type(error).__name__}: {error}"
        state["ended_at"] = utc_now()
        if restore_error:
            state["status"] = "failed"
            state["restore_error"] = restore_error
        write_json(state_path, state)


def wait_for_console(host, output_root, timeout=180):
    url = host.rstrip("/") + "/console/api/login"
    deadline = time.time() + timeout
    last_error = None
    attempts = 0
    while time.time() < deadline:
        attempts += 1
        try:
            response = requests.get(url, timeout=5)
            if response.status_code < 500:
                write_json(Path(output_root) / "environment" / "console-preflight.json", {
                    "captured_at": utc_now(), "url": url, "http_status": response.status_code,
                    "attempts": attempts, "ready": True,
                })
                return
            last_error = f"HTTP {response.status_code}"
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
        time.sleep(2)
    raise RuntimeError(f"Dify console did not become ready within {timeout}s: {last_error}")


def resolve_output_root(value):
    path = Path(value) if value else ROOT / "results" / ("candidate-fixed-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    if path == ROOT / "results" or ROOT / "results" not in path.parents:
        raise ValueError("Output root must be a new independent directory below the project results directory")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "formal", "all"], default="all")
    parser.add_argument("--output-root")
    parser.add_argument("--restore-only", action="store_true")
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--email")
    parser.add_argument("--password-stdin", action="store_true")
    args = parser.parse_args()
    output_root = resolve_output_root(args.output_root)
    if args.restore_only:
        print(json.dumps(ServiceManager.restore_from_snapshot(output_root), ensure_ascii=False, indent=2))
        return
    if not args.email:
        parser.error("--email is required unless --restore-only is used")
    password = sys.stdin.readline().rstrip("\r\n") if args.password_stdin else getpass.getpass("Dify password: ")
    wait_for_console(args.host, output_root)
    console = V101Console(args.host, args.email, password, results_root=output_root)
    result = run(console, output_root, args.mode)
    print(json.dumps({"output_root": str(output_root), "result": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
