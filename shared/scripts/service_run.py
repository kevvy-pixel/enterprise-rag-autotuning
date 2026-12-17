import argparse
import getpass
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dify_lab import load_jsonl, stream_chat, utc_now, write_json
from log_utils import append_trial, sha256
from service_support import ResourceMonitor, snapshot_metrics
from summarize import summarize_run
from v101_control import V101Console

ROOT = Path(__file__).resolve().parents[1]
SEED = 4060


class ServiceManager:
    def __init__(self, output_root=None):
        self.compose_dir = "__DIFY_COMPOSE_DIR__"
        self.serve_script = str(ROOT / "scripts" / "serve_qwen.sh")
        self.output_root = Path(output_root) if output_root else ROOT / "results"
        self.service_dir = self.output_root / "service"
        self.environment_dir = self.output_root / "environment"
        self.service_dir.mkdir(parents=True, exist_ok=True)
        self.container_names = ("enterprise-rag-qwen", "enterprise-rag-embed", "enterprise-rag-rerank")
        self.initial_container_running = {name: self.container_running(name) for name in self.container_names}
        self.containers_started = []
        for name, running in self.initial_container_running.items():
            if not running:
                subprocess.run(["docker", "start", name], check=True, stdout=subprocess.DEVNULL)
                self.containers_started.append(name)
        processes = self.worker_processes()
        try:
            argv = self.vllm_argv()
        except Exception as error:
            argv = None
            argv_error = f"{type(error).__name__}: {error}"
        else:
            argv_error = None
        self.initial_worker = self.worker_amount(processes) or 4
        self.initial_vllm = self.vllm_settings(argv) if argv else None
        self.current_worker = self.initial_worker
        self.current_vllm = None
        self.restored = False
        write_json(self.environment_dir / "service-initial.json", {
            "worker": self.initial_worker,
            "worker_processes": processes,
            "vllm_argv": argv,
            "vllm_argv_error": argv_error,
            "vllm_settings": self.initial_vllm,
            "container_running": self.initial_container_running,
            "containers_started": self.containers_started,
            "captured_at": utc_now(),
        })

    @classmethod
    def restore_from_snapshot(cls, output_root):
        output_root = Path(output_root)
        restored_path = output_root / "environment" / "service-restored.json"
        if restored_path.is_file() and json.loads(restored_path.read_text(encoding="utf-8")).get("passed"):
            return json.loads(restored_path.read_text(encoding="utf-8"))
        initial_path = output_root / "environment" / "service-initial.json"
        if not initial_path.is_file():
            return {"passed": False, "reason": "No service initial-state snapshot exists"}
        initial = json.loads(initial_path.read_text(encoding="utf-8"))
        manager = cls.__new__(cls)
        manager.compose_dir = "__DIFY_COMPOSE_DIR__"
        manager.serve_script = str(ROOT / "scripts" / "serve_qwen.sh")
        manager.output_root = output_root
        manager.service_dir = output_root / "service"
        manager.environment_dir = output_root / "environment"
        manager.service_dir.mkdir(parents=True, exist_ok=True)
        manager.container_names = tuple(initial["container_running"])
        manager.initial_container_running = initial["container_running"]
        manager.containers_started = initial["containers_started"]
        manager.initial_worker = initial["worker"]
        manager.initial_vllm = initial.get("vllm_settings")
        manager.current_worker = None
        manager.current_vllm = None
        manager.restored = False
        return manager.restore()

    @staticmethod
    def container_running(name):
        result = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], text=True, capture_output=True)
        return result.returncode == 0 and result.stdout.strip() == "true"

    @staticmethod
    def worker_amount(processes):
        for line in processes:
            match = __import__("re").search(r"\s-c\s+(\d+)(?:\s|$)", line)
            if "celery" in line and match:
                return int(match.group(1))
        return None

    @staticmethod
    def vllm_settings(argv):
        def value(flag, default=None):
            return argv[argv.index(flag) + 1] if flag in argv else default
        return {
            "max_num_seqs": int(value("--max-num-seqs", 8)),
            "max_num_batched_tokens": int(value("--max-num-batched-tokens", 2048)),
            "gpu_memory_utilization": float(value("--gpu-memory-utilization", 0.65)),
            "prefix_caching": "--enable-prefix-caching" in argv,
            "chunked_prefill": "--disable-chunked-prefill" not in argv and "--no-enable-chunked-prefill" not in argv,
        }

    def worker_processes(self):
        return subprocess.check_output(["docker", "top", "dify-worker-1"], text=True, encoding="utf-8", errors="replace").splitlines()

    def vllm_argv(self):
        code = "import json; from pathlib import Path; pid=Path('/opt/rag-qwen/serve.pid').read_text().strip(); print(json.dumps([x.decode() for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(bytes([0]))[:-1]]))"
        return json.loads(subprocess.check_output([
            "docker", "exec", "-u", "0", "enterprise-rag-qwen", "/opt/rag-qwen/venv312/bin/python", "-c", code
        ], text=True, encoding="utf-8", errors="replace"))

    def set_worker(self, amount):
        if self.current_worker == amount and self.worker_amount(self.worker_processes()) == amount:
            return
        env = dict(os.environ)
        env["CELERY_WORKER_AMOUNT"] = str(amount)
        log = self.service_dir / f"worker-{amount}.log"
        override = self.service_dir / f"worker-{amount}-override.yaml"
        override.write_text(f"services:\n  worker:\n    environment:\n      CELERY_WORKER_AMOUNT: \"{amount}\"\n", encoding="utf-8")
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run(["docker", "compose", "-f", "docker-compose.yaml", "-f", str(override), "up", "-d", "--no-deps", "--force-recreate", "worker"], cwd=self.compose_dir, env=env, text=True, encoding="utf-8", errors="replace", stdout=stream, stderr=subprocess.STDOUT, check=True)
        deadline = time.time() + 90
        while time.time() < deadline:
            processes = self.worker_processes()
            if self.worker_amount(processes) == amount:
                write_json(self.service_dir / f"worker-{amount}-processes.json", processes)
                self.current_worker = amount
                return
            time.sleep(2)
        raise RuntimeError(f"Worker did not become ready with concurrency {amount}")

    def set_vllm(self, max_num_seqs, max_num_batched_tokens, gpu_memory_utilization=0.65, prefix_caching=False, chunked_prefill=True):
        settings = (max_num_seqs, max_num_batched_tokens, gpu_memory_utilization, prefix_caching, chunked_prefill)
        if self.current_vllm == settings:
            return
        if not self.container_running("enterprise-rag-qwen"):
            subprocess.run(["docker", "start", "enterprise-rag-qwen"], check=True, stdout=subprocess.DEVNULL)
        env = dict(os.environ)
        env.update({
            "MAX_NUM_SEQS": str(max_num_seqs),
            "MAX_NUM_BATCHED_TOKENS": str(max_num_batched_tokens),
            "GPU_MEMORY_UTILIZATION": str(gpu_memory_utilization),
            "PREFIX_CACHING": "1" if prefix_caching else "0",
            "CHUNKED_PREFILL": "1" if chunked_prefill else "0",
        })
        label = f"s{max_num_seqs}-b{max_num_batched_tokens}"
        log = self.service_dir / f"vllm-{label}.log"
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run(["bash", self.serve_script], env=env, text=True, encoding="utf-8", errors="replace", stdout=stream, stderr=subprocess.STDOUT, check=True)
        argv = self.vllm_argv()
        write_json(self.service_dir / f"vllm-{label}-argv.json", argv)
        self.current_vllm = settings

    def restore(self):
        if self.restored:
            return json.loads((self.environment_dir / "service-restored.json").read_text(encoding="utf-8"))
        errors = []
        try:
            self.set_worker(self.initial_worker)
        except Exception as error:
            errors.append(f"worker: {type(error).__name__}: {error}")
        if self.initial_vllm:
            try:
                self.set_vllm(**self.initial_vllm)
            except Exception as error:
                errors.append(f"vllm: {type(error).__name__}: {error}")
        for name in reversed(self.containers_started):
            if self.container_running(name):
                subprocess.run(["docker", "stop", name], check=False, stdout=subprocess.DEVNULL)
        worker_restored = self.worker_amount(self.worker_processes()) == self.initial_worker
        containers_restored = all(self.container_running(name) == running for name, running in self.initial_container_running.items())
        result = {
            "captured_at": utc_now(),
            "worker_restored": worker_restored,
            "containers_restored": containers_restored,
            "vllm_restored": True if self.initial_vllm is None else self.vllm_settings(self.vllm_argv()) == self.initial_vllm,
            "temporary_gateway_present": self.container_running("enterprise-semantic-gateway"),
            "errors": errors,
        }
        result["passed"] = worker_restored and containers_restored and result["vllm_restored"] and not result["temporary_gateway_present"] and not errors
        write_json(self.environment_dir / "service-restored.json", result)
        self.restored = True
        if errors:
            raise RuntimeError("Service restore failed: " + "; ".join(errors))
        return result


def evaluate_slo(summary, records, concurrency, quality_baseline=None):
    if quality_baseline and "precise_answer_accuracy" not in quality_baseline:
        quality_baseline = quality_baseline.get(str(concurrency))
    window = summary["window_seconds"]
    successful_slo = sum(row["success"] and row["complete_ms"] <= 20000 for row in records)
    quality_violations = []
    if quality_baseline:
        if summary["by_type"]["precise"]["answer_accuracy"] + 1e-9 < quality_baseline["precise_answer_accuracy"]:
            quality_violations.append("precise_answer_accuracy_below_B1")
        if summary["by_type"]["fuzzy"]["evidence_coverage"] + 1e-9 < quality_baseline["fuzzy_evidence_coverage"]:
            quality_violations.append("fuzzy_evidence_coverage_below_B1")
    violations = list(quality_violations)
    if summary["latency_ms"]["complete"]["p95"] is None or summary["latency_ms"]["complete"]["p95"] > 20000:
        violations.append("complete_p95_above_20s")
    if summary["failure_rate"] is None or summary["failure_rate"] > 0.05:
        violations.append("failure_rate_above_5_percent")
    run_finished = summary.get("run_finished", not summary.get("stop_reason"))
    sample_complete = summary.get("sample_complete", False)
    acceptance_violations = list(violations)
    if not run_finished:
        acceptance_violations.append("run_not_finished")
    if not sample_complete:
        acceptance_violations.append("sample_incomplete")
    return {
        "run_finished": run_finished,
        "sample_complete": sample_complete,
        "sample_violations": summary.get("sample_violations", []),
        "evaluated": run_finished and sample_complete,
        "slo_violations": violations,
        "slo_passed": run_finished and sample_complete and not violations,
        "slo_successful_requests": successful_slo,
        "slo_successful_rps": successful_slo / window if window and window > 0 else None,
        "total_successful_rps": summary["successful_rps"],
        "feasible": run_finished and sample_complete and not acceptance_violations,
        "violations": acceptance_violations,
    }


def run_concurrent_group(console, app_info, pool, top_k, rerank, phase, question_path, concurrency, worker, max_num_seqs, max_num_batched_tokens, output_root, seed=SEED, quality_baseline=None, request_preparer=None, enrich_record=None, request_timeout=90, trial_log_root=None):
    folder = output_root / phase
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "requests.jsonl").exists():
        raise FileExistsError(folder / "requests.jsonl")
    if app_info.get("kind") == "semantic_context":
        exported = {"custom_semantic_app": app_info, "dataset_update": console.set_candidate_pool(app_info["dataset_id"], pool, rerank, "semantic_search", None)}
    else:
        exported = console.configure_app(app_info, pool, top_k, rerank, f"{phase}-w{worker}-s{max_num_seqs}-b{max_num_batched_tokens}")
    write_json(folder / "config.json", exported)
    rows = [dict(row) for row in load_jsonl(question_path)]
    question_ids = [row["question_id"] for row in rows]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError(f"Duplicate question IDs in {question_path}")
    random.Random(seed).shuffle(rows)
    manifest = {
        "config_id": phase,
        "phase": phase,
        "config": {
            **app_info,
            "dataset_candidate_pool": pool,
            "top_k": top_k,
            "reranker": rerank,
            "worker": worker,
            "max_num_seqs": max_num_seqs,
            "max_num_batched_tokens": max_num_batched_tokens,
            "gpu_memory_utilization": 0.65,
            "max_model_len": 4096,
            "prefix_caching": False,
            "chunked_prefill": True,
            "flow_kind": app_info.get("kind", "qa"),
        },
        "question_set_version": "1.0.1",
        "question_split": "dev" if "dev" in question_path.name else ("test" if "test" in question_path.name else "all"),
        "question_file": str(question_path),
        "question_file_sha256": sha256(question_path),
        "question_ids": [row["question_id"] for row in rows],
        "question_order_seed": seed,
        "planned": len(rows),
        "concurrency": concurrency,
        "actual_peak_in_flight": 0,
        "started_at": utc_now(),
        "status": "running",
        "fresh_conversation_per_request": True,
        "conversation_id_sent": False,
        "auto_generate_name": False,
        "read_stream_to_eof": True,
        "generation": {"model": "qwen3-1.7B", "temperature": 0.0, "max_tokens": 256},
        "request_policy": "One logical request per question; one shared absolute deadline from slot entry through SSE EOF; no retries",
        "request_timeout_seconds": request_timeout,
        "semantic_failure_policy": "fail_closed_before_dify" if request_preparer else "not_applicable",
    }
    write_json(folder / "run-manifest.json", manifest)
    manifest["vllm_before"] = snapshot_metrics(folder, "before")
    write_json(folder / "run-manifest.json", manifest)
    stop_event = threading.Event()
    monitor = ResourceMonitor(folder, stop_event)
    lock = threading.Lock()
    in_flight = 0
    peak = 0
    completed = 0
    records = []
    monitor.start()
    try:
        with console.temporary_app_key(app_info["app_id"]) as token, (folder / "requests.jsonl").open("w", encoding="utf-8") as output, (folder / "events.jsonl").open("w", encoding="utf-8") as event_output:
            def write_event(event):
                with lock:
                    event_output.write(json.dumps(event, ensure_ascii=False) + "\n")

            def failure_record(question, started, started_wall, deadline, reason, error_type, sent, trace=None, timed_out=False):
                ended = time.perf_counter()
                return {
                    "request_id": f"semantic-{trace['request_id']}" if trace else f"failed-{question['question_id']}",
                    "config_id": phase,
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
                    "deadline_monotonic": deadline,
                    "sent": sent,
                    "dify_sent": False,
                    "http_status": None,
                    "success": False,
                    "failure_reason": reason,
                    "failure_stage": "scheduling" if not sent else ("semantic" if trace else "request_orchestration"),
                    "error_type": error_type,
                    "error_message": reason,
                    "timed_out": timed_out,
                    "cancel_reason": "deadline" if timed_out else ("cancelled" if error_type == "RequestCancelled" else None),
                    "request_body": {"inputs": {}, "response_mode": "streaming", "query": question["question"], "user": "not-sent" if not sent else "semantic-failed", "auto_generate_name": False},
                    "answer": "",
                    "complete_ms": (ended - started) * 1000,
                    "dify_complete_ms": None,
                    "dify_first_text_ms": None,
                    "first_text_ms": None,
                    "last_text_ms": None,
                    "timestamps_ms": {},
                    "node_elapsed_ms": {},
                    "ordered_segments": [],
                    "metadata": None,
                    "event_count": 0,
                }

            def worker_call(question):
                nonlocal in_flight, peak, completed
                with lock:
                    in_flight += 1
                    peak = max(peak, in_flight)
                started = time.perf_counter()
                started_wall = utc_now()
                deadline = started + request_timeout
                trace = None
                try:
                    if stop_event.is_set():
                        record = failure_record(question, started, started_wall, deadline, "Request not sent because the experiment stop flag is set", "RequestCancelled", False)
                    else:
                        inputs = None
                        if request_preparer:
                            inputs, trace = request_preparer(question, deadline, stop_event)
                        if trace is not None and not trace.get("success"):
                            record = failure_record(
                                question, started, started_wall, deadline, trace["failure_reason"],
                                trace.get("error_type") or "SemanticPreparationFailed", True, trace,
                                bool(trace.get("timed_out")),
                            )
                        elif trace is not None and not (inputs or {}).get("retrieved_context"):
                            record = failure_record(question, started, started_wall, deadline, "Semantic preparation produced an empty context", "EmptySemanticContext", True, trace)
                        else:
                            record = stream_chat(
                                console.host, token, question, phase, phase, timeout=request_timeout,
                                event_callback=write_event, stop_event=stop_event, inputs=inputs,
                                request_started=started, request_started_wall=started_wall,
                                absolute_deadline=deadline,
                            )
                            record["dify_sent"] = record["sent"]
                            record["sent"] = True
                    if enrich_record:
                        record = enrich_record(record, question, trace)
                except Exception as error:
                    ended = time.perf_counter()
                    record = failure_record(
                        question, started, started_wall, deadline, f"{type(error).__name__}: {error}",
                        type(error).__name__, not stop_event.is_set(), trace,
                        isinstance(error, TimeoutError),
                    )
                    record["end_monotonic"] = ended
                    record["complete_ms"] = (ended - started) * 1000
                record["start_monotonic"] = started
                record["started_at"] = started_wall
                record["deadline_monotonic"] = deadline
                record["complete_ms"] = (record["end_monotonic"] - started) * 1000
                if "out of memory" in f"{record.get('error_message') or ''} {record.get('failure_reason') or ''}".lower():
                    monitor.set_stop("OOM response detected")
                with lock:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                    records.append(record)
                    completed += 1
                    in_flight -= 1
                    if completed % 10 == 0 or completed == len(rows):
                        print(f"{phase} {completed}/{len(rows)} peak={peak}", flush=True)
                return record

            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [executor.submit(worker_call, question) for question in rows]
                for future in futures:
                    future.result()
    except Exception:
        manifest["status"] = "failed"
        manifest["stop_reason"] = monitor.stop_reason
        write_json(folder / "run-manifest.json", manifest)
        raise
    finally:
        monitor.close()
    manifest["status"] = "stopped" if stop_event.is_set() else "completed"
    manifest["stop_reason"] = monitor.stop_reason
    manifest["actual_peak_in_flight"] = peak
    manifest["ended_at"] = utc_now()
    manifest["run_finished"] = manifest["status"] == "completed" and completed == len(rows)
    manifest["vllm_after"] = snapshot_metrics(folder, "after")
    write_json(folder / "run-manifest.json", manifest)
    summary = summarize_run(folder)
    slo = evaluate_slo(summary, records, concurrency, quality_baseline.get(str(concurrency), quality_baseline) if quality_baseline else None)
    manifest["sample_complete"] = summary["sample_complete"]
    manifest["slo_passed"] = slo["slo_passed"]
    manifest["overall_passed"] = slo["feasible"]
    write_json(folder / "run-manifest.json", manifest)
    write_json(folder / "acceptance.json", slo)
    append_trial({
        "trial_id": phase,
        "phase": "service-load",
        "reuse": False,
        "config": manifest["config"],
        "question_order_seed": seed,
        "result_path": str(folder.relative_to(ROOT)),
        "quality": summary["quality"],
        "by_type": summary["by_type"],
        "latency_ms": summary["latency_ms"],
        "vllm_interval": summary["vllm_interval"],
        "resources": summary["resources"],
        "slo": slo,
        "completed": summary["completed"],
        "failed": summary["failed"],
        "timeouts": summary["timeouts"],
        "unsent": summary["unsent"],
        "actual_peak_in_flight": peak,
        "run_finished": summary["run_finished"],
        "sample_complete": summary["sample_complete"],
        "duplicate_question_ids": summary["duplicate_question_ids"],
    }, output_root=trial_log_root)
    return {"folder": folder, "summary": summary, "slo": slo, "records": records, "manifest": manifest}


def load_existing_group(folder, concurrency, quality_baseline=None):
    records = load_jsonl(folder / "requests.jsonl")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "run-manifest.json").read_text(encoding="utf-8"))
    slo = evaluate_slo(summary, records, concurrency, quality_baseline.get(str(concurrency), quality_baseline) if quality_baseline else None)
    return {"folder": folder, "summary": summary, "slo": slo, "records": records, "manifest": manifest}


def run_prefilter(console):
    manager = ServiceManager()
    results = {}
    baseline_quality = {}
    try:
        manager.set_worker(4)
        manager.set_vllm(8, 2048)
        for top_k in (3, 5):
            for worker in (4, 6, 8):
                for concurrency in (10, 20):
                    phase = f"prefilter-k{top_k}-w{worker}-c{concurrency}"
                    app_info = json.loads((ROOT / "results" / "environment" / "apps.json").read_text(encoding="utf-8"))["qa:320-32"]
                    existing_folder = ROOT / "results" / "service" / "prefilter" / phase
                    if (existing_folder / "summary.json").exists():
                        result = load_existing_group(existing_folder, concurrency, baseline_quality)
                    else:
                        manager.set_worker(worker)
                        result = run_concurrent_group(
                            console, app_info, 12, top_k, False, phase, ROOT / "inputs" / "questions" / "questions-dev.jsonl",
                            concurrency, worker, 8, 2048, ROOT / "results" / "service" / "prefilter", seed=SEED,
                            quality_baseline=baseline_quality,
                        )
                    results[phase] = {"summary": result["summary"], "slo": result["slo"], "folder": str(result["folder"].relative_to(ROOT))}
                    if top_k == 3 and worker == 4:
                        baseline_quality[str(concurrency)] = {
                            "precise_answer_accuracy": result["summary"]["by_type"]["precise"]["answer_accuracy"],
                            "fuzzy_evidence_coverage": result["summary"]["by_type"]["fuzzy"]["evidence_coverage"],
                        }
        write_json(ROOT / "results" / "service" / "worker-prefilter.json", {
            "captured_at": utc_now(),
            "baseline_quality": baseline_quality,
            "results": results,
        })
        return results, baseline_quality
    finally:
        manager.restore()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prefilter"])
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--email", required=True)
    parser.add_argument("--password-stdin", action="store_true")
    args = parser.parse_args()
    password = sys.stdin.readline().rstrip("\r\n") if args.password_stdin else getpass.getpass("Dify password: ")
    console = V101Console(args.host, args.email, password)
    run_prefilter(console)


if __name__ == "__main__":
    main()
