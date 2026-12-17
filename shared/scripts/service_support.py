import os
import argparse
import csv
import getpass
import hashlib
import json
import random
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dify_lab import (
    APP_NAMES,
    BASELINE_APP_ID,
    BASELINE_DATASET_ID,
    DifyConsole,
    load_jsonl,
    utc_now,
    write_json,
    stream_chat,
)
from summarize import summarize_run

ROOT = Path(__file__).resolve().parents[1]
SEED = 4060


def config_registry():
    apps_path = ROOT / "results" / "environment" / "experiment-apps.json"
    apps = json.loads(apps_path.read_text(encoding="utf-8"))
    registry = {
        "baseline-c320-k3-r0": {
            "app_id": BASELINE_APP_ID,
            "dataset_id": BASELINE_DATASET_ID,
            "chunk": 320,
            "overlap": 32,
            "top_k": 3,
            "reranker": False,
            "uses_original_baseline_app": True,
        }
    }
    for chunks, chunk, overlap, dataset_id in (
        ("320-32", 320, 32, BASELINE_DATASET_ID),
        ("512-64", 512, 64, apps["512-64"]["dataset_id"]),
    ):
        for top_k in (3, 5, 8):
            config_id = f"c{chunk}-k{top_k}-r0"
            if config_id == "c320-k3-r0":
                continue
            registry[config_id] = {
                "app_id": apps[chunks]["app_id"],
                "dataset_id": dataset_id,
                "chunk": chunk,
                "overlap": overlap,
                "top_k": top_k,
                "reranker": False,
                "uses_original_baseline_app": False,
            }
    return registry


def write_configuration_matrix(registry):
    folder = ROOT / "results" / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for config_id, config in registry.items():
        for reranker in (False, True):
            row = dict(config)
            if reranker and row["uses_original_baseline_app"]:
                row["app_id"] = registry["c320-k5-r0"]["app_id"]
                row["uses_original_baseline_app"] = False
            row.update({
                "config_id": config_id if not reranker else config_id.replace("-r0", "-r1"),
                "base_config_id": config_id,
                "reranker": reranker,
                "status": "ready" if not reranker else "untested_no_reranker",
                "reranker_model": None,
                "reranker_version": None,
                "reranker_device": None,
                "reranker_candidate_pool": None,
                "prompt": "Answer using only the retrieved enterprise documents. Include the relevant evidence. When there is insufficient evidence, say that the information was not found.\n{{#context#}}",
                "prompt_user": "{{#sys.query#}}",
                "temperature": 0.0,
                "max_answer_tokens": 256,
                "effective_chunk_unit": "characters (Dify 1.20.0 splitter len(text)); field name is max_tokens",
                "question_set": "EnterpriseRAG-English-questions-v1.0.0",
                "shuffle_seed": SEED,
            })
            rows.append(row)
    fields = [
        "config_id", "base_config_id", "status", "app_id", "dataset_id", "chunk", "overlap",
        "effective_chunk_unit", "top_k", "reranker", "reranker_model", "reranker_version",
        "reranker_device", "reranker_candidate_pool", "temperature", "max_answer_tokens",
        "question_set", "shuffle_seed", "uses_original_baseline_app", "prompt", "prompt_user",
    ]
    with (folder / "configuration-matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(folder / "configuration-matrix.json", rows)


def fetch_url(url):
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=10) as response:
        return response.read()


def snapshot_metrics(folder, point):
    try:
        payload = fetch_url(os.environ.get("RAG_VLLM_URL", "http://127.0.0.1:8000") + "/metrics")
        (folder / f"vllm-{point}.prom").write_bytes(payload)
        return {"ok": True, "bytes": len(payload)}
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}


def question_file(split):
    name = "questions-100.jsonl" if split == "all" else f"questions-{split}.jsonl"
    return ROOT / "inputs" / "questions" / name


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def base_manifest(config_id, config, phase, split, planned, concurrency):
    return {
        "config_id": config_id,
        "config": config,
        "phase": phase,
        "question_split": split,
        "question_file": str(question_file(split)),
        "question_file_sha256": sha256(question_file(split)),
        "question_set_version": "1.0.0",
        "planned": planned,
        "concurrency": concurrency,
        "random_seed": SEED,
        "question_order": "frozen file order; no reshuffling or replacement",
        "warmup_count": 3 if phase == "dev-initial" else 0,
        "vllm_interval_includes_warmup": phase == "dev-initial",
        "fresh_conversation_per_request": True,
        "conversation_id_sent": False,
        "auto_generate_name": False,
        "response_mode": "streaming",
        "read_stream_to_eof": True,
        "generation": {"model": "qwen3-1.7B", "temperature": 0.0, "max_tokens": 256},
        "vllm": {
            "max_num_seqs": 8,
            "max_num_batched_tokens": 2048,
            "gpu_memory_utilization": 0.65,
            "max_model_len": 4096,
            "enable_prefix_caching": False,
            "enable_chunked_prefill": True,
        },
        "started_at": utc_now(),
        "status": "running",
    }


class ResourceMonitor:
    def __init__(self, folder, stop_event):
        self.folder = folder
        self.stop_event = stop_event
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, name="resource-monitor", daemon=True)
        self.previous_cpu = None
        self.model_failures = 0
        self.samples = 0
        self.stop_reason = None
        try:
            size = subprocess.run([
                "docker", "exec", "enterprise-rag-qwen", "stat", "-c", "%s", "/opt/rag-qwen/qwen-server.log"
            ], text=True, capture_output=True, timeout=5, check=True)
            self.log_offset = int(size.stdout.strip())
        except Exception:
            self.log_offset = None

    def start(self):
        (self.folder / "resources.jsonl").write_text("", encoding="utf-8")
        self.thread.start()

    def close(self):
        self.done.set()
        self.thread.join(timeout=10)

    def set_stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason = reason
        self.stop_event.set()

    def read_cpu(self):
        values = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        idle = values[3] + values[4]
        total = sum(values)
        current = (idle, total)
        if self.previous_cpu is None:
            self.previous_cpu = current
            return None
        previous_idle, previous_total = self.previous_cpu
        self.previous_cpu = current
        total_delta = total - previous_total
        return round(100 * (1 - (idle - previous_idle) / total_delta), 3) if total_delta > 0 else None

    def read_memory(self):
        fields = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            fields[key] = int(value.strip().split()[0]) * 1024
        total = fields["MemTotal"]
        available = fields.get("MemAvailable", fields["MemFree"])
        return total, total - available

    def read_gpu(self):
        result = subprocess.run([
            "nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ], text=True, capture_output=True, timeout=5)
        if result.returncode != 0:
            return {}
        values = [value.strip() for value in result.stdout.strip().split(",")]
        return {
            "gpu_utilization_percent": float(values[0]),
            "gpu_memory_used_mib": float(values[1]),
            "gpu_memory_total_mib": float(values[2]),
            "gpu_temperature_c": float(values[3]),
            "gpu_power_w": float(values[4]),
        }

    def read_vllm(self):
        text = fetch_url(os.environ.get("RAG_VLLM_URL", "http://127.0.0.1:8000") + "/metrics").decode()
        result = {}
        for line in text.splitlines():
            for metric, key in (
                ("vllm:num_requests_running", "vllm_running"),
                ("vllm:num_requests_waiting", "vllm_waiting"),
                ("vllm:gpu_cache_usage_perc", "vllm_kv_cache_usage"),
            ):
                if line.startswith(metric + "{"):
                    result[key] = result.get(key, 0.0) + float(line.split()[1])
        self.model_failures = 0
        return result

    def read_containers(self):
        result = subprocess.run([
            "docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}",
            "dify-api-1", "dify-worker-1", "enterprise-rag-qwen", "enterprise-rag-embed",
        ], text=True, capture_output=True, timeout=10)
        stats = {}
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                name, cpu, memory, memory_percent = line.split("|", 3)
                stats[name] = {"cpu_percent": cpu, "memory": memory, "memory_percent": memory_percent}
        running = subprocess.run([
            "docker", "inspect", "-f", "{{.State.Running}}", "enterprise-rag-qwen"
        ], text=True, capture_output=True, timeout=5)
        if running.returncode == 0 and running.stdout.strip() != "true":
            self.set_stop("enterprise-rag-qwen container is not running")
        return stats

    def read_vllm_log(self):
        if self.log_offset is None:
            return None
        code = (
            "import sys; "
            "f=open('/opt/rag-qwen/qwen-server.log','rb'); "
            "f.seek(int(sys.argv[1])); data=f.read(); "
            "sys.stdout.buffer.write(data)"
        )
        result = subprocess.run([
            "docker", "exec", "enterprise-rag-qwen", "/opt/rag-qwen/venv312/bin/python", "-c", code, str(self.log_offset)
        ], capture_output=True, timeout=10)
        if result.returncode != 0:
            return {"error": result.stderr.decode("utf-8", errors="replace")[-2000:]}
        data = result.stdout
        previous = self.log_offset
        self.log_offset += len(data)
        if not data:
            return None
        text_value = data.decode("utf-8", errors="replace")
        lowered = text_value.lower()
        if "out of memory" in lowered or "torch.outofmemoryerror" in lowered or "cuda oom" in lowered:
            self.set_stop("OOM detected in new vLLM server log output")
        return {"from_offset": previous, "to_offset": self.log_offset, "text": text_value[-20000:]}

    def run(self):
        with (self.folder / "resources.jsonl").open("a", encoding="utf-8") as stream:
            while not self.done.is_set():
                row = {"timestamp": utc_now(), "monotonic": time.perf_counter()}
                try:
                    row["cpu_percent"] = self.read_cpu()
                    total, used = self.read_memory()
                    row["memory_total_bytes"] = total
                    row["memory_used_bytes"] = used
                    row.update(self.read_gpu())
                except Exception as error:
                    row["resource_error"] = f"{type(error).__name__}: {error}"
                try:
                    row.update(self.read_vllm())
                except Exception as error:
                    self.model_failures += 1
                    row["vllm_error"] = f"{type(error).__name__}: {error}"
                    if self.model_failures >= 3:
                        self.set_stop("vLLM metrics/models endpoint failed three consecutive samples")
                if self.samples % 5 == 0:
                    try:
                        row["container_stats"] = self.read_containers()
                        log_record = self.read_vllm_log()
                        if log_record:
                            row["vllm_log"] = log_record
                    except Exception as error:
                        row["container_error"] = f"{type(error).__name__}: {error}"
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                self.samples += 1
                self.done.wait(1.0)


def prepare_folder(folder, resume):
    folder.mkdir(parents=True, exist_ok=True)
    if not resume and (folder / "requests.jsonl").exists():
        raise FileExistsError(f"Refusing to overwrite {folder / 'requests.jsonl'}; use --resume or a new phase")


def run_sequential(console, registry, config_id, phase, split, resume):
    config = registry[config_id]
    questions = load_jsonl(question_file(split))
    folder = ROOT / "results" / "sequential" / phase / config_id
    prepare_folder(folder, resume)
    if not config["uses_original_baseline_app"]:
        exported_config = console.configure(config["app_id"], config["dataset_id"], config_id, config["top_k"])
    else:
        baseline_config = json.loads((ROOT / "results" / "environment" / "dify-config.json").read_text(encoding="utf-8"))
        active = next(row for row in reversed(baseline_config["workflows"]) if row["version"] != "draft")
        exported_config = {"config_id": config_id, "app_id": config["app_id"], "dataset_id": config["dataset_id"], "published_workflow": active}
    write_json(folder / "config.json", exported_config)
    manifest = base_manifest(config_id, config, phase, split, len(questions), 1)
    manifest["actual_peak_in_flight"] = 1
    write_json(folder / "run-manifest.json", manifest)
    manifest["vllm_before"] = snapshot_metrics(folder, "before")
    existing = []
    done = set()
    if resume and (folder / "requests.jsonl").exists():
        existing = load_jsonl(folder / "requests.jsonl")
        done = {row["question_id"] for row in existing if row.get("success")}
    stop_event = threading.Event()
    stop_reason = None
    try:
        with console.temporary_app_key(config["app_id"]) as token:
            if phase == "dev-initial":
                warmups = random.Random(SEED).sample(load_jsonl(question_file("dev")), 3)
                with (folder / "warmup-requests.jsonl").open("w", encoding="utf-8") as output, (folder / "warmup-events.jsonl").open("w", encoding="utf-8") as event_output:
                    for question in warmups:
                        record = stream_chat(console.host, token, question, config_id, "warmup", event_callback=lambda event: event_output.write(json.dumps(event, ensure_ascii=False) + "\n"))
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                        output.flush()
                        if not record["success"]:
                            raise RuntimeError(f"Warmup failed for {question['question_id']}: {record['failure_reason']}")
                time.sleep(2)
            mode = "a" if resume else "w"
            with (folder / "requests.jsonl").open(mode, encoding="utf-8") as output, (folder / "events.jsonl").open(mode, encoding="utf-8") as event_output:
                for index, question in enumerate(questions, 1):
                    if question["question_id"] in done:
                        continue
                    if stop_event.is_set():
                        break
                    event_output.flush()
                    record = stream_chat(
                        console.host, token, question, config_id, phase,
                        event_callback=lambda event: event_output.write(json.dumps(event, ensure_ascii=False) + "\n"),
                        stop_event=stop_event,
                    )
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                    if not record["success"] and record.get("error_type") in {"ConnectionError", "ChunkedEncodingError"}:
                        try:
                            fetch_url("http://127.0.0.1:8000/v1/models")
                        except Exception:
                            stop_reason = "Qwen service became unreachable"
                            stop_event.set()
                    if "out of memory" in f"{record.get('error_message') or ''} {record.get('failure_reason') or ''}".lower():
                        stop_reason = "OOM response detected"
                        stop_event.set()
                    print(f"{config_id} {index}/{len(questions)} {question['question_id']} success={record['success']}", flush=True)
    except Exception:
        manifest["status"] = "failed"
        write_json(folder / "run-manifest.json", manifest)
        raise
    manifest["status"] = "stopped" if stop_event.is_set() else "completed"
    manifest["stop_reason"] = stop_reason
    manifest["ended_at"] = utc_now()
    manifest["vllm_after"] = snapshot_metrics(folder, "after")
    write_json(folder / "run-manifest.json", manifest)
    return summarize_run(folder)


def run_concurrency(console, registry, config_id, concurrency, resume):
    config = registry[config_id]
    questions = load_jsonl(question_file("all"))
    phase = f"capacity-c{concurrency}"
    folder = ROOT / "results" / "concurrency" / config_id / phase
    prepare_folder(folder, resume)
    if resume:
        raise ValueError("Concurrency groups cannot resume; rerun all 100 questions in a new directory")
    if not config["uses_original_baseline_app"]:
        exported_config = console.configure(config["app_id"], config["dataset_id"], config_id, config["top_k"])
    else:
        baseline_config = json.loads((ROOT / "results" / "environment" / "dify-config.json").read_text(encoding="utf-8"))
        active = next(row for row in reversed(baseline_config["workflows"]) if row["version"] != "draft")
        exported_config = {"config_id": config_id, "app_id": config["app_id"], "dataset_id": config["dataset_id"], "published_workflow": active}
    write_json(folder / "config.json", exported_config)
    manifest = base_manifest(config_id, config, phase, "all", 100, concurrency)
    manifest["request_policy"] = "Each of the 100 frozen questions is scheduled exactly once; no loops or retries"
    manifest["resource_scope"] = "WSL 2 /proc CPU and memory, nvidia-smi GPU, docker stats for selected containers, and vLLM Prometheus metrics"
    write_json(folder / "run-manifest.json", manifest)
    manifest["vllm_before"] = snapshot_metrics(folder, "before")
    stop_event = threading.Event()
    monitor = ResourceMonitor(folder, stop_event)
    in_flight = 0
    peak = 0
    completed = 0
    lock = threading.Lock()
    records = []
    monitor.start()
    try:
        with console.temporary_app_key(config["app_id"]) as token, (folder / "requests.jsonl").open("w", encoding="utf-8") as output, (folder / "events.jsonl").open("w", encoding="utf-8") as event_output:
            def worker(question):
                nonlocal in_flight, peak, completed
                with lock:
                    in_flight += 1
                    peak = max(peak, in_flight)
                try:
                    record = stream_chat(
                        console.host, token, question, config_id, phase,
                        event_callback=lambda event: write_event(event), stop_event=stop_event,
                    )
                finally:
                    with lock:
                        in_flight -= 1
                if "out of memory" in f"{record.get('error_message') or ''} {record.get('failure_reason') or ''}".lower():
                    monitor.set_stop("OOM response detected")
                with lock:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                    records.append(record)
                    completed += 1
                    if completed % 10 == 0 or completed == 100:
                        print(f"{config_id} c{concurrency}: {completed}/100 records; peak={peak}", flush=True)
                return record

            def write_event(event):
                with lock:
                    event_output.write(json.dumps(event, ensure_ascii=False) + "\n")

            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [executor.submit(worker, question) for question in questions]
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
    manifest["vllm_after"] = snapshot_metrics(folder, "after")
    write_json(folder / "run-manifest.json", manifest)
    return summarize_run(folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sequential", "concurrency"])
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--email", required=True)
    parser.add_argument("--password-stdin", action="store_true")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--phase", default="dev-initial")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--levels", nargs="+", type=int, default=[10, 20])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    password = sys.stdin.readline().rstrip("\r\n") if args.password_stdin else getpass.getpass("Dify password: ")
    console = DifyConsole(args.host, args.email, password)
    registry = config_registry()
    unknown = set(args.configs) - set(registry)
    if unknown:
        raise ValueError(f"Unknown configurations: {sorted(unknown)}")
    write_configuration_matrix(registry)
    if args.command == "sequential":
        summaries = [run_sequential(console, registry, config_id, args.phase, args.split, args.resume) for config_id in args.configs]
        print(json.dumps([{"config_id": row["config_id"], "quality": row["quality"], "latency_ms": row["latency_ms"]} for row in summaries], ensure_ascii=False, indent=2))
    else:
        previous = []
        for level in args.levels:
            if previous and any(row["failure_rate"] is None or row["failure_rate"] > 0.05 or row["stop_reason"] for row in previous):
                print("Not increasing load: previous group had service stop or failure rate above 5%", flush=True)
                break
            current = []
            for config_id in args.configs:
                summary = run_concurrency(console, registry, config_id, level, args.resume)
                current.append(summary)
                print(json.dumps({"config_id": config_id, "concurrency": level, "completed": summary["completed"], "failed": summary["failed"], "successful_rps": summary["successful_rps"], "complete_p95_ms": summary["latency_ms"]["complete"]["p95"]}, ensure_ascii=False), flush=True)
                if summary["stop_reason"]:
                    break
            previous = current
            if any(row["stop_reason"] for row in current):
                break


if __name__ == "__main__":
    main()
