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
from urllib.request import urlopen

from stage3_run import (APPS, HISTORY, SemanticClient, app_python, create_keys, dump,
                        remove_keys, run_group, utc_now, worker_concurrency)

from m0_gateway import OnlineRuntime

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
DATA = ROOT / "input/questions-100.jsonl"
SHA = "69195aab65c199bee75df96a0233f194ea030af98bbd12a5d887c3fa7f146975"
SCHEDULE = [(4060, 10), (4060, 20), (4061, 20), (4061, 10), (4062, 10), (4062, 20)]
MODEL = "enterprise-rag-qwen"


def output(args):
    return subprocess.check_output(args, text=True, timeout=120)


def docker_py(code):
    return output(["docker", "exec", MODEL, "/opt/rag-qwen/venv312/bin/python", "-c", code])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics():
    with urlopen("http://127.0.0.1:8000/metrics", timeout=5) as response:
        return response.read().decode()


def worker_ready():
    for _ in range(25):
        if worker_concurrency() == [6]:
            return
        time.sleep(2)
    raise RuntimeError("Worker=6 did not become ready")


def preflight():
    worker_ready()
    if sha(DATA) != SHA:
        raise ValueError("Question set content changed")
    provenance = json.loads(docker_py("""
import hashlib, importlib.metadata, json
from pathlib import Path
import torch
model = Path("/opt/rag-qwen/Qwen3-1.7B")
pid = Path("/opt/rag-qwen/serve.pid").read_text().strip()
argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().rstrip(chr(0)).split(chr(0))
hashes = {}
for p in sorted(model.iterdir()):
    if p.is_file() and (p.suffix in {".json", ".jinja", ".safetensors"}):
        with p.open("rb") as f:
            hashes[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
print(json.dumps({"argv": argv, "vllm": importlib.metadata.version("vllm"), "torch": torch.__version__,
                  "cuda_torch": torch.version.cuda, "device": torch.cuda.get_device_name(),
                  "model_files_sha256": hashes}))
""").splitlines()[-1])
    required = {"--dtype": "half", "--max-model-len": "4096", "--max-num-seqs": "8",
                "--max-num-batched-tokens": "1024", "--gpu-memory-utilization": "0.65"}
    argv = provenance["argv"]
    for flag, value in required.items():
        if flag not in argv or argv[argv.index(flag)+1] != value:
            raise RuntimeError(f"Baseline startup mismatch: {flag}")
    if not {"--enforce-eager", "--enable-chunked-prefill", "--no-enable-prefix-caching"} <= set(argv):
        raise RuntimeError("Baseline engine switches mismatch")
    workflow = app_python(f"""
import hashlib, json
from app import app
from extensions.ext_database import db
from models import App, Dataset, Workflow
with app.app_context(), db.session() as s:
    a = s.get(App, {APPS["candidate"]!r})
    w = s.get(Workflow, a.workflow_id)
    ds = s.get(Dataset, '__DIFY_DATASET_320_ID__')
    llm = next(n['data'] for n in w.graph_dict['nodes'] if n['data']['type'] == 'llm')
    h = hashlib.sha256(json.dumps(llm['prompt_template'], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    print(json.dumps(dict(workflow_id=w.id, version=w.version, prompt_sha256=h, model=llm['model'],
                          dataset_id=ds.id, embedding=ds.embedding_model, retrieval=ds.retrieval_model)))
""")
    provenance["dify"] = json.loads(workflow.splitlines()[-1])
    llm = provenance["dify"]["model"]
    if (provenance["dify"]["workflow_id"] != "__DIFY_CANDIDATE_WORKFLOW_ID__"
            or provenance["dify"]["prompt_sha256"] != "435c5d4e412cadebe76770211c0affe72c4e4a9803053b622ede8695e60cd436"
            or llm["name"].lower() != "qwen3-1.7b"
            or llm["completion_params"].get("temperature") != 0
            or llm["completion_params"].get("max_tokens") != 256):
        raise RuntimeError("Published generation workflow differs from the frozen baseline")
    provenance["host_gpu"] = output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                     "--format=csv,noheader"]).strip()
    provenance["dify_image"] = output(["docker", "inspect", "-f", "{{.Config.Image}} {{.Image}}", "dify-api-1"]).strip()
    provenance["worker"] = worker_concurrency()
    provenance["artifacts_sha256"] = {
        str(f): sha(f) for f in [DATA, *sorted((ROOT / "scripts").glob("*.py")),
            *(HISTORY / "scripts" / name for name in ("scoring.py", "dify_lab.py", "semantic_gateway.py", "request_deadline.py"))]
    }
    startup = output(["docker", "exec", MODEL, "cat", "/opt/rag-qwen/qwen-server.log"])
    (RAW / "engine-startup.log").write_text(startup, encoding="utf-8")
    dump(RAW / "environment.json", provenance)


def gpu_watch(stop, path):
    with path.open("x", encoding="utf-8") as sink:
        while not stop.is_set():
            sample = {"utc": utc_now(), "monotonic": time.perf_counter()}
            try:
                row = output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"]).splitlines()[0].split(",")
                sample.update(zip(("gpu_percent", "used_mib", "free_mib", "temperature_c", "power_w"),
                                  (v.strip() for v in row), strict=True))
                with Path("/proc/stat").open() as p:
                    sample["cpu_ticks"] = list(map(int, p.readline().split()[1:]))
            except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
                sample["error"] = str(error)[:300]
            sink.write(json.dumps(sample) + "\n")
            sink.flush()
            stop.wait(1)


def main():
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    preflight()
    if output(["docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$", "--format", "{{.Names}}"]).strip():
        raise RuntimeError("Pre-existing experiment gateway")
    questions = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    if len({q["question_id"] for q in questions}) != 100:
        raise RuntimeError("Expected 100 distinct questions")
    dump(RAW / "schedule.json", {"blocks": SCHEDULE, "worker": 6, "question_sha256": SHA,
                                "uniform": "320/32; semantic; single query; rerank off; final K=8", "started_at": utc_now()})
    runtime = OnlineRuntime(RAW)
    keys = {}
    try:
        runtime.start()
        keys = create_keys()
        client = SemanticClient(runtime.client.gateway_url, runtime.client.rerank_url, rewrite=False, rerank=False)
        token = keys["candidate"][1]
        for seed, c in SCHEDULE:
            label = f"seed{seed}-c{c}"
            folder = RAW / label
            folder.mkdir(exist_ok=False)
            shuffled = questions[:]
            random.Random(seed).shuffle(shuffled)
            warm = [next(q for q in shuffled if q["question_type"] == kind)
                    for kind in ("precise", "fuzzy", "similar")]
            warmup = run_group(folder / "warmup", warm, "MB0", client, token, 3, phase="m0_warmup")
            if not all(row["success"] for row in warmup):
                raise RuntimeError(f"Warmup failed in {label}: {[r['failure_reason'] for r in warmup if not r['success']]}")
            (folder / "engine-before.prom").write_text(metrics(), encoding="utf-8")
            stop = threading.Event()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as poll:
                sampling = poll.submit(gpu_watch, stop, folder / "resources.jsonl")
                try:
                    print(f"Starting MB0 {label}", flush=True)
                    run_group(folder / "requests", shuffled, "MB0", client, token, c,
                              phase="m0_profile", record_upstream_failures=True)
                finally:
                    stop.set()
                    sampling.result()
            (folder / "engine-after.prom").write_text(metrics(), encoding="utf-8")
            print(f"Completed MB0 {label}", flush=True)
    except Exception:
        diagnostics = subprocess.run(["docker", "logs", "--tail", "160", "enterprise-semantic-gateway"],
                                     capture_output=True, text=True, timeout=20)
        (RAW / "gateway-last-error.log").write_text(diagnostics.stdout + diagnostics.stderr, encoding="utf-8")
        raise
    finally:
        try:
            if keys:
                remove_keys(keys)
        finally:
            runtime.stop()
    dump(RAW / "complete.json", {"groups": len(SCHEDULE), "formal_requests": 600,
                                 "temporary_keys_removed": True, "ended_at": utc_now()})


if __name__ == "__main__":
    main()
