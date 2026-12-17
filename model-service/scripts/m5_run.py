import concurrent.futures
import hashlib
import json
import os
import random
import re
import subprocess
import threading
from pathlib import Path

from m0_run import gpu_watch as sample_resources, metrics, worker_ready
from m0_summarize import engine_stats, resource_stats
from m1_run import gpu_watch, metric_snapshot, counters
from m4_run import ask, read, DATA, PROMPTS, SOURCE_RUN
from stage3_run import SemanticClient, create_keys, dump, remove_keys, run_group, utc_now
from m0_gateway import OnlineRuntime
from stage3_summarize import correct, covered, describe

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/M5"
MODEL = "enterprise-rag-m5-model-temp"
ORIGINAL = "/opt/rag-qwen/Qwen3-1.7B"
BASE = "fp16-eager-s8-b1024"
KINDS = ("precise", "fuzzy", "similar")
LOADS = (10, 20)


def write(path, value):
    dump(path, value)


def cmd(*args):
    return subprocess.check_output(args, text=True, timeout=30)


def config(format, mode, seqs, batch):
    return {"format": format, "mode": mode, "seqs": seqs, "batch": batch}


def name(c):
    return f"{c['format']}-{c['mode']}-s{c['seqs']}-b{c['batch']}"


ARMS = [
    config("fp16", "eager", 8, 1024),
    config("fp16", "eager", 4, 2048),
    config("fp16", "eager", 12, 1024),
    config("fp16", "eager", 4, 1024),
    config("fp16", "eager", 8, 2048),
    config("fp16", "eager", 12, 2048),
    config("int8", "eager", 8, 1024),
    config("int8", "eager", 12, 2048),
    config("fp16", "graph", 8, 1024),
    config("fp16", "graph", 8, 2048),
]


def load_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def start(c, section):
    label = section + "-" + name(c)
    folder = RAW / "startup"
    log = folder / (label+".log")
    if c["mode"] == "graph" and os.environ.get("M5_GRAPH_READY") != "1":
        status = {"available": False, "reason": "CUDA Graph build prerequisites unavailable"}
        write(folder/(label+".json"), status)
        return status
    path = "/m3-weights/Qwen3-1.7B-GPTQ-Int8" if c["format"] == "int8" else ORIGINAL
    argv = ["bash", str(ROOT/"scripts/m5_serve.sh"), MODEL, path, str(c["seqs"]), str(c["batch"]), c["mode"]]
    with log.open("w", encoding="utf-8") as output:
        status = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, timeout=225)
    raw = cmd("docker", "exec", MODEL, "cat", "/tmp/m5-server.log")
    (folder/(label+"-engine.log")).write_text(raw, encoding="utf-8")
    cfg = next((line for line in raw.splitlines() if "Initializing a V1 LLM engine" in line), "")
    params = next((line for line in raw.splitlines() if "args: Namespace(" in line), "")
    quant = re.search(r"quantization=([^, ]+)", cfg)
    quant_value = quant.group(1) if quant else None
    captured = "Graph capturing finished" in raw
    fixed = all(x in cfg for x in ("dtype=torch.float16", "max_seq_len=4096",
                                   "enable_prefix_caching=False", "chunked_prefill_enabled=True"))
    fixed = fixed and all(re.search(r"(?:\b)" + re.escape(f) + r"(?=[,)])", params) for f in (
        f"max_num_seqs={c['seqs']}", f"max_num_batched_tokens={c['batch']}", "gpu_memory_utilization=0.65"))
    available = (status.returncode == 0 and fixed and f"enforce_eager={c['mode'] == 'eager'}" in cfg and
                 ((c["mode"] == "graph" and captured) or c["mode"] == "eager") and
                 (quant_value == "None" if c["format"] == "fp16" else quant_value == "gptq_marlin"))
    lines = [line for line in raw.splitlines() if any(x in line for x in
             ("GPU KV cache size", "Graph capturing finished", "Model loading took"))]
    info = dict(available=available, return_code=status.returncode, quantization=quant_value,
                graph_captured=captured, resource_lines=lines)
    if not available:
        info["reason"] = "Startup or engine configuration verification failed"
    write(folder/(label+".json"), info)
    print(f"{label}: {'ready' if available else 'unavailable'}", flush=True)
    return info


def stats(rows, c, gpu_peak=None):
    by_kind = {k: describe([r for r in rows if r["question_type"] == k]) for k in KINDS}
    successful = [r for r in rows if r["success"]]
    d = describe(rows)
    interval = max(r["end_monotonic"] for r in rows)-min(r["start_monotonic"] for r in rows)
    output_count = sum(r["metadata"]["usage"]["completion_tokens"] for r in successful)
    input_count = sum(r["metadata"]["usage"]["prompt_tokens"] for r in successful)
    return dict(config=c, counts={k: by_kind[k]["correct"] for k in KINDS},
                precision_p95=by_kind["precise"]["p95"], full_p95=d["p95"], ttft_p95=d["ttft_p95"],
                outputs=output_count, inputs=input_count, time_s=interval,
                output_tps=output_count/interval, rps=len(successful)/interval,
                qats=sum(correct(r) and covered(r) and r["complete_ms"] <= 20000 for r in rows)/interval,
                quality=sum(correct(r) for r in rows), success=len(successful), requests=len(rows),
                gpu_peak_mib=gpu_peak,
                slo=len(successful) >= .95*len(rows) and d["p95"] is not None and d["p95"] <= 20)


def direct(items, c, load):
    folder = RAW/"direct"/f"{name(c)}-c{load}"
    folder.mkdir()
    qs = items[:]
    random.Random(4060 + load).shuffle(qs)
    warm = [ask(q, "original") for q in qs[:2]]
    if not all(r["success"] for r in warm):
        raise RuntimeError(f"Warmup failed: {folder.name}")
    write(folder/"warmup.json",warm)
    before = counters(metric_snapshot(folder/"engine-before.prom"))
    gate = threading.Barrier(load)
    active = {"lock": threading.Lock(), "now": 0, "peak": 0}
    results = []
    with (folder/"requests.jsonl").open("x", encoding="utf-8") as raw:
        with gpu_watch(folder/"resources.jsonl"):
            with concurrent.futures.ThreadPoolExecutor(max_workers=load) as pool:
                tasks = [pool.submit(ask,q,"original",gate if i<load else None,active) for i,q in enumerate(qs)]
                for task in concurrent.futures.as_completed(tasks):
                    r = task.result()
                    results.append(r)
                    raw.write(json.dumps(r,ensure_ascii=False)+"\n")
                    raw.flush()
    after = counters(metric_snapshot(folder/"engine-after.prom"))
    resource = resource_stats(folder)
    result = stats(results,c,resource["used_mib"]["max"])
    if len({r["question_id"] for r in results})!=len(qs) or active["peak"]!=load:
        raise RuntimeError(f"Workload audit failed: {folder.name}")
    if result["success"] == len(qs) and any(
        after["vllm:"+metric] - before["vllm:"+metric] != expected
        for metric,expected in (("request_success_total",len(qs)),("prompt_tokens_total",result["inputs"]),
                                ("generation_tokens_total",result["outputs"]))):
        raise RuntimeError(f"Engine count mismatch: {folder.name}")
    result["order"] = [q[0]["question_id"] for q in qs]
    write(folder/"summary.json",result)
    print(f"{folder.name}: {result['success']}/{len(qs)}, exact P95={result['precision_p95']:.2f}s, "
          f"out={result['output_tps']:.1f}tok/s",flush=True)
    return result


def shortlist(direct_stats):
    reference = direct_stats[BASE]
    pool = []
    for n, groups in direct_stats.items():
        if n == BASE:
            continue
        eligible = all(groups[c]["success"] == groups[c]["requests"] and groups[c]["slo"] and
                       all(groups[c]["counts"][k] >= reference[c]["counts"][k] for k in KINDS)
                       for c in LOADS)
        if not eligible:
            continue
        gains = {c: (1-groups[c]["precision_p95"]/reference[c]["precision_p95"],
                     groups[c]["output_tps"]/reference[c]["output_tps"]-1) for c in LOADS}
        if min(v for pair in gains.values() for v in pair) < -0.10 or max(v for pair in gains.values() for v in pair) < .05:
            continue
        key = (-gains[20][0], -gains[20][1], -gains[10][0], n)
        pool.append((key,n,gains))
    pool.sort()
    selected = []
    for _,n,gains in pool:
        family = n.split("-s")[0]
        if family not in {x["label"].split("-s")[0] for x in selected}:
            selected.append({"label":n, "direct_gains":gains})
        if len(selected)==2:
            break
    return selected


def full_group(c, load, questions, runtime, key):
    label = f"{name(c)}-c{load}"
    folder = RAW / "dify" / label
    folder.mkdir()
    qs = questions[:]
    random.Random(4060+load).shuffle(qs)
    client = SemanticClient(runtime.client.gateway_url, runtime.client.rerank_url, rewrite=False, rerank=False)
    warm = [next(q for q in qs if q["question_type"] == k) for k in KINDS]
    ready = run_group(folder/"warmup",warm,name(c),client,key,3,phase="m5_warmup")
    if not all(r["success"] for r in ready):
        raise RuntimeError(f"Warmup failed: {label}")
    (folder/"engine-before.prom").write_text(metrics(),encoding="utf-8")
    stop = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        watch = pool.submit(sample_resources,stop,folder/"resources.jsonl")
        try:
            print(f"Starting full Dify {label}",flush=True)
            rows = run_group(folder/"full",qs,name(c),client,key,load,phase="m5_full_screen",record_upstream_failures=True)
        finally:
            stop.set()
            watch.result()
    (folder/"engine-after.prom").write_text(metrics(),encoding="utf-8")
    engine = engine_stats(folder,[r for r in rows if r["success"]])
    if all(r["success"] for r in rows) and not engine["attributable"]:
        raise RuntimeError(f"Full engine delta did not match: {label}")
    result = stats(rows,c,resource_stats(folder)["used_mib"]["max"])
    result["engine"] = engine
    result["order"] = [q["question_id"] for q in qs]
    write(folder/"summary.json",result)
    return result


def main():
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    worker_ready()
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != "69195aab65c199bee75df96a0233f194ea030af98bbd12a5d887c3fa7f146975":
        raise RuntimeError("Frozen corpus changed")
    manifest = load_json(ROOT/"input/quantized/Qwen3-1.7B-GPTQ-Int8/source-manifest.json")
    if manifest["revision"] != "382fed3fa21d1a7e837b42a500564a0c4be4f060":
        raise RuntimeError("Unexpected INT8 checkpoint")
    qs = read(DATA)
    qmap = {q["question_id"]: q for q in qs}
    sources = {q["question_id"]:q["ordered_segments"] for q in read(SOURCE_RUN)}
    prompts = {p["question_id"]:p for p in read(PROMPTS)}
    if set(qmap)!=set(sources) or set(qmap)!=set(prompts):
        raise RuntimeError("Frozen materials do not align")
    selected = []
    for kind, count in (("precise",10),("fuzzy",10),("similar",4)):
        pool = [q["question_id"] for q in qs if q["split"]=="dev" and q["question_type"]==kind]
        rng = random.Random(4877)
        selected.extend(rng.sample(pool,count))
    items=[(prompts[q],qmap[q],sources[q]) for q in sorted(selected)]
    RAW.mkdir(exist_ok=False)
    for x in ("startup","direct","dify"):
        (RAW/x).mkdir()
    plan={"started":utc_now(),"baseline":BASE,"arms":ARMS,"direct_ids":sorted(selected),
          "load":[10,20],"direct_each":24,"fixed":"original instructions, temperature 0, natural output <=256, prefix off, chunked on, 4096 context, 0.65 memory",
          "direct_gate":"zero quality decline by type at both loads, full service threshold, no >10% regression in exact P95 or output throughput, >=5% gain on either measure in some load",
          "direct_ranking":"20-concurrency exact P95 gain, then output rate; at most two different weight/execution families",
          "dify_gate":"same-question quality >= reference for each type/load and existing service threshold for each group",
          "dify_scope":"baseline and up to two screened configurations, 100 questions x 2 loads x 1 run"};
    write(RAW/"plan.json",plan)
    stage, direct_stats = {}, {}
    for i,c in enumerate(ARMS):
        label=name(c)
        stage[label]=start(c,"direct")
        if not stage[label]["available"]:
            if label==BASE:
                raise RuntimeError("Baseline not available")
            continue
        direct_stats[label]={l:direct(items,c,l) for l in (LOADS if i%2==0 else LOADS[::-1])}
        write(RAW/"direct-progress.json",{"startup":stage,"groups":direct_stats})
    selected = shortlist(direct_stats)
    write(RAW/"shortlist.json",selected)
    print(f"Direct screening candidates: {[i['label'] for i in selected]}",flush=True)
    if cmd("docker","ps","-a","--filter","name=^/enterprise-semantic-gateway$","--format","{{.Names}}").strip():
        raise RuntimeError("Pre-existing experiment gateway")
    runtime=OnlineRuntime(RAW)
    keys = {}
    full={}
    try:
        runtime.start()
        keys=create_keys()
        for i,label in enumerate([BASE,*[g["label"] for g in selected]]):
            c=next(c for c in ARMS if name(c)==label)
            if not start(c,"dify")["available"]:
                raise RuntimeError(f"Finalist failed to restart: {label}")
            full[label]={l:full_group(c,l,qs,runtime,keys["candidate"][1]) for l in (LOADS if i%2==0 else LOADS[::-1])}
            write(RAW/"dify-progress.json",full)
    finally:
        try:
            if keys:
                remove_keys(keys)
        finally:
            runtime.stop()
    write(RAW/"complete.json",{"ended":utc_now(),"startup":stage,"direct":direct_stats,"shortlist":selected,"dify":full,
                               "temporary_keys_removed":True})


if __name__=="__main__":
    main()
