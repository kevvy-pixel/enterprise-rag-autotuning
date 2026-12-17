import concurrent.futures
import hashlib
import json
import os
import random
import re
import subprocess
import threading
from pathlib import Path
from statistics import median
from urllib.error import URLError
from urllib.request import urlopen

import m5_run as trial
from m0_summarize import engine_stats, resource_stats
from stage3_run import run_group, score_record
from scoring import evidence_text

ROOT = trial.ROOT
RAW = ROOT / "raw/M6"
REPORT = ROOT / "reports"
INPUT = ROOT / "input"
MAIN_DATA = INPUT / "questions-100.jsonl"
INDEPENDENT = INPUT / "阶段六-独立验证题.jsonl"
LOCKED = REPORT / "M6-候选配置冻结.json"
KINDS = trial.KINDS
LOADS = trial.LOADS
ORDER = [
    (4060, (10, 20), ("mb0", "int8", "graph")),
    (4061, (20, 10), ("graph", "mb0", "int8")),
    (4062, (10, 20), ("int8", "graph", "mb0")),
]
FILE_SHA = {
    MAIN_DATA: "69195aab65c199bee75df96a0233f194ea030af98bbd12a5d887c3fa7f146975",
    INDEPENDENT: "1099e8750292416c91ff1e71c0e0585871303997504549f9bdac3b95d59dd0ec",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    trial.dump(path, obj)


def configurations():
    freeze = read(LOCKED)
    specs = [freeze["baseline"], *freeze["candidates"]]
    mapped = {}
    for arm, config in zip(("mb0","int8","graph"), specs, strict=True):
        mapped[arm] = trial.config("int8" if config["precision"] == "gptq_int8" else config["precision"],
                                   "graph" if config["execution"] == "cuda_graph" else config["execution"],
                                   config["max_num_seqs"],config["max_num_batched_tokens"])
    return mapped


def independent_score(r, q):
    answer = (r.get("answer") or "").replace("–", "-").replace("—", "-")
    correct = r["success"] and bool(re.search(q["answer_regex"], answer, re.I))
    target = evidence_text(q["gold_evidence"][0]["quote"])
    found = any(target in evidence_text(row["content"]) for row in r["ordered_segments"])
    return {"answer_fields_correct": correct, "evidence_covered": found, "grader": "stage6-numeric-v1"}


def endpoint_ready():
    try:
        with urlopen("http://127.0.0.1:8000/health",timeout=5) as r:
            return r.status == 200
    except (URLError, TimeoutError):
        return False


def archive(path):
    store = RAW / "interrupted"
    store.mkdir(exist_ok=True)
    for n in range(1,100):
        dest = store / f"{path.parent.name}-{path.name}-attempt{n}"
        if not dest.exists():
            path.rename(dest)
            return
    raise RuntimeError("Unexpected number of interrupted groups")


def collect(folder, config, label, ordered, concurrency, client, key, scorer, phase, *, expected_worker=6):
    folder.mkdir()
    warm = [next(q for q in ordered if q["question_type"] == k) for k in KINDS]
    checks = run_group(folder/"warmup",warm,label,client,key,3,phase=phase+"_warmup",scorer=scorer, expected_worker=expected_worker)
    if not all(r["success"] for r in checks):
        raise RuntimeError(f"Warmup failed for {label}: {[r['failure_reason'] for r in checks if not r['success']]}")
    (folder/"engine-before.prom").write_text(trial.metrics(),encoding="utf-8")
    stop=threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        monitor=pool.submit(trial.sample_resources,stop,folder/"resources.jsonl")
        try:
            print(f"Starting {folder.parent.name}/{folder.name} {label}",flush=True)
            rows=run_group(folder/"full",ordered,label,client,key,concurrency,phase=phase,scorer=scorer,
                           record_upstream_failures=True, expected_worker=expected_worker)
        finally:
            stop.set()
            monitor.result()
    (folder/"engine-after.prom").write_text(trial.metrics(),encoding="utf-8")
    good=[r for r in rows if r["success"]]
    eng=engine_stats(folder,good)
    if len(good)==len(rows) and not eng["attributable"]:
        raise RuntimeError(f"Model counters mismatch in {label}")
    g=trial.stats(rows,config,resource_stats(folder)["used_mib"]["max"])
    g.update(engine=eng,order=[q["question_id"] for q in ordered],ended_at=trial.utc_now())
    write(folder/"summary.json",g)
    print(f"Finished {folder.parent.name}/{folder.name}: {g['success']}/{g['requests']}, "
          f"exact P95={g['precision_p95']:.2f}s, output={g['output_tps']:.1f}tok/s",flush=True)
    return g


def fold_quality(results):
    combined={}
    base="mb0"
    for arm,load_groups in results.items():
        if arm == base:
            continue
        outcome={}
        for c in LOADS:
            pairs=[(results[base][c][seed],load_groups[c][seed]) for seed,_,_ in ORDER]
            exact=[100*(1-b["precision_p95"]/a["precision_p95"]) for a,b in pairs]
            out=[100*(b["output_tps"]/a["output_tps"]-1) for a,b in pairs]
            q={k:sum(b["counts"][k]-a["counts"][k] for a,b in pairs) for k in KINDS}
            outcome[c]={"quality_change":q,"all_slo":all(b["slo"] for _,b in pairs),
                        "exact_p95_reduction_pct":median(exact),"output_gain_pct":median(out),
                        "paired_exact_pct":exact,"paired_output_pct":out,
                        "median_exact_p95":median(b["precision_p95"] for _,b in pairs)}
        scores=[g[k] for g in outcome.values() for k in ("exact_p95_reduction_pct","output_gain_pct")]
        combined[arm]={"by_load": outcome,
                       "eligible":all(g["all_slo"] and min(g["quality_change"].values())>=0 for g in outcome.values())
                                  and min(scores)>=-5 and max(scores)>=5}
    plausible=[n for n,v in combined.items() if v["eligible"]]
    plausible.sort(key=lambda a:(max(v["median_exact_p95"] for v in combined[a]["by_load"].values()),
                                 -min(v["output_gain_pct"] for v in combined[a]["by_load"].values())))
    return combined, plausible[0] if plausible else "mb0"


def main():
    os.environ["NO_PROXY"]=os.environ["no_proxy"]="*"
    trial.RAW=RAW
    trial.MODEL="enterprise-rag-m6-temp"
    trial.worker_ready()
    for path, target in FILE_SHA.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=target:
            raise RuntimeError(f"Dataset fingerprint mismatch: {path.name}")
    if trial.cmd("docker","ps","-a","--filter","name=^/enterprise-semantic-gateway$","--format","{{.Names}}").strip():
        raise RuntimeError("Pre-existing experiment gateway")
    specs=configurations()
    if (RAW/"complete.json").exists():
        raise FileExistsError("M6 already complete")
    RAW.mkdir(exist_ok=True)
    for f in ("startup","main","independent"):
        (RAW/f).mkdir(exist_ok=True)
    if (RAW/"plan.json").exists():
        prior=read(RAW/"plan.json")
        if prior["frozen_configuration_sha256"]!=hashlib.sha256(LOCKED.read_bytes()).hexdigest():
            raise RuntimeError("Frozen M6 setup changed after launch")
    else:
        write(RAW/"plan.json",{"started_at":trial.utc_now(),"frozen_configuration_sha256":hashlib.sha256(LOCKED.read_bytes()).hexdigest(),
                              "schedule":ORDER,"candidate_specs":specs,"main_group_size":100,
                              "rule":"by load and type aggregate >= MB0, all groups SLO, paired median exact P95 and "
                                     "output throughput both within -5% at both loads, at least one >= +5%; "
                                     "eligible priority is lowest worst-load exact P95",
                              "independent_rule":"MB0 and selected candidate at both loads on 28 questions; "
                                                 "each load exact and total correct >= MB0 to support deployment choice"})
    qs=trial.read(MAIN_DATA)
    aux=trial.read(INDEPENDENT)
    runtime=trial.OnlineRuntime(RAW)
    keys={}
    live=None
    results={a:{l:{} for l in LOADS} for a in specs}
    extra={}

    def measurement(root, block, arm, seed, load, data, scorer, phase):
        nonlocal live
        path=RAW/root/block
        if (path/"summary.json").exists():
            return read(path/"summary.json")
        if path.exists():
            archive(path)
        order=data[:]
        random.Random(seed).shuffle(order)
        for retry in range(2):
            if live!=arm or not endpoint_ready():
                label=f"{root}-{block}-attempt{retry+1}"
                state=trial.start(specs[arm],label)
                if not state["available"]:
                    raise RuntimeError(f"{arm} unavailable: {state}")
                live=arm
            try:
                return collect(path,specs[arm],arm,order,load,client,key,scorer,phase)
            except (URLError,RuntimeError,TimeoutError):
                if retry or endpoint_ready():
                    raise
                archive(path)
                live=None
                print(f"Retrying {root}/{block} after model service interruption",flush=True)

    try:
        runtime.start()
        keys=trial.create_keys()
        key=keys["candidate"][1]
        client=trial.SemanticClient(runtime.client.gateway_url,runtime.client.rerank_url,rewrite=False,rerank=False)
        for seed, loads, arms in ORDER:
            for arm in arms:
                for c in loads:
                    block=f"{arm}-seed{seed}-c{c}"
                    results[arm][c][seed]=measurement("main",block,arm,seed,c,qs,score_record,"m6_validation")
                    write(RAW/"main-progress.json",results)
        comparisons, selected=fold_quality(results)
        write(RAW/"main-selection.json",{"selected_for_independent":selected,"comparisons":comparisons})
        print(f"Main selection: {selected}",flush=True)
        for arm in ("mb0",selected) if selected!="mb0" else ("mb0",):
            extra[arm]={c:measurement("independent",f"{arm}-c{c}",arm,4063,c,aux,independent_score,"m6_independent")
                        for c in LOADS}
            write(RAW/"independent-progress.json",extra)
    finally:
        try:
            if keys:
                trial.remove_keys(keys)
        finally:
            runtime.stop()
    gated=selected
    if selected!="mb0" and not all(extra[selected][c]["slo"] and
        extra[selected][c]["counts"]["precise"]>=extra["mb0"][c]["counts"]["precise"] and
        extra[selected][c]["quality"]>=extra["mb0"][c]["quality"] for c in LOADS):
        gated="mb0"
    write(RAW/"complete.json",{"ended_at":trial.utc_now(),"main":results,"comparisons":comparisons,
                               "selected_for_independent":selected,"independent":extra,"final_choice":gated,
                               "temporary_keys_removed":True})


if __name__=="__main__":
    main()
