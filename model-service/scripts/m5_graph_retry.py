import json
import os
import subprocess
from pathlib import Path

import m5_run as trial

ROOT = trial.ROOT
ORIGINAL = ROOT / "raw/M5"
RAW = ROOT / "raw/M5-Graph-recovery"
trial.RAW = RAW
trial.MODEL = os.environ.get("M5_TEMP_MODEL_NAME", trial.MODEL)


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    original = load(ORIGINAL / "complete.json")
    fixed = load(ORIGINAL / "plan.json")
    trial.worker_ready()
    questions = trial.read(trial.DATA)
    qmap = {q["question_id"]: q for q in questions}
    prompts = {p["question_id"]: p for p in trial.read(trial.PROMPTS)}
    sources = {q["question_id"]:q["ordered_segments"] for q in trial.read(trial.SOURCE_RUN)}
    items=[(prompts[q],qmap[q],sources[q]) for q in fixed["direct_ids"]]
    reuse = os.environ.get("M5_REUSE_GRAPH_DIRECT") == "1"
    if reuse:
        (RAW/"dify").mkdir()
        startups, results, full = {}, {}, {}
        for c in (c for c in trial.ARMS if c["mode"] == "graph"):
            n=trial.name(c)
            startups[n]=load(RAW/"startup"/f"direct-retry-{n}.json")
            if startups[n]["available"]:
                results[n]={l:load(RAW/"direct"/f"{n}-c{l}"/"summary.json") for l in trial.LOADS}
    else:
        RAW.mkdir(exist_ok=False)
        for directory in ("startup","direct","dify"):
            (RAW/directory).mkdir()
        trial.write(RAW/"plan.json", {"reason":"retry with compiler cache rooted in temporary writable storage",
                                     "original_plan":str(ORIGINAL/"plan.json"),
                                     "configs":[c for c in trial.ARMS if c["mode"]=="graph"]})
        startups, results, full = {}, {}, {}
        for i,c in enumerate(c for c in trial.ARMS if c["mode"]=="graph"):
            n=trial.name(c)
            startups[n]=trial.start(c,"direct-retry")
            if startups[n]["available"]:
                results[n]={l:trial.direct(items,c,l) for l in (trial.LOADS if i%2==0 else trial.LOADS[::-1])}
    direct={n:{int(l):g for l,g in v.items()} for n,v in original["direct"].items()}
    direct.update(results)
    best=trial.shortlist(direct)
    new_graph=[r for r in best if r["label"] in results]
    trial.write(RAW/"shortlist.json", {"combined_top_two":best,"supplemental_dify":new_graph})
    if new_graph:
        if trial.cmd("docker","ps","-a","--filter","name=^/enterprise-semantic-gateway$","--format","{{.Names}}").strip():
            raise RuntimeError("Pre-existing experiment gateway")
        runtime=trial.OnlineRuntime(RAW)
        keyset={}
        try:
            runtime.start()
            keyset=trial.create_keys()
            # Contemporary FP16 reference preserves a fair comparison after restart.
            for i,label in enumerate([trial.BASE,*[r["label"] for r in new_graph]]):
                c=next(c for c in trial.ARMS if trial.name(c)==label)
                if not trial.start(c,"dify-retry")["available"]:
                    raise RuntimeError(f"Supplemental finalist failed to restart: {label}")
                full[label]={l:trial.full_group(c,l,questions,runtime,keyset["candidate"][1])
                             for l in (trial.LOADS if i%2==0 else trial.LOADS[::-1])}
        finally:
            try:
                if keyset:
                    trial.remove_keys(keyset)
            finally:
                runtime.stop()
    trial.write(RAW/"complete.json",{"ended":trial.utc_now(),"startup":startups,"direct":results,
               "combined_top_two":best,"dify":full,"temporary_keys_removed":True})


if __name__=="__main__":
    main()
