import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from stage3_run import (HISTORY, OnlineRuntime, SemanticClient, create_keys, dump, remove_keys,
                        run_group, utc_now, worker_concurrency)

ROOT = Path(__file__).parent
DATA = HISTORY / "inputs/questions/questions-100.jsonl"
SHA = "69195aab65c199bee75df96a0233f194ea030af98bbd12a5d887c3fa7f146975"
ARMS = ("B1", "uniform", "oracle")
SEEDS = (4060, 4061, 4062)


class Oracle:
    def __init__(self, plain, reranked, questions):
        self.plain = plain
        self.reranked = reranked
        kinds = {q["question_id"]: q["question_type"] for q in questions}
        self.routes = {q["question_id"]: kinds[q["parent_question_id"]] if q["parent_question_id"]
                       else q["question_type"] for q in questions}
        if set(self.routes.values()) != {"precise", "fuzzy"}:
            raise ValueError("Unexpected routing label")

    def prepare(self, question, **kwargs):
        client = self.reranked if self.routes[question["question_id"]] == "precise" else self.plain
        return client.prepare(question, **kwargs)


def balanced_schedule():
    # Across six blocks each of the six possible arm orders occurs once.
    orders = list(itertools.permutations(ARMS))
    indices = (0, 5, 3, 2, 4, 1)
    return [(seed, c, orders[indices[2*i+j]]) for i, seed in enumerate(SEEDS)
            for j, c in enumerate((10, 20))]


def main():
    output = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "stage4-replay")
    output.mkdir(exist_ok=True)
    if (output / "complete.json").exists():
        raise FileExistsError("This replay is already complete")
    if worker_concurrency() != [6] or hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Worker or dataset did not match the frozen protocol")
    if subprocess.check_output(["docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$",
                                "--format", "{{.Names}}"], text=True).strip():
        raise RuntimeError("Pre-existing experiment gateway")
    questions = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    if len(questions) != 100:
        raise RuntimeError("Incomplete question set")
    schedule = balanced_schedule()
    if not (output / "run.json").exists():
        dump(output / "run.json", {"dataset_sha256": SHA, "schedule": schedule, "worker": 6,
                                  "uniform": "single query without rerank, K=8",
                                  "oracle": "same path for fuzzy; rerank for exact; similar inherits parent",
                                  "started_at": utc_now()})
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    runtime = OnlineRuntime(output)
    keys = {}
    try:
        runtime.start()
        keys = create_keys()
        args = (runtime.client.gateway_url, runtime.client.rerank_url)
        plain = SemanticClient(*args, rewrite=False, rerank=False)
        clients = {"B1": None, "uniform": plain,
                   "oracle": Oracle(plain, SemanticClient(*args, rewrite=False, rerank=True), questions)}
        for seed, concurrency, order in schedule:
            shuffled = questions[:]
            random.Random(seed).shuffle(shuffled)
            warmup = [next(q for q in shuffled if q["question_type"] == kind)
                      for kind in ("precise", "fuzzy", "similar")]
            for arm in order:
                label = f"seed{seed}-c{concurrency}-{arm}"
                group = output / label
                if (group / "manifest.json").exists():
                    print(f"Reusing completed {label}", flush=True)
                    continue
                for old in (group, output / (label + "-warmup")):
                    if old.exists():
                        old.rename(output / (old.name + "-interrupted-" + str(old.stat().st_mtime_ns)))
                token = keys["B1" if arm == "B1" else "candidate"][1]
                client = clients[arm]
                checks = run_group(output / (label + "-warmup"), warmup, arm, client, token, 3,
                                   phase="stage4_warmup")
                if not all(row["success"] for row in checks):
                    raise RuntimeError(f"Warmup failed for {label}")
                print(f"Starting {label}", flush=True)
                run_group(group, shuffled, arm, client, token, concurrency,
                          phase="stage4_full_replay", record_upstream_failures=True)
    finally:
        try:
            if keys:
                remove_keys(keys)
        finally:
            runtime.stop()
    dump(output / "complete.json", {"groups": 18, "formal_requests": 1800, "temporary_keys_removed": True,
                                   "ended_at": utc_now()})


if __name__ == "__main__":
    main()
