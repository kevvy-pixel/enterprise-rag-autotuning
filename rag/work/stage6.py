import hashlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

from stage3_run import (HISTORY, OnlineRuntime, SemanticClient, create_keys, dump, remove_keys,
                        run_group, utc_now, worker_concurrency)
from scoring import evidence_text

ROOT = Path(__file__).parent
OUT = ROOT.parent / "outputs"
FACTS = OUT / "阶段六-独立验证题.jsonl"
SCHEDULE = [(4060, 10, ("B1", "uniform")), (4060, 20, ("uniform", "B1")),
            (4061, 10, ("uniform", "B1")), (4061, 20, ("B1", "uniform"))]


def rows(file):
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]


def freeze():
    base = HISTORY / "inputs"
    old = rows(base / "questions/questions-100.jsonl")
    pilot = rows(base / "pilot/sample/questions.jsonl")
    excluded = {d for q in old for d in q["gold_document_ids"]}
    excluded.update(d for q in pilot for d in q["expected_doc_ids"])
    out = []
    for index, line in enumerate((ROOT / "stage6_facts.tsv").read_text(encoding="utf-8").splitlines(), 1):
        suffix, number, quote, answer, pattern, exact, fuzzy, similar = line.split("\t")
        source = "dsid_" + suffix
        line_index = int(number) - 1
        doc = (base / f"pilot/sample/documents/{source}.txt").read_text(encoding="utf-8").splitlines()
        if source in excluded or quote not in doc[line_index] or not re.search(pattern, answer, re.I):
            raise ValueError(f"Fact failed source or rubric verification: {index}")
        for kind, query in (("precise", exact), ("fuzzy", fuzzy), ("similar", similar)):
            if query:
                suffix = {"precise": "E", "fuzzy": "F", "similar": "S"}[kind]
                out.append({"question_id": f"H{index:02}{suffix}", "fact_id": f"H{index:02}", "split": "independent",
                            "question_type": kind, "question": query, "reference_answer": answer,
                            "parent_question_id": f"H{index:02}E" if kind == "similar" else None,
                            "gold_document_ids": [source], "answer_regex": pattern,
                            "gold_evidence": [{"document_id": source, "line": int(number), "quote": quote}]})
    assert len(out) == 28 and len({q["question_id"] for q in out}) == 28
    with FACTS.open("x", encoding="utf-8") as stream:
        for q in out:
            stream.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"Frozen 28 queries on 12 facts, SHA-256={hashlib.sha256(FACTS.read_bytes()).hexdigest()}", flush=True)


def score(record, question):
    answer = (record.get("answer") or "").replace("–", "-").replace("—", "-")
    correct = record["success"] and bool(re.search(question["answer_regex"], answer, re.I))
    target = evidence_text(question["gold_evidence"][0]["quote"])
    covered = any(target in evidence_text(row["content"]) for row in record["ordered_segments"])
    return {"answer_fields_correct": correct, "evidence_covered": covered, "grader": "stage6-numeric-v1"}


def run(tag):
    assert worker_concurrency() == [6]
    if subprocess.check_output(["docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$",
                                "--format", "{{.Names}}"], text=True).strip():
        raise RuntimeError("Pre-existing experiment gateway")
    run_dir = ROOT / tag
    run_dir.mkdir(exist_ok=False)
    manifest = {"dataset_sha256": hashlib.sha256(FACTS.read_bytes()).hexdigest(), "schedule": SCHEDULE,
                "started_at": utc_now(), "worker": 6}
    dump(run_dir / "run.json", manifest)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    runtime = OnlineRuntime(run_dir)
    keys = {}
    try:
        runtime.start()
        keys = create_keys()
        plain = SemanticClient(runtime.client.gateway_url, runtime.client.rerank_url, rewrite=False, rerank=False)
        questions = rows(FACTS)
        for seed, concurrency, arms in SCHEDULE:
            shuffled = questions[:]
            random.Random(seed).shuffle(shuffled)
            warmup = [next(q for q in shuffled if q["question_type"] == kind)
                      for kind in ("precise", "fuzzy", "similar")]
            for arm in arms:
                name = f"seed{seed}-c{concurrency}-{arm}"
                client = None if arm == "B1" else plain
                token = keys["B1" if client is None else "candidate"][1]
                warm = run_group(run_dir / (name + "-warmup"), warmup, arm, client, token, 3,
                                 phase="stage6_warmup", scorer=score)
                if not all(row["success"] for row in warm):
                    raise RuntimeError(f"Warmup failed for {name}")
                print(f"Starting {name}", flush=True)
                run_group(run_dir / name, shuffled, arm, client, token, concurrency, phase="stage6_independent",
                          scorer=score, record_upstream_failures=True)
    finally:
        try:
            if keys:
                remove_keys(keys)
        finally:
            runtime.stop()
    dump(run_dir / "complete.json", {"groups": 8, "formal_requests": 224, "temporary_keys_removed": True})


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        run(sys.argv[1])
