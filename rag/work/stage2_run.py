import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
HISTORY = (Path(__file__).resolve().parents[2] / "shared")
DEV_SHA = "d0eb904656deb17ffe7c02b83d267aac5d6279df8694a3358cd9b5c1f9ed3545"
BASE = {"queries": 3, "pool": 12, "k": 8, "rerank": True}
DEV = HISTORY / "inputs/questions/questions-dev.jsonl"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("pilot", "methods", "variants", "indexes"))
    parser.add_argument("--mode", choices=("semantic", "hybrid"), default="hybrid")
    parser.add_argument("--dataset-id")
    parser.add_argument("--weight", type=float, default=0.7)
    parser.add_argument("--tag")
    args = parser.parse_args()
    if hashlib.sha256(DEV.read_bytes()).hexdigest() != DEV_SHA:
        raise RuntimeError("Unexpected dev corpus fingerprint")
    frozen = {row["question_id"]: row["semantic_direct"] for row in rows(
        HISTORY / "run-02/replay/candidate-seed4060-c10/requests.jsonl")}
    qs = rows(DEV)
    if args.phase == "pilot":
        pilot_ids = ("Q016", "Q034", "Q002")
        qs = [row for row in qs if row["question_id"] in pilot_ids] + [
            next(row for row in qs if row["question_type"] == "similar")
        ]
    for row in qs:
        old = frozen[row["question_id"]]
        queries = old["queries"]
        if not old["success"] or not 1 <= len(queries) <= 3 or queries[0] != row["question"]:
            raise RuntimeError(f"Invalid frozen rewrite snapshot for {row['question_id']}")
        row["queries"] = queries

    rerank_host = subprocess.check_output([
        "docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
        "enterprise-rag-rerank",
    ], text=True).strip()
    payload = {"questions": qs, "reranker": f"http://{rerank_host}:8002/v1/rerank",
               "modes": ["semantic", "hybrid"], "shapes": {"base": BASE}, "vector_weight": args.weight}
    if args.dataset_id:
        payload["dataset_id"] = args.dataset_id
    if args.phase == "variants":
        payload["modes"] = [args.mode]
        payload["shapes"] = {"base": BASE, "k5": {**BASE, "k": 5},
                             "one_query": {**BASE, "queries": 1},
                             "no_rerank": {**BASE, "rerank": False},
                             "fast_path": {**BASE, "queries": 1, "rerank": False, "k": 3}}
    if args.phase == "indexes":
        payload["modes"] = [args.mode]
    source = (ROOT / "stage2_retrieval.py").read_text(encoding="utf-8")
    source += "\nmain(json.loads(" + repr(json.dumps(payload, ensure_ascii=True)) + "))\n"
    tag = args.tag or args.phase
    with (ROOT / f"stage2-{tag}.jsonl").open("x", encoding="utf-8") as raw:
        with (ROOT / f"stage2-{tag}.stderr").open("x", encoding="utf-8") as errors:
            result = subprocess.run(
                ["docker", "compose", "exec", "-T", "api", "python", "-"],
                cwd="__DIFY_COMPOSE_DIR__", env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                input=source, encoding="utf-8", stdout=raw, stderr=errors, timeout=600,
            )
    print(f"{tag}: {len(qs)} questions, exit={result.returncode}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
