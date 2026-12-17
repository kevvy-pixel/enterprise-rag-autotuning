import json
import re
import time
from pathlib import Path

import requests

from rewrite_questions import MULTI_PROMPT, SINGLE_PROMPT

ROOT = Path(__file__).resolve().parents[1]


def generate(session, question):
    record = dict(question)
    for mode, prompt in (("single", SINGLE_PROMPT), ("multi", MULTI_PROMPT)):
        started = time.perf_counter()
        error = None
        content = ""
        try:
            response = session.post("http://127.0.0.1:8000/v1/chat/completions", json={
                "model": "qwen3-1.7B",
                "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": question["question"]}],
                "temperature": 0.0,
                "max_tokens": 128,
                "stream": False,
            }, timeout=(10, 120))
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        elapsed = (time.perf_counter() - started) * 1000
        if mode == "single":
            record["single_query"] = content or question["question"]
            record["single_raw_response"] = content
        else:
            variants = []
            if content:
                try:
                    match = re.search(r"\[.*\]", content, re.S)
                    variants = json.loads(match.group(0) if match else content)
                    if not isinstance(variants, list) or not all(isinstance(item, str) and item.strip() for item in variants):
                        raise ValueError("Expected a JSON string array")
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    variants = []
            unique = []
            for item in [question["question"], *variants]:
                item = item.strip()
                if item and item not in unique:
                    unique.append(item)
            record["multi_queries"] = unique[:3]
            record["multi_raw_response"] = content
        record.setdefault("rewrite_ms", {})[mode] = elapsed
        record.setdefault("rewrite_errors", {})[mode] = error
    return record


def main():
    output_dir = ROOT / "results" / "semantic"
    existing = {}
    if (output_dir / "rewrites.jsonl").exists():
        existing = {row["question_id"]: row for row in (json.loads(line) for line in (output_dir / "rewrites.jsonl").read_text(encoding="utf-8").splitlines())}
    session = requests.Session()
    session.trust_env = False
    generated = {}
    test_questions = [json.loads(line) for line in (ROOT / "inputs" / "questions" / "questions-test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, question in enumerate(test_questions, 1):
        generated[question["question_id"]] = generate(session, question)
        print(f"Final rewrite {index}/{len(test_questions)} {question['question_id']}", flush=True)
    all_questions = [json.loads(line) for line in (ROOT / "inputs" / "questions" / "questions-100.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [existing.get(row["question_id"]) or generated[row["question_id"]] for row in all_questions]
    with (output_dir / "rewrites-all.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    payload = {
        "dataset_id": "__DIFY_DATASET_320_ID__",
        "final_k": 8,
        "search_method": "semantic_search",
        "config_id": "c320-k8-semantic",
        "questions": rows,
    }
    (ROOT / "inputs" / "semantic-input-all.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "rewrite-all-manifest.json").write_text(json.dumps({
        "reused_development_rewrites": len(existing),
        "new_holdout_rewrites": len(generated),
        "single_failures": sum(bool(row["rewrite_errors"].get("single")) for row in rows),
        "multi_failures": sum(bool(row["rewrite_errors"].get("multi")) for row in rows),
        "model": "qwen3-1.7B",
        "single_prompt": SINGLE_PROMPT,
        "multi_prompt": MULTI_PROMPT,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
