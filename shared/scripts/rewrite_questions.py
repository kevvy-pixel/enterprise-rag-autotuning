import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3-1.7B"
SINGLE_PROMPT = "Rewrite the user's enterprise knowledge-base question as one self-contained search query. Preserve exact identifiers, product names, numeric thresholds and meaning. Do not answer. Output only the rewritten query."
MULTI_PROMPT = "Generate up to 3 distinct search queries for the same enterprise fact, including the original question as the first item. Preserve exact identifiers, product names, numeric thresholds and meaning. Return only a JSON array of strings, with at most 3 items and no explanations."


def main():
    output_dir = ROOT / "results" / "semantic"
    output_dir.mkdir(parents=True, exist_ok=True)
    questions = [json.loads(line) for line in (ROOT / "inputs" / "questions" / "questions-dev.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    session = requests.Session()
    session.trust_env = False
    records = []
    for index, question in enumerate(questions, 1):
        record = dict(question)
        for mode, prompt in (("single", SINGLE_PROMPT), ("multi", MULTI_PROMPT)):
            started = time.perf_counter()
            error = None
            content = ""
            try:
                response = session.post("http://127.0.0.1:8000/v1/chat/completions", json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": question["question"]},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "stream": False,
                }, timeout=(10, 120))
                response.raise_for_status()
                payload = response.json()
                content = payload["choices"][0]["message"]["content"].strip()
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
        records.append(record)
        with (output_dir / "rewrites.jsonl").open("w", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Rewrite {index}/{len(questions)} {question['question_id']}", flush=True)
    semantic_input = {
        "dataset_id": "__DIFY_DATASET_320_ID__",
        "final_k": 8,
        "search_method": "semantic_search",
        "config_id": "c320-k8-semantic",
        "questions": records,
    }
    (ROOT / "inputs" / "semantic-input.json").write_text(json.dumps(semantic_input, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "rewrite-manifest.json").write_text(json.dumps({
        "model": MODEL,
        "single_prompt": SINGLE_PROMPT,
        "multi_prompt": MULTI_PROMPT,
        "temperature": 0.0,
        "max_tokens": 128,
        "single_failures": sum(bool(row["rewrite_errors"].get("single")) for row in records),
        "multi_failures": sum(bool(row["rewrite_errors"].get("multi")) for row in records),
        "max_queries": 3,
        "merge": "RRF k=60, segment_id deduplication, best vector score and segment_id tie break",
        "final_rerank_candidates": 12,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"questions": len(records), "single_failures": sum(bool(row["rewrite_errors"].get("single")) for row in records), "multi_failures": sum(bool(row["rewrite_errors"].get("multi")) for row in records)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
