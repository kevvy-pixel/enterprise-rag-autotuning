import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier, Lock

import requests

from m1_run import CONTAINER, MODEL, PROMPTS, ROOT, URL, counters, gpu_watch, metric_snapshot, write
from stage3_run import score_record

RAW = ROOT / "raw/M4"
DATA = ROOT / "input/questions-100.jsonl"
SOURCE_RUN = ROOT / "raw/M3-FP16-confirm/fp16-c20/full/requests.jsonl"
PREVIOUS = (
    "Answer using only the retrieved enterprise documents. Include the relevant evidence. "
    "When there is insufficient evidence, say that the information was not found."
)
REPLACEMENT = (
    "Answer using only the retrieved enterprise documents below. Find the evidence that matches the entity, "
    "scope, tier, severity, or triggering condition in the question, including equivalent wording. "
    "If adjacent passages describe different cases, use the passage that matches the requested case. "
    "Give the requested answer first and preserve exact identifiers, thresholds, units, and durations. "
    "Then state the supporting evidence briefly. If the documents do not support the answer after checking for "
    "equivalent wording, say that the information was not found."
)
SCHEDULE = ((4060, 10, ("original", "evidence")), (4061, 20, ("evidence", "original")))


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def not_found(text):
    # Descriptive refusal signal, independent of the frozen answer score.
    t = text.casefold()
    return any(phrase in t for phrase in ("information was not found", "information is not found",
                                          "cannot be determined from", "not explicitly mentioned"))


def payload_for(row, arm):
    messages = [m.copy() for m in row["messages"]]
    system = messages[0]
    first, sep, suffix = system["content"].partition("\n")
    if system["role"] != "system" or first != PREVIOUS or not sep or not suffix:
        raise ValueError(f"Unexpected original system template for {row['question_id']}")
    if arm == "evidence":
        system["content"] = REPLACEMENT + sep + suffix
    return messages, hashlib.sha256(suffix.encode()).hexdigest()


def ask(item, arm, gate=None, in_flight=None):
    prompt, question, segments = item
    messages, context_hash = payload_for(prompt, arm)
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": 256,
            "stream": True, "stream_options": {"include_usage": True}}
    if gate:
        gate.wait(timeout=35)
    if in_flight is not None:
        with in_flight["lock"]:
            in_flight["now"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
    start = time.perf_counter()
    request_id = uuid.uuid4().hex
    first = last = finish = usage = error = None
    eof = False
    parts = []
    try:
        with requests.post(URL + "/v1/chat/completions", json=body, stream=True, timeout=(6, 60)) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=128):
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    eof = True
                    continue
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if content:
                        last = time.perf_counter()
                        if first is None:
                            first = last
                        parts.append(content)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
    except (requests.RequestException, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        end = time.perf_counter()
        if in_flight is not None:
            with in_flight["lock"]:
                in_flight["now"] -= 1
    success = not error and eof and bool(usage) and bool(finish) and first is not None
    answer = "".join(parts)
    r = dict(request_id=request_id, config_id=arm, phase="m4_prompt_screen", question_id=question["question_id"],
             question_type=question["question_type"], split=question["split"], success=success, sent=True,
             answer=answer, ordered_segments=segments, complete_ms=(end-start)*1000,
             first_text_ms=(first-start)*1000 if first is not None else None,
             last_text_ms=(last-start)*1000 if last is not None else None, start_monotonic=start, end_monotonic=end,
             prompt_sha256=digest(messages), document_suffix_sha256=context_hash, finish_reason=finish,
             metadata={"usage": usage}, no_answer_signal=not_found(answer), failure_reason=error)
    r["score"] = score_record(r, question)
    if arm == "original" and success and usage["prompt_tokens"] != prompt["actual_input_tokens"]:
        raise RuntimeError(f"Original token count changed for {question['question_id']}")
    return r


def group(load, seed, arm, items):
    label = f"{arm}-c{load}"
    folder = RAW / label
    folder.mkdir()
    order = items[:]
    random.Random(seed).shuffle(order)
    warm = [ask(x, arm) for x in order[:2]]
    if not all(r["success"] for r in warm):
        raise RuntimeError(f"Warmup failed for {label}")
    write(folder / "warmup.json", warm)
    before = counters(metric_snapshot(folder / "engine-before.prom"))
    gate = Barrier(load)
    active = {"lock": Lock(), "now": 0, "peak": 0}
    rows = []
    print(f"Starting M4 {label}", flush=True)
    with (folder / "requests.jsonl").open("x", encoding="utf-8") as stream:
        with gpu_watch(folder / "resources.jsonl"):
            with concurrent.futures.ThreadPoolExecutor(max_workers=load) as ex:
                futures = [ex.submit(ask, q, arm, gate if n < load else None, active) for n,q in enumerate(order)]
                for future in concurrent.futures.as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if len(rows) % 25 == 0:
                        print(f"{label}: {len(rows)}/100, success={sum(x['success'] for x in rows)}", flush=True)
    after = counters(metric_snapshot(folder / "engine-after.prom"))

    def delta(k):
        m = "vllm:" + k
        return after[m] - before[m]

    successes = [r for r in rows if r["success"]]
    p, n = (sum(r["metadata"]["usage"][k] for r in successes) for k in ("prompt_tokens", "completion_tokens"))
    if len(rows) != 100 or active["peak"] != load or (len(successes) == 100 and (
        delta("request_success_total") != 100 or delta("prompt_tokens_total") != p or
        delta("generation_tokens_total") != n)):
        raise RuntimeError(f"Integrity mismatch in {label}")
    write(folder / "manifest.json", dict(arm=arm, seed=seed, concurrency=load, peak=active["peak"], requests=len(rows),
                                         success=len(successes), input_tokens=p, output_tokens=n,
                                         order=[q[0]["question_id"] for q in order], ended_at=now()))


def main():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != "69195aab65c199bee75df96a0233f194ea030af98bbd12a5d887c3fa7f146975":
        raise RuntimeError("Unexpected question file fingerprint")
    prompts = read(PROMPTS)
    questions = {q["question_id"]: q for q in read(DATA)}
    src = {q["question_id"]: q["ordered_segments"] for q in read(SOURCE_RUN) if q["success"]}
    if len(prompts) != 100 or set(questions) != {p["question_id"] for p in prompts} or set(questions) != set(src):
        raise ValueError("Frozen prompts, sources and question IDs don't align")
    items = [(p, questions[p["question_id"]], src[p["question_id"]]) for p in prompts]
    for p, _, _ in items:
        a, ah = payload_for(p, "original")
        b, bh = payload_for(p, "evidence")
        if ah != bh or a[1:] != b[1:] or digest(a) != p["prompt_sha256"]:
            raise RuntimeError("Prompt outside system instruction changed")
    log = subprocess.check_output(["docker", "exec", CONTAINER, "cat", "/opt/rag-qwen/qwen-server.log"], text=True)
    cfg = next((x for x in log.splitlines() if "Initializing a V1 LLM engine" in x), "")
    if not all(key in cfg for key in ("dtype=torch.float16", "enforce_eager=True", "quantization=None",
                                      "enable_prefix_caching=False", "chunked_prefill_enabled=True")):
        raise RuntimeError("FP16 baseline is not active")
    RAW.mkdir(exist_ok=False)
    (RAW/"engine-startup.log").write_text(log, encoding="utf-8")
    write(RAW / "plan.json", {"prompt_file_sha256": hashlib.sha256(PROMPTS.read_bytes()).hexdigest(),
                              "source_run": str(SOURCE_RUN), "schedule": SCHEDULE, "original": PREVIOUS,
                              "replacement": REPLACEMENT, "temperature": 0, "max_output": 256,
                              "metrics": "paired accuracy by type, evidence-backed errors, natural output length",
                              "promotion": "non-decreasing accuracy in every type for each paired load, "
                                           "at least one reproducible improvement, validate later in Dify"})
    for seed,c,arms in SCHEDULE:
        for arm in arms:
            group(c, seed, arm, items)
    write(RAW/"complete.json", {"groups": 4, "formal_requests": 400, "ended_at": now()})


if __name__ == "__main__":
    main()
