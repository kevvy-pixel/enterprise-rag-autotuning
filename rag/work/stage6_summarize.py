import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from stage3_summarize import correct, covered, describe
from stage6 import FACTS, OUT, ROOT, SCHEDULE, rows

TYPES = ("precise", "fuzzy", "similar")
run = ROOT / sys.argv[1]
meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
done = json.loads((run / "complete.json").read_text(encoding="utf-8"))
assert done == {"groups": 8, "formal_requests": 224, "temporary_keys_removed": True}
assert hashlib.sha256(FACTS.read_bytes()).hexdigest() == meta["dataset_sha256"]
qs = {q["question_id"]: q for q in rows(FACTS)}
groups, runs, exported = {}, {}, []
unique_conversations = set()
for seed, c, arms in SCHEDULE:
    order = None
    for arm in arms:
        key = f"seed{seed}-c{c}-{arm}"
        m = json.loads((run / key / "manifest.json").read_text(encoding="utf-8"))
        result = rows(run / key / "requests.jsonl")
        assert len(result) == m["planned"] == 28
        assert {r["question_id"] for r in result} == set(qs)
        assert m["actual_peak"] == c and m["worker_concurrency"] == [6]
        assert order is None or m["question_order"] == order
        order = m["question_order"]
        for r in result:
            if r["success"]:
                assert r["conversation_id"] and r["conversation_id"] not in unique_conversations
                unique_conversations.add(r["conversation_id"])
                if arm == "uniform":
                    assert r["trace"]["rewrite_calls"] == 0 and r["trace"]["rerank_calls"] == 0
                    assert r["trace"]["vector_calls"] == 1
            exported.append((seed, c, arm, r["question_id"], r["question_type"], r["success"], correct(r),
                             covered(r), round(r["complete_ms"], 2), r.get("answer", "")))
        window = max(r["end_monotonic"] for r in result) - min(r["start_monotonic"] for r in result)
        metrics = {"all": describe(result), **{k: describe([r for r in result if r["question_type"] == k])
                                               for k in TYPES}}
        metrics["rps"] = metrics["all"]["success"] / window
        metrics["slo"] = metrics["all"]["success"] >= 27 and metrics["all"]["p95"] <= 20
        metrics["qat"] = sum(correct(r) and covered(r) and r["complete_ms"] <= 20000 for r in result) / window
        groups[key] = metrics
        runs[key] = {r["question_id"]: r for r in result}
summary, changes = {}, {}
for c in (10, 20):
    summary[c] = {}
    for arm in ("B1", "uniform"):
        items = [groups[f"seed{s}-c{c}-{arm}"] for s in (4060, 4061)]
        summary[c][arm] = {k: {field: sum(r[k][field] for r in items) for field in
                               ("n", "success", "correct", "full_evidence")} for k in ("all", *TYPES)}
        summary[c][arm].update(exact_p95=median(r["precise"]["p95"] for r in items),
                              overall_p95=median(r["all"]["p95"] for r in items), all_slo=all(r["slo"] for r in items))
    for s in (4060, 4061):
        a, b = (runs[f"seed{s}-c{c}-{arm}"] for arm in ("B1", "uniform"))
        changes[f"seed{s}-c{c}"] = [
            {"question": q, "type": qs[q]["question_type"], "B1_correct": correct(a[q]), "uniform_correct": correct(b[q]),
             "B1_answer": a[q].get("answer"), "uniform_answer": b[q].get("answer")}
            for q in qs if correct(a[q]) != correct(b[q])]
with (OUT / "阶段六-独立验证逐请求.csv").open("w", newline="", encoding="utf-8-sig") as sink:
    writer = csv.writer(sink)
    writer.writerow(("seed", "concurrency", "arm", "question_id", "type", "success", "correct", "covered", "latency_ms", "answer"))
    writer.writerows(exported)
(run / "summary.json").write_text(json.dumps({"groups": groups, "summary": summary, "changes": changes},
                                           ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
