import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from stage3_summarize import correct, covered, describe
from m4_run import DATA, PROMPTS, ROOT, RAW, SOURCE_RUN, payload_for, read

REPORT = ROOT / "reports"
KINDS = ("precise", "fuzzy", "similar")
AIMS = {"Q003", "Q008", "Q076", "Q087"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


plan = load(RAW / "plan.json")
done = load(RAW / "complete.json")
assert done["groups"] == 4 and done["formal_requests"] == 400
active = {p["question_id"]: p for p in read(PROMPTS)}
qsource = {r["question_id"]: r for r in read(DATA)}
for r in read(SOURCE_RUN):
    _, _, suffix = active[r["question_id"]]["messages"][0]["content"].partition("\n")
    assert suffix.strip() == r["request_body"]["inputs"]["retrieved_context"].strip()

groups, paired, audit_rows = {}, {}, []
for seed, c, arms in plan["schedule"]:
    per_config, prior_order = {}, None
    for arm in arms:
        label = f"{arm}-c{c}"
        f = RAW / label
        r = read(f / "requests.jsonl")
        man = load(f / "manifest.json")
        assert len(r) == len({q["question_id"] for q in r}) == 100
        assert man["requests"] == 100 and man["peak"] == c and man["seed"] == seed
        assert {q["question_id"] for q in r} == set(active)
        assert prior_order is None or prior_order == man["order"]
        prior_order = man["order"]
        assert Counter(q["question_type"] for q in r) == {"precise": 45, "fuzzy": 45, "similar": 10}
        for q in r:
            _, ctx_hash = payload_for(active[q["question_id"]], arm)
            assert ctx_hash == q["document_suffix_sha256"]
        successes = [q for q in r if q["success"]]
        elapsed = max(q["end_monotonic"] for q in r)-min(q["start_monotonic"] for q in r)
        stats = {k: describe([q for q in r if q["question_type"] == k]) for k in KINDS}
        stats["all"] = describe(r)
        stats["split"] = {s: describe([q for q in r if q["split"] == s]) for s in ("dev", "test")}
        stats.update(
            accuracy=sum(correct(q) for q in r),
            wrong_with_evidence=sum(covered(q) and not correct(q) for q in r),
            wrong_with_evidence_ids=sorted(q["question_id"] for q in r if covered(q) and not correct(q)),
            no_answer_signals=sum(q["no_answer_signal"] for q in successes),
            avg_output_tokens=mean(q["metadata"]["usage"]["completion_tokens"] for q in successes),
            avg_input_tokens=mean(q["metadata"]["usage"]["prompt_tokens"] for q in successes),
            length_capped=sum(q["finish_reason"] == "length" for q in successes),
            output_tps=man["output_tokens"]/elapsed,
            rps=len(successes)/elapsed,
            within_20s=sum(q["complete_ms"] <= 20000 for q in successes),
        )
        groups[label] = stats
        per_config[arm] = {q["question_id"]: q for q in r}
    a,b = per_config["original"], per_config["evidence"]
    assert all(a[k]["document_suffix_sha256"] == b[k]["document_suffix_sha256"] for k in a)
    gains = sorted(q for q in a if correct(b[q]) and not correct(a[q]))
    losses = sorted(q for q in a if correct(a[q]) and not correct(b[q]))
    for q in sorted(AIMS | set(gains) | set(losses)):
        question = qsource[q]
        audit_rows.append({"concurrency": c, "question_id": q, "split": question["split"],
                           "question_type": question["question_type"], "question": question["question"],
                           "reference": question["reference_answer"],
                           "original_correct": correct(a[q]), "evidence_correct": correct(b[q]),
                           "original_answer": a[q]["answer"], "evidence_answer": b[q]["answer"]})
    paired[c] = {"gains": gains, "losses": losses,
                 "gained_with_evidence": [q for q in gains if covered(b[q])],
                 "lost_with_evidence": [q for q in losses if covered(a[q])],
                 "target_fix": sorted(q for q in AIMS if q in gains),
                 "quality_change_by_type": {k:groups[f"evidence-c{c}"][k]["correct"]-groups[f"original-c{c}"][k]["correct"]
                                           for k in KINDS}}
stable_gain = set(paired[10]["gains"]) & set(paired[20]["gains"])
promotion = bool(stable_gain) and all(min(v["quality_change_by_type"].values()) >= 0 for v in paired.values())
aggregate = {"formal_requests": 400, "groups": groups, "paired": paired, "promotion": promotion,
             "reproducible_gains": sorted(stable_gain), "frozen_prompt_context_match": len(active)}
(REPORT / "M4-分组与配对.json").write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")
with (REPORT / "M4-关键题逐条复核.jsonl").open("w", encoding="utf-8") as out:
    for row in audit_rows:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")

report = [
    "# M4 生成策略专项验证", "",
    "M3 的 FP16 复核在 100 道题中有 4 道在完整证据进入上下文后依然答错。"
    "错误涉及遗漏准确标识、混淆相邻严重级别以及证据措辞不同导致弃答。"
    "本轮只替换系统消息开头的作答指令，引导先匹配适用条件、保留数值或标识并简短引用证据。"
    "模型使用 FP16、Eager、temperature=0 和原 256 Token 上限。冻结的用户消息和证据文本逐题核验。", "",
    "复用 100 道题的实际 Dify 消息，直连模型，10／20 并发各做原提示词与候选对照。"
    "同并发使用相同题序，两档交替组序。每组两条暖机在测量窗口外。", "",
    "| 并发 | 提示词 | 精确 | 模糊 | 改写 | 总答对 | 有证据仍错 | 平均输出 Token | 输出触顶 |",
    "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
for c in (10,20):
    for arm,name in (("original","原提示词"),("evidence","候选")):
        g = groups[f"{arm}-c{c}"]
        counts = " | ".join(f"{g[k]['correct']}/{g[k]['n']}" for k in KINDS)
        report.append(f"| {c} | {name} | {counts} | {g['accuracy']}/100 | {g['wrong_with_evidence']} | "
                      f"{g['avg_output_tokens']:.2f} | {g['length_capped']} |")
report += ["", "20 道原留出题的统计也随结果归档。它们属于已回放过的固定题集，本轮不作为全新独立验证集。", "",
           "## 逐题结果", ""]
for c, g in paired.items():
    report.append(f"- {c} 并发修复 {', '.join(g['gains']) or '无'}，回归 {', '.join(g['losses']) or '无'}。")
report += ["", "候选通过本轮质量筛选。" if promotion else "候选未达到按题型逐档质量保护条件，后续继续沿用原提示词。",
           "性能记录对应短距离直连和自然生成，部署端到端指标留到真实链路验收。", ""]
(REPORT / "M4-生成策略对照.md").write_text("\n".join(report), encoding="utf-8")
print(json.dumps({"total":400, "groups":{
    k:{field:v[field] for field in ("accuracy","wrong_with_evidence","wrong_with_evidence_ids","avg_output_tokens",
                                    "avg_input_tokens","length_capped","split","no_answer_signals")}
    for k,v in groups.items()}, "paired":paired, "promotion": promotion}, ensure_ascii=False, indent=2))
