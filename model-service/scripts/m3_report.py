import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from m0_summarize import engine_stats, resource_stats, rows
from stage3_summarize import correct, covered, describe

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/M3"
OUT = ROOT / "reports"
KINDS = ("precise", "fuzzy", "similar")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


complete = read(RAW / "complete.json")
assert complete["temporary_keys_removed"]
results, source, prep = {}, {}, {}
scores = {}
for arm in ("fp16", "bf16", "int8"):
    source[arm] = read(RAW / "startup" / f"{arm}.json")

root_confirm = ROOT / "raw/M3-FP16-confirm"
work = [(label, RAW / label) for label in complete["groups"]]
if (root_confirm / "complete.json").is_file():
    confirm = read(root_confirm / "complete.json")
    source["fp16_confirm"] = read(root_confirm / "startup/fp16.json")
    work.extend((label.replace("fp16-", "fp16_confirm-"), root_confirm / label) for label in confirm["groups"])
formal_requests = 100 * len(work)
for label, block in work:
    a, c = label.split("-c")
    r = rows(block / "full/requests.jsonl")
    man = read(block / "full/manifest.json")
    assert len(r) == len({x["question_id"] for x in r}) == 100
    assert man["actual_peak"] == int(c) and man["worker_concurrency"] == [6]
    assert man["question_order"] == prep.setdefault("question_order", man["question_order"])
    assert Counter(x["question_type"] for x in r) == {"precise": 45, "fuzzy": 45, "similar": 10}
    good = [x for x in r if x["success"]]
    assert len(good) == len({x["conversation_id"] for x in good}) and all(
        x["trace"]["rewrite_calls"] == x["trace"]["rerank_calls"] == 0 and x["trace"]["vector_calls"] == 1 for x in good)
    before, after = block/"engine-before.prom", block/"engine-after.prom"
    g = {k: describe([x for x in r if x["question_type"] == k]) for k in KINDS}
    g["all"] = describe(r)
    elapsed = max(x["end_monotonic"] for x in r) - min(x["start_monotonic"] for x in r)
    eng = engine_stats(block, good)
    g["engine"] = eng
    g["output_tps"] = eng["completion_tokens"]/elapsed
    g["rps"] = len(good)/elapsed
    g["output_tokens_mean"] = eng["completion_tokens"]/len(good)
    g["qualified"] = sum(correct(x) and covered(x) and x["complete_ms"] <= 20000 for x in r)
    g["QAT"] = g["qualified"]/elapsed
    g["resources"] = resource_stats(block)
    g["slo"] = len(good) >= 95 and g["all"]["p95"] <= 20
    scores[label] = {x["question_id"]: (x["question_type"], correct(x), covered(x), (x["trace"] or {}).get("context_sha256")) for x in r}
    results[label] = g

delta = {}
for a in ("bf16", "int8"):
    for c in (10,20):
        lhs, rhs = (f"fp16_confirm-c{c}" if f"fp16_confirm-c{c}" in results else f"fp16-c{c}"), f"{a}-c{c}"
        if rhs not in results:
            continue
        old, new = scores[lhs], scores[rhs]
        delta[rhs] = {k: {"gained": [q for q in old if old[q][0] == k and not old[q][1] and new[q][1]],
                          "lost": [q for q in old if old[q][0] == k and old[q][1] and not new[q][1]]}
                      for k in KINDS}
        delta[rhs]["matched_contexts"] = sum(old[q][3] == new[q][3] and old[q][3] is not None for q in old)

summary = {"formal_requests": formal_requests, "startup": source, "groups": results, "paired_quality": delta}
(OUT / "M3-分组与配对结果.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
lines = ["# M3 同模型精度与量化筛查", "",
         f"正式请求 {formal_requests} 次。每组 100 道冻结题、每题新会话，"
         "10／20 并发各一轮。同并发复用题序。模型侧固定 Eager、最大序列 8、批 Token 预算 1024、"
         "模型窗口 4096、显存目标 0.65、关闭 Prefix Cache、开启 Chunked Prefill。"
         "复用原 Tokenizer、生成配置和聊天模板，Worker 固定 6，RAG 参数保持不变。", "",
         "| 并发 | 精度 | 精确答对 | 模糊答对 | 改写答对 | 精确 P95（秒） | 整组 P95（秒） | 输出 Token/s | GPU 峰值（MiB） |",
         "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
for c in (10,20):
    for a in ("fp16","fp16_confirm","bf16","int8"):
        key = f"{a}-c{c}"
        if key not in results:
            continue
        g = results[key]
        counts = " | ".join(f"{g[k]['correct']}/{g[k]['n']}" for k in KINDS)
        lines.append(f"| {c} | {a.upper()} | {counts} | {g['precise']['p95']:.2f} | "
                     f"{g['all']['p95']:.2f} | {g['output_tps']:.1f} | {g['resources']['used_mib']['max']:.0f} |")
lines += ["", "GPU 峰值为设备采样值，包含同机其他进程和 vLLM 预留的 KV Cache。若同时列出 FP16_CONFIRM，选型性能以该轮无下载的 FP16 复核为参照。"
          "权重加载显存与启动时 KV 容量另见引擎日志。吞吐按全链路实测窗口计算。", ""]
for arm in ("bf16","int8"):
    if not source[arm]["available"]:
        lines.append(f"- {arm.upper()} 未产生正式数据。{source[arm].get('reason', '')}，见启动或下载日志。")
(OUT / "M3-精度与量化筛查.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
print(json.dumps({"total":formal_requests, "startup":source, "groups":{
    k: dict(exact=v["precise"]["correct"], fuzzy=v["fuzzy"]["correct"], similar=v["similar"]["correct"],
            exact_p95=round(v["precise"]["p95"],3), overall_p95=round(v["all"]["p95"],3),
            rps=round(v["rps"],3), output=round(v["output_tps"],2), slo=v["slo"],
            gpu=v["resources"]["used_mib"]["max"], tokens=round(v["output_tokens_mean"],2),
            attest=v["engine"]["attributable"]) for k,v in results.items()},
    "paired_quality":delta}, ensure_ascii=False, indent=2))
