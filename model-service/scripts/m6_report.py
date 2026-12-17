import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from stage3_summarize import correct, covered, quantile, rows


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/M6"
REPORTS = ROOT / "reports"
KINDS = ("precise", "fuzzy", "similar")
LABELS = {"mb0": "MB0 FP16 Eager", "int8": "GPTQ INT8 Marlin Eager", "graph": "FP16 CUDA Graph"}
LOADS = ("10", "20")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_group(path, expected, order, load, stats, conversation_ids, context_sets, *, expected_worker=6):
    data = rows(path / "full/requests.jsonl")
    manifest = read(path / "full/manifest.json")
    assert len(data) == manifest["planned"] == len(expected)
    assert {r["question_id"] for r in data} == expected.keys()
    assert all(expected[r["question_id"]] == r["question_type"] for r in data)
    assert manifest["question_order"] == order == stats["order"]
    assert manifest["actual_peak"] == manifest["requested_concurrency"] == int(load)
    assert manifest["worker_concurrency"] == [expected_worker]
    good = [r for r in data if r["success"]]
    assert len(good) == stats["success"] == manifest["success"] == manifest["distinct_conversations"]
    assert stats["counts"] == {k: sum(correct(r) for r in data if r["question_type"] == k) for k in KINDS}
    if len(good) == len(data):
        assert stats["engine"]["attributable"]
    for row in good:
        assert row["request_did_not_include_conversation_id"] and row["eof_ms"] is not None
        cid = row["conversation_id"]
        assert cid and cid not in conversation_ids
        conversation_ids.add(cid)
        trace = row["trace"]
        assert trace["rewrite_calls"] == trace["rerank_calls"] == 0 and trace["vector_calls"] == 1
        assert len(row["ordered_segments"]) <= 8
        sent = row["request_body"]["inputs"]["retrieved_context"]
        assert hashlib.sha256(sent.encode()).hexdigest() == trace["context_sha256"]
        context_sets[row["question_id"]].add(trace["context_sha256"])
    return {r["question_id"]: r for r in data}


def summary(records, measurements, group_paths):
    by_type = {k: [r for group in records for r in group.values() if r["question_type"] == k] for k in KINDS}
    all_rows = [r for group in records for r in group.values()]
    good = [r for r in all_rows if r["success"]]
    def latency(group, q):
        return quantile([r["complete_ms"] for r in group if r["success"]], q)

    def round_median(field):
        values = [m[field] for m in measurements if m[field] is not None]
        return median(values) if values else None

    def engine_median(field):
        values = [m["engine"][field]["mean_ms"] for m in measurements if m["engine"][field]["mean_ms"] is not None]
        return median(values) if values else None

    free_memory = [float(r["free_mib"]) for path in group_paths for r in rows(path / "resources.jsonl")
                   if r.get("free_mib", "").isdigit()]
    tpot = [(r["last_text_ms"] - r["first_text_ms"]) / (r["metadata"]["usage"]["completion_tokens"] - 1)
            for r in good if r["first_text_ms"] is not None and r["last_text_ms"] is not None
            and r["metadata"]["usage"]["completion_tokens"] > 1]
    return {
        "runs": len(measurements), "requests": len(all_rows), "success": len(good),
        "quality_by_type": {k: [sum(correct(r) for r in group), len(group)] for k, group in by_type.items()},
        "evidence_by_type": {k: [sum(covered(r) for r in group), len(group)] for k, group in by_type.items()},
        "precise_p50_s": quantile([r["complete_ms"] for r in by_type["precise"] if r["success"]], .5),
        "precise_p95_s": round_median("precision_p95"),
        "overall_p95_s": round_median("full_p95"),
        "overall_p99_s": median(latency(group.values(), .99) for group in records),
        "fuzzy_p95_s": median(latency([r for r in group.values() if r["question_type"] == "fuzzy"], .95)
                              for group in records),
        "client_ttft_p95_s": round_median("ttft_p95"),
        "client_ttft_mean_ms": mean(r["first_text_ms"] for r in good if r["first_text_ms"] is not None),
        "client_tpot_mean_ms": mean(tpot) if tpot else None,
        "engine_ttft_ms": engine_median("ttft"), "engine_itl_ms": engine_median("itl"),
        "engine_queue_ms": engine_median("queue"), "engine_prefill_ms": engine_median("prefill"),
        "engine_decode_ms": engine_median("decode"),
        "avg_request_latency_s": mean(r["complete_ms"] for r in good) / 1000,
        "avg_input_tokens": mean(r["metadata"]["usage"]["prompt_tokens"] for r in good),
        "avg_output_tokens": mean(r["metadata"]["usage"]["completion_tokens"] for r in good),
        "duration_s": round_median("time_s"),
        "input_tps": median(m["inputs"] / m["time_s"] for m in measurements),
        "total_tps": median((m["inputs"] + m["outputs"]) / m["time_s"] for m in measurements),
        "output_tps": round_median("output_tps"), "rps": round_median("rps"),
        "qat_rps": round_median("qats"), "slo_passes": sum(m["slo"] for m in measurements),
        "gpu_peak_mib": max(m["gpu_peak_mib"] for m in measurements if m["gpu_peak_mib"] is not None),
        "min_device_free_mib": min(free_memory) if free_memory else None,
    }


def ratio(pair):
    return f"{pair[0]}/{pair[1]}"


def main():
    state = read(RAW / "complete.json")
    scheduled = read(RAW / "plan.json")["schedule"]
    seeds = [str(row[0]) for row in scheduled]
    assert state["temporary_keys_removed"]
    cleanup = (ROOT / "raw/m6-cleanup-status.log").read_text()
    assert "enterprise-rag-m6-temp" not in cleanup and "enterprise-semantic-gateway" not in cleanup
    expected = {q["question_id"]: q["question_type"] for q in rows(ROOT / "input/questions-100.jsonl")}
    held = {q["question_id"]: q["question_type"] for q in rows(ROOT / "input/阶段六-独立验证题.jsonl")}
    assert Counter(expected.values()) == {"precise": 45, "fuzzy": 45, "similar": 10}
    assert Counter(held.values()) == {"precise": 12, "fuzzy": 12, "similar": 4}
    assert not (expected.keys() & held.keys())
    contexts = defaultdict(set)
    conversation_ids = set()
    pooled, request_sets = {}, {}
    for arm, groups in state["main"].items():
        pooled[arm], request_sets[arm] = {}, {}
        for load in LOADS:
            measures = [groups[load][seed] for seed in seeds]
            paths = [RAW / "main" / f"{arm}-seed{seed}-c{load}" for seed in seeds]
            raw = [audit_group(path, expected,
                               state["main"]["mb0"]["10"][seed]["order"], load, m, conversation_ids, contexts)
                   for seed, m, path in zip(seeds, measures, paths, strict=True)]
            pooled[arm][load] = summary(raw, measures, paths)
            request_sets[arm][load] = raw

    independent, holdout_requests = {}, {}
    for arm, groups in state["independent"].items():
        independent[arm], holdout_requests[arm] = {}, {}
        for load in LOADS:
            path = RAW / "independent" / f"{arm}-c{load}"
            raw = audit_group(path, held,
                              state["independent"]["mb0"]["10"]["order"], load, groups[load],
                              conversation_ids, contexts)
            independent[arm][load] = summary([raw], [groups[load]], [path])
            holdout_requests[arm][load] = raw

    context_changes = {q: len(digests) for q, digests in contexts.items() if len(digests) > 1}

    def question_changes(base, candidate):
        return {"improved": sorted(q for q in base if not correct(base[q]) and correct(candidate[q])),
                "regressed": sorted(q for q in base if correct(base[q]) and not correct(candidate[q]))}

    flips = {arm: {load: [question_changes(base, candidate) for base, candidate in
                          zip(request_sets["mb0"][load], request_sets[arm][load], strict=True)] for load in LOADS}
             for arm in request_sets if arm != "mb0"}
    checked = state["selected_for_independent"]
    holdout_flips = ({load: question_changes(holdout_requests["mb0"][load], holdout_requests[checked][load])
                      for load in LOADS} if checked != "mb0" else {})
    q047_flags = {arm: {load: sum(correct(group["Q047"]) and "daily" in
                                 group["Q047"]["answer"].split(". ")[0].lower()
                                 for group in runs) for load, runs in loads.items()}
                  for arm, loads in request_sets.items()}
    q047_complete = all(n == len(seeds) for loads in q047_flags.values() for n in loads.values())
    main_total = sum(group["requests"] for arm in pooled.values() for group in arm.values())
    independent_total = sum(group["requests"] for arm in independent.values() for group in arm.values())
    assert main_total == 1800
    round_metrics = {arm: {load: {seed: {key: val for key, val in group.items() if key != "order"}
                                  for seed, group in by_seed.items()}
                           for load, by_seed in loads.items()} for arm, loads in state["main"].items()}
    h01f_notes = {arm: {load: ("30-minute" in group["H01F"]["answer"] and
                              "exact duration is not explicitly stated" in group["H01F"]["answer"].lower())
                        for load, group in loads.items()} for arm, loads in holdout_requests.items()}
    result = {"main": pooled, "rounds": round_metrics, "paired": state["comparisons"], "independent": independent,
              "main_answer_flips_by_seed": flips, "independent_answer_flips": holdout_flips,
              "selected_for_independent": checked, "final_choice": state["final_choice"],
              "main_requests": main_total, "independent_requests": independent_total,
              "unique_successful_conversations": len(conversation_ids), "varying_contexts": context_changes,
              "q047_daily_graded_correct_by_load": q047_flags,
              "h01f_has_answer_and_contradiction": h01f_notes,
              "run_ended_at_utc": state["ended_at"]}
    (REPORTS / "M6-最终统计.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    picked = state["final_choice"]
    outcome = LABELS[picked]
    frozen = read(REPORTS / "M6-候选配置冻结.json")
    configuration = dict(zip(LABELS, [frozen["baseline"], *frozen["candidates"]], strict=True))[picked]
    deployment = {"selected": picked, "model": "Qwen3-1.7B", "engine": configuration,
                  "shared": frozen["shared"], "validation": frozen["validation"],
                  "metrics": "M6-最终统计.json", "applied_to_deployment": False}
    (REPORTS / "M6-最终配置.json").write_text(json.dumps(deployment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# M6 全链路验证与选型", "",
        f"推荐模型配置为 **{outcome}**。主验证共 {main_total} 次请求，独立复核共 {independent_total} 次请求。",
        "",
        "## 配置与测试条件", "",
        "| 配置 | 权重与执行模式 | max_num_seqs | max_num_batched_tokens |",
        "|---|---|---:|---:|",
        "| MB0 | FP16 Eager | 8 | 1024 |",
        "| INT8 | GPTQ INT8 Marlin Eager | 12 | 2048 |",
        "| Graph | FP16 CUDA Graph | 8 | 2048 |", "",
        "三组均使用 Qwen3-1.7B、vLLM、4096 上下文、显存目标 0.65、Chunked Prefill 开启、Prefix Cache 关闭。生成温度 0，输出上限 256 Token。RAG 使用 320/32 语义索引、单查询、关闭重排、最终 K=8。Dify Worker 固定为 6。",
        "",
        "主验证在 10 和 20 并发分别执行三轮。每轮提交全部 100 题，同轮各组题序一致，每题使用全新会话。各轮交错安排配置顺序。每组正式测量前预热三题。",
        "",
        "## 完整 100 题主验证", "",
        "答对数和成功数为三轮合计，分母中的题目在各轮重复。P95、P99 和吞吐为每轮统计量的中位数，显存使用量采用三轮采样峰值的最大值，剩余显存采用设备采样最小值，两者均包含同机其他进程的影响。延迟根据成功请求计算，失败单独计数。",
        "",
        "| 并发 | 配置 | 精确答对 | 模糊答对 | 相似答对 | 成功 | 精确 P95（s） | 全部 P95 / P99（s） | 输出（tok/s） | 成功请求（req/s） | 显存峰值 / 最少剩余（MiB） | SLO 通过轮数 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for load in LOADS:
        for arm in LABELS:
            g = pooled[arm][load]
            q = g["quality_by_type"]
            lines.append(f"| {load} | {LABELS[arm]} | {ratio(q['precise'])} | {ratio(q['fuzzy'])} | {ratio(q['similar'])} "
                         f"| {g['success']}/{g['requests']} | {g['precise_p95_s']:.2f} "
                         f"| {g['overall_p95_s']:.2f} / {g['overall_p99_s']:.2f} | {g['output_tps']:.1f} "
                         f"| {g['rps']:.2f} | {g['gpu_peak_mib']:.0f} / {g['min_device_free_mib']:.0f} | {g['slo_passes']}/{g['runs']} |")
    lines += ["", "## 与 MB0 的配对比较", "",
              "按同轮同并发计算相对变化，再取三轮中位数。正数表示延迟降低或输出吞吐增加。",
              "",
              "| 并发 | 配置 | 精确 P95 降幅 | 输出吞吐增幅 | 精确 / 模糊 / 相似净答对变化 | 候选整体晋级 |",
              "|---:|---|---:|---:|---:|---|"]
    for load in LOADS:
        for arm, pair in state["comparisons"].items():
            g = pair["by_load"][load]
            q = " / ".join(f"{g['quality_change'][kind]:+d}" for kind in KINDS)
            lines.append(f"| {load} | {LABELS[arm]} | {g['exact_p95_reduction_pct']:+.1f}% "
                         f"| {g['output_gain_pct']:+.1f}% | {q} | {'通过' if pair['eligible'] else '未通过'} |")
    lines += ["", "晋级要求每组成功率至少 95% 且端到端 P95 不超过 20 s。各并发下三类答对总数均须达到 MB0。每项性能的配对中位数回退至多 5%，至少一项提升 5%。两组均晋级时，优先选择两个并发中较慢一档精确 P95 更低的配置。",
              "", "## 独立 28 题复核", "",
              f"进入复核的配置为 {LABELS[checked]}。每档并发各用同一套 28 题测量一次。候选须在两个并发下都通过 SLO，精确题和全部题的答对数须分别达到 MB0。",
              "", "| 并发 | 配置 | 精确答对 | 模糊答对 | 相似答对 | 全部答对 | 成功 | 精确 P95（s） | 输出（tok/s） | SLO |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for load in LOADS:
        for arm, by_load in independent.items():
            g = by_load[load]
            q = g["quality_by_type"]
            count = sum(p[0] for p in q.values())
            lines.append(f"| {load} | {LABELS[arm]} | {ratio(q['precise'])} | {ratio(q['fuzzy'])} | {ratio(q['similar'])} "
                         f"| {count}/{g['requests']} | {g['success']}/{g['requests']} | {g['precise_p95_s']:.2f} "
                         f"| {g['output_tps']:.1f} | {'通过' if g['slo_passes'] else '未通过'} |")
    lines += ["", "## 核验与结论边界", "",
              f"- 核验了 {len(conversation_ids)} 个成功请求的独立会话、实际并发峰值和 Worker。"
              f"{len(context_changes)} 道题在不同轮次或配置下的实际检索上下文指纹发生变化。",
              "- 独立题集在模型候选筛选中留出，曾用于此前的知识库验证。独立题每档只有 12 道精确题，P95 用于描述观察值。",
              "- 答对数采用实验既有的自动判分规则。主验证三轮用于衡量重复运行表现，题目样本仍为 100 道。",
              "- 首轮 CUDA Graph 因工具链下载失败中断，改用 HTTPS 后恢复。中断前已完成四个 Eager 组，其余组从原运行顺序继续。",
              "- 本阶段固定 Worker、连接池、队列和超时重试策略，全链路差异对应这里比较的模型配置。",
              "- 逐轮统计、逐题得退分、证据覆盖、TTFT、TPOT、ITL 和 Token 吞吐见同目录的 M6-最终统计.json。逐请求记录在 raw/M6。",
              ""]
    if q047_complete:
        lines.insert(-1, "- 已复核 Q047 的 18 条回答。各组均答 Daily，题集参考答案为 Hourly。现有评分将表名中的 hourly 记作答案命中。统一纠正后，各配置每档的模糊题答对数均少 3 次，候选与基线的差额保持为零。表中保留冻结评分口径。")
    if all(flag for loads in h01f_notes.values() for flag in loads.values()):
        lines.insert(-1, "- 独立题 H01F 的两组回答都给出正确时长 30 分钟，同时声称原文没有明确时长。自动评分命中数字。若以自相矛盾扣分，两组各档均由 16/28 降至 15/28，选型结果相同。")
    (REPORTS / "M6-最终验证与选型.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"main_requests": main_total, "independent_requests": independent_total,
                      "final_choice": state["final_choice"], "varying_contexts": context_changes}, ensure_ascii=False))


if __name__ == "__main__":
    main()
