import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from m6_report import audit_group, ratio, summary
from m0_summarize import change, samples
from s0_report import display, engine_load, failure_counts, stage_times
from stage3_run import DEV, dump, utc_now, worker_concurrency
from stage3_summarize import rows

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/S1"
REPORTS = ROOT / "reports"
LOADS = ("10", "20")
KINDS = ("precise", "fuzzy", "similar")


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def report():
    data = read(RAW / "complete.json")
    plan = read(RAW / "schedule.json")
    for _ in range(35):
        processes_live = subprocess.check_output(["docker", "top", "dify-worker-1", "-eo", "pid,args"], text=True, timeout=20)
        if "-P gevent -c 6 " in processes_live and worker_concurrency() == [6]:
            break
        time.sleep(2)
    else:
        raise RuntimeError("S1 cleanup did not restore Worker=6")
    restored = {"concurrency": [6], "pool": "gevent", "checked_at": utc_now()}
    dump(RAW / "evidence/restored-worker.json", restored)
    assert restored["concurrency"] == [6]
    assert data["temporary_keys_removed"]
    cleanup = (ROOT / "raw/s1-cleanup-status.log").read_text()
    assert "enterprise-rag-s1-temp" not in cleanup and "enterprise-semantic-gateway" not in cleanup
    expected = {q["question_id"]: q["question_type"] for q in rows(DEV)}
    state = read(RAW / "evidence/services-before.json")
    model_name = "enterprise-rag-s1-temp"
    processes = ("dify-api-1", "dify-nginx-1", model_name)
    seen, contexts = set(), defaultdict(set)
    order = None
    measured, diagnostics = {}, {}
    for arm, values in data["arms"].items():
        snapshot = read(RAW / "evidence" / f"w{arm}-services.json")
        assert all(snapshot[name]["container_id"] == state[name]["container_id"] for name in processes)
        measured[arm], diagnostics[arm] = {}, {}
        for load, stats in values["groups"].items():
            label = f"w{arm}-c{load}"
            path = RAW / "formal" / label
            if order is None:
                order = stats["order"]
            group = audit_group(path, expected, order, load, stats, seen, contexts, expected_worker=int(arm))
            invalid = {}
            cleaned_stats = stats | {"engine": {key: item.copy() if isinstance(item, dict) else item
                                                for key, item in stats["engine"].items()}}
            for key, item in cleaned_stats["engine"].items():
                if isinstance(item, dict) and item["mean_ms"] is not None and item["mean_ms"] < 0:
                    invalid[key] = item["mean_ms"]
                    item["mean_ms"] = None
            measured[arm][load] = summary([group], [cleaned_stats], [path])
            preemptions = change(
                samples((path / "engine-before.prom").read_text(encoding="utf-8")),
                samples((path / "engine-after.prom").read_text(encoding="utf-8")), "vllm:num_preemptions_total")
            diagnostics[arm][load] = {
                "vllm_preemptions": preemptions,
                "times_ms": stage_times(list(group.values())), "gauge": engine_load(
                    list(group.values()), RAW / "engine-live" / f"{label}.jsonl"),
                "failure_counts": failure_counts(group.values()), "invalid_engine_metrics": invalid,
            }

    baseline = measured.get("6", {})
    comparisons = {}
    for arm, groups in measured.items():
        if arm == "6":
            continue
        differences = {}
        for load in baseline.keys() & groups.keys():
            a, b = baseline[load], groups[load]
            differences[load] = {
                "precise_p95_reduction_pct": 100 * (1 - b["precise_p95_s"] / a["precise_p95_s"]),
                "rps_gain_pct": 100 * (b["rps"] / a["rps"] - 1),
                "qats_gain_pct": 100 * (b["qat_rps"] / a["qat_rps"] - 1) if a["qat_rps"] else None,
                "quality_change": {k: b["quality_by_type"][k][0] - a["quality_by_type"][k][0] for k in KINDS},
            }
        candidate = set(differences) == set(LOADS) and all(
            g["slo_passes"] == 1 and all(v >= 0 for v in differences[load]["quality_change"].values())
            and diagnostics[arm][load]["failure_counts"]["oom_reported_by_request"] == 0
            for load, g in groups.items())
        comparisons[arm] = {"comparison": differences, "quality_and_slo": candidate}
    have_coverage = set(baseline) == set(LOADS)
    rank = {arm: (max(g["precise_p95_s"] for g in groups.values()), min(g["qat_rps"] for g in groups.values()))
            for arm, groups in measured.items() if have_coverage and
            (arm == "6" or comparisons[arm]["quality_and_slo"])}
    shortlist = [arm for arm, v in rank.items() if arm != "6" and not any(
        label != arm and w[0] <= v[0] and w[1] >= v[1] and (w[0] < v[0] or w[1] > v[1])
        for label, w in rank.items())]
    shortlist.sort(key=lambda arm: (rank[arm][0], -rank[arm][1]))

    reported = sum(g["requests"] for groups in measured.values() for g in groups.values())
    failed = reported - len(seen)
    context_changes = [qid for qid, values in contexts.items() if len(values) > 1]
    assert reported == 80 * sum(len(v) for v in measured.values())
    result = {"formal_requests": reported, "successful": len(seen), "failed": failed, "metrics": measured,
              "rounds": data["arms"], "diagnostics": diagnostics, "comparisons_vs_worker6": comparisons,
              "shortlist_for_joint_search": shortlist[:2], "not_run": data["not_run"],
              "stop_reasons": data["stop_reasons"], "context_changes": context_changes,
              "worker_restored": restored, "closed_loop_concurrency": LOADS, "plan": plan}
    (REPORTS / "S1-执行容量筛查统计.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    doc = [
        "# S1 Celery 执行容量筛查", "",
        f"已执行 {reported} 次正式请求，{len(seen)} 次成功，{failed} 次失败。每组完整回放同一批 80 道开发题。",
        "每档并发各一轮，客户端提交题序一致，每题新会话。Qwen3-1.7B FP16 CUDA Graph 8/2048、"
        "320/32 单查询语义检索、关闭改写和重排、K=8 均固定。Gunicorn 固定 1 进程和每进程 10 连接，Celery 预取倍数 1。"
        "同档 6 槽为同期对照。", "",
        "| 执行槽 | 并发 | 成功 | 精确／模糊／相似答对 | 精确 P95（秒） | 全部 P95（秒） | RPS | QAT | 输出 tok/s | 最低剩余显存（MiB） | SLO |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm, groups in measured.items():
        for load in LOADS:
            if load not in groups:
                continue
            g = groups[load]
            scores = "／".join(ratio(g["quality_by_type"][k]) for k in KINDS)
            doc.append(f"| {arm} | {load} | {g['success']}/{g['requests']} | {scores} | {display(g['precise_p95_s'])}"
                       f" | {display(g['overall_p95_s'])} | {display(g['rps'])} | {display(g['qat_rps'])}"
                       f" | {display(g['output_tps'], 1)} | {display(g['min_device_free_mib'], 0)} |"
                       f" {'通过' if g['slo_passes'] else '未通过'} |")
    doc += ["", "## 分段与模型压力", "",
            "| 执行槽 | 并发 | 发送至工作流开始事件均值（秒） | vLLM 排队均值（ms） | vLLM 在跑／等待请求峰值 | KV Cache 采样峰值 | vLLM 抢占 |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, groups in measured.items():
        for load in LOADS:
            if load not in groups:
                continue
            g, t = groups[load], diagnostics[arm][load]
            gap = t["times_ms"].get("send_to_workflow_event", {}).get("mean")
            pressure = t["gauge"]["kv_used_fraction"]["max"]
            gauge = "／".join(display(t["gauge"][key]["max"], 0) for key in ("running", "waiting"))
            doc.append(f"| {arm} | {load} | {display(gap / 1000 if gap is not None else None)} "
                       f"| {display(g['engine_queue_ms'])} | {gauge} "
                       f"| {display(100 * pressure if pressure is not None else None, 1)}% | {display(t['vllm_preemptions'], 0)} |")
    doc += ["", "## S1 结论与后续候选", ""]
    if shortlist:
        doc.append("进入后续联合对照的执行槽候选为 **" + "、".join(shortlist[:2]) + "**，同期 6 槽保留为对照。")
    elif have_coverage:
        doc.append("按较差一档精确题 P95、较低一档 QAT 的双目标对照，本轮保留 6 槽。")
    else:
        doc.append("同期 6 槽对照尚缺一档，候选排序为无。")
    for arm, compared in comparisons.items():
        for load in LOADS:
            if load not in compared["comparison"]:
                continue
            g = compared["comparison"][load]
            doc.append(f"- W{arm} 在 {load} 并发相对 6 槽的精确题 P95 降幅为 "
                       f"{g['precise_p95_reduction_pct']:+.1f}%，RPS 变化 {g['rps_gain_pct']:+.1f}%。")
    if data["not_run"]:
        skipped = "、".join(map(str, data["not_run"]))
        doc.append(f"- 执行槽 {skipped} 未测。完成 8 槽后，继续升档需两档通过 SLO、服务健康及每档采样最低剩余至少 "
                   f"{plan['additional_arm_min_free_mib']} MiB。具体触发条件见逐轮统计。")
    doc += [
        f"- 同题上下文指纹变化为 {len(context_changes)} 道。评分延用冻结规则，已知 Q047 偏差适用于所有对照组。",
        "- 发往 Dify 至收到工作流开始事件包含 API、工作流队列、初始化和 SSE 传播。Celery 纯排队耗时为无。"
        "显存和在跑／等待请求为约一秒采样。引擎遥测负值保留原值且排除汇总。",
        "- 当前结果来自开发集单轮，晋级仅代表进入后续对照。S5 使用完整 100 题配对三轮验证。",
        "- 实验结束后已核验 Celery 恢复为 6 个 gevent 执行槽。正式记录、运行参数和任务计数见 raw/S1。",
        "",
    ]
    (REPORTS / "S1-执行容量筛查报告.md").write_text("\n".join(doc), encoding="utf-8")
    print(json.dumps({"formal": reported, "successful": len(seen), "shortlist": shortlist, "not_run": data["not_run"],
                      "context_changes": context_changes}, ensure_ascii=False))


if __name__ == "__main__":
    report()
